import os
import time
import math
from typing import Any, Dict, List, Optional, Tuple
import concurrent.futures
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator

from src.engine.noise import (
    DensityMatrixMemoryError,
    TrajectoryNoiseModel,
    get_trajectory_noise_model,
    apply_gate_1q_to_statevector,
    apply_gate_2q_to_statevector,
    fuse_consecutive_1q_gates
)
from src.engine.parser import NON_GATE_INSTRUCTIONS


def _resolve_complex_dtype(precision: str = "fp64") -> Tuple[str, Any]:
    """Normalize precision label ('fp64' or 'fp32') to canonical name and NumPy complex dtype."""
    prec_norm = str(precision).lower().strip()
    if prec_norm in ("fp32", "single", "complex64"):
        return "fp32", np.complex64
    if prec_norm in ("fp64", "double", "complex128"):
        return "fp64", np.complex128
    raise ValueError(f"Unsupported precision '{precision}'. Must be 'fp64' or 'fp32'.")


def _trajectory_worker_batch(
    parsed_ops: List[Tuple[str, List[int], np.ndarray]],
    num_qubits: int,
    batch_shots: int,
    traj_model: Optional[TrajectoryNoiseModel],
    seed_seq: Any,
    precision: str = "fp64",
    use_cpp: bool = True
) -> Dict[str, int]:
    """
    Execute a batch of stochastic quantum trajectories independently on a single worker process or thread.
    """
    _, sv_dtype = _resolve_complex_dtype(precision)
    rng = np.random.default_rng(seed_seq)
    worker_counts: Dict[str, int] = {}

    if traj_model is None:
        sv = np.zeros(1 << num_qubits, dtype=sv_dtype)
        sv[0] = 1.0 + 0.0j
        for name, q_idx, mat in parsed_ops:
            mat_cast = np.asarray(mat, dtype=sv_dtype)
            if len(q_idx) == 1:
                apply_gate_1q_to_statevector(sv, mat_cast, q_idx[0], num_qubits, use_cpp=use_cpp)
            elif len(q_idx) == 2:
                apply_gate_2q_to_statevector(sv, mat_cast, q_idx[0], q_idx[1], num_qubits, use_cpp=use_cpp)
            else:
                raise ValueError(
                    f"Trajectory engine cannot execute operation '{name}' on {len(q_idx)} qubits; "
                    f"only 1-qubit and 2-qubit unitary gates are supported."
                )

        probs = np.asarray(np.abs(sv) ** 2, dtype=np.float64)
        p_sum = float(np.sum(probs))
        if p_sum > 0:
            probs /= p_sum
        sampled_indices = rng.choice(1 << num_qubits, size=batch_shots, p=probs)
        for idx in sampled_indices:
            bs = f"{int(idx):0{num_qubits}b}"
            worker_counts[bs] = worker_counts.get(bs, 0) + 1
    else:
        for _ in range(batch_shots):
            sv = np.zeros(1 << num_qubits, dtype=sv_dtype)
            sv[0] = 1.0 + 0.0j
            for name, q_idx, mat in parsed_ops:
                mat_cast = np.asarray(mat, dtype=sv_dtype)
                if len(q_idx) == 1:
                    apply_gate_1q_to_statevector(sv, mat_cast, q_idx[0], num_qubits, use_cpp=use_cpp)
                elif len(q_idx) == 2:
                    apply_gate_2q_to_statevector(sv, mat_cast, q_idx[0], q_idx[1], num_qubits, use_cpp=use_cpp)
                else:
                    raise ValueError(
                        f"Trajectory engine cannot execute operation '{name}' on {len(q_idx)} qubits; "
                        f"only 1-qubit and 2-qubit unitary gates are supported."
                    )
                traj_model.apply_stochastic_gate_noise(sv, q_idx, name, rng, use_cpp=use_cpp)

            probs = np.asarray(np.abs(sv) ** 2, dtype=np.float64)
            p_sum = float(np.sum(probs))
            if p_sum > 0:
                probs /= p_sum

            sample_idx = int(rng.choice(1 << num_qubits, p=probs))
            raw_bs = f"{sample_idx:0{num_qubits}b}"
            noisy_bs = traj_model.apply_readout_error(raw_bs, rng)
            worker_counts[noisy_bs] = worker_counts.get(noisy_bs, 0) + 1

    return worker_counts


def simulate_trajectories(
    circuit: QuantumCircuit,
    noise_model: Any = None,
    shots: int = 1024,
    backend: str = 'auto',
    seed: Optional[int] = None,
    num_workers: Optional[int] = None,
    precision: str = 'fp64'
) -> Dict[str, Any]:
    """
    Execute quantum circuit simulation using the Monte Carlo Wavefunction (MCWF) /
    Quantum Trajectories method, strictly scaling memory at O(2^n).

    Terminal measurements are removed and sampled from the final statevector at the end
    of each trajectory. Instructions whose effect cannot be modeled raise ValueError
    instead of being skipped silently: mid-circuit measurements (no collapse or
    classical-register semantics), resets and classical control flow (not representable
    as unitaries), and delays when a trajectory noise model is active (idle-time
    decoherence is not modeled). Barriers are skipped because they never change the
    simulated state. Identity instructions that reach the engine are executed as 1-qubit
    unitaries so that an active noise model is applied to them; note that Qiskit's
    default transpilation removes identity-equivalent operations before this stage, so
    explicit ``id`` gates in an input circuit normally do not survive to execution.

    Args:
        circuit (QuantumCircuit): The Qiskit quantum circuit to execute.
        noise_model (Any): TrajectoryNoiseModel, PhysicalNoiseModel, preset string ('low', 'medium', 'high'), or None.
        shots (int): Number of trajectory paths to sample (default 1024).
        backend (str): Compute accelerator backend ('auto', 'cuda', 'metal', 'cpp', 'numpy').
        seed (Optional[int]): Random seed for stochastic jump reproducibility.
        num_workers (Optional[int]): Number of parallel worker threads/processes for batch trajectory sampling.

    Returns:
        Dict[str, Any]: Execution metrics and measurement counts. Gate accounting:
        original_gates counts the gate operations of the input circuit (barrier,
        measure, reset, and delay directives excluded); logical_gates counts the
        unitary operations after transpilation into the 1-qubit / 2-qubit basis,
        before fusion; fused_gates / executed_gate_count counts the unitary blocks
        actually applied to the statevector (with an active noise model, fusion is
        disabled and this equals logical_gates).

    Raises:
        ValueError: If an instruction cannot be executed as a 1-qubit or 2-qubit
            unitary gate, if a mid-circuit measurement is present, or if a delay is
            requested while a trajectory noise model is active.
    """
    if hasattr(circuit, "to_quantum_circuit"):
        circuit = circuit.to_quantum_circuit()
    elif not isinstance(circuit, QuantumCircuit):
        raise TypeError("Input must be a Qiskit QuantumCircuit or ParsedQASMCircuit instance.")

    num_qubits = circuit.num_qubits
    if num_qubits < 1:
        raise ValueError("Circuit must have at least 1 qubit.")

    from src.engine.accelerator import get_best_backend
    active_be = get_best_backend(backend)
    active_be.device_synchronize()

    # Resolve TrajectoryNoiseModel
    traj_model: Optional[TrajectoryNoiseModel] = None
    if isinstance(noise_model, TrajectoryNoiseModel):
        traj_model = noise_model
    elif isinstance(noise_model, str):
        traj_model = get_trajectory_noise_model(noise_model)
    elif hasattr(noise_model, "to_trajectory_noise_model"):
        traj_model = noise_model.to_trajectory_noise_model(active_qubits=list(range(num_qubits)))

    # Clean circuit for execution: terminal measurements are sampled from the final
    # statevector at the end of each trajectory.
    circ_clean = circuit.copy()
    if len(circ_clean.clbits) > 0:
        circ_clean.remove_final_measurements(inplace=True)

    # Every measurement still present is mid-circuit. The trajectory engine has no
    # measurement-collapse or classical-register semantics, so ignoring it would
    # preserve coherence that should have been destroyed and silently change the
    # sampled distribution; reject it explicitly instead.
    for inst in circ_clean.data:
        if inst.operation.name == "measure":
            q_indices = [circ_clean.find_bit(q).index for q in inst.qubits]
            raise ValueError(
                f"Mid-circuit measurement on qubit(s) {q_indices} is not supported by the "
                f"trajectory engine: measurement collapse and classical feed-forward are not "
                f"modeled, and skipping the measurement would change the output distribution. "
                f"Remove the mid-circuit measurement or run with noise_method='density_matrix'."
            )

    # Count the gate operations of the input circuit (identity gates included, since
    # they execute in the trajectory engine). Non-gate directives (barrier, measure,
    # reset, delay) are excluded through the shared NON_GATE_INSTRUCTIONS convention
    # also used by the ParsedQASMCircuit gate-count properties. Terminal measurements
    # were already removed above.
    original_gates = sum(
        1 for inst in circ_clean.data
        if inst.operation.name not in NON_GATE_INSTRUCTIONS
    )

    basis_gates = ['h', 'x', 'y', 'z', 's', 't', 'rx', 'ry', 'rz', 'cx', 'cz', 'swap', 'u', 'u1', 'u2', 'u3', 'p', 'sx', 'id']
    tqc = transpile(
        circ_clean,
        basis_gates=basis_gates,
        optimization_level=1,
        translation_method="translator",
        seed_transpiler=(seed if isinstance(seed, int) else 42),
    )

    # Pre-parse instructions once. Operations that cannot be represented as
    # 1-qubit or 2-qubit unitary matrices are rejected with an explicit error:
    # silently skipping them would change the simulated circuit semantics and
    # produce unannounced wrong results. Identity instructions are deliberately not
    # skipped: executing the identity matrix applies the single-qubit noise of an
    # active trajectory model, and noiseless runs absorb it in gate fusion. This
    # path is only reached when an identity instruction survives transpilation,
    # since Qiskit removes identity-equivalent operations at its default
    # optimization level.
    parsed_ops = []
    for inst in tqc.data:
        op = inst.operation
        if op.name == "barrier":
            # Scheduling bookkeeping only: barriers never change the simulated state.
            continue
        q_indices = [tqc.find_bit(q).index for q in inst.qubits]
        if op.name == "delay":
            if traj_model is not None:
                raise ValueError(
                    f"Delay on qubit(s) {q_indices} cannot be modeled while a trajectory noise "
                    f"model is active: idle-time decoherence during delays is not simulated, so "
                    f"the delayed evolution would be misreported as noise-free. Remove the delay "
                    f"or run without a noise model."
                )
            # Noiseless runs: an idle delay does not change the ideal statevector.
            continue
        if len(q_indices) not in (1, 2):
            raise ValueError(
                f"Unsupported operation '{op.name}' acting on {len(q_indices)} qubits in the "
                f"trajectory engine: only 1-qubit and 2-qubit unitary gates are executable. "
                f"Decompose the operation into supported basis gates."
            )
        try:
            mat = op.to_matrix()
        except Exception as exc:
            raise ValueError(
                f"Unsupported operation '{op.name}' on qubit(s) {q_indices} in trajectory "
                f"simulation: the Monte Carlo Wavefunction engine executes 1-qubit and 2-qubit "
                f"unitary gates only, and this operation has no unitary matrix representation. "
                f"Decompose or remove the operation (for example reset, initialize, and classical "
                f"control flow are unsupported), or run with noise_method='density_matrix'."
            ) from exc
        parsed_ops.append((op.name, q_indices, mat))

    logical_gates = len(parsed_ops)
    fused_gates = logical_gates
    fusion_reduction_pct = 0.0

    # Apply pre-execution 1Q gate contraction if noiseless trajectory mode
    if traj_model is None:
        parsed_ops = fuse_consecutive_1q_gates(parsed_ops)
        fused_gates = len(parsed_ops)
        if logical_gates > 0:
            fusion_reduction_pct = round(((logical_gates - fused_gates) / logical_gates) * 100.0, 2)

    comp_ratio = round(logical_gates / fused_gates, 2) if fused_gates > 0 else 1.0

    # Determine parallel worker allocation:
    # On CUDA GPU, force single-process to avoid CUDA context multi-processing collisions
    if backend.lower() == 'cuda' or getattr(active_be, "name", "").lower() == "cuda":
        effective_workers = 1
    elif num_workers is not None:
        effective_workers = max(1, int(num_workers))
    else:
        effective_workers = min(os.cpu_count() or 1, 8)

    counts: Dict[str, int] = {}

    from src.engine.fusion import is_cpp_statevector_available, has_cpp_openmp
    use_cpp_kernels = (str(backend).lower() != "numpy") and is_cpp_statevector_available()

    active_be.device_synchronize()
    t0 = time.perf_counter()

    prec_label, sv_dtype = _resolve_complex_dtype(precision)

    if shots < 100 or effective_workers <= 1:
        # Serial execution in main thread
        counts = _trajectory_worker_batch(
            parsed_ops, num_qubits, shots, traj_model, seed, precision=prec_label, use_cpp=use_cpp_kernels
        )
    else:
        # Parallel execution across worker pool with orthogonal SeedSequence streams
        base_shots = shots // effective_workers
        rem = shots % effective_workers
        batch_sizes = [base_shots + (1 if i < rem else 0) for i in range(effective_workers)]
        batch_sizes = [b for b in batch_sizes if b > 0]
        actual_workers = len(batch_sizes)

        ss = np.random.SeedSequence(seed)
        child_seeds = ss.spawn(actual_workers)

        batch_results = []
        try:
            with ProcessPoolExecutor(max_workers=actual_workers) as executor:
                futures = [
                    executor.submit(
                        _trajectory_worker_batch,
                        parsed_ops, num_qubits, batch_sizes[i], traj_model, child_seeds[i], prec_label, use_cpp_kernels
                    )
                    for i in range(actual_workers)
                ]
                for fut in as_completed(futures):
                    batch_results.append(fut.result())
        except Exception:
            batch_results = []
            with ThreadPoolExecutor(max_workers=actual_workers) as executor:
                futures = [
                    executor.submit(
                        _trajectory_worker_batch,
                        parsed_ops, num_qubits, batch_sizes[i], traj_model, child_seeds[i], prec_label, use_cpp_kernels
                    )
                    for i in range(actual_workers)
                ]
                for fut in as_completed(futures):
                    batch_results.append(fut.result())

        for b_counts in batch_results:
            for bs, cnt in b_counts.items():
                counts[bs] = counts.get(bs, 0) + cnt

    active_be.device_synchronize()
    latency = time.perf_counter() - t0
    saved_ratio = 1 << num_qubits
    cpp_badge = (
        "[Engine: C++ Native SIMD/OpenMP]"
        if (use_cpp_kernels and has_cpp_openmp())
        else ("[Engine: C++ Native SIMD]" if use_cpp_kernels else None)
    )

    fusion_data = {
        "original_gates": original_gates,
        "logical_gates": logical_gates,
        "logical_gate_count": logical_gates,
        "fused_gates": fused_gates,
        "executed_gate_count": fused_gates,
        "fusion_reduction_pct": fusion_reduction_pct,
        "gate_fusion_compression_ratio": comp_ratio
    }

    metadata = {
        "backend_name": "QuaComp Trajectory Engine (MCWF)",
        "backend_version": "1.0.0",
        "method": "trajectory",
        "noise_method": "trajectory",
        "precision": prec_label,
        "dtype": str(np.dtype(sv_dtype)),
        "shots": shots,
        "workers": effective_workers,
        "qubits": num_qubits,
        "memory_saved_ratio": saved_ratio,
        "noise_model": traj_model.name if traj_model else "None",
        "counts": counts,
        "original_gates": original_gates,
        "logical_gates": logical_gates,
        "fused_gates": fused_gates,
        "logical_gate_count": logical_gates,
        "executed_gate_count": fused_gates,
        "fusion_reduction_pct": fusion_reduction_pct,
        "gate_fusion_compression_ratio": comp_ratio
    }

    return {
        "success": True,
        "qubits": num_qubits,
        "latency": latency,
        "latencies": [latency],
        "mean_latency": latency,
        "median_latency": latency,
        "std_latency": 0.0,
        "runs_count": 1,
        "counts": counts,
        "device": backend.upper(),
        "workers": effective_workers,
        "precision": prec_label,
        "dtype": str(np.dtype(sv_dtype)),
        "native_kernel_used": bool(use_cpp_kernels),
        "accelerator_backend": active_be.tier_label,
        "accelerator_badge": cpp_badge,
        "fusion_metrics": fusion_data if logical_gates > 0 else None,
        "original_gates": original_gates,
        "logical_gates": logical_gates,
        "fused_gates": fused_gates,
        "fusion_reduction_pct": fusion_reduction_pct,
        "gate_fusion_compression_ratio": comp_ratio,
        "physical_noise_profile": traj_model.name if traj_model else None,
        "noise_method": "trajectory",
        "memory_saved_ratio": saved_ratio,
        "error": None,
        "metadata": metadata
    }


def evolve_statevector(circuit: Any, precision: str = "fp64", use_cpp: bool = True) -> np.ndarray:
    """
    Evolve an n-qubit quantum circuit in-place into a statevector of dtype
    np.complex128 ('fp64') or np.complex64 ('fp32').

    Args:
        circuit (Any): Qiskit QuantumCircuit, ParsedQASMCircuit, or QASM string/path.
        precision (str): 'fp64' (complex128, 16 bytes/amp) or 'fp32' (complex64, 8 bytes/amp).
        use_cpp (bool): Dispatch to zero-copy native C++ kernels when available (default True).

    Returns:
        np.ndarray: Statevector array of length 2^n with dtype complex128 or complex64.
    """
    if isinstance(circuit, str):
        from src.engine.parser import load_qasm, parse_qasm
        if os.path.exists(circuit) or circuit.lower().endswith(".qasm"):
            circuit = load_qasm(circuit).to_quantum_circuit()
        else:
            circuit = parse_qasm(circuit).to_quantum_circuit()
    elif hasattr(circuit, "to_quantum_circuit"):
        circuit = circuit.to_quantum_circuit()
    elif not isinstance(circuit, QuantumCircuit):
        raise TypeError("circuit must be a QuantumCircuit, ParsedQASMCircuit, or QASM string/path.")

    _, sv_dtype = _resolve_complex_dtype(precision)
    num_qubits = circuit.num_qubits
    if num_qubits < 1:
        raise ValueError("Circuit must have at least 1 qubit.")

    circ_clean = circuit.copy()
    if len(circ_clean.clbits) > 0:
        circ_clean.remove_final_measurements(inplace=True)

    basis_gates = ['h', 'x', 'y', 'z', 's', 't', 'rx', 'ry', 'rz', 'cx', 'cz', 'swap', 'u', 'u1', 'u2', 'u3', 'p', 'sx', 'id']
    tqc = transpile(
        circ_clean,
        basis_gates=basis_gates,
        optimization_level=0,
        translation_method="translator",
        seed_transpiler=42,
    )

    sv = np.zeros(1 << num_qubits, dtype=sv_dtype)
    sv[0] = 1.0 + 0.0j

    for inst in tqc.data:
        op = inst.operation
        if op.name in ("barrier", "delay", "measure"):
            continue
        q_idx = [tqc.find_bit(q).index for q in inst.qubits]
        mat = np.asarray(op.to_matrix(), dtype=sv_dtype)
        if len(q_idx) == 1:
            apply_gate_1q_to_statevector(sv, mat, q_idx[0], num_qubits, use_cpp=use_cpp)
        elif len(q_idx) == 2:
            apply_gate_2q_to_statevector(sv, mat, q_idx[0], q_idx[1], num_qubits, use_cpp=use_cpp)
        else:
            raise ValueError(f"Unsupported {len(q_idx)}-qubit gate '{op.name}' in evolve_statevector.")

    if getattr(tqc, "global_phase", 0.0):
        sv *= sv_dtype(np.exp(1j * float(tqc.global_phase)))

    return sv


def evaluate_precision_drift(circuit: Any) -> Dict[str, Any]:
    """
    Evaluate numerical precision drift between FP64 (complex128) and FP32 (complex64)
    statevector emulation for a given quantum circuit.

    Args:
        circuit (Any): QuantumCircuit, ParsedQASMCircuit, or OpenQASM 2.0 path/string.

    Returns:
        Dict[str, Any]: Dictionary containing:
            - l2_state_drift (float): L2 norm drift between amplitude magnitudes || |psi_fp64| - |psi_fp32| ||_2
            - complex_l2_drift (float): Full complex statevector L2 norm || psi_fp64 - psi_fp32 ||_2
            - total_variation_distance (float): 0.5 * sum_x |P_fp64(x) - P_fp32(x)|
            - fp64_bytes (int): Memory footprint in bytes for complex128
            - fp32_bytes (int): Memory footprint in bytes for complex64
            - memory_saved_pct (float): Memory reduction percentage (50.0%)
            - dtype_fp64 (str): 'complex128'
            - dtype_fp32 (str): 'complex64'
    """
    sv_fp64 = evolve_statevector(circuit, precision="fp64")
    sv_fp32 = evolve_statevector(circuit, precision="fp32")

    sv_fp32_up = sv_fp32.astype(np.complex128)
    l2_mag_drift = float(np.linalg.norm(np.abs(sv_fp64) - np.abs(sv_fp32_up)))
    complex_l2_drift = float(np.linalg.norm(sv_fp64 - sv_fp32_up))

    probs_64 = np.abs(sv_fp64) ** 2
    p64_sum = float(np.sum(probs_64))
    if p64_sum > 0.0:
        probs_64 = probs_64 / p64_sum

    probs_32 = np.abs(sv_fp32_up) ** 2
    p32_sum = float(np.sum(probs_32))
    if p32_sum > 0.0:
        probs_32 = probs_32 / p32_sum

    tvd = float(0.5 * np.sum(np.abs(probs_64 - probs_32)))
    fp64_bytes = int(sv_fp64.nbytes)
    fp32_bytes = int(sv_fp32.nbytes)
    mem_saved_pct = round(((fp64_bytes - fp32_bytes) / float(fp64_bytes)) * 100.0, 2) if fp64_bytes > 0 else 50.0

    return {
        "l2_state_drift": l2_mag_drift,
        "complex_l2_drift": complex_l2_drift,
        "total_variation_distance": tvd,
        "fp64_bytes": fp64_bytes,
        "fp32_bytes": fp32_bytes,
        "memory_saved_pct": mem_saved_pct,
        "dtype_fp64": str(sv_fp64.dtype),
        "dtype_fp32": str(sv_fp32.dtype)
    }



def run_simulation(
    circuit: QuantumCircuit,
    method: str = 'statevector',
    bond_dimension: int = 64,
    device: str = 'CPU',
    noise_model: Any = None,
    noise_level: str = 'none',
    shots: int = 1024,
    runs: int = 3,
    workers: int = 1,
    state_slicing: bool = False,
    blocking_qubits: Optional[int] = None,
    use_native_kernels: bool = False,
    physical_noise_profile: Optional[str] = None,
    backend: str = 'auto',
    noise_method: str = 'trajectory',
    precision: str = 'fp64'
) -> Dict[str, Any]:

    """
    Execute a Qiskit quantum circuit using AerSimulator across multiple benchmark runs for statistical repeatability,
    with multi-GPU, native kernel gate fusion (C++/Metal/CUDA), physical QPU noise calibration, and parallel distributed worker pool support.

    Measures execution latency across `runs` iterations and calculates Mean, Median, and Standard Deviation.

    Args:
        circuit (QuantumCircuit): The Qiskit quantum circuit to execute.
        method (str): The simulation method ('statevector' or 'mps'/'matrix_product_state').
        bond_dimension (int): Max bond dimension for MPS.
        device (str): Compute device ('CPU', 'GPU', 'MULTI_GPU', or 'GPU:ALL').
        noise_model (Optional[NoiseModel]): Optional Qiskit Aer NoiseModel instance.
        noise_level (str): Label of the noise level ('none', 'low', 'medium', 'high').
        shots (int): Number of measurement shots (default 1024).
        runs (int): Number of benchmark iterations (default 3).
        workers (int): Number of parallel distributed worker processes/threads (default 1).

    Returns:
        dict: A dictionary containing execution telemetry and statistical metrics:
            - "success" (bool): True if simulation succeeded, False otherwise.
            - "latency" (float): Mean execution time in seconds.
            - "latencies" (list): List of execution latencies for each run.
            - "mean_latency" (float): Sample mean latency.
            - "median_latency" (float): Sample median latency.
            - "std_latency" (float): Sample standard deviation of latency.
            - "runs_count" (int): Number of successful runs completed.
            - "device" (str): Device used ('CPU', 'GPU', or 'MULTI_GPU').
            - "workers" (int): Worker pool parallelism level used.
            - "error" (str or None): Error message if failed, None if succeeded.
            - "counts" (dict): Measurement counts dictionary from final run.
            - "metadata" (dict): Simulator execution metadata if succeeded, empty dict otherwise.

    Raises:
        TypeError: If the input circuit is not a Qiskit QuantumCircuit.
        ValueError: If runs is less than 1 or device is invalid.
    """
    if hasattr(circuit, "to_quantum_circuit"):
        circuit = circuit.to_quantum_circuit()
    elif not isinstance(circuit, QuantumCircuit):
        raise TypeError("Input must be a Qiskit QuantumCircuit or ParsedQASMCircuit instance.")

    if not isinstance(runs, int) or runs < 1:
        raise ValueError("Number of runs must be an integer >= 1.")

    if not isinstance(workers, int) or workers < 1:
        raise ValueError("Number of workers must be an integer >= 1.")

    prec_label, sv_dtype = _resolve_complex_dtype(precision)

    dev_clean = str(device).upper()
    is_multi_gpu = dev_clean in ("MULTI_GPU", "GPU:ALL", "MULTI-GPU")
    is_gpu_req = dev_clean.startswith("GPU") or is_multi_gpu

    valid_devices = ("CPU", "GPU", "MULTI_GPU", "GPU:ALL", "MULTI-GPU")
    if dev_clean not in valid_devices:
        raise ValueError(f"Invalid device '{device}'. Must be one of {valid_devices}.")

    # Pre-flight Safety Guard for Density Matrix simulation (O(4^n) exponential blowup)
    num_q_check = circuit.num_qubits if hasattr(circuit, 'num_qubits') else getattr(circuit, 'num_qubits', 10)
    is_dm_check = (method in ('density_matrix', 'density-matrix') or noise_method == 'density_matrix')
    if is_dm_check and num_q_check >= 16:
        req_dm_bytes = (1 << (2 * num_q_check)) * 16
        req_gb = req_dm_bytes / (1024 ** 3)
        raise DensityMatrixMemoryError(
            f"Density matrix simulation requires O(4^n) = O(2^(2*{num_q_check})) memory "
            f"(~{req_gb:,.1f} GB), which exceeds the physical memory safety threshold for n >= 16 qubits. "
            f"Please use '--noise-method trajectory' (Monte Carlo Wavefunction) to maintain O(2^n) memory scaling."
        )

    from src.engine.complexity import analyze_circuit_complexity, select_optimal_solver
    complexity_profile = analyze_circuit_complexity(circuit)
    req_solver = method if method in ('auto', 'statevector', 'mps', 'matrix_product_state', 'stabilizer') else 'statevector'
    solver_routing = select_optimal_solver(complexity_profile, requested_method=req_solver, precision=prec_label)
    if method == 'auto':
        method = solver_routing["selected_solver"]

    if method == 'stabilizer':
        from src.engine.stabilizer import simulate_stabilizer
        stab_latencies: List[float] = []
        last_stab_res: Optional[Dict[str, Any]] = None
        for _ in range(runs):
            s_res = simulate_stabilizer(
                circuit,
                shots=shots,
                noise_level=noise_level,
                noise_model=noise_model
            )
            stab_latencies.append(s_res["latency"])
            last_stab_res = s_res

        mean_lat = float(np.mean(stab_latencies))
        med_lat = float(np.median(stab_latencies))
        std_lat = float(np.std(stab_latencies, ddof=1)) if len(stab_latencies) > 1 else 0.0
        counts_out = last_stab_res["counts"] if last_stab_res else {}
        mem_bytes = last_stab_res["tableau_memory_bytes"] if last_stab_res else 0
        ram_sav = last_stab_res["ram_savings_vs_statevector"] if last_stab_res else {}
        cliff_cnt = last_stab_res["clifford_gate_count"] if last_stab_res else 0
        bip_ent = last_stab_res.get("bipartite_entropy_ebits", 0.0) if last_stab_res else 0.0
        zz_exp = last_stab_res.get("end_to_end_zz_expectation", 0.0) if last_stab_res else 0.0
        ising_exp = last_stab_res.get("ising_energy_expectation", 0.0) if last_stab_res else 0.0
        noisy_fid = last_stab_res.get("noisy_fidelity_estimate", 1.0) if last_stab_res else 1.0

        metadata = {
            "backend_name": "QuaComp Stabilizer Tableau Engine (Aaronson-Gottesman CHP)",
            "backend_version": "1.0.0",
            "job_id": None,
            "success": True,
            "method": "stabilizer",
            "device": "CPU",
            "workers": workers,
            "runs_count": len(stab_latencies),
            "tableau_memory_bytes": mem_bytes,
            "ram_savings_vs_statevector": ram_sav,
            "clifford_gate_count": cliff_cnt,
            "complexity_profile": complexity_profile,
            "solver_routing": solver_routing,
            "bipartite_entropy_ebits": bip_ent,
            "end_to_end_zz_expectation": zz_exp,
            "ising_energy_expectation": ising_exp,
            "noisy_fidelity_estimate": noisy_fid,
            "counts": counts_out
        }
        return {
            "success": True,
            "latency": mean_lat,
            "latencies": stab_latencies,
            "mean_latency": mean_lat,
            "median_latency": med_lat,
            "std_latency": std_lat,
            "runs_count": len(stab_latencies),
            "counts": counts_out,
            "device": "CPU",
            "workers": workers,
            "method": "stabilizer",
            "tableau_memory_bytes": mem_bytes,
            "ram_savings_vs_statevector": ram_sav,
            "clifford_gate_count": cliff_cnt,
            "bipartite_entropy_ebits": bip_ent,
            "bipartite_entanglement_entropy_ebits": bip_ent,
            "end_to_end_zz_expectation": zz_exp,
            "zz_correlation_expectation": zz_exp,
            "ising_energy_expectation": ising_exp,
            "noisy_fidelity_estimate": noisy_fid,
            "complexity_profile": complexity_profile,
            "solver_routing": solver_routing,
            "native_kernel_used": False,
            "accelerator_backend": "CPU (Aaronson-Gottesman Stabilizer Tableau)",
            "accelerator_badge": None,
            "fusion_metrics": None,
            "physical_noise_profile": None,
            "error": None,
            "metadata": metadata
        }

    try:
        # Check available devices in AerSimulator

        temp_sim = AerSimulator()
        avail_devices = [str(d).upper() for d in temp_sim.available_devices()]

        if is_gpu_req and "GPU" not in avail_devices:
            return {
                "success": False,
                "latency": 0.0,
                "latencies": [],
                "mean_latency": 0.0,
                "median_latency": 0.0,
                "std_latency": 0.0,
                "runs_count": 0,
                "counts": {},
                "device": "MULTI_GPU" if is_multi_gpu else "GPU",
                "workers": workers,
                "error": f"GPU device requested, but Qiskit Aer on this system does not have GPU/CUDA backend support enabled. Available devices: {avail_devices}",
                "metadata": {}
            }

        # Resolve Physical QPU Noise Model if requested
        active_noise_profile = None
        if physical_noise_profile:
            from src.engine.physical_noise import PhysicalNoiseModel
            pnm = PhysicalNoiseModel.from_json(physical_noise_profile)
            noise_model = pnm.to_qiskit_noise_model(active_qubits=list(range(circuit.num_qubits)))
            active_noise_profile = pnm.backend_name
            if noise_level == 'none':
                noise_level = f"physical:{pnm.backend_name}"

        # Resolve Native Kernel Acceleration (Single-Pass Gate Fusion: C++/Metal/CUDA)
        circ_to_run = circuit.copy()
        fusion_metrics = None
        accelerator_backend = None
        accelerator_badge = None

        from src.engine.accelerator import get_best_backend, get_accelerator_badge, InsufficientVRAMError
        is_backend_req = bool(backend and str(backend).lower() != "auto")
        active_backend_obj = get_best_backend(backend if is_backend_req else ("cuda" if is_gpu_req else None))

        if use_native_kernels or is_backend_req:
            from src.engine.fusion import fuse_circuit_single_pass
            circ_to_run, fusion_metrics = fuse_circuit_single_pass(circ_to_run)
            accelerator_backend = active_backend_obj.tier_label
            accelerator_badge = get_accelerator_badge(accelerator_backend)

        # Prepare circuit with measurements for count extraction if needed
        if len(circ_to_run.cregs) == 0:
            circ_to_run.measure_all()

        # Initialize AerSimulator based on simulation method, device, multi-GPU options & noise model
        aer_device_target = "GPU" if is_gpu_req else "CPU"
        sim_kwargs: Dict[str, Any] = {
            "device": aer_device_target,
            "precision": "single" if prec_label == "fp32" else "double"
        }

        # Configure multi-device / parallel cluster options & distributed statevector slicing
        num_q = circ_to_run.num_qubits
        use_slicing = is_multi_gpu or state_slicing
        effective_blocking = None
        chunk_count = 1

        if use_slicing:
            sim_kwargs["batched_shots_gpu"] = True
            sim_kwargs["blocking_enable"] = True
            if blocking_qubits is not None:
                effective_blocking = max(1, min(blocking_qubits, num_q - 1))
            else:
                # Optimal statevector chunk size: chunk into slices if num_q > 12
                effective_blocking = max(10, min(num_q - 2, 20)) if num_q > 12 else max(1, num_q - 1)
            sim_kwargs["blocking_qubits"] = effective_blocking
            if num_q > effective_blocking:
                chunk_count = 2 ** (num_q - effective_blocking)

        is_dm = is_dm_check

        # Trajectory Simulation Path (Monte Carlo Wavefunction)
        if noise_method == 'trajectory' and method not in ('mps', 'matrix_product_state'):
            traj_model = None
            if physical_noise_profile:
                from src.engine.physical_noise import PhysicalNoiseModel
                pnm = PhysicalNoiseModel.from_json(physical_noise_profile)
                traj_model = pnm.to_trajectory_noise_model(active_qubits=list(range(num_q)))
            elif isinstance(noise_model, TrajectoryNoiseModel):
                traj_model = noise_model
            elif noise_level != 'none':
                traj_model = get_trajectory_noise_model(noise_level)

            if traj_model is not None:
                latencies: List[float] = []
                last_counts: Dict[str, int] = {}
                last_t_res = None
                for _ in range(runs):
                    t_res = simulate_trajectories(
                        circ_to_run,
                        noise_model=traj_model,
                        shots=shots,
                        backend=backend,
                        seed=None,
                        num_workers=workers,
                        precision=prec_label
                    )
                    latencies.append(t_res["latency"])
                    last_counts = t_res["counts"]
                    last_t_res = t_res

                mean_latency = float(np.mean(latencies))
                median_latency = float(np.median(latencies))
                std_latency = float(np.std(latencies, ddof=1)) if len(latencies) > 1 else 0.0
                device_label = "MULTI_GPU" if is_multi_gpu else aer_device_target
                saved_ratio = 1 << num_q

                active_fusion_metrics = fusion_metrics or (last_t_res.get("fusion_metrics") if last_t_res else None)

                metadata = {
                    "backend_name": "QuaComp Trajectory Engine (MCWF)",
                    "backend_version": "1.0.0",
                    "job_id": None,
                    "success": True,
                    "method": "trajectory",
                    "noise_method": "trajectory",
                    "bond_dimension": None,
                    "device": device_label,
                    "workers": workers,
                    "noise_level": noise_level,
                    "physical_noise_profile": active_noise_profile,
                    "native_kernel_used": use_native_kernels,
                    "accelerator_backend": accelerator_backend,
                    "accelerator_badge": accelerator_badge,
                    "fusion_metrics": active_fusion_metrics,
                    "original_gates": last_t_res.get("original_gates") if last_t_res else None,
                    "logical_gates": last_t_res.get("logical_gates") if last_t_res else None,
                    "fused_gates": last_t_res.get("fused_gates") if last_t_res else None,
                    "fusion_reduction_pct": last_t_res.get("fusion_reduction_pct") if last_t_res else None,
                    "gate_fusion_compression_ratio": last_t_res.get("gate_fusion_compression_ratio") if last_t_res else None,
                    "runs_count": runs,
                    "model_parallelism": "Distributed Statevector Slicing" if use_slicing else "None",
                    "blocking_qubits": effective_blocking,
                    "chunk_count": chunk_count,
                    "state_slicing": use_slicing,
                    "memory_saved_ratio": saved_ratio,
                    "counts": last_counts
                }

                return {
                    "success": True,
                    "latency": mean_latency,
                    "latencies": latencies,
                    "mean_latency": mean_latency,
                    "median_latency": median_latency,
                    "std_latency": std_latency,
                    "runs_count": len(latencies),
                    "counts": last_counts,
                    "device": device_label,
                    "workers": workers,
                    "native_kernel_used": use_native_kernels or is_backend_req,
                    "accelerator_backend": accelerator_backend,
                    "accelerator_badge": accelerator_badge,
                    "fusion_metrics": active_fusion_metrics,
                    "original_gates": last_t_res.get("original_gates") if last_t_res else None,
                    "logical_gates": last_t_res.get("logical_gates") if last_t_res else None,
                    "fused_gates": last_t_res.get("fused_gates") if last_t_res else None,
                    "fusion_reduction_pct": last_t_res.get("fusion_reduction_pct") if last_t_res else None,
                    "gate_fusion_compression_ratio": last_t_res.get("gate_fusion_compression_ratio") if last_t_res else None,
                    "physical_noise_profile": active_noise_profile,
                    "noise_method": "trajectory",
                    "memory_saved_ratio": saved_ratio,
                    "complexity_profile": complexity_profile,
                    "solver_routing": solver_routing,
                    "error": None,
                    "metadata": metadata
                }

        if method in ('mps', 'matrix_product_state'):
            sim_kwargs['method'] = 'matrix_product_state'
            sim_kwargs['matrix_product_state_max_bond_dimension'] = bond_dimension
        elif is_dm:
            sim_kwargs['method'] = 'density_matrix'
        else:
            sim_kwargs['method'] = 'statevector'

        if noise_model is not None and not isinstance(noise_model, TrajectoryNoiseModel):
            sim_kwargs['noise_model'] = noise_model

        simulator = AerSimulator(**sim_kwargs)
        transpiled_circuit = transpile(circ_to_run, simulator)


        latencies: List[float] = []
        last_counts: Dict[str, int] = {}
        last_result = None

        def _execute_single_run(_):
            if active_backend_obj is not None:
                active_backend_obj.device_synchronize()
            t0 = time.perf_counter()
            job = simulator.run(transpiled_circuit, shots=shots)
            res = job.result()
            if active_backend_obj is not None:
                active_backend_obj.device_synchronize()
            lat = time.perf_counter() - t0
            return lat, res

        # Multi-worker parallel execution vs serial execution
        if workers > 1 and runs > 1:
            with ThreadPoolExecutor(max_workers=min(workers, runs)) as executor:
                futures = [executor.submit(_execute_single_run, i) for i in range(runs)]
                for fut in as_completed(futures):
                    run_lat, res = fut.result()
                    latencies.append(run_lat)
                    last_result = res
        else:
            for _ in range(runs):
                run_lat, res = _execute_single_run(_)
                latencies.append(run_lat)
                last_result = res

        if last_result is not None:
            last_counts = last_result.get_counts()

        mean_latency = float(np.mean(latencies))
        median_latency = float(np.median(latencies))
        std_latency = float(np.std(latencies, ddof=1)) if len(latencies) > 1 else 0.0

        device_label = "MULTI_GPU" if is_multi_gpu else aer_device_target

        # Extract metadata from result
        metadata = {
            "backend_name": last_result.backend_name if last_result else "AerSimulator",
            "backend_version": last_result.backend_version if last_result else "Unknown",
            "job_id": last_result.job_id if last_result else None,
            "success": last_result.success if last_result else True,
            "method": method,
            "bond_dimension": bond_dimension if method in ('mps', 'matrix_product_state') else None,
            "device": device_label,
            "workers": workers,
            "noise_level": noise_level,
            "physical_noise_profile": active_noise_profile,
            "native_kernel_used": use_native_kernels,
            "accelerator_backend": accelerator_backend,
            "accelerator_badge": accelerator_badge,
            "fusion_metrics": fusion_metrics,
            "runs_count": runs,
            "model_parallelism": "Distributed Statevector Slicing" if use_slicing else "None",
            "blocking_qubits": effective_blocking,
            "chunk_count": chunk_count,
            "state_slicing": use_slicing,
            "counts": last_counts
        }

        return {
            "success": True,
            "latency": mean_latency,
            "latencies": latencies,
            "mean_latency": mean_latency,
            "median_latency": median_latency,
            "std_latency": std_latency,
            "runs_count": len(latencies),
            "counts": last_counts,
            "device": device_label,
            "workers": workers,
            "native_kernel_used": use_native_kernels or is_backend_req,
            "accelerator_backend": accelerator_backend,
            "accelerator_badge": accelerator_badge,
            "fusion_metrics": fusion_metrics,
            "physical_noise_profile": active_noise_profile,
            "precision": prec_label,
            "dtype": str(np.dtype(sv_dtype)),
            "complexity_profile": complexity_profile,
            "solver_routing": solver_routing,
            "error": None,
            "metadata": metadata
        }

    except Exception as e:
        return {
            "success": False,
            "latency": 0.0,
            "latencies": [],
            "mean_latency": 0.0,
            "median_latency": 0.0,
            "std_latency": 0.0,
            "runs_count": 0,
            "counts": {},
            "device": "MULTI_GPU" if is_multi_gpu else dev_clean,
            "workers": workers,
            "native_kernel_used": use_native_kernels or is_backend_req,
            "accelerator_backend": None,
            "accelerator_badge": None,
            "fusion_metrics": None,
            "physical_noise_profile": physical_noise_profile,
            "error": str(e),
            "metadata": {}
        }
