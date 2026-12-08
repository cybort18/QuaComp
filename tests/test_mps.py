import pytest
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from src.engine.mps import (
    MatrixProductState,
    simulate_mps,
    get_mps_configuration,
    calculate_mps_ram_savings
)
from src.engine.circuits import generate_shallow_circuit, generate_qft_circuit
from src.engine.simulator import run_simulation
from src.profiler.memory import check_memory_safety

def test_get_mps_configuration():
    config = get_mps_configuration(128)
    assert isinstance(config, dict)
    assert config["matrix_product_state_max_bond_dimension"] == 128

    # Test errors
    with pytest.raises(TypeError):
        get_mps_configuration("128")  # type: ignore
    with pytest.raises(ValueError):
        get_mps_configuration(0)
    with pytest.raises(ValueError):
        get_mps_configuration(-10)

def test_calculate_mps_ram_savings():
    # 10 qubits Statevector RAM est: 2^10 * 16 = 16384 bytes
    # actual ram: 4096 bytes
    # savings: 16384 - 4096 = 12288 bytes (75%)
    res = calculate_mps_ram_savings(10, 4096)
    assert res["statevector_ram_est_bytes"] == 16384
    assert res["actual_ram_used_bytes"] == 4096.0
    assert res["savings_bytes"] == 12288.0
    assert res["savings_percent"] == 75.0

    # Test zero qubits case
    res_zero = calculate_mps_ram_savings(0, 10)
    assert res_zero["statevector_ram_est_bytes"] == 16
    assert res_zero["savings_bytes"] == 6.0

    # Test errors
    with pytest.raises(TypeError):
        calculate_mps_ram_savings("10", 4096)  # type: ignore
    with pytest.raises(TypeError):
        calculate_mps_ram_savings(10, "4096")  # type: ignore
    with pytest.raises(ValueError):
        calculate_mps_ram_savings(-5, 4096)
    with pytest.raises(ValueError):
        calculate_mps_ram_savings(10, -100)

def test_check_memory_safety_mps():
    # 40 qubits would require 2^40 * 16 bytes = 17.5 Terabytes for statevector.
    # It must fail safety check in statevector mode.
    is_safe, msg = check_memory_safety(40, method="statevector")
    assert is_safe is False
    assert "CRITICAL" in msg or "WARNING" in msg

    # Under mps mode, it should be marked as safe because it bypasses exponential RAM checks.
    is_safe_mps, msg_mps = check_memory_safety(40, method="mps")
    assert is_safe_mps is True
    assert "SAFE" in msg_mps
    assert "bypassed" in msg_mps.lower()

def test_run_simulation_mps_30_qubits():
    # Generate 30 qubits shallow circuit
    # (Hadamard on all qubits + CNOT chain)
    circuit = generate_shallow_circuit(30)

    # Run simulation with MPS method
    result = run_simulation(circuit, method="mps", bond_dimension=64)

    assert isinstance(result, dict)
    assert result["success"] is True, f"MPS Simulation failed: {result.get('error')}"
    assert result["error"] is None
    assert result["latency"] > 0
    assert "metadata" in result
    assert result["metadata"]["method"] in ("mps", "matrix_product_state")
    assert result["metadata"]["bond_dimension"] == 64
    assert "aer_simulator" in result["metadata"]["backend_name"].lower()


def test_mps_long_range_cnot_exact_probability_distribution():
    """
    Test long-range 2-qubit gate CX(0, 3) on a 4-qubit MPS and verify that the
    SWAP network routing produces an identical probability distribution to the
    exact statevector (max |P_MPS - P_exact| < 1e-6).
    """
    qc = QuantumCircuit(4)
    qc.h(0)
    qc.x(1)
    qc.cx(0, 3)  # Long-range non-adjacent 2-qubit gate (|q0 - q1| = 3 > 1)

    res = simulate_mps(qc, bond_dimension=64, cutoff=1e-12, shots=2048, seed=42)
    assert res["success"] is True
    assert res["qubits"] == 4
    assert res["swap_count"] == 4  # 2 forward SWAPs, 2 reverse SWAPs
    assert res["mps_fidelity"] >= 0.999999
    assert res["cumulative_truncation_error"] <= 1e-6

    # Verify exact statevector distribution
    sv_exact = np.array(Statevector.from_instruction(qc))
    p_exact = np.abs(sv_exact) ** 2
    p_mps = res["probabilities"]

    max_prob_diff = float(np.max(np.abs(p_mps - p_exact)))
    assert max_prob_diff < 1e-6, f"Max probability difference {max_prob_diff} exceeds 1e-6 threshold."

    # Verify reverse direction long-range gate: CX(3, 0)
    qc_rev = QuantumCircuit(4)
    qc_rev.h(3)
    qc_rev.x(2)
    qc_rev.cx(3, 0)
    res_rev = simulate_mps(qc_rev, bond_dimension=64, cutoff=1e-12, shots=1024, seed=42)
    sv_rev_exact = np.array(Statevector.from_instruction(qc_rev))
    p_rev_exact = np.abs(sv_rev_exact) ** 2
    max_diff_rev = float(np.max(np.abs(res_rev["probabilities"] - p_rev_exact)))
    assert max_diff_rev < 1e-6
    assert res_rev["swap_count"] == 4


def test_mps_bond_dimension_one_truncation_on_entangled_states():
    """
    Test that when max_bond_dim = 1 (tensor product without entanglement) is applied
    to Bell and GHZ states, cumulative_truncation_error is strictly > 0 and fidelity < 1.0.
    """
    # Bell State
    bell_qc = QuantumCircuit(2)
    bell_qc.h(0)
    bell_qc.cx(0, 1)

    res_bell = simulate_mps(bell_qc, bond_dimension=1, cutoff=1e-12)
    assert res_bell["cumulative_truncation_error"] > 0.0
    assert res_bell["mps_fidelity"] < 1.0
    # For Bell state (|00> + |11>) / sqrt(2), singular values are (1/sqrt(2), 1/sqrt(2)).
    # Truncating from 2 down to 1 discards 0.5 spectral weight, giving fidelity = 0.5.
    assert pytest.approx(res_bell["mps_fidelity"], abs=0.01) == 0.5
    assert pytest.approx(res_bell["cumulative_truncation_error"], abs=0.01) == 0.5
    assert res_bell["max_active_bond_dim"] == 1

    # GHZ State
    ghz_qc = QuantumCircuit(3)
    ghz_qc.h(0)
    ghz_qc.cx(0, 1)
    ghz_qc.cx(1, 2)

    res_ghz = simulate_mps(ghz_qc, bond_dimension=1, cutoff=1e-12)
    assert res_ghz["cumulative_truncation_error"] > 0.0
    assert res_ghz["mps_fidelity"] < 1.0


def test_mps_qasm_execution_qft_4qubit():
    """
    Test executing the benchmarks/qft_4qubit.qasm OpenQASM benchmark using the MPS engine.
    """
    res = simulate_mps("benchmarks/qft_4qubit.qasm", bond_dimension=64, cutoff=1e-12, shots=1024, seed=123)
    assert res["success"] is True
    assert res["qubits"] == 4
    assert res["method"] == "mps"
    assert res["bond_dimension"] == 64
    assert res["latency"] > 0.0
    assert sum(res["counts"].values()) == 1024
    assert res["mps_fidelity"] > 0.99
    assert res["cumulative_truncation_error"] < 0.01
    assert res["swap_count"] > 0


def test_mps_input_validation():
    """
    Test input validation and error branches for MatrixProductState and simulate_mps.
    """
    with pytest.raises(TypeError):
        MatrixProductState("4")  # type: ignore
    with pytest.raises(ValueError):
        MatrixProductState(0)
    with pytest.raises(TypeError):
        MatrixProductState(4, max_bond_dim="16")  # type: ignore
    with pytest.raises(ValueError):
        MatrixProductState(4, max_bond_dim=0)
    with pytest.raises(TypeError):
        MatrixProductState(4, cutoff="invalid")  # type: ignore
    with pytest.raises(ValueError):
        MatrixProductState(4, cutoff=-0.5)

    mps = MatrixProductState(3)
    with pytest.raises(IndexError):
        mps.apply_1q(3, np.eye(2))
    with pytest.raises(ValueError):
        mps.apply_1q(0, np.eye(3))
    with pytest.raises(ValueError):
        mps.apply_2q(0, 0, np.eye(4))
    with pytest.raises(IndexError):
        mps.apply_2q(0, 4, np.eye(4))
    with pytest.raises(ValueError):
        mps.apply_2q_adjacent(0, 2, np.eye(4))
    with pytest.raises(ValueError):
        mps.apply_2q_adjacent(0, 1, np.eye(2))

    with pytest.raises(TypeError):
        simulate_mps(12345)


def test_runner_mps_execution_end_to_end():
    """Verify run_single_simulation with method='mps' executes successfully and populates MPS metrics."""
    from cli.runner import run_single_simulation

    res = run_single_simulation(
        qubits=4,
        workload_type="shallow",
        depth=2,
        method="mps",
        device="cpu",
        bond_dimension=16,
        runs=1
    )
    assert res["success"] is True
    assert res["method"] == "mps"
    assert res["max_bond_dim"] == 16
    assert res["bond_dimension"] == 16
    assert "mps_fidelity" in res
    assert res["mps_fidelity"] >= 0.99
    assert "cumulative_truncation_error" in res
    assert res["cumulative_truncation_error"] <= 1e-4
    assert "max_active_bond_dim" in res
    assert "swap_count" in res
    assert "mps_ram_savings" in res
    assert res["runs_count"] == 1


def test_runner_mps_qasm_execution_end_to_end():
    """Verify run_single_simulation with OpenQASM file executes using MPS engine."""
    from cli.runner import run_single_simulation
    from src.engine.parser import load_qasm

    parsed = load_qasm("benchmarks/qft_4qubit.qasm")
    summary = parsed.get_summary()
    qasm_metrics = {
        "name": summary["name"],
        "depth": summary["depth"],
        "total_gates": summary["total_gates"],
        "one_qubit_gates": summary["one_qubit_gates"],
        "two_qubit_gates": summary["two_qubit_gates"]
    }
    circ = parsed.to_quantum_circuit()
    res_qasm = run_single_simulation(
        qubits=circ.num_qubits,
        workload_type="qasm",
        depth=0,
        qasm_circuit=circ,
        qasm_metrics=qasm_metrics,
        method="mps",
        device="cpu",
        bond_dimension=16,
        runs=1
    )
    assert res_qasm["success"] is True
    assert res_qasm["method"] == "mps"
    assert res_qasm["max_bond_dim"] == 16
    assert res_qasm["mps_fidelity"] > 0.95
    assert res_qasm["swap_count"] > 0
    assert "qasm_metrics" in res_qasm
    assert res_qasm["qasm_metrics"]["total_gates"] > 0


def test_mps_mixed_canonical_isometry_invariants():
    """Verify exact left/right isometry and center Frobenius norm across all orthogonality centers."""
    qc = QuantumCircuit(6)
    qc.h(0)
    qc.ry(0.7, 1)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.rz(1.1, 3)
    qc.cx(2, 3)
    qc.cx(3, 4)
    qc.cx(4, 5)
    qc.rx(0.4, 2)

    res = simulate_mps(qc, bond_dimension=64, cutoff=1e-14, shots=16, seed=42)
    mps = res["mps"]

    for center in range(mps.num_qubits):
        mps.move_orthogonality_center(center)
        assert mps.ortho_center == center
        # Center tensor Frobenius norm equals exact global state norm 1.0
        assert float(np.linalg.norm(mps.tensors[center])) == pytest.approx(1.0, abs=1e-12)
        # Left tensors j < center must satisfy sum_{l,s} A^dag A = I
        for j in range(center):
            t = mps.tensors[j]
            gram_l = np.einsum("lsr,lsR->rR", np.conj(t), t)
            np.testing.assert_allclose(gram_l, np.eye(t.shape[2]), atol=1e-12)
        # Right tensors j > center must satisfy sum_{s,r} B B^dag = I
        for j in range(center + 1, mps.num_qubits):
            t = mps.tensors[j]
            gram_r = np.einsum("lsr,Lsr->lL", t, np.conj(t))
            np.testing.assert_allclose(gram_r, np.eye(t.shape[0]), atol=1e-12)


def test_mps_deferred_unswap_topology_optimization_parity():
    """Verify deferred-unswap routing cuts SWAP count while preserving exact probabilities, observables, and entropy."""
    from src.engine.observables import expectation_mps, expectation_statevector
    from src.engine.entanglement import calculate_mps_entanglement_entropy, calculate_bipartite_entropy

    qc = QuantumCircuit(6)
    qc.h(0)
    qc.ry(0.65, 1)
    qc.rx(0.95, 2)
    qc.cx(0, 5)
    qc.cz(1, 4)
    qc.cx(0, 3)
    qc.cx(2, 5)

    res_naive = simulate_mps(qc, bond_dimension=64, cutoff=1e-14, shots=64, seed=42, optimize_topology=False)
    res_opt = simulate_mps(qc, bond_dimension=64, cutoff=1e-14, shots=64, seed=42, optimize_topology=True)

    assert res_opt["swap_count"] < res_naive["swap_count"]
    assert res_opt["topology_optimized"] is True

    sv_exact = np.array(Statevector.from_instruction(qc))
    p_exact = np.abs(sv_exact) ** 2
    np.testing.assert_allclose(res_opt["probabilities"], p_exact, atol=1e-11)

    for p_str in ("ZIIIIZ", "XXXXXX", "XYZXYZ", "IZIZIZ"):
        e_opt = expectation_mps(res_opt["mps"], p_str)
        e_exact = expectation_statevector(sv_exact, p_str)
        assert e_opt == pytest.approx(e_exact, abs=1e-10)

    ent_opt = calculate_mps_entanglement_entropy(res_opt["mps"])
    ent_exact = calculate_bipartite_entropy(qc, method="statevector")["von_neumann_entropy"]
    assert ent_opt == pytest.approx(ent_exact, abs=1e-3)


def test_noisy_mps_trajectories_physics_and_30q_scalability():
    """Verify local O(chi^2) MCWF amplitude damping, noisy GHZ convergence vs statevector MCWF, and 30q noisy MPS."""
    from src.engine.noise import TrajectoryNoiseModel
    from src.engine.simulator import simulate_trajectories
    from cli.runner import run_single_simulation

    # 1. Exact T1 amplitude damping decay on |1> with analytical rate gamma = 0.25
    mps_t1 = MatrixProductState(1)
    mps_t1.apply_pauli(0, "X")
    rng = np.random.default_rng(123)
    jumps = 0
    trials = 1000
    for _ in range(trials):
        m = mps_t1.copy()
        if m.apply_amplitude_damping_mcwf(0, gamma=0.25, rng=rng):
            jumps += 1
            assert float(np.abs(m.tensors[0][0, 0, 0]) ** 2) == pytest.approx(1.0, abs=1e-12)
        else:
            assert float(np.abs(m.tensors[0][0, 1, 0]) ** 2) == pytest.approx(1.0, abs=1e-12)
    assert abs((jumps / trials) - 0.25) < 0.05

    # 2. 3-qubit noisy GHZ statistical parity between Noisy MPS Trajectories and Statevector MCWF
    ghz3 = QuantumCircuit(3)
    ghz3.h(0)
    ghz3.cx(0, 1)
    ghz3.cx(1, 2)
    shots = 256
    res_mps_noisy = simulate_mps(ghz3, bond_dimension=16, shots=shots, seed=42, noise_level="medium")
    res_sv_noisy = simulate_trajectories(ghz3, noise_model="medium", shots=shots, seed=42, num_workers=1)

    assert res_mps_noisy["success"] is True
    assert res_mps_noisy["noise_method"] == "mps_trajectory"
    assert res_mps_noisy["pauli_jump_count"] > 0
    mps_ghz_pop = (res_mps_noisy["counts"].get("000", 0) + res_mps_noisy["counts"].get("111", 0)) / shots
    sv_ghz_pop = (res_sv_noisy["counts"].get("000", 0) + res_sv_noisy["counts"].get("111", 0)) / shots
    assert mps_ghz_pop < 1.0
    assert abs(mps_ghz_pop - sv_ghz_pop) < 0.12

    # 3. 30-qubit noisy MPS trajectory runs in < 5 MB RAM without 2^n statevector allocation
    qc30 = generate_shallow_circuit(30)
    res30 = simulate_mps(qc30, bond_dimension=8, shots=8, seed=7, noise_level="low")
    assert res30["success"] is True
    assert res30["qubits"] == 30
    assert res30["memory_bytes"] < 5 * 1024 * 1024
    assert sum(res30["counts"].values()) == 8

    # 4. CLI runner end-to-end with method='mps' and noise_level='low'
    r_cli = run_single_simulation(
        qubits=4, workload_type="shallow", depth=1, method="mps",
        bond_dimension=16, noise_level="low", shots=32, runs=1
    )
    assert r_cli["success"] is True
    assert r_cli["method"] == "mps"
    assert r_cli["noise_level"] == "low"
