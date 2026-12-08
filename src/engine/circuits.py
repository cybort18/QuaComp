import random
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
from qiskit import QuantumCircuit

def generate_shallow_circuit(num_qubits: int) -> QuantumCircuit:
    """
    Generate a shallow quantum circuit.
    
    Workload:
        Hadamard (H) gate on all qubits + CNOT (CX) gate chain.
        
    Args:
        num_qubits (int): Number of qubits.
        
    Returns:
        QuantumCircuit: The generated Qiskit circuit.
        
    Raises:
        TypeError: If num_qubits is not an integer.
        ValueError: If num_qubits is less than 1.
    """
    if not isinstance(num_qubits, int):
        raise TypeError("Number of qubits must be an integer.")
    if num_qubits < 1:
        raise ValueError("Number of qubits must be at least 1.")
        
    qc = QuantumCircuit(num_qubits)
    
    # Hadamard on all qubits
    for i in range(num_qubits):
        qc.h(i)
        
    # CNOT chain
    for i in range(num_qubits - 1):
        qc.cx(i, i + 1)
        
    return qc

def generate_deep_circuit(num_qubits: int, depth: int, seed: int = 42) -> QuantumCircuit:
    """
    Generate a deep random quantum circuit.
    
    Workload:
        Alternating layers of random rotation gates (Rx, Ry, Rz) and entangling CNOT chains.
        
    Args:
        num_qubits (int): Number of qubits.
        depth (int): Number of alternating layers.
        seed (int): Random seed for reproducibility.
        
    Returns:
        QuantumCircuit: The generated Qiskit circuit.
        
    Raises:
        TypeError: If num_qubits or depth are not integers.
        ValueError: If num_qubits is less than 1 or depth is negative.
    """
    if not isinstance(num_qubits, int) or not isinstance(depth, int):
        raise TypeError("Number of qubits and depth must be integers.")
    if num_qubits < 1:
        raise ValueError("Number of qubits must be at least 1.")
    if depth < 0:
        raise ValueError("Depth must be non-negative.")
        
    qc = QuantumCircuit(num_qubits)
    rng = random.Random(seed)
    
    for _ in range(depth):
        # 1. Apply single-qubit random rotation layer
        for i in range(num_qubits):
            gate_type = rng.choice(['rx', 'ry', 'rz'])
            angle = rng.uniform(0, 2 * np.pi)
            if gate_type == 'rx':
                qc.rx(angle, i)
            elif gate_type == 'ry':
                qc.ry(angle, i)
            else:
                qc.rz(angle, i)
                
        # 2. Apply entangling CNOT chain layer
        for i in range(num_qubits - 1):
            qc.cx(i, i + 1)
            
    return qc

def generate_qft_circuit(num_qubits: int) -> QuantumCircuit:
    """
    Generate a standard Quantum Fourier Transform (QFT) circuit.
    
    Args:
        num_qubits (int): Number of qubits.
        
    Returns:
        QuantumCircuit: The generated Qiskit circuit.
        
    Raises:
        TypeError: If num_qubits is not an integer.
        ValueError: If num_qubits is less than 1.
    """
    if not isinstance(num_qubits, int):
        raise TypeError("Number of qubits must be an integer.")
    if num_qubits < 1:
        raise ValueError("Number of qubits must be at least 1.")
        
    qc = QuantumCircuit(num_qubits)
    
    for i in range(num_qubits):
        qc.h(i)
        for j in range(i + 1, num_qubits):
            angle = np.pi / (2 ** (j - i))
            qc.cp(angle, j, i)
            
    # Swap qubits to reverse order
    for i in range(num_qubits // 2):
        qc.swap(i, num_qubits - 1 - i)
        
    return qc


def generate_vqe_circuit(num_qubits: int, depth: int = 2, entanglement: str = "linear") -> QuantumCircuit:
    """
    Generate a parameterized Variational Quantum Eigensolver (VQE) ansatz circuit.
    
    Architecture:
        Alternating layers of parameterized Ry rotations and entangling CX gates (TwoLocal / RealAmplitudes style).
        
    Args:
        num_qubits (int): Number of qubits in the ansatz.
        depth (int): Number of variational layers (default: 2).
        entanglement (str): Entanglement pattern ('linear' or 'full').
        
    Returns:
        QuantumCircuit: A parameterized Qiskit circuit with symbolic ParameterVector.
        
    Raises:
        TypeError: If num_qubits or depth are not integers.
        ValueError: If num_qubits < 1, depth < 1, or invalid entanglement strategy.
    """
    if not isinstance(num_qubits, int) or not isinstance(depth, int):
        raise TypeError("num_qubits and depth must be integers.")
    if num_qubits < 1:
        raise ValueError("num_qubits must be at least 1.")
    if depth < 1:
        raise ValueError("depth must be at least 1.")
    if entanglement not in ("linear", "full"):
        raise ValueError("entanglement must be 'linear' or 'full'.")

    from qiskit.circuit import ParameterVector
    num_params = num_qubits * (depth + 1)
    theta = ParameterVector("theta", num_params)
    qc = QuantumCircuit(num_qubits, name="VQE_Ansatz")
    
    param_idx = 0
    # Initial rotation layer
    for q in range(num_qubits):
        qc.ry(theta[param_idx], q)
        param_idx += 1
        
    for _ in range(depth):
        # Entanglement layer
        if num_qubits > 1:
            if entanglement == "linear":
                for q in range(num_qubits - 1):
                    qc.cx(q, q + 1)
            elif entanglement == "full":
                for q1 in range(num_qubits):
                    for q2 in range(q1 + 1, num_qubits):
                        qc.cx(q1, q2)
                        
        # Variational rotation layer
        for q in range(num_qubits):
            qc.ry(theta[param_idx], q)
            param_idx += 1
            
    return qc


def profile_parameter_binding(
    circuit: QuantumCircuit, 
    parameter_values: Optional[List[float]] = None, 
    runs: int = 10
) -> Dict[str, Any]:
    """
    Benchmark parameter binding latency and throughput for variational circuits.
    
    Args:
        circuit (QuantumCircuit): Parameterized quantum circuit.
        parameter_values (Optional[List[float]]): Numerical values to bind.
        runs (int): Number of repetition trials.
        
    Returns:
        dict: Binding statistics (mean_latency_ms, std_latency_ms, throughput_bindings_per_sec).
    """
    import time
    if not isinstance(circuit, QuantumCircuit):
        raise TypeError("circuit must be a QuantumCircuit instance.")
    if not isinstance(runs, int) or runs < 1:
        raise ValueError("runs must be an integer >= 1.")
        
    param_count = circuit.num_parameters
    if param_count == 0:
        return {
            "num_parameters": 0,
            "mean_binding_ms": 0.0,
            "std_binding_ms": 0.0,
            "throughput_bindings_per_sec": 0.0,
            "runs": runs
        }
        
    if parameter_values is None:
        values = list(np.random.uniform(0.0, 2.0 * np.pi, size=param_count))
    else:
        if len(parameter_values) != param_count:
            raise ValueError(f"Expected {param_count} parameters, got {len(parameter_values)}.")
        values = list(parameter_values)
        
    latencies = []
    # Warmup
    circuit.assign_parameters(values)
    
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = circuit.assign_parameters(values)
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0)  # ms
        
    arr = np.array(latencies)
    mean_ms = float(np.mean(arr))
    std_ms = float(np.std(arr))
    throughput = float(1000.0 / mean_ms) if mean_ms > 0 else 0.0
    
    return {
        "num_parameters": param_count,
        "mean_binding_ms": round(mean_ms, 4),
        "std_binding_ms": round(std_ms, 4),
        "min_binding_ms": round(float(np.min(arr)), 4),
        "max_binding_ms": round(float(np.max(arr)), 4),
        "throughput_bindings_per_sec": round(throughput, 2),
        "runs": runs
    }


def generate_qaoa_circuit(
    num_qubits: int, 
    p_steps: int = 1, 
    cost_graph: Optional[List[Tuple[int, int]]] = None
) -> QuantumCircuit:
    """
    Generate a Quantum Approximate Optimization Algorithm (QAOA) ansatz for Max-Cut problem.
    
    Args:
        num_qubits (int): Number of nodes/qubits.
        p_steps (int): Number of QAOA alternating layers (p).
        cost_graph (Optional[List[Tuple[int, int]]]): List of edges (u, v). If None, generates linear chain graph.
        
    Returns:
        QuantumCircuit: A parameterized QAOA ansatz with gamma and beta parameter vectors.
    """
    if not isinstance(num_qubits, int) or not isinstance(p_steps, int):
        raise TypeError("num_qubits and p_steps must be integers.")
    if num_qubits < 1:
        raise ValueError("num_qubits must be at least 1.")
    if p_steps < 1:
        raise ValueError("p_steps must be at least 1.")
        
    if cost_graph is None:
        cost_graph = [(i, (i + 1) % num_qubits) for i in range(num_qubits - 1)] if num_qubits > 1 else []
        
    from qiskit.circuit import ParameterVector
    gamma = ParameterVector("gamma", p_steps)
    beta = ParameterVector("beta", p_steps)
    
    qc = QuantumCircuit(num_qubits, name="QAOA_Ansatz")
    
    # Initial equal superposition state
    for q in range(num_qubits):
        qc.h(q)
        
    for p in range(p_steps):
        # 1. Cost Hamiltonian layer: exp(-i * gamma * C)
        for u, v in cost_graph:
            if u < 0 or u >= num_qubits or v < 0 or v >= num_qubits:
                raise ValueError(f"Invalid edge ({u}, {v}) for {num_qubits} qubits.")
            qc.cx(u, v)
            qc.rz(2 * gamma[p], v)
            qc.cx(u, v)
            
        # 2. Mixer Hamiltonian layer: exp(-i * beta * B)
        for q in range(num_qubits):
            qc.rx(2 * beta[p], q)
            
    return qc


def generate_quantum_volume_circuit(
    num_qubits: int, 
    depth: Optional[int] = None, 
    seed: int = 42
) -> QuantumCircuit:
    """
    Generate a square Quantum Volume (QV) model circuit according to Cross et al. (2019).
    
    Composed of d = depth (default: num_qubits) layers of random pairwise SU(4) Haar unitaries
    applied to random permutations of the active qubits.
    
    Args:
        num_qubits (int): Number of active qubits in the circuit.
        depth (Optional[int]): Number of layers (default: num_qubits for standard square QV circuit).
        seed (int): Random seed for reproducibility.
        
    Returns:
        QuantumCircuit: Quantum Volume model circuit.
    """
    if not isinstance(num_qubits, int):
        raise TypeError("num_qubits must be an integer.")
    if num_qubits < 2:
        raise ValueError("Quantum Volume requires at least 2 qubits.")
        
    d = depth if depth is not None else num_qubits
    if not isinstance(d, int) or d < 1:
        raise ValueError("depth must be an integer >= 1.")
        
    from qiskit.quantum_info import random_unitary
    
    rng = random.Random(seed)
    qc = QuantumCircuit(num_qubits, name=f"QV_{num_qubits}x{d}")
    
    for layer in range(d):
        perm = list(range(num_qubits))
        rng.shuffle(perm)
        
        # Pair adjacent qubits in the random permutation
        for i in range(0, num_qubits - 1, 2):
            q_a = perm[i]
            q_b = perm[i + 1]
            u_seed = seed + (layer * 1000) + i
            su4_unitary = random_unitary(4, seed=u_seed)
            qc.append(su4_unitary, [q_a, q_b])
            
    return qc


def calculate_heavy_output_probability(
    ideal_probs: Dict[str, float], 
    sampled_counts: Dict[str, int]
) -> Dict[str, Any]:
    """
    Compute heavy output generation probability h_prob to certify Quantum Volume (Cross et al. 2019).
    
    Outputs with ideal probability greater than the median ideal probability are classified
    as 'heavy'. A quantum processor successfully demonstrates capability at depth d if
    h_prob > 2/3 with > 97.7% confidence (h_prob - 2 * sigma > 2/3).
    
    Args:
        ideal_probs (Dict[str, float]): Theoretical probability distribution.
        sampled_counts (Dict[str, int]): Empirical measurement counts.
        
    Returns:
        dict: Analysis including h_prob, standard error, and quantum volume certification result.
    """
    if not ideal_probs or not sampled_counts:
        raise ValueError("ideal_probs and sampled_counts must not be empty.")
        
    # Determine total basis state count 2^n if keys are uniform binary strings
    first_key = next(iter(ideal_probs.keys()))
    n_qubits = len(first_key)
    is_bitstring = all(len(k) == n_qubits and set(k).issubset({"0", "1"}) for k in ideal_probs.keys())

    if is_bitstring and n_qubits <= 30:
        total_basis_states = 1 << n_qubits
        num_positive = len(ideal_probs)
        num_zeros = max(0, total_basis_states - num_positive)

        sorted_probs = sorted(ideal_probs.values())

        def _get_val_at_rank(rank: int) -> float:
            if rank < num_zeros:
                return 0.0
            return sorted_probs[rank - num_zeros]

        if total_basis_states % 2 == 1:
            p_med = float(_get_val_at_rank(total_basis_states // 2))
        else:
            mid = total_basis_states // 2
            p_med = float(0.5 * (_get_val_at_rank(mid - 1) + _get_val_at_rank(mid)))
    else:
        prob_values = list(ideal_probs.values())
        p_med = float(np.median(prob_values))
    
    heavy_bitstrings = {bs for bs, p in ideal_probs.items() if p > p_med}
    
    total_shots = sum(sampled_counts.values())
    if total_shots == 0:
        raise ValueError("Total sampled shots must be greater than 0.")
        
    heavy_shots = sum(cnt for bs, cnt in sampled_counts.items() if bs in heavy_bitstrings)
    h_prob = float(heavy_shots / total_shots)
    
    # Binomial standard error
    sigma = float(np.sqrt(max(0.0, h_prob * (1.0 - h_prob) / total_shots)))
    confidence_bound = float(h_prob - 2 * sigma)
    qv_success = bool(confidence_bound > (2.0 / 3.0))
    
    return {
        "median_ideal_probability": round(p_med, 6),
        "heavy_bitstrings_count": len(heavy_bitstrings),
        "total_heavy_shots": heavy_shots,
        "total_shots": total_shots,
        "heavy_output_probability": round(h_prob, 4),
        "standard_error": round(sigma, 4),
        "lower_confidence_bound_2sigma": round(confidence_bound, 4),
        "qv_threshold": round(2.0 / 3.0, 4),
        "qv_certified": qv_success
    }


def generate_repetition_code_circuit(
    distance: int = 5,
    rounds: int = 1,
    initial_logical_state: int = 0
) -> QuantumCircuit:
    """
    Generate a 1D bit-flip repetition code syndrome extraction circuit [[d, 1, d]].

    Layout:
        - Data qubits: indices 0 .. d - 1
        - Ancilla parity-check qubits: indices d .. 2d - 2 (checking Z_i Z_{i+1})
        - Total qubits: 2d - 1
        - Classical syndrome register: (d - 1) * rounds bits

    This circuit is purely Clifford and routes automatically to the O(n^2) bit-packed
    Stabilizer Tableau engine, enabling noiseless and noisy QEC syndrome benchmarking
    at 100-1,000+ qubits.

    Args:
        distance (int): Code distance d >= 2 (number of data qubits).
        rounds (int): Number of syndrome extraction rounds (>= 1).
        initial_logical_state (int): Logical computational state to prepare (0 or 1).

    Returns:
        QuantumCircuit: Clifford QEC repetition-code syndrome extraction circuit.
    """
    if not isinstance(distance, int) or isinstance(distance, bool):
        raise TypeError("distance must be an integer.")
    if not isinstance(rounds, int) or isinstance(rounds, bool):
        raise TypeError("rounds must be an integer.")
    if distance < 2:
        raise ValueError("distance must be >= 2.")
    if rounds < 1:
        raise ValueError("rounds must be >= 1.")
    if initial_logical_state not in (0, 1):
        raise ValueError("initial_logical_state must be 0 or 1.")

    n_data = distance
    n_anc = distance - 1
    total_qubits = n_data + n_anc
    total_clbits = n_anc * rounds

    qc = QuantumCircuit(total_qubits, total_clbits, name=f"QEC_Repetition_d{distance}_r{rounds}")

    if initial_logical_state == 1:
        for q in range(n_data):
            qc.x(q)

    for r_idx in range(rounds):
        if r_idx > 0:
            for a in range(n_anc):
                qc.reset(n_data + a)
        # Simultaneous parity-check layer 1: CX(data_i, anc_i)
        for a in range(n_anc):
            qc.cx(a, n_data + a)
        # Simultaneous parity-check layer 2: CX(data_{i+1}, anc_i)
        for a in range(n_anc):
            qc.cx(a + 1, n_data + a)
        # Measure syndrome ancillas for this round
        c_offset = r_idx * n_anc
        for a in range(n_anc):
            qc.measure(n_data + a, c_offset + a)

    return qc


def get_rotated_surface_code_stabilizers(distance: int) -> Tuple[List[List[int]], List[List[int]]]:
    """
    Construct the X-type and Z-type stabilizer plaquette supports for a distance-d
    rotated planar surface code [[d^2, 1, d]] on a d x d data qubit lattice.

    Data qubits are indexed row-major as q = r * d + c (0 <= r, c < d).
    Returns:
        Tuple[List[List[int]], List[List[int]]]: (x_plaquettes, z_plaquettes),
            each containing (d^2 - 1) / 2 stabilizers ordered in a hook-error-free
            4-step CNOT schedule (NW/NE/SW/SE for Z, NW/SW/NE/SE for X).
    """
    if not isinstance(distance, int) or isinstance(distance, bool):
        raise TypeError("distance must be an integer.")
    if distance < 3 or distance % 2 == 0:
        raise ValueError("Rotated surface code distance must be an odd integer >= 3 (e.g., 3, 5, 7).")

    d = distance

    def _idx(r: int, c: int) -> int:
        return r * d + c

    x_plaquettes: List[List[int]] = []
    z_plaquettes: List[List[int]] = []

    # Bulk weight-4 checkerboard plaquettes
    for r in range(d - 1):
        for c in range(d - 1):
            nw = _idx(r, c)
            ne = _idx(r, c + 1)
            sw = _idx(r + 1, c)
            se = _idx(r + 1, c + 1)
            if (r + c) % 2 == 0:
                # Z-plaquette: NW -> NE -> SW -> SE
                z_plaquettes.append([nw, ne, sw, se])
            else:
                # X-plaquette: NW -> SW -> NE -> SE (orthogonal schedule avoids hook errors)
                x_plaquettes.append([nw, sw, ne, se])

    # Top boundary weight-2 X-plaquettes (above even-parity Z bulk plaquettes)
    for c in range(0, d - 1, 2):
        x_plaquettes.append([_idx(0, c), _idx(0, c + 1)])

    # Bottom boundary weight-2 X-plaquettes (below even-parity Z bulk plaquettes at r = d - 2)
    for c in range(1, d - 1, 2):
        x_plaquettes.append([_idx(d - 1, c), _idx(d - 1, c + 1)])

    # Left boundary weight-2 Z-plaquettes (left of odd-parity X bulk plaquettes)
    for r in range(1, d - 1, 2):
        z_plaquettes.append([_idx(r, 0), _idx(r + 1, 0)])

    # Right boundary weight-2 Z-plaquettes (right of odd-parity X bulk plaquettes at c = d - 2)
    for r in range(0, d - 1, 2):
        z_plaquettes.append([_idx(r, d - 1), _idx(r + 1, d - 1)])

    return x_plaquettes, z_plaquettes


def generate_surface_code_circuit(distance: int = 3, rounds: int = 1) -> QuantumCircuit:
    """
    Generate a distance-d rotated planar surface code [[d^2, 1, d]] syndrome
    extraction circuit using 2*d^2 - 1 qubits (d^2 data + d^2 - 1 measure ancillas).

    Qubit layout:
        - Data qubits: 0 .. d^2 - 1
        - X-syndrome ancillas: d^2 .. d^2 + (d^2 - 1)//2 - 1
        - Z-syndrome ancillas: d^2 + (d^2 - 1)//2 .. 2*d^2 - 2

    Because all X and Z stabilizers pairwise commute and use only Clifford gates
    (H, CX, reset, measure), this workload benchmarks 2D topological QEC memory
    cycles up to distance d = 23 (1,057 qubits) on the bit-packed Stabilizer engine.

    Args:
        distance (int): Odd code distance d >= 3 (d=3 -> 17q, d=5 -> 49q, d=7 -> 97q).
        rounds (int): Number of syndrome extraction cycles (>= 1).

    Returns:
        QuantumCircuit: Clifford rotated surface code syndrome extraction circuit.
    """
    if not isinstance(rounds, int) or isinstance(rounds, bool):
        raise TypeError("rounds must be an integer.")
    if rounds < 1:
        raise ValueError("rounds must be >= 1.")

    x_plaquettes, z_plaquettes = get_rotated_surface_code_stabilizers(distance)
    n_data = distance * distance
    n_x = len(x_plaquettes)
    n_z = len(z_plaquettes)
    n_anc = n_x + n_z
    total_qubits = n_data + n_anc
    total_clbits = n_anc * rounds

    qc = QuantumCircuit(total_qubits, total_clbits, name=f"QEC_Surface_d{distance}_r{rounds}")

    for r_idx in range(rounds):
        if r_idx > 0:
            for a in range(n_anc):
                qc.reset(n_data + a)

        # Prepare X-type ancillas in |+>
        for xi in range(n_x):
            qc.h(n_data + xi)

        # 4-step parallel entangling schedule across X and Z plaquettes
        for step in range(4):
            for xi, support in enumerate(x_plaquettes):
                if step < len(support):
                    qc.cx(n_data + xi, support[step])
            for zi, support in enumerate(z_plaquettes):
                if step < len(support):
                    qc.cx(support[step], n_data + n_x + zi)

        # Rotate X-type ancillas back to Z basis
        for xi in range(n_x):
            qc.h(n_data + xi)

        # Measure all syndrome ancillas for this cycle
        c_offset = r_idx * n_anc
        for a in range(n_anc):
            qc.measure(n_data + a, c_offset + a)

    return qc
