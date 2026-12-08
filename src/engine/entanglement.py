from typing import Dict, Any, Optional, List, Tuple
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, Operator

def _apply_1q_gate(tensor: np.ndarray, u_gate: np.ndarray) -> np.ndarray:
    """Apply a 1-qubit unitary matrix (2x2) to an MPS tensor of shape (D_L, 2, D_R)."""
    return np.einsum('ij,ljk->lik', u_gate, tensor)

def _apply_2q_gate_adjacent(
    tensor_a: np.ndarray, 
    tensor_b: np.ndarray, 
    u_gate_4x4: np.ndarray, 
    reverse_qubits: bool = False,
    max_bond: int = 64
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Apply a 2-qubit unitary matrix (4x4) to two adjacent MPS tensors.
    tensor_a is at site j, tensor_b is at site j + 1.
    Returns (new_tensor_a, new_tensor_b, s_trunc, truncation_error).
    """
    dl = tensor_a.shape[0]
    dr = tensor_b.shape[2]
    
    # theta shape: (dl, 2, 2, dr) where index 1 is site j (tensor_a) and index 2 is site j+1 (tensor_b)
    theta = np.einsum('ijk,klm->ijlm', tensor_a, tensor_b)
    
    # Qiskit 4x4 unitary is in basis (q_{out, 1}, q_{out, 0}, q_{in, 1}, q_{in, 0})
    u_reshaped = u_gate_4x4.reshape(2, 2, 2, 2)
    
    if not reverse_qubits:
        # q0 is site j (tensor_a), q1 is site j+1 (tensor_b)
        theta_prime = np.einsum('badc,lcdr->labr', u_reshaped, theta)
    else:
        # q1 is site j (tensor_a), q0 is site j+1 (tensor_b)
        theta_prime = np.einsum('badc,ldcr->lbar', u_reshaped, theta)
        
    mat = theta_prime.reshape(dl * 2, 2 * dr)
    mat_norm = np.linalg.norm(mat)
    if mat_norm > 1e-14:
        mat = mat / mat_norm
        
    u, s, vh = np.linalg.svd(mat, full_matrices=False)
    s_sq = s ** 2
    s_sq_sum = np.sum(s_sq)
    
    chi = min(len(s), max_bond)
    chi = max(1, min(chi, int(np.sum(s > 1e-14))))
    
    # Calculate SVD truncation error for this gate: sum of discarded singular values squared
    if chi < len(s) and s_sq_sum > 1e-14:
        trunc_err = float(np.sum(s_sq[chi:]) / s_sq_sum)
    else:
        trunc_err = 0.0
    
    u_trunc = u[:, :chi]
    s_trunc = s[:chi]
    vh_trunc = vh[:chi, :]
    
    s_norm = np.linalg.norm(s_trunc)
    if s_norm > 1e-14:
        s_trunc = s_trunc / s_norm
        
    new_a = u_trunc.reshape(dl, 2, chi)
    svh = np.diag(s_trunc) @ vh_trunc
    new_b = svh.reshape(chi, 2, dr)
    
    return new_a, new_b, s_trunc, trunc_err


class _PermutedMPSChain:
    """
    Optimized 1D Matrix Product State chain with dynamic permutation tracking and
    deferred unswap routing.
    
    Minimizes 2-qubit SWAP routing overhead and tracks cumulative SVD truncation error.
    """
    def __init__(self, num_qubits: int, max_bond: int = 64):
        self.n = num_qubits
        self.max_bond = max_bond
        self.tensors: List[np.ndarray] = []
        for _ in range(self.n):
            t = np.zeros((1, 2, 1), dtype=complex)
            t[0, 0, 0] = 1.0  # |0> ground state
            self.tensors.append(t)
            
        self.qubit_at: List[int] = list(range(self.n))  # site -> logical qubit
        self.pos: List[int] = list(range(self.n))       # logical qubit -> site
        self.cumulative_truncation_error: float = 0.0
        self.swap_count: int = 0
        
        self.swap_matrix = np.array([
            [1, 0, 0, 0],
            [0, 0, 1, 0],
            [0, 1, 0, 0],
            [0, 0, 0, 1]
        ], dtype=complex)
        
    def apply_1q(self, q: int, u_1q: np.ndarray) -> None:
        site = self.pos[q]
        self.tensors[site] = _apply_1q_gate(self.tensors[site], u_1q)
        
    def _swap_sites(self, site_a: int, site_b: int) -> None:
        """Apply adjacent SWAP between site_a and site_b (where site_b == site_a + 1)."""
        new_a, new_b, _, trunc_err = _apply_2q_gate_adjacent(
            self.tensors[site_a], 
            self.tensors[site_b], 
            self.swap_matrix, 
            reverse_qubits=False, 
            max_bond=self.max_bond
        )
        self.tensors[site_a] = new_a
        self.tensors[site_b] = new_b
        self.cumulative_truncation_error += trunc_err
        self.swap_count += 1
        
        qa = self.qubit_at[site_a]
        qb = self.qubit_at[site_b]
        self.qubit_at[site_a] = qb
        self.qubit_at[site_b] = qa
        self.pos[qa] = site_b
        self.pos[qb] = site_a
        
    def apply_2q(self, q1: int, q2: int, u_2q: np.ndarray, optimize_topology: bool = True) -> None:
        """
        Apply a 2-qubit gate between logical qubits q1 and q2.
        If optimize_topology=True, route dynamically and defer unswapping.
        """
        p1 = self.pos[q1]
        p2 = self.pos[q2]
        
        if abs(p1 - p2) == 1:
            # Already adjacent on the MPS chain
            left_site = min(p1, p2)
            rev = (p1 > p2)
            new_l, new_r, _, trunc_err = _apply_2q_gate_adjacent(
                self.tensors[left_site],
                self.tensors[left_site + 1],
                u_2q,
                reverse_qubits=rev,
                max_bond=self.max_bond
            )
            self.tensors[left_site] = new_l
            self.tensors[left_site + 1] = new_r
            self.cumulative_truncation_error += trunc_err
            return
            
        if optimize_topology:
            # Route with dynamic permutation tracking (deferred unswapping)
            if p1 < p2:
                # Move p1 rightwards to p2 - 1
                for s in range(p1, p2 - 1):
                    self._swap_sites(s, s + 1)
                left_site = p2 - 1
            else:
                # Move p2 rightwards to p1 - 1
                for s in range(p2, p1 - 1):
                    self._swap_sites(s, s + 1)
                left_site = p1 - 1
                
            rev = (self.pos[q1] > self.pos[q2])
            new_l, new_r, _, trunc_err = _apply_2q_gate_adjacent(
                self.tensors[left_site],
                self.tensors[left_site + 1],
                u_2q,
                reverse_qubits=rev,
                max_bond=self.max_bond
            )
            self.tensors[left_site] = new_l
            self.tensors[left_site + 1] = new_r
            self.cumulative_truncation_error += trunc_err
            # Notice: No unswap! Virtual positions remain tracked.
        else:
            # Fallback naive routing with immediate unswap
            min_q = min(p1, p2)
            max_q = max(p1, p2)
            for step in range(min_q, max_q - 1):
                self._swap_sites(step, step + 1)
            left_site = max_q - 1
            rev = (self.pos[q1] > self.pos[q2])
            new_l, new_r, _, trunc_err = _apply_2q_gate_adjacent(
                self.tensors[left_site],
                self.tensors[left_site + 1],
                u_2q,
                reverse_qubits=rev,
                max_bond=self.max_bond
            )
            self.tensors[left_site] = new_l
            self.tensors[left_site + 1] = new_r
            self.cumulative_truncation_error += trunc_err
            for step in range(max_q - 2, min_q - 1, -1):
                self._swap_sites(step, step + 1)
                
    def align_bipartition(self, subsystem_size: int) -> None:
        """
        Hierarchical bipartite alignment: ensure all qubits in Subsystem A (q < subsystem_size)
        are placed on sites < subsystem_size, and all Subsystem B qubits (q >= subsystem_size)
        are on sites >= subsystem_size.
        
        Local permutations within A or B do not affect bipartite Schmidt spectrum across the cut bond.
        """
        n_a = subsystem_size
        while True:
            # Find any site < n_a holding a qubit >= n_a (B qubit in A region)
            invader_b_site = None
            for s in range(n_a - 1, -1, -1):
                if self.qubit_at[s] >= n_a:
                    invader_b_site = s
                    break
                    
            # Find any site >= n_a holding a qubit < n_a (A qubit in B region)
            invader_a_site = None
            for s in range(n_a, self.n):
                if self.qubit_at[s] < n_a:
                    invader_a_site = s
                    break
                    
            if invader_b_site is None or invader_a_site is None:
                # All subsystem A qubits are on left, and B qubits on right
                break
                
            # Move invader B rightwards to cut site n_a - 1
            for s in range(invader_b_site, n_a - 1):
                self._swap_sites(s, s + 1)
                
            # Move invader A leftwards to cut site n_a
            for s in range(invader_a_site, n_a, -1):
                self._swap_sites(s - 1, s)
                
            # Cross cut bond: swap site (n_a - 1) and n_a
            self._swap_sites(n_a - 1, n_a)


def _calculate_mps_bipartite_entropy(
    circuit: QuantumCircuit, 
    subsystem_size: int, 
    max_bond_dimension: int = 64,
    optimize_topology: bool = True
) -> Dict[str, Any]:
    """
    Calculate Bipartite Von Neumann Entanglement Entropy for large qubit systems (30 - 100+ qubits)
    by simulating the 1D Tensor Network Matrix Product State (MPS) chain with topology optimization
    and deferred unswap routing.
    
    Memory consumption: < 2 MB regardless of qubit count.
    """
    n = circuit.num_qubits
    n_a = subsystem_size
    n_b = n - n_a
    s_max = float(min(n_a, n_b))
    
    chain = _PermutedMPSChain(n, max_bond=max_bond_dimension)
    
    # Decompose circuit operations
    circ_clean = circuit.copy()
    circ_clean.remove_final_measurements(inplace=True)
    
    for instruction in circ_clean.data:
        op = instruction.operation
        qargs = [circ_clean.find_bit(q).index for q in instruction.qubits]
        
        if op.name in ("barrier", "measure", "delay"):
            continue
            
        if len(qargs) == 1:
            q = qargs[0]
            u_1q = Operator(op).data
            chain.apply_1q(q, u_1q)
            
        elif len(qargs) == 2:
            q1, q2 = qargs[0], qargs[1]
            u_2q = Operator(op).data
            chain.apply_2q(q1, q2, u_2q, optimize_topology=optimize_topology)
            
    # Align qubits across bipartite cut boundary with minimal cut crossings
    if optimize_topology:
        chain.align_bipartition(n_a)
    else:
        # Full restore to initial identity mapping
        for target_site in range(n):
            curr_site = chain.pos[target_site]
            for s in range(curr_site, target_site, -1):
                chain._swap_sites(s - 1, s)

    tensors = chain.tensors

    # Bring MPS into canonical form around bipartite cut bond (n_a - 1)
    # 1. Left-canonical QR sweep from site 0 to n_a - 2
    for i in range(0, n_a - 1):
        t = tensors[i]
        d_l, p, d_r = t.shape
        mat = t.reshape(d_l * p, d_r)
        q_mat, r_mat = np.linalg.qr(mat)
        tensors[i] = q_mat.reshape(d_l, p, -1)
        tensors[i + 1] = np.einsum('ij,jkl->ikl', r_mat, tensors[i + 1])
        
    # 2. Right-canonical QR sweep from site n - 1 down to n_a + 1
    for i in range(n - 1, n_a, -1):
        t = tensors[i]
        d_l, p, d_r = t.shape
        mat = t.reshape(d_l, p * d_r)
        q_mat, r_mat = np.linalg.qr(mat.T)
        tensors[i] = q_mat.T.reshape(-1, p, d_r)
        tensors[i - 1] = np.einsum('ijk,kl->ijl', tensors[i - 1], r_mat.T)
        
    # 3. Exact central bond SVD between site n_a - 1 and n_a
    t_left = tensors[n_a - 1]
    t_right = tensors[n_a]
    theta_cut = np.einsum('ijk,klm->ijlm', t_left, t_right)
    mat_cut = theta_cut.reshape(t_left.shape[0] * 2, 2 * t_right.shape[2])
    
    central_singular_values = np.linalg.svd(mat_cut, compute_uv=False)
    
    # Normalize singular values
    s_norm = np.linalg.norm(central_singular_values)
    if s_norm > 1e-14:
        central_singular_values = central_singular_values / s_norm

    # Compute Von Neumann Entanglement Entropy from central bond singular values
    probs = central_singular_values ** 2
    non_zero_probs = probs[probs > 1e-14]
    
    if len(non_zero_probs) == 0:
        s_vn = 0.0
        schmidt_rank = 1
        participation_ratio = 1.0
    else:
        non_zero_probs = non_zero_probs / np.sum(non_zero_probs)
        s_vn = float(-np.sum(non_zero_probs * np.log2(non_zero_probs)))
        schmidt_rank = int(len(non_zero_probs))
        participation_ratio = float(1.0 / np.sum(non_zero_probs ** 2))
        
    if s_vn < 1e-10:
        s_vn = 0.0
        
    entanglement_ratio = float(np.clip(s_vn / s_max, 0.0, 1.0)) if s_max > 0 else 0.0
    
    # Classify Entanglement Regime & MPS Hardness
    if s_vn < 1e-6:
        regime = "Product State"
        hardness = "Trivial (chi=1)"
    elif s_vn <= 1.0:
        regime = "Low (Area-law)"
        hardness = "Efficient (Low chi <= 16)"
    elif s_vn < (0.7 * s_max):
        regime = "Moderate Entanglement"
        hardness = "Challenging (Moderate chi <= 64)"
    else:
        regime = "Volume-law (Maximal)"
        hardness = "Exponentially Hard (Volume-law)"
        
    return {
        "num_qubits": n,
        "subsystem_a_size": n_a,
        "subsystem_b_size": n_b,
        "von_neumann_entropy": round(s_vn, 4),
        "max_possible_entropy": round(s_max, 4),
        "entanglement_ratio": round(entanglement_ratio, 4),
        "schmidt_rank": schmidt_rank,
        "participation_ratio": round(participation_ratio, 4),
        "entanglement_regime": regime,
        "mps_hardness": hardness,
        "singular_values": [round(float(v), 5) for v in central_singular_values[:16]],
        "computation_engine": "MPS Native Tensor Bond SVD",
        "truncation_error": round(chain.cumulative_truncation_error, 8),
        "routing_swaps": chain.swap_count,
        "topology_optimized": optimize_topology,
        "qubit_permutation": chain.qubit_at.copy()
    }

def calculate_bipartite_entropy(
    circuit: QuantumCircuit, 
    subsystem_size: Optional[int] = None,
    method: str = "auto",
    max_bond_dimension: int = 64,
    optimize_topology: bool = True
) -> Dict[str, Any]:
    """
    Calculate the Bipartite Von Neumann Entanglement Entropy and Schmidt decomposition metrics
    for a given quantum circuit state.
    
    Supports both Statevector SVD (for small circuits) and Native MPS Tensor Bond SVD
    (for large circuits up to 100+ qubits without memory exhaustion).
    
    Args:
        circuit (QuantumCircuit): The Qiskit quantum circuit to analyze.
        subsystem_size (Optional[int]): Number of qubits in Subsystem A (default: n // 2).
        method (str): 'auto', 'statevector', or 'mps'.
        max_bond_dimension (int): Maximum bond dimension for MPS tensor contraction.
        optimize_topology (bool): Whether to use dynamic permutation tracking and deferred unswapping.
        
    Returns:
        dict: A dictionary containing entanglement metrics and simulation hardness classification.
    """
    if not isinstance(circuit, QuantumCircuit):
        raise TypeError("Input must be a Qiskit QuantumCircuit instance.")
        
    n = circuit.num_qubits
    if n < 1:
        raise ValueError("Circuit must have at least 1 qubit.")
        
    # Handle single qubit edge case (no bipartite entanglement possible)
    if n == 1:
        return {
            "num_qubits": 1,
            "subsystem_a_size": 1,
            "subsystem_b_size": 0,
            "von_neumann_entropy": 0.0,
            "max_possible_entropy": 0.0,
            "entanglement_ratio": 0.0,
            "schmidt_rank": 1,
            "participation_ratio": 1.0,
            "entanglement_regime": "Product State",
            "mps_hardness": "Trivial (chi=1)",
            "singular_values": [1.0],
            "computation_engine": "Single Qubit Baseline",
            "truncation_error": 0.0,
            "routing_swaps": 0,
            "topology_optimized": False
        }
        
    # Determine subsystem partition size
    if subsystem_size is None:
        n_a = n // 2
    else:
        if not isinstance(subsystem_size, int):
            raise TypeError("subsystem_size must be an integer.")
        if subsystem_size < 1 or subsystem_size >= n:
            raise ValueError(f"subsystem_size must be between 1 and {n - 1}.")
        n_a = subsystem_size
        
    n_b = n - n_a
    s_max = float(min(n_a, n_b))
    
    # If method is explicitly stabilizer, use Binary Symplectic Rank engine
    if method.lower() == "stabilizer":
        from src.engine.stabilizer import StabilizerTableau, _extract_instructions_from_circuit
        num_q_stab, _, insts = _extract_instructions_from_circuit(circuit)
        tab = StabilizerTableau(num_q_stab)
        for op_name, q_idx, params, _, _ in insts:
            if op_name in ("barrier", "delay", "measure", "reset"):
                continue
            tab.apply_gate(op_name, q_idx, params)
        s_vn = calculate_stabilizer_entanglement_entropy(tab, list(range(n_a)))
        schmidt_rank = int(round(2 ** s_vn))
        participation_ratio = float(schmidt_rank)
        entanglement_ratio = float(np.clip(s_vn / s_max, 0.0, 1.0)) if s_max > 0 else 0.0
        if s_vn < 1e-6:
            regime = "Product State"
            hardness = "Trivial (chi=1)"
        elif s_vn <= 1.0:
            regime = "Low (Area-law)"
            hardness = "Efficient (Low chi <= 16)"
        elif s_vn < (0.7 * s_max):
            regime = "Moderate Entanglement"
            hardness = "Challenging (Moderate chi <= 64)"
        else:
            regime = "Volume-law (Maximal)"
            hardness = "Exponentially Hard (Volume-law)"
        return {
            "num_qubits": n,
            "subsystem_a_size": n_a,
            "subsystem_b_size": n_b,
            "von_neumann_entropy": round(s_vn, 4),
            "max_possible_entropy": round(s_max, 4),
            "entanglement_ratio": round(entanglement_ratio, 4),
            "schmidt_rank": schmidt_rank,
            "participation_ratio": round(participation_ratio, 4),
            "entanglement_regime": regime,
            "mps_hardness": hardness,
            "singular_values": [],
            "computation_engine": "Stabilizer Binary Symplectic Rank (GF(2))",
            "truncation_error": 0.0,
            "routing_swaps": 0,
            "topology_optimized": False
        }

    # If method is explicitly MPS, or if system is large (n > 22) in auto mode, use Native MPS Tensor engine
    use_mps_engine = (method.lower() in ("mps", "matrix_product_state")) or (method.lower() == "auto" and n > 22)
    
    if use_mps_engine:
        return _calculate_mps_bipartite_entropy(
            circuit, 
            n_a, 
            max_bond_dimension=max_bond_dimension,
            optimize_topology=optimize_topology
        )
        
    # Otherwise, for small systems (n <= 22), use exact Statevector SVD
    circ_clean = circuit.copy()
    circ_clean.remove_final_measurements(inplace=True)
    
    sv = Statevector.from_instruction(circ_clean)
    sv_data = np.asarray(sv.data)
    
    dim_a = 2 ** n_a
    dim_b = 2 ** n_b
    bipartite_matrix = sv_data.reshape((dim_a, dim_b))
    
    singular_values = np.linalg.svd(bipartite_matrix, compute_uv=False)
    probs = singular_values ** 2
    non_zero_probs = probs[probs > 1e-14]
    
    if len(non_zero_probs) == 0:
        s_vn = 0.0
        schmidt_rank = 1
        participation_ratio = 1.0
    else:
        non_zero_probs = non_zero_probs / np.sum(non_zero_probs)
        s_vn = float(-np.sum(non_zero_probs * np.log2(non_zero_probs)))
        schmidt_rank = int(len(non_zero_probs))
        participation_ratio = float(1.0 / np.sum(non_zero_probs ** 2))
        
    if s_vn < 1e-10:
        s_vn = 0.0
        
    entanglement_ratio = float(np.clip(s_vn / s_max, 0.0, 1.0)) if s_max > 0 else 0.0
    
    if s_vn < 1e-6:
        regime = "Product State"
        hardness = "Trivial (chi=1)"
    elif s_vn <= 1.0:
        regime = "Low (Area-law)"
        hardness = "Efficient (Low chi <= 16)"
    elif s_vn < (0.7 * s_max):
        regime = "Moderate Entanglement"
        hardness = "Challenging (Moderate chi <= 64)"
    else:
        regime = "Volume-law (Maximal)"
        hardness = "Exponentially Hard (Volume-law)"
        
    return {
        "num_qubits": n,
        "subsystem_a_size": n_a,
        "subsystem_b_size": n_b,
        "von_neumann_entropy": round(s_vn, 4),
        "max_possible_entropy": round(s_max, 4),
        "entanglement_ratio": round(entanglement_ratio, 4),
        "schmidt_rank": schmidt_rank,
        "participation_ratio": round(participation_ratio, 4),
        "entanglement_regime": regime,
        "mps_hardness": hardness,
        "singular_values": [round(float(v), 5) for v in singular_values[:16]],
        "computation_engine": "Exact Statevector SVD",
        "truncation_error": 0.0,
        "routing_swaps": 0,
        "topology_optimized": False
    }


def gf2_rank_packed(packed_matrix: np.ndarray, num_cols: Optional[int] = None) -> int:
    """
    Compute the exact rank of a bit-packed uint64 binary matrix over GF(2)
    using 64-bit word-parallel row-echelon Gaussian elimination in
    O(rows * cols * min(rows, cols) / 64) word operations.

    Args:
        packed_matrix (np.ndarray): 2D uint64 array of shape (num_rows, num_words).
        num_cols (Optional[int]): Active bit column count (defaults to num_words * 64).

    Returns:
        int: Exact matrix rank over GF(2).
    """
    mat = np.asarray(packed_matrix, dtype=np.uint64).copy()
    if mat.ndim != 2 or mat.size == 0:
        return 0

    num_rows, num_words = mat.shape
    total_cols = (num_words * 64) if num_cols is None else min(int(num_cols), num_words * 64)
    rank = 0

    for w in range(num_words):
        if rank >= num_rows:
            break
        max_bit = min(64, total_cols - (w << 6))
        if max_bit <= 0:
            break

        word_or = int(np.bitwise_or.reduce(mat[rank:, w]))
        if max_bit < 64:
            word_or &= (1 << max_bit) - 1
        if word_or == 0:
            continue

        rem_bits = word_or
        while rem_bits and rank < num_rows:
            lsb = rem_bits & -rem_bits
            rem_bits ^= lsb
            mask = np.uint64(lsb)

            pivot_candidates = np.nonzero(mat[rank:, w] & mask)[0]
            if len(pivot_candidates) == 0:
                continue
            pivot_row = rank + int(pivot_candidates[0])
            if pivot_row != rank:
                tmp = mat[rank].copy()
                mat[rank] = mat[pivot_row]
                mat[pivot_row] = tmp

            below = np.nonzero(mat[rank + 1:, w] & mask)[0]
            if len(below) > 0:
                mat[below + (rank + 1)] ^= mat[rank]
            rank += 1

    return rank


def gf2_rank(binary_matrix: np.ndarray) -> int:
    """
    Compute the exact rank of a 2D binary matrix over the finite field GF(2)
    by bit-packing rows into uint64 words and running 64-bit word-parallel
    Gaussian elimination modulo 2.

    Args:
        binary_matrix (np.ndarray): 2D binary array (entries in {0, 1}).

    Returns:
        int: Rank over GF(2).
    """
    mat = (np.asarray(binary_matrix, dtype=np.uint8) & 1)
    if mat.ndim != 2 or mat.size == 0:
        return 0

    num_rows, num_cols = mat.shape
    num_words = (num_cols + 63) // 64
    pad_cols = num_words * 64 - num_cols
    if pad_cols > 0:
        mat_padded = np.pad(mat, ((0, 0), (0, pad_cols)), mode="constant")
    else:
        mat_padded = np.ascontiguousarray(mat)

    packed = np.packbits(mat_padded, axis=1, bitorder="little").view("<u8").astype(np.uint64, copy=False)
    return gf2_rank_packed(packed, num_cols=num_cols)


def calculate_mps_entanglement_entropy(
    mps: Any,
    cut_index: Optional[int] = None
) -> float:
    """
    Calculate the bipartite Von Neumann entanglement entropy S = -sum_k p_k log2(p_k)
    (where p_k = sigma_k^2) directly from an MPS tensor chain at a specified cut bond
    in O(n * chi^3) without constructing a 2^n statevector.

    Args:
        mps (MatrixProductState): Active MatrixProductState instance.
        cut_index (Optional[int]): Bond index (0 <= cut_index <= n - 2) or subsystem A size.
            Defaults to the central cut (n // 2 - 1).

    Returns:
        float: Von Neumann entanglement entropy in bits (ebits).
    """
    from src.engine.mps import MatrixProductState

    if not isinstance(mps, MatrixProductState):
        raise TypeError("mps must be a MatrixProductState instance.")

    n = mps.num_qubits
    if n <= 1:
        return 0.0

    if cut_index is None:
        bond_idx = max(0, (n // 2) - 1)
    else:
        if not isinstance(cut_index, int):
            raise TypeError("cut_index must be an integer or None.")
        if cut_index < 0 or cut_index >= n:
            raise ValueError(f"cut_index must be between 0 and {n - 2}.")
        bond_idx = min(cut_index, n - 2)

    # Canonicalize a copy of the MPS chain toward bond_idx to guarantee exact Schmidt values
    tensors = [t.astype(np.complex128, copy=True) for t in mps.tensors]

    # Left-canonical QR sweep from site 0 to bond_idx - 1
    for i in range(0, bond_idx):
        t = tensors[i]
        d_l, p, d_r = t.shape
        q_mat, r_mat = np.linalg.qr(t.reshape(d_l * p, d_r))
        tensors[i] = q_mat.reshape(d_l, p, -1)
        tensors[i + 1] = np.einsum("ij,jkl->ikl", r_mat, tensors[i + 1])

    # Right-canonical QR sweep from site n - 1 down to bond_idx + 2
    for i in range(n - 1, bond_idx + 1, -1):
        t = tensors[i]
        d_l, p, d_r = t.shape
        q_mat, r_mat = np.linalg.qr(t.reshape(d_l, p * d_r).T)
        tensors[i] = q_mat.T.reshape(-1, p, d_r)
        tensors[i - 1] = np.einsum("ijk,kl->ijl", tensors[i - 1], r_mat.T)

    # Two-site contraction and SVD across (bond_idx, bond_idx + 1)
    t_left = tensors[bond_idx]
    t_right = tensors[bond_idx + 1]
    theta = np.einsum("ijk,klm->ijlm", t_left, t_right)
    mat_cut = theta.reshape(t_left.shape[0] * 2, 2 * t_right.shape[2])

    sigma = np.linalg.svd(mat_cut, compute_uv=False)
    s_norm = float(np.linalg.norm(sigma))
    if s_norm > 1e-14:
        sigma = sigma / s_norm

    probs = sigma ** 2
    non_zero = probs[probs > 1e-14]
    if len(non_zero) == 0:
        return 0.0
    non_zero = non_zero / np.sum(non_zero)
    s_vn = float(-np.sum(non_zero * np.log2(non_zero)))
    return 0.0 if abs(s_vn) < 1e-10 else round(s_vn, 6)


def calculate_stabilizer_entanglement_entropy(
    tableau: Any,
    partition_a_qubits: Optional[List[int]] = None
) -> float:
    """
    Calculate the exact bipartite entanglement entropy S(rho_A) for an n-qubit stabilizer
    state in O(n^3) time using the Pauli group projection formula over GF(2):
        S(rho_A) = rank_{GF(2)}(M_B) - |B|
    where M_B is the n x 2|B| binary matrix obtained by restricting the n stabilizer
    generators (rows n .. 2n - 1 of (X | Z)) to the complement subsystem B = {0..n-1} \\ A.

    Args:
        tableau (Any): StabilizerTableau instance, or a QuantumCircuit / ParsedQASMCircuit / QASM string/path.
        partition_a_qubits (Optional[List[int]]): Qubit indices in subsystem A (defaults to 0 .. n//2 - 1).

    Returns:
        float: Exact entanglement entropy in bits (ebits).
    """
    from src.engine.stabilizer import StabilizerTableau, _extract_instructions_from_circuit

    if not isinstance(tableau, StabilizerTableau):
        num_q, _, insts = _extract_instructions_from_circuit(tableau)
        tab = StabilizerTableau(num_q)
        for op_name, q_idx, params, _, _ in insts:
            if op_name in ("barrier", "delay", "measure", "reset"):
                continue
            tab.apply_gate(op_name, q_idx, params)
    else:
        tab = tableau

    n = tab.num_qubits
    if n <= 1:
        return 0.0

    if partition_a_qubits is None:
        partition_a_qubits = list(range(n // 2))

    set_a = set(int(q) for q in partition_a_qubits)
    for q in set_a:
        if q < 0 or q >= n:
            raise ValueError(f"Qubit index {q} in partition_a_qubits is out of range [0, {n - 1}].")

    b_qubits = [q for q in range(n) if q not in set_a]
    if len(set_a) == 0 or len(b_qubits) == 0:
        return 0.0

    # Restrict bit-packed stabilizer generator rows (n .. 2n - 1) to complement subsystem B.
    # Zeroing out columns in A preserves exact GF(2) rank while avoiding any uint8 unpacking.
    b_mask = np.zeros(tab.num_words, dtype=np.uint64)
    for q in b_qubits:
        b_mask[q >> 6] |= np.uint64(1) << np.uint64(q & 63)

    x_b_packed = tab.x_packed[n:2 * n] & b_mask[None, :]
    z_b_packed = tab.z_packed[n:2 * n] & b_mask[None, :]
    m_b_packed = np.hstack([x_b_packed, z_b_packed])

    r_b = gf2_rank_packed(m_b_packed)
    s_a = max(0, r_b - len(b_qubits))
    return float(s_a)
