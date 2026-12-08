import math
import os
import time
from typing import Dict, Any, Optional, Union, List, Tuple
import numpy as np
from qiskit import QuantumCircuit, transpile


_SWAP_MATRIX_FP64 = np.array([
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
], dtype=np.complex128)

_PAULI_MATRICES_MPS = {
    "I": np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128),
    "X": np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
    "Y": np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128),
    "Z": np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
}


class MatrixProductState:
    """
    Unified Mixed-Canonical Matrix Product State (MPS) tensor network engine with:
      - Open boundary conditions and exact orthogonality-center tracking (`ortho_center`)
        so every 2-qubit SVD truncation achieves globally optimal Eckart-Young-Mirsky
        rank-chi approximation and every single-qubit MCWF Kraus operator runs in O(chi^2).
      - Optional dynamic permutation tracking with deferred-unswap routing (`optimize_topology`)
        to minimize SWAP routing overhead on non-local 2-qubit gates.
      - Cumulative SVD truncation fidelity tracking (`mps_fidelity`, `cumulative_truncation_error`).
      - Mixed-precision (`fp64` / `complex128` and `fp32` / `complex64`) tensor storage.
    """

    def __init__(
        self,
        num_qubits: int,
        max_bond_dim: int = 64,
        cutoff: float = 1e-12,
        precision: str = "fp64",
        optimize_topology: bool = False
    ) -> None:
        """
        Initialize an MPS for an n-qubit system in state |0...0>.

        Args:
            num_qubits (int): Total number of qubits.
            max_bond_dim (int): Maximum allowable bond dimension (chi_max).
            cutoff (float): Singular value truncation threshold.
            precision (str): Floating-point precision ('fp64' for complex128, 'fp32' for complex64).
            optimize_topology (bool): If True, defer unswapping after non-adjacent 2-qubit gates
                using virtual qubit permutation tracking (`qubit_at` / `pos`).

        Raises:
            TypeError: If types of arguments are invalid.
            ValueError: If parameters are outside acceptable operational bounds.
        """
        if not isinstance(num_qubits, int) or isinstance(num_qubits, bool):
            raise TypeError("num_qubits must be an integer.")
        if num_qubits < 1:
            raise ValueError("num_qubits must be at least 1.")
        if not isinstance(max_bond_dim, int) or isinstance(max_bond_dim, bool):
            raise TypeError("max_bond_dim must be an integer.")
        if max_bond_dim < 1:
            raise ValueError("max_bond_dim must be at least 1.")
        if not isinstance(cutoff, (int, float)) or isinstance(cutoff, bool):
            raise TypeError("cutoff must be a real number.")
        if cutoff < 0.0:
            raise ValueError("cutoff must be non-negative.")

        prec_norm = str(precision).lower().strip()
        if prec_norm not in ("fp64", "fp32", "double", "single", "complex128", "complex64"):
            raise ValueError(f"Unsupported precision '{precision}'. Must be 'fp64' or 'fp32'.")

        self.num_qubits: int = num_qubits
        self.max_bond_dim: int = max_bond_dim
        self.cutoff: float = float(cutoff)
        self.precision: str = "fp32" if prec_norm in ("fp32", "single", "complex64") else "fp64"
        self.dtype = np.complex64 if self.precision == "fp32" else np.complex128
        self.optimize_topology: bool = bool(optimize_topology)

        # Tensor chain: each tensor has shape (d_left, 2, d_right)
        # Initialized to product state |0...0> (left- and right-isometric everywhere)
        self.tensors: List[np.ndarray] = []
        for _ in range(num_qubits):
            site_t = np.zeros((1, 2, 1), dtype=self.dtype)
            site_t[0, 0, 0] = 1.0 + 0.0j
            self.tensors.append(site_t)

        # Mixed-canonical orthogonality center: tensors < center are left-isometric,
        # tensors > center are right-isometric.
        self.ortho_center: Optional[int] = 0

        # Virtual qubit-to-site permutation maps (identity unless optimize_topology=True)
        self.qubit_at: List[int] = list(range(num_qubits))  # physical site -> logical qubit
        self.pos: List[int] = list(range(num_qubits))       # logical qubit -> physical site

        # Track normalized singular value spectrum on each internal bond (0 .. num_qubits - 2)
        self.bond_singular_values: List[np.ndarray] = [
            np.ones(1, dtype=np.float64) for _ in range(max(0, num_qubits - 1))
        ]

        self.mps_fidelity: float = 1.0
        self.cumulative_truncation_error: float = 0.0
        self.max_active_bond_dim: int = 1
        self.swap_count: int = 0
        self.pauli_jump_count: int = 0

    def copy(self) -> "MatrixProductState":
        """Create an independent deep copy of this MPS chain."""
        clone = MatrixProductState(
            self.num_qubits,
            max_bond_dim=self.max_bond_dim,
            cutoff=self.cutoff,
            precision=self.precision,
            optimize_topology=self.optimize_topology,
        )
        clone.tensors = [t.copy() for t in self.tensors]
        clone.ortho_center = self.ortho_center
        clone.qubit_at = self.qubit_at.copy()
        clone.pos = self.pos.copy()
        clone.bond_singular_values = [s.copy() for s in self.bond_singular_values]
        clone.mps_fidelity = self.mps_fidelity
        clone.cumulative_truncation_error = self.cumulative_truncation_error
        clone.max_active_bond_dim = self.max_active_bond_dim
        clone.swap_count = self.swap_count
        clone.pauli_jump_count = self.pauli_jump_count
        return clone

    @property
    def memory_bytes(self) -> int:
        """Total memory footprint of all MPS site tensors in bytes."""
        return sum(int(t.nbytes) for t in self.tensors)

    # =========================================================================
    # Mixed-Canonical Form & Orthogonality Center Management
    # =========================================================================

    def _left_canonicalize_site(self, site: int) -> None:
        """Push orthogonality center one step right: site -> site + 1 via thin QR."""
        t = self.tensors[site]
        d_l, p, d_r = t.shape
        q_mat, r_mat = np.linalg.qr(t.reshape(d_l * p, d_r))
        new_bond = q_mat.shape[1]
        self.tensors[site] = q_mat.reshape(d_l, p, new_bond).astype(self.dtype, copy=False)
        self.tensors[site + 1] = np.einsum("ij,jkl->ikl", r_mat, self.tensors[site + 1]).astype(
            self.dtype, copy=False
        )

    def _right_canonicalize_site(self, site: int) -> None:
        """Push orthogonality center one step left: site -> site - 1 via thin LQ (QR on transpose)."""
        t = self.tensors[site]
        d_l, p, d_r = t.shape
        q_mat, r_mat = np.linalg.qr(t.reshape(d_l, p * d_r).T)
        new_bond = q_mat.shape[1]
        self.tensors[site] = q_mat.T.reshape(new_bond, p, d_r).astype(self.dtype, copy=False)
        self.tensors[site - 1] = np.einsum("ijk,kl->ijl", self.tensors[site - 1], r_mat.T).astype(
            self.dtype, copy=False
        )

    def move_orthogonality_center(self, target_site: int) -> None:
        """
        Shift the mixed-canonical orthogonality center to `target_site` in
        O(|target_site - ortho_center| * chi^3) time using local QR/LQ sweeps.

        After this call:
          - tensors[0 .. target_site - 1] are left-isometric
          - tensors[target_site + 1 .. n - 1] are right-isometric
          - ||tensors[target_site]||_F equals the exact global state norm ||psi||_2
        """
        if not (0 <= target_site < self.num_qubits):
            raise IndexError(
                f"target_site {target_site} out of bounds for {self.num_qubits}-qubit MPS."
            )
        if self.num_qubits == 1:
            self.ortho_center = 0
            return

        if self.ortho_center is None:
            for i in range(0, target_site):
                self._left_canonicalize_site(i)
            for i in range(self.num_qubits - 1, target_site, -1):
                self._right_canonicalize_site(i)
            self.ortho_center = target_site
            return

        curr = self.ortho_center
        if curr < target_site:
            for i in range(curr, target_site):
                self._left_canonicalize_site(i)
        elif curr > target_site:
            for i in range(curr, target_site, -1):
                self._right_canonicalize_site(i)
        self.ortho_center = target_site

    def bond_schmidt_spectrum(self, bond_idx: int) -> np.ndarray:
        """
        Compute the exact normalized Schmidt singular values across internal bond
        (bond_idx, bond_idx + 1) by shifting the orthogonality center to bond_idx
        and performing a single 2-site SVD in O(chi^3) without copying the full chain.
        """
        if self.num_qubits <= 1:
            return np.ones(1, dtype=np.float64)
        if not (0 <= bond_idx <= self.num_qubits - 2):
            raise ValueError(f"bond_idx must be between 0 and {self.num_qubits - 2}.")

        self.move_orthogonality_center(bond_idx)
        t_left = self.tensors[bond_idx].astype(np.complex128, copy=False)
        t_right = self.tensors[bond_idx + 1].astype(np.complex128, copy=False)
        theta = np.einsum("ijk,klm->ijlm", t_left, t_right)
        mat_cut = theta.reshape(t_left.shape[0] * 2, 2 * t_right.shape[2])
        sigma = np.linalg.svd(mat_cut, compute_uv=False)
        s_norm = float(np.linalg.norm(sigma))
        if s_norm > 1e-14:
            sigma = sigma / s_norm
        self.bond_singular_values[bond_idx] = np.asarray(sigma, dtype=np.float64).copy()
        return sigma

    # =========================================================================
    # Unitary Gate Evolution & Deferred-Unswap Topology Routing
    # =========================================================================

    def apply_1q(self, qubit: int, u_matrix: np.ndarray) -> None:
        """
        Apply a single-qubit unitary gate to logical qubit `qubit`.
        Unitary 1-qubit contractions preserve both left- and right-isometry, so
        the orthogonality center remains valid without QR sweeps.
        """
        if not (0 <= qubit < self.num_qubits):
            raise IndexError(f"Qubit index {qubit} is out of bounds for {self.num_qubits}-qubit MPS.")
        if u_matrix.shape != (2, 2):
            raise ValueError(f"u_matrix must have shape (2, 2), got {u_matrix.shape}.")

        site = self.pos[qubit]
        u_cast = np.asarray(u_matrix, dtype=self.dtype)
        self.tensors[site] = np.einsum("is,lsr->lir", u_cast, self.tensors[site]).astype(
            self.dtype, copy=False
        )

    def apply_1q_gate(self, qubit: int, u_matrix: np.ndarray) -> None:
        """Alias for apply_1q."""
        self.apply_1q(qubit, u_matrix)

    def apply_pauli(self, qubit: int, pauli: str) -> None:
        """Apply a single-qubit Pauli operator ('I', 'X', 'Y', 'Z') to logical qubit `qubit`."""
        ch = str(pauli).upper().strip()
        if ch == "I" or not ch:
            return
        if ch not in _PAULI_MATRICES_MPS:
            raise ValueError(f"Unsupported Pauli operator '{pauli}'. Expected 'I', 'X', 'Y', or 'Z'.")
        self.apply_1q(qubit, _PAULI_MATRICES_MPS[ch])

    def apply_2q_adjacent(
        self,
        site_l: int,
        site_r: int,
        u_4x4: np.ndarray,
        reverse: bool = False
    ) -> None:
        """
        Apply a 2-qubit unitary gate to two adjacent physical sites (site_l, site_l + 1)
        in exact mixed-canonical form with SVD truncation and fidelity tracking.

        Moves the orthogonality center to site_l (if not already at site_l or site_r)
        prior to contraction, ensuring optimal global Schmidt truncation, and leaves
        the orthogonality center at site_r.
        """
        if site_r != site_l + 1:
            raise ValueError(f"Sites must be adjacent: site_l={site_l}, site_r={site_r}.")
        if u_4x4.shape != (4, 4):
            raise ValueError(f"u_4x4 must have shape (4, 4), got {u_4x4.shape}.")

        # Position orthogonality center onto the active 2-site block for exact global SVD truncation
        if self.ortho_center not in (site_l, site_r):
            self.move_orthogonality_center(site_l)

        # Qiskit basis ordering: |q1 q0>, reshaped to (q1_out, q0_out, q1_in, q0_in)
        u_reshaped = np.asarray(u_4x4, dtype=self.dtype).reshape(2, 2, 2, 2)

        tensor_l = self.tensors[site_l]  # shape (l, 2, m)
        tensor_r = self.tensors[site_r]  # shape (m, 2, r)

        # Two-site contraction over bond m: lcdr = sum_m (lcm * mdr)
        theta = np.einsum("lcm,mdr->lcdr", tensor_l, tensor_r)

        if not reverse:
            theta_prime = np.einsum("badc,lcdr->labr", u_reshaped, theta)
        else:
            theta_prime = np.einsum("badc,ldcr->lbar", u_reshaped, theta)

        l_dim = theta_prime.shape[0]
        r_dim = theta_prime.shape[3]
        m_matrix = theta_prime.reshape(l_dim * 2, 2 * r_dim)

        u_svd, s_svd, vh_svd = np.linalg.svd(m_matrix, full_matrices=False)

        # Spectral truncation and globally optimal fidelity calculation
        s_sq = (s_svd.astype(np.float64)) ** 2
        s_sum = float(np.sum(s_sq))
        sigma_sq = (s_sq / s_sum) if s_sum > 0.0 else s_sq

        cutoff_threshold = self.cutoff ** 2
        num_above_cutoff = int(np.sum(sigma_sq >= cutoff_threshold))
        chi = min(self.max_bond_dim, max(1, num_above_cutoff))

        eps_step = float(np.sum(sigma_sq[chi:])) if len(sigma_sq) > chi else 0.0
        eps_step = max(0.0, min(1.0, eps_step))

        self.mps_fidelity = float(max(0.0, min(1.0, self.mps_fidelity * (1.0 - eps_step))))
        self.cumulative_truncation_error = float(1.0 - self.mps_fidelity)
        self.max_active_bond_dim = max(self.max_active_bond_dim, chi)

        u_trunc = u_svd[:, :chi]
        s_trunc = s_svd[:chi]
        vh_trunc = vh_svd[:chi, :]

        # Renormalize truncated singular values (preserves unit norm in mixed-canonical form)
        s_trunc_norm = float(np.linalg.norm(s_trunc))
        if s_trunc_norm > 0.0:
            s_trunc = s_trunc / s_trunc_norm

        if 0 <= site_l < len(self.bond_singular_values):
            self.bond_singular_values[site_l] = np.asarray(s_trunc, dtype=np.float64).copy()

        # u_trunc is left-isometric; singular values sit on site_r -> orthogonality center = site_r
        self.tensors[site_l] = u_trunc.reshape(l_dim, 2, chi).astype(self.dtype, copy=False)
        self.tensors[site_r] = (s_trunc[:, None] * vh_trunc).reshape(chi, 2, r_dim).astype(
            self.dtype, copy=False
        )
        self.ortho_center = site_r

    def _swap_sites(self, site_a: int, site_b: int) -> None:
        """Apply an adjacent physical SWAP between site_a and site_b (site_b == site_a + 1)."""
        self.apply_2q_adjacent(site_a, site_b, _SWAP_MATRIX_FP64, reverse=False)
        self.swap_count += 1
        qa = self.qubit_at[site_a]
        qb = self.qubit_at[site_b]
        self.qubit_at[site_a] = qb
        self.qubit_at[site_b] = qa
        self.pos[qa] = site_b
        self.pos[qb] = site_a

    def apply_2q(
        self,
        q0: int,
        q1: int,
        u_4x4: np.ndarray,
        optimize_topology: Optional[bool] = None
    ) -> None:
        """
        Apply a 2-qubit unitary gate across arbitrary logical qubits (q0, q1).

        When `optimize_topology` is False (default), performs forward SWAP routing,
        contracts the 2-qubit gate, and reverses the SWAP chain to preserve identity
        site ordering. When `optimize_topology` is True, defers unswapping and updates
        virtual permutation maps (`qubit_at`, `pos`), cutting SWAP overhead by up to 50%.
        """
        if not (0 <= q0 < self.num_qubits) or not (0 <= q1 < self.num_qubits):
            raise IndexError(f"Qubit indices ({q0}, {q1}) out of bounds for {self.num_qubits}-qubit MPS.")
        if q0 == q1:
            raise ValueError(f"Cannot apply 2-qubit gate on identical qubit index {q0}.")

        defer_unswap = self.optimize_topology if optimize_topology is None else bool(optimize_topology)
        p0 = self.pos[q0]
        p1 = self.pos[q1]

        if abs(p0 - p1) == 1:
            left_site = min(p0, p1)
            self.apply_2q_adjacent(left_site, left_site + 1, u_4x4, reverse=(p0 > p1))
            return

        if defer_unswap:
            # Move the leftmost logical qubit rightwards until adjacent to the rightmost
            if p0 < p1:
                for s in range(p0, p1 - 1):
                    self._swap_sites(s, s + 1)
                left_site = p1 - 1
            else:
                for s in range(p1, p0 - 1):
                    self._swap_sites(s, s + 1)
                left_site = p0 - 1
            rev = self.pos[q0] > self.pos[q1]
            self.apply_2q_adjacent(left_site, left_site + 1, u_4x4, reverse=rev)
            return

        # Immediate-unswap SWAP routing preserving identity site ordering
        if p0 < p1:
            for s in range(p0, p1 - 1):
                self._swap_sites(s, s + 1)
            self.apply_2q_adjacent(p1 - 1, p1, u_4x4, reverse=False)
            for s in range(p1 - 2, p0 - 1, -1):
                self._swap_sites(s, s + 1)
        else:
            for s in range(p0 - 1, p1, -1):
                self._swap_sites(s, s + 1)
            self.apply_2q_adjacent(p1, p1 + 1, u_4x4, reverse=True)
            for s in range(p1 + 1, p0):
                self._swap_sites(s, s + 1)

    def apply_2q_gate(self, q0: int, q1: int, u_4x4: np.ndarray) -> None:
        """Alias for apply_2q."""
        self.apply_2q(q0, q1, u_4x4)

    def align_bipartition(self, subsystem_size: int) -> None:
        """
        Move all logical qubits in Subsystem A (q < subsystem_size) onto physical sites
        < subsystem_size and Subsystem B qubits (q >= subsystem_size) onto physical sites
        >= subsystem_size with minimal cut crossings.
        """
        n_a = int(subsystem_size)
        if n_a <= 0 or n_a >= self.num_qubits:
            return
        while True:
            invader_b_site = None
            for s in range(n_a - 1, -1, -1):
                if self.qubit_at[s] >= n_a:
                    invader_b_site = s
                    break

            invader_a_site = None
            for s in range(n_a, self.num_qubits):
                if self.qubit_at[s] < n_a:
                    invader_a_site = s
                    break

            if invader_b_site is None or invader_a_site is None:
                break

            for s in range(invader_b_site, n_a - 1):
                self._swap_sites(s, s + 1)
            for s in range(invader_a_site, n_a, -1):
                self._swap_sites(s - 1, s)
            self._swap_sites(n_a - 1, n_a)

    def restore_canonical_order(self) -> None:
        """Restore virtual qubit permutation back to identity mapping (pos[q] == q)."""
        for target_site in range(self.num_qubits):
            curr_site = self.pos[target_site]
            for s in range(curr_site, target_site, -1):
                self._swap_sites(s - 1, s)

    # =========================================================================
    # O(chi^2) Local Stochastic MCWF Noise Operations (Mixed-Canonical Center)
    # =========================================================================

    def apply_amplitude_damping_mcwf(
        self,
        qubit: int,
        gamma: float,
        rng: np.random.Generator
    ) -> bool:
        """
        Apply stochastic MCWF amplitude damping (K1 jump or K0 no-jump drift) directly
        onto the local site tensor at the orthogonality center in O(chi^2) time without
        increasing bond dimension.

        Returns:
            bool: True if a spontaneous emission jump (K1) occurred, False for no-jump drift (K0).
        """
        gamma = min(1.0, max(0.0, float(gamma)))
        if gamma <= 0.0:
            return False

        site = self.pos[qubit]
        self.move_orthogonality_center(site)

        t = self.tensors[site]
        p_one = float(np.sum(np.abs(t[:, 1, :]) ** 2))
        p_jump = min(1.0, max(0.0, gamma * p_one))
        r = float(rng.random())

        if r < p_jump and p_one > 1e-15:
            # K1 jump branch: |1> -> |0>, zero |1>, renormalize locally
            new_t = np.zeros_like(t)
            new_t[:, 0, :] = t[:, 1, :] / math.sqrt(p_one)
            self.tensors[site] = new_t.astype(self.dtype, copy=False)
            self.pauli_jump_count += 1
            return True

        # K0 no-jump drift branch: scale |1> by sqrt(1 - gamma) and renormalize locally
        new_t = t.copy()
        new_t[:, 1, :] *= math.sqrt(max(0.0, 1.0 - gamma))
        norm = float(np.linalg.norm(new_t))
        if norm > 1e-15:
            new_t /= norm
        self.tensors[site] = new_t.astype(self.dtype, copy=False)
        return False

    def apply_stochastic_gate_noise(
        self,
        target_qubits: List[int],
        traj_model: Any,
        rng: np.random.Generator
    ) -> None:
        """
        Apply MCWF physical decoherence (T1 amplitude damping, T2 pure dephasing,
        and 1Q/2Q depolarizing Pauli jumps) locally in O(chi^2) onto the MPS chain.
        """
        from src.engine.noise import sample_pauli_error, sample_pauli_error_2q

        if len(target_qubits) == 1:
            q = target_qubits[0]
            props = traj_model.get_qubit_properties(q)
            t1 = float(props.get("T1_s", traj_model.t1))
            t2 = float(props.get("T2_s", traj_model.t2))
            p_1q = float(props.get("single_qubit_gate_error", traj_model.gate_error_1q))

            gamma = 1.0 - math.exp(-traj_model.gate_time_1q / t1) if t1 > 0 else 1.0
            self.apply_amplitude_damping_mcwf(q, gamma, rng)

            eff_t2 = min(t2, 2.0 * t1)
            if 0.0 < eff_t2 < 2.0 * t1:
                rate_phi = (1.0 / eff_t2) - (1.0 / (2.0 * t1))
                t_phi = 1.0 / rate_phi if rate_phi > 0 else float("inf")
                p_phase = 0.5 * (1.0 - math.exp(-traj_model.gate_time_1q / t_phi))
                if float(rng.random()) < p_phase:
                    self.apply_pauli(q, "Z")
                    self.pauli_jump_count += 1

            p_jump = sample_pauli_error(p_1q, rng)
            if p_jump:
                self.apply_pauli(q, p_jump)
                self.pauli_jump_count += 1

        elif len(target_qubits) == 2:
            q0, q1 = target_qubits[0], target_qubits[1]
            p_2q = traj_model.get_two_qubit_gate_error(q0, q1)

            for q in (q0, q1):
                props = traj_model.get_qubit_properties(q)
                t1 = float(props.get("T1_s", traj_model.t1))
                t2 = float(props.get("T2_s", traj_model.t2))
                gamma = 1.0 - math.exp(-traj_model.gate_time_2q / t1) if t1 > 0 else 1.0
                self.apply_amplitude_damping_mcwf(q, gamma, rng)

                eff_t2 = min(t2, 2.0 * t1)
                if 0.0 < eff_t2 < 2.0 * t1:
                    rate_phi = (1.0 / eff_t2) - (1.0 / (2.0 * t1))
                    t_phi = 1.0 / rate_phi if rate_phi > 0 else float("inf")
                    p_phase = 0.5 * (1.0 - math.exp(-traj_model.gate_time_2q / t_phi))
                    if float(rng.random()) < p_phase:
                        self.apply_pauli(q, "Z")
                        self.pauli_jump_count += 1

            p_pair = sample_pauli_error_2q(p_2q, rng)
            if p_pair:
                if p_pair[0] != "I":
                    self.apply_pauli(q0, p_pair[0])
                    self.pauli_jump_count += 1
                if p_pair[1] != "I":
                    self.apply_pauli(q1, p_pair[1])
                    self.pauli_jump_count += 1

    # =========================================================================
    # Statevector Contraction & O(n * chi^2) Right-Canonical Sampling
    # =========================================================================

    def to_statevector(self) -> np.ndarray:
        """
        Contract all MPS tensors into an exact full statevector in Qiskit little-endian
        basis ordering (q_{n-1}, ..., q_1, q_0), automatically accounting for any
        active deferred-unswap permutation without applying extra SWAP gates.
        """
        if self.num_qubits > 24:
            raise MemoryError(
                f"Direct statevector contraction for {self.num_qubits} qubits requires "
                f"excessive memory. Use tensor network contraction or sampling methods."
            )

        curr = self.tensors[0]  # shape (1, 2, r1)
        for k in range(1, self.num_qubits):
            next_t = self.tensors[k]  # shape (rk, 2, rk+1)
            curr = np.tensordot(curr, next_t, axes=(-1, 0))

        # Resulting shape is (1, 2, 2, ..., 2, 1) -> axis k holds logical qubit qubit_at[k]
        curr = np.squeeze(curr, axis=(0, -1))
        if self.num_qubits == 1:
            return curr.flatten()

        # Permute physical site axes so logical qubits appear in Qiskit order (n-1, ..., 1, 0)
        perm = tuple(self.pos[q] for q in range(self.num_qubits - 1, -1, -1))
        curr_transposed = np.transpose(curr, perm)
        return curr_transposed.flatten()

    def get_probabilities(self) -> np.ndarray:
        """Compute full probability distribution vector of length 2^n from MPS."""
        sv = self.to_statevector()
        probs = np.abs(sv) ** 2
        p_sum = float(np.sum(probs))
        if p_sum > 0.0:
            probs = probs / p_sum
        return probs

    def sample_single_shot(self, rng: np.random.Generator) -> str:
        """
        Sample a single exact computational-basis measurement bitstring in O(n * chi^2)
        using right-canonical form centered at site 0 (no 2^n expansion).
        """
        self.move_orthogonality_center(0)
        v_left = np.ones((1,), dtype=self.dtype)
        logical_bits = ["0"] * self.num_qubits

        for k in range(self.num_qubits):
            tk = self.tensors[k]
            v0 = v_left @ tk[:, 0, :]
            v1 = v_left @ tk[:, 1, :]
            w0 = float(np.real(np.vdot(v0, v0)))
            w1 = float(np.real(np.vdot(v1, v1)))
            w_tot = w0 + w1
            p0 = w0 / w_tot if w_tot > 0.0 else 0.5
            q_logical = self.qubit_at[k]
            if float(rng.random()) < p0:
                logical_bits[q_logical] = "0"
                norm0 = float(np.linalg.norm(v0))
                v_left = v0 / norm0 if norm0 > 0.0 else v0
            else:
                logical_bits[q_logical] = "1"
                norm1 = float(np.linalg.norm(v1))
                v_left = v1 / norm1 if norm1 > 0.0 else v1

        return "".join(reversed(logical_bits))

    def sample_counts(self, shots: int = 1024, seed: Optional[int] = None) -> Dict[str, int]:
        """
        Sample projective measurement outcomes from the MPS quantum state.

        Uses exact probability-vector sampling for n <= 20 and O(n * chi^2)
        right-canonical sequential chain sampling for n > 20.
        """
        rng = np.random.default_rng(seed)
        if self.num_qubits <= 20:
            probs = self.get_probabilities()
            samples = rng.choice(len(probs), size=shots, p=probs)
            counts: Dict[str, int] = {}
            for s in samples:
                bs = f"{int(s):0{self.num_qubits}b}"
                counts[bs] = counts.get(bs, 0) + 1
            return counts

        # Right-canonical sequential chain sampling O(n * chi^2) per shot for n > 20
        self.move_orthogonality_center(0)
        counts = {}
        for _ in range(shots):
            bs = self.sample_single_shot(rng)
            counts[bs] = counts.get(bs, 0) + 1
        return counts


def _resolve_mps_noise_model(
    noise_level: str = "none",
    noise_model: Any = None,
    num_qubits: int = 1
) -> Optional[Any]:
    """Resolve an optional TrajectoryNoiseModel for Noisy MPS Trajectories."""
    from src.engine.noise import TrajectoryNoiseModel, get_trajectory_noise_model

    if isinstance(noise_model, TrajectoryNoiseModel):
        return noise_model
    if noise_model is not None and hasattr(noise_model, "to_trajectory_noise_model"):
        return noise_model.to_trajectory_noise_model(active_qubits=list(range(num_qubits)))
    if isinstance(noise_model, str) and noise_model.strip().lower() not in ("none", ""):
        return get_trajectory_noise_model(noise_model)

    lvl = str(noise_level or "none").strip().lower()
    if lvl in ("none", ""):
        if noise_model is not None:
            return get_trajectory_noise_model("low")
        return None
    if lvl.startswith("physical:"):
        return get_trajectory_noise_model("low")
    return get_trajectory_noise_model(lvl)


def simulate_mps(
    circuit: Any,
    bond_dimension: int = 64,
    cutoff: float = 1e-12,
    shots: int = 1024,
    seed: Optional[int] = None,
    precision: str = "fp64",
    max_bond_dim: Optional[int] = None,
    optimize_topology: bool = False,
    noise_level: str = "none",
    noise_model: Any = None
) -> Dict[str, Any]:
    """
    Execute quantum circuit simulation using the unified mixed-canonical Matrix Product
    State (MPS) engine, supporting deferred-unswap routing, SVD truncation fidelity tracking,
    mixed-precision emulation, and stochastic MCWF Noisy MPS Trajectories.

    Args:
        circuit: Qiskit QuantumCircuit, ParsedQASMCircuit, or OpenQASM 2.0 path/string.
        bond_dimension (int): Maximum bond dimension for SVD truncation.
        cutoff (float): SVD truncation cutoff threshold.
        shots (int): Number of projective measurement shots / noisy MPS trajectories.
        seed (Optional[int]): Random seed for sampling / stochastic jumps.
        precision (str): Floating-point precision ('fp64' or 'fp32').
        max_bond_dim (Optional[int]): Optional alias for bond_dimension.
        optimize_topology (bool): Enable deferred-unswap virtual permutation routing.
        noise_level (str): Optional NISQ noise preset ('none', 'low', 'medium', 'high').
        noise_model (Any): Optional TrajectoryNoiseModel or PhysicalNoiseModel.

    Returns:
        Dict[str, Any]: Simulation results containing counts, fidelity, bond dimension,
            observables, entanglement entropy, and latency.
    """
    if max_bond_dim is not None:
        bond_dimension = max_bond_dim
    # Resolve circuit input
    qc: Optional[QuantumCircuit] = None
    if isinstance(circuit, str):
        from src.engine.parser import load_qasm, parse_qasm
        if os.path.exists(circuit) or circuit.lower().endswith(".qasm"):
            parsed = load_qasm(circuit)
        else:
            parsed = parse_qasm(circuit)
        qc = parsed.to_quantum_circuit()
    elif hasattr(circuit, "to_quantum_circuit"):
        qc = circuit.to_quantum_circuit()
    elif isinstance(circuit, QuantumCircuit):
        qc = circuit
    else:
        raise TypeError("circuit must be a QuantumCircuit, ParsedQASMCircuit, or QASM file path.")

    num_qubits = qc.num_qubits
    if num_qubits < 1:
        raise ValueError("Circuit must have at least 1 qubit.")

    circ_clean = qc.copy()
    if len(circ_clean.clbits) > 0:
        circ_clean.remove_final_measurements(inplace=True)

    basis_gates = [
        "h", "x", "y", "z", "s", "t", "rx", "ry", "rz",
        "cx", "cz", "swap", "u", "u1", "u2", "u3", "p", "sx", "id",
    ]
    tqc = transpile(
        circ_clean,
        basis_gates=basis_gates,
        optimization_level=0,
        translation_method="translator",
        seed_transpiler=(seed if isinstance(seed, int) else 42),
    )

    # Pre-extract gate matrices once across all shots/trajectories
    parsed_ops: List[Tuple[List[int], np.ndarray]] = []
    for inst in tqc.data:
        op = inst.operation
        if op.name in ("barrier", "measure", "id", "delay"):
            continue
        q_indices = [tqc.find_bit(q).index for q in inst.qubits]
        try:
            mat = op.to_matrix()
        except Exception:
            continue
        if len(q_indices) in (1, 2):
            parsed_ops.append((q_indices, mat))

    traj_model = _resolve_mps_noise_model(noise_level, noise_model, num_qubits)

    from src.engine.entanglement import calculate_mps_entanglement_entropy
    from src.engine.observables import expectation_mps, evaluate_hamiltonian

    if traj_model is None:
        mps = MatrixProductState(
            num_qubits,
            max_bond_dim=bond_dimension,
            cutoff=cutoff,
            precision=precision,
            optimize_topology=optimize_topology,
        )

        t0 = time.perf_counter()
        for q_indices, mat in parsed_ops:
            if len(q_indices) == 1:
                mps.apply_1q(q_indices[0], mat)
            elif len(q_indices) == 2:
                mps.apply_2q(q_indices[0], q_indices[1], mat)
        latency = time.perf_counter() - t0

        bipartite_entropy_ebits = calculate_mps_entanglement_entropy(mps)
        if num_qubits == 1:
            end_to_end_zz = expectation_mps(mps, "Z")
            ising_energy = -end_to_end_zz
        else:
            zz_end_str = "Z" + ("I" * (num_qubits - 2)) + "Z"
            end_to_end_zz = expectation_mps(mps, zz_end_str)
            weight = -1.0 / float(num_qubits - 1)
            ising_terms = [
                (("I" * i) + "ZZ" + ("I" * (num_qubits - 2 - i)), weight)
                for i in range(num_qubits - 1)
            ]
            ising_energy = evaluate_hamiltonian(mps, ising_terms)

        probs = mps.get_probabilities() if num_qubits <= 20 else None
        counts = mps.sample_counts(shots=shots, seed=seed)
        sv = mps.to_statevector() if num_qubits <= 16 else None

        return {
            "success": True,
            "qubits": num_qubits,
            "latency": latency,
            "mean_latency": latency,
            "median_latency": latency,
            "std_latency": 0.0,
            "runs_count": 1,
            "counts": counts,
            "probabilities": probs,
            "statevector": sv,
            "mps": mps,
            "mps_state": mps,
            "mps_fidelity": mps.mps_fidelity,
            "cumulative_truncation_error": mps.cumulative_truncation_error,
            "max_active_bond_dim": mps.max_active_bond_dim,
            "swap_count": mps.swap_count,
            "topology_optimized": optimize_topology,
            "bipartite_entropy_ebits": float(bipartite_entropy_ebits),
            "bipartite_entanglement_entropy_ebits": float(bipartite_entropy_ebits),
            "end_to_end_zz_expectation": float(end_to_end_zz),
            "zz_correlation_expectation": float(end_to_end_zz),
            "ising_energy_expectation": float(ising_energy),
            "pauli_jump_count": 0,
            "noise_level": "none",
            "method": "mps",
            "precision": mps.precision,
            "dtype": str(mps.dtype),
            "memory_bytes": mps.memory_bytes,
            "bond_dimension": bond_dimension,
            "cutoff": cutoff,
            "shots": shots,
            "error": None,
        }

    # Noisy MPS Trajectories (MCWF on Mixed-Canonical MPS, O(shots * n * chi^3))
    rng = np.random.default_rng(seed)
    counts: Dict[str, int] = {}
    total_jumps = 0
    fidelities: List[float] = []
    max_bond_seen = 1
    total_swaps = 0
    last_mps: Optional[MatrixProductState] = None

    # Pre-build Ising Hamiltonian terms for trajectory-averaged observable estimation
    if num_qubits == 1:
        zz_end_str = "Z"
        ising_terms = [("Z", -1.0)]
    else:
        zz_end_str = "Z" + ("I" * (num_qubits - 2)) + "Z"
        weight = -1.0 / float(num_qubits - 1)
        ising_terms = [
            (("I" * i) + "ZZ" + ("I" * (num_qubits - 2 - i)), weight)
            for i in range(num_qubits - 1)
        ]

    # Sample up to 32 trajectories for ensemble observable/entropy averages to keep cost bounded
    obs_stride = max(1, shots // 32)
    zz_samples: List[float] = []
    ising_samples: List[float] = []
    ent_samples: List[float] = []

    t0 = time.perf_counter()
    for shot_idx in range(shots):
        mps_traj = MatrixProductState(
            num_qubits,
            max_bond_dim=bond_dimension,
            cutoff=cutoff,
            precision=precision,
            optimize_topology=optimize_topology,
        )
        for q_indices, mat in parsed_ops:
            if len(q_indices) == 1:
                mps_traj.apply_1q(q_indices[0], mat)
            elif len(q_indices) == 2:
                mps_traj.apply_2q(q_indices[0], q_indices[1], mat)
            mps_traj.apply_stochastic_gate_noise(q_indices, traj_model, rng)

        if shot_idx % obs_stride == 0:
            zz_samples.append(expectation_mps(mps_traj, zz_end_str))
            ising_samples.append(evaluate_hamiltonian(mps_traj, ising_terms))
            ent_samples.append(calculate_mps_entanglement_entropy(mps_traj))

        raw_bs = mps_traj.sample_single_shot(rng)
        noisy_bs = traj_model.apply_readout_error(raw_bs, rng)
        counts[noisy_bs] = counts.get(noisy_bs, 0) + 1

        total_jumps += mps_traj.pauli_jump_count
        fidelities.append(mps_traj.mps_fidelity)
        max_bond_seen = max(max_bond_seen, mps_traj.max_active_bond_dim)
        total_swaps = mps_traj.swap_count
        last_mps = mps_traj

    latency = time.perf_counter() - t0
    assert last_mps is not None

    mean_mps_fidelity = float(np.mean(fidelities)) if fidelities else 1.0
    mean_ent = float(np.mean(ent_samples)) if ent_samples else 0.0
    mean_zz = float(np.mean(zz_samples)) if zz_samples else 0.0
    mean_ising = float(np.mean(ising_samples)) if ising_samples else 0.0

    # Compute empirical probability distribution from noisy trajectory counts when n <= 20
    probs = None
    if num_qubits <= 20:
        probs = np.zeros(1 << num_qubits, dtype=np.float64)
        for bs, cnt in counts.items():
            probs[int(bs, 2)] = cnt / float(shots)

    return {
        "success": True,
        "qubits": num_qubits,
        "latency": latency,
        "mean_latency": latency,
        "median_latency": latency,
        "std_latency": 0.0,
        "runs_count": 1,
        "counts": counts,
        "probabilities": probs,
        "statevector": None,
        "mps": last_mps,
        "mps_state": last_mps,
        "mps_fidelity": mean_mps_fidelity,
        "cumulative_truncation_error": float(1.0 - mean_mps_fidelity),
        "max_active_bond_dim": max_bond_seen,
        "swap_count": total_swaps,
        "topology_optimized": optimize_topology,
        "bipartite_entropy_ebits": mean_ent,
        "bipartite_entanglement_entropy_ebits": mean_ent,
        "end_to_end_zz_expectation": mean_zz,
        "zz_correlation_expectation": mean_zz,
        "ising_energy_expectation": mean_ising,
        "pauli_jump_count": int(total_jumps),
        "noise_level": str(noise_level or "custom"),
        "noise_method": "mps_trajectory",
        "method": "mps",
        "precision": last_mps.precision,
        "dtype": str(last_mps.dtype),
        "memory_bytes": last_mps.memory_bytes,
        "bond_dimension": bond_dimension,
        "cutoff": cutoff,
        "shots": shots,
        "error": None,
    }


def get_mps_configuration(bond_dim: int) -> Dict[str, Any]:
    """
    Get the configuration dictionary for AerSimulator in Matrix Product State (MPS) mode.

    Args:
        bond_dim (int): Maximum bond dimension for MPS.

    Returns:
        dict: The Aer configuration settings dictionary.

    Raises:
        TypeError: If bond_dim is not an integer.
        ValueError: If bond_dim is less than 1.
    """
    if not isinstance(bond_dim, int):
        raise TypeError("bond_dim must be an integer.")
    if bond_dim < 1:
        raise ValueError("bond_dim must be at least 1.")

    return {
        "matrix_product_state_max_bond_dimension": bond_dim
    }


def calculate_mps_ram_savings(num_qubits: int, actual_ram_used: float) -> Dict[str, Any]:
    """
    Calculate the RAM savings of MPS compared to theoretical Statevector simulation.

    Args:
        num_qubits (int): Number of simulated qubits.
        actual_ram_used (float): Actual physical RAM used in bytes.

    Returns:
        dict: A dictionary containing statevector_ram_est_bytes, actual_ram_used_bytes,
            savings_bytes, and savings_percent.

    Raises:
        TypeError: If num_qubits or actual_ram_used types are incorrect.
        ValueError: If num_qubits or actual_ram_used is negative.
    """
    if not isinstance(num_qubits, int):
        raise TypeError("num_qubits must be an integer.")
    if not isinstance(actual_ram_used, (int, float)):
        raise TypeError("actual_ram_used must be a number.")

    if num_qubits < 0:
        raise ValueError("num_qubits must be non-negative.")
    if actual_ram_used < 0:
        raise ValueError("actual_ram_used must be non-negative.")

    # Theoretical statevector memory allocation: 2^n * 16 bytes
    statevector_ram_est = (2 ** num_qubits) * 16

    # Calculate savings
    savings_bytes = max(0.0, statevector_ram_est - actual_ram_used)

    if statevector_ram_est > 0:
        savings_percent = (savings_bytes / statevector_ram_est) * 100
    else:
        savings_percent = 0.0

    return {
        "statevector_ram_est_bytes": statevector_ram_est,
        "actual_ram_used_bytes": float(actual_ram_used),
        "savings_bytes": float(savings_bytes),
        "savings_percent": float(savings_percent)
    }
