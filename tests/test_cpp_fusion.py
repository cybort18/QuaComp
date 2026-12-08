import pytest
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Barrier
from qiskit.quantum_info import Statevector, Operator
from qiskit.circuit.library import HGate, XGate, ZGate, SGate, CXGate, CZGate, RXGate, RZGate

from src.engine.fusion import (
    is_cpp_fusion_available,
    get_fusion_backend,
    py_matmul_2x2,
    py_matmul_4x4,
    py_fuse_matrices,
    fuse_matrix_sequence,
    extract_gate_matrix,
    fuse_circuit_single_pass
)


def test_fusion_backend_status():
    """Verify backend identifier string and boolean availability function."""
    avail = is_cpp_fusion_available()
    backend = get_fusion_backend()
    assert isinstance(avail, bool)
    assert isinstance(backend, str)
    if avail:
        assert backend == "C++ Native Engine"
    else:
        assert backend == "CPython Fallback Engine"


def test_py_matmul_2x2_accuracy():
    """Verify 2x2 complex matrix multiplication against numpy standard."""
    H = Operator(HGate()).data
    X = Operator(XGate()).data
    expected = np.matmul(H, X)
    result = py_matmul_2x2(H, X)
    np.testing.assert_allclose(result, expected, atol=1e-14)


def test_py_matmul_4x4_accuracy():
    """Verify 4x4 complex matrix multiplication against numpy standard."""
    CX = Operator(CXGate()).data
    CZ = Operator(CZGate()).data
    expected = np.matmul(CZ, CX)
    result = py_matmul_4x4(CZ, CX)
    np.testing.assert_allclose(result, expected, atol=1e-14)


def test_fuse_matrices_mathematical_identity():
    """Verify sequential fusion U_fused = U_k * ... * U_1 reproduces H * X * H = Z."""
    H = Operator(HGate()).data
    X = Operator(XGate()).data
    Z = Operator(ZGate()).data
    
    # Chronological application order: H first, then X, then H
    matrices = [H, X, H]
    
    # Python fallback
    fused_py = py_fuse_matrices(matrices)
    np.testing.assert_allclose(fused_py, Z, atol=1e-14)
    
    # General fuse_matrix_sequence
    fused_gen = fuse_matrix_sequence(matrices, force_backend="python")
    np.testing.assert_allclose(fused_gen, Z, atol=1e-14)


def test_fuse_matrix_sequence_dimension_mismatch():
    """Verify error handling on matrix dimension mismatch or empty list."""
    with pytest.raises(ValueError):
        py_fuse_matrices([])
        
    H = Operator(HGate()).data
    CX = Operator(CXGate()).data
    with pytest.raises(ValueError):
        py_fuse_matrices([H, CX])


def test_extract_gate_matrix():
    """Verify unitary extraction for standard gates and non-unitary handling."""
    h_mat = extract_gate_matrix(HGate())
    assert h_mat is not None
    assert h_mat.shape == (2, 2)
    
    cx_mat = extract_gate_matrix(CXGate())
    assert cx_mat is not None
    assert cx_mat.shape == (4, 4)
    
    barrier_mat = extract_gate_matrix(Barrier(1))
    assert barrier_mat is None


def test_extract_gate_matrix_delay_is_directive():
    """Delay exposes an identity to_matrix() but must be treated as a directive, not a gate."""
    qc = QuantumCircuit(1)
    qc.delay(100, 0, unit="ns")
    delay_op = qc.data[0].operation

    # The identity matrix exists, so fusion must special-case the scheduling directive.
    assert delay_op.to_matrix().shape == (2, 2)
    assert extract_gate_matrix(delay_op) is None


def test_fuse_preserves_delays_verbatim():
    """Fusion preserves delays as boundaries instead of absorbing them into unitary blocks."""
    qc = QuantumCircuit(1)
    qc.x(0)
    qc.delay(100, 0, unit="ns")
    qc.z(0)

    fused, metrics = fuse_circuit_single_pass(qc)

    assert [inst.operation.name for inst in fused.data] == ["x", "delay", "z"]
    assert metrics["fused_gate_count"] == 3
    assert metrics["reduction_ratio"] == pytest.approx(0.0, abs=1e-9)


def test_fuse_circuit_single_pass_1q():
    """Verify single-pass fusion on consecutive 1-qubit gates and statevector fidelity."""
    qc = QuantumCircuit(2)
    # Consecutive gates on qubit 0: H, X, H (should fuse into Z)
    qc.h(0)
    qc.x(0)
    qc.h(0)
    # Consecutive gates on qubit 1: S, S (should fuse into Z)
    qc.s(1)
    qc.s(1)
    
    fused_qc, metrics = fuse_circuit_single_pass(qc)
    
    assert metrics["original_gate_count"] == 5
    assert metrics["fused_gate_count"] == 2
    assert metrics["reduction_ratio"] == 0.6
    assert metrics["fused_blocks_count"] == 2
    assert metrics["backend"] in ("C++ Native Engine", "CPython Fallback Engine")
    
    # Verify exact statevector equivalence
    sv_orig = Statevector.from_instruction(qc)
    sv_fused = Statevector.from_instruction(fused_qc)
    assert sv_orig.equiv(sv_fused)


def test_fuse_circuit_single_pass_2q():
    """Verify single-pass fusion on consecutive 2-qubit gates on the same pair."""
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    qc.cz(0, 1)
    
    fused_qc, metrics = fuse_circuit_single_pass(qc)
    
    assert metrics["original_gate_count"] == 2
    assert metrics["fused_gate_count"] == 1
    assert metrics["reduction_ratio"] == 0.5
    assert metrics["fused_blocks_count"] == 1
    
    # Verify statevector equivalence
    sv_orig = Statevector.from_instruction(qc)
    sv_fused = Statevector.from_instruction(fused_qc)
    assert sv_orig.equiv(sv_fused)


def test_fuse_circuit_with_barriers():
    """Verify barriers act as strict fusion boundaries and are preserved."""
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.x(0)
    qc.barrier(0)
    qc.h(0)
    qc.x(0)
    
    fused_qc, metrics = fuse_circuit_single_pass(qc)
    
    # 2 gates before barrier -> 1 fused gate
    # 1 barrier -> 1 barrier
    # 2 gates after barrier -> 1 fused gate
    # Total = 3 gates
    assert metrics["original_gate_count"] == 5
    assert metrics["fused_gate_count"] == 3
    assert metrics["fused_blocks_count"] == 2
    
    sv_orig = Statevector.from_instruction(qc)
    sv_fused = Statevector.from_instruction(fused_qc)
    assert sv_orig.equiv(sv_fused)


def test_fuse_circuit_type_error():
    """Verify TypeError on invalid non-circuit input."""
    with pytest.raises(TypeError):
        fuse_circuit_single_pass("not a circuit")  # type: ignore


def test_fuse_circuit_single_gate_no_op():
    """Verify single gate passes through without redundant unitary wrapping."""
    qc = QuantumCircuit(1)
    qc.h(0)
    fused_qc, metrics = fuse_circuit_single_pass(qc)
    assert metrics["original_gate_count"] == 1
    assert metrics["fused_gate_count"] == 1
    assert metrics["reduction_ratio"] == 0.0
    assert metrics["fused_blocks_count"] == 0
    assert fused_qc.data[0].operation.name == "h"


def test_cpp_vs_numpy_statevector_and_mcwf_parity():
    """Verify 1:1 numerical parity between zero-copy C++17 kernels and pure NumPy reference (fp64 & fp32)."""
    from unittest.mock import MagicMock
    from src.engine.fusion import is_cpp_statevector_available, has_cpp_openmp
    from src.engine.noise import (
        apply_gate_1q_to_statevector,
        apply_gate_2q_to_statevector,
        apply_pauli_to_statevector,
        apply_amplitude_damping_mcwf,
    )
    from src.engine.observables import expectation_statevector
    from src.engine.simulator import evolve_statevector, simulate_trajectories
    from src.engine.accelerator import CPPBackend

    assert isinstance(is_cpp_statevector_available(), bool)
    assert isinstance(has_cpp_openmp(), bool)

    qc = QuantumCircuit(5)
    qc.h(0)
    qc.ry(0.73, 1)
    qc.rz(1.17, 2)
    qc.sx(3)
    qc.t(4)
    qc.cx(0, 4)
    qc.cz(1, 3)
    qc.cx(3, 1)
    qc.rx(0.41, 2)
    qc.cx(2, 0)

    for prec, dtype, atol in (("fp64", np.complex128, 1e-12), ("fp32", np.complex64, 1e-5)):
        sv_cpp = evolve_statevector(qc, precision=prec, use_cpp=True)
        sv_np = evolve_statevector(qc, precision=prec, use_cpp=False)
        assert sv_cpp.dtype == dtype
        assert sv_np.dtype == dtype
        np.testing.assert_allclose(sv_cpp, sv_np, atol=atol)

        # Verify Pauli string expectations (diagonal, X, Y, Z, mixed)
        for p_str in ("ZZZZZ", "ZIIIZ", "XXXXX", "YYYYY", "XYZIX", "IYZXI", "IIIII"):
            e_cpp = expectation_statevector(sv_cpp, p_str, use_cpp=True)
            e_np = expectation_statevector(sv_np, p_str, use_cpp=False)
            assert e_cpp == pytest.approx(e_np, abs=1e-5 if prec == "fp32" else 1e-12)

        # Verify Pauli in-place X/Y/Z jump parity
        for pauli_ch in ("X", "Y", "Z"):
            for target_q in (0, 2, 4):
                s_c = sv_cpp.copy()
                s_n = sv_np.copy()
                apply_pauli_to_statevector(s_c, pauli_ch, target_q, 5, use_cpp=True)
                apply_pauli_to_statevector(s_n, pauli_ch, target_q, 5, use_cpp=False)
                np.testing.assert_allclose(s_c, s_n, atol=atol)

        # Verify MCWF amplitude damping both no-jump drift (K0) and jump collapse (K1)
        for rand_val in (0.999, 0.001):
            s_c = sv_cpp.copy()
            s_n = sv_np.copy()
            rng_c = MagicMock()
            rng_c.random.return_value = rand_val
            rng_n = MagicMock()
            rng_n.random.return_value = rand_val
            apply_amplitude_damping_mcwf(s_c, target=2, num_qubits=5, gamma=0.35, rng=rng_c, use_cpp=True)
            apply_amplitude_damping_mcwf(s_n, target=2, num_qubits=5, gamma=0.35, rng=rng_n, use_cpp=False)
            np.testing.assert_allclose(s_c, s_n, atol=atol)
            assert abs(float(np.linalg.norm(s_c)) - 1.0) < (1e-5 if prec == "fp32" else 1e-12)

    # Verify CPPBackend 1Q/2Q gate parity & device info metadata
    cpp_be = CPPBackend()
    info = cpp_be.get_device_info()
    assert "openmp_enabled" in info
    assert "zero_copy_statevector_kernels" in info
    s0 = cpp_be.allocate_statevector(3, precision="fp64")
    H = Operator(HGate()).data
    CX = Operator(CXGate()).data
    s1 = cpp_be.apply_gate_1q(s0, H, target=0, num_qubits=3)
    s2 = cpp_be.apply_gate_2q(s1, CX, q0=0, q1=2, num_qubits=3)
    expected_bell3 = np.zeros(8, dtype=np.complex128)
    expected_bell3[0] = 1.0 / np.sqrt(2.0)
    expected_bell3[5] = 1.0 / np.sqrt(2.0)
    np.testing.assert_allclose(s2, expected_bell3, atol=1e-12)

    # Verify deterministic seeded trajectory parity across backend='cpp' vs backend='numpy'
    res_cpp = simulate_trajectories(qc, noise_model="low", shots=32, backend="cpp", seed=2026)
    res_np = simulate_trajectories(qc, noise_model="low", shots=32, backend="numpy", seed=2026)
    assert res_cpp["counts"] == res_np["counts"]
    if is_cpp_statevector_available():
        assert res_cpp["native_kernel_used"] is True
        assert res_np["native_kernel_used"] is False
