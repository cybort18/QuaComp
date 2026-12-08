#ifndef QUACOMP_CPP_FUSION_HPP
#define QUACOMP_CPP_FUSION_HPP

#include <complex>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace quacomp {

using Complex = std::complex<double>;
using Matrix = std::vector<std::vector<Complex>>;

// Legacy matrix operations (preserved for full backward compatibility)
Matrix create_identity(size_t dim);
Matrix matmul(const Matrix& A, const Matrix& B);
Matrix matmul_2x2(const Matrix& A, const Matrix& B);
Matrix matmul_4x4(const Matrix& A, const Matrix& B);
Matrix kronecker_product(const Matrix& A, const Matrix& B);

// Single-Pass Gate Fusion:
// Given list of unitaries [U_1, U_2, ..., U_k] applied sequentially,
// the combined unitary acting on state |psi> is U_fused = U_k * ... * U_2 * U_1.
Matrix fuse_matrices(const std::vector<Matrix>& matrices);

// Zero-copy raw-pointer statevector, MCWF trajectory, and Pauli expectation kernels
template <typename RealT>
void apply_gate_1q_raw(
    std::complex<RealT>* state,
    const std::complex<double>* u_mat,
    int target,
    int num_qubits
);

template <typename RealT>
void apply_gate_2q_raw(
    std::complex<RealT>* state,
    const std::complex<double>* u_mat,
    int q0,
    int q1,
    int num_qubits
);

template <typename RealT>
void apply_pauli_raw(
    std::complex<RealT>* state,
    int pauli_code,
    int target,
    int num_qubits
);

template <typename RealT>
bool apply_amplitude_damping_raw(
    std::complex<RealT>* state,
    int target,
    int num_qubits,
    double gamma,
    double rand_u
);

template <typename RealT>
double expectation_pauli_raw(
    const std::complex<RealT>* state,
    uint64_t x_mask,
    uint64_t z_mask,
    int y_count,
    int num_qubits
);

} // namespace quacomp

#endif // QUACOMP_CPP_FUSION_HPP
