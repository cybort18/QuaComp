#include "fusion.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#ifdef _OPENMP
#include <omp.h>
#endif

#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

namespace quacomp {

// =============================================================================
// 1. Legacy Matrix & Single-Pass Gate Fusion Routines
// =============================================================================

Matrix create_identity(size_t dim) {
    Matrix I(dim, std::vector<Complex>(dim, Complex(0.0, 0.0)));
    for (size_t i = 0; i < dim; ++i) {
        I[i][i] = Complex(1.0, 0.0);
    }
    return I;
}

Matrix matmul(const Matrix& A, const Matrix& B) {
    size_t rowsA = A.size();
    if (rowsA == 0) return Matrix();
    size_t colsA = A[0].size();
    size_t rowsB = B.size();
    if (rowsB == 0) return Matrix();
    size_t colsB = B[0].size();

    if (colsA != rowsB) {
        throw std::invalid_argument("Matrix dimension mismatch: cols(A) must equal rows(B).");
    }

    Matrix C(rowsA, std::vector<Complex>(colsB, Complex(0.0, 0.0)));
    for (size_t i = 0; i < rowsA; ++i) {
        for (size_t k = 0; k < colsA; ++k) {
            Complex a_ik = A[i][k];
            for (size_t j = 0; j < colsB; ++j) {
                C[i][j] += a_ik * B[k][j];
            }
        }
    }
    return C;
}

Matrix matmul_2x2(const Matrix& A, const Matrix& B) {
    if (A.size() != 2 || A[0].size() != 2 || B.size() != 2 || B[0].size() != 2) {
        throw std::invalid_argument("Input matrices must be 2x2.");
    }
    Matrix C(2, std::vector<Complex>(2));
    C[0][0] = A[0][0] * B[0][0] + A[0][1] * B[1][0];
    C[0][1] = A[0][0] * B[0][1] + A[0][1] * B[1][1];
    C[1][0] = A[1][0] * B[0][0] + A[1][1] * B[1][0];
    C[1][1] = A[1][0] * B[0][1] + A[1][1] * B[1][1];
    return C;
}

Matrix matmul_4x4(const Matrix& A, const Matrix& B) {
    if (A.size() != 4 || A[0].size() != 4 || B.size() != 4 || B[0].size() != 4) {
        throw std::invalid_argument("Input matrices must be 4x4.");
    }
    Matrix C(4, std::vector<Complex>(4, Complex(0.0, 0.0)));
    for (size_t i = 0; i < 4; ++i) {
        for (size_t k = 0; k < 4; ++k) {
            Complex a_ik = A[i][k];
            for (size_t j = 0; j < 4; ++j) {
                C[i][j] += a_ik * B[k][j];
            }
        }
    }
    return C;
}

Matrix kronecker_product(const Matrix& A, const Matrix& B) {
    size_t rA = A.size(), cA = A[0].size();
    size_t rB = B.size(), cB = B[0].size();
    Matrix C(rA * rB, std::vector<Complex>(cA * cB, Complex(0.0, 0.0)));
    for (size_t i = 0; i < rA; ++i) {
        for (size_t j = 0; j < cA; ++j) {
            for (size_t k = 0; k < rB; ++k) {
                for (size_t l = 0; l < cB; ++l) {
                    C[i * rB + k][j * cB + l] = A[i][j] * B[k][l];
                }
            }
        }
    }
    return C;
}

Matrix fuse_matrices(const std::vector<Matrix>& matrices) {
    if (matrices.empty()) {
        return Matrix();
    }
    size_t dim = matrices[0].size();
    if (dim == 0 || matrices[0][0].size() != dim) {
        throw std::invalid_argument("Matrices must be square.");
    }

    Matrix fused = create_identity(dim);
    for (const auto& mat : matrices) {
        if (mat.size() != dim || mat[0].size() != dim) {
            throw std::invalid_argument("All matrices in fusion chain must have identical square dimensions.");
        }
        if (dim == 2) {
            fused = matmul_2x2(mat, fused);
        } else if (dim == 4) {
            fused = matmul_4x4(mat, fused);
        } else {
            fused = matmul(mat, fused);
        }
    }
    return fused;
}

// =============================================================================
// 2. Zero-Copy Statevector, MCWF Trajectory, & Pauli Expectation Kernels
// =============================================================================

static inline uint64_t parity64(uint64_t x) noexcept {
    x ^= x >> 32;
    x ^= x >> 16;
    x ^= x >> 8;
    x ^= x >> 4;
    return (0x6996ULL >> (x & 0xFULL)) & 1ULL;
}

template <typename RealT>
void apply_gate_1q_raw(
    std::complex<RealT>* state,
    const std::complex<double>* u_mat,
    int target,
    int num_qubits
) {
    const int64_t total_pairs = int64_t{1} << (num_qubits - 1);
    const int64_t stride = int64_t{1} << target;
    const int64_t low_mask = stride - 1;

    const RealT u00_r = static_cast<RealT>(u_mat[0].real());
    const RealT u00_i = static_cast<RealT>(u_mat[0].imag());
    const RealT u01_r = static_cast<RealT>(u_mat[1].real());
    const RealT u01_i = static_cast<RealT>(u_mat[1].imag());
    const RealT u10_r = static_cast<RealT>(u_mat[2].real());
    const RealT u10_i = static_cast<RealT>(u_mat[2].imag());
    const RealT u11_r = static_cast<RealT>(u_mat[3].real());
    const RealT u11_i = static_cast<RealT>(u_mat[3].imag());

    // Signed int64_t loop variable required for MSVC OpenMP 2.0 compliance
    #pragma omp parallel for schedule(static) if (total_pairs >= 4096)
    for (int64_t idx = 0; idx < total_pairs; ++idx) {
        const int64_t low = idx & low_mask;
        const int64_t i0 = ((idx >> target) << (target + 1)) | low;
        const int64_t i1 = i0 | stride;

        const RealT v0_r = state[i0].real();
        const RealT v0_i = state[i0].imag();
        const RealT v1_r = state[i1].real();
        const RealT v1_i = state[i1].imag();

        const RealT out0_r = (u00_r * v0_r - u00_i * v0_i) + (u01_r * v1_r - u01_i * v1_i);
        const RealT out0_i = (u00_r * v0_i + u00_i * v0_r) + (u01_r * v1_i + u01_i * v1_r);
        const RealT out1_r = (u10_r * v0_r - u10_i * v0_i) + (u11_r * v1_r - u11_i * v1_i);
        const RealT out1_i = (u10_r * v0_i + u10_i * v0_r) + (u11_r * v1_i + u11_i * v1_r);

        state[i0] = std::complex<RealT>(out0_r, out0_i);
        state[i1] = std::complex<RealT>(out1_r, out1_i);
    }
}

template <typename RealT>
void apply_gate_2q_raw(
    std::complex<RealT>* state,
    const std::complex<double>* u_mat,
    int q0,
    int q1,
    int num_qubits
) {
    const int q_min = (q0 < q1) ? q0 : q1;
    const int q_max = (q0 < q1) ? q1 : q0;
    const int64_t total_quads = int64_t{1} << (num_qubits - 2);
    const int64_t low_mask = (int64_t{1} << q_min) - 1;
    const int64_t mid_mask = (int64_t{1} << (q_max - q_min - 1)) - 1;
    const int64_t bit0 = int64_t{1} << q0;
    const int64_t bit1 = int64_t{1} << q1;

    RealT ur[16];
    RealT ui[16];
    for (int k = 0; k < 16; ++k) {
        ur[k] = static_cast<RealT>(u_mat[k].real());
        ui[k] = static_cast<RealT>(u_mat[k].imag());
    }

    #pragma omp parallel for schedule(static) if (total_quads >= 2048)
    for (int64_t idx = 0; idx < total_quads; ++idx) {
        const int64_t low = idx & low_mask;
        const int64_t mid = (idx >> q_min) & mid_mask;
        const int64_t high = idx >> (q_max - 1);
        const int64_t base = low | (mid << (q_min + 1)) | (high << (q_max + 1));

        const int64_t i00 = base;
        const int64_t i01 = base | bit0;
        const int64_t i10 = base | bit1;
        const int64_t i11 = base | bit0 | bit1;

        const RealT v0_r = state[i00].real(), v0_i = state[i00].imag();
        const RealT v1_r = state[i01].real(), v1_i = state[i01].imag();
        const RealT v2_r = state[i10].real(), v2_i = state[i10].imag();
        const RealT v3_r = state[i11].real(), v3_i = state[i11].imag();

        state[i00] = std::complex<RealT>(
            (ur[0] * v0_r - ui[0] * v0_i) + (ur[1] * v1_r - ui[1] * v1_i) +
            (ur[2] * v2_r - ui[2] * v2_i) + (ur[3] * v3_r - ui[3] * v3_i),
            (ur[0] * v0_i + ui[0] * v0_r) + (ur[1] * v1_i + ui[1] * v1_r) +
            (ur[2] * v2_i + ui[2] * v2_r) + (ur[3] * v3_i + ui[3] * v3_r)
        );
        state[i01] = std::complex<RealT>(
            (ur[4] * v0_r - ui[4] * v0_i) + (ur[5] * v1_r - ui[5] * v1_i) +
            (ur[6] * v2_r - ui[6] * v2_i) + (ur[7] * v3_r - ui[7] * v3_i),
            (ur[4] * v0_i + ui[4] * v0_r) + (ur[5] * v1_i + ui[5] * v1_r) +
            (ur[6] * v2_i + ui[6] * v2_r) + (ur[7] * v3_i + ui[7] * v3_r)
        );
        state[i10] = std::complex<RealT>(
            (ur[8] * v0_r - ui[8] * v0_i) + (ur[9] * v1_r - ui[9] * v1_i) +
            (ur[10] * v2_r - ui[10] * v2_i) + (ur[11] * v3_r - ui[11] * v3_i),
            (ur[8] * v0_i + ui[8] * v0_r) + (ur[9] * v1_i + ui[9] * v1_r) +
            (ur[10] * v2_i + ui[10] * v2_r) + (ur[11] * v3_i + ui[11] * v3_r)
        );
        state[i11] = std::complex<RealT>(
            (ur[12] * v0_r - ui[12] * v0_i) + (ur[13] * v1_r - ui[13] * v1_i) +
            (ur[14] * v2_r - ui[14] * v2_i) + (ur[15] * v3_r - ui[15] * v3_i),
            (ur[12] * v0_i + ui[12] * v0_r) + (ur[13] * v1_i + ui[13] * v1_r) +
            (ur[14] * v2_i + ui[14] * v2_r) + (ur[15] * v3_i + ui[15] * v3_r)
        );
    }
}

template <typename RealT>
void apply_pauli_raw(
    std::complex<RealT>* state,
    int pauli_code,
    int target,
    int num_qubits
) {
    if (pauli_code == 0) {
        return; // Identity
    }
    const int64_t total_pairs = int64_t{1} << (num_qubits - 1);
    const int64_t stride = int64_t{1} << target;
    const int64_t low_mask = stride - 1;

    if (pauli_code == 1) {
        // Pauli X: swap(state[i0], state[i1])
        #pragma omp parallel for schedule(static) if (total_pairs >= 4096)
        for (int64_t idx = 0; idx < total_pairs; ++idx) {
            const int64_t low = idx & low_mask;
            const int64_t i0 = ((idx >> target) << (target + 1)) | low;
            const int64_t i1 = i0 | stride;
            std::swap(state[i0], state[i1]);
        }
    } else if (pauli_code == 2) {
        // Pauli Y: state[i0]' = -i * state[i1], state[i1]' = +i * state[i0]
        #pragma omp parallel for schedule(static) if (total_pairs >= 4096)
        for (int64_t idx = 0; idx < total_pairs; ++idx) {
            const int64_t low = idx & low_mask;
            const int64_t i0 = ((idx >> target) << (target + 1)) | low;
            const int64_t i1 = i0 | stride;
            const std::complex<RealT> v0 = state[i0];
            const std::complex<RealT> v1 = state[i1];
            state[i0] = std::complex<RealT>(v1.imag(), -v1.real());
            state[i1] = std::complex<RealT>(-v0.imag(), v0.real());
        }
    } else if (pauli_code == 3) {
        // Pauli Z: state[i1] *= -1
        #pragma omp parallel for schedule(static) if (total_pairs >= 4096)
        for (int64_t idx = 0; idx < total_pairs; ++idx) {
            const int64_t low = idx & low_mask;
            const int64_t i0 = ((idx >> target) << (target + 1)) | low;
            const int64_t i1 = i0 | stride;
            state[i1] = -state[i1];
        }
    }
}

template <typename RealT>
bool apply_amplitude_damping_raw(
    std::complex<RealT>* state,
    int target,
    int num_qubits,
    double gamma,
    double rand_u
) {
    gamma = std::min(1.0, std::max(0.0, gamma));
    if (gamma <= 0.0) {
        return false;
    }

    const int64_t total_pairs = int64_t{1} << (num_qubits - 1);
    const int64_t stride = int64_t{1} << target;
    const int64_t low_mask = stride - 1;

    // Pass 1: accumulate p_zero and p_one in double precision
    double p_zero = 0.0;
    double p_one = 0.0;

    #pragma omp parallel for schedule(static) reduction(+:p_zero, p_one) if (total_pairs >= 4096)
    for (int64_t idx = 0; idx < total_pairs; ++idx) {
        const int64_t low = idx & low_mask;
        const int64_t i0 = ((idx >> target) << (target + 1)) | low;
        const int64_t i1 = i0 | stride;

        const double r0 = static_cast<double>(state[i0].real());
        const double im0 = static_cast<double>(state[i0].imag());
        const double r1 = static_cast<double>(state[i1].real());
        const double im1 = static_cast<double>(state[i1].imag());

        p_zero += r0 * r0 + im0 * im0;
        p_one += r1 * r1 + im1 * im1;
    }

    const double p_jump = std::min(1.0, std::max(0.0, gamma * p_one));
    const bool is_jump = (rand_u < p_jump) && (p_one > 1e-15);

    // Pass 2: fused Kraus operator application + renormalization
    if (is_jump) {
        const RealT inv_norm = static_cast<RealT>(1.0 / std::sqrt(p_one));
        #pragma omp parallel for schedule(static) if (total_pairs >= 4096)
        for (int64_t idx = 0; idx < total_pairs; ++idx) {
            const int64_t low = idx & low_mask;
            const int64_t i0 = ((idx >> target) << (target + 1)) | low;
            const int64_t i1 = i0 | stride;
            state[i0] = state[i1] * inv_norm;
            state[i1] = std::complex<RealT>(RealT{0}, RealT{0});
        }
        return true;
    } else {
        const double one_minus_gamma = std::max(0.0, 1.0 - gamma);
        const double decay = std::sqrt(one_minus_gamma);
        const double new_norm_sq = p_zero + one_minus_gamma * p_one;
        const double inv_norm_d = (new_norm_sq > 0.0) ? (1.0 / std::sqrt(new_norm_sq)) : 1.0;
        const RealT scale0 = static_cast<RealT>(inv_norm_d);
        const RealT scale1 = static_cast<RealT>(decay * inv_norm_d);

        #pragma omp parallel for schedule(static) if (total_pairs >= 4096)
        for (int64_t idx = 0; idx < total_pairs; ++idx) {
            const int64_t low = idx & low_mask;
            const int64_t i0 = ((idx >> target) << (target + 1)) | low;
            const int64_t i1 = i0 | stride;
            state[i0] *= scale0;
            state[i1] *= scale1;
        }
        return false;
    }
}

template <typename RealT>
double expectation_pauli_raw(
    const std::complex<RealT>* state,
    uint64_t x_mask,
    uint64_t z_mask,
    int y_count,
    int num_qubits
) {
    const int64_t total_states = int64_t{1} << num_qubits;

    // Fast path for diagonal Pauli strings (only I and Z)
    if (x_mask == 0ULL) {
        double acc = 0.0;
        #pragma omp parallel for schedule(static) reduction(+:acc) if (total_states >= 8192)
        for (int64_t i = 0; i < total_states; ++i) {
            const double r = static_cast<double>(state[i].real());
            const double im = static_cast<double>(state[i].imag());
            const double prob = r * r + im * im;
            const double sign = parity64(static_cast<uint64_t>(i) & z_mask) ? -1.0 : 1.0;
            acc += sign * prob;
        }
        return acc;
    }

    // General Pauli string P |i> = (+i)^{y_count} * (-1)^{popcount(i & z_mask)} |i ^ x_mask>
    // Re(<psi| P |psi>) = sum_i Re(conj(psi[i ^ x_mask]) * (+i)^{y_count} * sign(i) * psi[i])
    const int y_mod = y_count & 3;
    double acc = 0.0;

    #pragma omp parallel for schedule(static) reduction(+:acc) if (total_states >= 8192)
    for (int64_t i = 0; i < total_states; ++i) {
        const uint64_t ui = static_cast<uint64_t>(i);
        const int64_t j = static_cast<int64_t>(ui ^ x_mask);

        const double ai = static_cast<double>(state[i].real());
        const double bi = static_cast<double>(state[i].imag());
        const double aj = static_cast<double>(state[j].real());
        const double bj = static_cast<double>(state[j].imag());

        // conj(psi[j]) * psi[i] = (aj*ai + bj*bi) + i*(aj*bi - bj*ai)
        double contrib = 0.0;
        if (y_mod == 0) {
            contrib = aj * ai + bj * bi;
        } else if (y_mod == 1) {
            // Re((+i) * (re + i*im)) = -im
            contrib = -(aj * bi - bj * ai);
        } else if (y_mod == 2) {
            contrib = -(aj * ai + bj * bi);
        } else {
            // Re((-i) * (re + i*im)) = +im
            contrib = (aj * bi - bj * ai);
        }

        if (parity64(ui & z_mask)) {
            contrib = -contrib;
        }
        acc += contrib;
    }

    return acc;
}

// Explicit template instantiations
template void apply_gate_1q_raw<double>(std::complex<double>*, const std::complex<double>*, int, int);
template void apply_gate_1q_raw<float>(std::complex<float>*, const std::complex<double>*, int, int);
template void apply_gate_2q_raw<double>(std::complex<double>*, const std::complex<double>*, int, int, int);
template void apply_gate_2q_raw<float>(std::complex<float>*, const std::complex<double>*, int, int, int);
template void apply_pauli_raw<double>(std::complex<double>*, int, int, int);
template void apply_pauli_raw<float>(std::complex<float>*, int, int, int);
template bool apply_amplitude_damping_raw<double>(std::complex<double>*, int, int, double, double);
template bool apply_amplitude_damping_raw<float>(std::complex<float>*, int, int, double, double);
template double expectation_pauli_raw<double>(const std::complex<double>*, uint64_t, uint64_t, int, int);
template double expectation_pauli_raw<float>(const std::complex<float>*, uint64_t, uint64_t, int, int);

// =============================================================================
// 3. Pybind11 Zero-Copy NumPy Binding Wrappers
// =============================================================================

static void validate_statevector_array(const py::array& state, int num_qubits, bool require_writeable) {
    if (num_qubits < 1 || num_qubits > 62) {
        throw std::invalid_argument("num_qubits must be between 1 and 62.");
    }
    if (state.ndim() != 1) {
        throw std::invalid_argument("statevector must be a 1D contiguous NumPy array.");
    }
    if (!(state.flags() & py::array::c_style)) {
        throw std::invalid_argument("statevector must be C-contiguous.");
    }
    if (require_writeable && !state.writeable()) {
        throw std::invalid_argument("statevector must be writeable for in-place kernel execution.");
    }
    const int64_t expected_len = int64_t{1} << num_qubits;
    if (static_cast<int64_t>(state.shape(0)) != expected_len) {
        throw std::invalid_argument("statevector length does not equal 2^num_qubits.");
    }
}

static void py_apply_gate_1q_inplace(
    py::array state,
    py::array_t<std::complex<double>, py::array::c_style | py::array::forcecast> matrix,
    int target,
    int num_qubits
) {
    validate_statevector_array(state, num_qubits, true);
    if (target < 0 || target >= num_qubits) {
        throw std::out_of_range("target qubit index out of bounds.");
    }
    auto mat_buf = matrix.request();
    if (mat_buf.size != 4) {
        throw std::invalid_argument("1-qubit gate matrix must have exactly 4 elements (2x2).");
    }
    const auto* u_ptr = static_cast<const std::complex<double>*>(mat_buf.ptr);

    if (state.dtype().is(py::dtype::of<std::complex<double>>())) {
        auto sv_buf = state.request(true);
        auto* sv_ptr = static_cast<std::complex<double>*>(sv_buf.ptr);
        py::gil_scoped_release release;
        apply_gate_1q_raw<double>(sv_ptr, u_ptr, target, num_qubits);
    } else if (state.dtype().is(py::dtype::of<std::complex<float>>())) {
        auto sv_buf = state.request(true);
        auto* sv_ptr = static_cast<std::complex<float>*>(sv_buf.ptr);
        py::gil_scoped_release release;
        apply_gate_1q_raw<float>(sv_ptr, u_ptr, target, num_qubits);
    } else {
        throw std::invalid_argument("statevector dtype must be complex128 or complex64.");
    }
}

static void py_apply_gate_2q_inplace(
    py::array state,
    py::array_t<std::complex<double>, py::array::c_style | py::array::forcecast> matrix,
    int q0,
    int q1,
    int num_qubits
) {
    validate_statevector_array(state, num_qubits, true);
    if (num_qubits < 2) {
        throw std::invalid_argument("2-qubit gate requires at least 2 qubits.");
    }
    if (q0 < 0 || q0 >= num_qubits || q1 < 0 || q1 >= num_qubits || q0 == q1) {
        throw std::invalid_argument("Invalid 2-qubit indices (q0, q1).");
    }
    auto mat_buf = matrix.request();
    if (mat_buf.size != 16) {
        throw std::invalid_argument("2-qubit gate matrix must have exactly 16 elements (4x4).");
    }
    const auto* u_ptr = static_cast<const std::complex<double>*>(mat_buf.ptr);

    if (state.dtype().is(py::dtype::of<std::complex<double>>())) {
        auto sv_buf = state.request(true);
        auto* sv_ptr = static_cast<std::complex<double>*>(sv_buf.ptr);
        py::gil_scoped_release release;
        apply_gate_2q_raw<double>(sv_ptr, u_ptr, q0, q1, num_qubits);
    } else if (state.dtype().is(py::dtype::of<std::complex<float>>())) {
        auto sv_buf = state.request(true);
        auto* sv_ptr = static_cast<std::complex<float>*>(sv_buf.ptr);
        py::gil_scoped_release release;
        apply_gate_2q_raw<float>(sv_ptr, u_ptr, q0, q1, num_qubits);
    } else {
        throw std::invalid_argument("statevector dtype must be complex128 or complex64.");
    }
}

static void py_apply_pauli_inplace(
    py::array state,
    int pauli_code,
    int target,
    int num_qubits
) {
    validate_statevector_array(state, num_qubits, true);
    if (target < 0 || target >= num_qubits) {
        throw std::out_of_range("target qubit index out of bounds.");
    }
    if (pauli_code < 0 || pauli_code > 3) {
        throw std::invalid_argument("pauli_code must be 0 (I), 1 (X), 2 (Y), or 3 (Z).");
    }

    if (state.dtype().is(py::dtype::of<std::complex<double>>())) {
        auto sv_buf = state.request(true);
        auto* sv_ptr = static_cast<std::complex<double>*>(sv_buf.ptr);
        py::gil_scoped_release release;
        apply_pauli_raw<double>(sv_ptr, pauli_code, target, num_qubits);
    } else if (state.dtype().is(py::dtype::of<std::complex<float>>())) {
        auto sv_buf = state.request(true);
        auto* sv_ptr = static_cast<std::complex<float>*>(sv_buf.ptr);
        py::gil_scoped_release release;
        apply_pauli_raw<float>(sv_ptr, pauli_code, target, num_qubits);
    } else {
        throw std::invalid_argument("statevector dtype must be complex128 or complex64.");
    }
}

static bool py_apply_amplitude_damping_step_inplace(
    py::array state,
    int target,
    int num_qubits,
    double gamma,
    double rand_u
) {
    validate_statevector_array(state, num_qubits, true);
    if (target < 0 || target >= num_qubits) {
        throw std::out_of_range("target qubit index out of bounds.");
    }

    if (state.dtype().is(py::dtype::of<std::complex<double>>())) {
        auto sv_buf = state.request(true);
        auto* sv_ptr = static_cast<std::complex<double>*>(sv_buf.ptr);
        py::gil_scoped_release release;
        return apply_amplitude_damping_raw<double>(sv_ptr, target, num_qubits, gamma, rand_u);
    } else if (state.dtype().is(py::dtype::of<std::complex<float>>())) {
        auto sv_buf = state.request(true);
        auto* sv_ptr = static_cast<std::complex<float>*>(sv_buf.ptr);
        py::gil_scoped_release release;
        return apply_amplitude_damping_raw<float>(sv_ptr, target, num_qubits, gamma, rand_u);
    } else {
        throw std::invalid_argument("statevector dtype must be complex128 or complex64.");
    }
}

static double py_expectation_pauli_statevector(
    py::array state,
    const std::string& pauli_str
) {
    if (state.ndim() != 1) {
        throw std::invalid_argument("statevector must be a 1D contiguous NumPy array.");
    }
    if (!(state.flags() & py::array::c_style)) {
        throw std::invalid_argument("statevector must be C-contiguous.");
    }
    const int num_qubits = static_cast<int>(pauli_str.size());
    validate_statevector_array(state, num_qubits, false);

    uint64_t x_mask = 0ULL;
    uint64_t z_mask = 0ULL;
    int y_count = 0;

    for (int q = 0; q < num_qubits; ++q) {
        char ch = pauli_str[static_cast<size_t>(q)];
        if (ch == 'I' || ch == 'i') {
            continue;
        } else if (ch == 'X' || ch == 'x') {
            x_mask |= (uint64_t{1} << q);
        } else if (ch == 'Y' || ch == 'y') {
            x_mask |= (uint64_t{1} << q);
            z_mask |= (uint64_t{1} << q);
            ++y_count;
        } else if (ch == 'Z' || ch == 'z') {
            z_mask |= (uint64_t{1} << q);
        } else {
            throw std::invalid_argument("Invalid Pauli character; expected I, X, Y, or Z.");
        }
    }

    if (state.dtype().is(py::dtype::of<std::complex<double>>())) {
        auto sv_buf = state.request(false);
        const auto* sv_ptr = static_cast<const std::complex<double>*>(sv_buf.ptr);
        py::gil_scoped_release release;
        return expectation_pauli_raw<double>(sv_ptr, x_mask, z_mask, y_count, num_qubits);
    } else if (state.dtype().is(py::dtype::of<std::complex<float>>())) {
        auto sv_buf = state.request(false);
        const auto* sv_ptr = static_cast<const std::complex<float>*>(sv_buf.ptr);
        py::gil_scoped_release release;
        return expectation_pauli_raw<float>(sv_ptr, x_mask, z_mask, y_count, num_qubits);
    } else {
        throw std::invalid_argument("statevector dtype must be complex128 or complex64.");
    }
}

static py::array_t<std::complex<double>> py_fuse_matrices_numpy(
    const std::vector<py::array_t<std::complex<double>, py::array::c_style | py::array::forcecast>>& matrices
) {
    if (matrices.empty()) {
        throw std::invalid_argument("Cannot fuse an empty list of matrices.");
    }
    auto first_buf = matrices[0].request();
    if (first_buf.ndim != 2 || first_buf.shape[0] != first_buf.shape[1] || first_buf.shape[0] <= 0) {
        throw std::invalid_argument("Matrices must be non-empty square 2D arrays.");
    }
    const size_t dim = static_cast<size_t>(first_buf.shape[0]);

    py::array_t<std::complex<double>> result({static_cast<py::ssize_t>(dim), static_cast<py::ssize_t>(dim)});
    auto res_buf = result.request(true);
    auto* fused = static_cast<std::complex<double>*>(res_buf.ptr);

    std::vector<std::complex<double>> cur(dim * dim, std::complex<double>(0.0, 0.0));
    std::vector<std::complex<double>> next(dim * dim, std::complex<double>(0.0, 0.0));
    for (size_t i = 0; i < dim; ++i) {
        cur[i * dim + i] = std::complex<double>(1.0, 0.0);
    }

    for (const auto& m_arr : matrices) {
        auto mb = m_arr.request();
        if (mb.ndim != 2 || static_cast<size_t>(mb.shape[0]) != dim || static_cast<size_t>(mb.shape[1]) != dim) {
            throw std::invalid_argument("All matrices in fusion chain must have identical square dimensions.");
        }
        const auto* A = static_cast<const std::complex<double>*>(mb.ptr);
        std::fill(next.begin(), next.end(), std::complex<double>(0.0, 0.0));

        // next = A * cur
        for (size_t i = 0; i < dim; ++i) {
            for (size_t k = 0; k < dim; ++k) {
                const std::complex<double> aik = A[i * dim + k];
                for (size_t j = 0; j < dim; ++j) {
                    next[i * dim + j] += aik * cur[k * dim + j];
                }
            }
        }
        cur.swap(next);
    }

    std::memcpy(fused, cur.data(), dim * dim * sizeof(std::complex<double>));
    return result;
}

} // namespace quacomp

PYBIND11_MODULE(quacomp_cpp, m) {
    m.doc() = "QuaComp High-Performance C++17 Zero-Copy Statevector, MCWF & Gate Fusion Extension";

    m.def("is_cpp_extension_available", []() { return true; }, "Check if C++ extension is loaded.");
    m.def("has_statevector_kernels", []() { return true; }, "Check if zero-copy statevector/Pauli kernels are available.");
    m.def("has_openmp", []() {
#ifdef _OPENMP
        return true;
#else
        return false;
#endif
    }, "Check whether the extension was compiled with OpenMP multithreading.");
    m.def("max_threads", []() {
#ifdef _OPENMP
        return omp_get_max_threads();
#else
        return 1;
#endif
    }, "Return maximum OpenMP thread count available to the native extension.");
    m.def("version", []() { return "1.0.0"; }, "C++ extension version string.");

    // Legacy matrix fusion API
    m.def("matmul", &quacomp::matmul, "General complex matrix multiplication C = A * B");
    m.def("matmul_2x2", &quacomp::matmul_2x2, "Fast 2x2 complex matrix multiplication");
    m.def("matmul_4x4", &quacomp::matmul_4x4, "Fast 4x4 complex matrix multiplication");
    m.def("kronecker_product", &quacomp::kronecker_product, "Kronecker tensor product C = A (x) B");
    m.def("fuse_matrices", &quacomp::fuse_matrices, "Single-pass sequential gate fusion U_fused = U_k * ... * U_1");

    // Zero-copy NumPy buffer-protocol kernels (fp64 complex128 & fp32 complex64)
    m.def("fuse_matrices_numpy", &quacomp::py_fuse_matrices_numpy, "Zero-copy sequential gate fusion on NumPy arrays");
    m.def("apply_gate_1q_inplace", &quacomp::py_apply_gate_1q_inplace, "In-place 1-qubit gate application on C-contiguous complex64/complex128 statevector");
    m.def("apply_gate_2q_inplace", &quacomp::py_apply_gate_2q_inplace, "In-place 2-qubit gate application on C-contiguous complex64/complex128 statevector");
    m.def("apply_pauli_inplace", &quacomp::py_apply_pauli_inplace, "In-place Pauli X/Y/Z jump on C-contiguous complex64/complex128 statevector");
    m.def("apply_amplitude_damping_step_inplace", &quacomp::py_apply_amplitude_damping_step_inplace, "Fused 2-pass MCWF amplitude damping + renormalization in-place");
    m.def("expectation_pauli_statevector", &quacomp::py_expectation_pauli_statevector, "Zero-allocation O(2^n) Pauli string expectation value");
}
