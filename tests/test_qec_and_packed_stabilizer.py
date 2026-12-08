import os
import time
import numpy as np
import pytest
from qiskit import QuantumCircuit

from src.engine.stabilizer import StabilizerTableau, simulate_stabilizer
from src.engine.entanglement import (
    gf2_rank,
    gf2_rank_packed,
    calculate_stabilizer_entanglement_entropy,
)
from src.engine.observables import expectation_stabilizer
from src.engine.circuits import (
    generate_repetition_code_circuit,
    generate_surface_code_circuit,
    get_rotated_surface_code_stabilizers,
)
from src.engine.parser import load_qasm
from src.engine.complexity import analyze_circuit_complexity, select_optimal_solver
from cli.runner import run_single_simulation


class TestBitPackedUint64Stabilizer:
    """Verify bit-packed uint64 StabilizerTableau correctness across multi-word boundaries."""

    def test_phase_sum_packed_matches_reference_all_16_cases(self):
        for x1 in (0, 1):
            for z1 in (0, 1):
                for x2 in (0, 1):
                    for z2 in (0, 1):
                        g_ref = int(
                            StabilizerTableau._phase_exponent_g(
                                np.array([x1]), np.array([z1]),
                                np.array([x2]), np.array([z2]),
                            )[0]
                        )
                        g_packed = int(
                            StabilizerTableau._phase_sum_packed(
                                np.array([x1], dtype=np.uint64),
                                np.array([z1], dtype=np.uint64),
                                np.array([x2], dtype=np.uint64),
                                np.array([z2], dtype=np.uint64),
                            )
                        )
                        assert g_packed == g_ref

    def test_multi_word_130_qubit_cross_boundary_operations_and_entropy(self):
        """Exercise qubits spanning 3 uint64 words (0..63, 64..127, 128..129)."""
        n = 130
        tab = StabilizerTableau(n)
        assert tab.num_words == 3
        assert tab.x_packed.dtype == np.uint64
        assert tab.x_packed.shape == (2 * n + 1, 3)

        # Create 3 Bell pairs crossing every uint64 word boundary: (0, 65), (63, 64), (62, 129)
        pairs = [(0, 65), (63, 64), (62, 129)]
        for a, b in pairs:
            tab.apply_h(a)
            tab.apply_cx(a, b)
        # Apply phase/swap gates across boundaries and invert swap to test bit shuffling
        tab.apply_s(63)
        tab.apply_sdg(63)
        tab.apply_swap(63, 128)
        tab.apply_swap(63, 128)

        # Check Bell expectations <Z_a Z_b> = +1 and <X_a X_b> = +1 across word boundaries
        for a, b in pairs:
            p_zz = ["I"] * n
            p_zz[a] = "Z"
            p_zz[b] = "Z"
            p_xx = ["I"] * n
            p_xx[a] = "X"
            p_xx[b] = "X"
            assert expectation_stabilizer(tab, "".join(p_zz)) == pytest.approx(1.0)
            assert expectation_stabilizer(tab, "".join(p_xx)) == pytest.approx(1.0)

        # Cut A = {0..63} crosses all 3 Bell pairs -> exact entanglement entropy = 3.0 ebits
        s_cut = calculate_stabilizer_entanglement_entropy(tab, list(range(64)))
        assert s_cut == pytest.approx(3.0)

        # Verify bit-packed gf2_rank matches unpacked gf2_rank on random binary matrix
        rng = np.random.default_rng(123)
        rand_bin = rng.integers(0, 2, size=(40, 130), dtype=np.uint8)
        # Reference slow check via numpy SVD over R wouldn't match GF(2), verify self-consistency with packed
        pad = 3 * 64 - 130
        packed = np.packbits(
            np.pad(rand_bin, ((0, 0), (0, pad))), axis=1, bitorder="little"
        ).view("<u8").astype(np.uint64)
        assert gf2_rank(rand_bin) == gf2_rank_packed(packed, num_cols=130)

    def test_1000_qubit_ghz_memory_and_speed_scaling(self):
        """Simulate a 1,000-qubit maximally entangled GHZ state in < 600 KB and < 3s."""
        n = 1000
        t0 = time.perf_counter()
        tab = StabilizerTableau(n)
        tab.apply_h(0)
        for q in range(n - 1):
            tab.apply_cx(q, q + 1)
        counts = tab.sample_measurements(shots=64, seed=42)
        s_ebits = calculate_stabilizer_entanglement_entropy(tab)
        elapsed = time.perf_counter() - t0

        assert tab.tableau_memory_bytes < 600 * 1024  # ~502 KB vs ~4 MB unpacked uint8
        assert elapsed < 3.0
        assert set(counts.keys()) <= {"0" * n, "1" * n}
        assert sum(counts.values()) == 64
        assert s_ebits == pytest.approx(1.0)


class TestQECBenchmarks:
    """Verify Bit-Flip Repetition Code and Rotated Planar Surface Code QEC suites."""

    def test_repetition_code_noiseless_and_single_error_syndrome(self):
        qc = generate_repetition_code_circuit(distance=5, rounds=1, initial_logical_state=0)
        assert qc.num_qubits == 9
        assert qc.num_clbits == 4

        res = simulate_stabilizer(qc, shots=128, seed=42)
        assert res["counts"] == {"0000": 128}

        # Inject a deterministic bit-flip X error on data qubit 2 -> flips ancillas 1 and 2
        qc_err = QuantumCircuit(9, 4)
        qc_err.x(2)
        qc_err.compose(qc, inplace=True)
        res_err = simulate_stabilizer(qc_err, shots=64, seed=42)
        # Classical register c[3]c[2]c[1]c[0] -> c[1]=1, c[2]=1 => "0110"
        assert res_err["counts"] == {"0110": 64}

        # Noisy 101-qubit (d=51) repetition code produces non-zero error syndromes
        qc_101 = generate_repetition_code_circuit(distance=51, rounds=1)
        assert qc_101.num_qubits == 101
        res_noisy = simulate_stabilizer(qc_101, shots=128, seed=7, noise_level="medium")
        assert res_noisy["counts"].get("0" * 50, 0) < 128
        assert res_noisy["pauli_jump_count"] > 0

    def test_rotated_surface_code_commutativity_and_multiroun_stability(self):
        for d in (3, 5, 7):
            x_plq, z_plq = get_rotated_surface_code_stabilizers(d)
            expected_each = (d * d - 1) // 2
            assert len(x_plq) == expected_each
            assert len(z_plq) == expected_each

            # Every X stabilizer must share an even number (0 or 2) of data qubits with every Z stabilizer
            for xp in x_plq:
                sx = set(xp)
                for zp in z_plq:
                    assert len(sx.intersection(zp)) % 2 == 0

        # Distance-3 rotated surface code (17 qubits): 2 noiseless rounds must repeat identically
        qc_r2 = generate_surface_code_circuit(distance=3, rounds=2)
        assert qc_r2.num_qubits == 17
        assert qc_r2.num_clbits == 16  # 8 ancillas * 2 rounds

        res_r2 = simulate_stabilizer(qc_r2, shots=32, seed=42)
        for bitstr in res_r2["counts"].keys():
            # Little-endian Qiskit string: left 8 bits = round 2 (c[15..8]), right 8 bits = round 1 (c[7..0])
            round2_bits = bitstr[:8]
            round1_bits = bitstr[8:]
            assert round2_bits == round1_bits, f"Noiseless syndrome mismatch: r1={round1_bits}, r2={round2_bits}"
            # Upper 4 bits of each round are Z-stabilizers -> deterministically '0000' from |0>^9
            assert round1_bits[:4] == "0000"

    def test_surface_code_qasm_files_and_cli_runner_integration(self):
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for fname, expected_q, expected_z_anc in (
            ("surface_code_d5.qasm", 49, 12),
            ("surface_code_d7.qasm", 97, 24),
        ):
            qasm_path = os.path.join(repo_root, "benchmarks", fname)
            assert os.path.exists(qasm_path)
            parsed = load_qasm(qasm_path)
            assert parsed.num_qubits == expected_q

            prof = analyze_circuit_complexity(parsed)
            route = select_optimal_solver(prof, requested_method="auto")
            assert route["selected_solver"] == "stabilizer"

            res = simulate_stabilizer(parsed, shots=64, seed=42)
            assert res["success"] is True
            for bs in res["counts"].keys():
                assert bs[:expected_z_anc] == "0" * expected_z_anc

        # Verify CLI runner end-to-end with workload_type="qec_surface" and "qec_rep"
        r_surf = run_single_simulation(
            qubits=17, workload_type="qec_surface", depth=1, method="auto", runs=1, shots=64
        )
        assert r_surf["success"] is True
        assert r_surf["qubits"] == 17
        assert r_surf["method"] == "stabilizer"

        r_rep = run_single_simulation(
            qubits=11, workload_type="qec_rep", depth=1, method="auto", runs=1, shots=64
        )
        assert r_rep["success"] is True
        assert r_rep["qubits"] == 11
        assert r_rep["method"] == "stabilizer"

    def test_qec_input_validation(self):
        with pytest.raises(ValueError):
            generate_repetition_code_circuit(distance=1)
        with pytest.raises(ValueError):
            generate_repetition_code_circuit(distance=3, rounds=0)
        with pytest.raises(ValueError):
            generate_repetition_code_circuit(distance=3, initial_logical_state=2)
        with pytest.raises(ValueError):
            get_rotated_surface_code_stabilizers(4)  # Even distance invalid
        with pytest.raises(ValueError):
            generate_surface_code_circuit(distance=3, rounds=0)
