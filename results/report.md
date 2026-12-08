# QuaComp Benchmark Report
Generated on: `2026-12-08 08:11:06`

---

## Benchmark Summary
### Hardware Benchmark Overview (QuaComp Synthetic Index)
| Benchmark Metric | Measured Value | Performance Tier / Status |
| :--- | :---: | :---: |
| **QuaComp Synthetic Index (QSI)** | `5,619.54` pts | **Mid-Range** |
| **Capacity Metric (2^n)** | `1,048,576` | Max `20` qubits simulated |
| **Throughput Metric** | `1,316.87 gates/s` | Dynamic sensitivity scale |
| **Execution Latency (Mean)** | `0.1671s` | ± `0.0079s` (3 runs) |
| **Simulation Method** | `Statevector` | Acceleration: Standard CPU |

### Formal Academic Metrics (Quantum HPC Standards)
| Academic Metric | Measured Value | Standard / Significance |
| :--- | :---: | :--- |
| **Normalized Gate Throughput** | `1.3169 kGates/s` | `220` total gates processed |
| **Effective Memory Bandwidth** | `44.1869 GB/s` | Arithmetic Intensity: `0.4375 FLOPs/Byte` (Memory-bound) |
| **Energy-Delay Product (EDP)** | `1.576758 J · s` | Energy-delay efficiency (Lower indicates superior efficiency) |
| **Quantum Volume Certification** | `Not Evaluated` | Heavy Output Probability: `N/A` (Threshold: > 0.6667) |
| **Quantum State Fidelity** | `100.00%` | Statevector fidelity against ideal analytical target |

---

> **Hardware Energy Telemetry:** `[Sensor: TDP Estimate]` `9.4381 J` (Avg Power: `8.19 W`, EQO: `42900.63 µJ/gate` | `Windows Dynamic TDP Model`)

---

## System Metadata & Telemetry
| Parameter | System Value |
| :--- | :--- |
| **CPU Name** | AMD Ryzen 3 5300U with Radeon Graphics |
| **Total Physical RAM** | 11.33 GB |
| **Operating System** | Windows (11) |
| **Python Version** | 3.13.3 |

---

## Detailed Simulation Runs
| Qubits | Method | Noise Profile | Workload | Total Gates | Latency (Mean ± Std Dev) | Fidelity % | Avg CPU % | RAM Status | Success |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 10 | statevector | none | QFT | 60 | 0.0137 ± 0.0090s | 100.00% | 61.8% | SAFE | SUCCESS |
| 15 | statevector | none | QFT | 127 | 0.0173 ± 0.0018s | 100.00% | 92.5% | SAFE | SUCCESS |
| 20 | statevector | none | QFT | 220 | 0.1671 ± 0.0079s | 100.00% | 60.4% | SAFE | SUCCESS |

---

## Circuit Complexity & Auto-Solver Routing
| Qubits | Workload | Clifford Gates | Non-Clifford Gates | Magic Density | Max Interaction Dist | Entanglement Topology | Selected Solver |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 10 | QFT | 15 | 45 | 0.7500 | 9 | all_to_all_long_range | `statevector` |
| 15 | QFT | 22 | 105 | 0.8268 | 14 | all_to_all_long_range | `statevector` |
| 20 | QFT | 30 | 190 | 0.8636 | 19 | all_to_all_long_range | `statevector` |

---

## Quantum Observables & Bipartite Entanglement
| Qubits | Workload | Solver | Precision | Bipartite Entanglement Entropy | ZZ Correlation ⟨Z_0 Z_(n-1)⟩ | Ising Energy Expectation ⟨H_Ising⟩ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 10 | QFT | statevector | fp64 | 0.0000 ebits | +0.0000 | +0.0000 |
| 15 | QFT | statevector | fp64 | 0.0000 ebits | +0.0000 | +0.0000 |
| 20 | QFT | statevector | fp64 | N/A | N/A | N/A |

---

## Hardware Power & Energy Telemetry (EQO)
| Qubits | Workload | Avg Power (W) | Total Energy (J) | EQO (µJ/Gate) | Telemetry Backend & Source |
| :---: | :---: | :---: | :---: | :---: | :--- |
| 10 | QFT | 7.44 W | 5.3539 J | 89231.38 µJ | `[Sensor: TDP Estimate]` Windows Dynamic TDP Model |
| 15 | QFT | 7.41 W | 5.2467 J | 41312.51 µJ | `[Sensor: TDP Estimate]` Windows Dynamic TDP Model |
| 20 | QFT | 8.19 W | 9.4381 J | 42900.63 µJ | `[Sensor: TDP Estimate]` Windows Dynamic TDP Model |

---

## Telemetry Visualizations
![Qubit Vs Latency](qubit_vs_latency.png)

![Qubit Vs Ram](qubit_vs_ram.png)

![Entanglement Entropy](entanglement_entropy.png)


---

## GitHub Ready
This report is formatted and ready to be posted directly into GitHub Issues, pull request reviews, or Discussions.