from typing import List, Dict, Any, Optional
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text

from src.profiler.telemetry import get_system_metadata
from src.profiler.gpu import get_gpu_metadata
from src.scorer.calculator import calculate_qsim_score, categorize_score, calculate_scoring_breakdown

default_console = Console()

BANNER = r"""
 [bold cyan]  ____             ____                     [/bold cyan]
 [bold cyan] / __ \__  ______ / ___| ___  _ __ ___  _ __ [/bold cyan]
 [bold cyan]/ / / / / / / __ `/ /   / _ \| '_ ` _ \| '_ \ [/bold cyan]
 [bold cyan]/ /_/ / /_/ / /_/ / |__| (_) | | | | | | |_) |[/bold cyan]
 [bold cyan]\___\_\__,_/\__,_/\____/\___/|_| |_| |_| .__/ [/bold cyan]
 [bold cyan]                                       |_|    [/bold cyan]
 [bold yellow]======= Quantum Computer Simulation Benchmark =======[/bold yellow]
"""

def print_system_info(console: Optional[Console] = None) -> None:
    """Print system hardware and environment metadata in a clean Rich table."""
    c = console or default_console
    metadata = get_system_metadata()
    gpu_meta = get_gpu_metadata()
    table = Table(title="System Metadata & Telemetry", show_header=True, header_style="bold magenta", expand=False)
    table.add_column("Parameter", style="cyan")
    table.add_column("System Value", style="green")

    table.add_row("CPU Name", metadata["cpu_name"])
    table.add_row("CPU Physical / Logical Cores", f"{metadata['cpu_count_physical']} cores / {metadata['cpu_count_logical']} threads")
    table.add_row("Total Physical RAM", f"{metadata['total_ram_gb']:.2f} GB")

    if gpu_meta["has_gpu"]:
        aer_status = "Available (CUDA)" if gpu_meta["aer_gpu_supported"] else "CPU-only Backend"
        gpu_label = gpu_meta["gpu_name"]
        if gpu_meta.get("gpu_count", 1) > 1:
            gpu_label = f"{gpu_meta['gpu_count']}x GPUs ({gpu_meta['gpu_name']})"
        table.add_row("GPU Hardware", f"{gpu_label} [dim](Aer: {aer_status})[/dim]")
        if gpu_meta["total_vram_gb"] > 0:
            table.add_row("Total GPU VRAM", f"{gpu_meta['total_vram_gb']:.2f} GB" + (" (Aggregated)" if gpu_meta.get("multi_gpu_supported") else ""))

    table.add_row("Operating System", f"{metadata['os_name']} ({metadata['os_release']})")
    table.add_row("Python Version", metadata["python_version"])

    c.print(table)
    c.print()

def display_results(results: List[Dict[str, Any]], console: Optional[Console] = None) -> None:
    """Display benchmark execution results, entanglement analysis, and final score summary."""
    c = console or default_console
    table = Table(title="Simulation Benchmark Results", show_header=True, header_style="bold magenta", expand=False)
    table.add_column("Qubits", style="cyan", justify="center")
    table.add_column("Workload", style="white", justify="center")
    table.add_column("Method", style="magenta", justify="center")
    table.add_column("Device", style="bold cyan", justify="center")
    table.add_column("Noise", style="yellow", justify="center")
    table.add_column("Gates", style="white", justify="right")
    table.add_column("Latency (Mean +/- Std)", style="yellow", justify="right")
    table.add_column("CPU", style="cyan", justify="right")
    table.add_column("Fidelity", style="green", justify="right")
    table.add_column("RAM", style="bold", justify="center")
    table.add_column("Outcome", style="bold", justify="center")

    successful_runs = [r for r in results if r["success"]]

    for r in results:
        ram_style = "green" if r["ram_status"] == "SAFE" else "red"
        outcome_str = "[bold green]PASS[/bold green]" if r["success"] else "[bold red]FAIL[/bold red]"

        method_label = r.get("method", "statevector").upper()
        if method_label == "MATRIX_PRODUCT_STATE":
            method_label = "MPS"
        elif method_label == "STABILIZER":
            method_label = "STABILIZER (CHP)"
        if r.get("bond_dimension"):
            method_label += f" (chi={r['bond_dimension']})"

        if r.get("physical_noise_profile"):
            noise_label = f"QPU:{r['physical_noise_profile'][:8]}"
        else:
            noise_label = r.get("noise_level", "none").upper()

        fidelity_str = f"{r['fidelity']:.1f}%" if (noise_label != "NONE" or r.get("physical_noise_profile")) else "100.0%"

        runs_count = r.get("runs_count", 1)
        mean_lat = r.get("mean_latency", r.get("latency", 0.0))
        std_lat = r.get("std_latency", 0.0)

        if runs_count > 1 and r["success"]:
            latency_str = f"{mean_lat:.4f}s [dim]+/-{std_lat:.3f}s[/dim]"
        elif r["success"]:
            latency_str = f"{mean_lat:.4f}s"
        else:
            latency_str = "-"

        device_label = r.get("device", "CPU").upper()
        if r.get("accelerator_badge"):
            device_display = f"{r['accelerator_badge']} {device_label}"
        elif device_label == "GPU":
            device_display = "[bold cyan]GPU[/bold cyan]"
        elif device_label == "MULTI_GPU":
            device_display = "[bold magenta]MULTI-GPU[/bold magenta]"
        else:
            device_display = "[dim]CPU[/dim]"

        table.add_row(
            str(r["qubits"]),
            r["workload_label"],
            method_label,
            device_display,
            noise_label,
            str(r["gates"]) if r["success"] else "-",
            latency_str,
            f"{r['cpu_usage']:.1f}%" if r["success"] else "-",
            fidelity_str if r["success"] else "-",
            f"[{ram_style}]{r['ram_status']}[/{ram_style}]",
            outcome_str
        )

    c.print(table)
    c.print()

    if not successful_runs:
        c.print(Panel("[bold red]No simulations completed successfully. Unable to calculate benchmark score.[/bold red]", title="Score Summary", border_style="red", expand=False))
        return

    # Render Matrix Product State (MPS) Tensor Telemetry Table if present
    mps_runs = [r for r in successful_runs if r.get("method") in ('mps', 'matrix_product_state') or r.get("mps_fidelity") is not None]
    if mps_runs:
        mps_table = Table(title="Matrix Product State (MPS) Tensor Telemetry", show_header=True, header_style="bold cyan", expand=False)
        mps_table.add_column("Qubits", style="cyan", justify="center")
        mps_table.add_column("Workload", style="white", justify="center")
        mps_table.add_column("Max Bond Dim (chi)", style="bold yellow", justify="center")
        mps_table.add_column("Active Bond (chi_act)", style="yellow", justify="center")
        mps_table.add_column("SVD Fidelity", style="bold green", justify="right")
        mps_table.add_column("Truncation Error (eps)", style="magenta", justify="right")
        mps_table.add_column("SWAP Count", style="cyan", justify="center")
        mps_table.add_column("RAM Savings vs SV", style="bold green", justify="right")

        for mr in mps_runs:
            fid_val = mr.get("mps_fidelity")
            if fid_val is None:
                fid_val = 1.0
            trunc_err = mr.get("cumulative_truncation_error")
            if trunc_err is None:
                trunc_err = 0.0
            max_b = mr.get("max_bond_dim") or mr.get("bond_dimension", 64)
            act_b = mr.get("max_active_bond_dim", 1)
            swaps = mr.get("swap_count", 0)
            ram_s = mr.get("mps_ram_savings") or mr.get("ram_savings", {})
            savings_pct = f"{ram_s['savings_percent']:.1f}%" if (ram_s and "savings_percent" in ram_s) else "-"

            mps_table.add_row(
                str(mr["qubits"]),
                mr.get("workload_label", "MPS"),
                str(max_b),
                str(act_b),
                f"{fid_val * 100.0:.4f}%",
                f"{trunc_err:.2e}",
                str(swaps),
                savings_pct
            )
        c.print(mps_table)
        c.print()

    # Render Entanglement & Simulation Hardness Table if metrics are present
    entropy_runs = [r for r in successful_runs if r.get("entanglement_metrics") and "von_neumann_entropy" in r["entanglement_metrics"]]
    if entropy_runs:
        ent_table = Table(title="Entanglement Entropy & Simulation Hardness Analysis", show_header=True, header_style="bold magenta", expand=False)
        ent_table.add_column("Qubits", style="cyan", justify="center")
        ent_table.add_column("Workload", style="white", justify="center")
        ent_table.add_column("Von Neumann Entropy (SvN)", style="bold yellow", justify="right")
        ent_table.add_column("Max Bipartite Bound", style="dim white", justify="right")
        ent_table.add_column("Schmidt Rank", style="cyan", justify="center")
        ent_table.add_column("Entanglement Regime", style="green", justify="center")
        ent_table.add_column("MPS Complexity Tier", style="bold magenta", justify="center")

        for er in entropy_runs:
            em = er["entanglement_metrics"]
            ent_table.add_row(
                str(er["qubits"]),
                er["workload_label"],
                f"{em['von_neumann_entropy']:.4f} bits",
                f"{em['max_possible_entropy']:.1f}",
                str(em["schmidt_rank"]),
                em["entanglement_regime"],
                em["mps_hardness"]
            )
        c.print(ent_table)
        c.print()

    # Render Hardware Energy & Power Telemetry Table if present
    energy_runs = [r for r in successful_runs if r.get("energy_metrics") and "total_energy_joules" in r["energy_metrics"]]
    if energy_runs:
        en_table = Table(title="Hardware Power & Energy Telemetry (EQO)", show_header=True, header_style="bold green", expand=False)
        en_table.add_column("Qubits", style="cyan", justify="center")
        en_table.add_column("Workload", style="white", justify="center")
        en_table.add_column("Avg Power", style="yellow", justify="right")
        en_table.add_column("Total Energy", style="bold yellow", justify="right")
        en_table.add_column("EQO (uJ/Gate)", style="bold green", justify="right")
        en_table.add_column("Telemetry Backend", style="dim cyan", justify="center")

        for enr in energy_runs:
            enm = enr["energy_metrics"]
            backend_raw = str(enm.get("energy_backend", "Generic Model"))
            if "rapl" in backend_raw.lower():
                sensor_badge = "[bold green][Sensor: RAPL][/bold green]"
            else:
                sensor_badge = "[bold yellow][Sensor: TDP Estimate][/bold yellow]"
            source_display = f"{sensor_badge} {backend_raw}"
            en_table.add_row(
                str(enr["qubits"]),
                enr["workload_label"],
                f"{enm.get('average_power_watts', 0.0):.2f} W",
                f"{enm.get('total_energy_joules', 0.0):.4f} J",
                f"{enm.get('eqo_microjoules', 0.0):.2f} uJ",
                source_display
            )
        c.print(en_table)
        c.print()

    # Render Quantum Volume Certification Table if present
    qv_runs = [r for r in successful_runs if r.get("qv_metrics") and "heavy_output_probability" in r["qv_metrics"]]
    if qv_runs:
        qv_table = Table(title="Quantum Volume (QV) Verification & Heavy Output Analysis", show_header=True, header_style="bold blue", expand=False)
        qv_table.add_column("Qubits", style="cyan", justify="center")
        qv_table.add_column("Noise Calibration", style="dim white", justify="left")
        qv_table.add_column("Fidelity", style="bold cyan", justify="right")
        qv_table.add_column("Heavy Prob (h_prob)", style="bold yellow", justify="right")
        qv_table.add_column("2-Sigma Lower Bound", style="white", justify="right")
        qv_table.add_column("Threshold", style="dim white", justify="center")
        qv_table.add_column("Status", style="bold green", justify="center")
        for qvr in qv_runs:
            qvm = qvr["qv_metrics"]
            status_str = "[bold green]CERTIFIED (PASSED)[/bold green]" if qvm["qv_certified"] else "[bold red]FAILED[/bold red]"
            noise_lbl = qvr.get("physical_noise_profile") or qvr.get("noise_level", "none")
            fid_lbl = f"{qvr.get('fidelity', 100.0):.2f}%"
            qv_table.add_row(
                str(qvr["qubits"]),
                noise_lbl,
                fid_lbl,
                f"{qvm['heavy_output_probability']:.4f}",
                f"{qvm['lower_confidence_bound_2sigma']:.4f}",
                "> 0.6667",
                status_str
            )
        c.print(qv_table)
        c.print()

    # Render OpenQASM 2.0 Circuit Telemetry Table if present
    qasm_runs = [r for r in successful_runs if r.get("qasm_metrics")]
    if qasm_runs:
        qasm_table = Table(title="OpenQASM 2.0 Circuit Telemetry", show_header=True, header_style="bold magenta", expand=False)
        qasm_table.add_column("Circuit Name", style="bold yellow")
        qasm_table.add_column("Qubits", style="cyan", justify="center")
        qasm_table.add_column("Depth", style="bold magenta", justify="center")
        qasm_table.add_column("Total Gates", style="white", justify="right")
        qasm_table.add_column("1-Qubit", style="dim white", justify="right")
        qasm_table.add_column("2-Qubit", style="bold green", justify="right")
        qasm_table.add_column("Parse Time", style="dim cyan", justify="right")
        for qr in qasm_runs:
            qm = qr["qasm_metrics"]
            qasm_table.add_row(
                str(qm.get("name", "circuit")),
                str(qr["qubits"]),
                str(qm.get("depth", "-")),
                str(qm.get("total_gates", qr["gates"])),
                str(qm.get("one_qubit_gates", "-")),
                str(qm.get("two_qubit_gates", "-")),
                f"{qm.get('parse_latency', 0.0) * 1000.0:.2f} ms"
            )
        c.print(qasm_table)
        c.print()

    # Calculate final composite heuristic score using best successful run
    best_run = max(successful_runs, key=lambda x: x["qubits"])
    max_qubits = best_run["qubits"]
    gates = best_run["gates"]
    mean_latency = best_run.get("mean_latency", best_run.get("latency", 0.0))
    best_fidelity = best_run.get("fidelity", 100.0)
    best_energy = best_run.get("energy_metrics", {})
    total_energy_j = best_energy.get("total_energy_joules") if best_energy else None

    score = calculate_qsim_score(max_qubits, gates, mean_latency, fidelity=best_fidelity)
    category = categorize_score(score)
    breakdown = calculate_scoring_breakdown(
        max_qubits,
        gates,
        mean_latency,
        fidelity=best_fidelity,
        energy_joules=total_energy_j,
        sim_method=best_run.get("method", "statevector"),
        precision=best_run.get("precision", "fp64"),
        active_bond_dim=best_run.get("max_active_bond_dim") or best_run.get("bond_dimension") or 16
    )

    tier_colors = {
        "Entry-Level": "blue",
        "Mid-Range": "green",
        "High-Performance": "yellow",
        "Extreme Workstation": "magenta"
    }
    color = tier_colors.get(category, "white")

    panel_content = Text()
    panel_content.append("QuaComp Synthetic Index (QSI): ", style="bold")
    panel_content.append(f"{score:,.2f} pts\n", style=f"bold {color}")
    panel_content.append("Index Formulation: Balanced logarithmic scale of Qubit Capacity, Gate Throughput & Fidelity\n", style="dim white")
    panel_content.append("Scoring Metrics Breakdown:\n", style="bold white")
    panel_content.append(f"  - Capacity Metric:        {breakdown['capacity_metric']:,.0f} (2^{max_qubits})\n", style="dim cyan")
    panel_content.append(f"  - Gate Throughput:        {breakdown['throughput_metric']:,.2f} gates/sec ({breakdown['throughput_kgps']:.3f} kGates/s)\n", style="dim cyan")
    panel_content.append(
        f"  - Effective Bandwidth:    {breakdown['effective_bandwidth_gbps']:.4f} GB/s (AI: {breakdown['arithmetic_intensity_flops_per_byte']:.4f} FLOPs/Byte)\n",
        style="dim cyan"
    )
    panel_content.append(f"  - State Fidelity Factor:  {breakdown['fidelity_factor'] * 100:.1f}%\n", style="dim cyan")
    if breakdown.get("energy_delay_product") is not None:
        panel_content.append(f"  - Energy-Delay Product:   {breakdown['energy_delay_product']:.6f} J·s\n", style="dim cyan")
    panel_content.append("Performance Category: ", style="bold")
    panel_content.append(f"{category}\n", style=f"bold {color}")

    method_used = best_run.get("method", "statevector")
    if method_used in ('mps', 'matrix_product_state') and best_run.get("bond_dimension"):
        method_used = f"MPS (max_bond_dimension={best_run['bond_dimension']})"
    panel_content.append(f"Simulation Method: {method_used}\n", style="cyan")

    if best_run.get("accelerator_badge"):
        panel_content.append(f"Acceleration Engine: {best_run['accelerator_badge']} (Backend: {best_run.get('accelerator_backend', 'N/A')})\n", style="bold cyan")

    noise_used = best_run.get("noise_level", "none")
    if best_run.get("physical_noise_profile"):
        panel_content.append(f"Physical QPU Calibration: {best_run['physical_noise_profile']} (Realistic Kraus Operators)\n", style="bold yellow")
        panel_content.append(f"Quantum State Fidelity: {best_run['fidelity']:.2f}%\n", style="bold cyan")
    elif noise_used != "none":
        panel_content.append(f"NISQ Noise Profile: {noise_used} (synthetic representative)\n", style="bold yellow")
        panel_content.append(f"Quantum State Fidelity: {best_run['fidelity']:.2f}%\n", style="bold cyan")
        panel_content.append(f"CPU Computation Overhead: +{best_run['overhead_ratio']:.2f}%\n", style="magenta")

    ram_savings = best_run.get("ram_savings", {})
    if ram_savings:
        savings_gb = ram_savings["savings_bytes"] / (1024 ** 3)
        panel_content.append(f"MPS RAM Efficiency: {ram_savings['savings_percent']:.2f}% savings (Saved ~{savings_gb:.4f} GB vs Statevector)\n", style="bold green")

    if best_run.get("mps_fidelity") is not None:
        trunc_err = best_run.get("cumulative_truncation_error", 0.0)
        panel_content.append(
            f"MPS SVD Fidelity: {best_run['mps_fidelity'] * 100.0:.4f}% (Truncation Error: {trunc_err:.2e} | Active Bond: {best_run.get('max_active_bond_dim', 1)} | SWAPs: {best_run.get('swap_count', 0)})\n",
            style="bold cyan"
        )

    if best_run.get("entanglement_metrics") and "von_neumann_entropy" in best_run["entanglement_metrics"]:
        em = best_run["entanglement_metrics"]
        panel_content.append(f"Entanglement Entropy: S_vN = {em['von_neumann_entropy']:.4f} bits (Schmidt Rank: {em['schmidt_rank']} | {em['entanglement_regime']})\n", style="bold red")
        panel_content.append(f"MPS Simulation Complexity: {em['mps_hardness']}\n", style="bold magenta")
    elif (
        best_run.get("bipartite_entropy_ebits") is not None
        or best_run.get("end_to_end_zz_expectation") is not None
        or best_run.get("ising_energy_expectation") is not None
    ):
        ent_v = best_run.get("bipartite_entropy_ebits")
        zz_v = best_run.get("end_to_end_zz_expectation")
        ising_v = best_run.get("ising_energy_expectation")
        ent_s = f"{ent_v:.4f} ebits" if ent_v is not None else "N/A"
        zz_s = f"{zz_v:.4f}" if zz_v is not None else "N/A"
        ising_s = f"{ising_v:.4f}" if ising_v is not None else "N/A"
        panel_content.append(
            f"Quantum Observables: S(rho_A) = {ent_s} | <Z_0 Z_(n-1)> = {zz_s} | <H_Ising> = {ising_s}\n",
            style="bold cyan"
        )

    if best_run.get("energy_metrics") and "total_energy_joules" in best_run["energy_metrics"]:
        enm = best_run["energy_metrics"]
        backend_raw = str(enm.get("energy_backend", "Generic Model"))
        sensor_badge = "[Sensor: RAPL]" if "rapl" in backend_raw.lower() else "[Sensor: TDP Estimate]"
        panel_content.append(
            f"Hardware Energy Telemetry: {sensor_badge} {enm.get('total_energy_joules', 0.0):.4f} J (Avg: {enm.get('average_power_watts', 0.0):.2f}W | EQO: {enm.get('eqo_microjoules', 0.0):.2f} uJ/gate)\n",
            style="bold yellow"
        )

    runs_cnt = best_run.get("runs_count", 1)
    std_lat = best_run.get("std_latency", 0.0)
    panel_content.append(f"Statistical Repeatability: {runs_cnt} runs (Mean: {mean_latency:.4f}s, Std Dev: {std_lat:.4f}s)\n", style="dim green")
    panel_content.append(f"Max Qubits Simulated: {max_qubits} qubits (using {gates} gates)", style="italic")

    c.print(Panel(panel_content, title="[bold gold3]Final Benchmark Report[/bold gold3]", border_style=color, expand=False))

def display_help_notice(console: Optional[Console] = None) -> None:
    """Display quick guidance notice when no execution flags are passed."""
    c = console or default_console
    c.print(BANNER)
    c.print("[bold yellow]Please select a benchmark mode or comparison mode:[/bold yellow]")
    c.print("  [cyan]quacomp --quick[/cyan]                                                (Quick 10, 15, 20 qubits benchmark)")
    c.print("  [cyan]quacomp --qasm benchmarks/bell_state.qasm[/cyan]                      (Parse and benchmark standard OpenQASM 2.0 circuit)")
    c.print("  [cyan]quacomp --quick --use-native-kernels[/cyan]                           (Quick benchmark with C++/Metal/CUDA Gate Fusion)")
    c.print("  [cyan]quacomp --quick --noise-profile ibm_brisbane_sample[/cyan]             (Quick benchmark with real physical QPU noise)")
    c.print("  [cyan]quacomp --quick --gpu[/cyan]                                          (Quick benchmark with GPU acceleration)")
    c.print("  [cyan]quacomp --quick --entropy[/cyan]                                      (Quick benchmark with Entanglement Entropy)")
    c.print("  [cyan]quacomp --full[/cyan]                                                 (Incremental stress test)")
    c.print("  [cyan]quacomp --compare <file1.json> <file2.json>[/cyan]                     (Compare two benchmark results)")
    c.print("  [cyan]quacomp --compare results/report.json --target apple_m3[/cyan]         (Compare with reference profile)")
    c.print("  [cyan]quacomp --quick --compare results/registry/example_apple_m3.json[/cyan] (Run benchmark & compare)")
    c.print("\nRun [bold green]quacomp --help[/bold green] for full options.\n")
