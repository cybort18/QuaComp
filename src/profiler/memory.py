import psutil


def _bytes_per_amplitude(precision: str = "fp64") -> int:
    """Resolve bytes per complex amplitude: 8 bytes for fp32 (complex64), 16 bytes for fp64 (complex128)."""
    prec_norm = str(precision).lower().strip()
    if prec_norm in ("fp32", "single", "complex64"):
        return 8
    if prec_norm in ("fp64", "double", "complex128"):
        return 16
    raise ValueError(f"Unsupported precision '{precision}'. Must be 'fp64' or 'fp32'.")


def estimate_qubit_ram(num_qubits: int, precision: str = "fp64") -> int:
    """
    Estimate the RAM required for statevector simulation of a given number of qubits.

    Formula:
        RAM (Bytes) = (2^n) * bytes_per_amplitude
        where bytes_per_amplitude = 16 (fp64 / complex128) or 8 (fp32 / complex64).

    Args:
        num_qubits (int): Number of qubits.
        precision (str): Numerical precision ('fp64' or 'fp32'). Default: 'fp64'.

    Returns:
        int: Estimated RAM in bytes.

    Raises:
        TypeError: If num_qubits is not an integer.
        ValueError: If num_qubits is negative or precision is unsupported.
    """
    if not isinstance(num_qubits, int) or isinstance(num_qubits, bool):
        raise TypeError("Number of qubits must be an integer.")
    if num_qubits < 0:
        raise ValueError("Number of qubits must be non-negative.")

    return (2 ** num_qubits) * _bytes_per_amplitude(precision)


def check_memory_safety(
    num_qubits: int,
    method: str = 'statevector',
    device: str = 'CPU',
    state_slicing: bool = False,
    bond_dimension: int = 64,
    precision: str = 'fp64'
) -> tuple[bool, str]:
    """
    Check if simulation is safe to run based on available physical memory (system RAM or GPU VRAM).

    Args:
        num_qubits (int): Number of qubits.
        method (str): Simulation method ('statevector', 'mps'/'matrix_product_state', or 'stabilizer').
        device (str): Compute device ('CPU', 'GPU', or 'MULTI_GPU').
        state_slicing (bool): Whether distributed statevector slicing is active.
        bond_dimension (int): Maximum bond dimension for MPS simulation.
        precision (str): Floating-point precision ('fp64' or 'fp32').

    Returns:
        tuple[bool, str]: (is_safe, message)
    """
    dev_clean = str(device).upper() if device else 'CPU'
    if dev_clean.startswith('GPU') or dev_clean in ('MULTI_GPU', 'GPU:ALL', 'MULTI-GPU'):
        from src.profiler.gpu import check_gpu_vram_safety
        is_multi = dev_clean in ('MULTI_GPU', 'GPU:ALL', 'MULTI-GPU')
        return check_gpu_vram_safety(
            num_qubits,
            method=method,
            device=dev_clean,
            multi_gpu=is_multi,
            state_slicing=state_slicing,
            precision=precision
        )

    vm = psutil.virtual_memory()
    available_ram = vm.available
    available_gb = available_ram / (1024 ** 3)

    method_norm = str(method).lower().strip()

    # Stabilizer Tableau O(n^2) safety check
    if method_norm == 'stabilizer':
        tableau_bytes = (2 * num_qubits + 1) * (2 * num_qubits + 1)
        min_ram_needed = max(50 * (1024 ** 2), tableau_bytes)
        if available_ram < min_ram_needed:
            min_gb = min_ram_needed / (1024 ** 3)
            return False, (
                f"CRITICAL: Available physical RAM ({available_gb:.4f} GB) is lower than "
                f"the baseline threshold required for Stabilizer simulations ({min_gb:.4f} GB)."
            )
        return True, (
            f"SAFE: Stabilizer Tableau O(n^2) simulation selected. Exponential Statevector RAM safety checks bypassed. "
            f"Available RAM: {available_gb:.4f} GB."
        )

    # MPS safety check
    if method_norm in ('mps', 'matrix_product_state'):
        min_ram_needed = 200 * (1024 ** 2)  # 200 MB baseline
        if available_ram < min_ram_needed:
            min_gb = min_ram_needed / (1024 ** 3)
            return False, (
                f"CRITICAL: Available physical RAM ({available_gb:.4f} GB) is lower than "
                f"the baseline threshold required for MPS simulations ({min_gb:.4f} GB)."
            )
        return True, (
            f"SAFE: MPS simulation selected. Exponential Statevector RAM safety checks bypassed. "
            f"Available RAM: {available_gb:.4f} GB."
        )

    # Statevector safety check (precision-aware: fp64 = 16 B/amp, fp32 = 8 B/amp)
    try:
        estimated_ram = estimate_qubit_ram(num_qubits, precision=precision)
    except (TypeError, ValueError) as e:
        return False, str(e)

    prec_label = "fp32" if _bytes_per_amplitude(precision) == 8 else "fp64"
    estimated_gb = estimated_ram / (1024 ** 3)

    if estimated_ram > available_ram:
        return False, (
            f"CRITICAL: Estimated RAM ({estimated_gb:.4f} GB, {prec_label}) exceeds "
            f"available physical RAM ({available_gb:.4f} GB). "
            f"Simulation will likely cause Out-Of-Memory (OOM) crash."
        )

    safety_limit = int(0.85 * available_ram)
    safety_limit_gb = safety_limit / (1024 ** 3)

    if estimated_ram > safety_limit:
        return False, (
            f"WARNING: Estimated RAM ({estimated_gb:.4f} GB, {prec_label}) exceeds "
            f"85% safety threshold of available RAM ({safety_limit_gb:.4f} GB / "
            f"total available: {available_gb:.4f} GB). "
            f"High risk of system instability."
        )

    return True, (
        f"SAFE: Estimated RAM ({estimated_gb:.4f} GB, {prec_label}) is within safe limits. "
        f"Available RAM: {available_gb:.4f} GB (85% threshold: {safety_limit_gb:.4f} GB)."
    )
