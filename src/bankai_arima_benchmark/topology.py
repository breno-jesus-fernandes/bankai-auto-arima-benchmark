"""Physical CPU topology discovery and thread/affinity controls."""
from __future__ import annotations

import os
from pathlib import Path
import platform
import subprocess

BLAS_THREAD_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
)


def select_physical_cpus(allowed: list[int], topology: dict[int, tuple[int, int]], threads: int) -> list[int]:
    """Select nested sets of allowed CPUs, one logical processor per physical core."""
    if threads < 1:
        raise ValueError("threads must be positive")
    cores: dict[tuple[int, int], int] = {}
    for cpu in sorted(allowed):
        if cpu not in topology or any(value < 0 for value in topology[cpu]):
            raise RuntimeError(f"Unverifiable physical topology for CPU {cpu}")
        cores.setdefault(tuple(topology[cpu]), cpu)
    selected = sorted(cores.values())
    if len(selected) < threads:
        raise RuntimeError(f"Need {threads} physical cores; only {len(selected)} verifiable cores available")
    return selected[:threads]


def linux_topology(allowed: list[int], root: Path = Path("/sys/devices/system/cpu")) -> dict[int, tuple[int, int]]:
    topology: dict[int, tuple[int, int]] = {}
    for cpu in sorted(allowed):
        directory = root / f"cpu{cpu}" / "topology"
        try:
            topology[cpu] = tuple(int((directory / name).read_text().strip()) for name in ("physical_package_id", "core_id"))  # type: ignore[assignment]
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"Cannot verify physical topology for CPU {cpu}") from exc
    return topology


def configure_threads(threads: int, method: str, strict_topology: bool = True) -> dict[str, object]:
    """Set thread env vars and Linux CPU affinity BEFORE heavy numerical imports."""
    if threads < 1:
        raise ValueError("threads must be positive")

    # Keep BLAS/OpenMP/NumExpr single-threaded to avoid nested oversubscription.
    for var in BLAS_THREAD_VARS:
        os.environ[var] = "1"
    os.environ["RAYON_NUM_THREADS"] = str(threads if method == "bankai" else 1)

    allowed = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    if allowed is not None:
        try:
            topo = linux_topology(allowed)
            selected = select_physical_cpus(allowed, topo, threads)
            os.sched_setaffinity(0, selected)
            effective = sorted(os.sched_getaffinity(0))
            if effective != selected:
                raise RuntimeError("Effective affinity differs from selected physical CPUs")
            return {
                "status": "verified",
                "allowed_cpus": allowed,
                "selected_cpus": selected,
                "effective_affinity": effective,
            }
        except RuntimeError:
            if strict_topology:
                raise
            # Fallback for non-dedicated CI runners where virtual topology is incomplete.
            selected = allowed[:threads]
            if len(selected) < threads:
                raise
            os.sched_setaffinity(0, selected)
            return {
                "status": "fallback_logical",
                "allowed_cpus": allowed,
                "selected_cpus": selected,
                "effective_affinity": sorted(os.sched_getaffinity(0)),
            }

    if platform.system() == "Linux":
        raise RuntimeError("Linux requires verifiable CPU affinity")
    return {
        "status": "unavailable_non_linux",
        "allowed_cpus": None,
        "selected_cpus": None,
        "effective_affinity": None,
    }


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    if platform.system() == "Darwin":
        try:
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        except Exception:
            pass
    return platform.processor() or "unknown"


def vmhwm_bytes() -> int | None:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None
