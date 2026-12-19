"""Physical memory accounting: PSS over the process tree and cgroup peak.

Summing RSS over a multiprocessing pool counts every shared page once per
process (the interpreter, NumPy, Numba caches and copy-on-write data are
counted k times for k workers). PSS (Proportional Set Size) divides each
shared page by the number of processes mapping it, so the sum of PSS over a
process tree is the physical memory the tree actually occupies.

Three complementary measurements are produced:

* ``pss_peak``            peak of sum(PSS) over the tree (``/proc/<pid>/smaps_rollup``)
* ``cgroup_memory_peak``  kernel high-water mark of the container (cgroup v2
                          ``memory.peak`` or v1 ``memory.max_usage_in_bytes``)
* per-process RSS         largest single process and the legacy RSS sum
"""
from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any, Iterable

MIB = 1024.0 * 1024.0


def parse_smaps_rollup(text: str) -> dict[str, int]:
    """Parse ``/proc/<pid>/smaps_rollup`` into a ``{field: bytes}`` mapping."""
    out: dict[str, int] = {}
    for line in text.splitlines():
        key, sep, rest = line.partition(":")
        if not sep:
            continue
        parts = rest.split()
        if len(parts) == 2 and parts[1] == "kB":
            try:
                out[key.strip()] = int(parts[0]) * 1024
            except ValueError:
                continue
    return out


def read_smaps_rollup(pid: int, proc_root: str | Path = "/proc") -> dict[str, int] | None:
    """Return the rollup for ``pid`` or ``None`` if the process vanished or is unreadable."""
    try:
        text = (Path(proc_root) / str(pid) / "smaps_rollup").read_text(encoding="utf-8")
    except (OSError, ValueError):
        return None
    parsed = parse_smaps_rollup(text)
    return parsed if "Pss" in parsed else None


def tree_pids(root_pid: int) -> list[int]:
    """PIDs of ``root_pid`` and all of its live descendants."""
    import psutil

    try:
        proc = psutil.Process(root_pid)
        return [root_pid] + [child.pid for child in proc.children(recursive=True)]
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return []


@dataclass(frozen=True)
class TreeSample:
    pss_bytes: int
    rss_sum_bytes: int
    rss_max_bytes: int
    n_processes: int
    per_process: dict[int, dict[str, int]]


def sample_pids(pids: Iterable[int], proc_root: str | Path = "/proc") -> TreeSample | None:
    """One PSS/RSS sample over ``pids``; ``None`` when no process was readable."""
    per_process: dict[int, dict[str, int]] = {}
    for pid in pids:
        rollup = read_smaps_rollup(pid, proc_root)
        if rollup is None:
            continue
        per_process[pid] = {"pss_bytes": rollup["Pss"], "rss_bytes": rollup.get("Rss", 0)}
    if not per_process:
        return None
    return TreeSample(
        pss_bytes=sum(v["pss_bytes"] for v in per_process.values()),
        rss_sum_bytes=sum(v["rss_bytes"] for v in per_process.values()),
        rss_max_bytes=max(v["rss_bytes"] for v in per_process.values()),
        n_processes=len(per_process),
        per_process=per_process,
    )


def sample_tree(root_pid: int, proc_root: str | Path = "/proc") -> TreeSample | None:
    return sample_pids(tree_pids(root_pid), proc_root)


@dataclass
class PeakTracker:
    """Running peaks of the physical (PSS) and nominal (RSS) tree footprints."""

    baseline_pss_bytes: int | None = None
    pss_peak_bytes: int = 0
    rss_sum_at_pss_peak_bytes: int = 0
    rss_sum_peak_bytes: int = 0
    rss_max_process_peak_bytes: int = 0
    n_processes_peak: int = 0
    n_samples: int = 0
    per_process_at_peak: dict[int, dict[str, int]] = field(default_factory=dict)

    def update(self, sample: TreeSample | None) -> None:
        if sample is None:
            return
        self.n_samples += 1
        if self.baseline_pss_bytes is None:
            self.baseline_pss_bytes = sample.pss_bytes
        if sample.pss_bytes > self.pss_peak_bytes:
            self.pss_peak_bytes = sample.pss_bytes
            self.rss_sum_at_pss_peak_bytes = sample.rss_sum_bytes
            self.per_process_at_peak = sample.per_process
        self.rss_sum_peak_bytes = max(self.rss_sum_peak_bytes, sample.rss_sum_bytes)
        self.rss_max_process_peak_bytes = max(self.rss_max_process_peak_bytes, sample.rss_max_bytes)
        self.n_processes_peak = max(self.n_processes_peak, sample.n_processes)

    def to_dict(self) -> dict[str, Any]:
        if self.n_samples == 0:
            return {"pss_available": False, "pss_peak_bytes": None, "pss_peak_mib": None, "pss_samples": 0}
        baseline = self.baseline_pss_bytes or 0
        rss_by_process = sorted((v["rss_bytes"] for v in self.per_process_at_peak.values()), reverse=True)
        return {
            "pss_available": True,
            "pss_samples": self.n_samples,
            "pss_peak_bytes": self.pss_peak_bytes,
            "pss_peak_mib": self.pss_peak_bytes / MIB,
            "pss_baseline_mib": baseline / MIB,
            "pss_delta_peak_mib": max(0, self.pss_peak_bytes - baseline) / MIB,
            "rss_sum_at_pss_peak_mib": self.rss_sum_at_pss_peak_bytes / MIB,
            "rss_sum_peak_mib": self.rss_sum_peak_bytes / MIB,
            "rss_max_process_peak_mib": self.rss_max_process_peak_bytes / MIB,
            "n_processes_peak": self.n_processes_peak,
            # How many times the naive RSS sum overstates physical memory.
            "rss_sum_over_pss_ratio": (self.rss_sum_at_pss_peak_bytes / self.pss_peak_bytes)
            if self.pss_peak_bytes > 0
            else None,
            "rss_per_process_at_pss_peak_mib": [round(v / MIB, 3) for v in rss_by_process],
        }


def resolve_cgroup_memory(
    proc_cgroup_text: str,
    cgroup_root: str | Path = "/sys/fs/cgroup",
) -> dict[str, Any] | None:
    """Locate the memory peak/current files of the current cgroup (v2 first, then v1)."""
    root = Path(cgroup_root)
    v2_path: str | None = None
    v1_path: str | None = None
    for line in proc_cgroup_text.splitlines():
        parts = line.strip().split(":", 2)
        if len(parts) != 3:
            continue
        hierarchy, controllers, path = parts
        if hierarchy == "0" and controllers == "":
            v2_path = path
        elif "memory" in controllers.split(","):
            v1_path = path

    if v2_path is not None:
        # Inside a container the cgroup namespace usually maps our group to the mount root.
        for base in (root / v2_path.lstrip("/"), root):
            if (base / "memory.peak").exists():
                return {
                    "version": 2,
                    "scope": str(base),
                    "peak_file": str(base / "memory.peak"),
                    "current_file": str(base / "memory.current"),
                }
    if v1_path is not None:
        for base in (root / "memory" / v1_path.lstrip("/"), root / "memory"):
            if (base / "memory.max_usage_in_bytes").exists():
                return {
                    "version": 1,
                    "scope": str(base),
                    "peak_file": str(base / "memory.max_usage_in_bytes"),
                    "current_file": str(base / "memory.usage_in_bytes"),
                }
    return None


class CgroupPeak:
    """Reads (and, where the kernel allows, resets) the cgroup memory high-water mark.

    cgroup v1 resets by writing ``0`` to ``memory.max_usage_in_bytes``. cgroup v2
    resets per file descriptor (Linux >= 6.12), so the descriptor is kept open
    and reused for the read. When no reset is possible the peak covers the whole
    cgroup lifetime and ``reset`` is reported as ``False``.
    """

    def __init__(self, info: dict[str, Any] | None = None) -> None:
        if info is None:
            try:
                info = resolve_cgroup_memory(Path("/proc/self/cgroup").read_text(encoding="utf-8"))
            except OSError:
                info = None
        self.info = info
        self.was_reset = False
        self._fd: int | None = None

    @property
    def available(self) -> bool:
        return self.info is not None

    def reset(self) -> bool:
        if self.info is None:
            return False
        try:
            self.close()
            self._fd = os.open(self.info["peak_file"], os.O_RDWR)
            os.write(self._fd, b"0\n")
            self.was_reset = True
        except OSError:
            self.close()
            self.was_reset = False
        return self.was_reset

    def _read_int(self, key: str) -> int | None:
        if self.info is None:
            return None
        try:
            if key == "peak_file" and self._fd is not None:
                os.lseek(self._fd, 0, os.SEEK_SET)
                return int(os.read(self._fd, 64).decode().strip())
            return int(Path(self.info[key]).read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            return None

    def peak_bytes(self) -> int | None:
        return self._read_int("peak_file")

    def current_bytes(self) -> int | None:
        return self._read_int("current_file")

    def close(self) -> None:
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None

    def to_dict(self, baseline_current_bytes: int | None = None) -> dict[str, Any]:
        peak = self.peak_bytes()
        return {
            "cgroup_available": self.available,
            "cgroup_version": self.info["version"] if self.info else None,
            "cgroup_scope": self.info["scope"] if self.info else None,
            "cgroup_peak_reset": self.was_reset,
            "cgroup_memory_peak_bytes": peak,
            "cgroup_memory_peak_mib": peak / MIB if peak is not None else None,
            "cgroup_baseline_current_mib": baseline_current_bytes / MIB if baseline_current_bytes is not None else None,
            # Growth over the usage right before the timed region; isolates the trial
            # when the cgroup also hosts other processes (shared CI runners).
            "cgroup_delta_peak_mib": max(0, peak - baseline_current_bytes) / MIB
            if peak is not None and baseline_current_bytes is not None
            else None,
        }
