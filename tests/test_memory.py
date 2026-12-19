"""Tests for physical memory accounting: PSS parser, tree peaks and cgroup peak (Etapa 2.3)."""
from __future__ import annotations

import multiprocessing as mp
import os
from pathlib import Path
import time

import pytest

from bankai_arima_benchmark import memory

ROLLUP = """559538d50000-7ffcf3225000 ---p 00000000 00:00 0                          [rollup]
Rss:              204800 kB
Pss:               51200 kB
Pss_Dirty:         10240 kB
Pss_Anon:          40960 kB
Pss_File:          10240 kB
Pss_Shmem:             0 kB
Shared_Clean:     153600 kB
Private_Dirty:     40960 kB
Swap:                  0 kB
"""


def _fake_proc(root: Path, pid: int, rss_kb: int, pss_kb: int) -> None:
    d = root / str(pid)
    d.mkdir(parents=True)
    (d / "smaps_rollup").write_text(f"x [rollup]\nRss: {rss_kb} kB\nPss: {pss_kb} kB\n", encoding="utf-8")


def test_parse_smaps_rollup_reads_pss_in_bytes() -> None:
    parsed = memory.parse_smaps_rollup(ROLLUP)
    assert parsed["Pss"] == 51200 * 1024
    assert parsed["Rss"] == 204800 * 1024
    assert parsed["Pss_Anon"] == 40960 * 1024
    assert "559538d50000-7ffcf3225000 ---p 00000000 00" not in parsed
    assert memory.parse_smaps_rollup("garbage\nRss: abc kB\n") == {}


def test_pss_sum_does_not_multiply_shared_pages(tmp_path: Path) -> None:
    # 1 parent + 32 workers, each mapping the same 300 MiB of shared libraries
    # plus 10 MiB private. RSS sum counts the shared block 33 times; PSS once.
    shared_kb, private_kb, k = 300 * 1024, 10 * 1024, 33
    for pid in range(100, 100 + k):
        _fake_proc(tmp_path, pid, rss_kb=shared_kb + private_kb, pss_kb=shared_kb // k + private_kb)
    sample = memory.sample_pids(range(100, 100 + k), proc_root=tmp_path)
    assert sample is not None and sample.n_processes == k
    assert sample.rss_sum_bytes == k * (shared_kb + private_kb) * 1024
    physical_mib = sample.pss_bytes / memory.MIB
    assert physical_mib == pytest.approx(300 + 10 * k, abs=0.1)
    assert sample.rss_sum_bytes / sample.pss_bytes > 16.0
    assert sample.rss_max_bytes == (shared_kb + private_kb) * 1024


def test_sample_pids_skips_vanished_processes(tmp_path: Path) -> None:
    _fake_proc(tmp_path, 1, rss_kb=1000, pss_kb=400)
    sample = memory.sample_pids([1, 2, 3], proc_root=tmp_path)
    assert sample is not None and sample.n_processes == 1 and sample.pss_bytes == 400 * 1024
    assert memory.sample_pids([2, 3], proc_root=tmp_path) is None


def test_peak_tracker_keeps_peak_and_reports_overcount() -> None:
    tracker = memory.PeakTracker()
    assert tracker.to_dict()["pss_available"] is False
    mk = lambda pss, rss, n: memory.TreeSample(  # noqa: E731
        pss_bytes=pss, rss_sum_bytes=rss, rss_max_bytes=rss // n, n_processes=n,
        per_process={i: {"pss_bytes": pss // n, "rss_bytes": rss // n} for i in range(n)},
    )
    tracker.update(mk(100 * 2**20, 100 * 2**20, 1))
    tracker.update(mk(400 * 2**20, 3200 * 2**20, 8))
    tracker.update(None)
    tracker.update(mk(200 * 2**20, 900 * 2**20, 4))
    out = tracker.to_dict()
    assert out["pss_peak_mib"] == pytest.approx(400.0)
    assert out["pss_baseline_mib"] == pytest.approx(100.0)
    assert out["pss_delta_peak_mib"] == pytest.approx(300.0)
    assert out["rss_sum_peak_mib"] == pytest.approx(3200.0)
    assert out["rss_sum_over_pss_ratio"] == pytest.approx(8.0)
    assert out["n_processes_peak"] == 8 and out["pss_samples"] == 3
    assert len(out["rss_per_process_at_pss_peak_mib"]) == 8


def test_resolve_cgroup_v2_and_v1(tmp_path: Path) -> None:
    v2 = tmp_path / "v2"
    (v2 / "bench.slice").mkdir(parents=True)
    (v2 / "bench.slice" / "memory.peak").write_text("1048576\n")
    info = memory.resolve_cgroup_memory("0::/bench.slice\n", cgroup_root=v2)
    assert info["version"] == 2 and info["peak_file"].endswith("bench.slice/memory.peak")

    # Container namespace: our group is the mount root.
    ns = tmp_path / "ns"
    ns.mkdir()
    (ns / "memory.peak").write_text("2097152\n")
    assert memory.resolve_cgroup_memory("0::/\n", cgroup_root=ns)["scope"] == str(ns)

    v1 = tmp_path / "v1"
    (v1 / "memory" / "job").mkdir(parents=True)
    (v1 / "memory" / "job" / "memory.max_usage_in_bytes").write_text("3145728\n")
    (v1 / "memory" / "job" / "memory.usage_in_bytes").write_text("1048576\n")
    info = memory.resolve_cgroup_memory("4:memory:/job\n1:cpu:/\n0::/\n", cgroup_root=v1)
    assert info["version"] == 1
    peak = memory.CgroupPeak(info)
    assert peak.peak_bytes() == 3145728 and peak.current_bytes() == 1048576
    out = peak.to_dict(baseline_current_bytes=1048576)
    assert out["cgroup_memory_peak_mib"] == pytest.approx(3.0)
    assert out["cgroup_version"] == 1
    assert out["cgroup_delta_peak_mib"] == pytest.approx(2.0)

    assert memory.resolve_cgroup_memory("1:cpu:/\n", cgroup_root=tmp_path / "none") is None


def test_cgroup_peak_unavailable_is_reported_not_raised() -> None:
    peak = memory.CgroupPeak(info=None)
    peak.info = None
    assert peak.reset() is False
    assert peak.peak_bytes() is None
    out = peak.to_dict()
    assert out["cgroup_available"] is False and out["cgroup_memory_peak_mib"] is None


def _hold(shared: bytes, seconds: float) -> None:
    _ = sum(shared[::4096])  # touch every inherited page (read-only, stays shared)
    time.sleep(seconds)


@pytest.mark.skipif(not Path("/proc/self/smaps_rollup").exists(), reason="requires Linux smaps_rollup")
def test_live_forked_tree_pss_is_far_below_rss_sum() -> None:
    blob = bytes(bytearray(os.urandom(4096)) * (64 * 256))  # 64 MiB of touched anonymous memory
    ctx = mp.get_context("fork")
    procs = [ctx.Process(target=_hold, args=(blob, 3.0)) for _ in range(4)]
    for p in procs:
        p.start()
    try:
        time.sleep(1.0)
        sample = memory.sample_tree(os.getpid())
        assert sample is not None and sample.n_processes >= 5
        blob_mib = len(blob) / memory.MIB
        # RSS sum counts the 64 MiB block once per process (>= 5x); PSS counts it about once.
        assert sample.rss_sum_bytes / memory.MIB > 4.5 * blob_mib
        assert sample.pss_bytes / memory.MIB < sample.rss_sum_bytes / memory.MIB - 3.0 * blob_mib
    finally:
        for p in procs:
            p.join()
