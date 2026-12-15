"""GPU and CPU readings beside the engine logs, to explain speed that drifts within a session.

Runs as its own process, so sampling never competes with the measuring client for the GIL.
Every reading is best effort: a missing file or tool is recorded, never fatal.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

INTERVAL_SECONDS = 5.0
GPU_FIELDS = (
    "clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu,utilization.memory,"
    "pstate,clocks_event_reasons.active"
)
GPU_SETTINGS = (
    "name,driver_version,persistence_mode,compute_mode,power.limit,power.max_limit,"
    "clocks.applications.graphics,clocks.applications.memory,clocks.max.sm,clocks.max.mem"
)
CPU_FIELDS = ("user", "nice", "system", "idle", "iowait", "irq", "softirq", "steal")


def _read(path: str | Path) -> str | None:
    try:
        return Path(path).read_text()
    except OSError:
        return None


def _gpu(fields: str) -> list[dict[str, str]] | str:
    try:
        result = subprocess.run(
            ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return type(exc).__name__
    if result.returncode:
        return result.stdout.strip() or result.stderr.strip()
    names = fields.split(",")
    return [
        dict(zip(names, (value.strip() for value in line.split(",")), strict=True))
        for line in result.stdout.strip().splitlines()
    ]


def cpu_times(proc: Path = Path("/proc")) -> dict[str, int]:
    values = (_read(proc / "stat") or "cpu").splitlines()[0].split()[1:]
    return dict(zip(CPU_FIELDS, map(int, values), strict=False))


def cpu_shares(before: dict[str, int], after: dict[str, int]) -> dict[str, float]:
    """Each CPU state's share of the time between two readings, in percent."""
    delta = {name: after.get(name, 0) - before.get(name, 0) for name in CPU_FIELDS}
    total = sum(delta.values())
    return {name: round(100 * value / total, 2) for name, value in delta.items()} if total else {}


def process_ticks(proc: Path = Path("/proc")) -> dict[str, int]:
    """CPU ticks used so far by every running process, summed by process name."""
    ticks: dict[str, int] = {}
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        stat = _read(entry / "stat")
        if not stat or ")" not in stat:
            continue
        name = stat[stat.index("(") + 1 : stat.rindex(")")]
        fields = stat[stat.rindex(")") + 2 :].split()
        ticks[name] = ticks.get(name, 0) + int(fields[11]) + int(fields[12])
    return ticks


def cgroup_cpu() -> dict[str, str]:
    for path in ("/sys/fs/cgroup/cpu.stat", "/sys/fs/cgroup/cpu,cpuacct/cpu.stat"):
        text = _read(path)
        if text:
            return dict(line.split(maxsplit=1) for line in text.splitlines() if " " in line)
    return {}


def vcpu_speeds(repeats: int = 3) -> dict[int, float]:
    """Seconds for a fixed loop on each usable vCPU alone; guests can hide slow cores."""
    usable = sorted(os.sched_getaffinity(0))
    speeds = {}
    try:
        for cpu in usable:
            os.sched_setaffinity(0, {cpu})
            best = float("inf")
            for _ in range(repeats):
                started = time.perf_counter()
                sum(range(5_000_000))
                best = min(best, time.perf_counter() - started)
            speeds[cpu] = round(best, 5)
    finally:
        os.sched_setaffinity(0, usable)
    return speeds


def host_facts() -> dict[str, Any]:
    cpu0 = "/sys/devices/system/cpu/cpu0"
    model = next(
        (
            line.split(":", 1)[1].strip()
            for line in (_read("/proc/cpuinfo") or "").splitlines()
            if line.startswith("model name")
        ),
        None,
    )
    return {
        "cpu_count": os.cpu_count(),
        "usable_cpus": sorted(os.sched_getaffinity(0)),
        "cpu_model": model,
        "cgroup_cpu_max": _read("/sys/fs/cgroup/cpu.max"),
        "cgroup_v1_quota": _read("/sys/fs/cgroup/cpu,cpuacct/cpu.cfs_quota_us")
        or _read("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"),
        "governor": _read(f"{cpu0}/cpufreq/scaling_governor"),
        "cpu0_siblings": _read(f"{cpu0}/topology/thread_siblings_list"),
        "gpu_settings": _gpu(GPU_SETTINGS),
        "vcpu_loop_seconds": vcpu_speeds(),
    }


def sample(previous_cpu: dict[str, int]) -> tuple[dict[str, Any], dict[str, int]]:
    now = cpu_times()
    load = (_read("/proc/loadavg") or "").split()[:3]
    mhz = [
        float(line.split(":", 1)[1])
        for line in (_read("/proc/cpuinfo") or "").splitlines()
        if line.startswith("cpu MHz")
    ]
    row = {
        "time": round(time.time(), 3),
        "gpu": _gpu(GPU_FIELDS),
        "cpu_percent": cpu_shares(previous_cpu, now),
        "load": load,
        "cpu_mhz": [min(mhz), round(sum(mhz) / len(mhz)), max(mhz)] if mhz else None,
        "cgroup": cgroup_cpu(),
        "process_ticks": process_ticks(),
    }
    return row, now


@contextmanager
def recording(log_dir: Path) -> Iterator[None]:
    """Sample in a child process for as long as the block runs."""
    log_dir.mkdir(parents=True, exist_ok=True)
    with (log_dir / "telemetry.err").open("ab") as errors:
        process = subprocess.Popen(
            [sys.executable, "-m", "evaluation.telemetry", str(log_dir)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=errors,
        )
    try:
        yield
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()


def main() -> None:
    log_dir = Path(sys.argv[1])
    with (log_dir / "telemetry.jsonl").open("a") as out:
        out.write(json.dumps({"time": round(time.time(), 3), "host": host_facts()}) + "\n")
        previous = cpu_times()
        while True:
            time.sleep(INTERVAL_SECONDS)
            row, previous = sample(previous)
            out.write(json.dumps(row) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
