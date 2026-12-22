"""Measurement lifecycle shared by standalone evaluation and production workers."""

from __future__ import annotations

import asyncio
import importlib
import importlib.metadata
import os
import subprocess
import time
from collections.abc import Callable, Mapping
from pathlib import Path

from evaluation.cache import stage_target_async
from evaluation.datasets.sampling import materialize, select_round
from evaluation.scoring import hardware_matches
from evaluation.sglang import Arm, launch_server
from evaluation.telemetry import recording
from shared.checkpoints import strict_json
from shared.contracts import BenchmarkEvidence, ExecutionTimings, HardwareEvidence, Measurement
from shared.datasets import DatasetEvidence, RoundPlan
from shared.step_cost import head_cost
from shared.targets import TargetConfig


def hardware_evidence(tensor_parallel_size: int) -> HardwareEvidence:
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    rows = [row.split(",") for row in result.stdout.strip().splitlines()]
    topology = subprocess.run(
        ["nvidia-smi", "topo", "-m"], check=True, capture_output=True, text=True, timeout=30
    ).stdout
    return HardwareEvidence(
        gpu_names=tuple(row[0].strip() for row in rows),
        gpu_memory_gb=tuple(float(row[1]) * 1024**2 / 1e9 for row in rows),
        engine_version=importlib.metadata.version("sglang"),
        cuda_version=str(importlib.import_module("torch").version.cuda),
        topology=topology,
        tensor_parallel_size=tensor_parallel_size,
    )


async def measure_configurations(
    target: TargetConfig,
    checkpoints: Mapping[Arm, Path],
    log_dir: Path,
    deadline: float,
    seed: str,
    *,
    target_path: Path | None = None,
    port: int = 30000,
    dataset_cache: Path | None = None,
    prepared_round: RoundPlan | None = None,
    progress: Callable[[Arm, Measurement | None], None] | None = None,
) -> BenchmarkEvidence:
    """Serve the workload once per head, each in its own engine, and record the target's
    verify steps for every request. Verify steps do not depend on the machine's speed."""
    started, monotonic_started = time.time(), time.perf_counter()
    measurements: list[Measurement] = []
    inventory: HardwareEvidence | None = None
    timings: dict[str, float] = {}
    selection: DatasetEvidence | None = None

    def recorded_timings() -> ExecutionTimings:
        return ExecutionTimings(
            **timings,
            measured_seconds=sum(m.elapsed_seconds for m in measurements),
            total_seconds=time.perf_counter() - monotonic_started,
        )

    async def collect() -> BenchmarkEvidence:
        nonlocal inventory, target_path, selection
        if "candidate" not in checkpoints or set(checkpoints) - {
            "candidate",
            "public",
            "incumbent",
        }:
            raise ValueError("Measure a candidate head, and optionally reference heads")
        if not 1 <= port <= 65535:
            raise ValueError("Invalid serving port")
        if deadline <= time.time():
            raise TimeoutError("Evaluation deadline expired")
        log_dir.mkdir(parents=True, exist_ok=True)
        measured_target = target
        if target.datasets is not None:
            plan = prepared_round or select_round(
                target,
                dataset_cache or Path("runtime/datasets"),
                seed,
            )
            measured_target = materialize(target, plan, seed)
            selection = plan.evidence()
            (log_dir / "dataset-plan.json").write_text(plan.model_dump_json() + "\n")
        elif prepared_round is not None:
            raise ValueError("Unexpected dataset plan for inline workload")
        inventory = hardware_evidence(target.tensor_parallel_size)
        if not hardware_matches(target, inventory):
            raise ValueError("Hardware/runtime profile mismatch")
        staging_started = time.perf_counter()
        if target_path is None:
            target_path = await stage_target_async(
                target,
                Path(os.environ.get("PREXON_TARGET_CACHE", "/tmp/prexon-targets")),
                deadline,
                log_dir / "target-staging.log",
            )
        elif not target_path.is_dir() or not (target_path / "config.json").is_file():
            raise ValueError("Local target snapshot needs a config.json")
        timings["target_staging_seconds"] = time.perf_counter() - staging_started
        for arm, path in checkpoints.items():
            cost = (
                head_cost(target.step_costs, strict_json((path / "config.json").read_bytes()))
                if target.step_costs
                else None
            )
            if progress:
                progress(arm, None)
            launched = time.perf_counter()
            async with launch_server(
                target, path, log_dir / f"{arm}.log", deadline, target_path=target_path, port=port
            ) as engine:
                timings["engine_startup_seconds"] = (
                    timings.get("engine_startup_seconds", 0) + time.perf_counter() - launched
                )
                for w in measured_target.workloads:
                    measured = await engine.measure(w, arm)
                    if cost:
                        measured = measured.model_copy(
                            update={"step_cost": cost.cost, "step_cost_factors": cost.factors}
                        )
                    measurements.append(measured)
            if progress:
                progress(arm, measurements[-1])
        return BenchmarkEvidence(
            status="complete",
            measurements=tuple(measurements),
            hardware=inventory,
            started_at=started,
            finished_at=time.time(),
            timings=recorded_timings(),
            dataset_selection=selection,
        )

    try:
        async with asyncio.timeout(max(0.001, deadline - time.time())):
            with recording(log_dir):
                return await collect()
    except (Exception, asyncio.CancelledError) as exc:
        return BenchmarkEvidence(
            status="inconclusive",
            measurements=tuple(measurements),
            hardware=inventory,
            started_at=started,
            finished_at=time.time(),
            timings=recorded_timings(),
            error_code=type(exc).__name__,
            dataset_selection=selection,
        )
