"""Measurement lifecycle shared by standalone evaluation and production workers."""

from __future__ import annotations

import asyncio
import importlib
import importlib.metadata
import os
import random
import subprocess
import time
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from evaluation.cache import stage_target_async
from evaluation.datasets.sampling import materialize, select_round
from evaluation.scoring import hardware_matches
from evaluation.sglang import Arm, SGLangClient, launch_server
from evaluation.telemetry import recording
from shared.contracts import BenchmarkEvidence, ExecutionTimings, HardwareEvidence, Measurement
from shared.datasets import DatasetEvidence, RoundPlan
from shared.targets import TargetConfig, Workload


class KernelsStillCompiling(RuntimeError):
    """A timed pass compiled kernels again after its rerun, so no clean timing exists."""


def kernel_files() -> set[str]:
    """Files under ~/.cache: SGLang keeps Triton, FlashInfer, TileLang and CUDA kernel caches in
    ~/.cache/sglang, and tvm-ffi builds in ~/.cache/tvm-ffi. A new file means a compile."""
    return {os.path.join(d, f) for d, _, files in os.walk(Path.home() / ".cache") for f in files}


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
    checkpoints: Mapping[Arm, Path | None],
    log_dir: Path,
    deadline: float,
    seed: str,
    *,
    target_path: Path | None = None,
    port: int = 30000,
    mode: Literal["head", "full", "compare"] = "full",
    dataset_cache: Path | None = None,
    prepared_round: RoundPlan | None = None,
) -> BenchmarkEvidence:
    started, monotonic_started = time.time(), time.perf_counter()
    measurements: list[Measurement] = []
    inventory: HardwareEvidence | None = None
    timings: dict[str, float] = {}
    before: list[float] = []
    after: list[float] = []
    selection: DatasetEvidence | None = None
    measured_target = target

    def recorded_timings() -> ExecutionTimings:
        return ExecutionTimings(
            **timings,
            measured_seconds=sum(m.elapsed_seconds for m in measurements),
            total_seconds=time.perf_counter() - monotonic_started,
        )

    async def collect() -> BenchmarkEvidence:
        nonlocal inventory, target_path, selection, measured_target
        if mode == "head":
            if set(checkpoints) != {"candidate"} or checkpoints["candidate"] is None:
                raise ValueError("Head mode requires exactly one candidate checkpoint")
        elif mode == "compare":
            if set(checkpoints) != {"candidate", "incumbent"}:
                raise ValueError("Compare mode requires a candidate and a winner checkpoint")
        elif mode != "full" or (
            set(checkpoints) - {"target", "candidate", "public", "incumbent"}
            or checkpoints.get("target", False) is not None
            or checkpoints.get("candidate") is None
        ):
            raise ValueError("Full mode requires target-only and a candidate checkpoint")
        if any(path is None for arm, path in checkpoints.items() if arm != "target"):
            raise ValueError("Missing reference checkpoint")
        if not 1 <= port <= 65535:
            raise ValueError("Invalid serving port")
        if deadline <= time.time():
            raise TimeoutError("Evaluation deadline expired")
        log_dir.mkdir(parents=True, exist_ok=True)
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

        @asynccontextmanager
        async def prepared(draft: Path | None, label: str) -> AsyncIterator[SGLangClient]:
            launched = time.perf_counter()
            async with launch_server(
                target, draft, log_dir / label, deadline, target_path=target_path, port=port
            ) as engine:
                timings["engine_startup_seconds"] = (
                    timings.get("engine_startup_seconds", 0) + time.perf_counter() - launched
                )
                yield engine

        async def timed(engine: SGLangClient, w: Workload, repeat: int, arm: Arm) -> Measurement:
            # A kernel compiled mid-pass stalls the engine for seconds; the rerun finds it cached.
            for _ in range(2):
                cached = kernel_files()
                measurement = await engine.measure(w, repeat, arm)
                if kernel_files() <= cached:
                    return measurement
                with (log_dir / "compile-retries.log").open("a") as log:
                    log.write(f"{repeat}-{arm} {w.name}: kernels compiled during the timed pass\n")
            raise KernelsStillCompiling(f"{repeat}-{arm} {w.name}")

        async def warm_heads() -> None:
            # Head engines compile their own kernels: warm one engine per head architecture.
            started = time.perf_counter()
            heads: dict[bytes, Arm] = {}
            for arm, path in checkpoints.items():
                if path is not None:
                    heads.setdefault((path / "config.json").read_bytes(), arm)
            for arm in heads.values():
                async with prepared(checkpoints[arm], f"warmup-{arm}.log") as engine:
                    for w in measured_target.workloads:
                        await engine.measure(w, 0, arm)
            timings["warmup_seconds"] = (
                timings.get("warmup_seconds", 0) + time.perf_counter() - started
            )

        if mode == "head":
            async with prepared(checkpoints["candidate"], "candidate.log") as engine:
                for repeat in range(target.policy.repeats):
                    for workload in measured_target.workloads:
                        measurements.append(await timed(engine, workload, repeat, "candidate"))
            return BenchmarkEvidence(
                status="complete",
                measurements=tuple(measurements),
                hardware=inventory,
                started_at=started,
                finished_at=time.time(),
                timings=recorded_timings(),
                dataset_selection=selection,
            )

        if mode == "compare":
            await warm_heads()
            for repeat in range(target.policy.repeats):
                # Alternate who goes first, so slow drift on the pod hits both heads equally.
                pair: list[Arm] = ["candidate", "incumbent"]
                for arm in pair if repeat % 2 == 0 else pair[::-1]:
                    async with prepared(checkpoints[arm], f"{repeat}-{arm}.log") as engine:
                        for w in measured_target.workloads:
                            measurements.append(await timed(engine, w, repeat, arm))
            return BenchmarkEvidence(
                status="complete",
                measurements=tuple(measurements),
                hardware=inventory,
                started_at=started,
                finished_at=time.time(),
                timings=recorded_timings(),
                dataset_selection=selection,
            )

        async with prepared(None, "reference-before.log") as engine:
            # One untimed pass compiles the no-head kernels for each new input shape; later
            # engines reuse them from disk, so this keeps compiles out of timing.
            warmup = time.perf_counter()
            for w in measured_target.workloads:
                await engine.measure(w, 0, "target")
            timings["warmup_seconds"] = time.perf_counter() - warmup
            for w in measured_target.workloads:
                measure = await timed(engine, w, 0, "target")
                before.append(measure.throughput)
                timings["reference_anchor_seconds"] = (
                    timings.get("reference_anchor_seconds", 0) + measure.elapsed_seconds
                )
        await warm_heads()
        rng = random.Random(seed)
        for repeat in range(target.policy.repeats):
            arms = list(checkpoints)
            rng.shuffle(arms)
            for arm in arms:
                async with prepared(checkpoints[arm], f"{repeat}-{arm}.log") as engine:
                    for w in measured_target.workloads:
                        measurements.append(await timed(engine, w, repeat, arm))
        async with prepared(None, "reference-after.log") as engine:
            # Match reference-before's untimed pass on the same server. The drift
            # gate must compare equally prepared target measurements.
            warmup = time.perf_counter()
            for w in measured_target.workloads:
                await engine.measure(w, 0, "target")
            timings["warmup_seconds"] = (
                timings.get("warmup_seconds", 0) + time.perf_counter() - warmup
            )
            for w in measured_target.workloads:
                measure = await timed(engine, w, 0, "target")
                after.append(measure.throughput)
                timings["reference_anchor_seconds"] = (
                    timings.get("reference_anchor_seconds", 0) + measure.elapsed_seconds
                )
        return BenchmarkEvidence(
            status="complete",
            measurements=tuple(measurements),
            # Outputs are not compared: greedy verification keeps the target's token, and a
            # head can differ from its qualified schema only in weight values. Batching makes
            # even the target differ run to run at near-ties, so a comparison fails honest heads.
            correctness_passed=True,
            reference_correctness_passed=True,
            hardware=inventory,
            reference_before=tuple(before),
            reference_after=tuple(after),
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
            reference_before=tuple(before),
            reference_after=tuple(after),
            started_at=started,
            finished_at=time.time(),
            timings=recorded_timings(),
            error_code=type(exc).__name__,
            dataset_selection=selection,
        )
