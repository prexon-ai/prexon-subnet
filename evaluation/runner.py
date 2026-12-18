"""Evaluate frozen local heads in a GPU pod."""

from __future__ import annotations

import shutil
import tempfile
import time
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from evaluation.datasets.sampling import validate_selection
from evaluation.measurement import measure_configurations
from evaluation.metrics import acceptance_summary
from evaluation.scoring import hardware_matches, score_benchmark
from evaluation.sglang import Arm
from shared.checkpoints import validate_checkpoint
from shared.contracts import BenchmarkEvidence, Decision, FileDigest
from shared.datasets import RoundPlan
from shared.targets import Digest, FrozenModel, Positive, TargetConfig

EvaluationMode = Literal["head", "full"]
RunSize = Literal["full", "light", "smoke"]


def sized(target: TargetConfig, size: RunSize) -> TargetConfig:
    """A cheaper development run: fewer requests at the same concurrency, same batch shapes.

    light: a quarter of the requests (at least 8 full waves).
    smoke: one wave (at least 4 requests): numbers only, no verdict.
    """
    if size == "full":
        return target
    data = target.model_dump(mode="json")
    for w in data["workloads"]:
        smaller = (
            max(8 * w["concurrency"], w["requests"] // 4)
            if size == "light"
            else max(4, w["concurrency"])
        )
        w["requests"] = min(w["requests"], smaller)
    if data.get("datasets"):
        data["datasets"]["min_unique_prompts"] = min(
            data["datasets"]["min_unique_prompts"], *(w["requests"] for w in data["workloads"])
        )
    return TargetConfig.model_validate(data)


class EvaluationRun(FrozenModel):
    """One prexon-evaluate run: the competition's target, the heads to measure and where."""

    target: TargetConfig
    draft_head: Path
    public_head: Path | None = None
    incumbent_head: Path | None = None
    mode: EvaluationMode = "head"
    size: RunSize = "full"
    backend: Literal["lium", "pod"] = "lium"
    output_dir: Path
    target_path: Path | None = None
    seed: str = "42"
    port: int = Field(default=30000, ge=1, le=65535)
    session_seconds: int | None = Field(default=None, ge=60, le=720 * 3600)
    session_max_cost: Positive | None = None

    @model_validator(mode="after")
    def remote_target_is_absolute(self) -> EvaluationRun:
        if (
            self.backend == "lium"
            and self.target_path is not None
            and not self.target_path.is_absolute()
        ):
            raise ValueError("The target path inside a Lium pod must be absolute")
        if self.mode == "full" and not (self.public_head or self.incumbent_head):
            raise ValueError(
                "Full mode compares your head with a reference: give --public-head, "
                "or --incumbent-head once a head has won"
            )
        if self.public_head and self.incumbent_head:
            raise ValueError(
                "Once a head has won, the validator compares against the winner only: "
                "drop --public-head"
            )
        return self


class HeadMetrics(FrozenModel):
    throughput_tps: Positive
    p95_latency_seconds: Positive
    output_tokens: int
    elapsed_seconds: Positive
    acceptance_rate: float | None
    average_acceptance_length: float | None


class LocalEvaluationReport(BenchmarkEvidence):
    authoritative: Literal[False] = False
    purpose: Literal["development"] = "development"
    submission_count: Literal[1] = 1
    mode: EvaluationMode = "full"
    size: RunSize = "full"
    decision: Decision | None = Decision(
        outcome="inconclusive", reason="incomplete_or_expired_evidence"
    )
    head_metrics: dict[str, HeadMetrics] = {}
    execution_id: str | None = None
    backend: Literal["pod", "lium"] = "pod"
    pod_id: str | None = None
    rental_cleanup: Literal["not_applicable", "deleted", "pending", "expiry_unconfirmed"] = (
        "not_applicable"
    )
    profile_id: Digest
    target_id: str
    target_revision: str
    target_source: Literal["pinned_cache", "local_override"]
    local_target_path: str | None = None
    resolved_target_path: str | None = None
    seed: str
    checkpoints: dict[str, tuple[FileDigest, ...]]
    assessment: Literal[
        "head_measured", "passes_local_checks", "fails_local_checks", "inconclusive"
    ]
    score: Positive | None = None
    scores: dict[str, float] = {}
    threshold: Positive | None = None
    required_score: Positive | None = None
    lower_gain: float | None = None
    # The candidate's average gain per prompt on each family of prompts, if scored by family.
    family_gains: dict[str, float] = {}
    notes: tuple[str, ...] = ()


async def evaluate(
    target: TargetConfig,
    checkpoint: Path,
    log_dir: Path,
    *,
    public_checkpoint: Path | None = None,
    incumbent_checkpoint: Path | None = None,
    target_path: Path | None = None,
    seed: str = "42",
    port: int = 30000,
    mode: EvaluationMode = "head",
    size: RunSize = "full",
    dataset_cache: Path | None = None,
    prepared_round: RoundPlan | None = None,
) -> LocalEvaluationReport:
    paths: dict[Arm, Path] = {"candidate": checkpoint.resolve()}
    if mode == "full" and public_checkpoint is not None:
        paths["public"] = public_checkpoint.resolve()
    if mode == "full" and incumbent_checkpoint is not None:
        paths["incumbent"] = incumbent_checkpoint.resolve()
    files = {
        arm: validate_checkpoint(path, target.policy.max_checkpoint_bytes)
        for arm, path in paths.items()
    }
    requested_target_path = str(target_path) if target_path else None
    if target_path is not None:
        target_path = target_path.resolve()
        if not target_path.is_dir() or not (target_path / "config.json").is_file():
            raise ValueError("Local target snapshot needs a config.json")
    staging_wall = time.time()
    staging_started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="prexon-local-evaluation-") as temp:
        frozen: dict[Arm, Path] = {}
        for arm, path in paths.items():
            directory = Path(temp) / arm
            directory.mkdir()
            for file in files[arm]:
                shutil.copyfile(path / file.path, directory / file.path)
            if validate_checkpoint(directory, target.policy.max_checkpoint_bytes) != files[arm]:
                raise ValueError("Checkpoint changed while preparing the evaluation snapshot")
            frozen[arm] = directory
        staging_seconds = time.perf_counter() - staging_started
        evidence = await measure_configurations(
            target,
            frozen,
            log_dir,
            time.time() + target.policy.max_job_seconds,
            seed,
            target_path=target_path,
            port=port,
            dataset_cache=dataset_cache,
            prepared_round=prepared_round,
        )
    if evidence.timings is not None:
        evidence = evidence.model_copy(
            update={
                "timings": evidence.timings.model_copy(
                    update={
                        "artifact_staging_seconds": staging_seconds,
                        "total_seconds": time.perf_counter() - staging_started,
                    }
                ),
                "started_at": staging_wall,
                "finished_at": time.time(),
            }
        )
    base = dict(
        **evidence.model_dump(),
        mode=mode,
        size=size,
        profile_id=target.identity,
        target_id=target.model_id,
        target_revision=target.revision,
        target_source="local_override" if target_path else "pinned_cache",
        local_target_path=requested_target_path,
        resolved_target_path=str(target_path) if target_path else None,
        seed=seed,
        checkpoints=files,
        notes=(
            "Local measurements and checks do not establish validator qualification or awards.",
            {
                "head": "Head mode measures only your head: no reference, no verdict.",
                "full": "Full mode compares your head with the reference head given to this "
                "run, as the validator does.",
            }[mode],
        ),
    )
    return summarize_report(target, LocalEvaluationReport(**base, assessment="inconclusive"))


def summarize_report(target: TargetConfig, report: LocalEvaluationReport) -> LocalEvaluationReport:
    """Derive local checks from raw evidence, also when reading a transported report."""
    report = report.model_copy(
        update={
            "assessment": "inconclusive",
            "score": None,
            "scores": {},
            "threshold": None,
            "required_score": None,
            "lower_gain": None,
            "head_metrics": {},
        }
    )
    if report.mode == "head":
        report = report.model_copy(update={"decision": None})
    if report.status == "complete":
        try:
            validate_selection(target, report.dataset_selection, seed=report.seed)
            metrics = head_metrics(target, report)
        except ValueError:
            return report.model_copy(
                update={"status": "inconclusive", "error_code": "incomplete_measurements"}
            )
        report = report.model_copy(update={"head_metrics": metrics})
    if report.mode == "head":
        if (
            set(report.checkpoints) != {"candidate"}
            or any(m.arm != "candidate" for m in report.measurements)
            or report.qualification_passed
        ):
            return report.model_copy(
                update={"status": "inconclusive", "error_code": "invalid_head_only_evidence"}
            )
        if report.status == "complete":
            return report.model_copy(update={"assessment": "head_measured"})
        return report
    if report.size == "smoke":
        return smoke_summary(report)
    arms = tuple(report.checkpoints)
    decision = score_benchmark(target, report, arms)
    report = report.model_copy(update={"decision": decision})
    if report.status != "complete":
        return report
    selection = report.dataset_selection
    families = (
        selection.workloads[0].families
        if selection and target.policy.family_tolerance is not None
        else ()
    )
    files = selection.workloads[0].files if selection and target.policy.cluster_by_file else ()
    try:
        summary = acceptance_summary(target, report.measurements, arms, families, files)
    except ValueError:
        return report.model_copy(
            update={"status": "inconclusive", "error_code": "incomplete_measurements"}
        )
    return report.model_copy(
        update={
            "assessment": {
                "won": "passes_local_checks",
                "lost": "fails_local_checks",
                "inconclusive": "inconclusive",
            }[decision.outcome],
            "score": summary.lengths["candidate"],
            "scores": summary.lengths,
            "threshold": max(
                length for arm, length in summary.lengths.items() if arm != "candidate"
            ),
            "required_score": 1 + target.policy.improvement_margin,
            "lower_gain": summary.lower_gain,
            "family_gains": summary.family_gains,
        }
    )


def smoke_summary(report: LocalEvaluationReport) -> LocalEvaluationReport:
    """One small pass has no useful confidence range: report the numbers without a verdict."""
    return report.model_copy(
        update={
            "decision": None,
            "assessment": "head_measured" if report.status == "complete" else "inconclusive",
        }
    )


def head_metrics(
    target: TargetConfig, report: LocalEvaluationReport, arm: str = "candidate"
) -> dict[str, HeadMetrics]:
    if (
        report.hardware is None
        or not hardware_matches(target, report.hardware)
        or report.finished_at <= report.started_at
    ):
        raise ValueError("Hardware/runtime or timing mismatch")
    rows = {m.workload: m for m in report.measurements if m.arm == arm}
    if len(rows) != sum(m.arm == arm for m in report.measurements) or rows.keys() != {
        w.name for w in target.workloads
    }:
        raise ValueError(f"Incomplete or duplicate {arm} measurements")
    summaries = {}
    for workload in target.workloads:
        m = rows[workload.name]
        budget = workload.requests * workload.output_tokens
        if m.output_tokens != budget or m.expected_tokens != budget:
            raise ValueError(f"Incomplete {arm} output budget")
        summaries[workload.name] = HeadMetrics(
            throughput_tps=m.throughput,
            p95_latency_seconds=m.p95_latency_seconds,
            output_tokens=m.output_tokens,
            elapsed_seconds=m.elapsed_seconds,
            acceptance_rate=(
                m.accepted_tokens / m.drafted_tokens
                if m.accepted_tokens is not None and m.drafted_tokens
                else None
            ),
            average_acceptance_length=(
                m.output_tokens / m.verify_steps if m.verify_steps else None
            ),
        )
    return summaries
