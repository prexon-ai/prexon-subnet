"""Public history of every model: its queue, each evaluated submission and its step cost
table."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from typing import Any

from evaluation.scoring import benchmark_summary
from shared.artifacts import ArtifactStore
from shared.contracts import (
    Commitment,
    Decision,
    EvaluatedSubmission,
    EvaluationJob,
    EvaluationReport,
    EvaluationResult,
    FamilyResult,
    HeadProgress,
    ModelHistory,
    ModelIndex,
    ModelSummary,
    QueuedSubmission,
)
from shared.targets import TargetConfig
from validator.competition import reference_arm, reward_shares
from validator.config import EARLY_QUEUE_DEPTH, PUBLIC_ARTIFACT_BASE_URL, SCHEDULE_SECONDS
from validator.ledger import prompts_key
from validator.public_files import publish_file
from validator.state import State, target_key


def model_slug(model_id: str, revision: str, length: int = 7) -> str:
    """A stable, URL-safe name for one model revision, e.g. `qwen3-8b-1a2b3c4`."""
    name = re.sub(r"[^a-z0-9]+", "-", model_id.rsplit("/", 1)[-1].lower()).strip("-")
    return f"{name or 'model'}-{revision[:length]}"


def _report(state: State, job: EvaluationJob, decision: Decision) -> EvaluationReport | None:
    """The numbers a verdict was decided on, recomputed from the stored result by the code
    that decided it."""
    if decision.lower_gain is None:
        return None
    families: tuple[FamilyResult, ...] = ()
    stored = state.job_result(job.job_id)
    try:
        if stored is not None:
            reference = reference_arm(job)
            result = EvaluationResult.model_validate_json(stored)
            summary = benchmark_summary(job.target, result, ("candidate", reference))
            costs = summary.costs
            families = tuple(
                FamilyResult(
                    family=family,
                    prompts=summary.family_prompts[family],
                    score=lengths["candidate"] / costs["candidate"],
                    reference_score=lengths[reference] / costs[reference],
                    gain=summary.family_gains[family],
                )
                for family, lengths in sorted(summary.family_lengths.items())
            )
    except ValueError:
        families = ()  # A result this code can no longer read still has its verdict.
    policy = job.target.policy
    return EvaluationReport(
        reason=decision.reason,
        lower_gain=decision.lower_gain,
        confidence=policy.confidence,
        margin=policy.improvement_margin,
        family_tolerance=policy.family_tolerance,
        families=families,
    )


def _history(
    state: State,
    target: TargetConfig,
    slug: str,
    *,
    active: bool,
    evaluating: bool,
    period: dict[str, Any],
    shares: dict[str, float],
    releases: dict[str, Any],
    now: float,
    progress: Mapping[str, tuple[HeadProgress, ...]],
    reports: dict[str, EvaluationReport | None],
) -> ModelHistory:
    submissions = []
    for row in state.result_rows(target):
        commitment = Commitment.model_validate_json(row["commitment"])
        decision = Decision.model_validate_json(row["decision"])
        crowned = row["status"] == "won"
        evaluated_at = row["decided_at"]
        release = releases.get(row["id"]) if crowned else None
        job = EvaluationJob.model_validate_json(row["job"])
        prompts = prompts_key(job.dataset_plan_digest) if job.dataset_plan_digest else None
        if job.job_id not in reports:  # A decided job never changes: work its report out once.
            reports[job.job_id] = _report(state, job, decision)
        submissions.append(
            EvaluatedSubmission(
                submission_id=row["id"],
                hotkey=commitment.hotkey,
                uid=commitment.uid,
                submitted_at=min(row["submitted_at"] or evaluated_at, evaluated_at),
                evaluated_at=evaluated_at,
                crowned=crowned,
                speedup=decision.score,
                previous_best=decision.threshold,
                step_cost=decision.step_cost,
                share=shares.get(row["id"], 0),
                checkpoint_url=release.checkpoint_url if release else None,
                seed_block=job.round_context.seed_block if job.round_context else None,
                prompts_url=f"{PUBLIC_ARTIFACT_BASE_URL}/{prompts}"
                if prompts and state.metadata(f"published:{prompts}")
                else None,
                report=reports[job.job_id],
            )
        )
    submissions.sort(key=lambda s: (s.evaluated_at, s.submission_id), reverse=True)
    # A retired model evaluates nothing more, so it shows no queue.
    queue = []
    for row in state.queue_rows(target) if active else ():
        commitment = Commitment.model_validate_json(row["commitment"])
        queue.append(
            QueuedSubmission(
                submission_id=row["id"],
                hotkey=commitment.hotkey,
                uid=commitment.uid,
                submitted_at=row["submitted_at"] or now,
                status="evaluating" if row["status"] == "running" else "waiting",
                heads=progress.get(row["id"], ()) if row["status"] == "running" else (),
            )
        )
    crowned_speedups = [s.speedup for s in submissions if s.crowned and s.speedup is not None]
    return ModelHistory(
        id=slug,
        model_id=target.model_id,
        revision=target.revision,
        active_from=period["active_from"],
        active_to=None if active else period["active_to"],
        allocation=target.allocation if active else period["allocation"],
        methods=target.methods,
        gpu_type=target.hardware.gpu_type,
        gpu_count=target.hardware.gpu_count,
        queued=len(queue),
        evaluating=evaluating,
        evaluated=len(submissions),
        winners=sum(s.crowned for s in submissions),
        best_speedup=max(crowned_speedups, default=None),
        reward_shares=tuple(sorted((s.share for s in submissions if s.share), reverse=True)),
        queue=tuple(queue),
        submissions=tuple(submissions),
        session_queue_depth=EARLY_QUEUE_DEPTH if active else None,
        session_wait_seconds=SCHEDULE_SECONDS if active else None,
        step_costs=target.step_costs,
    )


def build_history(
    state: State,
    targets: tuple[TargetConfig, ...],
    owners: dict[int, str],
    now: float,
    block: int,
    progress: Mapping[str, tuple[HeadProgress, ...]] | None = None,
    reports: dict[str, EvaluationReport | None] | None = None,
) -> tuple[ModelIndex, dict[str, ModelHistory]]:
    """Every model the validator has run, active or not, from its own database. `reports`
    keeps each decided job's report between calls."""
    reports = {} if reports is None else reports
    enabled = {target_key(t): t for t in targets}
    # An enabled model is described by its current profile; a past one by its last.
    known = {target_key(t): t for t in state.models()} | enabled
    periods = state.model_periods()
    releases = state.publications()
    awards = state.awards(targets)
    slugs: dict[str, str] = {}
    for key, target in known.items():
        length = 7
        while (slug := model_slug(target.model_id, target.revision, length)) in slugs.values():
            length += 5  # two models sharing a name and a revision prefix
        slugs[key] = slug
    histories: dict[str, ModelHistory] = {}
    sessions = {s["target_key"] for s in state.active_sessions()}
    for key, target in known.items():
        active = key in enabled
        shares = {
            award.submission_id: share
            for award, share in reward_shares(
                [a for a in awards if active and a.profile_id == target.identity], owners, now
            )
        }
        histories[slugs[key]] = _history(
            state,
            target,
            slugs[key],
            active=active,
            evaluating=active and key in sessions,
            period=periods[key],
            shares=shares,
            releases=releases,
            now=now,
            progress=progress or {},
            reports=reports,
        )
    # Active models in competitions/ file name order, then retired models, most recent first.
    position = {target_key(t): i for i, t in enumerate(targets)}
    ordered = sorted(
        histories.values(),
        key=lambda m: (
            m.active_to is not None,
            position.get(f"{m.model_id}@{m.revision}", 0) if m.active_to is None else -m.active_to,
        ),
    )
    summaries = tuple(
        ModelSummary.model_validate(m.model_dump(include=set(ModelSummary.model_fields)))
        for m in ordered
    )
    index = ModelIndex(updated_at=now, finalized_block=block, models=summaries)
    return index, histories


def publish_history(
    state: State,
    store: ArtifactStore,
    targets: tuple[TargetConfig, ...],
    owners: dict[int, str],
    now: float,
    block: int,
    progress: Mapping[str, tuple[HeadProgress, ...]] | None = None,
    reports: dict[str, EvaluationReport | None] | None = None,
    *,
    write: Callable[..., None] = publish_file,
) -> ModelIndex:
    index, histories = build_history(state, targets, owners, now, block, progress, reports)
    for model_id, history in histories.items():
        data = (history.model_dump_json() + "\n").encode()
        write(state, store, f"dashboard/models/{model_id}.json", data, now)
    data = (index.model_dump_json() + "\n").encode()
    write(state, store, "dashboard/index.json", data, now, timed=True)
    return index
