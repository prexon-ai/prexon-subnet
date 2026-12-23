"""Benchmark evidence decisions reusable independently of subnet authority."""

from __future__ import annotations

from evaluation.datasets.sampling import validate_selection
from evaluation.metrics import AcceptanceSummary, acceptance_summary
from shared.contracts import BenchmarkEvidence, Decision, HardwareEvidence
from shared.targets import TargetConfig


def hardware_matches(target: TargetConfig, hardware: HardwareEvidence) -> bool:
    return (
        hardware.engine_version == target.engine_version
        and len(hardware.gpu_names) == target.hardware.gpu_count
        and len(hardware.gpu_memory_gb) == target.hardware.gpu_count
        and hardware.tensor_parallel_size == target.tensor_parallel_size
        and all(
            target.hardware.gpu_type.lower().replace(" ", "") in name.lower().replace(" ", "")
            for name in hardware.gpu_names
        )
        and all(v >= target.hardware.min_vram_gb for v in hardware.gpu_memory_gb)
        and (not target.hardware.require_nvlink or "NV" in hardware.topology)
    )


def benchmark_summary(
    target: TargetConfig, result: BenchmarkEvidence, arms: tuple[str, ...]
) -> AcceptanceSummary:
    """The comparison a verdict reads: with the prompts' families when the policy checks
    them, and their source files when it clusters by file."""
    selection = result.dataset_selection
    tolerance = target.policy.family_tolerance
    families = selection.workloads[0].families if selection and tolerance is not None else ()
    files = selection.workloads[0].files if selection and target.policy.cluster_by_file else ()
    return acceptance_summary(target, result.measurements, arms, families, files)


def score_benchmark(
    target: TargetConfig, result: BenchmarkEvidence, arms: tuple[str, ...]
) -> Decision:
    """Win only if, with the policy's confidence, the candidate needs fewer verify steps per
    prompt than every reference head by more than the margin, after each head's step cost.
    Production adds identity, expiry and qualification gates."""

    def inconclusive(reason: str) -> Decision:
        return Decision(outcome="inconclusive", reason=reason)

    if result.status != "complete" or result.finished_at <= result.started_at:
        return inconclusive("incomplete_or_expired_evidence")
    try:
        validate_selection(target, result.dataset_selection)
    except ValueError:
        return inconclusive("dataset_selection_mismatch")
    if (
        "candidate" not in arms
        or len(arms) < 2
        or len(set(arms)) != len(arms)
        or set(arms) - {"candidate", "public", "incumbent"}
    ):
        return inconclusive("invalid_comparison_arms")
    if result.hardware is None or not hardware_matches(target, result.hardware):
        return inconclusive("hardware_or_runtime_mismatch")
    tolerance = target.policy.family_tolerance
    try:
        summary = benchmark_summary(target, result, arms)
    except ValueError:
        return inconclusive("missing_measurement")
    won = summary.lower_gain > 1 + target.policy.improvement_margin + 1e-12
    reason = "qualified_improvement" if won else "insufficient_confident_improvement"
    # A head that is faster overall must not be slower on any one family of prompts.
    if won and tolerance is not None:
        if any(gain < 1 - tolerance - 1e-12 for gain in summary.family_gains.values()):
            won, reason = False, "family_regression"
    scores = {arm: length / summary.costs[arm] for arm, length in summary.lengths.items()}
    return Decision(
        outcome="won" if won else "lost",
        reason=reason,
        score=scores["candidate"],
        threshold=max(score for arm, score in scores.items() if arm != "candidate"),
        lower_gain=summary.lower_gain,
        step_cost=summary.costs["candidate"] if target.step_costs is not None else None,
    )
