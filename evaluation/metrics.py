"""Numerical summaries shared by authoritative scoring and local previews."""

from __future__ import annotations

import math
from statistics import mean, stdev

from scipy.stats import t as student_t

from shared.contracts import Measurement
from shared.targets import FrozenModel, TargetConfig


class AcceptanceSummary(FrozenModel):
    # Output tokens per verify step for each head; the target alone makes 1.
    lengths: dict[str, float]
    # Each head's step cost from the competition's table (1 without one): a score is its
    # length divided by this.
    costs: dict[str, float] = {}
    # The smallest lower confidence bound of the candidate's per-prompt gain over a reference.
    lower_gain: float
    # Per family of prompts, the candidate's smallest average gain per prompt over a reference
    # (geometric mean); empty when the prompts have no families.
    family_gains: dict[str, float] = {}
    # Per family of prompts, its number of prompts and each head's output tokens per verify
    # step on them.
    family_prompts: dict[str, int] = {}
    family_lengths: dict[str, dict[str, float]] = {}


def acceptance_summary(
    target: TargetConfig,
    measurements: tuple[Measurement, ...],
    arms: tuple[str, ...],
    families: tuple[str, ...] = (),
    files: tuple[int, ...] = (),
) -> AcceptanceSummary:
    """Compare heads prompt by prompt: each prompt's gain is the reference's verify steps over
    the candidate's, for the same output tokens, times the reference's step cost over the
    candidate's. Live serving makes a prompt's steps vary from run to run, so the bound comes
    from the spread over all prompts."""
    references = [arm for arm in arms if arm != "candidate"]
    if (
        "candidate" not in arms
        or not references
        or len(set(arms)) != len(arms)
        or not set(arms).issubset({"candidate", "public", "incumbent"})
    ):
        raise ValueError("Invalid measured configurations")
    (workload,) = target.workloads
    rows: dict[tuple[str, str], Measurement] = {(m.workload, m.arm): m for m in measurements}
    if len(rows) != len(measurements) or rows.keys() != {(workload.name, a) for a in arms}:
        raise ValueError("Missing, duplicate, or unexpected measurements")
    budget = workload.requests * workload.output_tokens
    steps, costs = {}, {}
    for arm in arms:
        m = rows[workload.name, arm]
        if (
            m.output_tokens != budget
            or m.expected_tokens != budget
            or len(m.request_steps) != workload.requests
            or max(m.request_steps) > workload.output_tokens
        ):
            raise ValueError("Incomplete output budget or verify step counts")
        cost = 1.0 if target.step_costs is None else m.step_cost
        if cost is None:
            raise ValueError("Missing step cost")
        steps[arm] = m.request_steps
        costs[arm] = cost
    n = workload.requests
    if families and len(families) != n:
        raise ValueError("Give one family per measured prompt")
    groups = len(set(files))
    if files and (len(files) != n or groups < 2):
        raise ValueError("Give one source file per measured prompt, from two files or more")
    # With source files, each file is one sample: fewer degrees of freedom.
    samples = groups if files else n
    quantile = float(
        student_t.ppf(1 - (1 - target.policy.confidence) / len(references), samples - 1)
    )
    lower_bounds = []
    family_gains: dict[str, float] = {}
    for arm in references:
        priced = math.log(costs[arm] / costs["candidate"])
        gains = [
            math.log(r / c) + priced for r, c in zip(steps[arm], steps["candidate"], strict=True)
        ]
        spread = stdev(gains) / math.sqrt(n)
        if files:
            # Prompts from one file behave alike, so each file's summed deviation from the
            # mean counts as one sample (a cluster-robust standard error).
            average = mean(gains)
            sums: dict[int, float] = {}
            for gain, file in zip(gains, files, strict=True):
                sums[file] = sums.get(file, 0.0) + gain - average
            clustered = (
                math.sqrt(groups / (groups - 1) * math.fsum(s * s for s in sums.values())) / n
            )
            spread = max(spread, clustered)
        lower_bounds.append(math.exp(mean(gains) - quantile * spread))
        for family in set(families):
            gain = math.exp(mean(g for g, f in zip(gains, families, strict=True) if f == family))
            family_gains[family] = min(gain, family_gains.get(family, gain))
    family_prompts = {family: families.count(family) for family in set(families)}
    family_lengths = {
        family: {
            arm: count
            * workload.output_tokens
            / sum(s for s, f in zip(counts, families, strict=True) if f == family)
            for arm, counts in steps.items()
        }
        for family, count in family_prompts.items()
    }
    return AcceptanceSummary(
        lengths={arm: budget / sum(counts) for arm, counts in steps.items()},
        costs=costs,
        lower_gain=min(lower_bounds),
        family_gains=family_gains,
        family_prompts=family_prompts,
        family_lengths=family_lengths,
    )
