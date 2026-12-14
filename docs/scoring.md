# Scoring and emissions

Prexon measures **greedy decoding** with a fixed output-token budget, temperature
zero, and EOS ignored equally for every arm. A target profile pins the target
checkpoint, dtype, engine version, worker image digest, total GPU allocation,
workload settings, methods, and evaluation policy. An operator qualification
artifact is mandatory; finite output comparisons supplement review of the
runtime's verification algorithm.

## Measurement

For workload j, Q is complete output tokens divided by the independently measured
wall time of the full closed batch. Requests run up to the configured concurrency.
Request latency excludes client-side waiting for a free concurrency place; full batch
throughput includes it. Warmup and model loading are excluded from steady-state Q.
Every arm uses the same prompts, request count, and output budget. Before the opening
target-only anchor, the first engine runs every workload once untimed: a fresh pod compiles
kernels for each new input shape, and later engines reuse them from disk, so compiles stay
out of timed runs.
Dataset workloads use the [pinned general-purpose pools](datasets.md), sampled
without replacement once per session after the submission cutoff. Every candidate
and reference uses that session's frozen input token IDs; reports bind measurements
to the manifest, plan and sampling seed. Missing/mismatched selection evidence is
inconclusive. Inline text workloads remain available for development smoke tests.
Startup/loading remain operational costs and must be included when estimating the
cost and duration of a rental pilot. There are no guaranteed evaluation durations.

Worker reports separately record head-artifact staging, target staging, engine
startup, warmup, reference-anchor measurement, scheduled measurement, and total job
seconds. These timings are included in sanitized dashboard reports for pilot budgeting.

Each round measures target-only, candidate, and any public/incumbent references.
Arm order is deterministically shuffled from the validator's random job identity.
The evaluator restarts the engine for each configuration and warms it consistently.
Persistent Hugging Face downloads and a per-rental local snapshot cache avoid
downloading/staging the large target for every head. GPU
weight loading still happens on engine restart. Draft-only hot swapping is not
implemented or assumed; it requires separate runtime qualification.

## Score and promotion

The score is the weighted geometric mean of candidate throughput ratios against
target-only across workloads and rounds:

```text
score = exp(mean_round(sum_j(weight_j * log(Q_candidate / Q_target_only))))
threshold = max(1, score_public_reference, score_incumbent)
```

Absent public/incumbent references contribute 1. The qualifying point estimate
must strictly exceed `(1 + improvement_margin) * threshold`. Each paired comparison
against target-only/public/incumbent must also establish that gain with a one-sided
Student t lower bound on per-round weighted log-throughput differences. Bonferroni
adjustment covers the required comparisons jointly at the configured confidence.
Rounds are the statistical units; requests within a batch are not independent
replicates. This protocol assumes sufficiently stable round-level log differences;
its coverage, repeat count, workload mix, and margins need pilot calibration.

Complete output budgets, hardware/runtime matching, bounded reference
drift, configured p95 latency SLOs, and required-cell regression checks are gates.
Outputs are not compared: greedy verification keeps the target's choice for every token,
and a head may differ from a qualified checkpoint schema only in weight values. Batching
makes even the target's own output differ between runs where two tokens nearly tie, so an
exact comparison would fail honest heads. Engine correctness is checked when a worker
image is qualified, not in each evaluation. Infrastructure
failures/missing evidence do not become fabricated miner losses; a submission whose
evaluations keep ending without a verdict is set aside as stalled. The cell regression
check compares each candidate workload's geometric throughput against the strongest
reference on that workload. All scheduled measurements are retained.

SGLang counters, when provided, report strict accepted draft tokens, proposed draft
tokens, and verification steps. Acceptance rate is accepted/proposed; average
acceptance length is completed tokens/verification steps and **includes the
correction/bonus token**. Missing runtime counters remain null. These diagnostics
have no reward weight.

The example defaults are a 1.5% margin, 95% confidence, 5% maximum regression/drift,
three rounds, and 20/30/50 workload weights. Calibrate them with the intended
target, runtime, and hardware before production.

## Emissions

Each target's whole allocation goes to its most recent promoted winners, newest
first:

| Winners | Split of the target's allocation |
| --- | --- |
| 1 | 100% |
| 2 | 70% / 30% |
| 3 or more | 50% / 35% / 15% to the three most recent |

Rewards do not expire: a winner is paid until three newer winners replace it. A
winner whose hotkey no longer owns its UID is passed over and the next most recent
winner moves up, so nothing is burned while a target has an eligible winner. A
target with no eligible winner burns its own allocation. Dropping out of the split
does not reset the incumbent. Awards aggregate across targets. Retries
do not create duplicate awards or reset their start times. Weight publication is a
separate retryable chain operation, not a new promotion.

Runtime references:

- [SpecForge DFlash2](https://sgl-project.github.io/SpecForge/concepts/DFlash2.html)
- [SpecForge training/export](https://github.com/sgl-project/SpecForge/blob/main/docs/sections/basic_usage/training.md)
- [SGLang speculative counters](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/speculative/spec_decoding_metrics.py)
