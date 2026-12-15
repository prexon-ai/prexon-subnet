# Scoring and emissions

## What is measured

Every head is measured serving the competition's target model with **greedy decoding**:
temperature zero, a fixed output length, and end-of-sequence ignored, the same for every
setup. Greedy verification keeps the target's own choice for every token, so a head
changes speed, never output.

A round runs three workloads on the same [prompts](datasets.md):

| Workload | Concurrent requests | Requests | Output tokens | Weight |
| --- | --- | --- | --- | --- |
| low | 1 | 64 | 256 | 20% |
| medium | 8 | 256 | 256 | 30% |
| high | 32 | 1024 | 256 | 50% |

Throughput Q is the output tokens divided by the wall time of the whole workload.
Engine start and model loading are not counted.

A session evaluates each head over 3 rounds. In each round, the target alone, the
candidate, the public reference and the current winner (the incumbent) each get a fresh
engine, in a shuffled order. The target alone is also measured once before and once
after all rounds, to detect drift. Kernel compiles stay out of the timing: before its
first measurement, the first engine runs every workload once untimed, and before the
rounds, one engine per head architecture does the same. A timed run that still compiles a
kernel is run again once; if it compiles again, the session is inconclusive.

## Score

A head's score is its speedup over the target alone: the weighted geometric mean over
workloads and rounds.

```text
score     = exp(mean over rounds of sum over workloads(weight × log(Q_head / Q_target)))
threshold = max(1, score of the public reference, score of the incumbent)
```

A missing reference counts as 1. A head wins when both hold:

1. **Its score is more than 1.5% above the threshold.**
2. **The gain is confident.** Against each of the target, the public reference and the
   incumbent, a one-sided Student t lower bound on the per-round differences also clears
   the 1.5% margin, at 95% confidence shared across the comparisons (Bonferroni). With 3
   rounds, the round-to-round spread decides how much real gain is needed.

It must also pass these checks:

- Every request produced its full output length.
- The hardware and engine match the competition.
- The target alone drifted less than 5% between the first and last measurement.
- No workload is more than 5% slower than the strongest reference on that workload.

Outputs are not compared. Batching makes even the target's own output differ between
runs where two tokens nearly tie, so an exact comparison would fail honest heads.
Instead, a head may differ from the qualified layout only in weight values, and the
engine's correctness is checked when the worker image is qualified.

A failed rental or missing evidence is never counted as a loss. A submission whose
evaluations keep ending without a verdict is set aside as stalled.

Reports also show acceptance rate (accepted ÷ drafted tokens) and acceptance length
(output tokens per verification step, including the target's correction token). They
don't affect the score.

## Emissions

Each competition has an allocation: its percentage of the subnet's emissions
(`allocation` in its file; Qwen4 has 30). Its three most recent winners get fixed shares
of it, newest first:

| Place | Share of the allocation |
| --- | --- |
| Newest winner | 50% |
| Second | 35% |
| Third | 15% |

A place with no winner is burned, and so is any part of the 100% that active
competitions don't claim. With one Qwen4 winner, that winner gets 30% × 50% = 15% of
the emissions and 85% is burned.

- Rewards don't expire: a winner is paid until three newer winners replace it.
- A winner whose hotkey no longer owns its UID is skipped, and the next winner moves up.
- Leaving the split doesn't change the incumbent: new heads must still beat the latest
  winner.

## References

- [SpecForge DFlash2](https://sgl-project.github.io/SpecForge/concepts/DFlash2.html)
- [SpecForge training and export](https://github.com/sgl-project/SpecForge/blob/main/docs/sections/basic_usage/training.md)
- [SGLang speculative decoding counters](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/speculative/spec_decoding_metrics.py)
