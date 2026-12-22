# Scoring and emissions

## What is measured

Every head is measured serving the competition's target model with **greedy decoding**:
temperature zero, a fixed output length, and end-of-sequence ignored, the same for every
setup. Greedy verification keeps the target's own choice for every token, so a head
changes speed, never output.

A head is scored on how many verify steps the target needs, not on time. In each step the
target checks the head's draft block in one forward pass and keeps the longest prefix
that matches its own tokens, plus one token of its own. A better head gets more tokens
accepted per step, so the target needs fewer steps for the same output. What a step costs
depends on the head's layout (its block size and size), so each layout has a fixed
[step cost](#step-cost), measured once, and a head's score is its tokens per step divided
by that cost. Step counts don't depend on the machine's clock speed or temperature, and the
step cost is a fixed table, so results don't drift from one rental to the next as timings
did.

Each head serves one workload of [prompts](datasets.md), once, in its own engine:

| Concurrent requests | Requests | Output tokens |
| --- | --- | --- |
| 24 | 2,000 | 1,024 |

The engine may hold up to 32 requests (`--max-running-requests 32` in the competition's
`server_args`): with a cap of exactly 24, SGLang ran only 21 at once after its first start
on a pod.

The engine reports the target's verify steps for every request. Each head is compared on
the same prompts and GPU with one reference: the current winner, or the public reference
until a miner's head has won. The public reference counts as the first winner, but it is
never paid. A session measures the reference once, in its first evaluation that reaches a
verdict, and compares every later head with that measurement; a head that wins is the
reference from then on, with the measurement from its own evaluation. Each evaluation's
record holds both measurements.

Step counts still vary a little between runs, because batching changes the arithmetic
where two tokens nearly tie: identical runs differ by about 0.2% overall. Concurrency
matters more (8 instead of 32 concurrent requests gave 2% more tokens per step), so every
head is measured at the same concurrency.

## Score

A head's score is its acceptance length (output tokens per verify step, over the whole
workload, counting the target's own token) divided by its step cost. It is compared with
the reference prompt by prompt:

```text
score  = output tokens ÷ verify steps ÷ step cost
gain_i = (reference steps on prompt i × reference step cost)
       ÷ (head steps on prompt i × head step cost)
lower  = exp(mean(log gain_i) − t × se)
```

A session's prompts come from a few dozen source files, and prompts from the same file
behave alike, so the spread counts each file once. `se` is the larger of two standard
errors of `mean(log gain_i)`:

- over prompts: `sd(log gain_i) ÷ √n`, with `n` the number of prompts (2,000);
- over files: `√(G ÷ (G − 1) × Σ_f d_f²) ÷ n`, with `G` the number of source files and
  `d_f` the sum of `log gain_i − mean(log gain_i)` over file `f`'s prompts.

`t` is the one-sided 95% Student t quantile with G − 1 degrees of freedom. A head wins when
`lower` is above 1.01: with 95% confidence it serves more than 1% faster per prompt than
the reference, steps and step cost together. The more the gains vary from prompt to prompt and from file to file,
the wider this margin: in practice a head needs a gain of about 2.5% in the session. Sessions
before the file rule (`cluster_by_file` in the policy) used the spread over prompts alone,
with n − 1 degrees of freedom, and a 1.5% margin; they are scored as before.

A head must also not get slower on any family of prompts (chat, documents, instructions,
maths, agents; see [datasets](datasets.md#mix)): on each family its average gain,
`exp(mean(log gain_i))` over that family's prompts, must be at least 0.98. A head that
wins overall but is more than 2% slower on one family loses with the reason
`family_regression`. Sessions before this rule had no families and are scored as before.

It must also pass these checks:

- Every request produced its full output length and reported its verify steps.
- The hardware and engine match the competition.

Outputs are not compared. Batching makes even the target's own output differ between
runs where two tokens nearly tie, so an exact comparison would fail honest heads.
Instead, a head may differ from the qualified layout only in weight values and in the
layout fields the step cost table prices, and the engine's correctness is checked when the
worker image is qualified.

A failed rental or missing evidence is never counted as a loss. A submission whose
evaluations keep ending without a verdict is set aside as stalled.

Reports also show throughput, latency and acceptance rate (accepted ÷ drafted tokens).
They don't affect the score.

The first evaluations, in December 2026, timed heads against the target alone instead.
None of them reached a verdict, and they are no longer listed in the ledger.

## Step cost

The step cost of a layout is what one verify step of the target costs with it, relative to
the public head's layout (block size 8, 5 layers, MLP width 6144, 16 attention heads,
2 key-value heads), which costs exactly 1. It was measured once, on 2026-12-22, on three
RTX PRO 6000 machines (the median of the three), serving with 1, 2, 4, 8, 16 and 24
requests running at once, and is frozen in the competition's settings (`step_costs` in
[competitions/](../competitions/)). Changing it changes the competition's benchmark, so it
is changed rarely and announced. At each of those levels `n`:

```text
block(n)  = the block size's measured step cost
draft(n)  = layers(n) + L × width(n) × (extra attention and MLP parameters per layer, in millions)
factor(n) = block(n) + (draft(n) − 1) × √block(n)
step cost = geometric mean of factor(n) over the six levels, weighted by n
```

Each level counts by the tokens it serves: with 24 requests running, a server produces
24 times as many tokens per step as with one, so its busy periods make up most of what
users receive, and acceptance is measured at about 24 requests too. Busy steps are
compute-bound, so drafting many tokens costs most there: a smaller block often pays.

`layers(n)` is the measured cost of `L` draft layers, on a straight line between the
measured 1, 2, 5, 10 and 16. Each layer costs about 1% with one request running and about
0.5% with 24; a block of 16 costs 1.46 and a block of 2 0.58. A head of block 12 with
8 layers and MLP width 8192 costs 1.276, so it must accept 28% more tokens per step than
the public head to tie. The square root came from a check of deep and shallow heads at
blocks 2, 4 and 16: the draft's extra time grows with the block's step time, but more
slowly. Full attention is charged like the sliding window, and which target layers a head
reads costs nothing measurable. Each evaluation publishes its head's step cost.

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
- The public reference is the head to beat until the first winner. It earns nothing.

## References

- [SpecForge DFlash2](https://sgl-project.github.io/SpecForge/concepts/DFlash2.html)
- [SpecForge training and export](https://github.com/sgl-project/SpecForge/blob/main/docs/sections/basic_usage/training.md)
- [SGLang speculative decoding counters](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/speculative/spec_decoding_metrics.py)
