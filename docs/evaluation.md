# Evaluation

`prexon-evaluate` benchmarks one DFlash2 head using the same measurement and
scoring library as the validator. Standalone reports are development results;
they do not admit submissions, promote winners, or publish weights.

## Run a benchmark

```bash
uv sync --frozen
uv run prexon-evaluate --competition RadixArk/Qwen4-35B-A3B-NVFP4 --head /path/exported-head
uv run prexon-evaluate --competition RadixArk/Qwen4-35B-A3B-NVFP4 --head /path/exported-head \
  --mode full --public-head /path/public-reference
uv run prexon-evaluate --competition RadixArk/Qwen4-35B-A3B-NVFP4 --head /path/exported-head \
  --mode compare --incumbent-head /path/winner-head
```

`--competition` names a model in `competitions/` (`uv run prexon-miner competitions`
lists them), active or not. Its target, image, GPU requirements and
[dataset manifest](datasets.md) come from there, so a local result is measured on the
validator's benchmark.

| Mode | Measurements | Result |
| --- | --- | --- |
| `head` (default) | Candidate speculative configuration only | Throughput, latency, and acceptance metrics |
| `full` | Target-only, candidate, and supplied references | Speedup, confidence, and a benchmark preview |
| `compare` | Your head and the winner head only | Your head ÷ winner per workload and overall, with a lower bound |

Head mode still needs the target LLM; it measures serving with that head rather
than the draft network alone. Full mode measures only supplied references and
uses no saved baseline scores. See [scoring](scoring.md) for comparison rules.

Compare mode is the cheaper check of whether a head can beat the current winner: about
half the engine starts of full mode. One engine without a head first runs every workload
once, untimed, so kernel compiles stay out of the timed runs. Each repeat then starts a
fresh engine per head, alternating which head goes first. The report gives your head's
throughput divided by the winner's, its lower bound at the competition's confidence, and
whether both exceed the validator's improvement margin. That is an estimate: the validator
also measures target-only and the public reference and checks drift.

## Run size

`--size` trades accuracy for GPU time. It keeps each workload's concurrency (the same batch
shapes) and output length, and changes only how many requests are sent and how often:

| `--size` | low / medium / high requests | Repeats | Result |
| --- | --- | --- | --- |
| `full` (default) | 64 / 256 / 1024 | 3 | The validator's benchmark |
| `light` | 16 / 64 / 256 (a quarter, at least 8 full waves) | 3 | Same verdicts with a wider confidence range |
| `smoke` | 4 / 8 / 32 (one wave) | 1 | Numbers only: checks that a head loads and serves |

Light runs take about half the time of full runs, but fewer prompts make them noisier, so
a small real gain can show as not clear. Use them to screen heads, and a full run before
deciding. Smoke runs give no confidence range and no verdict. The values in the table are
for the Qwen4 competition; sizes scale any competition the same way.

To get the current winner head, take the newest winner for the competition from the
dashboard data and unpack its released package without the manifest:

```bash
curl -s https://s3.hippius.com/prexon-public/dashboard/snapshot.json | jq -r \
  '[.winners[] | select(.competition_id == "RadixArk/Qwen4-35B-A3B-NVFP4")]
   | max_by(.promoted_at) | .checkpoint_url'
curl -fsSLo winner.tar.gz "<checkpoint_url from above>"
mkdir winner-head && tar -xzf winner.tar.gz -C winner-head --exclude manifest.json
```

## Options

| Option | Purpose / default |
| --- | --- |
| `--competition MODEL_ID` | The benchmark: a model in `competitions/` (required) |
| `--head PATH` | The draft model to measure: `config.json` and safetensors (required) |
| `--mode` | `head` (default), `full` or `compare` |
| `--size` | `full` (default), `light` or `smoke`; see [run size](#run-size) |
| `--public-head`, `--incumbent-head` | Full mode: the public reference and the current winner to compare against. Compare mode requires `--incumbent-head` and refuses `--public-head` |
| `--backend` | `lium` (default) rents a pod; `pod` uses this GPU machine |
| `--target-path` | A copy of the target already on the GPU machine; absolute for Lium |
| `--seed` | Picks the round's prompts; default `42` |
| `--session-seconds`, `--session-max-cost` | Rental limits; default `SESSION_SECONDS` and `SESSION_MAX_COST` |

Reports and rental records go to `runtime/evaluations/` (`EVALUATIONS_DIR` in
`evaluation/config.py`), and SGLang listens on port 30000 inside the pod. Reference heads
are ignored in head mode.
A local target path does not authenticate the checkpoint revision; use a verified
snapshot. Template values are placeholders, not qualified model/GPU combinations.

## Lium or an existing pod

For Lium, fill in the Evaluation section of the checkout's `.env`; miners and
validators use the same section:

```dotenv
LIUM_API_KEY=your-private-key
LIUM_TEMPLATE_ID=your-template-id
HF_TOKEN=your-read-only-token
SSH_PRIVATE_KEY=~/.ssh/id_ed25519
SSH_PUBLIC_KEY=~/.ssh/id_ed25519.pub
```

One template serves every competition: it runs the worker image pinned in
`competitions/shared.json` (image, tag and digest must match it exactly, start command
`sleep infinity`, port 22). A competition file's `lium_template_id` overrides it.

Each rental downloads the target from Hugging Face to the pod's local disk;
`target-staging.log` in the run's logs says how long it took. The download is bound by
the host's connection, so a competition's `hardware.min_download_mbps` (default 1000)
rents only hosts whose download speed, as Lium measures it, is at least that many Mbit/s.

`HF_TOKEN` is required: every model, tokenizer and dataset download uses it, and
nothing is rented without it. The token is sent to every rented pod, so use a read-only
one: the targets are public models. Pods download in Hugging Face's high-performance
mode (`HF_XET_HIGH_PERFORMANCE=1`).

`evaluation/config.py` holds the other values: the Lium URL, the dataset cache and the
default round limits (`SESSION_SECONDS`, `SESSION_MAX_COST`), which
`--session-seconds` and `--session-max-cost` override.

The host can be CPU-only. A [qualified worker image](docker.md) must supply SGLang/Torch and
working SSH. Frozen heads and the selected plan travel over SSH; host credentials
and the full dataset corpus stay on the host. The target is downloaded
inside the GPU pod.

Use `--backend pod` to evaluate in an existing GPU environment. If the runtime is
installed system-wide, create the project venv with
`uv venv --system-site-packages .venv` before syncing. Prexon does not install the
CUDA runtime. Both backends validate and freeze data-only heads before use.

## Reports and recovery

Completed invocations write unique reports under `output_dir/head/`,
`output_dir/full/` or `output_dir/compare/`. The CLI prints the report path and candidate
metrics; full mode also prints target-only speedup, and compare mode prints both heads'
throughput per workload and your head ÷ winner. Throughput is the geometric mean over
repeats; reported p95 is the worst repeat. Acceptance length includes the target's
correction/bonus token. Missing engine counters are null.

Lium runs keep private `.lium.json` journals and adjacent log archives. Inputs,
mode, exact rental request, and execution identity are saved before paid actions.
A directory lock prevents concurrent ownership of an output directory. Compatible
unfinished runs resume; changed inputs require cleanup first.

```bash
# Validate and quote without renting.
uv run prexon-evaluate --competition RadixArk/Qwen4-35B-A3B-NVFP4 --head /path/exported-head --dry-run

# Retry cleanup of unfinished rentals.
uv run prexon-evaluate --cleanup-only
```

An unresolved create attempt is recovered by its saved identity. If no pod is
identifiable, the run is inconclusive and cleanup remains pending. Once the saved
deadline plus the requested provider lifetime and a 60-second allowance have
elapsed, a successful lookup with no matching pod closes the journal as
`expiry_unconfirmed`. This records presumed automatic expiry, not confirmed
deletion. Failed lookups or deletion attempts remain pending. Head files are not
required for cleanup; journals are retained for reconciliation.

Deletion is attempted after completion, failure, SIGTERM, and Ctrl-C. Price,
observed spend, and deadlines are monitored; provider-side budgets are still
needed because billing can lag. Engine/staging cleanup is awaited on cancellation.

| Exit status | Meaning |
| --- | --- |
| 0 | Completed head measurements or passing full preview |
| 1 | Completed full evaluation failed benchmark gates |
| 2 | Invalid input, incomplete evidence, or pending cleanup |

Python callers use `evaluation.runner.evaluate`. Production jobs wrap shared measurement/scoring with
validator-specific identity, qualification, and deadline checks.
