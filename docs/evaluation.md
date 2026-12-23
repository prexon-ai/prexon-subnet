# Evaluation

`prexon-evaluate` measures a draft head on a GPU with the same code the validator uses.
Its results are for development: they don't submit anything or affect emissions.

## Quick start

```bash
uv sync --frozen --extra miner --extra datasets
cp .env.example .env   # fill in the Evaluation section, see below
uv run prexon-evaluate --competition RadixArk/Qwen4-35B-A3B-NVFP4 --head /path/head \
  --mode full --incumbent-head /path/winner-head
```

`--competition` takes a model from `competitions/`. The target, worker image, GPU and
prompts all come from there, so you measure on the validator's benchmark.

## Modes

| Mode | Measures | Reports |
| --- | --- | --- |
| `head` (default) | Your head only | Acceptance length, plus throughput, latency and acceptance rate |
| `full` | Your head and one reference: `--incumbent-head` (the winner) or `--public-head` | Both acceptance lengths, the lower bound of your gain per prompt (after each head's step cost), and the validator's verdict: more than 1% better overall, and no family of prompts more than 2% worse |

Each head serves the workload once in its own engine, as on the validator.

**Full** is how to know whether a head can win: the validator compares a new head with
the current winner in the same way. Until the first winner, the public reference is the
head to beat; pass it as `--public-head`.

### Get the winner head

```bash
curl -s https://s3.hippius.com/prexon-public/dashboard/snapshot.json | jq -r \
  '[.winners[] | select(.competition_id == "RadixArk/Qwen4-35B-A3B-NVFP4")]
   | max_by(.promoted_at) | .checkpoint_url'
curl -fsSLo winner.tar.gz "<checkpoint_url from above>"
mkdir winner-head && tar -xzf winner.tar.gz -C winner-head --exclude manifest.json
```

Until the first winner, compare against the public reference instead (`hf` comes with
the miner extra):

```bash
uv run hf download RadixArk/Qwen4-35B-A3B-Dflash2 config.json model.safetensors \
  --revision 162f0a55c9d0649a91eaf7d4514df15f6c5c95c8 --local-dir public-head
```

Then pass `--public-head public-head`.

## A session's prompts

After each session, the dashboard links the prompts it used (`prompts_url` in the
[model history](api.md)). Pass that link to measure on exactly those prompts:

```bash
uv run prexon-evaluate --competition RadixArk/Qwen4-35B-A3B-NVFP4 --head /path/head \
  --mode full --incumbent-head /path/winner-head \
  --prompts https://s3.hippius.com/prexon-public/prompts/<sha256>.json
```

It draws the prompts again with the session's `seed` (from the file) and checks that they
are the session's plan, so your result compares with the session's. Passing that seed as
`--seed` draws the same prompts without the check. After a change to the competition's
settings, `--prompts` stops and says the session ran a different benchmark; `--seed` has
no such check and draws other prompts.

## Run size

`--size` trades accuracy for GPU time. It keeps the concurrency and output length, and
sends fewer requests:

| `--size` | Requests | Result |
| --- | --- | --- |
| `full` (default) | 2,000 | The validator's benchmark |
| `light` | 500 | A verdict, with a wider confidence range |
| `smoke` | 24 | Numbers only: checks that the head loads and serves |

Fewer prompts make a light run noisier, so a small real gain may show as unclear. Screen
with light, decide with full. The table shows the Qwen4 numbers; other competitions
scale the same way.

On an RTX PRO 6000, one Qwen4 head takes about 13 minutes at full size: 2.5 to 4.5
minutes to start the engine and about 10 minutes to serve the prompts. A full-size run
with a reference rents the GPU for about 30 minutes, plus the 47 GB model download.

## Lium or your own GPU

By default each run rents a GPU on [Lium](https://lium.io) and deletes it when done. Fill
in the Evaluation section of `.env`:

```dotenv
LIUM_API_KEY=your-key
LIUM_TEMPLATE_ID=your-template-id
HF_TOKEN=your-read-only-token
SSH_PRIVATE_KEY=~/.ssh/id_ed25519
SSH_PUBLIC_KEY=~/.ssh/id_ed25519.pub
```

- **Template:** create one Lium template that runs the worker image pinned in
  `competitions/shared.json` (image, tag and digest must match exactly), with start
  command `sleep infinity` and port 22.
- **Hugging Face token:** required; every download uses it, and nothing is rented without
  it. It is sent to the pod, so use a read-only token. Prompts come partly from The Stack
  and Infinity-Instruct, which are gated: accept their terms first (see
  [datasets](datasets.md#sources)).
- **Hardware:** the competition's `hardware` settings choose the machine, including a
  minimum download speed, since each rental downloads the target model.

Your machine can be CPU-only; it sends the heads and the selected prompts to the pod over
SSH.

To use a GPU machine you already have, pass `--backend pod`. It needs the competition's
SGLang build installed. If SGLang is installed system-wide, create the venv with
`uv venv --system-site-packages .venv` before `uv sync`.

## Options

| Option | Purpose |
| --- | --- |
| `--competition MODEL_ID` | The benchmark (required) |
| `--head PATH` | Your head: `config.json` and safetensors (required) |
| `--mode` | `head` (default) or `full` |
| `--size` | `full` (default), `light` or `smoke` |
| `--incumbent-head`, `--public-head` | Full mode: the head to compare against, one of the two |
| `--backend` | `lium` (default) or `pod` (this machine) |
| `--target-path` | A copy of the target already on the GPU machine |
| `--seed` | Chooses the prompts; default `42`. A session's seed draws that session's prompts |
| `--prompts LINK` | A finished session's prompts link (or a saved copy): measure on its prompts |
| `--session-seconds`, `--session-max-cost` | Rental time and spending limits |
| `--dry-run` | Validate the inputs and get a price quote without renting |
| `--cleanup-only` | Delete rentals left by interrupted runs |

## Reports

Reports go to `runtime/evaluations/<mode>/` as JSON, next to the pod's logs. The command
prints the report path and the main numbers. Acceptance length is output tokens per
verify step, including the target's own token. A head's score is its acceptance length
divided by its [step cost](scoring.md#step-cost); each measurement in the report carries
its head's `step_cost`.

| Exit code | Meaning |
| --- | --- |
| 0 | Measured, and the head passes (or there is no verdict in this mode) |
| 1 | Measured, and the head fails the margin |
| 2 | Bad input, incomplete run, or a rental still waiting for cleanup |

### Interrupted runs

Each Lium run keeps a private journal (`.lium.json`) with its inputs and rental, saved
before anything is paid for. Running the same command again resumes it; changed inputs
need `--cleanup-only` first. The rental is deleted after success, failure, Ctrl-C or
SIGTERM. Price and spend are watched during the run, but set a spending limit in your
Lium account too: billing can lag.
