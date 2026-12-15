# Evaluation

`prexon-evaluate` measures a draft head on a GPU with the same code the validator uses.
Its results are for development: they don't submit anything or affect emissions.

## Quick start

```bash
uv sync --frozen
cp .env.example .env   # fill in the Evaluation section, see below
uv run prexon-evaluate --competition RadixArk/Qwen4-35B-A3B-NVFP4 --head /path/head \
  --mode compare --incumbent-head /path/winner-head
```

`--competition` takes a model from `competitions/`. The target, worker image, GPU and
prompts all come from there, so you measure on the validator's benchmark.

## Modes

| Mode | Measures | Reports |
| --- | --- | --- |
| `head` (default) | Your head only | Throughput, latency and acceptance |
| `compare` | Your head and the winner head (`--incumbent-head`) | Your head ÷ winner per workload and overall, a lower bound, and whether it clears the 1.5% margin |
| `full` | Target alone, your head, and the references you supply (`--public-head`, `--incumbent-head`) | Speedup over the target, and a preview of the validator's verdict |

**Compare** is the quickest way to know whether a head can win. It uses about half the
engine starts of full mode. First an engine with your head runs every workload once,
untimed, so kernel compiles stay out of the timing; the winner head gets its own warm-up
engine if its architecture differs. Then each round starts a fresh engine
per head, alternating which head goes first. Its verdict is an estimate: the validator
also measures the target alone and the public reference.

**Full** is the validator's procedure. It uses only the references you supply.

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

Then pass `--incumbent-head public-head`.

## Run size

`--size` trades accuracy for GPU time. It keeps each workload's concurrency and output
length, and sends fewer requests:

| `--size` | Requests (low / medium / high) | Rounds | Result |
| --- | --- | --- | --- |
| `full` (default) | 64 / 256 / 1024 | 3 | The validator's benchmark |
| `light` | 16 / 64 / 256 | 3 | A verdict, with a wider confidence range |
| `smoke` | 4 / 8 / 32 | 1 | Numbers only: checks that the head loads and serves |

A light run takes about half the time of a full one, but fewer prompts make it noisier,
so a small real gain may show as unclear. Screen with light, decide with full. The table
shows the Qwen4 numbers; other competitions scale the same way.

A full-size compare run on Qwen4 rents the GPU for about 85 minutes, including the
47 GB model download and 7 engine starts.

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
  it. It is sent to the pod, so use a read-only token.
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
| `--mode` | `head` (default), `compare` or `full` |
| `--size` | `full` (default), `light` or `smoke` |
| `--incumbent-head`, `--public-head` | Heads to compare against. Compare mode needs `--incumbent-head` and refuses `--public-head` |
| `--backend` | `lium` (default) or `pod` (this machine) |
| `--target-path` | A copy of the target already on the GPU machine |
| `--seed` | Chooses the prompts; default `42` |
| `--session-seconds`, `--session-max-cost` | Rental time and spending limits |
| `--dry-run` | Validate the inputs and get a price quote without renting |
| `--cleanup-only` | Delete rentals left by interrupted runs |

## Reports

Reports go to `runtime/evaluations/<mode>/` as JSON, next to the pod's logs. The command
prints the report path and the main numbers. Throughput is the geometric mean over
rounds; acceptance length includes the target's own correction token.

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
