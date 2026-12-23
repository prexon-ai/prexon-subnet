# Miner guide

A miner trains a DFlash2 draft head for a competition's target model, measures it, and
submits it. A head is a `config.json` plus safetensors weights.

## Setup

```bash
git clone https://github.com/prexon-ai/prexon-subnet && cd prexon-subnet
uv sync --frozen --extra miner --extra datasets
uv run prexon-miner competitions
```

`competitions` lists each target model, its revision, whether it is active and its
share of emissions. A competition is named by its target model ID, for example
`RadixArk/Qwen4-35B-A3B-NVFP4`. Run `git pull` before training and before packaging, so
your copy of `competitions/` matches the validator's.

Training needs a CUDA machine with the competition's SGLang build and `specforge==0.2.0`.
They are not part of this repository's lock file; install them in your GPU environment.

## What a head may change

Start from the public reference's `config.json`. A head may change these fields, within
the competition's step cost table (`step_costs` in its settings), and nothing else:

| Field | Allowed |
| --- | --- |
| `block_size` and `dflash_config.block_size` (equal) | 2 to 16 |
| `num_hidden_layers` (and `max_window_layers`, equal to it) | 1 to 16 |
| `intermediate_size` | 3072 to 12288 |
| `num_attention_heads` / `num_key_value_heads` | 16 to 32 / 2 to 4, heads divisible by key-value heads |
| `dflash_config.target_layer_ids` | 1 to 10 target layers, increasing, below 40 |
| `layer_types` and `use_sliding_window` | all `sliding_attention` (true) or all `full_attention` (false) |

Its tensors must be the public head's, with the shapes its config gives them: one set of
layer tensors per layer, the MLP and attention projections sized by the width and heads,
and `fc.weight` as wide as the hidden size times the number of target layers read. The
dtypes stay the same. The serving engine reads the block size from the head's config.

A bigger or slower layout has a higher [step cost](scoring.md#step-cost), and a head's
score is its acceptance length divided by it, so a layout only pays when it buys more
accepted tokens than it costs.

A head whose weights are identical to an earlier submission or to the public reference
is rejected.

## 1. Train

Use a complete SpecForge recipe with `training.strategy: dflash` and a draft config that
declares `DFlash2DraftModel`. The wrapper pins the target revision, disables remote code,
runs the trainer and exports the head:

```bash
uv run prexon-miner train --competition RadixArk/Qwen4-35B-A3B-NVFP4 \
  --recipe /path/recipe.yaml --run-dir /path/run \
  --checkpoint /path/run/training/<saved-checkpoint> --output /path/head
```

`--checkpoint` must be the path the recipe actually saves to. The run directory gets a
`training-record.json` with the resolved recipe's hash; use it in your provenance.

## 2. Measure

Check your head against the current winner on a rented GPU before submitting:

```bash
uv run prexon-evaluate --competition RadixArk/Qwen4-35B-A3B-NVFP4 --head /path/head \
  --mode full --incumbent-head /path/winner-head
```

It reports both heads' acceptance length (tokens per verify step), your gain per prompt
over the winner and on each family of prompts, and whether it passes the validator's
rules: the 1% margin, and no family more than 2% slower. Add `--size light` for a cheaper screening run. See
[evaluation](evaluation.md) for setup, how to download the winner head and the other
modes.

## 3. Package

Copy [`examples/provenance.json`](examples/provenance.json) and replace every
placeholder: data sources, licenses, training settings and lineage. Then package:

```bash
uv run prexon-miner package --competition RadixArk/Qwen4-35B-A3B-NVFP4 \
  --checkpoint /path/head --provenance /path/provenance.json --output /path/head.tar.gz
```

A package may hold only the config, safetensors files and an optional shard index. Code
and pickle files are rejected.

## 4. Submit

```bash
uv run prexon-miner submit /path/head.tar.gz \
  --wallet-name miner --wallet-hotkey default
```

**Each hotkey gets one upload.** Once a hotkey has received an upload URL, it can never
get another, even if that upload fails. To submit again, register a new hotkey. Used
hotkeys are listed in
[`used-hotkeys.json`](https://s3.hippius.com/prexon-public/used-hotkeys.json).

`submit` does four things:

1. Checks the package: archive, file hashes, checkpoint, competition and size.
2. Signs an upload request with your hotkey. A package for an older revision of the
   competition is refused here.
3. Uploads the package to private storage through a short-lived URL from the API.
4. Commits `px1:<sha256>` of the package on chain.

`--upload-only` stops after step 3. If the upload fails, nothing is committed. If the
chain commit fails, the upload stays in storage, and running `submit` again is refused
because the hotkey's upload is used. Commit the same digest with the same hotkey
instead:

```bash
uv run python -c "from shared.chain import commit_artifact, wallet; commit_artifact('PACKAGE_SHA256', network='finney', netuid=137, signer=wallet('miner', 'default', '~/.bittensor/wallets'))"
```

`PACKAGE_SHA256` is the package's SHA-256 (`sha256sum head.tar.gz`).

| Option | Default |
| --- | --- |
| `--netuid` | 137 (mainnet); give your subnet's ID on testnet |
| `--network` | `finney` (mainnet); `test` for testnet |
| `--wallet-name`, `--wallet-hotkey` | `default` |
| `--wallet-path` | `~/.bittensor/wallets` |
| `--api-url` | `https://api.prexonai.com/v1` |

`package` and `submit` take every setting as a flag and read no `.env`; `train` needs
`HF_TOKEN` (in `.env` or the environment) to download the target. Miners need no storage
keys. Keep your clock synchronized: a signed request is valid for 60 seconds. See the
[upload API](api.md#upload-api) for error responses.

## After submitting

The validator finds your commitment once it is finalized, downloads your upload, checks
it on CPU and adds it to the queue. A GPU session starts once enough heads are ready, or once
the oldest has waited long enough; the dashboard shows when the next one opens. Heads that
arrive during a session wait for the next. That is when evaluation starts, not when it ends.

The [dashboard](https://dashboard.prexonai.com) lists every queued and evaluated head
with its hotkey, UID and submission time, then its result, tokens per step and step cost. Your checkpoint
and detailed measurements stay private unless your head wins, when the package is
published.
