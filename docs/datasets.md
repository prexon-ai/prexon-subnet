# Datasets

Benchmark prompts come from public datasets, prepared once into a prompt bank for each
competition. Every GPU session draws fresh prompts from it, and every head and reference
in the session gets exactly the same ones.

## Sources

| Source | Prompt used | Ignored |
| --- | --- | --- |
| [WildChat](https://huggingface.co/datasets/allenai/WildChat-4.8M) | The conversation up to its last user turn | The final assistant answer |
| [OpenCodeInstruct](https://huggingface.co/datasets/nvidia/OpenCodeInstruct) | `input` | Stored code, tests and judgments |
| [OpenMathReasoning](https://huggingface.co/datasets/nvidia/OpenMathReasoning) | `problem`, once per problem | Solutions and answers |

Dataset answers are never used: every head and reference generates live with the target.
These datasets are public training material, so a miner may have trained on some of the
prompts. Exact duplicates are removed; near-duplicates may remain.

## Mix

A session's prompts follow these percentages by category and length (set in
`competitions/shared.json`):

| % of prompts | short | medium | long | total |
| --- | --- | --- | --- | --- |
| chat | 10 | 10 | 30 | 50 |
| code | 10 | 20 | | 30 |
| math | 20 | | | 20 |
| total | 40 | 30 | 30 | 100 |

Long prompts are all chat, because code questions are almost never long and maths
problems rarely pass 512 tokens. Lengths count the chat template's tokens:

| Length | Input tokens |
| --- | --- |
| short | 1–512 |
| medium | 513–2048 |
| long | 2049–6144 |

Prompts outside these ranges are skipped, not cut. A mix that asks for a shelf the bank
doesn't have, or one too small, fails instead of quietly changing the shares.

## Prepare a prompt bank

This runs on CPU and downloads the datasets and the target's tokenizer, not its weights:

```bash
uv sync --frozen --extra datasets
uv run prexon-evaluate prepare-datasets --competition RadixArk/Qwen4-35B-A3B-NVFP4
```

It applies the target's chat template with the competition's `chat_template_kwargs` (for
Qwen4, `{"reasoning_effort": "xhigh"}`) and remote code disabled. The first run takes a
lot of CPU time, bandwidth and disk. The result is the same for any number of `--workers`.

It prints a manifest SHA-256 and writes the bank to `runtime/datasets/<manifest>/`. Put
the SHA-256 in the competition's `datasets.manifest`. Never change a finished bank: new
sources, lengths or rendering mean a new bank, and a new qualification. `DATASET_CACHE`
in `evaluation/config.py` sets where banks live.

Each workload needs at least `min_unique_prompts` (64) requests. A workload never
repeats a prompt; the 3 rounds of a session reuse the same prompts, so differences
between rounds measure run-to-run noise.

## How a session's prompts are chosen

1. When a session starts, the validator freezes which submissions are in it.
2. It records the latest finalized block as the cutoff, then waits until the next block
   is finalized.
3. That block's hash, the subnet and the competition's profile form the seed.
4. Prompts are drawn without replacement from the bank with that seed, and saved as the
   session's plan before any GPU is rented.

Nobody can know the prompts before the submissions are frozen, and anyone can recompute
the seed from the chain. Only the selected prompts' token IDs go to the GPU.

`prexon-evaluate` uses `--seed` (default `42`) instead of a chain block. The dashboard
shows aggregate measurements, never the prompts.
