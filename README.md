<h1><img src="docs/assets/logo.svg" alt="Prexon logo" width="40" align="top"> Prexon AI</h1>

Faster LLM inference through speculative decoding, on Bittensor subnet 137

Large models write one token at a time. Speculative decoding speeds them up: a small
**draft head** guesses the next few tokens, and the large **target model** checks all
of them in one step. With greedy decoding the target keeps only the tokens it would have
chosen itself, so the output is the same, just faster.

On Prexon, **miners** train draft heads for a target model. The subnet owner's validator
rents GPUs and measures how many of each head's guesses the target accepts on real
prompts, and every validator rewards the heads that beat the current best.

## 🏁 Current competition

| Target model | Method | Hardware | Emissions |
| --- | --- | --- | --- |
| [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | DFlash2 | 1× RTX PRO 6000 Blackwell (any edition) | 30% |

The head to beat starts as the public
[RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
reference. Each competition is a file in [`competitions/`](competitions/), and
`uv run prexon-miner competitions` lists them.

## ⚙️ How it works

1. **Submit.** A miner uploads a packaged head to private storage and commits its hash
   on chain. Each hotkey can upload once.
2. **Check.** The validator verifies the package on CPU and queues it.
3. **Measure.** A GPU session starts once enough heads are ready, or once the oldest has
   waited long enough; the dashboard shows when. Each new head and the current winner (the public reference until
   the first win) serve the same 2,000 prompts, drawn fresh each session from real chats,
   instructions, documents, code, maths and agent traces, and the validator counts how
   many verify steps the target needs for each prompt.
4. **Win.** A head's steps are priced by its layout's [step cost](docs/scoring.md#step-cost).
   It wins if it serves each prompt more than 1% faster than the current winner, with 95%
   confidence, and is no more than 2% slower on any family of prompts.
5. **Earn.** Each competition has a share of the subnet's emissions (Qwen4: 30%). Its
   three latest winners get 50%, 35% and 15% of that share, newest first. A place with no
   winner is burned, and so is whatever no competition claims.

Winning heads are published. Every result is on the [dashboard](https://dashboard.prexonai.com).

## ⛏️ Mining

You need Python 3.12+, [uv](https://docs.astral.sh/uv/), a registered hotkey, and a CUDA
machine for training.

```bash
git clone https://github.com/prexon-ai/prexon-subnet && cd prexon-subnet
uv sync --frozen --extra miner --extra datasets
```

1. **Train** a DFlash2 head with a [SpecForge](https://github.com/sgl-project/SpecForge)
   recipe. It downloads the target with `HF_TOKEN` from `.env` or the environment:

   ```bash
   uv run prexon-miner train --competition RadixArk/Qwen4-35B-A3B-NVFP4 \
     --recipe recipe.yaml --run-dir run --checkpoint run/training/<checkpoint> --output head
   ```

2. **Measure** it against the current winner on a rented GPU. This needs the Evaluation
   section of `.env`.

   ```bash
   uv run prexon-evaluate --competition RadixArk/Qwen4-35B-A3B-NVFP4 --head head \
     --mode full --incumbent-head winner-head
   ```

3. **Package and submit:**

   ```bash
   uv run prexon-miner package --competition RadixArk/Qwen4-35B-A3B-NVFP4 \
     --checkpoint head --provenance provenance.json --output head.tar.gz
   uv run prexon-miner submit head.tar.gz --wallet-name miner --wallet-hotkey default
   ```

Each hotkey gets **one upload**, so submit only a head you have measured. The
[miner guide](docs/miner.md) covers every step in detail.

## 🛡️ Validating

Validators run in **light mode**. You don't need a GPU or storage keys: the validator
downloads the evaluations the subnet owner's validator publishes, re-scores them with the
same code, and sets weights from the result. You need a hotkey with a validator permit.

```bash
git clone https://github.com/prexon-ai/prexon-subnet && cd prexon-subnet
cp .env.example .env   # set PREXON_NETUID=137 and your wallet names
export VALIDATOR_CONTAINER_USER="$(id -u):$(id -g)"
docker compose --env-file .env -f docker/compose.validator.yaml up --build -d
```

After each `git pull`, run the last line again: your code must match the owner's
release. To run with pm2 instead of Docker, see the [validator guide](docs/validator.md).

## 📚 Documentation

| Guide | What it covers |
| --- | --- |
| [Miner](docs/miner.md) | Training, packaging and submitting a head |
| [Evaluation](docs/evaluation.md) | Measuring a head on a rented GPU with `prexon-evaluate` |
| [Validator](docs/validator.md) | Light validators, and running the owner's validator |
| [Scoring](docs/scoring.md) | How heads are measured, how winners are chosen, how emissions are split |
| [Datasets](docs/datasets.md) | Where the benchmark prompts come from |
| [Published data and API](docs/api.md) | Public dashboard files and the upload API |
| [Architecture](docs/architecture.md) | Components, storage and trust boundaries |
| [Docker](docs/docker.md) | Light validator, upload API and GPU worker images |
| [Testing](docs/testing.md) | Development checks and qualifying a new target |

## License

[MIT](LICENSE)
