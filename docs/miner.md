# Miner workflow

Install `uv sync --frozen --extra miner`. Training and GPU benchmarking additionally
need a compatible CUDA environment with the selected SGLang build and
`specforge==0.2.0`. Keep training/inference libraries in the GPU environment; they
are deliberately absent from the CPU role dependency lock. Check official recipes
for the chosen model and hardware rather than assuming every target is supported.

Configure miners with command arguments. The default API base is
`https://prexonai.com/api/v1`; submission authorization goes to
`https://prexonai.com/api/v1/uploads`. Miners use their Bittensor wallet and do not need
storage credentials or the validator's private benchmark profile.

| Option | Purpose / default |
| --- | --- |
| `--api-url` | Full versioned API base; default `https://prexonai.com/api/v1` |
| `--network` | `finney` or `test`; default `finney` |
| `--netuid` | The Prexon subnet ID; required to submit |
| `--wallet-name`, `--wallet-hotkey` | Both default to `default` |
| `--wallet-path` | Default `~/.bittensor/wallets` |

Common connection/wallet options work before or after the subcommand. Miner
commands take every setting as a flag and read no `.env` (`prexon-evaluate` uses the
Evaluation section, see [evaluation](evaluation.md)).

A competition is named by its target model, and the `competitions/` folder in the
repository holds them all (`shared.json` plus one file per competition); `git pull` before
training or packaging so yours matches the validator's.
`uv run prexon-miner competitions` shows each model, its revision, whether it is active
and its share of emissions. `train` and `package` take `--competition MODEL_ID` and read
the revision, methods and size limit from the file. An inactive competition can be trained
and packaged ahead of time; uploads open when it is active. Supply your real `NETUID`.

Adapt a complete upstream SpecForge YAML recipe with `training.strategy: dflash`
and a draft config declaring `DFlash2DraftModel`. Include dataset identities,
licenses, revisions, training settings, lineage, and reproducible deployment notes.
The wrapper resolves the exact target revision, disables remote code, records the
resolved recipe, invokes the public trainer, and exports a Hugging Face checkpoint:

```bash
uv run prexon-miner train --competition Qwen/Qwen3-8B --recipe /path/recipe.yaml \
  --run-dir /path/run --checkpoint /path/run/training/your-saved-checkpoint \
  --output /path/exported-head
```

The saved checkpoint path must match the upstream recipe's actual output naming.
Training errors stop export. Inspect `training-record.json` in the run directory
and use the resolved recipe hash in your provenance record.

Use the standalone evaluator for either miner benchmarking or subnet development:

```bash
uv run prexon-evaluate --competition RadixArk/Qwen4-35B-A3B-NVFP4 --head /path/exported-head
uv run prexon-evaluate --competition RadixArk/Qwen4-35B-A3B-NVFP4 --head /path/exported-head \
  --mode full --public-head /path/public-reference
uv run prexon-evaluate --competition RadixArk/Qwen4-35B-A3B-NVFP4 --head /path/exported-head \
  --mode compare --incumbent-head /path/winner-head
```

Compare mode measures only your head against the current winner head, at about half the
GPU time of full mode. Add `--size light` for a quicker, noisier screening run, or
`--size smoke` to check that a head loads and serves. See [standalone evaluation](evaluation.md) for how to get the
winner head, the options, head/full/compare modes,
Lium or existing-pod backends, reports and cleanup. The implementation is in the
root `evaluation/` package and is imported by the validator. Miner commands retain
training/export, inspection, packaging and chain submission.

Prepare provenance using `docs/examples/provenance.json` as a field template. Replace
all placeholders. Packaging permits only the DFlash2 config and safetensors files
(plus an optional shard index); executable code and pickle formats are rejected.

```bash
uv run prexon-miner package --competition Qwen/Qwen3-8B --checkpoint /path/exported-head \
  --provenance /path/provenance.json --output /path/head.tar.gz
uv run prexon-miner submit /path/head.tar.gz --netuid "$NETUID" \
  --wallet-name miner --wallet-hotkey default --upload-only
uv run prexon-miner submit /path/head.tar.gz --netuid "$NETUID" \
  --wallet-name miner --wallet-hotkey default
```

The submit command performs this sequence:

1. Copy the package to private temporary storage and validate its archive, file
   hashes, checkpoint, target/method and configured size limit.
2. Sign an authorization request binding your hotkey, network/netuid, the
   competition (its model ID) and revision, exact compressed digest/size, timestamp and
   fresh nonce. A package for an older revision is refused here, before any upload.
3. Request a short-lived PUT capability from the API base plus `/uploads`, then
   stream the frozen bytes directly to private Hippius staging with
   the required `application/gzip`, exact `Content-Length` and signed
   `x-amz-meta-prexon-competition-id` headers.
4. After PUT succeeds, reveal `px1:<sha256>` on Bittensor with the configured wallet.

`--upload-only` still uses your wallet to sign upload authorization, but sends no
chain transaction. A failed or redirected PUT prevents commitment; the CLI does
not retry a failed chain transaction automatically. The uploaded package remains
available after a chain failure. Preserve the original package/digest for a later
retry; submitting again requests a fresh capability and consumes another grant.
Training can overwrite its source path after freezing without changing uploaded or
committed bytes. Capability URLs and authorization signatures stay private.
The package already records the model, revision and competition, so `submit` works
without a model profile. If a profile is supplied, its target and byte limits are
checked as well; the validator always applies its authoritative admission policy.

Remote API URLs must use HTTPS. Explicit `http://localhost`, loopback IPv4 or
loopback IPv6 URLs support local development; granted storage URLs still require
HTTPS. Upload authorization defaults to a 900-second PUT URL, a request no older
than 60 seconds, and four grants per hotkey per rolling hour. Keep clocks
synchronized. **Each hotkey gets one upload:** once the API grants a hotkey an upload URL, that
hotkey can never get another, even if the upload then fails. Register a new hotkey to
submit again. Used hotkeys are listed publicly in
`used-hotkeys.json` in the public bucket
(`https://s3.hippius.com/prexon-public/used-hotkeys.json`). The API also requires a fresh validator policy, current subnet
registration, an accepted competition, and a package within its target/global
limits. See [upload API settings and responses](api.md#upload-api) for retryable
failures.

For local development, pass `--api-url http://127.0.0.1:8080/api/v1`. The URL is the
versioned base; the client adds only `/uploads`, including when the base ends in `/`.

Uploading alone does not add a head to the ready queue. After discovering your finalized commitment,
the validator reads only your hotkey-scoped staging key, verifies/freezes the bytes,
and completes CPU qualification and similarity checks. Default target sessions
become due at **at least 10 ready candidates** or **six hours after the oldest
unevaluated ready commitment**; that age survives retries. This is a scheduling
trigger, not a completion-time promise.

Your checkpoint and detailed measurements remain private unless your head is
crowned and published. The public dashboard lists every queued and evaluated
submission with its hotkey, UID and submission time, and shows the result and
measured speedup once it has been evaluated, so you can follow your own head.
Loss reasons are not published. The chain itself still exposes commitment
information.

The competition rewards measured improvements, not package metadata changes.
Repackaging identical config/weights does not create another eligible claim.
