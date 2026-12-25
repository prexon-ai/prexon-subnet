# Validator guide

`prexon-validator` has two modes:

- **Light** (the default): for every validator. It needs no GPU and no storage keys. It
  re-scores the evaluations the owner's validator publishes and sets weights from them.
- **Full** (`--full`): only the subnet owner's validator runs it. It finds submissions,
  rents GPUs, measures heads, chooses winners and publishes the results.

## Light validator

You need a hotkey registered on subnet 137 with a validator permit. Fill in the
Validator section of `.env`; no other keys are needed:

```bash
git clone https://github.com/prexon-ai/prexon-subnet && cd prexon-subnet
cp .env.example .env   # PREXON_NETWORK=finney, PREXON_NETUID=137, wallet names and path
```

**With Docker** (no Python setup):

```bash
export VALIDATOR_CONTAINER_USER="$(id -u):$(id -g)"
docker compose --env-file .env -f docker/compose.validator.yaml up --build -d
docker compose --env-file .env -f docker/compose.validator.yaml logs -f
```

The container reads your wallet folder read-only, so the hotkey must be unencrypted (the
default). It runs as your user because wallet files are readable by their owner only.

**With pm2:**

```bash
uv sync --frozen --extra validator
pm2 start .venv/bin/prexon-validator --name prexon-validator --interpreter none
pm2 save
```

**Updating:** after each `git pull`, rebuild (`up --build -d`) or restart pm2. Your
competitions and scoring code must match the owner's release, or the results won't
re-score.

### What it does

Every 25 minutes it downloads the decided evaluations for each active competition from
`ledger/<model ID>/` in the public bucket, re-scores each one with the same code, replays
the winners in order, and sets weights for the current owners of the winners' UIDs.

It sets no weights, and logs `light_weights_retry` with the reason, when a record does
not re-score to its published result, was measured against the wrong incumbent, or used
a prompt seed from a block this chain doesn't have. Until the owner's validator publishes
its first results, the log shows `light_weights_retry` with `HTTP Error 403`.

A light validator checks that each decision follows from its measurements. The
measurements themselves come from the owner's GPU runs; anyone can re-measure a published
winner with [`prexon-evaluate`](evaluation.md).

## The owner's validator

The owner's validator is an always-on CPU process. It finds chain commitments, checks
packages, rents GPUs on Vast.ai (or Lium), decides winners, publishes results to public
storage and sets weights. The [upload API](api.md#upload-api) runs on the same machine.

### Configure

```bash
uv sync --frozen --extra validator --extra api --extra datasets
cp .env.example .env
```

`.env` holds the secrets and a few per-machine settings, in two sections:

- **Validator:** network, netuid, wallet, the Hippius S3 key, and when sessions start
  (`PREXON_SESSION_QUEUE_DEPTH`, `PREXON_SESSION_WAIT_SECONDS`).
- **Evaluation:** the API key of Lium, Vast.ai or both (Lium also needs its template),
  Hugging Face token and SSH key, for GPU rentals. `GPU_PROVIDER` chooses where the
  validator rents: `lium` (the default) or `vast`, one at a time. Vast.ai has no rental time limit: only the
  validator deletes its instances, so keep it running while a session is open. On Vast.ai the validator takes the host with the highest
  GPU power limit, the cheapest among those, and skips hosts whose speed score shows a fault.
  A Vast.ai machine that fails during a session or is too slow for a head is banned: the
  validator never rents it again (`banned_machines` in the state database).

Every other setting is a commented value in `validator/config.py` (validator and upload
API) or `evaluation/config.py` (rentals). `uv run pytest tests/validator/test_config.py`
checks them. Active competitions need `PREXON_NETUID` and the three Hippius buckets (see
[Docker](docker.md#storage-and-public-routing)).

### Competitions

Competitions are files in `competitions/`, shared with miners and the evaluator:

- `shared.json`: what every competition shares: methods, engine and worker image, Lium
  template, workloads, policy and the dataset mix.
- One file per competition, named after its target: `model_id`, `revision`, `active`,
  `allocation`, `hardware`, `tensor_parallel_size` and `public_reference`, with optional
  `qualification_artifact` and `step_costs` (the [step cost](scoring.md#step-cost) table).
  It may override any shared setting (Qwen4 sets `datasets.chat_template_kwargs`).
  See [`examples/competition.json`](examples/competition.json).

Rules:

- Allocations of active competitions add up to at most 100 (the config tests check this);
  the rest is burned.
- Never delete a file: retire a model with `"active": false`. A new revision edits the
  same file.
- Changing `shared.json` changes every competition's benchmark, so each one needs a new
  qualification record. Heads already waiting keep the benchmark they were submitted under;
  to evaluate them on the new one, stop the validator between sessions and run
  `uv run prexon-validator --move-waiting` before starting it again.
- Restart the validator after an edit, then commit and push so miners can pull it.
- Models that need extra serving options use `tokenizer_subfolder`, `server_args` and
  `draft_server_args`. None of them may enable remote code.

Every competition needs a public reference: package the published head with `prexon-miner package`, store
it with `prexon-validator --publish-reference PACKAGE`, and set `"public_reference":
{"artifact": "<printed SHA-256>", "method": "dflash2"}`. Prompts are drawn as in
[datasets](datasets.md); the Hugging Face token needs The Stack's and
Infinity-Instruct's terms accepted.

### Qualify a competition

A competition rents no GPUs until it has a qualification record. First test the exact
model, engine and worker image on the competition's hardware, and review that the engine
keeps the target's tokens. Then:

```bash
uv run prexon-validator --qualification-profile RadixArk/Qwen4-35B-A3B-NVFP4
uv run prexon-miner inspect --checkpoint /path/verified-head --output schema.json
```

The first prints the competition's qualification ID; the second writes a head's layout to
`schema.json`.
Write the record:

```json
{
  "schema_version": 1,
  "profile_id": "QUALIFICATION_ID",
  "engine_version": "QUALIFIED_ENGINE_VERSION",
  "method": "dflash2",
  "sampling": "greedy",
  "approved_by": "operator",
  "evidence_description": "Where the pilot evidence and review are kept",
  "target_preserving_verification_reviewed": true,
  "checkpoint_schemas": [{ "...": "contents of schema.json" }]
}
```

`checkpoint_schemas` lists every head layout miners may submit; it can't be empty. The
`inspect` output includes the head's config: in a competition with a step cost table
(`step_costs`), heads may also change the layout fields the table prices from that base
(see [miner](miner.md#what-a-head-may-change)).
Publish the record, put the printed digest in the competition's `qualification_artifact`,
and set `"active": true`:

```bash
uv run prexon-validator --publish-qualification qualification.json
uv run prexon-validator --check-config
```

### Run

```bash
pm2 start .venv/bin/prexon-validator --name prexon-validator --interpreter none \
  --kill-timeout 120000 -- --full
pm2 save
pm2 logs prexon-validator
```

`--kill-timeout 120000` gives the validator two minutes to end its GPU rentals when pm2
stops it. Run `pm2 startup` once so it restarts after a reboot. Start the upload API with
[Docker](docker.md#start-the-upload-api). `--full --once` runs a single cycle, which is
handy for checks.

Keep `runtime/validator.sqlite3` on local disk. One validator process can own a state
file at a time. Try changes on testnet (`PREXON_NETWORK=test`) first: there is no local
chain.

### Sessions

Each competition has one queue and one GPU session at a time. A session starts when
`PREXON_SESSION_QUEUE_DEPTH` heads are ready (default 10; 1 starts one as soon as a head is
ready), or `PREXON_SESSION_WAIT_SECONDS` after the oldest ready commitment (default 21600, 6
hours). Both are set in `.env`, and the model history publishes them for the dashboard. Each
session measures the score to beat again on its own prompts, so a lower depth means quicker
verdicts and more GPU time per head. Different competitions can run at the same time.

A session evaluates every head that was ready when it started, with no limit on how many,
oldest first, one after another on one GPU; heads that arrive meanwhile wait for the next
session. Each verdict is published as soon as its evaluation ends. The session ends, and
its pod is deleted, once its heads are done, after 24 hours, or once its rental has cost
$100 (`SESSION_SECONDS`, `SESSION_MAX_COST`); it starts an evaluation only while a whole
`max_job_seconds` is left. Heads it did not reach, or whose evaluation it cut short, go
first in the next session. Lium also ends the rental after 24 hours;
Vast.ai does not.

A session's first evaluation measures two heads, first the current winner (or the public
reference before the first win), then the new one: about 35 minutes on a healthy RTX PRO 6000,
and at most `max_job_seconds` (2 h 20 min). Later evaluations reuse that reference
measurement and measure only the new head, about 15 minutes. Each head has an hour (`HEAD_SECONDS`), counted from the
end of the one before; the first one's starts once the pod has downloaded everything and
reports it, so slow storage only runs into the job's deadline. A head still running then means the GPU is too slow: the validator
counts a failed attempt, ends the session and deletes the pod; the next session rents
another machine (never that one again on Vast.ai) and retries the head first.

- An evaluation that ends without a verdict, or runs out of time, is a failed attempt and
  ends the session.
  After 3, the submission is set aside as `stalled`. That is not a loss; it just stops
  blocking the queue. Jobs cut short by a session ending, a pod failure or a shutdown
  don't count. After fixing the cause, stop the validator and run
  `uv run prexon-validator --requeue-stalled`.
- A job that ends without a verdict sends the last MiB of each of its logs (target
  download, engines, launcher) to private storage as `jobs/<job id>/logs.tar.gz`, since the
  pod and its files are deleted.
- After a session without any verdict, the next rental waits 5 minutes, doubling after
  each further one up to an hour. Refused rentals cost nothing.

### Backups and recovery

The validator copies its database to `state/validator.sqlite3` in the private bucket
after every decision or new rental, and at least hourly. Started without a database, it
restores that copy first, so winners, the queue and open rentals survive a lost machine.
If the private bucket can't be reached, it refuses to start rather than begin empty.
Anything newer than the copy is rediscovered from the chain.

The validator reads finalized reveal commitments from the chain. After long downtime it
needs an archive node: reveals pruned from a normal node can't be recovered.

### What it publishes

- **Winners:** each winner's exact evaluated package, under `winners/`.
- **Ledger:** every decided evaluation, losses included, under `ledger/`, for light
  validators.
- **Dashboard:** the snapshot, the model index and each model's history (with its step
  cost table) under `dashboard/`; the website reads the index and the histories.
- **Prompts:** where each session's prompts came from, and its seed, under `prompts/`.

Promotion, publishing and setting weights are separate steps that retry without
duplicating awards. Pending and losing checkpoints stay private. See
[published data](api.md) for the files.
