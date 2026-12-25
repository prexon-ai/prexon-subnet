# Published data and the upload API

The validator publishes its results as files in public storage; the website and anyone
else read them there. The only service is a small API that gives miners upload URLs.

## Published files

All files are under `https://s3.hippius.com/prexon-public/`:

| File | Contents |
| --- | --- |
| `dashboard/snapshot.json` | Competitions, current winners and their shares, emissions, winners' reports, released packages |
| `dashboard/index.json` | Every model the subnet has run, active first, with a summary |
| `dashboard/models/{id}.json` | One model's queue and every evaluated submission (`{id}` is the model's `id` in `index.json`) |
| `winners/{sha256}.tar.gz` | Winning packages |
| `ledger/{model_id}/index.json` | One model's decided evaluations, in decision order |
| `ledger/{model_id}/{job_id}.json` | One decided evaluation: the job, every measurement and the decision |
| `prompts/{sha256}.json` | Where a session's prompts came from (not their text) and its seed, from its first verdict (see [Datasets](datasets.md#after-a-sessions-first-verdict)) |
| `used-hotkeys.json` | Hotkeys that have used their one upload |

A file is uploaded when its contents change. `snapshot.json` and `index.json` also carry
`updated_at` (Unix seconds) and `finalized_block`, and are refreshed at least every five
minutes. They are written together, with the same `updated_at` and `finalized_block`, after any
model files that changed. A copy older than 15 minutes means the validator has stopped.

A `competition_id` is the target model ID, for example `RadixArk/Qwen4-35B-A3B-NVFP4`.
It stays the same when the benchmark changes; evaluations also record the `revision`
they measured.

**Model history** (`models/{id}.json`) has the `queue`, with the head being evaluated
first, and the `submissions`, newest first. An active model's history also says when the
next session opens: once `session_queue_depth` heads are queued, or once the oldest has
waited `session_wait_seconds`. Each submission has its miner (hotkey and
UID), submission time, `crowned`, `speedup` (its score: acceptance length, the output
tokens per verify step, divided by its step cost), `step_cost` (when the competition prices
layouts), `previous_best` (the reference's score it had to beat: the winner's, or the
public reference's before the first win), its current `share` of emissions, a
`checkpoint_url` if it won, the `seed_block` whose hash chose its session's prompts, and a
`prompts_url` from that session's first verdict (its heads are fixed when it starts, so
the prompts can be shown while it runs), and a `report` of the numbers its verdict was
decided on: the `reason`, the `lower_gain` per prompt against the `margin` at its
`confidence`, the `family_tolerance`, and per family its `prompts`, `score`,
`reference_score` and `gain` per prompt (no families before they were checked; no report
for verdicts from before confidence bounds). A retired model keeps its history but has no
queue and earns nothing. The history also carries the competition's `step_costs` table
(see [step cost](scoring.md#step-cost)).

**Private:** checkpoints of pending and losing heads, rejected submissions and similarity
evidence. Winners' downloads stay available after they leave the reward
split.

## Upload API

Base URL: **`https://api.prexonai.com/v1`**. Its one endpoint, `POST /uploads`, checks a
miner's signed request and returns a short-lived URL to upload one package to private
storage. Interactive docs are at `https://api.prexonai.com/docs`; `GET https://api.prexonai.com/health`
checks that it is up.

`prexon-miner submit` does all of this for you. The details below are for other clients.

### Request

`POST /uploads` takes JSON signed by the miner's hotkey:

| Field | Value |
| --- | --- |
| `hotkey` | Registered SS58 address |
| `network`, `netuid` | `finney`, 137 |
| `competition_id` | The competition's model ID |
| `revision` | The target revision the package was built for (the competition's current one) |
| `artifact`, `size` | The package's SHA-256 and byte size |
| `timestamp` | Unix seconds; must be within 60 seconds |
| `nonce` | 16 random bytes as 32 lowercase hex characters |
| `signature` | 64-byte signature as 128 hex characters (`0x` optional) |

The signed bytes are `b"prexon-upload-v1\n"` followed by the JSON of every other field,
with sorted keys and separators `(',', ':')`.

The response has `url`, `headers`, `expires_at` and `artifact`. Upload the exact bytes
with `PUT url`, sending every returned header (`Content-Length`,
`Content-Type: application/gzip` and `x-amz-meta-prexon-competition-id`). Commit the
digest on chain only after the upload succeeds. An upload alone doesn't queue anything:
the validator reads it after finding the chain commitment.

### Limits

- **One upload per hotkey, ever.** A second request from the same hotkey is refused,
  even if the first upload failed.
- Packages up to 4 GiB of checkpoint, or the competition's lower limit.
- Upload URLs expire after 15 minutes.
- At most 4 requests per hotkey per hour.

| Status | Meaning |
| --- | --- |
| 400 | Malformed request |
| 401 | Bad signature, or timestamp too old or in the future |
| 403 | Wrong subnet, unregistered hotkey, closed competition, a package for another revision, or the hotkey's upload is used |
| 409 | Nonce already used |
| 413 | Package too large |
| 429 | Hourly limit reached; see `Retry-After` |
| 503 | Uploads closed, or a temporary server problem |

### Running the API

The subnet owner runs it next to the full validator, sharing `.env` and
`validator/config.py`; see [Docker](docker.md#start-the-upload-api). Uploads open when
`UPLOADS_ENABLED = True`. The validator writes an upload policy (registered hotkeys,
open competitions, size limits) that the API reads on every request, and the API refuses
uploads if the policy is more than 5 minutes old. Its other settings are in the
`Upload API` section of `validator/config.py`.
