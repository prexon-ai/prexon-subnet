# Architecture

## Components

| Component | Runs on | Does |
| --- | --- | --- |
| `miner/` | Miner's machines | Train, package and submit heads |
| `evaluation/` | Anyone's machine, plus rented GPUs | Measure heads; shared by miners and the validator |
| `validator/` | Owner: CPU server. Others: any CPU machine | Full mode decides winners; light mode re-scores them and sets weights |
| `api/` | Owner's server | Signs upload URLs for miners |
| `shared/` | Everywhere | Competition files, package checks, storage and chain helpers |
| Worker image | Rented Lium or Vast.ai GPUs | SGLang plus Prexon's evaluation code |

## Submission flow

```text
miner ──signed request──▶ upload API ──upload URL──▶ miner ──PUT──▶ uploads bucket
miner ──px1:<sha256>──▶ chain
validator ◀── finalized commitments ── chain
validator ──reads the hotkey's upload, checks it on CPU──▶ queue
validator ──rents a GPU, sends scoped job URLs──▶ worker ──results──▶ validator
validator ──winners, ledger, dashboard──▶ public bucket
validator ──weights──▶ chain ◀──weights── light validators (re-scored from the ledger)
```

1. The miner signs an upload request. The API checks the subnet, registration,
   competition, size, freshness and its one-upload rule, then returns a short-lived URL.
2. The miner uploads, then commits the package hash on chain.
3. The validator finds the finalized commitment, downloads that hotkey's upload, checks
   its hashes and head layout, and copies it to its own private storage. Only checked
   heads join the queue.
4. A session freezes its submissions and prompts, rents matching GPUs and evaluates
   heads in chain order.
5. The validator checks the worker's evidence, promotes winners, publishes their
   packages and results, and sets weights.

## Storage

| Store | Holds | Who can access |
| --- | --- | --- |
| Uploads bucket (private) | Miners' unchecked uploads, one key per hotkey | Write: API-issued URLs. Read: validator |
| Private bucket | Checked packages, qualification records, jobs, results, state backups | Validator; workers get scoped URLs |
| Public bucket | Winning packages, the ledger, session prompt origins, used hotkeys and the dashboard's data | Anyone |
| Validator database (SQLite) | Submissions, sessions, jobs, awards | The validator process |
| API database (SQLite) | Upload nonces and quotas | The API |

## Trust boundaries

- **Workers** get scoped URLs for one job: no wallet, no rental credentials, no database.
- **The API** shares the S3 key and settings with the validator, but mounts only its
  settings file, the upload policy (read-only) and its own database.
- **Uploads** are bound to the hotkey that requested them: a digest committed by another
  hotkey can't claim them. The competition in the signed upload must match the package.
- **Public data** is read from the public bucket, never from the validator's machine.
- **Private:** losing checkpoints, and rejected submissions with their reasons. Every
  decided evaluation's measurements and verdict are public in the ledger.

## Reliability

- One process lock per state file; one GPU session per competition at a time.
- Rental requests and cleanup status are saved before money is spent, so a restart
  resumes or cleans up instead of renting twice.
- Promotion, publishing and setting weights are separate steps that can retry without
  duplicating awards or changing their order.
- The database is backed up to the private bucket and restored automatically (see the
  [validator guide](validator.md#backups-and-recovery)).
- `prexon-evaluate` runs keep their own journal and have no effect on the subnet.
