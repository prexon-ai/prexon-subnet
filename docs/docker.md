# Docker

Docker runs three things: light validators, the owner's upload API, and the worker image
that rented GPUs run. The owner's full validator runs on the host under pm2 (see the
[validator guide](validator.md#run)).

## Run a light validator

```bash
cp .env.example .env   # PREXON_NETWORK, PREXON_NETUID and the wallet names
export VALIDATOR_CONTAINER_USER="$(id -u):$(id -g)"
docker compose --env-file .env -f docker/compose.validator.yaml up --build -d
docker compose --env-file .env -f docker/compose.validator.yaml logs -f
```

The container gets only the network, netuid and wallet names, plus your wallet folder
(`PREXON_WALLET_PATH`) mounted read-only. The hotkey must be unencrypted, as it is by
default. The image contains the checkout's code and competitions, so run the `up` line
again after each `git pull`. See [light validator](validator.md#light-validator).

## Start the upload API

From the checkout, as the user that runs the validator:

```bash
mkdir -p runtime/intake-policy runtime/api
export API_CONTAINER_USER="$(id -u):$(id -g)"
docker compose --env-file .env -f docker/compose.yaml up --build -d
```

The API runs as the validator's user because the validator writes the upload policy
readable by its owner and group only. Create both folders first: Compose refuses to
start without them rather than creating root-owned ones. After editing
`validator/config.py`, run `docker compose --env-file .env -f docker/compose.yaml restart api`.

| Host path | In the container |
| --- | --- |
| `validator/config.py` | `/app/validator/config.py`, read-only |
| `runtime/intake-policy/` | `/app/runtime/intake-policy`, read-only |
| `runtime/api/` | `/app/runtime/api`, writable (nonces and quotas) |

The container receives only the two S3 keys from `.env`. It never sees the validator's
database, wallet or SSH keys. Mount the policy as a folder, not a file: the validator
replaces the file, and a file mount would keep showing the old one.

The API listens on `127.0.0.1:8080`. Serve it over HTTPS at `https://api.prexonai.com/`,
forwarding paths unchanged.

## Storage and public routing

Create three separate buckets on [Hippius](https://console.hippius.com):

| Bucket | Access | Holds |
| --- | --- | --- |
| `prexon-uploads` | Private | Miners' unchecked uploads |
| `prexon-private` | Private | Checked packages, qualification records, jobs, results, backups |
| `prexon-public` | Public read | Winners, the ledger, session prompt origins, used hotkeys and the dashboard's data |

Their names are set in `validator/config.py`. One S3 key in `.env` must cover all three:

```dotenv
S3_ACCESS_KEY_ID=your-access-key
S3_SECRET_ACCESS_KEY=your-secret-key
```

Give the public bucket an anonymous read-only `s3:GetObject` policy. New Hippius buckets
block public policies until Block Public Access is turned off for that bucket. Never
make either private bucket public. See
[Hippius access controls](https://docs.hippius.com/storage/s3/advanced).

The website reads the dashboard from `PREXON_DATA_URL=https://s3.hippius.com/prexon-public/dashboard`.

## GPU worker image

The worker image is the qualified SGLang image plus Prexon's evaluation code. Rented GPUs
(Lium or Vast.ai) run it, and `competitions/shared.json` pins it by digest.

**Full build**, for a new SGLang version:

```bash
docker build -f docker/Dockerfile.worker \
  --build-arg ENGINE_IMAGE=lmsysorg/sglang:VERSION@sha256:DIGEST \
  -t prexon-worker:VERSION-layers .
docker/flatten-image.sh prexon-worker:VERSION-layers prexonai/prexon-worker:VERSION
docker push prexonai/prexon-worker:VERSION   # re-run if cut off; finished layers are skipped
```

`flatten-image.sh` repacks the image into layers of about 700 MB. It needs about 16 GB free
in `TMPDIR`. Two limits make this necessary:

- Lium squashes any image with 30 or more layers into one before starting it, which
  needs twice the image's size free on disk, and the pod fails to start. SGLang images
  have about 70 layers.
- Docker Hub cuts off a single upload as large as 16 GB, so one big layer fails too.

**Code-only update**, when only Prexon's code changed: build `FROM` the current pinned
image, copy in `shared/`, `evaluation/` and `validator/`, and run
`uv pip install --no-deps --reinstall .`. This adds one small layer, so the push is quick.

After either build:

1. Put the pushed digest in `competitions/shared.json` (`worker_image`).
2. For Lium rentals (`GPU_PROVIDER=lium`, and `prexon-evaluate`), point the Lium template
   at the same image, tag and digest. The template must inject the SSH key, start SSH, and
   keep the container running (`sleep infinity`). Vast.ai runs the pinned image directly.
3. Changing the image changes every competition's benchmark, so each needs a new
   qualification record.

Inside the image, Prexon is installed into SGLang's own Python environment, and
`/opt/prexon/.venv` points at it. Jobs started over SSH get their settings on stdin,
including `HF_TOKEN`, and stage the target in `/tmp/prexon-targets`.
