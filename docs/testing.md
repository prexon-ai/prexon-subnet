# Testing

## Checks

```bash
uv sync --frozen --all-extras
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
uv build
```

The default tests run on CPU. They use real package archives, signatures, local storage,
SQLite, API routes and prompt plans. The chain, Lium, Vast.ai, Hugging Face and the GPU engine
are replaced with fakes at their boundaries. CI runs the same checks.

Tests mirror the source folders under `tests/`. `tests/integration/` covers flows across
roles, `tests/factories.py` builds inputs and `tests/conftest.py` has the simulated GPU
pod. Focus tests on scoring rules, private data handling, prompt fairness, queue state
and rental cleanup.

To check the Docker setup without starting anything:

```bash
API_CONTAINER_USER="$(id -u):$(id -g)" docker compose --env-file .env.example \
  -f docker/compose.yaml config --quiet
```

## GPU and network tests

These need setup and are not part of CI:

```bash
PREXON_GPU_JOB_PATH=/absolute/path/job.json uv run pytest -m gpu
PREXON_NETWORK_TESTS=1 uv run pytest -m network
```

The GPU test runs a prepared worker job on a GPU machine. The network test reads Lium's
advertised API features; it rents nothing and writes nothing to the chain.

For a real run, use [`prexon-evaluate`](evaluation.md) with `--size smoke` to check that
a head loads and serves, or `--size light` for a cheaper measurement.

## Before activating a competition

Passing tests don't qualify a model. On the competition's real hardware:

1. Run the exact target revision, DFlash2 head, worker image and GPU setup.
2. Review that the engine's verification keeps the target's tokens.
3. Measure the run-to-run spread of acceptance length, memory and startup time, and
   check the workload size, confidence and margin against them.
4. Check the live services: Hippius uploads and permissions, chain commitments and
   weights, and startup, recovery and cleanup on the provider in `GPU_PROVIDER`. Keep
   spending limits on.
5. If the competition prices head layouts, measure its step cost table on that hardware
   and freeze it in `step_costs` (see [step cost](scoring.md#step-cost)).

Then write the qualification record as in the
[validator guide](validator.md#qualify-a-competition).
