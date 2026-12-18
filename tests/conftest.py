import os
import sys
from contextlib import asynccontextmanager, nullcontext

import pytest

# Tests never read the owner's .env: every key it may hold is blanked before any config
# file is imported (the environment wins over .env, and an empty value means the default).
ENV_KEYS = (
    "PREXON_NETWORK",
    "PREXON_NETUID",
    "PREXON_WALLET_NAME",
    "PREXON_WALLET_HOTKEY",
    "PREXON_WALLET_PATH",
    "S3_ACCESS_KEY_ID",
    "S3_SECRET_ACCESS_KEY",
    "LIUM_API_KEY",
    "LIUM_TEMPLATE_ID",
    "SSH_PRIVATE_KEY",
    "SSH_PUBLIC_KEY",
)
for key in ENV_KEYS:
    os.environ[key] = ""
# Every download requires a token, so tests get a stand-in instead of the owner's.
os.environ["HF_TOKEN"] = "hf_test"

PACKAGES = {"api", "evaluation", "miner", "shared", "validator"}
CONFIGS = ("validator.config", "evaluation.config")


@pytest.fixture
def set_config(monkeypatch):
    """Change config values in every module that imported them with `from ... import`."""

    def apply(**values):
        known = set().union(*(vars(__import__(name, fromlist=["_"])) for name in CONFIGS))
        unknown = set(values) - known
        assert not unknown, f"not a config value: {sorted(unknown)}"
        for module in list(sys.modules.values()):
            if (getattr(module, "__name__", None) or "").split(".")[0] not in PACKAGES:
                continue
            for name, value in values.items():
                if name in vars(module):
                    monkeypatch.setattr(module, name, value)

    return apply


@pytest.fixture(autouse=True)
def local_config(set_config, tmp_path, tmp_path_factory, monkeypatch):
    """Every test starts on local storage with runtime files in tmp and an empty competitions
    folder: never the owner's buckets, competitions or this checkout's runtime/ folder."""
    competitions = tmp_path_factory.mktemp("competitions")
    (competitions / "shared.json").write_text("{}")
    monkeypatch.setattr("shared.targets.COMPETITIONS_DIR", competitions)
    set_config(
        STATE_PATH=tmp_path / "state.sqlite",
        ARTIFACT_ROOT=str(tmp_path / "artifacts"),
        UPLOAD_STAGING_ROOT="",
        PUBLIC_ARTIFACT_ROOT=str(tmp_path / "public"),
        PUBLIC_ARTIFACT_BASE_URL="",
        UPLOAD_POLICY_PATH=tmp_path / "intake-policy/upload-policy.json",
        UPLOAD_STATE_PATH=tmp_path / "api/uploads.sqlite3",
        DATASET_CACHE=tmp_path / "datasets",
        EVALUATIONS_DIR=tmp_path / "reports",
        SSH_KNOWN_HOSTS_DIR=tmp_path / "known_hosts",
    )


class Tokenizer:
    """One token per character of the messages, so a prompt's tokens spell its text."""

    def apply_chat_template(self, messages, tools=None, reasoning_effort=None, **kwargs):
        import json

        assert kwargs == {"tokenize": True, "add_generation_prompt": True, "return_dict": False}
        if tools is not None or reasoning_effort is not None:
            messages = {"messages": messages, "reasoning": reasoning_effort, "tools": tools}
        return [ord(c) for c in json.dumps(messages, sort_keys=True)]


@pytest.fixture(autouse=True)
def fake_hub(monkeypatch):
    """Datasets come from `<cache>/hub/<repo>/<file>` and the tokenizer is the one above:
    no test reaches Hugging Face."""
    from pathlib import Path

    def list_files(pool, cache):
        root = Path(cache) / "hub" / pool.repo_id
        found = sorted(
            str(p.relative_to(root))
            for folder in pool.folders
            for p in (root / folder).rglob("*")
            if p.suffix in (".parquet", ".jsonl")
        )
        if not found:
            raise ValueError(f"No parquet files in {pool.repo_id}")
        return found

    def fetch(pool, file, directory):
        path = Path(directory).parent / "hub" / pool.repo_id / file
        if not path.exists():
            raise FileNotFoundError(path)
        return path

    monkeypatch.setattr("evaluation.datasets.draws.list_files", list_files)
    monkeypatch.setattr("evaluation.datasets.draws.fetch", fetch)
    monkeypatch.setattr("evaluation.datasets.draws.load_tokenizer", lambda target: Tokenizer())


@pytest.fixture
def pod(tmp_path, monkeypatch):
    from shared.contracts import HardwareEvidence, Measurement
    from tests.factories import make_checkpoint

    checkpoint = make_checkpoint(tmp_path / "head")
    snapshot = tmp_path / "target"
    snapshot.mkdir()
    (snapshot / "config.json").write_text("{}")
    inventory = HardwareEvidence(
        gpu_names=("NVIDIA H100",),
        gpu_memory_gb=(80,),
        engine_version="0.5.23",
        cuda_version="12.9",
        tensor_parallel_size=1,
    )
    monkeypatch.setattr("evaluation.measurement.hardware_evidence", lambda _: inventory)

    async def stage(*args, **kwargs):
        return snapshot

    monkeypatch.setattr("evaluation.measurement.stage_target_async", stage)
    calls = []

    @asynccontextmanager
    async def server(config, draft, log_path, deadline, **kwargs):
        calls.append((draft, log_path, kwargs))

        class Engine:
            async def measure(self, workload, arm):
                steps = 4 if arm == "candidate" else 5
                budget = workload.requests * workload.output_tokens
                return Measurement(
                    workload=workload.name,
                    arm=arm,
                    output_tokens=budget,
                    expected_tokens=budget,
                    elapsed_seconds=budget / 20,
                    p95_latency_seconds=1,
                    accepted_tokens=8,
                    drafted_tokens=12,
                    verify_steps=steps * workload.requests,
                    request_steps=(steps,) * workload.requests,
                )

        yield Engine()

    monkeypatch.setattr("evaluation.measurement.launch_server", server)
    monkeypatch.setattr("evaluation.measurement.recording", lambda _: nullcontext())
    return checkpoint, snapshot, calls
