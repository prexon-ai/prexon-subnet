"""Deterministic checkpoints, profiles, and evidence shared by the test suite."""

import json
import struct
from datetime import UTC, datetime
from types import SimpleNamespace

from shared.contracts import (
    Commitment,
    EvaluationJob,
    EvaluationResult,
    HardwareEvidence,
    Measurement,
    Provenance,
)
from shared.targets import TargetConfig


def make_checkpoint(path):
    path.mkdir()
    (path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["DFlash2DraftModel"],
                "hidden_size": 4,
                "vocab_size": 8,
                "num_hidden_layers": 1,
                "dflash_config": {
                    "block_size": 4,
                    "target_layer_ids": [0, 1],
                    "mask_token_id": 7,
                    "conv_kernel_size": 2,
                    "conv_group_size": 2,
                    "selector_rank": 2,
                    "selector_top_k": 4,
                },
            }
        )
    )
    header = json.dumps({"weight": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}).encode()
    (path / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + b"\0" * 8)
    return path


def provenance():
    return Provenance(
        training_description="public recipe",
        data_sources=("licensed corpus",),
        license="Apache-2.0",
        recipe_sha256="b" * 64,
        deployment_notes="Use the pinned DFLASH engine",
    )


def public_head(directory, store, t):
    """Package a public head with other weights than make_checkpoint's, put it in the store,
    and name it as t's public reference."""
    from shared.artifacts import package_checkpoint
    from shared.targets import PublicReference

    head = make_checkpoint(directory / "public-head")
    weights = head / "model.safetensors"
    weights.write_bytes(weights.read_bytes()[:-8] + b"\x01" * 8)
    package = directory / "public-head.tar.gz"
    package_checkpoint(
        head,
        package,
        target_id=t.model_id,
        target_revision=t.revision,
        competition_id=t.competition_id,
        provenance=provenance().model_copy(update={"deployment_notes": "Public reference"}),
    )
    return t.model_copy(
        update={"public_reference": PublicReference(artifact=store.put_file(package))}
    )


def target(model=1, allocation=100, active=True, requests=40, public="e" * 64):
    """A profile with one inline workload and a public head, scored by verify steps."""
    return TargetConfig(
        model_id=f"org/model{model}",
        active=active,
        revision="a" * 40,
        allocation=allocation,
        engine_version="0.5.23",
        worker_image="image@sha256:" + "a" * 64,
        hardware={"gpu_type": "H100", "min_vram_gb": 80},
        workloads=[
            {
                "name": "main",
                "concurrency": 2,
                "requests": requests,
                "output_tokens": 8,
                "prompts": ["hidden"],
            }
        ],
        public_reference={"artifact": public},
        qualification_artifact="d" * 64,
    )


def job(t=None, incumbent=None):
    t = t or target()
    return EvaluationJob(
        job_id="a" * 32,
        session_id="b" * 32,
        target=t,
        commitment=Commitment(
            netuid=1, block=10, block_hash="hash", hotkey="miner", uid=1, artifact="c" * 64
        ),
        candidate_url="https://private/object?secret=key",
        deadline=10000,
        incumbent_artifact=incumbent,
    )


def steps_result(j, **steps):
    """Complete evidence with one measurement per head and the given steps per request."""
    w = j.target.workloads[0]
    budget = w.requests * w.output_tokens
    return EvaluationResult(
        job_id=j.job_id,
        session_id=j.session_id,
        profile_id=j.target.identity,
        submission_id=j.commitment.identity,
        incumbent_artifact=j.incumbent_artifact,
        status="complete",
        measurements=tuple(
            Measurement(
                workload=w.name,
                arm=arm,
                output_tokens=budget,
                expected_tokens=budget,
                elapsed_seconds=1,
                p95_latency_seconds=1,
                request_steps=tuple(counts),
            )
            for arm, counts in steps.items()
        ),
        qualification_passed=True,
        hardware=HardwareEvidence(
            gpu_names=("NVIDIA H100",),
            gpu_memory_gb=(80,),
            engine_version="0.5.23",
            cuda_version="12.9",
            tensor_parallel_size=1,
        ),
        started_at=100,
        finished_at=200,
    )


def evidence(j, candidate=4, reference=8):
    """The candidate and the job's reference head (the winner, else the public head), each
    taking the given verify steps on every request: 4 against 8 wins."""
    requests = j.target.workloads[0].requests
    arm = "incumbent" if j.incumbent_artifact else "public"
    return steps_result(j, candidate=[candidate] * requests, **{arm: [reference] * requests})


def write_competitions(*competitions):
    """Make these the competitions the tests read: one file each in a tmp competitions folder."""
    import shared.targets

    folder = shared.targets.COMPETITIONS_DIR
    for path in folder.glob("*.json"):
        if path.name != "shared.json":
            path.unlink()
    for number, competition in enumerate(competitions, start=1):
        add_competition(competition.model_dump(mode="json"), name=f"{number:02d}")


def add_competition(entry, name=None):
    """Add or replace one competition file (named after its model unless given a name)."""
    import shared.targets

    folder = shared.targets.COMPETITIONS_DIR
    name = name or entry["model_id"].replace("/", "--")
    for path in folder.glob("*.json"):
        if (
            path.name != "shared.json"
            and json.loads(path.read_text())["model_id"] == entry["model_id"]
        ):
            path.unlink()
    (folder / f"{name}.json").write_text(json.dumps(entry))


def evaluate_argv(head, *flags, competition=None, backend="pod"):
    """prexon-evaluate's command line for a head; its competition joins the competitions folder."""
    competition = competition or target().model_dump(mode="json")
    add_competition(competition)
    model_id = competition["model_id"]
    return [
        *("prexon-evaluate", "--competition", model_id, "--head", str(head)),
        *("--backend", backend, *flags),
    ]


def stored_reveal(payload: str) -> str:
    """A reveal as the chain client returns it: SCALE length and bytes, as text when UTF-8."""
    data = payload.encode()
    n = len(data)
    data = (bytes([n << 2]) if n < 64 else ((n << 2) | 1).to_bytes(2, "little")) + data
    try:
        return data.decode()
    except UnicodeDecodeError:
        return "0x" + data.hex()


class PrunedChainNode:
    """A non-archive RPC node: state older than `window` blocks has been discarded."""

    def __init__(self, head, reveals, window=50):
        self.head, self.reveals, self.window = head, reveals, window
        self.substrate = self
        self.timestamp_queries = []
        self.block_hash_queries = []
        self.weights = []

    def _require_state(self, block):
        if block < self.head - self.window:
            raise RuntimeError(f"State discarded for block {block}")

    def get_chain_finalised_head(self):
        return "finalized-hash"

    def get_block_number(self, block_hash):
        return self.head

    def metagraph(self, netuid, block):
        self._require_state(block)
        return SimpleNamespace(
            neurons=[SimpleNamespace(uid=1, hotkey="miner"), SimpleNamespace(uid=0, hotkey="burn")]
        )

    def query_map(self, module, name, params, block):
        assert (module, name) == ("Commitments", "RevealedCommitments")
        self._require_state(block)
        return [
            [hotkey, [(stored_reveal(payload), at) for at, payload in entries if at <= block]]
            for hotkey, entries in self.reveals.items()
        ]

    def get_block_hash(self, block):
        self.block_hash_queries.append(block)
        return f"hash-{block}"

    def get_timestamp(self, block):
        self.timestamp_queries.append(block)
        self._require_state(block)
        return datetime.fromtimestamp(1_800_000_000 + block * 12, UTC)

    def set_weights(self, **kwargs):
        self.weights.append(dict(zip(kwargs["uids"], kwargs["weights"], strict=True)))
        return SimpleNamespace(success=True)
