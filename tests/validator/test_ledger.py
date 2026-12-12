import json
import threading
from pathlib import Path

import pytest

from shared.artifacts import ArtifactStore
from shared.datasets import RoundContext
from tests.factories import evidence, target
from tests.validator.test_state import admit
from validator.competition import emission_weights, score_evidence
from validator.config import BURN_UID, NETUID, NETWORK
from validator.ledger import INDEX, LedgerRecord, publish_ledger, replay, run_light
from validator.state import State

SIGNED = "https://private.example/head?X-Amz-Signature=secret"


class Chain:
    def __init__(self, owners):
        self.owners = owners
        self.published = []

    def current_owners(self):
        return self.owners

    def publish(self, weights):
        self.published.append(weights)

    def block_hash(self, block):
        raise AssertionError("no round context in these jobs")


def decided(tmp_path):
    """A win, then a loss measured against that winner, scored by the real rules."""
    state = State(tmp_path / "state.sqlite")
    t = target()
    admit(state, t, 1), admit(state, t, 2)
    session = state.claim_session(t, 21600, 21600, 10, 3600)
    for now, speeds in ((21601, {}), (21605, {"candidate": 1.8 * 1.015, "incumbent": 1.8})):
        job = state.create_job(session["id"], candidate_url=SIGNED, now=now)
        result = evidence(job, **speeds).model_copy(
            update={"started_at": now + 1, "finished_at": now + 2}
        )
        state.complete_job(job, result, score_evidence(job, result), now + 3)
    public = ArtifactStore(str(tmp_path / "public"))
    publish_ledger(state, public, 21610)
    return state, public, t


def test_light_validator_sets_the_owner_weights_from_published_evaluations(tmp_path):
    state, public, t = decided(tmp_path)
    ids = json.loads(public.read_bytes(INDEX))
    assert [r["id"] for r in state.evaluations()] == ids
    assert [s["status"] for s in state.evaluations()] == ["won", "lost"]
    assert not any(b"X-Amz-Signature" in p.read_bytes() for p in Path(public.root).rglob("*.json"))
    owners = {1: "miner1", 2: "miner2"}
    chain = Chain(owners)
    stop = threading.Event()
    stop.set()
    run_light(chain, (t,), public.read_bytes, stop)
    owner = emission_weights(state.awards((t,)), (t,), owners, 21700, BURN_UID)
    assert chain.published == [owner] == [{1: 1.0}]


def test_light_validator_refuses_records_its_code_would_not_decide_the_same_way(tmp_path):
    _, public, t = decided(tmp_path)
    win, loss = (
        LedgerRecord.model_validate_json(public.read_bytes(f"ledger/{i}.json"))
        for i in json.loads(public.read_bytes(INDEX))
    )
    no_chain = Chain({}).block_hash
    flipped = loss.model_copy(update={"decision": win.decision})
    with pytest.raises(ValueError, match="published won, re-scored lost"):
        replay([win, flipped], (t,), no_chain)
    with pytest.raises(ValueError, match="wrong incumbent"):
        replay([loss], (t,), no_chain)
    seeded = win.job.model_copy(
        update={
            "round_context": RoundContext(
                cutoff_block=1,
                seed_block=2,
                block_hash="0x" + "a" * 64,
                chain=NETWORK,
                netuid=NETUID,
            )
        }
    )
    with pytest.raises(ValueError, match="prompt seed"):
        replay([win.model_copy(update={"job": seeded})], (t,), lambda block: "0x" + "b" * 64)
    assert replay([win, loss], (t,), no_chain)[0].uid == 1
