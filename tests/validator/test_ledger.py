import json
import threading
from pathlib import Path

import pytest

from shared.artifacts import ArtifactStore
from shared.datasets import RoundContext
from shared.releases import WinnerRelease
from tests.factories import evidence, target
from tests.validator.test_state import admit
from validator.competition import emission_weights, score_evidence
from validator.config import BURN_UID, NETUID, NETWORK
from validator.dashboard import publish_snapshot
from validator.ledger import LedgerRecord, publish_ledger, replay, run_light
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
    for now, steps in ((21601, {}), (21605, {"candidate": 4, "reference": 4})):
        job = state.create_job(session["id"], candidate_url=SIGNED, now=now)
        result = evidence(job, **steps).model_copy(
            update={"started_at": now + 1, "finished_at": now + 2}
        )
        state.complete_job(job, result, score_evidence(job, result), now + 3)
    public = ArtifactStore(str(tmp_path / "public"))
    publish_ledger(state, public, (t,), 21610)
    return state, public, t


def test_light_validator_sets_the_owner_weights_from_published_evaluations(tmp_path):
    state, public, t = decided(tmp_path)
    ids = json.loads(public.read_bytes("ledger/org/model1/index.json"))
    assert [r["id"] for r in state.evaluations()] == ids
    assert [s["status"] for s in state.evaluations()] == ["won", "lost"]
    assert not any(b"X-Amz-Signature" in p.read_bytes() for p in Path(public.root).rglob("*.json"))
    owners = {1: "miner1", 2: "miner2"}
    chain = Chain(owners)
    stop = threading.Event()
    stop.set()
    run_light(chain, (t,), public.read_bytes, stop)
    owner = emission_weights(state.awards((t,)), (t,), owners, 21700, BURN_UID)
    assert chain.published == [owner] == [{1: 0.5, 0: 0.5}]


def test_light_validator_refuses_records_its_code_would_not_decide_the_same_way(tmp_path):
    _, public, t = decided(tmp_path)
    win, loss = (
        LedgerRecord.model_validate_json(public.read_bytes(f"ledger/org/model1/{i}.json"))
        for i in json.loads(public.read_bytes("ledger/org/model1/index.json"))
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


def test_light_validators_read_only_the_active_models_ledgers(tmp_path):
    state, public, t = decided(tmp_path)
    new = target(2, allocation=50)
    # A model with no decisions yet still gets an index, so light validators can start.
    publish_ledger(state, public, (t, new), 21620)
    assert json.loads(public.read_bytes("ledger/org/model2/index.json")) == []
    fetched = []

    def fetch(key):
        fetched.append(key)
        return public.read_bytes(key)

    chain = Chain({1: "miner1"})
    stop = threading.Event()
    stop.set()
    run_light(chain, (new,), fetch, stop)
    assert fetched == ["ledger/org/model2/index.json"]
    assert chain.published == [{BURN_UID: 1.0}]


def test_records_and_profiles_of_the_retired_timed_method_are_left_unread(tmp_path):
    state, public, t = decided(tmp_path)
    win, loss = state.evaluations()

    def retired(row):
        job = json.loads(row["job"])
        job["target"]["policy"]["repeats"] = 5  # what every record of the timed method has
        state.connection.execute("UPDATE jobs SET job=? WHERE id=?", (json.dumps(job), row["id"]))

    retired(loss)
    old = json.loads(loss["job"])["target"]
    old["policy"]["repeats"] = 5
    state.connection.execute(
        "INSERT INTO profiles(id,model_id,revision,config) VALUES(?,?,?,?)",
        ("f" * 64, t.model_id, t.revision, json.dumps(old)),
    )
    state.connection.execute(
        "UPDATE profiles SET rowid=0 WHERE id=?", ("f" * 64,)
    )  # registered before the current profile
    assert state.models() == [t]
    publish_ledger(state, public, (t,), 21700)
    assert json.loads(public.read_bytes("ledger/org/model1/index.json")) == [win["id"]]
    retired(win)
    with pytest.raises(ValueError, match="retired timed method"):
        publish_ledger(state, public, (t,), 21800)


def test_the_snapshot_reads_only_a_winners_win(tmp_path):
    state, public, t = decided(tmp_path)
    win, loss = state.evaluations()
    award = state.awards()[0]
    url = f"https://checkpoints.example/winners/{award.artifact}.tar.gz"
    state.record_publication(
        WinnerRelease(
            submission_id=award.submission_id,
            source_artifact=award.artifact,
            artifact=award.artifact,
            checkpoint_url=url,
            published_at=1,
        )
    )
    # An earlier evaluation of the winner, stored by the retired timed method, no longer parses.
    state.connection.execute(
        "UPDATE jobs SET submission_id=?, status='retired', result=? WHERE id=?",
        (win["submission_id"], json.dumps({"repeat": 0}), loss["id"]),
    )
    snapshot = publish_snapshot(state, public, (t,), {1: "miner1", 2: "miner2"}, {}, 21700, 1)
    assert [e.job_id for e in snapshot.evaluations] == [win["id"]]
