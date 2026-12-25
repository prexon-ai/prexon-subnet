import gzip
import hashlib
import io
import json
import sqlite3
import struct
import tarfile

import pytest

from shared.artifacts import ArtifactStore, package_checkpoint
from shared.checkpoints import checkpoint_schema
from shared.contracts import (
    Commitment,
    HeadProgress,
    JobProgress,
    Qualification,
    SubmissionManifest,
)
from tests.factories import (
    PrunedChainNode,
    evidence,
    make_checkpoint,
    provenance,
    public_head,
    target,
)
from validator.chain import BittensorChain, ChainSnapshot
from validator.config import (
    MAX_EVALUATION_ATTEMPTS,
    PUBLISH_SECONDS,
    SESSION_RETRY_SECONDS,
    SESSION_SECONDS,
)
from validator.controller import Controller
from validator.state import State


class TestChain:
    __test__ = False

    def __init__(self, commitments):
        self.commitments = tuple(commitments)
        self.published = []

    def scan(self, start_block=None, known=()):
        return ChainSnapshot(block=100, commitments=self.commitments)

    def publish(self, weights):
        self.published.append(weights)

    def current_owners(self):
        return {1: "miner", 0: "burn"}


class RentalBoundary:
    def __init__(self, store):
        self.store = store
        self.rents = []
        self.deleted = []
        self.jobs = []
        self.avoided = []

    def build_request(self, session, target, avoid=()):
        self.avoided.append(list(avoid))
        return {"termination_hours": 1, "id": session["id"]}

    def rent(self, session_id, request):
        self.rents.append(session_id)
        return "pod-" + session_id

    def status(self, pod_id):
        return {"status": "RUNNING", "spend_to_date": 0}

    def recover(self, session_id):
        return None

    def launch(self, pod_id, job, job_url, result_url, progress_url, logs_url):
        self.jobs.append(job)

    def delete(self, pod_id):
        self.deleted.append(pod_id)


def setup_pipeline(tmp_path, t=None):
    store = ArtifactStore(str(tmp_path / "artifacts"))
    t = t or target()
    if not store.exists(f"objects/{t.public_reference.artifact}"):
        t = public_head(tmp_path, store, t)
    head = make_checkpoint(tmp_path / "head")
    q = Qualification(
        profile_id=t.qualification_identity,
        engine_version=t.engine_version,
        approved_by="operator",
        evidence_description="Reviewed exact runtime verification",
        target_preserving_verification_reviewed=True,
        checkpoint_schemas=(checkpoint_schema(head),),
    )
    q_hash = store.put_bytes(q.model_dump_json().encode())
    t = t.model_copy(update={"qualification_artifact": q_hash})
    package = tmp_path / "head.tar.gz"
    package_checkpoint(
        head,
        package,
        target_id=t.model_id,
        target_revision=t.revision,
        competition_id=t.competition_id,
        provenance=provenance(),
    )
    digest = store.put_file(package)
    commitment = Commitment(
        netuid=1,
        block=99,
        block_hash="finalized",
        hotkey="miner",
        uid=1,
        artifact=digest,
        submitted_at=0,
    )
    state = State(tmp_path / "state.sqlite")
    chain = TestChain([commitment])
    provider = RentalBoundary(store)
    return Controller((t,), state, store, chain, provider), state, store, chain, provider, t


def test_chain_to_winner_and_recovery_is_idempotent(tmp_path):
    controller, state, store, chain, provider, t = setup_pipeline(tmp_path)
    controller.tick(21600)
    assert len(provider.rents) == 1
    assert len(provider.jobs) == 1
    j = provider.jobs[0]
    result = evidence(j).model_copy(update={"started_at": 21601, "finished_at": 21602})
    store.write_bytes(f"jobs/{j.job_id}/result.json", result.model_dump_json().encode())
    controller.tick(21603)
    assert state.incumbent(t) == j.commitment.artifact
    assert len(state.awards()) == 1
    controller.tick(21600 + PUBLISH_SECONDS + 1)
    assert len(state.awards()) == 1
    assert len(provider.rents) == 1
    assert provider.deleted
    assert chain.published[-1] == {1: 0.5, 0: 0.5}
    assert state.awards()[0].promoted_at == 21603


def test_result_finished_before_the_job_deadline_counts_when_collected_after_it(tmp_path):
    controller, state, store, chain, provider, t = setup_pipeline(tmp_path)
    controller.tick(21600)
    j = provider.jobs[0]
    # The two-hour job budget ends well inside the session.
    assert j.deadline == 28800
    result = evidence(j).model_copy(update={"started_at": 21601, "finished_at": 28795})
    store.write_bytes(f"jobs/{j.job_id}/result.json", result.model_dump_json().encode())
    controller.tick(28820)  # the first poll after the worker finished
    assert state.incumbent(t) == j.commitment.artifact
    assert state.submissions()[0]["status"] == "won"


def test_unreadable_result_counts_as_a_timeout_once_the_job_deadline_passes(tmp_path):
    controller, state, store, chain, provider, t = setup_pipeline(tmp_path)
    controller.tick(21600)
    j = provider.jobs[0]
    store.write_bytes(f"jobs/{j.job_id}/result.json", b"not a result")
    controller.tick(21630)  # retried while the job still has time
    assert state.running_job(j.session_id) == j
    controller.tick(28820)
    row = state.submissions()[0]
    assert (row["status"], row["reason"]) == ("ready", "evaluation_timeout")
    assert not state.active_sessions()


def test_a_failure_while_publishing_the_dashboard_does_not_stop_the_controller(
    tmp_path, monkeypatch
):
    controller, state, store, chain, provider, t = setup_pipeline(tmp_path)

    def locked(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr("validator.controller.publish_history", locked)
    for now in (21600, 21630):
        controller.tick(now)  # the main loop stops if a tick raises
    assert len(chain.published) == 1
    assert len(state.active_sessions()) == 1


def test_expired_session_deletes_pod_and_keeps_unfinished_queue(tmp_path):
    controller, state, store, chain, provider, t = setup_pipeline(tmp_path)
    controller.tick(21600)
    expired = 21600 + SESSION_SECONDS + 1
    controller.tick(expired)
    assert len(provider.deleted) == 1
    # A session that reached no verdict is not followed by another rental at once.
    assert len(provider.rents) == 1
    assert state.target_ready_count(t) == 1
    controller.tick(expired + SESSION_RETRY_SECONDS)
    # Its original six-hour deadline remains due after an infrastructure retry.
    assert state.target_ready_count(t) == 0
    assert len(provider.rents) == 2
    assert state.incumbent(t) is None
    assert len(state.active_sessions()) == 1
    assert state.submissions()[0]["submitted_at"] == 0


def test_incompatible_checkpoint_is_terminally_rejected_before_gpu_rental(tmp_path):
    controller, state, store, chain, provider, target = setup_pipeline(tmp_path)
    # A valid generic DFlash2 archive, but not one of the qualified architectures.
    config_path = tmp_path / "head/config.json"
    config = json.loads(config_path.read_text())
    config["vocab_size"] = 16
    config_path.write_text(json.dumps(config))
    package = tmp_path / "incompatible.tar.gz"
    package_checkpoint(
        tmp_path / "head",
        package,
        target_id=target.model_id,
        target_revision=target.revision,
        competition_id=target.competition_id,
        provenance=provenance(),
    )
    digest = store.put_file(package)
    c = Commitment(netuid=1, block=99, block_hash="hash", hotkey="miner", uid=1, artifact=digest)
    chain.commitments = (c,)
    controller.tick(21600)
    assert provider.rents == []
    assert state.target_ready_count(target) == 0
    assert state.pending_admissions() == []


def _raw_package(path, target, files, extra=()):
    """Archive arbitrary bytes under a manifest that matches them exactly."""
    manifest = SubmissionManifest(
        target_id=target.model_id,
        target_revision=target.revision,
        competition_id=target.competition_id,
        files=[
            {"path": name, "sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
            for name, data in sorted(files)
        ],
        provenance=provenance(),
    )
    members = [("manifest.json", manifest.model_dump_json().encode()), *extra, *files]
    with path.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w|", format=tarfile.USTAR_FORMAT) as archive:
            for name, data in members:
                member = tarfile.TarInfo(name)
                member.size = len(data)
                archive.addfile(member, io.BytesIO(data))


@pytest.mark.parametrize("defect", ["nested_config", "aliased_member", "unhashable_dtype"])
def test_malformed_package_is_terminally_rejected_instead_of_retried(tmp_path, defect):
    controller, state, store, chain, provider, target = setup_pipeline(tmp_path)
    config = (tmp_path / "head/config.json").read_bytes()
    weights = (tmp_path / "head/model.safetensors").read_bytes()
    extra = ()
    if defect == "nested_config":
        config = b"[" * 100_000
    elif defect == "aliased_member":
        extra = (("config.json/", config),)
    else:
        header = json.dumps(
            {"weight": {"dtype": ["F32"], "shape": [2], "data_offsets": [0, 8]}}
        ).encode()
        weights = struct.pack("<Q", len(header)) + header + b"\0" * 8
    package = tmp_path / "malformed.tar.gz"
    _raw_package(package, target, [("config.json", config), ("model.safetensors", weights)], extra)
    digest = store.put_file(package)
    c = Commitment(netuid=1, block=99, block_hash="hash", hotkey="miner", uid=1, artifact=digest)
    chain.commitments = (c,)
    controller.tick(21600)
    # A package that can never be valid must not be downloaded again on every round.
    assert state.pending_admissions() == []
    assert provider.rents == []


def test_scanning_and_weights_continue_after_a_reveal_outlives_node_history(tmp_path):
    controller, state, store, chain, provider, t = setup_pipeline(tmp_path)
    digest = chain.commitments[0].artifact
    node = PrunedChainNode(head=100, reveals={"miner": ((99, f"px1:{digest}"),)})
    live = Controller(
        controller.targets,
        state,
        store,
        BittensorChain(client=node, signer=object()),
        provider,
    )
    live.tick(PUBLISH_SECONDS)
    assert state.target_ready_count(t) == 1
    # Block 99 leaves the node's 50-block history.
    for head, now in ((140, 2 * PUBLISH_SECONDS), (180, 3 * PUBLISH_SECONDS)):
        node.head = head
        live.tick(now)
    assert state.metadata("finalized_block") == "180"
    assert len(node.weights) == 3


def test_unusable_evaluations_stop_after_the_attempt_limit(tmp_path):
    controller, state, store, chain, provider, t = setup_pipeline(tmp_path)
    now = 21600.0
    for _ in range(40):  # every evaluation of this head comes back unusable
        controller.tick(now)
        running = state.active_sessions() and state.running_job(state.active_sessions()[0]["id"])
        if running:
            unusable = evidence(running).model_copy(
                update={"status": "inconclusive", "error_code": "RuntimeError"}
            )
            store.write_bytes(
                f"jobs/{running.job_id}/result.json", unusable.model_dump_json().encode()
            )
        now += 120
    assert len(provider.rents) == MAX_EVALUATION_ATTEMPTS == 3
    assert len(provider.deleted) == 3
    assert state.submissions()[0]["status"] == "stalled"
    assert not state.active_sessions()
    assert state.awards() == []


def test_job_that_never_reports_is_given_up_after_the_attempt_limit(tmp_path):
    controller, state, store, chain, provider, t = setup_pipeline(tmp_path)
    now = 21600.0
    while now < 21600 + 24 * 3600:  # the worker never writes a result
        controller.tick(now)
        now += 60
    assert len(provider.rents) == 3
    row = state.submissions()[0]
    assert (row["status"], row["reason"]) == ("stalled", "evaluation_timeout")
    assert not state.active_sessions()


def test_nothing_private_about_a_job_reaches_public_storage(tmp_path):
    controller, state, store, chain, provider, t = setup_pipeline(tmp_path)
    controller.tick(21600)
    j = provider.jobs[0]
    result = evidence(j).model_copy(update={"started_at": 21601, "finished_at": 21602})
    store.write_bytes(f"jobs/{j.job_id}/result.json", result.model_dump_json().encode())
    controller.tick(21603)
    published = sorted((tmp_path / "public").rglob("*.json"))
    assert {path.relative_to(tmp_path / "public").as_posix() for path in published} == {
        "dashboard/snapshot.json",
        "dashboard/index.json",
        "dashboard/models/model1-aaaaaaa.json",
        "ledger/org/model1/index.json",
        f"ledger/org/model1/{j.job_id}.json",
    }
    snapshot = json.loads((tmp_path / "public/dashboard/snapshot.json").read_text())
    assert snapshot["targets"][0]["model_id"] == t.model_id
    assert [e["score"] for e in snapshot["evaluations"]] == [2]
    for path in published:
        text = path.read_text()
        # Evaluation records carry the job's competition config, public in competitions/,
        # but never a link into private storage.
        hidden = ("file://", "wallet", "job.json")
        if "ledger" not in path.relative_to(tmp_path / "public").parts:
            # A session's prompts are published under prompts/, not here.
            hidden += ("candidate_url", "qualification_url", "input_ids", "hidden", "secret")
        for private in hidden:
            assert private not in text, (path.name, private)


def test_tick_publishes_model_history_and_keeps_it_while_the_chain_is_unreachable(tmp_path):
    controller, state, store, chain, provider, t = setup_pipeline(tmp_path)
    controller.tick(21600)
    j = provider.jobs[0]
    result = evidence(j).model_copy(update={"started_at": 21601, "finished_at": 21602})
    store.write_bytes(f"jobs/{j.job_id}/result.json", result.model_dump_json().encode())
    controller.tick(21603)
    # The website reads these from public storage, never from this machine.
    public = controller.public_store
    index = json.loads(public.read_bytes("dashboard/index.json"))
    (model,) = index["models"]
    assert (model["winners"], model["reward_shares"], model["active_from"]) == (1, [0.5], 21600)
    history = json.loads(public.read_bytes(f"dashboard/models/{model['id']}.json"))
    assert [(s["hotkey"], s["crowned"], s["share"]) for s in history["submissions"]] == [
        ("miner", True, 0.5)
    ]
    snapshot = json.loads(public.read_bytes("dashboard/snapshot.json"))
    assert [w["share"] for w in snapshot["winners"]] == [0.5]

    def offline(*args, **kwargs):
        raise TimeoutError("rpc unreachable")

    chain.scan = offline
    controller.tick(21700)
    # Who owns each UID is unknown while the chain is unreachable, so the last
    # published files stay instead of showing every reward as gone.
    assert json.loads(public.read_bytes("dashboard/index.json")) == index
    assert json.loads(public.read_bytes("dashboard/snapshot.json")) == snapshot


def test_the_public_ledger_waits_for_the_private_backup(tmp_path, monkeypatch):
    controller, state, store, chain, provider, t = setup_pipeline(tmp_path)

    def unreachable(*args):
        raise TimeoutError("private storage unreachable")

    monkeypatch.setattr("validator.controller.backup_state", unreachable)
    controller.tick(21600)
    j = provider.jobs[0]
    result = evidence(j).model_copy(update={"started_at": 21601, "finished_at": 21602})
    store.write_bytes(f"jobs/{j.job_id}/result.json", result.model_dump_json().encode())
    controller.tick(21603)
    assert state.awards() and (tmp_path / "public/dashboard/snapshot.json").exists()
    assert not (tmp_path / "public/ledger").exists()
    monkeypatch.undo()
    controller.tick(21604)
    assert store.exists("state/validator.sqlite3")
    assert (tmp_path / f"public/ledger/{t.model_id}/{j.job_id}.json").exists()


def test_a_head_out_of_time_replaces_the_gpu_and_never_rents_that_machine_again(tmp_path):
    t = target()
    public_head = make_checkpoint(tmp_path / "public")
    weights = public_head / "model.safetensors"  # not a copy of the miner's head
    weights.write_bytes(weights.read_bytes()[:-8] + b"\x01" * 8)
    package = tmp_path / "public.tar.gz"
    package_checkpoint(
        public_head,
        package,
        target_id=t.model_id,
        target_revision=t.revision,
        competition_id=t.competition_id,
        provenance=provenance(),
    )
    public = ArtifactStore(str(tmp_path / "artifacts")).put_file(package)
    controller, state, store, chain, provider, t = setup_pipeline(tmp_path, target(public=public))
    provider.status = lambda _: {"status": "RUNNING", "spend_to_date": 0, "machine_id": 7}
    controller.tick(21600)
    job = provider.jobs[0]
    controller.tick(21630)  # the first head's hour starts
    done = JobProgress(
        job_id=job.job_id,
        heads=(
            HeadProgress(arm="candidate", status="done", acceptance_length=3.0),
            HeadProgress(arm="public", status="running"),
        ),
    )
    store.write_bytes(f"jobs/{job.job_id}/progress.json", done.model_dump_json().encode())
    controller.tick(23000)  # the first head is done: the second gets a fresh hour
    controller.tick(23000 + 3599)
    assert not provider.deleted
    controller.tick(23000 + 3600)  # still running: the GPU is too slow
    assert provider.deleted == ["pod-" + job.session_id]
    # One failed attempt, back in the queue for another GPU.
    assert state.submissions()[0]["status"] == "ready"
    assert controller._banned_machines() == [7]
    controller.tick(23000 + 3600 + 300)
    assert len(provider.rents) == 2 and provider.avoided[-1] == [7]


def test_slow_downloads_run_into_the_job_deadline_not_a_head_hour(tmp_path):
    controller, state, store, chain, provider, t = setup_pipeline(tmp_path)
    provider.status = lambda _: {"status": "RUNNING", "spend_to_date": 0, "machine_id": 7}
    controller.tick(21600)
    job = provider.jobs[0]
    controller.tick(21630)
    controller.tick(21630 + 3700)  # an hour on, the pod still downloads: no head has started
    assert not provider.deleted
    controller.tick(job.deadline)
    assert provider.deleted == ["pod-" + job.session_id]
    assert state.submissions()[0]["status"] == "ready"


def test_a_machine_that_fails_during_a_session_is_never_rented_again(tmp_path):
    controller, state, store, chain, provider, t = setup_pipeline(tmp_path)
    provider.status = lambda _: {"status": "RUNNING", "spend_to_date": 0, "machine_id": 9}
    controller.tick(21600)
    job = provider.jobs[0]
    provider.status = lambda _: {"status": "FAILED", "machine_id": 9}  # e.g. the host went offline
    controller.tick(21700)
    assert provider.deleted == ["pod-" + job.session_id]
    assert state.submissions()[0]["status"] == "ready"  # abandoned: no attempt counted
    provider.status = lambda _: {"status": "RUNNING", "spend_to_date": 0, "machine_id": 8}
    controller.tick(21700 + 300)
    assert len(provider.rents) == 2 and provider.avoided[-1] == [9]


def test_a_session_starts_no_evaluation_it_cannot_finish(tmp_path):
    controller, state, store, chain, provider, t = setup_pipeline(tmp_path)
    provider.status = lambda _: {"status": "pending"}
    controller.tick(21600)
    (session,) = state.active_sessions()
    with state.transaction() as conn:
        end = 21630 + t.policy.max_job_seconds - 1
        conn.execute("UPDATE sessions SET deadline=? WHERE id=?", (end, session["id"]))
    provider.status = lambda _: {"status": "RUNNING", "spend_to_date": 0}
    controller.tick(21630)
    assert provider.jobs == [] and provider.deleted
    assert state.submissions()[0]["status"] == "ready"  # first in the next session
