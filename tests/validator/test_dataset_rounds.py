import json

import pytest

from evaluation.datasets.sampling import select_round, session_round
from shared.artifacts import ArtifactStore
from shared.contracts import Decision
from shared.datasets import RoundContext, RoundPlan
from tests.evaluation.test_datasets import dataset_target, prepared_pool
from tests.factories import evidence
from tests.integration.test_controller import RentalBoundary
from tests.validator.test_state import admit
from validator.chain import ChainSnapshot
from validator.controller import Controller
from validator.ledger import publish_prompts
from validator.state import State


class Chain:
    height = 110
    finalized_block = None

    def scan(self, start_block=None, known=()):
        return ChainSnapshot(
            block=self.height,
            finalized_block=self.finalized_block,
            commitments=(),
        )

    def block_hash(self, block):
        assert block <= self.height
        return "0x" + f"{block:064x}"

    def finalized_height(self):
        return self.height

    def publish(self, weights):
        pass

    def current_owners(self):
        return {1: "miner1", 2: "miner2"}


def test_round_waits_for_future_entropy_freezes_members_and_survives_restart(tmp_path, monkeypatch):
    _, manifest = prepared_pool(tmp_path / "datasets")
    target = dataset_target(manifest)
    state = State(tmp_path / "state.sqlite")
    first, second = admit(state, target, 1), admit(state, target, 2)
    store, chain = ArtifactStore(str(tmp_path / "artifacts")), Chain()
    provider = RentalBoundary(store)
    monkeypatch.setattr(Controller, "_qualified", lambda *args: True)
    controller = Controller((target,), state, store, chain, provider)
    chain.finalized_block = 150  # Discovery is replaying history; future hashes are already known.
    controller.tick(21600)
    assert state.active_sessions() == []
    chain.finalized_block = None
    controller.tick(21600)
    assert provider.rents == []  # cutoff hash is already known, so cannot seed this round.
    session = state.active_sessions()[0]
    assert session["cutoff_block"] == 110
    late = admit(state, target, 0)  # An older late admission must not block frozen members.
    chain.height = 117  # Polling can skip blocks; entropy must still be exactly block 111.
    controller = Controller((target,), State(tmp_path / "state.sqlite"), store, chain, provider)
    controller.tick(21601)
    assert len(provider.rents) == len(provider.jobs) == 1
    job = provider.jobs[0]
    assert job.commitment == first
    assert job.round_context.seed_block == 111
    assert job.round_context.cutoff_block == 110
    assert job.dataset_plan_digest is not None
    original = state.session(session["id"])
    state.complete_job(job, evidence(job), Decision(outcome="lost", reason="test"), 21602)
    controller.tick(21603)
    next_job = provider.jobs[-1]
    assert next_job.commitment == second
    assert next_job.dataset_plan_digest == job.dataset_plan_digest
    assert next_job.round_context == job.round_context
    state.complete_job(next_job, evidence(next_job), Decision(outcome="lost", reason="test"), 21604)
    assert state.next_submission(session["id"]) is None
    assert state.known(late.identity)
    assert state.target_ready_count(target) == 1
    with pytest.raises(ValueError, match="immutable"):
        state.set_sampling(session["id"], job.round_context, "f" * 64)
    assert state.session(session["id"])["sampling"] == original["sampling"]


def test_a_sessions_prompts_and_seed_are_published_with_its_first_verdict(tmp_path, monkeypatch):
    _, manifest = prepared_pool(tmp_path / "datasets")
    target = dataset_target(manifest)
    state = State(tmp_path / "state.sqlite")
    admit(state, target, 1), admit(state, target, 2)
    store, chain = ArtifactStore(str(tmp_path / "artifacts")), Chain()
    provider = RentalBoundary(store)
    monkeypatch.setattr(Controller, "_qualified", lambda *args: True)
    controller = Controller((target,), state, store, chain, provider)
    controller.tick(21600)  # the session freezes its heads at the cutoff
    chain.height = 111
    controller.tick(21601)  # block 111 seeds the prompts; the evaluation starts
    job = provider.jobs[0]
    public = tmp_path / "public"
    key = f"prompts/{job.dataset_plan_digest}.json"
    assert not (public / key).exists()  # not before the session's first verdict
    state.complete_job(job, evidence(job), Decision(outcome="lost", reason="test"), 21602)
    controller.tick(21602)  # the first verdict; the session goes on with the second head
    assert state.active_sessions() and state.running_job(job.session_id)
    published = json.loads((public / key).read_text())
    # The digest its ledger records name, a seed anyone can recompute from block 111, and
    # where each prompt came from: its dataset row, not its text.
    plan = RoundPlan.model_validate_json(store.read_bytes(f"objects/{job.dataset_plan_digest}"))
    assert published["plan"] == job.dataset_plan_digest
    assert published["seed"] == job.round_context.seed(target.identity)
    assert published["workloads"] == [w.model_dump(mode="json") for w in plan.workloads]
    assert [p["id"] for p in published["prompts"]] == [p.identity for p in plan.prompts]
    assert all("input_ids" not in p and p["origin"]["file"] for p in published["prompts"])
    history = json.loads(next((public / "dashboard/models").glob("*.json")).read_text())
    [entry] = history["submissions"]
    assert entry["seed_block"] == 111 and entry["prompts_url"].endswith(key)
    # From that file, prexon-evaluate draws the session's prompts again.
    seed, again = session_round(target, tmp_path / "datasets", (public / key).read_bytes())
    assert (seed, again) == (published["seed"], plan)
    changed = target.model_copy(update={"draft_tokens": 4})
    with pytest.raises(ValueError, match="different benchmark"):
        session_round(changed, tmp_path / "datasets", (public / key).read_bytes())


def test_a_plan_from_the_retired_prompt_bank_is_skipped_for_good(tmp_path, monkeypatch):
    _, manifest = prepared_pool(tmp_path / "datasets")
    target = dataset_target(manifest)
    state = State(tmp_path / "state.sqlite")
    admit(state, target, 1)
    store, chain = ArtifactStore(str(tmp_path / "artifacts")), Chain()
    monkeypatch.setattr(Controller, "_qualified", lambda *args: True)
    controller = Controller((target,), state, store, chain, RentalBoundary(store))
    controller.tick(21600)
    chain.height = 111
    controller.tick(21601)
    job = controller.provider.jobs[0]
    # The session's plan as the retired bank wrote it: no origins, `manifest` for `datasets`.
    old = json.loads(store.read_bytes(f"objects/{job.dataset_plan_digest}"))
    old["manifest"] = old.pop("datasets")
    for prompt in old["prompts"]:
        del prompt["origin"]
    digest = store.put_bytes(json.dumps(old).encode())
    state.connection.execute(
        "UPDATE sessions SET dataset_plan_digest=? WHERE id=?", (digest, job.session_id)
    )
    state.complete_job(job, evidence(job), Decision(outcome="lost", reason="test"), 21602)
    controller.tick(21602)  # the session ends; its plan is found unpublishable
    assert not (tmp_path / "public" / f"prompts/{digest}.json").exists()
    reads = []
    original = store.read_bytes
    monkeypatch.setattr(
        store, "read_bytes", lambda key, **kw: reads.append(key) or original(key, **kw)
    )
    publish_prompts(state, store, controller.public_store, 21700)
    assert f"objects/{digest}" not in reads


def test_entropy_anchor_is_observed_after_membership_freezes(tmp_path, monkeypatch):
    _, manifest = prepared_pool(tmp_path / "datasets")
    target = dataset_target(manifest)
    state = State(tmp_path / "state.sqlite")
    admit(state, target, 1)
    store, chain = ArtifactStore(str(tmp_path / "artifacts")), Chain()
    provider = RentalBoundary(store)

    def qualify(*args):
        chain.height = 117  # Slow qualification/admission occurred after scan at height 110.
        return True

    monkeypatch.setattr(Controller, "_qualified", qualify)
    controller = Controller((target,), state, store, chain, provider)
    controller.tick(21600)
    session = state.active_sessions()[0]
    assert session["cutoff_block"] == 117
    assert provider.rents == []
    monkeypatch.setattr(Controller, "_qualified", lambda *args: True)
    chain.height = 118
    controller.tick(21601)
    assert provider.jobs[0].round_context.seed_block == 118


def test_production_scoring_rejects_evidence_from_another_sample(tmp_path):
    from tests.factories import job
    from validator.competition import score_evidence

    _, manifest = prepared_pool(tmp_path)
    target = dataset_target(manifest)
    context = RoundContext(
        cutoff_block=10, seed_block=11, block_hash="0x" + "b" * 64, chain="finney", netuid=1
    )
    plan = select_round(target, tmp_path, context.seed(target.identity))
    j = job(target).model_copy(
        update={
            "round_context": context,
            "dataset_plan_digest": plan.identity,
            "dataset_plan_url": "https://example.com/plan",
            "expected_dataset_selection": plan.evidence(),
        }
    )
    result = evidence(j).model_copy(
        update={
            "round_context": context,
            "dataset_selection": select_round(target, tmp_path, "another").evidence(),
        }
    )
    assert score_evidence(j, result).reason == "dataset_selection_mismatch"


def test_production_rejects_forged_prompt_ids_even_with_the_correct_digest(tmp_path):
    from tests.factories import job
    from validator.competition import score_evidence

    _, manifest = prepared_pool(tmp_path)
    target = dataset_target(manifest)
    context = RoundContext(
        cutoff_block=10, seed_block=11, block_hash="0x" + "b" * 64, chain="finney", netuid=1
    )
    plan = select_round(target, tmp_path, context.seed(target.identity))
    j = job(target).model_copy(
        update={
            "round_context": context,
            "dataset_plan_digest": plan.identity,
            "expected_dataset_selection": plan.evidence(),
        }
    )
    result = evidence(j)
    result = result.model_copy(
        update={
            "round_context": context,
            "dataset_selection": plan.evidence(),
            "measurements": tuple(
                m.model_copy(update={"output_tokens": 160, "expected_tokens": 160})
                for m in result.measurements
            ),
        }
    )
    assert score_evidence(j, result).outcome == "won"
    forged = plan.evidence().model_copy(
        update={
            "workloads": tuple(
                w.model_copy(update={"prompt_ids": tuple(f"{i:064x}" for i in range(20))})
                for w in plan.workloads
            )
        }
    )
    assert score_evidence(j, result.model_copy(update={"dataset_selection": forged})).reason == (
        "dataset_selection_mismatch"
    )


def test_no_dataset_session_without_a_known_finalized_cutoff(tmp_path):
    from tests.validator.test_state import admit
    from validator.state import State

    _, manifest = prepared_pool(tmp_path / "datasets")
    target = dataset_target(manifest)
    state = State(tmp_path / "state.sqlite")
    admit(state, target, 1)
    assert state.claim_session(target, 21600, 21600, 10, 3600) is None
    assert state.active_sessions() == []


def test_qualified_production_worker_consumes_the_controller_plan(
    tmp_path, pod, monkeypatch, set_config
):
    import asyncio
    import time

    from tests.integration.test_controller import setup_pipeline
    from validator.chain import ChainSnapshot
    from validator.competition import score_evidence
    from validator.jobs import run_job

    root = tmp_path / "controller"
    _, manifest = prepared_pool(root / "datasets")
    set_config(DATASET_CACHE=root / "datasets")
    controller, state, store, chain, provider, config = setup_pipeline(
        root,
        dataset_target(manifest),
    )
    monkeypatch.setattr(chain, "finalized_height", lambda: 100, raising=False)
    monkeypatch.setattr(chain, "block_hash", lambda _: "0x" + "a" * 64, raising=False)
    controller.tick(21600)
    assert provider.jobs == []
    monkeypatch.setattr(
        chain,
        "scan",
        lambda *args: ChainSnapshot(
            block=101,
            commitments=(),
        ),
    )
    controller.tick(21601)
    job = provider.jobs[0].model_copy(update={"deadline": time.time() + 1800})
    result = asyncio.run(run_job(job, tmp_path / "worker", allow_file=True))
    assert result.status == "complete", result.error_code
    assert result.dataset_selection == job.expected_dataset_selection
    assert result.round_context == job.round_context
    assert score_evidence(job, result).outcome == "won"
