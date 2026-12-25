import json
import struct

from shared.artifacts import ArtifactStore, package_checkpoint
from shared.contracts import Commitment, DashboardSnapshot, Decision, ModelHistory, ModelIndex
from tests.factories import evidence, make_checkpoint, provenance, target
from tests.shared.test_step_cost import TABLE
from tests.validator.test_publication import add_next_winner, winning_state
from validator.config import EARLY_QUEUE_DEPTH, SCHEDULE_SECONDS
from validator.dashboard import publish_snapshot
from validator.history import build_history, model_slug, publish_history
from validator.public_files import REFRESH_SECONDS, DashboardGroup
from validator.publication import publish_winners
from validator.similarity import fingerprint


def add_submission(state, private, profile, tmp_path, *, hotkey, uid, block, now):
    head = make_checkpoint(tmp_path / f"head-{hotkey}")
    tensor = head / "model.safetensors"
    tensor.write_bytes(tensor.read_bytes()[:-8] + struct.pack("<ff", uid, block))
    package = tmp_path / f"{hotkey}.tar.gz"
    manifest = package_checkpoint(
        head,
        package,
        target_id=profile.model_id,
        target_revision=profile.revision,
        competition_id=profile.competition_id,
        provenance=provenance(),
    )
    digest = private.put_file(package)
    commitment = Commitment(
        netuid=1,
        block=block,
        block_hash="hash",
        uid=uid,
        hotkey=hotkey,
        artifact=digest,
        submitted_at=now - 50,
    )
    state.admit(commitment, manifest, profile, now, fingerprint=fingerprint(head, profile))
    return commitment


def competition(tmp_path):
    """Two winners, one loser, one head being evaluated and one waiting."""
    state, private, public, profile, first_job, _ = winning_state(tmp_path)
    add_next_winner(state, private, profile, first_job, tmp_path)
    add_submission(state, private, profile, tmp_path, hotkey="loser", uid=3, block=12, now=205)
    job = state.create_job(first_job.session_id, candidate_url="file:///loser", now=206)
    lost = Decision(outcome="lost", reason="private failure details", score=2.9, threshold=3)
    state.complete_job(job, evidence(job), lost, 207)
    for index, hotkey in enumerate(("queued-a", "queued-b")):
        add_submission(
            state,
            private,
            profile,
            tmp_path,
            hotkey=hotkey,
            uid=4 + index,
            block=13 + index,
            now=208,
        )
    state.create_job(first_job.session_id, candidate_url="file:///queued-a", now=210)
    publish_winners(state, private, public, "", 211)
    state.touch_models((profile,), 100)
    owners = {1: "winner", 2: "next-winner", 3: "loser", 4: "queued-a", 5: "queued-b"}
    return state, private, public, profile, owners


def test_history_lists_the_queue_and_every_result_without_private_details(tmp_path):
    state, private, public, profile, owners = competition(tmp_path)
    index, models = build_history(state, (profile,), owners, 300, 20)
    summary = index.models[0]
    assert summary.id == model_slug(profile.model_id, profile.revision) == "model1-aaaaaaa"
    assert (summary.queued, summary.evaluated, summary.winners) == (2, 3, 2)
    assert summary.best_speedup == 3
    assert summary.reward_shares == (0.5, 0.35)
    assert (summary.active_from, summary.active_to) == (100, None)
    assert summary.evaluating  # its session is open
    model = models[summary.id]
    # The validator's session trigger, so the dashboard can say when the next session opens.
    assert (model.session_queue_depth, model.session_wait_seconds) == (
        EARLY_QUEUE_DEPTH,
        SCHEDULE_SECONDS,
    )
    # The head on the GPU comes first, then the rest in the order they will run.
    assert [(q.hotkey, q.uid, q.status) for q in model.queue] == [
        ("queued-a", 4, "evaluating"),
        ("queued-b", 5, "waiting"),
    ]
    assert [(s.hotkey, s.crowned, s.speedup, s.share) for s in model.submissions] == [
        ("loser", False, 2.9, 0),
        ("next-winner", True, 3, 0.5),
        ("winner", True, 2, 0.35),
    ]
    loser, newest, _ = model.submissions
    assert (loser.previous_best, loser.evaluated_at, loser.submitted_at) == (3, 207, 155)
    assert loser.checkpoint_url is None  # only a crowned head is published
    assert loser.report is None  # its verdict has no confidence bound to report
    # These winners were released to a local directory, which nobody can download from.
    assert newest.checkpoint_url is None
    assert "private" not in model.model_dump_json()
    assert model.step_costs is None  # this competition doesn't price layouts
    _, priced = build_history(
        state, (profile.model_copy(update={"step_costs": TABLE}),), owners, 300, 20
    )
    # The dashboard shows the table each head's step cost comes from.
    assert priced[summary.id].step_costs == TABLE
    assert json.loads(priced[summary.id].model_dump_json())["step_costs"]["blocks"]["4"] == [1, 1]
    for session in state.active_sessions():
        state.finish_session(session["id"], 301)
    index, _ = build_history(state, (profile,), owners, 302, 20)
    assert not index.models[0].evaluating


def test_report_gives_the_numbers_its_verdict_was_decided_on(tmp_path, monkeypatch):
    from collections import Counter

    import pytest

    from evaluation.datasets.sampling import select_round
    from evaluation.scoring import score_benchmark
    from tests.evaluation.test_datasets import conversation_pools
    from tests.factories import job, steps_result
    from validator.history import _report

    config = conversation_pools(tmp_path, monkeypatch)
    t = config.model_copy(
        update={"policy": config.policy.model_copy(update={"family_tolerance": 0.02})}
    )
    plan = select_round(t, tmp_path, "seed")
    families = plan.workloads[0].families
    # Over twice as fast on chat and questions, 12.5% slower on the tool prompts.
    j = job(t)
    result = steps_result(
        j, candidate=[8 if f == "agents" else 3 for f in families], public=[7] * len(families)
    ).model_copy(update={"dataset_selection": plan.evidence()})
    decision = score_benchmark(t, result, ("candidate", "public"))

    class Stored:
        def job_result(self, job_id):
            return result.model_dump_json() if job_id == j.job_id else None

    report = _report(Stored(), j, decision)
    assert report is not None
    assert (report.reason, report.lower_gain) == ("family_regression", decision.lower_gain)
    assert (report.margin, report.confidence, report.family_tolerance) == (
        t.policy.improvement_margin,
        t.policy.confidence,
        0.02,
    )
    by_family = {f.family: f for f in report.families}
    assert {f: r.prompts for f, r in by_family.items()} == Counter(families)
    tokens = t.workloads[0].output_tokens
    agents = by_family["agents"]
    assert (agents.score, agents.reference_score) == (
        pytest.approx(tokens / 8),
        pytest.approx(tokens / 7),
    )
    assert (agents.gain, by_family["chat"].gain) == (pytest.approx(7 / 8), pytest.approx(7 / 3))
    # A verdict without a confidence bound has no report.
    assert _report(Stored(), j, decision.model_copy(update={"lower_gain": None})) is None


def test_crowned_head_links_to_its_package_once_it_is_in_public_storage(tmp_path):
    state, private, public, profile, job, _ = winning_state(tmp_path)
    publish_winners(state, private, public, "https://cdn.example/prexon-public", 202)
    state.touch_models((profile,), 100)
    _, models = build_history(state, (profile,), {1: "winner"}, 300, 20)
    (crowned,) = models["model1-aaaaaaa"].submissions
    assert crowned.checkpoint_url == (
        f"https://cdn.example/prexon-public/winners/{job.commitment.artifact}.tar.gz"
    )


def test_retired_model_keeps_its_results_but_has_no_queue_or_rewards(tmp_path):
    state, private, public, profile, owners = competition(tmp_path)
    state.touch_models((profile,), 500)
    replacement = target(2)
    state.touch_models((replacement,), 600)
    index, models = build_history(state, (replacement,), owners, 700, 30)
    # Active models come first; a retired model stays in the list.
    assert [m.model_id for m in index.models] == [replacement.model_id, profile.model_id]
    active, past = index.models
    assert (active.active_from, active.active_to, active.evaluated) == (600, None, 0)
    assert (past.active_from, past.active_to) == (100, 500)
    assert (past.queued, past.reward_shares, past.winners, past.evaluated) == (0, (), 2, 3)
    assert not past.evaluating and not active.evaluating  # the open session is the old model's
    history = models[past.id]
    assert history.session_queue_depth is None and history.session_wait_seconds is None
    assert history.queue == ()
    assert all(s.share == 0 for s in history.submissions)
    assert [s.hotkey for s in history.submissions] == ["loser", "next-winner", "winner"]


def test_model_retired_before_periods_were_recorded_is_dated_by_its_submissions(tmp_path):
    state, private, public, profile, owners = competition(tmp_path)
    # A database from before the validator recorded when each model was active.
    state.connection.execute("DELETE FROM metadata WHERE key LIKE 'model_period:%'")
    replacement = target(2)
    state.touch_models((replacement,), 600)
    index, _ = build_history(state, (replacement,), owners, 700, 30)
    active, past = index.models
    assert past.model_id == profile.model_id
    # Its first head was submitted at 1 and its last verdict was reached at 207.
    assert (past.active_from, past.active_to) == (1, 207)
    assert (past.allocation, past.evaluated) == (100, 3)


class Recording(ArtifactStore):
    """Public storage that notes each upload."""

    def __init__(self, root):
        super().__init__(root)
        self.uploaded = []

    def write_bytes(self, key, data, **options):
        self.uploaded.append(key)
        super().write_bytes(key, data, **options)


def test_history_is_uploaded_when_it_changes_and_its_list_is_kept_fresh(tmp_path):
    state, private, public, profile, owners = competition(tmp_path)
    store = Recording(public.root)
    index = publish_history(state, store, (profile,), owners, 300, 20)
    model_file = f"dashboard/models/{index.models[0].id}.json"
    assert sorted(store.uploaded) == ["dashboard/index.json", model_file]
    assert ModelIndex.model_validate_json(store.read_bytes("dashboard/index.json")) == index
    stored = ModelHistory.model_validate_json(store.read_bytes(model_file))
    assert [s.hotkey for s in stored.submissions] == ["loser", "next-winner", "winner"]

    store.uploaded.clear()
    publish_history(state, store, (profile,), owners, 330, 21)
    assert store.uploaded == []  # only the clock moved

    # Readers tell a quiet subnet from a stopped validator by the list's time, so the
    # list is uploaded again once its copy is old. The unchanged model file is not.
    later = 300 + REFRESH_SECONDS
    publish_history(state, store, (profile,), owners, later, 30)
    assert store.uploaded == ["dashboard/index.json"]
    assert json.loads(store.read_bytes("dashboard/index.json"))["updated_at"] == later

    store.uploaded.clear()
    add_submission(state, private, profile, tmp_path, hotkey="late", uid=6, block=15, now=later)
    publish_history(state, store, (profile,), {**owners, 6: "late"}, later + 30, 31)
    assert sorted(store.uploaded) == ["dashboard/index.json", model_file]


def test_snapshot_is_uploaded_when_it_changes_and_kept_fresh(tmp_path):
    state, private, public, profile, owners = competition(tmp_path)
    store = Recording(public.root)

    def publish(now, block):
        return publish_snapshot(state, store, (profile,), owners, {1: 0.3, 2: 0.7}, now, block)

    snapshot = publish(300, 20)
    assert store.uploaded == ["dashboard/snapshot.json"]
    stored = DashboardSnapshot.model_validate_json(store.read_bytes("dashboard/snapshot.json"))
    assert stored == snapshot

    publish(330, 21)  # only the clock moved
    assert len(store.uploaded) == 1
    publish(300 + REFRESH_SECONDS, 30)  # the copy is old: refreshed although nothing changed
    assert len(store.uploaded) == 2
    stored = json.loads(store.read_bytes("dashboard/snapshot.json"))
    assert stored["updated_at"] == 300 + REFRESH_SECONDS

    # A change in what the snapshot shows is uploaded at once.
    add_submission(state, private, profile, tmp_path, hotkey="late", uid=6, block=15, now=700)
    publish(300 + REFRESH_SECONDS + 30, 31)
    assert len(store.uploaded) == 3


def test_snapshot_evaluations_name_their_model_so_a_profile_change_keeps_them(tmp_path):
    state, private, public, profile, job, _ = winning_state(tmp_path)
    publish_winners(state, private, public, "", 202)
    changed = profile.model_copy(update={"context_length": 4096})
    snapshot = publish_snapshot(state, public, (changed,), {1: "winner"}, {1: 1.0}, 300, 20)
    (evaluation,) = snapshot.evaluations
    # Scored under the earlier profile, but still an evaluation of the current target.
    assert evaluation.competition_id == profile.competition_id == snapshot.targets[0].competition_id
    assert (evaluation.model_id, evaluation.revision) == ("org/model1", "a" * 40)


def test_failed_upload_is_retried(tmp_path):
    state, private, public, profile, owners = competition(tmp_path)
    attempts = []

    class Unavailable(ArtifactStore):
        def write_bytes(self, key, data, **options):
            attempts.append(key)
            raise OSError("public storage unavailable")

    publish_history(state, Unavailable(public.root), (profile,), owners, 300, 20)
    assert len(attempts) == 2
    publish_history(state, Unavailable(public.root), (profile,), owners, 330, 21)
    assert len(attempts) == 4  # still owed, so tried again


def test_snapshot_and_list_are_uploaded_together_with_one_clock(tmp_path):
    state, private, public, profile, owners = competition(tmp_path)
    store = Recording(public.root)
    snapshot, index = "dashboard/snapshot.json", "dashboard/index.json"

    def publish(now, block, owners=owners):
        group = DashboardGroup()
        publish_snapshot(state, store, (profile,), owners, {1: 1.0}, now, block, write=group.stage)
        publish_history(state, store, (profile,), owners, now, block, write=group.stage)
        store.uploaded.clear()
        group.flush(state, store, now, block)
        return store.uploaded

    model_file = next(k for k in publish(300, 20) if k.startswith("dashboard/models/"))
    assert store.uploaded == [model_file, snapshot, index]
    clocks = [json.loads(store.read_bytes(k)) for k in (snapshot, index)]
    assert {(c["updated_at"], c["finalized_block"]) for c in clocks} == {(300, 20)}
    assert publish(330, 21) == []  # only the clock moved
    assert publish(300 + REFRESH_SECONDS, 30) == [snapshot, index]

    # A failed upload leaves the pair unfinished, so the next tick writes both again.
    class Flaky(Recording):
        def write_bytes(self, key, data, **options):
            if key == index:
                raise OSError("public storage unavailable")
            super().write_bytes(key, data, **options)

    add_submission(state, private, profile, tmp_path, hotkey="late", uid=6, block=15, now=700)
    late = {**owners, 6: "late"}
    store = Flaky(public.root)
    assert publish(700, 40, late) == [model_file, snapshot]
    store = Recording(public.root)
    assert publish(730, 41, late) == [snapshot, index]
    assert json.loads(store.read_bytes(index))["finalized_block"] == 41
    # A tick reading an older block than the pair on show changes nothing, even with news.
    add_submission(state, private, profile, tmp_path, hotkey="later", uid=7, block=16, now=760)
    later = {**late, 7: "later"}
    assert publish(760, 39, later) == []
    assert publish(790, 42, later) == [model_file, snapshot, index]
