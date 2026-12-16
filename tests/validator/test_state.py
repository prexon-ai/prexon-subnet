from concurrent.futures import ThreadPoolExecutor

import pytest

from shared.contracts import Commitment, Decision, EvaluationResult, SubmissionManifest
from tests.factories import evidence, provenance, steps_result, target
from validator.competition import score_evidence
from validator.state import State


def admit(state, t, index, *, submitted_at=0):
    import struct
    import tempfile
    from pathlib import Path

    from shared.contracts import Commitment
    from tests.factories import make_checkpoint
    from validator.similarity import fingerprint

    c = Commitment(
        netuid=1,
        block=100 + index,
        block_hash=f"hash{index}",
        uid=index,
        hotkey=f"miner{index}",
        artifact=f"{index:064x}",
        submitted_at=submitted_at,
    )
    manifest = SubmissionManifest(
        target_id=t.model_id,
        target_revision=t.revision,
        competition_id=t.competition_id,
        files=[
            {"path": "config.json", "size": 1, "sha256": f"{index:064x}"},
            {"path": "model.safetensors", "size": 1, "sha256": "e" * 64},
        ],
        provenance=provenance(),
    )
    with tempfile.TemporaryDirectory() as temporary:
        head = make_checkpoint(Path(temporary) / "head")
        tensor = head / "model.safetensors"
        tensor.write_bytes(tensor.read_bytes()[:-8] + struct.pack("<ff", index, index + 1))
        evidence = fingerprint(head, t)
    state.admit(c, manifest, t, 1000, fingerprint=evidence)
    return c


def test_queue_nine_vs_ten_and_fifo(tmp_path):
    s = State(tmp_path / "state.sqlite")
    t = target()
    for i in range(9, 0, -1):
        admit(s, t, i)
    assert s.claim_session(t, 1000, 21600, 10, 3600) is None
    admit(s, t, 10)
    session = s.claim_session(t, 1000, 21600, 10, 3600)
    assert session is not None
    assert s.claim_session(t, 1000, 21600, 10, 3600) is None
    assert s.next_submission(session["id"])["commitment"].uid == 1


def test_schedule_boundary_and_recovery_after_restart(tmp_path):
    path = tmp_path / "state.sqlite"
    s = State(path)
    t = target()
    admit(s, t, 1)
    assert s.claim_session(t, 21599, 21600, 10, 3600) is None
    session = s.claim_session(t, 21600, 21600, 10, 3600)
    s.set_pod(session["id"], "pod-123")
    recovered = State(path)
    assert recovered.active_sessions()[0]["pod_id"] == "pod-123"
    assert recovered.claim_session(t, 22000, 21600, 10, 3600) is None
    recovered.finish_session(session["id"], 22001)
    assert recovered.target_ready_count(t) == 1


def test_atomic_claim_under_competing_controllers(tmp_path):
    path = tmp_path / "state.sqlite"
    s = State(path)
    t = target()
    admit(s, t, 1)

    def claim(_):
        local = State(path)
        return local.claim_session(t, 21600, 21600, 10, 3600)

    with ThreadPoolExecutor(2) as pool:
        claims = list(pool.map(claim, range(2)))
    assert sum(x is not None for x in claims) == 1


def test_promotion_is_idempotent_and_inconclusive_preserves_priority(tmp_path):
    s = State(tmp_path / "state.sqlite")
    t = target()
    first, second = admit(s, t, 1), admit(s, t, 2)
    session = s.claim_session(t, 21600, 21600, 10, 3600)
    j = s.create_job(session["id"], candidate_url="file:///candidate", now=21601)
    assert j.commitment == first
    r = evidence(j).model_copy(update={"started_at": 21602, "finished_at": 21603})
    d = Decision(outcome="won", reason="qualified", score=2, threshold=1, lower_gain=2)
    s.complete_job(j, r, d, 21604)
    s.complete_job(j, r, d, 21605)
    assert len(s.awards()) == 1
    assert s.awards()[0].promoted_at == 21604
    assert s.incumbent(t) == first.artifact
    j2 = s.create_job(session["id"], candidate_url="file:///second", now=21606)
    assert j2.commitment == second
    assert j2.incumbent_artifact == first.artifact
    s.complete_job(j2, evidence(j2), Decision(outcome="inconclusive", reason="infra"), 21607)
    assert s.next_submission(session["id"])["commitment"] == second
    assert len(s.awards()) == 1


def test_promotion_depends_on_when_the_evidence_finished_not_when_it_was_read(tmp_path):
    s = State(tmp_path / "state.sqlite")
    t = target()
    admit(s, t, 1)
    session = s.claim_session(t, 21600, 21600, 10, 3600)
    j = s.create_job(session["id"], candidate_url="file:///candidate", now=21601)
    assert j.deadline == 25200  # the one-hour session ends first
    won = Decision(outcome="won", reason="qualified", score=2, threshold=1, lower_gain=2)
    late = evidence(j).model_copy(update={"started_at": 21602, "finished_at": 25201})
    with pytest.raises(ValueError, match="expired"):
        s.complete_job(j, late, won, 25190)
    on_time = late.model_copy(update={"finished_at": 25199})
    s.complete_job(j, on_time, won, 25230)
    assert s.incumbent(t) == j.commitment.artifact


def test_stale_incumbent_and_duplicate_content_rejected(tmp_path):
    s = State(tmp_path / "state.sqlite")
    t = target()
    c = admit(s, t, 1)
    assert s.target_ready_count(t) == 1
    # Rediscovery cannot requeue a commitment.
    admit(s, t, 1)
    assert s.target_ready_count(t) == 1
    session = s.claim_session(t, 21600, 21600, 10, 3600)
    j = s.create_job(session["id"], candidate_url="file:///candidate", now=21601)
    bad = j.model_copy(update={"incumbent_artifact": "f" * 64})
    with pytest.raises(ValueError, match="stale"):
        s.complete_job(bad, evidence(bad), Decision(outcome="won", reason="bad", score=2), 21602)
    assert s.incumbent(t) is None
    assert c.identity == j.commitment.identity


def test_profile_transition_cannot_jump_ahead_of_older_same_target_submission(tmp_path):
    s = State(tmp_path / "state.sqlite")
    a = target()
    b = a.model_copy(update={"context_length": 4096})
    first = admit(s, a, 1)
    second = admit(s, b, 2)
    admit(s, a, 3)
    session = s.claim_session(a, 21600, 21600, 10, 3600)
    j = s.create_job(session["id"], candidate_url="file:///one", now=21601)
    assert j.commitment == first
    s.complete_job(j, evidence(j), Decision(outcome="lost", reason="insufficient"), 21602)
    # The session must end before changing hardware/profile; it cannot run A3 ahead of B2.
    assert s.next_submission(session["id"]) is None
    s.finish_session(session["id"], 21603)
    assert s.claim_session(a, 43200, 21600, 10, 3600) is None
    next_session = s.claim_session(b, 43200, 21600, 10, 3600)
    assert s.next_submission(next_session["id"])["commitment"] == second


def test_retrying_missing_artifacts_cannot_starve_later_chain_discoveries(tmp_path):
    state = State(tmp_path / "state.sqlite")
    commitments = tuple(
        Commitment(
            netuid=1,
            block=i + 1,
            block_hash=f"hash{i}",
            hotkey=f"miner{i}",
            uid=i,
            artifact=f"{i:064x}",
        )
        for i in range(101)
    )
    state.discover(commitments, 200, 0)
    first = state.pending_admissions()
    assert len(first) == 100
    # None of the first 100 resolves (e.g. storage outage or unknown profile).
    second = state.pending_admissions()
    assert commitments[-1].identity in {c.identity for c in second}


def test_six_hours_is_measured_from_the_oldest_submission_not_last_run(tmp_path):
    state = State(tmp_path / "state.sqlite")
    config = target()
    admit(state, config, 1, submitted_at=1000)
    # Existing helper admits at time 1000; a controller's age is irrelevant.
    assert state.claim_session(config, 21600, 21600, 10, 3600) is None
    assert state.claim_session(config, 22599, 21600, 10, 3600) is None
    assert state.claim_session(config, 22600, 21600, 10, 3600) is not None


def test_queue_age_is_retained_across_restart_and_failed_session(tmp_path):
    path = tmp_path / "state.sqlite"
    state = State(path)
    config = target()
    admit(state, config, 1, submitted_at=1000)
    recovered = State(path)
    session = recovered.claim_session(config, 22600, 21600, 10, 3600)
    assert session is not None
    recovered.finish_session(session["id"], 22601)
    assert recovered.claim_session(config, 22602, 21600, 10, 3600) is not None


def _status(state, commitment):
    row = next(r for r in state.submissions() if r["id"] == commitment.identity)
    return row["status"], row["reason"]


def test_head_is_set_aside_after_repeated_unusable_evaluations(tmp_path):
    s = State(tmp_path / "state.sqlite")
    t = target()
    first, second = admit(s, t, 1), admit(s, t, 2)
    now = 21600
    for attempt in range(3):
        session = s.claim_session(t, now, 21600, 10, 3600)
        j = s.create_job(session["id"], candidate_url="file:///candidate", now=now + 1)
        assert j.commitment == first
        unusable = Decision(outcome="inconclusive", reason="reference_drift")
        s.complete_job(j, evidence(j), unusable, now + 2, max_attempts=3)
        s.finish_session(session["id"], now + 3)
        assert _status(s, first)[0] == ("ready" if attempt < 2 else "stalled")
        now += 10
    # Set aside is not a loss: no verdict about the head, and the queue moves on.
    assert _status(s, first) == ("stalled", "reference_drift")
    session = s.claim_session(t, now, 21600, 10, 3600)
    assert s.next_submission(session["id"])["commitment"] == second


def test_a_session_evaluates_every_ready_head(tmp_path):
    s = State(tmp_path / "state.sqlite")
    t = target()
    heads = [admit(s, t, i) for i in (1, 2, 3)]
    session = s.claim_session(t, 21600, 21600, 10, 3600)
    for head in heads:
        assert s.next_submission(session["id"])["commitment"] == head
        j = s.create_job(session["id"], candidate_url="file:///candidate", now=21601)
        lost = Decision(outcome="lost", reason="insufficient_confident_improvement")
        s.complete_job(j, evidence(j), lost, 21602, max_attempts=3)
    assert s.next_submission(session["id"]) is None
    assert all(_status(s, head)[0] == "lost" for head in heads)


def test_a_session_measures_each_reference_once(tmp_path):
    s = State(tmp_path / "state.sqlite")
    t = target()
    for i in (1, 2, 3):
        admit(s, t, i)
    session = s.claim_session(t, 21600, 21600, 10, 3600)
    requests = t.workloads[0].requests

    def run(candidate):
        j = s.create_job(session["id"], candidate_url="file:///candidate", now=21601)
        heads = {"candidate": [candidate] * requests}
        if j.reference_job is None:  # the pod measures the reference too
            heads["incumbent" if j.incumbent_artifact else "public"] = [4] * requests
        result = s.with_reference(j, steps_result(j, **heads))
        decision = score_evidence(j, result)
        s.complete_job(j, result, decision, 21602)
        steps = {m.arm: m.request_steps[0] for m in result.measurements}
        return j, steps, decision.outcome

    first, steps, outcome = run(6)
    assert first.reference_job is None and outcome == "lost"
    second, steps, outcome = run(2)  # against the first job's public head measurement
    assert second.reference_job == first.job_id
    assert steps == {"candidate": 2, "public": 4} and outcome == "won"
    # The stored record holds both heads, so a light validator re-scores it on its own.
    (stored,) = s.connection.execute("SELECT result FROM jobs WHERE id=?", (second.job_id,))
    assert score_evidence(second, EvaluationResult.model_validate_json(stored[0])).outcome == "won"
    third, steps, outcome = run(3)  # against the new winner, measured as the second candidate
    assert third.incumbent_artifact == second.commitment.artifact
    assert third.reference_job == second.job_id
    assert steps == {"candidate": 3, "incumbent": 2} and outcome == "lost"


def test_timed_out_jobs_count_toward_the_limit_but_interrupted_ones_do_not(tmp_path):
    s = State(tmp_path / "state.sqlite")
    t = target()
    head = admit(s, t, 1)
    now = 21600
    for _ in range(4):  # e.g. controller shutdowns: nothing was learned about the head
        session = s.claim_session(t, now, 21600, 10, 3600)
        s.create_job(session["id"], candidate_url="file:///candidate", now=now + 1)
        s.finish_session(session["id"], now + 2)
        now += 10
    assert _status(s, head)[0] == "ready"
    for _ in range(2):
        session = s.claim_session(t, now, 21600, 10, 3600)
        j = s.create_job(session["id"], candidate_url="file:///candidate", now=now + 1)
        s.timeout_job(j, max_attempts=2)
        s.finish_session(session["id"], now + 3)
        now += 10
    assert _status(s, head) == ("stalled", "evaluation_timeout")


def test_sessions_without_a_verdict_delay_the_next_rental_with_backoff(tmp_path):
    s = State(tmp_path / "state.sqlite")
    t = target()
    admit(s, t, 1)
    admit(s, t, 2)

    def claim(now):
        return s.claim_session(t, now, 21600, 10, 3600, retry_seconds=300)

    first = claim(21600)
    s.set_pod(first["id"], "pod-1")
    s.finish_session(first["id"], 21700)  # e.g. the pod failed before any job finished
    assert claim(21999) is None
    second = claim(22000)
    s.set_pod(second["id"], "pod-2")
    s.finish_session(second["id"], 22000)
    assert claim(22599) is None  # the wait doubles while sessions keep failing
    third = claim(22600)
    j = s.create_job(third["id"], candidate_url="file:///candidate", now=22601)
    s.complete_job(j, evidence(j), Decision(outcome="lost", reason="insufficient"), 22602)
    s.finish_session(third["id"], 22603)
    assert claim(22604) is not None  # a session that reached a verdict clears the delay


def test_requeued_heads_get_a_fresh_set_of_attempts(tmp_path):
    s = State(tmp_path / "state.sqlite")
    t = target()
    head = admit(s, t, 1)
    unusable = Decision(outcome="inconclusive", reason="hardware_or_runtime_mismatch")

    def fail_once(now):
        session = s.claim_session(t, now, 21600, 10, 3600)
        j = s.create_job(session["id"], candidate_url="file:///candidate", now=now + 1)
        s.complete_job(j, evidence(j), unusable, now + 2, max_attempts=2)
        s.finish_session(session["id"], now + 3)

    fail_once(21600)
    fail_once(21610)
    assert _status(s, head)[0] == "stalled"
    assert s.requeue_stalled() == 1
    assert _status(s, head) == ("ready", None)
    fail_once(21620)
    assert _status(s, head)[0] == "ready"


def test_waiting_heads_move_to_the_current_benchmark_with_fresh_attempts(tmp_path):
    s = State(tmp_path / "state.sqlite")
    old = target()
    stalled, waiting = admit(s, old, 1), admit(s, old, 2)
    unusable = Decision(outcome="inconclusive", reason="hardware_or_runtime_mismatch")
    for now in (21600, 21610):
        session = s.claim_session(old, now, 21600, 10, 3600)
        j = s.create_job(session["id"], candidate_url="file:///candidate", now=now + 1)
        s.complete_job(j, evidence(j), unusable, now + 2, max_attempts=2)
        s.finish_session(session["id"], now + 3)
    assert [_status(s, h)[0] for h in (stalled, waiting)] == ["stalled", "ready"]
    new = old.model_copy(update={"policy": old.policy.model_copy(update={"confidence": 0.9})})
    assert new.identity != old.identity
    # Until moved, the old profile is drained first and the new one starts no session.
    assert s.claim_session(new, 21700, 21600, 10, 3600) is None
    assert s.move_waiting((new,)) == 2
    assert s.move_waiting((new,)) == 0
    assert {(r["profile_id"], r["status"]) for r in s.submissions()} == {(new.identity, "ready")}
    assert s.pending_profiles((new,)) == [new]
    session = s.claim_session(new, 21700, 21600, 10, 3600)
    assert session is not None
    # The old method's failures no longer count against the moved head.
    j = s.create_job(session["id"], candidate_url="file:///candidate", now=21701)
    assert j.commitment.identity == stalled.identity
    s.complete_job(j, evidence(j), unusable, 21702, max_attempts=2)
    assert _status(s, stalled)[0] == "ready"


def test_sessions_that_never_rented_retry_at_the_first_wait(tmp_path):
    s = State(tmp_path / "state.sqlite")
    t = target()
    admit(s, t, 1)
    now = 21600
    for _ in range(4):  # e.g. the provider had no matching GPU: nothing was paid for
        session = s.claim_session(t, now, 21600, 10, 3600, retry_seconds=300)
        assert session is not None
        s.finish_session(session["id"], now)
        assert s.claim_session(t, now + 299, 21600, 10, 3600, retry_seconds=300) is None
        now += 300
