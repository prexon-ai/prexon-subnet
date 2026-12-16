"""Acceptance scoring: heads compared by the target's verify steps per prompt."""

import asyncio
import json
from contextlib import asynccontextmanager

import httpx
import pytest

from evaluation.scoring import score_benchmark
from evaluation.sglang import SGLangClient
from shared.targets import TargetConfig
from tests.factories import evidence, job, steps_result, target
from validator.competition.scoring import score_evidence


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d["workloads"].append({**d["workloads"][0], "name": "second"}), "one workload"),
        (lambda d: d["workloads"][0].update(requests=1, concurrency=1), "one workload"),
        (lambda d: d.update(public_reference=None), "public reference head"),
    ],
)
def test_a_competition_has_one_workload_and_a_public_head(change, message):
    data = target().model_dump(mode="json")
    change(data)
    with pytest.raises(ValueError, match=message):
        TargetConfig.model_validate(data)


def test_fewer_steps_on_every_prompt_wins_and_reports_acceptance_lengths():
    j = job(target())
    decision = score_evidence(j, steps_result(j, candidate=[4] * 40, public=[5] * 40))
    assert (decision.outcome, decision.reason) == ("won", "qualified_improvement")
    assert decision.score == pytest.approx(2.0)  # 8 tokens in 4 steps
    assert decision.threshold == pytest.approx(1.6)
    assert decision.lower_gain == pytest.approx(1.25)


def test_a_gain_inside_the_margin_or_inside_the_noise_loses():
    j = job(target())
    same = score_evidence(j, steps_result(j, candidate=[5] * 40, public=[5] * 40))
    assert (same.outcome, same.reason) == ("lost", "insufficient_confident_improvement")
    # About 4% better on average, but prompt to prompt it swings far more than that.
    noisy = [4, 6] * 20
    decision = score_evidence(j, steps_result(j, candidate=noisy, public=[5] * 40))
    assert decision.outcome == "lost"
    assert decision.lower_gain < 1.015


def test_once_a_head_has_won_only_the_winner_head_is_the_bar():
    j = job(target(), incumbent="f" * 64)
    decision = score_evidence(j, steps_result(j, candidate=[4] * 40, incumbent=[4] * 40))
    assert decision.outcome == "lost"
    assert decision.threshold == pytest.approx(2.0)
    decision = score_evidence(j, steps_result(j, candidate=[4] * 40, incumbent=[5] * 40))
    assert (decision.outcome, decision.threshold) == ("won", pytest.approx(1.6))
    # Evidence that also measured the public head is not the job the validator asked for.
    extra = steps_result(j, candidate=[4] * 40, public=[5] * 40, incumbent=[5] * 40)
    assert score_evidence(j, extra).reason == "missing_measurement"


def test_missing_step_counts_or_unknown_heads_are_inconclusive():
    j = job(target())
    result = steps_result(j, candidate=[4] * 40, public=[5] * 40)
    missing = result.model_copy(
        update={
            "measurements": tuple(
                m.model_copy(update={"request_steps": ()}) for m in result.measurements
            )
        }
    )
    assert score_evidence(j, missing).reason == "missing_measurement"
    decision = score_benchmark(j.target, result, ("target", "candidate", "public"))
    assert decision.reason == "invalid_comparison_arms"


def test_local_full_run_measures_each_head_once(tmp_path, pod):
    from evaluation.runner import evaluate

    head, snapshot, calls = pod
    report = asyncio.run(
        evaluate(
            target(),
            head,
            tmp_path / "logs",
            public_checkpoint=head,
            target_path=snapshot,
            mode="full",
        )
    )
    assert [m.arm for m in report.measurements] == ["candidate", "public"]
    assert len(calls) == 2
    assert report.decision.outcome == "won" and report.assessment == "passes_local_checks"
    assert report.scores == {"candidate": pytest.approx(2.0), "public": pytest.approx(1.6)}
    assert report.lower_gain == pytest.approx(1.25)


def test_worker_runs_each_head_once_and_records_steps_per_request(tmp_path, monkeypatch):
    from shared.artifacts import ArtifactStore, package_checkpoint
    from tests.factories import make_checkpoint, provenance
    from tests.integration.test_controller import setup_pipeline
    from validator.jobs import run_job

    t = target()
    head = make_checkpoint(tmp_path / "public")
    weights = head / "model.safetensors"  # other weights than the miner's head: not a copy
    weights.write_bytes(weights.read_bytes()[:-8] + b"\x01" * 8)
    package = tmp_path / "public.tar.gz"
    package_checkpoint(
        head,
        package,
        target_id=t.model_id,
        target_revision=t.revision,
        competition_id=t.competition_id,
        provenance=provenance(),
    )
    public = ArtifactStore(str(tmp_path / "artifacts")).put_file(package)
    controller, *_, provider, t = setup_pipeline(tmp_path, target(public=public))
    controller.tick(21600)
    j = provider.jobs[0].model_copy(update={"deadline": 9999999999})
    hardware = evidence(j).hardware
    monkeypatch.setattr("evaluation.measurement.hardware_evidence", lambda _: hardware)

    async def stage(*args, **kwargs):
        return tmp_path / "target"

    monkeypatch.setattr("evaluation.measurement.stage_target_async", stage)
    launched = []

    def handle(request):
        if request.url.path == "/flush_cache":
            return httpx.Response(200, json={"success": True})
        n = json.loads(request.content)["sampling_params"]["max_new_tokens"]
        meta = {"completion_tokens": n, "spec_verify_ct": n // 2}
        return httpx.Response(200, json={"output_ids": list(range(n)), "meta_info": meta})

    @asynccontextmanager
    async def server(config, draft, *args, **kwargs):
        launched.append(draft)
        async with httpx.AsyncClient(
            base_url="http://engine", transport=httpx.MockTransport(handle)
        ) as client:
            yield SGLangClient(client)

    monkeypatch.setattr("evaluation.measurement.launch_server", server)
    reports = []
    result = asyncio.run(run_job(j, tmp_path / "worker", allow_file=True, progress=reports.append))
    assert result.status == "complete", result.error_code
    # Before and after each head, in run order: the public head first, then the candidate.
    assert [[(h.arm, h.status, h.acceptance_length) for h in r.heads] for r in reports] == [
        [("public", "running", None), ("candidate", "waiting", None)],
        [("public", "done", 2.0), ("candidate", "waiting", None)],
        [("public", "done", 2.0), ("candidate", "running", None)],
        [("public", "done", 2.0), ("candidate", "done", 2.0)],
    ]
    # The validator publishes the worker's latest report with the head on the GPU.
    store = ArtifactStore(str(tmp_path / "artifacts"))
    store.write_bytes(f"jobs/{j.job_id}/progress.json", reports[2].model_dump_json().encode())
    controller.tick(21630)
    slug = json.loads(controller.public_store.read_bytes("dashboard/index.json"))["models"][0]["id"]
    history = json.loads(controller.public_store.read_bytes(f"dashboard/models/{slug}.json"))
    assert [(e["status"], e["heads"]) for e in history["queue"]] == [
        (
            "evaluating",
            [
                {"arm": "public", "status": "done", "acceptance_length": 2.0},
                {"arm": "candidate", "status": "running", "acceptance_length": None},
            ],
        )
    ]
    store.write_bytes(f"jobs/{j.job_id}/progress.json", b"not json")
    controller.tick(21660)  # an unreadable report only drops the per-head view
    history = json.loads(controller.public_store.read_bytes(f"dashboard/models/{slug}.json"))
    assert [(e["status"], e["heads"]) for e in history["queue"]] == [("evaluating", [])]
    assert {m.arm for m in result.measurements} == {"candidate", "public"}
    assert all(m.request_steps == (4,) * 40 for m in result.measurements)
    assert None not in launched and len(launched) == 2
    # Equal steps on every prompt: measured, but no improvement.
    assert score_evidence(j, result).reason == "insufficient_confident_improvement"
    # Once a head has won, the worker leaves the public head out: the winner is the only bar.
    won = j.model_copy(update={"incumbent_artifact": public, "incumbent_url": j.public_url})
    result = asyncio.run(run_job(won, tmp_path / "worker-won", allow_file=True))
    assert [m.arm for m in result.measurements] == ["incumbent", "candidate"]
    assert not (tmp_path / "worker-won" / "public.tar.gz").exists()
    assert score_evidence(won, result).reason == "insufficient_confident_improvement"


def test_local_full_run_refuses_the_public_head_beside_a_winner(tmp_path):
    from evaluation.runner import EvaluationRun

    run = dict(target=target(), draft_head=tmp_path, output_dir=tmp_path, mode="full")
    EvaluationRun(**run, public_head=tmp_path)
    EvaluationRun(**run, incumbent_head=tmp_path)
    with pytest.raises(ValueError, match="winner only"):
        EvaluationRun(**run, public_head=tmp_path, incumbent_head=tmp_path)


def test_local_run_against_the_winner_gives_the_verdict_but_smoke_runs_do_not(tmp_path, pod):
    from evaluation.runner import evaluate

    head, snapshot, _ = pod

    def run(**kwargs):
        return asyncio.run(
            evaluate(
                target(),
                head,
                tmp_path / "logs",
                incumbent_checkpoint=head,
                target_path=snapshot,
                mode="full",
                **kwargs,
            )
        )

    report = run()
    assert report.assessment == "passes_local_checks" and report.decision.outcome == "won"
    assert [m.arm for m in report.measurements] == ["candidate", "incumbent"]
    assert report.lower_gain == pytest.approx(1.25) and report.score == pytest.approx(2.0)
    smoke = run(size="smoke")
    assert smoke.assessment == "head_measured" and smoke.lower_gain is smoke.decision is None
