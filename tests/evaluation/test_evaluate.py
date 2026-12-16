import asyncio
from contextlib import asynccontextmanager

import pytest

from evaluation.runner import evaluate
from tests.factories import target


def test_failed_local_run_retains_partial_evidence_without_score(tmp_path, pod, monkeypatch):
    head, snapshot, calls = pod
    original = __import__("evaluation.measurement", fromlist=["launch_server"]).launch_server

    @asynccontextmanager
    async def failing(config, draft, *args, **kwargs):
        if draft is not None:
            raise RuntimeError("engine failed")
        async with original(config, draft, *args, **kwargs) as engine:
            yield engine

    monkeypatch.setattr("evaluation.measurement.launch_server", failing)
    report = asyncio.run(evaluate(target(), head, tmp_path / "logs"))
    assert report.status == "inconclusive"
    assert report.assessment == "inconclusive"
    assert report.score is None
    assert report.error_code == "RuntimeError"
    assert len(report.reference_before) == 2
    assert report.timings is not None


def test_expired_measurement_budget_saves_inconclusive_evidence_without_launching(tmp_path, pod):
    import time

    from evaluation.measurement import measure_configurations

    head, snapshot, calls = pod
    result = asyncio.run(
        measure_configurations(
            target(),
            {"target": None, "candidate": head},
            tmp_path / "logs",
            time.time() - 1,
            "seed",
        )
    )
    assert result.status == "inconclusive"
    assert result.error_code == "TimeoutError"
    assert calls == []


def test_local_head_is_frozen_while_training_can_update_original_export(tmp_path, pod, monkeypatch):
    import struct

    from shared.checkpoints import sha256_file

    head, snapshot, calls = pod
    original_hash = sha256_file(head / "model.safetensors")
    module = __import__("evaluation.measurement", fromlist=["launch_server"])
    original = module.launch_server
    loaded_hashes = []

    @asynccontextmanager
    async def training(config, draft, *args, **kwargs):
        if draft is not None:
            loaded_hashes.append(sha256_file(draft / "model.safetensors"))
            tensor = head / "model.safetensors"
            data = tensor.read_bytes()
            tensor.write_bytes(data[:-8] + struct.pack("<ff", 1, 1))
        async with original(config, draft, *args, **kwargs) as engine:
            yield engine

    monkeypatch.setattr(module, "launch_server", training)
    report = asyncio.run(evaluate(target(), head, tmp_path / "logs"))
    assert report.status == "complete"
    assert loaded_hashes == [original_hash] * 6  # including the warm-up engine


def test_both_reference_engines_run_every_workload_untimed_before_their_anchors(
    tmp_path, pod, monkeypatch
):
    head, snapshot, calls = pod
    original = __import__("evaluation.measurement", fromlist=["launch_server"]).launch_server
    seen = []

    @asynccontextmanager
    async def recording(config, draft, log_path, *args, **kwargs):
        async with original(config, draft, log_path, *args, **kwargs) as engine:
            measure = engine.measure

            async def record(workload, repeat, arm):
                seen.append((log_path.name, workload.name))
                return await measure(workload, repeat, arm)

            engine.measure = record
            yield engine

    monkeypatch.setattr("evaluation.measurement.launch_server", recording)
    report = asyncio.run(evaluate(target(), head, tmp_path / "logs"))
    names = [w.name for w in target().workloads]
    assert [w for log, w in seen if log == "reference-before.log"] == names + names
    assert [w for log, w in seen if log == "reference-after.log"] == names + names
    assert len(report.reference_before) == len(names)
    assert len(report.measurements) == 2 * target().policy.repeats * len(names)


def recording_engines(monkeypatch, seen, speeds=None):
    original = __import__("evaluation.measurement", fromlist=["launch_server"]).launch_server

    @asynccontextmanager
    async def recording(config, draft, log_path, *args, **kwargs):
        async with original(config, draft, log_path, *args, **kwargs) as engine:
            measure = engine.measure

            async def record(workload, repeat, arm):
                seen.append((log_path.name, draft is None, arm, workload.name))
                result = await measure(workload, repeat, arm)
                if speeds and arm in speeds:
                    result = result.model_copy(
                        update={"elapsed_seconds": result.output_tokens / speeds[arm]}
                    )
                return result

            engine.measure = record
            yield engine

    monkeypatch.setattr("evaluation.measurement.launch_server", recording)


def test_compare_mode_warms_up_the_head_then_alternates_the_two_heads(tmp_path, pod, monkeypatch):
    from tests.factories import make_checkpoint

    head, snapshot, calls = pod
    winner = make_checkpoint(tmp_path / "winner")
    seen = []
    recording_engines(monkeypatch, seen)
    report = asyncio.run(
        evaluate(target(), head, tmp_path / "logs", incumbent_checkpoint=winner, mode="compare")
    )
    names = [w.name for w in target().workloads]
    repeats = target().policy.repeats
    # Both heads share one config, so one warm-up engine compiles for both.
    warmup = [(log, no_head, w) for log, no_head, arm, w in seen if log.startswith("warmup")]
    assert warmup == [("warmup-candidate.log", False, w) for w in names]
    engines = list(dict.fromkeys(log for log, *_ in seen))
    expected = ["warmup-candidate.log"]
    for r in range(repeats):
        pair = [f"{r}-candidate.log", f"{r}-incumbent.log"]
        expected += pair if r % 2 == 0 else pair[::-1]
    assert engines == expected
    assert {m.arm for m in report.measurements} == {"candidate", "incumbent"}
    assert len(report.measurements) == 2 * repeats * len(names)
    assert report.reference_before == () and report.reference_after == ()
    assert report.timings.warmup_seconds is not None
    assert report.status == "complete" and report.decision is None
    assert report.assessment == "passes_local_checks"
    assert report.score == pytest.approx(20 / 19) and report.lower_gain == pytest.approx(20 / 19)
    assert report.threshold == 1 and report.required_score == pytest.approx(1.015)
    assert set(report.head_metrics) == set(report.incumbent_metrics) == set(names)
    assert report.incumbent_metrics["low"].throughput_tps == pytest.approx(19)


def test_compare_mode_fails_a_head_that_is_not_clearly_faster_than_the_winner(
    tmp_path, pod, monkeypatch
):
    from tests.factories import make_checkpoint

    head, snapshot, calls = pod
    recording_engines(monkeypatch, [], speeds={"incumbent": 19.9})
    report = asyncio.run(
        evaluate(
            target(),
            head,
            tmp_path / "logs",
            incumbent_checkpoint=make_checkpoint(tmp_path / "winner"),
            mode="compare",
        )
    )
    assert report.score == pytest.approx(20 / 19.9)
    assert report.assessment == "fails_local_checks"


def test_compare_mode_needs_the_winner_head_and_no_public_reference(tmp_path):
    from pydantic import ValidationError

    from evaluation.runner import EvaluationRun

    head = tmp_path / "head"
    with pytest.raises(ValidationError, match="winner head"):
        EvaluationRun(target=target(), draft_head=head, mode="compare", output_dir=tmp_path)
    with pytest.raises(ValidationError, match="public reference"):
        EvaluationRun(
            target=target(),
            draft_head=head,
            incumbent_head=head,
            public_head=head,
            mode="compare",
            output_dir=tmp_path,
        )


def real_competition():
    import json
    from pathlib import Path

    from shared.targets import TargetConfig, merge

    folder = Path(__file__).resolve().parents[2] / "competitions"
    shared = json.loads((folder / "shared.json").read_text())
    own = json.loads((folder / "qwen4-35b-a3b-nvfp4.json").read_text())
    return TargetConfig.model_validate(merge(shared, own))


def test_light_and_smoke_sizes_shrink_requests_but_keep_concurrency():
    from evaluation.runner import sized

    real = real_competition()
    assert sized(real, "full") is real
    light, smoke = sized(real, "light"), sized(real, "smoke")
    shape = [(w.name, w.concurrency, w.requests) for w in light.workloads]
    assert shape == [("low", 1, 16), ("medium", 8, 64), ("high", 32, 256)]
    assert [w.requests for w in smoke.workloads] == [4, 8, 32]
    assert [w.concurrency for w in smoke.workloads] == [1, 8, 32]
    assert (light.policy.repeats, smoke.policy.repeats) == (3, 1)
    assert [w.output_tokens for w in light.workloads] == [w.output_tokens for w in real.workloads]


def test_smoke_compare_reports_numbers_without_a_verdict(tmp_path, pod, monkeypatch):
    from evaluation.runner import sized
    from tests.factories import make_checkpoint

    head, snapshot, calls = pod
    seen = []
    recording_engines(monkeypatch, seen)
    smoke = sized(target(), "smoke")
    report = asyncio.run(
        evaluate(
            smoke,
            head,
            tmp_path / "logs",
            incumbent_checkpoint=make_checkpoint(tmp_path / "winner"),
            mode="compare",
        )
    )
    assert list(dict.fromkeys(log for log, *_ in seen)) == [
        "warmup-candidate.log",
        "0-candidate.log",
        "0-incumbent.log",
    ]
    assert report.status == "complete" and report.assessment == "head_measured"
    assert report.score is None and report.decision is None
    assert set(report.head_metrics) == set(report.incumbent_metrics) == {"low", "high"}


def test_smoke_full_mode_reports_numbers_without_scoring(tmp_path, pod):
    from evaluation.runner import sized

    head, snapshot, calls = pod
    report = asyncio.run(evaluate(sized(target(), "smoke"), head, tmp_path / "logs"))
    assert report.status == "complete" and report.assessment == "head_measured"
    assert report.score is None and report.decision is None


def compiling_engines(monkeypatch, compiles):
    """Engines whose pass adds a kernel cache file; compiles maps (log, workload) to a count."""
    files = set()
    monkeypatch.setattr("evaluation.measurement.kernel_files", lambda: set(files))
    original = __import__("evaluation.measurement", fromlist=["launch_server"]).launch_server

    @asynccontextmanager
    async def server(config, draft, log_path, *args, **kwargs):
        async with original(config, draft, log_path, *args, **kwargs) as engine:
            measure = engine.measure

            async def compiling(workload, repeat, arm):
                key = (log_path.name, workload.name)
                if compiles.get(key):
                    compiles[key] -= 1
                    files.add(f"{key}-{len(files)}")
                return await measure(workload, repeat, arm)

            engine.measure = compiling
            yield engine

    monkeypatch.setattr("evaluation.measurement.launch_server", server)


def test_a_timed_pass_that_compiles_is_run_again_once(tmp_path, pod, monkeypatch):
    head, snapshot, calls = pod
    seen = []
    recording_engines(monkeypatch, seen)
    compiling_engines(monkeypatch, {("0-candidate.log", "low"): 1})
    report = asyncio.run(evaluate(target(), head, tmp_path / "logs"))
    assert report.status == "complete"
    assert seen.count(("0-candidate.log", False, "candidate", "low")) == 2
    assert len(report.measurements) == 2 * target().policy.repeats * 2
    (retries,) = (tmp_path / "logs").rglob("compile-retries.log")
    assert retries.read_text().startswith("0-candidate low:")


def test_a_pass_that_compiles_again_on_its_rerun_is_inconclusive(tmp_path, pod, monkeypatch):
    head, snapshot, calls = pod
    # One compilation can happen in the untimed symmetric warm-up; both timed
    # passes must still compile for the session to become inconclusive.
    compiling_engines(monkeypatch, {("reference-after.log", "high"): 3})
    report = asyncio.run(evaluate(target(), head, tmp_path / "logs"))
    assert report.status == "inconclusive"
    assert report.error_code == "KernelsStillCompiling"


def test_each_head_architecture_gets_its_own_warm_up_engine(tmp_path, pod, monkeypatch):
    import json

    from tests.factories import make_checkpoint

    head, snapshot, calls = pod
    winner = make_checkpoint(tmp_path / "winner")
    config = json.loads((winner / "config.json").read_text())
    config["num_hidden_layers"] = 2
    (winner / "config.json").write_text(json.dumps(config))
    seen = []
    recording_engines(monkeypatch, seen)
    report = asyncio.run(
        evaluate(target(), head, tmp_path / "logs", incumbent_checkpoint=winner, mode="compare")
    )
    assert report.status == "complete"
    engines = list(dict.fromkeys(log for log, *_ in seen))
    assert engines[:2] == ["warmup-candidate.log", "warmup-incumbent.log"]
