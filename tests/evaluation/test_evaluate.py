import asyncio
from contextlib import asynccontextmanager

import pytest

from evaluation.runner import evaluate
from tests.factories import target


def test_failed_local_run_retains_partial_evidence_without_score(tmp_path, pod, monkeypatch):
    head, snapshot, calls = pod

    @asynccontextmanager
    async def failing(config, draft, *args, **kwargs):
        raise RuntimeError("engine failed")
        yield

    monkeypatch.setattr("evaluation.measurement.launch_server", failing)
    report = asyncio.run(evaluate(target(), head, tmp_path / "logs"))
    assert report.status == "inconclusive"
    assert report.assessment == "inconclusive"
    assert report.score is None
    assert report.error_code == "RuntimeError"
    assert report.timings is not None


def test_expired_measurement_budget_saves_inconclusive_evidence_without_launching(tmp_path, pod):
    import time

    from evaluation.measurement import measure_configurations

    head, snapshot, calls = pod
    result = asyncio.run(
        measure_configurations(
            target(), {"candidate": head}, tmp_path / "logs", time.time() - 1, "seed"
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
        loaded_hashes.append(sha256_file(draft / "model.safetensors"))
        tensor = head / "model.safetensors"
        data = tensor.read_bytes()
        tensor.write_bytes(data[:-8] + struct.pack("<ff", 1, 1))
        async with original(config, draft, *args, **kwargs) as engine:
            yield engine

    monkeypatch.setattr(module, "launch_server", training)
    report = asyncio.run(evaluate(target(), head, tmp_path / "logs"))
    assert report.status == "complete" and report.assessment == "head_measured"
    assert loaded_hashes == [original_hash]


def test_full_mode_needs_one_reference_head(tmp_path):
    from pydantic import ValidationError

    from evaluation.runner import EvaluationRun

    head = tmp_path / "head"
    with pytest.raises(ValidationError, match="--public-head"):
        EvaluationRun(target=target(), draft_head=head, mode="full", output_dir=tmp_path)
    with pytest.raises(ValidationError, match="winner only"):
        EvaluationRun(
            target=target(),
            draft_head=head,
            incumbent_head=head,
            public_head=head,
            mode="full",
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
    assert shape == [("main", 24, 500)]
    assert [w.requests for w in smoke.workloads] == [24]
    assert [w.concurrency for w in smoke.workloads] == [24]
    assert [w.output_tokens for w in light.workloads] == [w.output_tokens for w in real.workloads]
