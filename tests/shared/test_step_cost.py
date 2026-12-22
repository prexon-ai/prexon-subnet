"""Step costs: pricing head layouts, admitting the layouts a table prices, and scoring
acceptance divided by step cost."""

import asyncio
import copy
import json
import math
import struct
from pathlib import Path

import pytest

from evaluation.scoring import score_benchmark
from evaluation.sglang import server_command
from shared.checkpoints import sha256_file, validate_checkpoint
from shared.contracts import CheckpointSchema, TensorSpec
from shared.step_cost import head_cost
from shared.targets import StepCostTable, load_competitions
from tests.factories import job, steps_result, target

# A tiny base head and a table pricing a few layouts around it.
BASE = {
    "architectures": ["DFlash2DraftModel"],
    "hidden_size": 8,
    "vocab_size": 8,
    "head_dim": 2,
    "num_hidden_layers": 1,
    "max_window_layers": 1,
    "intermediate_size": 8,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "layer_types": ["sliding_attention"],
    "use_sliding_window": True,
    "sliding_window": 16,
    "rms_norm_eps": 1e-6,
    "block_size": 4,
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
TABLE = StepCostTable(
    version="test",
    levels=(1, 24),
    weights=(1, 1),
    base={
        "block_size": 4,
        "num_hidden_layers": 1,
        "intermediate_size": 8,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
    },
    blocks={2: (0.5, 0.5), 4: (1, 1)},
    layers={1: (1, 1), 2: (1.2, 1.1)},
    width_per_million=(0, 0),
    intermediate_size=(4, 16),
    attention_heads=(2, 4),
    key_value_heads=(1, 2),
    max_target_layer_ids=3,
    target_layers=8,
)


def layout(config):
    """The tensors a head with this config must hold."""
    h, d, i = config["hidden_size"], config["head_dim"], config["intermediate_size"]
    q, kv = config["num_attention_heads"] * d, config["num_key_value_heads"] * d
    tensors = {
        "fc.weight": [h, h * len(config["dflash_config"]["target_layer_ids"])],
        "norm.weight": [h],
    }
    for n in range(config["num_hidden_layers"]):
        tensors |= {
            f"layers.{n}.input_layernorm.weight": [h],
            f"layers.{n}.mlp.gate_proj.weight": [i, h],
            f"layers.{n}.mlp.up_proj.weight": [i, h],
            f"layers.{n}.mlp.down_proj.weight": [h, i],
            f"layers.{n}.self_attn.q_proj.weight": [q, h],
            f"layers.{n}.self_attn.o_proj.weight": [h, q],
            f"layers.{n}.self_attn.k_proj.weight": [kv, h],
            f"layers.{n}.self_attn.v_proj.weight": [kv, h],
        }
    return tensors


def write_head(path, config, tensors=None):
    path.mkdir()
    (path / "config.json").write_text(json.dumps(config))
    header, offset = {}, 0
    for name, shape in (tensors or layout(config)).items():
        size = 4 * math.prod(shape)
        header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [offset, offset + size]}
        offset += size
    data = json.dumps(header).encode()
    (path / "model.safetensors").write_bytes(struct.pack("<Q", len(data)) + data + b"\0" * offset)
    return path


def head(block=4, layers=1, inter=8, heads=2, kv=1, kind="sliding_attention", **dflash):
    c = copy.deepcopy(BASE)
    c["block_size"] = c["dflash_config"]["block_size"] = block
    c.update(
        num_hidden_layers=layers,
        max_window_layers=layers,
        intermediate_size=inter,
        num_attention_heads=heads,
        num_key_value_heads=kv,
        layer_types=[kind] * layers,
        use_sliding_window=kind == "sliding_attention",
    )
    c["dflash_config"].update(dflash)
    return c


@pytest.fixture
def schema(tmp_path):
    base = write_head(tmp_path / "base", BASE)
    tensors = {k: TensorSpec(dtype="F32", shape=tuple(v)) for k, v in layout(BASE).items()}
    return CheckpointSchema(
        config_sha256=sha256_file(base / "config.json"), tensors=tensors, config=BASE
    )


def public_layout(block=8, layers=5, inter=6144, heads=16, kv=2):
    return {
        "hidden_size": 2048,
        "head_dim": 128,
        "num_hidden_layers": layers,
        "intermediate_size": inter,
        "num_attention_heads": heads,
        "num_key_value_heads": kv,
        "dflash_config": {"block_size": block, "target_layer_ids": [19, 23, 27, 31, 35]},
    }


def test_the_competition_table_prices_the_public_layout_at_one(monkeypatch):
    monkeypatch.setattr(
        "shared.targets.COMPETITIONS_DIR", Path(__file__).parents[2] / "competitions"
    )
    (competition,) = [t for t in load_competitions() if t.step_costs]
    table = competition.step_costs
    assert head_cost(table, public_layout()).cost == 1
    # Measured: a deeper head costs more, a smaller block less; the block's cost is lumpy.
    assert head_cost(table, public_layout(block=12, layers=8, inter=8192)).cost == pytest.approx(
        1.276, abs=0.002
    )
    assert head_cost(table, public_layout(block=2, layers=16)).cost == pytest.approx(
        0.622, abs=0.002
    )
    assert head_cost(table, public_layout(layers=2)).cost == pytest.approx(0.977, abs=0.002)


def test_the_draft_cost_grows_with_the_square_root_of_the_block_cost():
    cost = head_cost(TABLE, head(block=2, layers=2))
    # block 0.5; draft 1.2 then 1.1 at the base block: 0.5 + 0.2 * sqrt(0.5), 0.5 + 0.1 * sqrt(0.5)
    factors = (0.5 + 0.2 * math.sqrt(0.5), 0.5 + 0.1 * math.sqrt(0.5))
    assert cost.factors == pytest.approx(factors)
    assert cost.cost == pytest.approx(math.sqrt(factors[0] * factors[1]))


@pytest.mark.parametrize(
    "config",
    [
        head(block=3),
        head(layers=3),
        head(inter=32),
        head(heads=8),
        head(heads=3, kv=2),
        head(target_layer_ids=[0, 8]),
        head(target_layer_ids=[1, 0]),
        head(target_layer_ids=[0, 1, 2, 3]),
        head(block=True),
        head(block=4.0),
    ],
)
def test_a_layout_outside_the_table_has_no_price(config):
    with pytest.raises(ValueError, match="cost table|integers"):
        head_cost(TABLE, config)


@pytest.mark.parametrize(
    "config",
    [
        head(block=2),
        head(layers=2),
        head(inter=16, heads=4, kv=2),
        head(kind="full_attention"),
        head(target_layer_ids=[2, 4, 6]),
    ],
)
def test_a_head_may_change_the_layout_fields_the_table_prices(tmp_path, schema, config):
    path = write_head(tmp_path / "head", config)
    validate_checkpoint(path, 1 << 20, schemas=(schema,), step_costs=TABLE)
    with pytest.raises(ValueError, match="qualified schema"):
        validate_checkpoint(path, 1 << 20, schemas=(schema,))  # no table: the base layout only


def test_the_base_layout_still_matches_its_exact_schema(tmp_path, schema):
    path = write_head(tmp_path / "head", BASE)
    validate_checkpoint(path, 1 << 20, schemas=(schema,))


def test_kv_heads_change_the_attention_shapes(tmp_path, schema):
    config = head(heads=2, kv=2)
    path = write_head(tmp_path / "head", config)
    validate_checkpoint(path, 1 << 20, schemas=(schema,), step_costs=TABLE)


@pytest.mark.parametrize(
    ("config", "tensors"),
    [
        (head(layers=2), layout(head(layers=1))),  # a second layer without its weights
        (head(inter=16), layout(head(inter=8))),  # wider MLP, old weight shapes
        (head(target_layer_ids=[2, 4, 6]), layout(BASE)),  # three layers read, old fc
        (head(block=3), None),  # a block size the table does not price
        ({**head(), "rms_norm_eps": 1e-5}, None),  # a field heads may not change
        ({**head(), "extra": 1}, None),
        ({**head(layers=2), "layer_types": ["sliding_attention", "full_attention"]}, None),
        ({**head(), "use_sliding_window": False}, None),
        ({**head(layers=2), "max_window_layers": 1}, None),
        ({**head(block=2), "block_size": 4}, None),  # the two block sizes disagree
        (head(), {**layout(BASE), "extra.weight": [1]}),
    ],
)
def test_a_head_may_not_change_anything_else(tmp_path, schema, config, tensors):
    path = write_head(tmp_path / "head", config, tensors)
    with pytest.raises(ValueError, match="qualified schema"):
        validate_checkpoint(path, 1 << 20, schemas=(schema,), step_costs=TABLE)


def priced(t=None):
    return (t or target()).model_copy(update={"step_costs": TABLE})


def costed(result, **costs):
    measurements = tuple(
        m.model_copy(update={"step_cost": costs[m.arm]}) for m in result.measurements
    )
    return result.model_copy(update={"measurements": measurements})


def test_a_score_is_acceptance_divided_by_step_cost():
    j = job(priced())
    requests = j.target.workloads[0].requests
    result = steps_result(j, candidate=[4] * requests, public=[4] * requests)
    # The same steps on a cheaper head win; on a dearer one they lose.
    cheaper = score_benchmark(
        j.target, costed(result, candidate=0.5, public=1), ("candidate", "public")
    )
    assert cheaper.outcome == "won" and cheaper.lower_gain == pytest.approx(2)
    assert cheaper.score == pytest.approx(2 / 0.5) and cheaper.threshold == pytest.approx(2)
    assert cheaper.step_cost == 0.5
    dearer = score_benchmark(
        j.target, costed(result, candidate=1.2, public=1), ("candidate", "public")
    )
    assert dearer.outcome == "lost" and dearer.lower_gain == pytest.approx(1 / 1.2)
    # Half the steps at 1.9 times the cost still wins, by 2 / 1.9.
    faster = steps_result(j, candidate=[2] * requests, public=[4] * requests)
    decision = score_benchmark(
        j.target, costed(faster, candidate=1.9, public=1), ("candidate", "public")
    )
    assert decision.outcome == "won" and decision.lower_gain == pytest.approx(2 / 1.9)


def test_a_measurement_without_its_step_cost_is_inconclusive():
    j = job(priced())
    requests = j.target.workloads[0].requests
    result = steps_result(j, candidate=[2] * requests, public=[4] * requests)
    decision = score_benchmark(j.target, result, ("candidate", "public"))
    assert decision.outcome == "inconclusive" and decision.reason == "missing_measurement"


def test_without_a_table_costs_are_one_and_absent():
    j = job()
    requests = j.target.workloads[0].requests
    result = steps_result(j, candidate=[2] * requests, public=[4] * requests)
    decision = score_benchmark(j.target, result, ("candidate", "public"))
    assert decision.score == 4 and decision.step_cost is None
    assert "step_cost" not in decision.model_dump()  # earlier records keep their hashes
    assert "step_costs" not in j.target.model_dump()


def test_with_a_table_each_head_sets_its_own_block_size(tmp_path):
    assert "--speculative-num-draft-tokens" in server_command(target(), 30000, tmp_path)
    assert "--speculative-num-draft-tokens" not in server_command(priced(), 30000, tmp_path)


def test_each_measurement_carries_its_heads_step_cost(tmp_path, pod):
    from evaluation.runner import evaluate

    _, snapshot, _ = pod
    candidate = write_head(tmp_path / "candidate", head(block=2))
    public = write_head(tmp_path / "public", BASE)
    report = asyncio.run(
        evaluate(
            priced(),
            candidate,
            tmp_path / "logs",
            public_checkpoint=public,
            target_path=snapshot,
            mode="full",
        )
    )
    costs = {m.arm: (m.step_cost, m.step_cost_factors) for m in report.measurements}
    assert costs == {"candidate": (0.5, (0.5, 0.5)), "public": (1, (1, 1))}
    assert report.decision.step_cost == 0.5 and report.decision.outcome == "won"
