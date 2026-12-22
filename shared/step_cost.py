"""What one verify step of the target costs with a given draft head, relative to the public
head's layout. The table is measured once on the competition's hardware and frozen in its
settings, so sessions only measure acceptance and the cost never drifts between them."""

from __future__ import annotations

import math
from typing import Any

from shared.targets import FrozenModel, Positive, StepCostTable


class StepCost(FrozenModel):
    # The weighted geometric mean of `factors`: what a score is divided by.
    cost: Positive
    # Step cost at each level of the table.
    factors: tuple[Positive, ...]


def _between(points: dict[int, tuple[float, ...]], x: int, level: int) -> float:
    low = max(k for k in points if k <= x)
    high = min(k for k in points if k >= x)
    if low == high:
        return points[low][level]
    a, b = points[low][level], points[high][level]
    return a + (b - a) * (x - low) / (high - low)


def head_cost(table: StepCostTable, config: dict[str, Any]) -> StepCost:
    """Price a head from its config.json; a layout the table does not cover is rejected."""
    try:
        dflash = config["dflash_config"]
        block, layers = dflash["block_size"], config["num_hidden_layers"]
        inter, heads = config["intermediate_size"], config["num_attention_heads"]
        kv, ids = config["num_key_value_heads"], dflash["target_layer_ids"]
        hidden, head_dim = config["hidden_size"], config["head_dim"]
        numbers = (block, layers, inter, heads, kv, hidden, head_dim, *ids)
    except (KeyError, TypeError) as exc:
        raise ValueError("Head config lacks a priced field") from exc
    if not all(type(x) is int for x in numbers) or not isinstance(ids, list):
        raise ValueError("Head layout fields must be integers")
    in_range = (
        block in table.blocks
        and min(table.layers) <= layers <= max(table.layers)
        and table.intermediate_size[0] <= inter <= table.intermediate_size[1]
        and table.attention_heads[0] <= heads <= table.attention_heads[1]
        and table.key_value_heads[0] <= kv <= table.key_value_heads[1]
        and heads % kv == 0
        and 1 <= len(ids) <= table.max_target_layer_ids
        and ids == sorted(set(ids))
        and 0 <= ids[0]
        and ids[-1] < table.target_layers
    )
    if not in_range:
        raise ValueError("Head layout is outside the step cost table")

    def layer_parameters(i: int, h: int, k: int) -> int:  # attention and MLP weights
        return hidden * 2 * (h + k) * head_dim + 3 * hidden * i

    b = table.base
    extra = (
        layer_parameters(inter, heads, kv)
        - layer_parameters(b.intermediate_size, b.num_attention_heads, b.num_key_value_heads)
    ) / 1e6
    factors = []
    for level in range(len(table.levels)):
        step = table.blocks[block][level]
        draft = (
            _between(table.layers, layers, level) + layers * table.width_per_million[level] * extra
        )
        # Measured: the draft's extra time grows with the square root of the block's step time.
        factors.append(step + (draft - 1) * math.sqrt(step))
    if min(factors) <= 0:
        raise ValueError("Head layout is outside the step cost table")
    total = math.fsum(table.weights)
    cost = math.exp(
        math.fsum(w * math.log(f) for w, f in zip(table.weights, factors, strict=True)) / total
    )
    return StepCost(cost=cost, factors=tuple(factors))
