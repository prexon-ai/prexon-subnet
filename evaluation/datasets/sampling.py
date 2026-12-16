"""Seeded random prompts from pinned datasets, and immutable request plans."""

from __future__ import annotations

import hashlib
import json
import tempfile
from collections import Counter
from collections.abc import Iterator
from fractions import Fraction
from itertools import accumulate
from pathlib import Path
from typing import Any

from evaluation.datasets import draws
from shared.datasets import (
    DatasetEvidence,
    Prompt,
    PromptOrigin,
    RoundPlan,
    SelectedWorkload,
)
from shared.targets import DatasetPool, TargetConfig


def seed_digest(target: TargetConfig, seed: str) -> str:
    return hashlib.sha256(
        ("prexon-local-datasets-v1:" + target.identity + ":" + seed).encode()
    ).hexdigest()


def quotas(count: int, weights: dict[str, float]) -> dict[str, int]:
    exact = {k: count * Fraction(str(v)) for k, v in weights.items()}
    allocated = {k: int(value) for k, value in exact.items()}
    remaining = count - sum(allocated.values())
    order = sorted(exact, key=lambda k: (-(exact[k] - allocated[k]), k))
    for key in order[:remaining]:
        allocated[key] += 1
    return allocated


def allocation(requests: int, mix: dict[str, dict[str, float]]) -> dict[tuple[str, str], int]:
    """Prompts per (category, length bucket): the mix percentages of a workload's requests."""
    shelves = {
        f"{category}/{bucket}": percent / 100
        for category, lengths in mix.items()
        for bucket, percent in lengths.items()
    }
    counts = quotas(requests, shelves)
    return {
        (key.split("/")[0], key.split("/")[1]): count
        for key, count in sorted(counts.items())
        if count
    }


def indices(size: int, count: int, seed: str) -> list[int]:
    if count > size:
        raise ValueError("Insufficient distinct prompts in dataset stratum")
    # SHA-256 counter stream + partial Fisher-Yates: stable across Python RNG versions.
    swaps: dict[int, int] = {}
    result = []
    for i in range(count):
        remaining = size - i
        counter = 0
        limit = (1 << 256) - ((1 << 256) % remaining)
        while True:
            number = int.from_bytes(hashlib.sha256(f"{seed}:{i}:{counter}".encode()).digest())
            if number < limit:
                break
            counter += 1
        selected = number % remaining
        result.append(swaps.get(selected, selected))
        swaps[selected] = swaps.get(remaining - 1, remaining - 1)
    return result


# Room for the chat template around a message: its token count is at most its UTF-8 bytes
# plus this, so a row too short for every open shelf is skipped without tokenizing it.
TEMPLATE_SLACK = 256
# Rows longer than this many characters are past the longest shelf: never tokenized.
LONGEST_TEXT = 100_000


def _rows(
    files: list[tuple[str, Path]], column: str, domain: str
) -> Iterator[tuple[str, int, str]]:
    """Each file's rows in seeded order, the files taking turns so a round mixes them."""

    def one(file: str, path: Path) -> Iterator[tuple[str, int, str]]:
        sizes = draws.group_sizes(path)
        offsets = list(accumulate(sizes, initial=0))
        for group in indices(len(sizes), len(sizes), f"{domain}:{file}:groups"):
            texts = draws.read_group(path, group, column)
            for i in indices(len(texts), len(texts), f"{domain}:{file}:{group}"):
                yield file, offsets[group] + i, texts[i]

    streams = [one(file, path) for file, path in files]
    while streams:
        for stream in list(streams):
            item = next(stream, None)
            if item is None:
                streams.remove(stream)
            else:
                yield item


def _draw(
    target: TargetConfig,
    pool: DatasetPool,
    files: list[tuple[str, Path]],
    needed: dict[str, int],
    tokenizer: Any,
    domain: str,
) -> list[Prompt]:
    """Distinct prompts from random rows of one pool, until each length shelf is full."""
    policy = target.datasets
    assert policy is not None
    requests = policy.requests[pool.category]
    left = dict(needed)
    found: list[Prompt] = []
    seen: set[str] = set()
    for file, row, text in _rows(files, pool.column, domain):
        shelves = [b for b in policy.buckets if left.get(b.name)]
        if not shelves:
            break
        if len(text) > LONGEST_TEXT or not draws.keep(text, pool.filter):
            continue
        request = int(hashlib.sha256(f"{domain}:{file}:{row}".encode()).hexdigest(), 16) % len(
            requests
        )
        body = f"```\n{text}\n```" if pool.filter == "code" else text
        content = f"{requests[request]}\n\n{body}"
        if len(content.encode()) + TEMPLATE_SLACK < min(b.min_tokens for b in shelves):
            continue
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=False,
            **policy.chat_template_kwargs,
        )
        shelf = next((b for b in shelves if b.min_tokens <= len(ids) <= b.max_tokens), None)
        if shelf is None:
            continue
        prompt = Prompt(
            category=pool.category,
            bucket=shelf.name,
            input_ids=tuple(ids),
            origin=PromptOrigin(
                repo_id=pool.repo_id, revision=pool.revision, file=file, row=row, request=request
            ),
        )
        if prompt.identity in seen:
            continue
        seen.add(prompt.identity)
        left[shelf.name] -= 1
        found.append(prompt)
    short = sorted(name for name, count in left.items() if count)
    if short:
        raise ValueError(
            f"Insufficient distinct prompts in dataset stratum {pool.category}/{short[0]}"
        )
    return found


def select_round(target: TargetConfig, cache: Path, seed: str) -> RoundPlan:
    """A round's prompts: random rows of random files of each pool, picked by the seed.

    The same seed gives the same plan on any machine. Fetched files go to a temporary folder
    in the cache and are deleted once the plan is built.
    """
    policy = target.datasets
    if policy is None:
        raise ValueError("Target has no dataset configuration")
    resolved_seed = seed_digest(target, seed)
    tokenizer = draws.load_tokenizer(target)
    cache.mkdir(parents=True, exist_ok=True)
    prompts: dict[str, Prompt] = {}
    drawn: dict[int, list[str]] = {}
    workloads = []
    with tempfile.TemporaryDirectory(prefix=".round-", dir=cache) as temporary:
        files: dict[str, list[tuple[str, Path]]] = {}
        for pool in policy.pools:
            listed = draws.list_files(pool, cache)
            picks = indices(
                len(listed),
                min(pool.files_per_round, len(listed)),
                f"{resolved_seed}:{pool.category}:files",
            )
            files[pool.category] = [
                (listed[i], draws.fetch(pool, listed[i], Path(temporary))) for i in picks
            ]
        # Same request count shares the same sample at every concurrency/output budget.
        for workload in target.workloads:
            if workload.requests not in drawn:
                shelves = allocation(workload.requests, policy.mix)
                selected = []
                for pool in policy.pools:
                    needed = {b: n for (c, b), n in shelves.items() if c == pool.category}
                    if not needed:
                        continue
                    domain = f"{resolved_seed}:{workload.requests}:{pool.category}"
                    for prompt in _draw(
                        target, pool, files[pool.category], needed, tokenizer, domain
                    ):
                        prompts[prompt.identity] = prompt
                        selected.append(prompt.identity)
                drawn[workload.requests] = selected
            selected = drawn[workload.requests]
            order = indices(
                len(selected), len(selected), f"{resolved_seed}:order:{workload.requests}"
            )
            workloads.append(
                SelectedWorkload(name=workload.name, prompt_ids=tuple(selected[i] for i in order))
            )
    plan = RoundPlan(
        datasets=policy.digest,
        model_id=target.model_id,
        revision=target.revision,
        seed=resolved_seed,
        prompts=tuple(prompts[k] for k in sorted(prompts)),
        workloads=tuple(workloads),
    )
    validate_plan(target, plan, seed)
    return plan


def session_round(target: TargetConfig, cache: Path, published: bytes) -> tuple[str, RoundPlan]:
    """A finished session's prompts, from the file the validator published for it: drawn
    again with the session's seed, and checked against the plan the session used."""
    data = json.loads(published)
    if not isinstance(data, dict) or not isinstance(data.get("seed"), str) or "plan" not in data:
        raise ValueError("Not a session's prompts file")
    seed = data["seed"]
    plan = select_round(target, cache, seed)
    if plan.identity != data["plan"]:
        raise ValueError(
            "That session ran a different benchmark than this competition's current one"
        )
    return seed, plan


def validate_plan(target: TargetConfig, plan: RoundPlan, seed: str) -> None:
    policy = target.datasets
    if policy is None or (plan.datasets, plan.model_id, plan.revision, plan.seed) != (
        policy.digest,
        target.model_id,
        target.revision,
        seed_digest(target, seed),
    ):
        raise ValueError("Dataset plan identity/seed mismatch")
    lookup = {p.identity: p for p in plan.prompts}
    if len(lookup) != len(plan.prompts) or tuple(w.name for w in plan.workloads) != tuple(
        w.name for w in target.workloads
    ):
        raise ValueError("Duplicate prompts or unexpected dataset workloads")
    used: set[str] = set()
    for workload, selected in zip(target.workloads, plan.workloads, strict=True):
        if (
            len(selected.prompt_ids) != workload.requests
            or len(set(selected.prompt_ids)) != workload.requests
        ):
            raise ValueError("Dataset requests require distinct prompts without replacement")
        if set(selected.prompt_ids) - lookup.keys():
            raise ValueError("Missing dataset prompt")
        records = [lookup[p] for p in selected.prompt_ids]
        if Counter((p.category, p.bucket) for p in records) != allocation(
            workload.requests, policy.mix
        ):
            raise ValueError("Dataset category/length quota mismatch")
        for record in records:
            bucket = next((b for b in policy.buckets if b.name == record.bucket), None)
            if (
                bucket is None
                or not bucket.min_tokens <= len(record.input_ids) <= bucket.max_tokens
            ):
                raise ValueError("Dataset prompt length mismatch")
            if len(record.input_ids) + workload.output_tokens > target.context_length:
                raise ValueError("Dataset prompt exceeds input/output context budget")
        used.update(selected.prompt_ids)
    if used != lookup.keys():
        raise ValueError("Unexpected unused dataset prompts")


def materialize(target: TargetConfig, plan: RoundPlan, seed: str) -> TargetConfig:
    validate_plan(target, plan, seed)
    lookup = {p.identity: p.input_ids for p in plan.prompts}
    return target.model_copy(
        update={
            "workloads": tuple(
                workload.model_copy(
                    update={"input_ids": tuple(lookup[p] for p in selected.prompt_ids)}
                )
                for workload, selected in zip(target.workloads, plan.workloads, strict=True)
            )
        }
    )


def validate_selection(
    target: TargetConfig,
    selection: DatasetEvidence | None,
    *,
    seed: str | None = None,
) -> None:
    policy = target.datasets
    if policy is None:
        if selection is not None:
            raise ValueError("Unexpected dataset evidence")
        return
    if selection is None or selection.datasets != policy.digest:
        raise ValueError("Missing or mismatched dataset evidence")
    if seed is not None and selection.seed != seed_digest(target, seed):
        raise ValueError("Dataset evidence seed mismatch")
    if tuple(w.name for w in selection.workloads) != tuple(w.name for w in target.workloads):
        raise ValueError("Dataset evidence workloads mismatch")
    if set(selection.category_counts) != {w.name for w in target.workloads} or set(
        selection.bucket_counts
    ) != {w.name for w in target.workloads}:
        raise ValueError("Missing dataset stratum counts")
    for workload, selected in zip(target.workloads, selection.workloads, strict=True):
        if (
            len(selected.prompt_ids) != workload.requests
            or len(set(selected.prompt_ids)) != workload.requests
        ):
            raise ValueError("Incomplete or duplicated dataset evidence")
        shelves = allocation(workload.requests, policy.mix)
        categories: Counter[str] = Counter()
        lengths: Counter[str] = Counter()
        for (category, bucket), count in shelves.items():
            categories[category] += count
            lengths[bucket] += count
        expected_categories = dict(categories)
        if selection.category_counts[
            workload.name
        ] != expected_categories or selection.bucket_counts[workload.name] != {
            k: v for k, v in lengths.items() if v
        }:
            raise ValueError("Dataset evidence stratum counts mismatch")
