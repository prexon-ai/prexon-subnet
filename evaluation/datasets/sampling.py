"""Seeded random prompts from pinned datasets, and immutable request plans."""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Iterator
from fractions import Fraction
from itertools import accumulate
from pathlib import Path
from typing import Any

from evaluation.datasets import conversations, draws
from shared import targets
from shared.datasets import (
    DatasetEvidence,
    Prompt,
    PromptOrigin,
    RoundPlan,
    SelectedWorkload,
)
from shared.targets import ANY_LENGTH, DatasetPool, LengthBucket, TargetConfig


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
# Conversation turns past this many characters per token of the longest shelf never fit.
CHARS_PER_TOKEN = 4
# When a pool's drawn files run out of usable rows, a round reads up to this many more.
MORE_FILES = 4


def _number(text: str) -> int:
    return int(hashlib.sha256(text.encode()).hexdigest(), 16)


def _rows(
    files: list[tuple[str, Path]],
    read: Callable[[Path, int], list[Any]],
    domain: str,
    more: Iterable[tuple[str, Path]] = (),
    full: Collection[str] = (),
) -> Iterator[tuple[str, int, Any]]:
    """Each file's rows in seeded order, the files taking turns so a round mixes them; then,
    only if those run out, the rows of `more` files, fetched one at a time. A file stops
    as soon as the caller puts it in `full`."""

    def one(file: str, path: Path) -> Iterator[tuple[str, int, Any]]:
        sizes = draws.group_sizes(path)
        offsets = list(accumulate(sizes, initial=0))
        for group in indices(len(sizes), len(sizes), f"{domain}:{file}:groups"):
            texts = read(path, group)
            for i in indices(len(texts), len(texts), f"{domain}:{file}:{group}"):
                if file in full:
                    return
                yield file, offsets[group] + i, texts[i]

    streams = [one(file, path) for file, path in files]
    while streams:
        for stream in list(streams):
            item = next(stream, None)
            if item is None:
                streams.remove(stream)
            else:
                yield item
    for file, path in more:
        yield from one(file, path)


def pool_columns(pool: DatasetPool) -> list[str]:
    extra = [pool.tools_column, pool.template_column, *pool.exclude]
    return list(dict.fromkeys([pool.column, *(c for c in extra if c)]))


def _reader(pool: DatasetPool) -> Callable[[Path, int], list[Any]]:
    if pool.format == "text":
        return lambda path, group: draws.read_group(path, group, pool.column)
    columns = pool_columns(pool)
    return lambda path, group: draws.read_records(path, group, columns)


def usable(
    pool: DatasetPool, record: dict[str, Any], longest: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[int]] | None:
    """A conversation row as chat messages, its tools and the turns a prompt may end at
    (those short enough to fit `longest` tokens); None for rows never drawn."""
    if any(record.get(column) in values for column, values in pool.exclude.items()):
        return None
    try:
        if pool.format == "question":
            text = record.get(pool.column)
            conversation = [{"role": "user", "content": text if isinstance(text, str) else ""}]
        else:
            conversation = conversations.messages(record.get(pool.column))
        tools = conversations.tools(record.get(pool.tools_column)) if pool.tools_column else []
    except conversations.Unusable:
        return None
    budget = CHARS_PER_TOKEN * longest - len(json.dumps(tools))
    lengths = list(accumulate(len(m["content"]) for m in conversation))
    points = [i for i in conversations.cut_points(conversation) if lengths[i] <= budget]
    return (conversation, tools, points) if points else None


def template_key(pool: DatasetPool, record: dict[str, Any], conversation: list[Any]) -> str:
    value = record.get(pool.template_column) if pool.template_column else None
    return conversations.template(conversation, value)


def _conversation(
    pool: DatasetPool, record: dict[str, Any], tag: str, counts: dict[str, int], longest: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int] | None:
    """One prompt's messages from a conversation row, its tools and the turn it ends at;
    None for rows never drawn or, for common templates, not drawn this time."""
    found = usable(pool, record, longest)
    if found is None:
        return None
    conversation, tools, points = found
    if pool.template_cap:
        count = counts.get(template_key(pool, record, conversation), 0)
        # A template with more rows than the cap is drawn in proportion cap/count.
        if count > pool.template_cap and _number(f"{tag}:template") % count >= pool.template_cap:
            return None
    turn = points[_number(f"{tag}:turn") % len(points)]
    return conversation[: turn + 1], tools, turn


def _draw(
    target: TargetConfig,
    pool: DatasetPool,
    files: list[tuple[str, Path]],
    needed: dict[str, int],
    tokenizer: Any,
    domain: str,
    counts: dict[str, int],
    more: Iterable[tuple[str, Path]] = (),
) -> list[Prompt]:
    """Distinct prompts from random rows of one pool, until each length shelf is full."""
    policy = target.datasets
    assert policy is not None
    buckets = policy.buckets if pool.format == "text" else (any_length(target),)
    left = dict(needed)
    found: list[Prompt] = []
    seen: set[str] = set()
    share = -(-sum(needed.values()) // pool.files_per_round) if pool.even_files else 0
    taken: Counter[str] = Counter()
    full: set[str] = set()
    for file, row, record in _rows(files, _reader(pool), domain, more, full):
        shelves = [b for b in buckets if left.get(b.name)]
        if not shelves:
            break
        tag = f"{domain}:{file}:{row}"
        kwargs: dict[str, Any] = dict(policy.chat_template_kwargs)
        request = turn = 0
        if pool.format == "text":
            text = record
            if len(text) > LONGEST_TEXT or not draws.keep(text, pool.filter):
                continue
            requests = policy.requests[pool.request_list or pool.category]
            request = _number(tag) % len(requests)
            body = f"```\n{text}\n```" if pool.filter == "code" else text
            # Users paste first and then ask about "the above text".
            above = re.search(r"\babove\b", requests[request], re.I)
            content = (
                f"{body}\n\n{requests[request]}" if above else f"{requests[request]}\n\n{body}"
            )
            if len(content.encode()) + TEMPLATE_SLACK < min(b.min_tokens for b in shelves):
                continue
            messages: list[dict[str, Any]] = [{"role": "user", "content": content}]
        else:
            built = _conversation(pool, record, tag, counts, policy.longest())
            if built is None:
                continue
            messages, tools, turn = built
            if tools:
                kwargs["tools"] = tools
        reasoning = ""
        if pool.reasoning:
            reasoning = pool.reasoning[_number(f"{tag}:reasoning") % len(pool.reasoning)]
            kwargs["reasoning_effort"] = reasoning
        try:
            ids = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=False,
                **kwargs,
            )
        except Exception:
            if pool.format == "text":
                raise
            continue  # a conversation the chat template rejects
        shelf = next((b for b in shelves if b.min_tokens <= len(ids) <= b.max_tokens), None)
        if shelf is None:
            continue
        prompt = Prompt(
            category=pool.category,
            bucket=shelf.name,
            input_ids=tuple(ids),
            origin=PromptOrigin(
                repo_id=pool.repo_id,
                revision=pool.revision,
                file=file,
                row=row,
                request=request,
                turn=turn,
                reasoning=reasoning,
            ),
        )
        if prompt.identity in seen:
            continue
        seen.add(prompt.identity)
        left[shelf.name] -= 1
        found.append(prompt)
        taken[file] += 1
        if taken[file] == share:
            full.add(file)
    short = sorted(name for name, count in left.items() if count)
    if short:
        raise ValueError(
            f"Insufficient distinct prompts in dataset stratum {pool.category}/{short[0]}"
        )
    return found


def any_length(target: TargetConfig) -> LengthBucket:
    """The shelf of conversations and questions: any length up to the longest bucket's."""
    assert target.datasets is not None
    return LengthBucket(name=ANY_LENGTH, min_tokens=1, max_tokens=target.datasets.longest())


def template_counts(pool: DatasetPool) -> dict[str, int]:
    """How many rows share each common template (competitions/templates/<category>.json)."""
    if pool.templates is None:
        return {}
    data = (targets.COMPETITIONS_DIR / "templates" / f"{pool.category}.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != pool.templates:
        raise ValueError(f"Template counts of {pool.category} do not match their hash")
    table = json.loads(data)
    if table["cap"] != pool.template_cap:
        raise ValueError(f"Template counts of {pool.category} were made for another cap")
    counts: dict[str, int] = table["counts"]
    return counts


def families(target: TargetConfig, categories: list[str]) -> tuple[str, ...]:
    """Each prompt's family, from its pool, when the competition scores families."""
    assert target.datasets is not None
    family = {pool.category: pool.family for pool in target.datasets.pools}
    if not any(family.values()):
        return ()
    return tuple(family[c] or c for c in categories)


def source_files(target: TargetConfig, prompts: list[Prompt]) -> tuple[int, ...]:
    """Each prompt's source file as a number, when the competition's bound counts files."""
    if not target.policy.cluster_by_file:
        return ()
    keys = [(p.origin.repo_id, p.origin.file) for p in prompts]
    number = {key: i for i, key in enumerate(sorted(set(keys)))}
    return tuple(number[key] for key in keys)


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
    counts = {pool.category: template_counts(pool) for pool in policy.pools}
    cache.mkdir(parents=True, exist_ok=True)
    prompts: dict[str, Prompt] = {}
    drawn: dict[int, list[str]] = {}
    workloads = []
    with tempfile.TemporaryDirectory(prefix=".round-", dir=cache) as temporary:
        files: dict[str, list[tuple[str, Path]]] = {}
        spare: dict[str, list[str]] = {}
        for pool in policy.pools:
            listed = draws.list_files(pool, cache)
            # The same seeded order as drawing files_per_round alone, then the spare files.
            order = indices(
                len(listed),
                min(pool.files_per_round + MORE_FILES, len(listed)),
                f"{resolved_seed}:{pool.category}:files",
            )
            files[pool.category] = [
                (listed[i], draws.fetch(pool, listed[i], Path(temporary)))
                for i in order[: pool.files_per_round]
            ]
            spare[pool.category] = [listed[i] for i in order[pool.files_per_round :]]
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
                        target,
                        pool,
                        files[pool.category],
                        needed,
                        tokenizer,
                        domain,
                        counts[pool.category],
                        (
                            (file, draws.fetch(pool, file, Path(temporary)))
                            for file in spare[pool.category]
                        ),
                    ):
                        prompts[prompt.identity] = prompt
                        selected.append(prompt.identity)
                drawn[workload.requests] = selected
            selected = drawn[workload.requests]
            order = indices(
                len(selected), len(selected), f"{resolved_seed}:order:{workload.requests}"
            )
            prompt_ids = tuple(selected[i] for i in order)
            workloads.append(
                SelectedWorkload(
                    name=workload.name,
                    prompt_ids=prompt_ids,
                    families=families(target, [prompts[p].category for p in prompt_ids]),
                    files=source_files(target, [prompts[p] for p in prompt_ids]),
                )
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
        if selected.families != families(target, [p.category for p in records]):
            raise ValueError("Dataset prompt families mismatch")
        if selected.files != source_files(target, records):
            raise ValueError("Dataset prompt files mismatch")
        for record in records:
            shelves = (*policy.buckets, any_length(target))
            bucket = next((b for b in shelves if b.name == record.bucket), None)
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
        drawn = [c for c, n in sorted(categories.items()) for _ in range(n)]
        if Counter(selected.families) != Counter(families(target, drawn)):
            raise ValueError("Dataset evidence families mismatch")
        files = set(selected.files)
        if target.policy.cluster_by_file != bool(files) or (
            files
            and (
                len(selected.files) != workload.requests
                or files != set(range(len(files)))
                or len(files) < 2
            )
        ):
            raise ValueError("Dataset evidence files mismatch")
        if selection.category_counts[
            workload.name
        ] != expected_categories or selection.bucket_counts[workload.name] != {
            k: v for k, v in lengths.items() if v
        }:
            raise ValueError("Dataset evidence stratum counts mismatch")
