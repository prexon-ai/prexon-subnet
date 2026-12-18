import json
from collections import Counter

import pytest

from evaluation.datasets import draws
from evaluation.datasets.sampling import select_round
from tests.factories import make_checkpoint, target

# The real ones, before the test setup swaps in its fake hub.
REAL_LIST_FILES, REAL_LOAD_TOKENIZER = draws.list_files, draws.load_tokenizer
SENTENCE = "is a plain sentence with more than eight words in it."
MENU = "Home\nAbout\nContact\nLogin"
SECRET = "the key is AKIA" + "A" * 16 + " and " + SENTENCE
MINIFIED = "var a=1;" * 200


def write_parquet(path, column, texts, group=7):
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({column: texts}), path, row_group_size=group)


def prepared_pool(cache, chat_rows=30, code_lengths=("short",)):
    """A fake hub in `cache` with chat, code and maths files, and the settings that draw
    from it. Every file also holds rows no prompt may come from."""
    from shared.targets import DatasetConfig

    hub = cache / "hub"
    for name in ("a", "b"):
        texts = [f"Chat page {name}{i} {SENTENCE}" for i in range(chat_rows)]
        write_parquet(hub / f"org/chat/data/{name}.parquet", "text", [*texts, MENU, SECRET, None])
    code = [f"def f{i}():\n    return {i}" for i in range(30)]
    if "long" in code_lengths:
        code += [f"def g{i}():\n" + "    value = total + 1\n" * 30 for i in range(30)]
    write_parquet(hub / "org/code/data/python/x.parquet", "content", [*code, MINIFIED])
    write_parquet(hub / "org/code/data/csv/y.parquet", "content", ["a,b\n1,2"] * 50)
    math = [f"Problem {i}: {SENTENCE}" for i in range(30)]
    write_parquet(hub / "org/math/math/m.parquet", "text", math)
    config = DatasetConfig(
        pools=[
            {"category": "chat", "repo_id": "org/chat", "revision": "b" * 40, "folders": ["data"]},
            {
                "category": "code",
                "repo_id": "org/code",
                "revision": "b" * 40,
                "folders": ["data/python"],
                "column": "content",
                "files_per_round": 2,
                "filter": "code",
            },
            {"category": "math", "repo_id": "org/math", "revision": "b" * 40, "folders": ["math"]},
        ],
        requests={
            "chat": ["Summarize this.", "Ask about this."],
            "code": ["Explain this code."],
            "math": ["Solve this."],
        },
        min_unique_prompts=20,
        buckets=[{"name": "all", "min_tokens": 1, "max_tokens": 512}],
        mix={"chat": {"all": 40}, "code": {"all": 35}, "math": {"all": 25}},
    )
    return hub, config


def dataset_target(datasets):
    from shared.targets import TargetConfig

    config = target().model_dump()
    config["model_id"] = "org/target"
    config["datasets"] = datasets.model_dump()
    for workload in config["workloads"]:
        workload.update(requests=20, prompts=[])
    return TargetConfig.model_validate(config)


def text_of(prompt):
    return json.loads("".join(map(chr, prompt.input_ids)))[0]["content"]


def test_rounds_are_reproducible_distinct_and_stratified(tmp_path):
    import pyarrow.parquet as pq

    hub, datasets = prepared_pool(tmp_path)
    config = dataset_target(datasets)
    first = select_round(config, tmp_path, "round-one")
    assert first == select_round(config, tmp_path, "round-one")
    assert first.identity != select_round(config, tmp_path, "round-two").identity
    assert len(first.prompts) == 20  # Same inputs at each concurrency.
    lookup = {p.identity: p for p in first.prompts}
    for workload in first.workloads:
        assert len(set(workload.prompt_ids)) == 20
        assert Counter(lookup[p].category for p in workload.prompt_ids) == {
            "chat": 8,
            "code": 7,
            "math": 5,
        }
    pools = {pool.category: pool for pool in datasets.pools}
    for prompt in first.prompts:
        origin, pool = prompt.origin, pools[prompt.category]
        row = pq.read_table(hub / origin.repo_id / origin.file).column(pool.column)[origin.row]
        request = datasets.requests[prompt.category][origin.request]
        body = f"```\n{row}\n```" if pool.filter == "code" else str(row)
        assert text_of(prompt) == f"{request}\n\n{body}"
    # Menus, keys, minified code and other folders are never drawn; downloads are deleted.
    assert all(SENTENCE in text_of(p) or "return" in text_of(p) for p in first.prompts)
    assert not list(tmp_path.glob(".round-*"))


def test_a_round_needs_enough_rows_for_every_shelf(tmp_path):
    _, datasets = prepared_pool(tmp_path, chat_rows=3)
    with pytest.raises(ValueError, match="Insufficient distinct prompts in dataset stratum chat"):
        select_round(dataset_target(datasets), tmp_path, "seed")
    assert not list(tmp_path.glob(".round-*"))


def test_a_round_reads_more_files_only_when_its_files_run_out(tmp_path):
    from evaluation.datasets.sampling import indices, seed_digest

    hub, datasets = prepared_pool(tmp_path)
    config = dataset_target(datasets)
    plan = select_round(config, tmp_path, "seed")
    # The first chat file drawn has no usable rows: the round goes on with the other one.
    order = indices(2, 2, f"{seed_digest(config, 'seed')}:chat:files")
    first = ["data/a.parquet", "data/b.parquet"][order[0]]
    write_parquet(hub / "org/chat" / first, "text", [MENU] * 40)
    emptied = select_round(config, tmp_path, "seed")
    assert {p.origin.file for p in emptied.prompts if p.category == "chat"} == {
        "data/a.parquet",
        "data/b.parquet",
    } - {first}
    assert {p.origin.file for p in plan.prompts if p.category == "chat"} == {first}


def test_even_files_gives_no_file_more_than_its_share(tmp_path):
    from evaluation.datasets.sampling import indices, seed_digest

    hub, datasets = prepared_pool(tmp_path)
    files = ["data/a.parquet", "data/b.parquet", "data/c.parquet"]

    def chat_files(even):
        pools = [
            p.model_copy(update={"files_per_round": 2, "even_files": even})
            if p.category == "chat"
            else p
            for p in datasets.pools
        ]
        config = dataset_target(datasets.model_copy(update={"pools": tuple(pools)}))
        order = indices(3, 3, f"{seed_digest(config, 'seed')}:chat:files")
        for name in files:
            texts = [f"Chat page {name}{i} {SENTENCE}" for i in range(30)]
            write_parquet(hub / "org/chat" / name, "text", texts)
        # The second file drawn has one usable row.
        write_parquet(hub / "org/chat" / files[order[1]], "text", [f"One {SENTENCE}", *[MENU] * 40])
        plan = select_round(config, tmp_path, "seed")
        return order, Counter(p.origin.file for p in plan.prompts if p.category == "chat")

    order, taken = chat_files(even=False)
    assert taken == {files[order[0]]: 7, files[order[1]]: 1}
    # With even_files the first file stops at 4 of the 8 chat prompts and a spare file fills in.
    order, taken = chat_files(even=True)
    assert taken == {files[order[0]]: 4, files[order[1]]: 1, files[order[2]]: 3}


def test_rows_are_kept_only_as_prose_or_readable_code():
    assert draws.keep(f"Title\n{SENTENCE} {SENTENCE}", "prose")
    assert not draws.keep(MENU, "prose")
    assert not draws.keep(SECRET, "prose")
    assert not draws.keep("", "prose")
    assert draws.keep("def f():\n    return 1", "code")
    assert not draws.keep(MINIFIED, "code")
    assert not draws.keep("{}[](),;\n" * 50, "code")


def test_dataset_files_are_listed_once_per_pinned_revision(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from shared.targets import DatasetPool

    calls = []

    class Api:
        def __init__(self, token):
            assert token == "hf_test"

        def list_repo_tree(self, repo_id, **kwargs):
            calls.append((repo_id, kwargs))
            folder = kwargs["path_in_repo"]
            if folder == "z":  # an empty folder
                return
            yield SimpleNamespace(path=f"{folder}/b.parquet", size=1)
            yield SimpleNamespace(path=f"{folder}/a.parquet", size=1)
            yield SimpleNamespace(path=f"{folder}/c.jsonl", size=1)
            yield SimpleNamespace(path=f"{folder}/notes.md", size=1)
            yield SimpleNamespace(path=f"{folder}/sub")  # a folder: no size

    monkeypatch.setattr("huggingface_hub.HfApi", Api)
    pool = DatasetPool(category="code", repo_id="org/code", revision="b" * 40, folders=["x", "y"])
    expected = [
        "x/a.parquet",
        "x/b.parquet",
        "x/c.jsonl",
        "y/a.parquet",
        "y/b.parquet",
        "y/c.jsonl",
    ]
    assert REAL_LIST_FILES(pool, tmp_path) == expected
    assert REAL_LIST_FILES(pool, tmp_path) == expected
    assert len(calls) == 2  # one per folder, then read from the cache
    assert calls[0][1]["revision"] == "b" * 40 and calls[0][1]["recursive"]
    # Another pool of the same repository lists only its own folder.
    other = pool.model_copy(update={"category": "more", "folders": ("w", "x")})
    assert REAL_LIST_FILES(other, tmp_path)[:3] == ["w/a.parquet", "w/b.parquet", "w/c.jsonl"]
    assert [c[1]["path_in_repo"] for c in calls] == ["x", "y", "w"]
    with pytest.raises(ValueError, match="No data files"):
        REAL_LIST_FILES(pool.model_copy(update={"folders": ("z",)}), tmp_path)


def test_the_tokenizer_comes_from_the_pinned_revision_without_remote_code(monkeypatch):
    transformers = pytest.importorskip("transformers")
    loads = []
    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        lambda *args, **kwargs: loads.append((args, kwargs)) or "tokenizer",
    )
    config = target().model_copy(update={"tokenizer_subfolder": "tokenizer-compat"})
    assert REAL_LOAD_TOKENIZER(config) == "tokenizer"
    assert loads == [
        (
            (config.model_id,),
            {
                "revision": config.revision,
                "subfolder": "tokenizer-compat",
                "trust_remote_code": False,
                "token": "hf_test",
            },
        )
    ]


def test_a_round_with_a_real_local_chat_tokenizer(tmp_path, monkeypatch):
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")

    # Byte-level with no merges: one token per byte, so every row keeps distinct tokens.
    alphabet = sorted(tokenizers.pre_tokenizers.ByteLevel.alphabet())
    backend = tokenizers.Tokenizer(
        tokenizers.models.BPE({c: i for i, c in enumerate(alphabet)}, [])
    )
    backend.pre_tokenizer = tokenizers.pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = tokenizers.decoders.ByteLevel()
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
    tokenizer.chat_template = (
        "{% for message in messages %}{{ message['role'] }}: {{ message['content'] }} "
        "{% endfor %}{% if add_generation_prompt %}assistant:{% endif %}"
    )
    monkeypatch.setattr("evaluation.datasets.draws.load_tokenizer", lambda target: tokenizer)
    _, datasets = prepared_pool(tmp_path)
    plan = select_round(dataset_target(datasets), tmp_path, "seed")
    for prompt in plan.prompts:
        text = tokenizer.decode(prompt.input_ids)
        assert text.startswith("user: ") and text.endswith(" assistant:")


def test_head_report_requires_dataset_evidence_even_when_timings_are_complete(tmp_path, pod):
    import asyncio

    from evaluation.runner import evaluate, summarize_report

    _, manifest = prepared_pool(tmp_path / "datasets")
    config = dataset_target(manifest)
    head, _, _ = pod
    report = asyncio.run(
        evaluate(
            config,
            head,
            tmp_path / "logs",
            mode="head",
            dataset_cache=tmp_path / "datasets",
        )
    )
    tampered = report.model_copy(update={"dataset_selection": None})
    assert summarize_report(config, tampered).status == "inconclusive"


def test_dataset_profiles_reject_tiny_samples_mixed_inputs_and_context_overflow(tmp_path):
    from shared.targets import TargetConfig

    _, manifest = prepared_pool(tmp_path)
    valid = dataset_target(manifest).model_dump()
    for update in ({"requests": 2}, {"prompts": ["manual"]}, {"output_tokens": 8000}):
        data = json.loads(json.dumps(valid))
        data["workloads"][0].update(update)
        with pytest.raises(ValueError):
            TargetConfig.model_validate(data)


@pytest.mark.parametrize("mode", ["head", "full"])
def test_measurement_uses_identical_frozen_tokens_for_every_head(tmp_path, monkeypatch, pod, mode):
    import asyncio
    from contextlib import asynccontextmanager

    import httpx

    from evaluation.runner import evaluate
    from evaluation.sglang import SGLangClient

    _, manifest = prepared_pool(tmp_path / "datasets")
    config = dataset_target(manifest)
    requests = []

    @asynccontextmanager
    async def server(config, draft, *args, **kwargs):
        def respond(request):
            if request.url.path == "/flush_cache":
                return httpx.Response(200, json={})
            body = json.loads(request.content)
            assert "text" not in body
            requests.append(tuple(body["input_ids"]))
            n = body["sampling_params"]["max_new_tokens"]
            return httpx.Response(
                200,
                json={
                    "output_ids": list(range(n)),
                    "meta_info": {"completion_tokens": n, "spec_verify_ct": n // 2},
                },
            )

        async with httpx.AsyncClient(
            base_url="http://engine", transport=httpx.MockTransport(respond)
        ) as client:
            yield SGLangClient(client)

    monkeypatch.setattr("evaluation.measurement.launch_server", server)
    head, snapshot, _ = pod
    report = asyncio.run(
        evaluate(
            config,
            head,
            tmp_path / "logs",
            public_checkpoint=head,
            mode=mode,
            dataset_cache=tmp_path / "datasets",
        )
    )
    assert report.status == "complete", report.error_code
    selection = report.dataset_selection
    assert selection.datasets == manifest.digest
    assert selection.category_counts == {"main": {"chat": 8, "code": 7, "math": 5}}
    assert len(set(requests)) == 20
    assert all(m.output_tokens == 160 for m in report.measurements)
    if mode == "head":
        assert report.score is None
        assert report.decision is None
        assert {m.arm for m in report.measurements} == {"candidate"}
    else:
        assert [m.arm for m in report.measurements] == ["candidate", "public"]


def test_lium_inputs_freeze_dataset_plan_before_renting(tmp_path):
    from evaluation.lium import inputs

    _, manifest = prepared_pool(tmp_path / "datasets")
    config = dataset_target(manifest)
    request, paths = inputs(
        config,
        make_checkpoint(tmp_path / "head"),
        None,
        None,
        "local",
        30000,
        None,
        "head",
        dataset_cache=tmp_path / "datasets",
    )
    assert request["dataset_plan"]["datasets"] == manifest.digest
    assert len(request["dataset_plan"]["prompts"]) == 20
    with pytest.raises((OSError, ValueError)):
        inputs(
            config,
            paths["candidate"],
            None,
            None,
            "local",
            30000,
            None,
            "head",
            dataset_cache=tmp_path / "missing",
        )


def test_round_takes_the_mix_share_of_each_category_and_length(tmp_path):
    from evaluation.datasets.sampling import validate_selection
    from shared.targets import TargetConfig

    _, datasets = prepared_pool(tmp_path, code_lengths=("short", "long"))
    competition = target().model_dump()
    competition["model_id"] = "org/target"
    competition["datasets"] = {
        **datasets.model_dump(),
        "min_unique_prompts": 10,
        "buckets": [
            {"name": "short", "min_tokens": 1, "max_tokens": 150},
            {"name": "long", "min_tokens": 151, "max_tokens": 1024},
        ],
        "mix": {"chat": {"short": 30}, "code": {"short": 30, "long": 30}, "math": {"short": 10}},
    }
    for workload in competition["workloads"]:
        workload.update(requests=10, prompts=[])
    competition = TargetConfig.model_validate(competition)
    plan = select_round(competition, tmp_path, "seed")
    lookup = {p.identity: p for p in plan.prompts}
    for workload in plan.workloads:
        shelves = Counter((lookup[i].category, lookup[i].bucket) for i in workload.prompt_ids)
        assert shelves == {
            ("chat", "short"): 3,
            ("code", "short"): 3,
            ("code", "long"): 3,
            ("math", "short"): 1,
        }
    validate_selection(competition, plan.evidence(), seed="seed")
    mix = {"chat": {"short": 30}, "code": {"short": 30}, "math": {"long": 40}}
    datasets = competition.datasets.model_copy(update={"mix": mix})
    with pytest.raises(ValueError, match="math/long"):
        select_round(competition.model_copy(update={"datasets": datasets}), tmp_path, "seed")


def test_mix_is_percentages_adding_up_to_100_with_a_pool_and_requests_per_category(tmp_path):
    from shared.targets import DEFAULT_MIX, DatasetConfig

    _, datasets = prepared_pool(tmp_path)
    assert sum(share for lengths in DEFAULT_MIX.values() for share in lengths.values()) == 100
    settings = datasets.model_dump()
    with pytest.raises(ValueError, match="add up to 100"):
        DatasetConfig(**{**settings, "mix": {"chat": {"all": 40}, "code": {"all": 60.5}}})
    with pytest.raises(ValueError, match="one dataset pool"):
        DatasetConfig(**{**settings, "pools": settings["pools"][:2]})
    with pytest.raises(ValueError, match="nonempty list of requests"):
        DatasetConfig(**{**settings, "requests": {**settings["requests"], "math": []}})


BOT = "You are a helpful assistant that writes stories for children every single day. " * 2


def conversation_pools(cache, monkeypatch, cap=2):
    """A fake hub of conversations (40 of them copies of one bot's script, and one toxic),
    single questions, and tool-calling conversations in JSON lines; and settings that draw
    10, 5 and 5 prompts from them."""
    import hashlib

    import pyarrow as pa
    import pyarrow.parquet as pq

    from evaluation.datasets.conversations import template
    from shared import targets

    hub = cache / "hub"
    chats = [
        [
            {"role": "user", "content": f"Question {i}?"},
            {"role": "assistant", "content": f"<think>hmm</think>Answer {i}."},
            {"role": "user", "content": f"And then {i}?"},
        ]
        for i in range(30)
    ]
    bots = [[{"role": "user", "content": f"{BOT}Story {i}."}] for i in range(40)]
    mixed = [row for pair in zip(chats, bots, strict=False) for row in pair]
    rows = [*mixed, *bots[30:], [{"role": "user", "content": "Toxic"}]]
    (hub / "org/chats/data").mkdir(parents=True)
    pq.write_table(
        pa.table({"conversation": rows, "toxic": [False] * 70 + [True]}),
        hub / "org/chats/data/a.parquet",
        row_group_size=16,
    )
    write_parquet(hub / "org/questions/q.parquet", "question", [f"Why {i}?" for i in range(20)])
    calls = repr([{"function": {"name": "find", "arguments": {"word": "x"}}}])
    tools = [{"type": "function", "function": {"name": "find", "parameters": {}}}]
    lines = [
        {
            "conversations": [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": f"Find {i}."},
                {"role": "assistant", "content": " ", "tool_calls": calls},
                {"role": "tool", "content": f"found {i}"},
            ],
            "tools": tools,
        }
        for i in range(20)
    ]
    (hub / "org/tools/open").mkdir(parents=True)
    (hub / "org/tools/open/t.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines))
    competitions = cache / "competitions"
    monkeypatch.setattr(targets, "COMPETITIONS_DIR", competitions)
    (competitions / "templates").mkdir(parents=True)
    table = json.dumps({"cap": cap, "counts": {template(bots[0]): 40}}).encode()
    (competitions / "templates" / "chats.json").write_bytes(table)
    revision = {"revision": "b" * 40, "files_per_round": 1}
    datasets = targets.DatasetConfig(
        pools=[
            {
                "category": "chats",
                "repo_id": "org/chats",
                "folders": ["data"],
                "column": "conversation",
                "format": "messages",
                "family": "chat",
                "reasoning": ["off", "high"],
                "exclude": {"toxic": [True]},
                "template_cap": cap,
                "templates": hashlib.sha256(table).hexdigest(),
                **revision,
            },
            {
                "category": "questions",
                "repo_id": "org/questions",
                "folders": ["."],
                "column": "question",
                "format": "question",
                **revision,
            },
            {
                "category": "tools",
                "repo_id": "org/tools",
                "folders": ["open"],
                "column": "conversations",
                "format": "messages",
                "family": "agents",
                "tools_column": "tools",
                **revision,
            },
        ],
        requests={},
        min_unique_prompts=10,
        buckets=[{"name": "all", "min_tokens": 1, "max_tokens": 2048}],
        mix={"chats": {"any": 50}, "questions": {"any": 25}, "tools": {"any": 25}},
    )
    return dataset_target(datasets)


def test_conversations_are_cut_after_a_user_or_tool_turn_with_one_reasoning_effort_each(
    tmp_path, monkeypatch
):
    from evaluation.datasets.sampling import validate_plan

    config = conversation_pools(tmp_path, monkeypatch)
    plan = select_round(config, tmp_path, "seed")
    lookup = {p.identity: p for p in plan.prompts}
    for prompt in plan.prompts:
        data = json.loads("".join(map(chr, prompt.input_ids)))
        messages = data["messages"] if isinstance(data, dict) else data
        assert messages[-1]["role"] in ("user", "tool")
        assert len(messages) == prompt.origin.turn + 1
        assert all("<think>" not in m["content"] for m in messages)
        assert "Toxic" not in json.dumps(messages)
        if prompt.category == "chats":
            assert data["reasoning"] == prompt.origin.reasoning in ("off", "high")
        if prompt.category == "tools":
            assert data["tools"][0]["function"]["name"] == "find"
        if prompt.category == "questions":
            assert messages == [{"role": "user", "content": f"Why {prompt.origin.row}?"}]
    assert {p.origin.turn for p in plan.prompts if p.category == "chats"} == {0, 2}
    assert {p.origin.turn for p in plan.prompts if p.category == "tools"} <= {1, 3}
    families = plan.workloads[0].families
    assert Counter(families) == {"chat": 10, "questions": 5, "agents": 5}
    assert [lookup[p].category for p in plan.workloads[0].prompt_ids][: len(families)] == [
        {"chat": "chats", "agents": "tools"}.get(f, f) for f in families
    ]
    # The pod checks each prompt's family.
    tampered = plan.workloads[0].model_copy(update={"families": tuple(reversed(families))})
    with pytest.raises(ValueError, match="families"):
        validate_plan(config, plan.model_copy(update={"workloads": (tampered,)}), "seed")


def test_rows_of_one_template_are_drawn_about_cap_times(tmp_path, monkeypatch):
    def bots(cap):
        cache = tmp_path / str(cap)
        plan = select_round(conversation_pools(cache, monkeypatch, cap), cache, "seed")
        return sum("Story" in "".join(map(chr, p.input_ids)) for p in plan.prompts)

    assert bots(2) <= 2 < bots(40)


def test_a_head_slower_on_one_family_loses_however_fast_overall(tmp_path, monkeypatch):
    from evaluation.scoring import score_benchmark
    from tests.factories import job, steps_result

    config = conversation_pools(tmp_path, monkeypatch)
    plan = select_round(config, tmp_path, "seed")
    families = plan.workloads[0].families
    # Over twice as fast on chat and questions, 12.5% slower on the tool prompts.
    candidate = [8 if f == "agents" else 3 for f in families]
    reference = [7] * len(families)
    for tolerance, outcome, reason in [
        (None, "won", "qualified_improvement"),
        (0.15, "won", "qualified_improvement"),
        (0.02, "lost", "family_regression"),
    ]:
        policy = config.policy.model_copy(update={"family_tolerance": tolerance})
        t = config.model_copy(update={"policy": policy})
        j = job(t)
        result = steps_result(j, candidate=candidate, public=reference).model_copy(
            update={"dataset_selection": plan.evidence()}
        )
        decision = score_benchmark(t, result, ("candidate", "public"))
        assert (decision.outcome, decision.reason) == (outcome, reason)


def clustered(config):
    return config.model_copy(
        update={"policy": config.policy.model_copy(update={"cluster_by_file": True})}
    )


def test_a_gain_from_one_source_file_is_not_confident(tmp_path, monkeypatch):
    from evaluation.scoring import score_benchmark
    from tests.factories import job, steps_result

    config = conversation_pools(tmp_path, monkeypatch)
    for t, outcome in [(config, "won"), (clustered(config), "lost")]:
        plan = select_round(t, tmp_path, "seed")
        origins = {p.identity: (p.origin.repo_id, p.origin.file) for p in plan.prompts}
        files = [origins[i] for i in plan.workloads[0].prompt_ids]
        # Over twice as fast on every prompt of one file, no faster on the others.
        candidate = [3 if f == min(files) else 7 for f in files]
        result = steps_result(job(t), candidate=candidate, public=[7] * len(files))
        result = result.model_copy(update={"dataset_selection": plan.evidence()})
        decision = score_benchmark(t, result, ("candidate", "public"))
        assert decision.outcome == outcome, (decision, len(set(files)))


def test_source_files_are_checked(tmp_path, monkeypatch):
    from evaluation.datasets.sampling import validate_plan, validate_selection

    config = clustered(conversation_pools(tmp_path, monkeypatch))
    plan = select_round(config, tmp_path, "seed")
    workload = plan.workloads[0]
    groups = len(set(workload.files))
    assert len(workload.files) == len(workload.prompt_ids) and groups >= 2
    validate_selection(config, plan.evidence())
    shifted = tuple((f + 1) % groups for f in workload.files)
    for files in (shifted, ()):
        changed = (workload.model_copy(update={"files": files}),)
        with pytest.raises(ValueError, match="files mismatch"):
            validate_plan(config, plan.model_copy(update={"workloads": changed}), "seed")
    stripped = plan.evidence().model_copy(
        update={"workloads": (workload.model_copy(update={"files": ()}),)}
    )
    with pytest.raises(ValueError, match="files mismatch"):
        validate_selection(config, stripped)


def test_settings_written_before_a_field_existed_keep_their_hash():
    from shared.datasets import PromptOrigin, SelectedWorkload
    from shared.targets import DatasetPool, Policy

    pool = {"category": "chat", "repo_id": "org/chat", "revision": "b" * 40, "folders": ["d"]}
    assert set(DatasetPool(**pool).model_dump()) == {
        "category",
        "repo_id",
        "revision",
        "folders",
        "column",
        "files_per_round",
        "filter",
    }
    assert "format" in DatasetPool(**pool, format="question").model_dump(mode="json")
    assert "family_tolerance" not in Policy().model_dump_json()
    assert "cluster_by_file" not in Policy().model_dump_json()
    origin = PromptOrigin(repo_id="r", revision="b" * 40, file="f", row=1, request=0)
    assert set(origin.model_dump()) == {"repo_id", "revision", "file", "row", "request"}
    workload = SelectedWorkload(name="main", prompt_ids=("a" * 64,)).model_dump()
    assert "families" not in workload and "files" not in workload


def test_conversation_settings_are_checked(tmp_path, monkeypatch):
    from shared.targets import DatasetConfig

    settings = conversation_pools(tmp_path, monkeypatch).datasets.model_dump()
    with pytest.raises(ValueError, match="unknown length bucket"):
        DatasetConfig(**{**settings, "mix": {**settings["mix"], "tools": {"all": 25}}})
    pools = [dict(settings["pools"][0], template_cap=0), *settings["pools"][1:]]
    with pytest.raises(ValueError, match="template cap"):
        DatasetConfig(**{**settings, "pools": pools})
    with pytest.raises(ValueError, match="requests"):
        DatasetConfig(**{**settings, "requests": {"chats": ["Explain."]}})


def test_stored_conversations_become_chat_messages():
    from evaluation.datasets.conversations import Unusable, messages

    call = repr([{"function": {"name": "find", "arguments": '{"word": "x"}'}}])
    stored = [
        {"from": "system", "value": ""},
        {"from": "human", "value": "Find x."},
        {"from": "gpt", "value": "<think>plan</think> Calling.", "tool_calls": call},
        {"from": "function", "value": "found"},
    ]
    called = {"type": "function", "function": {"name": "find", "arguments": {"word": "x"}}}
    assert messages(json.dumps(stored)) == [
        {"role": "user", "content": "Find x."},
        {"role": "assistant", "content": "Calling.", "tool_calls": [called]},
        {"role": "tool", "content": "found"},
    ]
    image = [{"type": "image", "image": "data"}, {"type": "text", "text": "What is this?"}]
    for broken in ([{"role": "user", "content": image}], [{"role": "narrator", "content": "x"}]):
        with pytest.raises(Unusable):
            messages(broken)
