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
            yield SimpleNamespace(path=f"{folder}/b.parquet", size=1)
            yield SimpleNamespace(path=f"{folder}/a.parquet", size=1)
            yield SimpleNamespace(path=f"{folder}/notes.md", size=1)
            yield SimpleNamespace(path=f"{folder}/sub")  # a folder: no size

    monkeypatch.setattr("huggingface_hub.HfApi", Api)
    pool = DatasetPool(category="code", repo_id="org/code", revision="b" * 40, folders=["x", "y"])
    expected = ["x/a.parquet", "x/b.parquet", "y/a.parquet", "y/b.parquet"]
    assert REAL_LIST_FILES(pool, tmp_path) == expected
    assert REAL_LIST_FILES(pool, tmp_path) == expected
    assert len(calls) == 2  # one per folder, then read from the cache
    assert calls[0][1]["revision"] == "b" * 40 and calls[0][1]["recursive"]
    with pytest.raises(ValueError, match="No parquet"):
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
