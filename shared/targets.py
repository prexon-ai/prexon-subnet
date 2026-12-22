"""Target competition profiles: the models that define each competition and its ID."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, model_serializer, model_validator

Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Revision = Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]
# A competition is named by its target model, for example "Qwen/Qwen3-8B".
CompetitionId = Annotated[str, Field(pattern=r"^[A-Za-z0-9][\w.-]*(/[\w.-]+)?$", max_length=200)]
Positive = Annotated[float, Field(gt=0, allow_inf_nan=False)]
Name = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_-]{0,31}$")]


class FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class AdditiveModel(FrozenModel):
    """A model that gained fields after it shipped. The JSON leaves those fields out while
    they hold their default, so every config, plan and result written before them keeps its
    hash, and light validators still replay the published ledger."""

    ADDED: ClassVar[tuple[str, ...]] = ()

    @model_serializer(mode="wrap")
    def _omit_added_defaults(self, handler: Any) -> Any:
        data = handler(self)
        fields = type(self).model_fields
        for name in self.ADDED:
            if getattr(self, name) == fields[name].get_default(call_default_factory=True):
                data.pop(name, None)
        return data


def identity(value: BaseModel, *, exclude: set[str] | None = None) -> str:
    data = value.model_dump(mode="json", exclude=exclude)
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


class Hardware(FrozenModel):
    gpu_type: str = Field(min_length=1)
    gpu_count: int = Field(default=1, ge=1)
    min_vram_gb: Positive
    min_cpus: int = Field(default=4, ge=1)
    min_ram_gb: Positive = 32
    min_disk_gb: Positive = 100
    # The host's measured download speed (Lium's figure), in Mbit/s: the pod downloads the target.
    min_download_mbps: int = Field(default=1000, ge=1)
    max_price_per_gpu_hour: Positive = 3
    require_nvlink: bool = False


class LengthBucket(FrozenModel):
    """A prompt length range in the target's tokens; the mix says how many to draw."""

    name: Name
    min_tokens: int = Field(ge=1)
    max_tokens: int = Field(ge=1)

    @model_validator(mode="after")
    def valid_range(self) -> LengthBucket:
        if self.max_tokens < self.min_tokens:
            raise ValueError("Invalid input length range")
        return self


DEFAULT_BUCKETS = (
    LengthBucket(name="short", min_tokens=1, max_tokens=512),
    LengthBucket(name="medium", min_tokens=513, max_tokens=2048),
    LengthBucket(name="long", min_tokens=2049, max_tokens=6144),
)
# Percent of a round's prompts per category and length.
DEFAULT_MIX: dict[str, dict[str, float]] = {
    "chat": {"short": 15, "medium": 15, "long": 20},
    "code": {"short": 10, "medium": 10, "long": 10},
    "math": {"short": 7, "medium": 7, "long": 6},
}


def validate_buckets(buckets: tuple[LengthBucket, ...]) -> None:
    if not buckets or len({b.name for b in buckets}) != len(buckets):
        raise ValueError("Specify unique input length buckets")
    ordered = sorted(buckets, key=lambda b: b.min_tokens)
    if any(a.max_tokens >= b.min_tokens for a, b in zip(ordered, ordered[1:], strict=False)):
        raise ValueError("Input length buckets must not overlap")


# The mix shelf of a conversation pool: prompts of any length up to the longest bucket.
ANY_LENGTH = "any"


class DatasetPool(AdditiveModel):
    """A pinned Hugging Face dataset that one category's prompts are drawn from at random."""

    ADDED: ClassVar[tuple[str, ...]] = (
        "format",
        "request_list",
        "family",
        "reasoning",
        "exclude",
        "tools_column",
        "template_column",
        "template_cap",
        "templates",
        "even_files",
    )

    category: Name
    repo_id: str = Field(pattern=r"^[\w.-]+/[\w.-]+$")
    revision: Revision
    # Every parquet or JSON lines file under these folders can be drawn; a round downloads a
    # few at random.
    folders: tuple[str, ...] = Field(min_length=1)
    column: str = Field(default="text", min_length=1)
    files_per_round: int = Field(default=1, ge=1, le=16)
    # "prose" keeps pages that are mostly sentences; "code" drops minified and data files
    # and shows each file to the model as a code block.
    filter: Literal["prose", "code"] = "prose"
    # "text": each row is a document, shown under a request. "messages": each row is a
    # conversation, cut after one of its user or tool turns. "question": each row is one
    # user message.
    format: Literal["text", "messages", "question"] = "text"
    # The request list a text pool's documents are shown under; by default its category's.
    request_list: Name | None = None
    # Scoring group: a head must not get slower on any family (Policy.family_tolerance).
    family: Name | None = None
    # reasoning_effort values, one drawn per prompt; empty keeps chat_template_kwargs as is.
    reasoning: tuple[str, ...] = ()
    # Rows whose column holds one of these values are never drawn.
    exclude: dict[str, tuple[str | bool, ...]] = {}
    # The column holding the tool definitions a conversation may call.
    tools_column: str = ""
    # Rows share a template when their first user message starts with the same 100
    # characters, or, with this column, when its value matches up to "__".
    template_column: str = ""
    # At most about this many rows per template: rows of more common templates are drawn
    # less, by the counts in competitions/templates/<category>.json, whose hash is `templates`.
    template_cap: int = Field(default=0, ge=0)
    templates: Digest | None = None
    # True: no file gives more than its share of the pool's prompts (files_per_round shares,
    # rounded up), so a round does not lean on one file; spare files fill what is left.
    even_files: bool = False

    @model_validator(mode="after")
    def valid_format(self) -> DatasetPool:
        if (self.template_cap > 0) != (self.templates is not None):
            raise ValueError("A template cap needs its template counts, and only then")
        if self.format != "text" and self.request_list is not None:
            raise ValueError("Only document pools are shown under requests")
        if self.format == "question" and (self.tools_column or self.template_column):
            raise ValueError("Question pools have no tools or template column")
        return self


class DatasetConfig(FrozenModel):
    # Each round's prompts are random rows of these datasets: documents under a request drawn
    # from their list ("Explain what this code does."), conversations and questions as asked.
    pools: tuple[DatasetPool, ...] = Field(min_length=1)
    requests: dict[Name, tuple[str, ...]]
    chat_template_kwargs: dict[str, str | bool | int] = {}
    buckets: tuple[LengthBucket, ...] = DEFAULT_BUCKETS
    # Percent of each round's prompts per category and length bucket; adds up to 100.
    mix: dict[Name, dict[Name, Positive]] = DEFAULT_MIX
    min_unique_prompts: int = Field(default=512, ge=1)
    seed_block_delay: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def valid_mix(self) -> DatasetConfig:
        validate_buckets(self.buckets)
        shares = [share for lengths in self.mix.values() for share in lengths.values()]
        if not shares or abs(sum(shares) - 100) > 1e-9:
            raise ValueError("Dataset mix percentages must add up to 100")
        names = {b.name for b in self.buckets}
        if ANY_LENGTH in names:
            raise ValueError(f"The length bucket name {ANY_LENGTH!r} is reserved")
        pools = {pool.category: pool for pool in self.pools}
        for category, lengths in self.mix.items():
            pool = pools.get(category)
            # Documents fill length shelves; conversations keep the length they have.
            allowed = names if pool is None or pool.format == "text" else {ANY_LENGTH}
            if set(lengths) - allowed:
                raise ValueError("Dataset mix names an unknown length bucket")
        categories = [pool.category for pool in self.pools]
        if len(categories) != len(set(categories)) or set(categories) != set(self.mix):
            raise ValueError("Give exactly one dataset pool for each category of the mix")
        lists = {p.request_list or p.category for p in self.pools if p.format == "text"}
        if set(self.requests) != lists or not all(
            requests and all(r.strip() for r in requests) for requests in self.requests.values()
        ):
            raise ValueError("Give each category of the mix a nonempty list of requests")
        return self

    def longest(self) -> int:
        """The most input tokens any prompt may have."""
        return max(b.max_tokens for b in self.buckets)

    @property
    def digest(self) -> str:
        """What a round plan and its evidence name: the hash of these settings."""
        return identity(self)


class Workload(FrozenModel):
    name: str = Field(pattern=r"^[a-z][a-z0-9_-]{0,31}$")
    concurrency: int = Field(ge=1)
    requests: int = Field(ge=1)
    output_tokens: int = Field(ge=1)
    prompts: tuple[str, ...] = ()
    input_ids: tuple[tuple[Annotated[int, Field(ge=0)], ...], ...] = ()

    @model_validator(mode="after")
    def sufficient_requests(self) -> Workload:
        if self.requests < self.concurrency or any(not p.strip() for p in self.prompts):
            raise ValueError("Each workload needs requests >= concurrency and nonempty prompts")
        if self.prompts and self.input_ids or any(not ids for ids in self.input_ids):
            raise ValueError("Specify text or tokenized inputs, with no empty inputs")
        return self


class Policy(AdditiveModel):
    ADDED: ClassVar[tuple[str, ...]] = ("family_tolerance", "cluster_by_file")

    # A head wins when, with this confidence, it needs more than this margin fewer target
    # verify steps per prompt than the reference head.
    improvement_margin: float = Field(default=0.015, ge=0, lt=1)
    confidence: float = Field(default=0.95, gt=0.5, lt=1)
    max_checkpoint_bytes: int = Field(default=4 * 1024**3, ge=1024)
    max_job_seconds: int = Field(default=7200, ge=60)
    # And when, on every family of prompts, its average gain per prompt is no worse than
    # this fraction below the reference (0.02: at most 2% slower). None: no family check.
    family_tolerance: float | None = Field(default=None, ge=0, lt=1)
    # True: the confidence bound treats the prompts of one source file as one sample, since
    # prompts from the same file behave alike; it never comes out narrower than without.
    cluster_by_file: bool = False


class PublicReference(FrozenModel):
    artifact: Digest
    method: Literal["dflash2"] = "dflash2"


class SimilarityPolicy(FrozenModel):
    version: Literal[1] = 1
    reject_near_copies: bool = False
    min_cosine: float = Field(default=0.999999, ge=0, le=1)
    max_relative_distance: float = Field(default=0.000001, ge=0, lt=1)
    min_copied_fraction: float = Field(default=0.99, gt=0, le=1)
    calibration_artifact: Digest | None = None

    @model_validator(mode="after")
    def calibrated_rejection(self) -> SimilarityPolicy:
        if self.reject_near_copies and self.calibration_artifact is None:
            raise ValueError("Near-copy rejection requires published calibration evidence")
        return self


class BaseLayout(FrozenModel):
    """The layout every table entry is relative to: one verify step with it costs 1."""

    block_size: int = Field(ge=2)
    num_hidden_layers: int = Field(ge=1)
    intermediate_size: int = Field(ge=1)
    num_attention_heads: int = Field(ge=1)
    num_key_value_heads: int = Field(ge=1)


class StepCostTable(FrozenModel):
    """What one verify step costs by head layout, relative to `base`, measured once on the
    competition's hardware (see shared/step_cost.py)."""

    version: str = Field(min_length=1)
    # Requests the engine runs at once, and each level's weight in the head's cost.
    levels: tuple[int, ...] = Field(min_length=1)
    weights: tuple[Positive, ...]
    base: BaseLayout
    # Step cost by block size, per level (measured with the base draft).
    blocks: dict[int, tuple[Positive, ...]]
    # Step cost by number of draft layers at the base block size, per level; straight lines
    # between the measured layer counts.
    layers: dict[int, tuple[Positive, ...]]
    # Extra step cost per million parameters added to each draft layer, per level.
    width_per_million: tuple[float, ...]
    # Layouts the table prices; the target's own layer count bounds the layers a head reads.
    intermediate_size: tuple[int, int]
    attention_heads: tuple[int, int]
    key_value_heads: tuple[int, int]
    max_target_layer_ids: int = Field(ge=1)
    target_layers: int = Field(ge=1)

    @model_validator(mode="after")
    def consistent(self) -> StepCostTable:
        n = len(self.levels)
        rows = [*self.blocks.values(), *self.layers.values(), self.weights, self.width_per_million]
        if any(len(row) != n for row in rows):
            raise ValueError("Every cost table row needs one value per level")
        b = self.base
        if (
            self.blocks.get(b.block_size) != (1.0,) * n
            or self.layers.get(b.num_hidden_layers) != (1.0,) * n
        ):
            raise ValueError("The base layout must cost exactly 1 at every level")
        for low, high in (self.intermediate_size, self.attention_heads, self.key_value_heads):
            if not 1 <= low <= high:
                raise ValueError("Invalid layout range")
        return self


class TargetConfig(AdditiveModel):
    """One competition: the target model and the exact benchmark its drafters are measured on."""

    ADDED: ClassVar[tuple[str, ...]] = ("step_costs",)

    # The competition's public ID is its model ID.
    model_id: CompetitionId
    revision: Revision
    # The validator evaluates only active competitions.
    active: bool
    allocation: float = Field(gt=0, le=100)
    methods: tuple[Literal["dflash2"], ...] = ("dflash2",)
    engine_version: str = Field(pattern=r"^[0-9]+\.[0-9]+\.[0-9]+(?:[a-z0-9.+-]*)$")
    worker_image: str = Field(pattern=r"^\S+@sha256:[0-9a-f]{64}$")
    lium_template_id: str = ""
    hardware: Hardware
    workloads: tuple[Workload, ...] = Field(min_length=1)
    policy: Policy = Policy()
    public_reference: PublicReference | None = None
    datasets: DatasetConfig | None = None
    similarity: SimilarityPolicy | None = None
    dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"
    context_length: int = Field(default=8192, ge=128)
    memory_fraction: float = Field(default=0.8, gt=0, lt=1)
    draft_tokens: int = Field(default=8, ge=2, le=64)
    # Operator qualification of the exact runtime/profile is separate from finite output tests.
    qualification_artifact: Digest | None = None
    tensor_parallel_size: int = Field(default=1, ge=1)
    # The tokenizer's folder in the target repo, for repos whose root tokenizer runs remote code.
    tokenizer_subfolder: str = Field(default="", pattern=r"^(?:[\w-][\w.-]*)?$")
    # Extra SGLang flags for every arm, and for the arms that load a draft.
    server_args: tuple[str, ...] = ()
    draft_server_args: tuple[str, ...] = ()
    # With a step cost table, heads may change the layouts it prices, set their own block size,
    # and a score is acceptance divided by the head's step cost.
    step_costs: StepCostTable | None = None

    @model_validator(mode="after")
    def valid_profile(self) -> TargetConfig:
        # Every head serves the same prompts once, and is compared prompt by prompt.
        if len(self.workloads) != 1 or self.workloads[0].requests < 2:
            raise ValueError("A competition has one workload of two or more requests")
        if self.public_reference is None:
            raise ValueError("A competition needs a public reference head")
        if not self.methods or len(set(self.methods)) != len(self.methods):
            raise ValueError("Specify unique supported speculative methods")
        if any(
            a.startswith("--trust-remote-code") for a in self.server_args + self.draft_server_args
        ):
            raise ValueError("Competitions never run remote code")
        if self.tensor_parallel_size != self.hardware.gpu_count:
            raise ValueError("tensor_parallel_size must match the total GPU allocation")
        if any(w.output_tokens >= self.context_length for w in self.workloads):
            raise ValueError("Output budget exceeds context length")
        if self.datasets is None:
            if any(not w.prompts and not w.input_ids for w in self.workloads):
                raise ValueError("Each workload requires inputs or a dataset configuration")
        else:
            for w in self.workloads:
                if w.prompts or w.input_ids:
                    raise ValueError("Dataset workloads cannot mix inline inputs")
                if w.requests < self.datasets.min_unique_prompts:
                    raise ValueError("Dataset workloads need the minimum distinct prompt count")
                if any(
                    b.max_tokens + w.output_tokens > self.context_length
                    for b in self.datasets.buckets
                ):
                    raise ValueError("Input and output token budgets exceed context length")
        return self

    @property
    def competition_id(self) -> str:
        return self.model_id

    @property
    def identity(self) -> str:
        """Internal profile hash: what is measured, not whether or how much it is rewarded."""
        return identity(self, exclude={"active", "allocation"})

    @property
    def qualification_identity(self) -> str:
        """What a qualification record names: the profile hash without that record."""
        return identity(self, exclude={"active", "allocation", "qualification_artifact"})


# competitions/ at the root of the checkout, found from the code, not the working folder:
# shared.json holds the settings every competition shares, and each other file one
# competition's own settings, laid over them.
COMPETITIONS_DIR = Path(__file__).resolve().parent.parent / "competitions"


def merge(shared: dict[str, Any], own: dict[str, Any]) -> dict[str, Any]:
    """Lay one competition's settings over the shared ones; nested objects merge."""
    merged = dict(shared)
    for key, value in own.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_competitions() -> tuple[TargetConfig, ...]:
    """Every competition in competitions/, active or not, in file name order."""
    shared = json.loads((COMPETITIONS_DIR / "shared.json").read_text())
    return tuple(
        TargetConfig.model_validate(merge(shared, json.loads(path.read_text())))
        for path in sorted(COMPETITIONS_DIR.glob("*.json"))
        if path.name != "shared.json"
    )


def find_competition(model_id: str) -> TargetConfig:
    for competition in load_competitions():
        if competition.model_id == model_id:
            return competition
    raise ValueError(f"No competition for {model_id} in competitions/")
