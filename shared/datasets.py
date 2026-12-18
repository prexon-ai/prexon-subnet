"""Portable dataset plans and provenance; no dataset or engine dependencies."""

from __future__ import annotations

import hashlib
import json
from typing import Annotated, ClassVar, Literal

from pydantic import Field, model_validator

from shared.targets import AdditiveModel, Digest, FrozenModel, Name, Revision, identity


class RoundContext(FrozenModel):
    cutoff_block: int = Field(ge=0)
    seed_block: int = Field(ge=1)
    block_hash: str = Field(pattern=r"^0x[0-9a-f]{64}$")
    chain: str = Field(min_length=1)
    netuid: int = Field(ge=0)

    @model_validator(mode="after")
    def future_entropy(self) -> RoundContext:
        if self.seed_block <= self.cutoff_block:
            raise ValueError("Sampling entropy must follow the submission cutoff")
        return self

    def seed(self, competition_id: str) -> str:
        return hashlib.sha256(
            ("prexon-datasets-v1:" + competition_id + ":" + identity(self)).encode()
        ).hexdigest()


class PromptOrigin(AdditiveModel):
    """Where a drawn prompt came from: one row of a pinned dataset file, and its request."""

    ADDED: ClassVar[tuple[str, ...]] = ("turn", "reasoning")

    repo_id: str
    revision: Revision
    file: str
    row: int = Field(ge=0)
    request: int = Field(ge=0)
    # A conversation is cut after this message (0-based); documents are one message.
    turn: int = Field(default=0, ge=0)
    # The reasoning_effort drawn for this prompt; empty: the competition's own setting.
    reasoning: str = ""


class Prompt(FrozenModel):
    category: Name
    bucket: Name
    input_ids: tuple[Annotated[int, Field(ge=0)], ...] = Field(min_length=1)
    origin: PromptOrigin

    @property
    def identity(self) -> str:
        return hashlib.sha256(
            json.dumps(self.input_ids, separators=(",", ":")).encode()
        ).hexdigest()


class SelectedWorkload(AdditiveModel):
    ADDED: ClassVar[tuple[str, ...]] = ("families", "files")

    name: Name
    prompt_ids: tuple[Digest, ...] = Field(min_length=1)
    # Each prompt's family, in prompt order, when the competition scores families.
    families: tuple[Name, ...] = ()
    # Each prompt's source file, numbered in (repo, file) order, when the bound counts files.
    files: tuple[Annotated[int, Field(ge=0)], ...] = ()

    @model_validator(mode="after")
    def one_family_per_prompt(self) -> SelectedWorkload:
        if self.families and len(self.families) != len(self.prompt_ids):
            raise ValueError("Give one family per prompt, or none")
        if self.files and len(self.files) != len(self.prompt_ids):
            raise ValueError("Give one source file per prompt, or none")
        return self


class DatasetEvidence(FrozenModel):
    version: Literal[1] = 1
    # The hash of the competition's dataset settings (DatasetConfig.digest).
    datasets: Digest
    plan_digest: Digest
    seed: Digest
    workloads: tuple[SelectedWorkload, ...]
    category_counts: dict[str, dict[str, int]]
    bucket_counts: dict[str, dict[str, int]]


class RoundPlan(FrozenModel):
    version: Literal[1] = 1
    datasets: Digest
    model_id: str
    revision: Revision
    seed: Digest
    prompts: tuple[Prompt, ...]
    workloads: tuple[SelectedWorkload, ...]

    @property
    def identity(self) -> str:
        return identity(self)

    def evidence(self) -> DatasetEvidence:
        from collections import Counter

        lookup = {p.identity: p for p in self.prompts}
        return DatasetEvidence(
            datasets=self.datasets,
            plan_digest=self.identity,
            seed=self.seed,
            workloads=self.workloads,
            category_counts={
                w.name: dict(Counter(lookup[p].category for p in w.prompt_ids))
                for w in self.workloads
            },
            bucket_counts={
                w.name: dict(Counter(lookup[p].bucket for p in w.prompt_ids))
                for w in self.workloads
            },
        )
