"""Every decided evaluation, public, so validators without GPUs can recompute the weights.

The owner's validator publishes each decision once as `ledger/<model_id>/<job_id>.json`
and lists each model's in decision order in `ledger/<model_id>/index.json`. A light
validator reads only the active models, re-scores every record with the same code,
replays the awards and sets weights from them. It cannot check the measurements
themselves: that needs the GPU run.
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import re
import threading
import time
import urllib.request
from collections.abc import Callable, Sequence
from typing import Any

from pydantic import ValidationError

from shared.artifacts import ArtifactStore
from shared.contracts import Award, Decision, EvaluationJob, EvaluationResult
from shared.datasets import RoundPlan
from shared.targets import FrozenModel, TargetConfig
from validator.competition import emission_weights, score_evidence
from validator.config import (
    BURN_UID,
    NETUID,
    NETWORK,
    PUBLIC_ARTIFACT_BASE_URL,
    PUBLISH_SECONDS,
)
from validator.public_files import publish_file
from validator.state import State, target_key

log = logging.getLogger(__name__)


class LedgerRecord(FrozenModel):
    job: EvaluationJob
    result: EvaluationResult
    decision: Decision
    decided_at: float


def publish_ledger(
    state: State, store: ArtifactStore, targets: tuple[TargetConfig, ...], now: float
) -> None:
    """Publish each decided evaluation once, then each model's index of them in decision order."""
    # Active models get an index before their first decision, so light validators can start.
    listed: dict[str, list[str]] = {t.model_id: [] for t in targets}
    blocked: set[str] = set()
    for row in sorted(state.evaluations(), key=lambda r: r["decided_at"]):
        model = json.loads(row["job"])["target"]["model_id"]
        if model in blocked:
            continue
        key = f"ledger/{model}/{row['id']}.json"
        marker = f"published:{key}"  # publish_file's record of a finished upload
        if "repeats" in json.loads(row["job"])["target"]["policy"]:
            # Decided by the retired timed method, which this code cannot replay. None of
            # those evaluations won, so leaving them out of the index changes no award.
            if json.loads(row["decision"])["outcome"] == "won":
                raise ValueError(f"Award {row['id']} was decided by the retired timed method")
            continue
        if not state.metadata(marker):
            job = EvaluationJob.model_validate_json(row["job"])
            record = LedgerRecord(
                # Presigned URLs would let anyone read private packages until they expire.
                job=job.model_copy(
                    update={
                        "candidate_url": "private",
                        "public_url": None,
                        "incumbent_url": None,
                        "qualification_url": None,
                        "dataset_plan_url": None,
                    }
                ),
                result=EvaluationResult.model_validate_json(row["result"]),
                decision=Decision.model_validate_json(row["decision"]),
                decided_at=row["decided_at"],
            )
            publish_file(state, store, key, record.model_dump_json().encode(), now)
            if not state.metadata(marker):
                # Each index lists only an unbroken prefix, so readers never see a gap.
                blocked.add(model)
                continue
        listed.setdefault(model, []).append(row["id"])
    for model, ids in listed.items():
        publish_file(state, store, f"ledger/{model}/index.json", json.dumps(ids).encode(), now)


def prompts_key(plan_digest: str) -> str:
    return f"prompts/{plan_digest}.json"


def publish_prompts(
    state: State, private: ArtifactStore, public: ArtifactStore, now: float
) -> None:
    """From a session's first verdict, publish where each of its prompts came from, not the text.

    Each prompt is named by its ID (as the ledger's prompt IDs) and its origin: the dataset
    file, row and request it was built from. With the session's seed, anyone can draw the
    same prompts again (prexon-evaluate --prompts or --seed), and no page or source file is
    republished under its owner's licence.
    """
    for digest, seed in state.revealed_plans():
        key = prompts_key(digest)
        if state.metadata(f"published:{key}") or state.metadata(f"unpublishable:{key}"):
            continue
        try:
            data = private.read_bytes(f"objects/{digest}", max_bytes=64 * 1024**2)
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError("Stored dataset plan digest mismatch")
            plan = RoundPlan.model_validate_json(data)
        except ValidationError:
            # Drawn from the retired prompt bank: it records no origins, so there is nothing
            # to publish, now or later.
            state.set_metadata(f"unpublishable:{key}", "retired prompt bank")
            log.info("prompts_from_retired_bank plan=%s", digest)
            continue
        except Exception as exc:
            log.warning("prompts_unavailable plan=%s error=%s", digest, type(exc).__name__)
            continue
        origins = {
            "plan": digest,
            "seed": seed,
            "prompts": [
                {"id": p.identity, **p.model_dump(mode="json", exclude={"input_ids"})}
                for p in plan.prompts
            ],
            "workloads": [w.model_dump(mode="json") for w in plan.workloads],
        }
        publish_file(state, public, key, json.dumps(origins, sort_keys=True).encode(), now)


def replay(
    records: Sequence[LedgerRecord],
    targets: tuple[TargetConfig, ...],
    block_hash: Callable[[int], str],
) -> list[Award]:
    """Re-score every record in decision order and return the awards they made.

    Raises ValueError at the first record this code would not have decided the same way.
    """
    incumbents: dict[str, str | None] = {}
    awards: list[tuple[str, Award]] = []
    for record in records:
        job = record.job
        key = target_key(job.target)
        if job.incumbent_artifact != incumbents.get(key):
            raise ValueError(f"job {job.job_id}: measured against the wrong incumbent")
        context = job.round_context
        if context is not None and (
            (context.chain, context.netuid) != (NETWORK, NETUID)
            or block_hash(context.seed_block) != context.block_hash
        ):
            raise ValueError(f"job {job.job_id}: prompt seed is not this chain's block hash")
        decision = score_evidence(job, record.result)
        if (decision.outcome, decision.reason) != (record.decision.outcome, record.decision.reason):
            raise ValueError(
                f"job {job.job_id}: published {record.decision.outcome}, "
                f"re-scored {decision.outcome} ({decision.reason})"
            )
        if decision.outcome == "won":
            incumbents[key] = job.commitment.artifact
            awards.append(
                (
                    key,
                    Award(
                        submission_id=job.commitment.identity,
                        profile_id=job.target.identity,
                        hotkey=job.commitment.hotkey,
                        uid=job.commitment.uid,
                        promoted_at=record.decided_at,
                        artifact=job.commitment.artifact,
                    ),
                )
            )
    # As State.awards: a winner keeps its place when only the benchmark profile changed.
    current = {target_key(t): t.identity for t in targets}
    return [a.model_copy(update={"profile_id": current[k]}) for k, a in awards if k in current]


def fetch_public(key: str) -> bytes:
    with urllib.request.urlopen(f"{PUBLIC_ARTIFACT_BASE_URL}/{key}", timeout=60) as response:
        return bytes(response.read(32 * 1024**2))


def run_light(
    chain: Any,
    targets: tuple[TargetConfig, ...],
    fetch: Callable[[str], bytes],
    stop: threading.Event,
) -> None:
    """Set weights from the published evaluations every PUBLISH_SECONDS until stopped."""
    records: dict[str, LedgerRecord] = {}
    block_hash = functools.cache(chain.block_hash)
    while True:
        try:
            ordered = []
            # Retired models are never read, so their old records cannot stop the weights.
            for model in dict.fromkeys(t.model_id for t in targets):
                ids = json.loads(fetch(f"ledger/{model}/index.json"))
                if not isinstance(ids, list) or not all(
                    isinstance(i, str) and re.fullmatch(r"[0-9a-f]{32}", i) for i in ids
                ):
                    raise ValueError(f"ledger/{model}/index.json is not a list of job IDs")
                for job_id in ids:
                    if job_id not in records:
                        key = f"ledger/{model}/{job_id}.json"
                        record = LedgerRecord.model_validate_json(fetch(key))
                        if (record.job.job_id, record.job.target.model_id) != (job_id, model):
                            raise ValueError(f"{key} holds another job")
                        records[job_id] = record
                    ordered.append(records[job_id])
            awards = replay(ordered, targets, block_hash)
            weights = emission_weights(
                awards, targets, chain.current_owners(), time.time(), BURN_UID
            )
            chain.publish(weights)
            log.info("light_weights_set evaluations=%s weights=%s", len(ordered), weights)
        except Exception as exc:
            log.error("light_weights_retry error=%s %s", type(exc).__name__, exc)
        if stop.wait(PUBLISH_SECONDS):
            return
