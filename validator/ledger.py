"""Every decided evaluation, public, so validators without GPUs can recompute the weights.

The owner's validator publishes each decision once as `ledger/<job_id>.json` and lists
them in decision order in `ledger/index.json`. A light validator re-scores every record
with the same code, replays the awards and sets weights from them. It cannot check the
measurements themselves: that needs the GPU run.
"""

from __future__ import annotations

import functools
import json
import logging
import re
import threading
import time
import urllib.request
from collections.abc import Callable, Sequence
from typing import Any

from shared.artifacts import ArtifactStore
from shared.contracts import Award, Decision, EvaluationJob, EvaluationResult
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

INDEX = "ledger/index.json"


class LedgerRecord(FrozenModel):
    job: EvaluationJob
    result: EvaluationResult
    decision: Decision
    decided_at: float


def publish_ledger(state: State, store: ArtifactStore, now: float) -> None:
    """Publish each decided evaluation once, then the index of them in decision order."""
    listed = []
    for row in sorted(state.evaluations(), key=lambda r: r["decided_at"]):
        key = f"ledger/{row['id']}.json"
        marker = f"published:{key}"  # publish_file's record of a finished upload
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
                break  # The index lists only an unbroken prefix, so readers never see a gap.
        listed.append(row["id"])
    publish_file(state, store, INDEX, json.dumps(listed).encode(), now)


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
            ids = json.loads(fetch(INDEX))
            if not isinstance(ids, list) or not all(
                isinstance(i, str) and re.fullmatch(r"[0-9a-f]{32}", i) for i in ids
            ):
                raise ValueError("ledger index is not a list of job IDs")
            for job_id in ids:
                if job_id not in records:
                    record = LedgerRecord.model_validate_json(fetch(f"ledger/{job_id}.json"))
                    if record.job.job_id != job_id:
                        raise ValueError(f"ledger/{job_id}.json holds another job")
                    records[job_id] = record
            awards = replay([records[i] for i in ids], targets, block_hash)
            weights = emission_weights(
                awards, targets, chain.current_owners(), time.time(), BURN_UID
            )
            chain.publish(weights)
            log.info("light_weights_set evaluations=%s weights=%s", len(ids), weights)
        except Exception as exc:
            log.error("light_weights_retry error=%s %s", type(exc).__name__, exc)
        if stop.wait(PUBLISH_SECONDS):
            return
