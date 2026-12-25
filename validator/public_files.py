"""The validator's public files, kept in public storage where the website reads them.

Nothing public is served from the validator's machine. A file is uploaded when what
it shows changes; a file that carries the time is also uploaded again once its copy
is REFRESH_SECONDS old, so readers can tell a quiet subnet from a stopped validator.
"""

from __future__ import annotations

import hashlib
import json
import logging

from shared.artifacts import ArtifactStore
from validator.state import State

log = logging.getLogger(__name__)

REFRESH_SECONDS = 300


def _shown(data: bytes) -> str:
    """Identify what a document shows, apart from the time and block it was written at."""
    document = json.loads(data)
    for moving in ("updated_at", "finalized_block"):
        document.pop(moving, None)
    return hashlib.sha256(json.dumps(document, sort_keys=True).encode()).hexdigest()


def publish_file(
    state: State, store: ArtifactStore, key: str, data: bytes, now: float, *, timed: bool = False
) -> None:
    """Upload a public JSON file when it is due; a failed upload stays owed and is retried."""
    marker = f"published:{key}"
    content = _shown(data) if timed else hashlib.sha256(data).hexdigest()
    last = json.loads(state.metadata(marker) or "null")
    if last and last["content"] == content and (not timed or now - last["at"] < REFRESH_SECONDS):
        return
    try:
        store.write_bytes(key, data, content_type="application/json")
    except Exception as exc:
        log.warning("public_file_retry key=%s error=%s", key, type(exc).__name__)
        return
    state.set_metadata(marker, json.dumps({"content": content, "at": now}))


class DashboardGroup:
    """Stage a single controller tick. Only the two clocks are coupled."""

    def __init__(self) -> None:
        self.files: dict[str, tuple[bytes, str, bool]] = {}

    def stage(
        self,
        state: State,
        store: ArtifactStore,
        key: str,
        data: bytes,
        now: float,
        *,
        timed: bool = False,
    ) -> None:
        content = _shown(data) if timed else hashlib.sha256(data).hexdigest()
        self.files[key] = (data, content, timed)

    def flush(self, state: State, store: ArtifactStore, now: float, block: int) -> None:
        snapshot, index = "dashboard/snapshot.json", "dashboard/index.json"
        marker = "published:dashboard-group-v1"
        previous = json.loads(state.metadata(marker) or "null")
        if previous and (block < previous["block"] or now < previous["at"]):
            log.warning("dashboard_group_regression block=%d", block)
            return
        for key in (snapshot, index):
            doc = json.loads(self.files[key][0])
            if (doc["updated_at"], doc["finalized_block"]) != (now, block):
                raise ValueError("Inconsistent dashboard group")
        models = [key for key in self.files if key not in (snapshot, index)]
        changed = []
        refresh = not previous or previous["pending"] or now - previous["at"] >= REFRESH_SECONDS
        for key, (_, content, timed) in self.files.items():
            last = json.loads(state.metadata(f"published:{key}") or "null")
            if last and last["at"] > now:
                log.warning("dashboard_group_regression block=%d", block)
                return
            if not last or last["content"] != content:
                changed.append(key)
            if timed and previous and (not last or last["at"] != previous["at"]):
                refresh = True
        if not refresh and not changed:
            return

        # A crash or partial write must force a new complete pair, even if content reverts.
        state.set_metadata(marker, json.dumps(dict(at=now, block=block, pending=True)))
        written = 0
        for key in [k for k in models if k in changed] + [snapshot, index]:
            data, content, timed = self.files[key]
            role = "model" if not timed else ("snapshot" if key == snapshot else "index")
            # A timeout may happen after storage accepted the bytes. Invalidate the
            # old digest first, even if the next generation reverts to that digest.
            state.set_metadata(f"published:{key}", "null")
            try:
                store.write_bytes(key, data, content_type="application/json")
            except Exception:
                log.warning(
                    "dashboard_group_retry block=%d at=%.6f object=%s writes=%d",
                    block,
                    now,
                    role,
                    written,
                )
                return
            written += 1
            state.set_metadata(f"published:{key}", json.dumps(dict(content=content, at=now)))
        state.set_metadata(marker, json.dumps(dict(at=now, block=block, pending=False)))
        log.info(
            "dashboard_group_written block=%d at=%.6f models=%d snapshot=1 index=1",
            block,
            now,
            written - 2,
        )
