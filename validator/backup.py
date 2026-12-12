"""A copy of the validator's database in private storage, restored when the local file is lost."""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import tempfile
from pathlib import Path

from shared.artifacts import ArtifactStore, download_url
from validator.config import STATE_BACKUP_SECONDS
from validator.state import State

BACKUP_KEY = "state/validator.sqlite3"
MAX_BACKUP_BYTES = 8 * 1024**3


def backup_state(state: State, store: ArtifactStore, now: float) -> None:
    """Upload a copy after a new decision or rental, and at least every STATE_BACKUP_SECONDS.

    Raises when the upload fails; the caller then holds back the public ledger, so the
    ledger never lists a decision the copy lacks.
    """
    changes = state.connection.execute(
        "SELECT (SELECT count(*) FROM jobs WHERE decision IS NOT NULL) || ':' || "
        "(SELECT count(*) FROM sessions WHERE pod_id IS NOT NULL)"
    ).fetchone()[0]
    last = json.loads(state.metadata("state_backup") or "null")
    if last and last["changes"] == changes and now - last["at"] < STATE_BACKUP_SECONDS:
        return
    with tempfile.TemporaryDirectory() as scratch:
        copy = Path(scratch) / "validator.sqlite3"
        with contextlib.closing(sqlite3.connect(copy)) as target:
            state.connection.backup(target)
        store.write_file(BACKUP_KEY, copy)
    state.set_metadata("state_backup", json.dumps({"changes": changes, "at": now}))


def restore_state(store: ArtifactStore, path: Path) -> bool:
    """Put the last copy at `path` if there is one; raises when the store can't be checked."""
    if not store.exists(BACKUP_KEY):
        return False
    partial = path.with_name(path.name + ".restoring")
    download_url(store.url(BACKUP_KEY), partial, MAX_BACKUP_BYTES, allow_file=True)
    os.replace(partial, path)
    return True
