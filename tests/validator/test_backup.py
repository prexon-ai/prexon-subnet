from shared.artifacts import ArtifactStore
from tests.validator.test_ledger import decided
from validator.backup import BACKUP_KEY, backup_state, restore_state
from validator.config import STATE_BACKUP_SECONDS
from validator.state import State


def test_a_lost_database_comes_back_from_the_private_backup(tmp_path):
    state, _, _ = decided(tmp_path)
    private = ArtifactStore(str(tmp_path / "private"))
    path = tmp_path / "restored.sqlite"
    assert not restore_state(private, path) and not path.exists()
    backup_state(state, private, 21700)
    awards, evaluations = state.awards(), state.evaluations()
    state.close()
    (tmp_path / "state.sqlite").unlink()
    assert restore_state(private, path)
    restored = State(path)
    assert restored.awards() == awards
    assert restored.evaluations() == evaluations


def test_a_copy_is_uploaded_after_each_decision_and_at_least_hourly(tmp_path, monkeypatch):
    state, _, _ = decided(tmp_path)
    private = ArtifactStore(str(tmp_path / "private"))
    uploads = []
    write = private.write_file
    monkeypatch.setattr(
        private, "write_file", lambda key, source: uploads.append(write(key, source))
    )
    backup_state(state, private, 21700)
    backup_state(state, private, 21701)
    assert len(uploads) == 1 and private.exists(BACKUP_KEY)
    state.connection.execute("UPDATE jobs SET decision=NULL WHERE rowid=2")
    backup_state(state, private, 21702)
    backup_state(state, private, 21702 + STATE_BACKUP_SECONDS)
    assert len(uploads) == 3
