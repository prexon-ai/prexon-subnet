from pathlib import Path, PurePosixPath

import yaml

from validator.config import ROOT, UPLOAD_POLICY_PATH, UPLOAD_STATE_PATH


def test_compose_api_mounts_config_and_policy_read_only_and_gets_only_s3_secrets():
    # The owner's validator runs on the host under pm2; this file runs only the upload API.
    root = Path(__file__).resolve().parents[2]
    compose = yaml.safe_load((root / "docker/compose.yaml").read_text())
    assert set(compose["services"]) == {"api"}
    api = compose["services"]["api"]
    mounts = {}
    for volume in api["volumes"]:
        # Missing host paths must stop Compose, not appear as root-owned directories.
        assert volume["type"] == "bind" and volume["bind"]["create_host_path"] is False
        source = (root / "docker" / volume["source"]).resolve()
        mounts[volume["target"]] = (source, volume.get("read_only", False))
    assert mounts["/app/validator/config.py"] == (root / "validator/config.py", True)
    # config.py anchors paths to the checkout: the host checkout, or /app in the container.
    # A read-only directory mount keeps the validator's atomic replacement visible.
    policy = UPLOAD_POLICY_PATH.relative_to(ROOT)
    state = UPLOAD_STATE_PATH.relative_to(ROOT)
    assert mounts[str(PurePosixPath("/app") / policy.parent)] == (root / policy.parent, True)
    assert mounts[str(PurePosixPath("/app") / state.parent)] == (root / state.parent, False)
    assert set(api["environment"]) == {"S3_ACCESS_KEY_ID", "S3_SECRET_ACCESS_KEY"}
    assert api["ports"] == ["127.0.0.1:8080:8080"]
    # Docker reports the container unhealthy when /api/health stops answering.
    assert "http://127.0.0.1:8080/api/health" in " ".join(api["healthcheck"]["test"])
    # The validator writes the policy with mode 0640, so the API runs as its user.
    assert api["user"].startswith("${API_CONTAINER_USER:?")
    assert "PREXON_" not in (root / "docker/Dockerfile.api").read_text()


def test_compose_light_validator_gets_no_secrets_and_a_read_only_wallet():
    root = Path(__file__).resolve().parents[2]
    compose = yaml.safe_load((root / "docker/compose.validator.yaml").read_text())
    (validator,) = compose["services"].values()
    assert set(validator["environment"]) == {
        "PREXON_NETWORK",
        "PREXON_NETUID",
        "PREXON_WALLET_NAME",
        "PREXON_WALLET_HOTKEY",
        "PREXON_WALLET_PATH",
    }
    assert "env_file" not in validator and "ports" not in validator
    assert [(v["target"], v["read_only"]) for v in validator["volumes"]] == [("/wallets", True)]
    assert "command" not in validator  # light mode is the image's default
