"""Run and export a pinned public SpecForge training recipe."""

from __future__ import annotations

import importlib.metadata
import json
import subprocess
from collections.abc import Callable
from pathlib import Path

from evaluation.config import hf_token
from shared.checkpoints import sha256_file, validate_checkpoint
from shared.targets import TargetConfig


def train_and_export(
    target: TargetConfig,
    recipe_path: Path,
    run_dir: Path,
    checkpoint: Path,
    output: Path,
    *,
    specforge_version: str = "0.2.0",
    snapshot_resolver: Callable[[str, str], str] | None = None,
) -> None:
    import yaml

    recipe = yaml.safe_load(recipe_path.read_text())
    if not isinstance(recipe, dict):
        raise ValueError("Expected a training recipe mapping")
    if recipe.get("model", {}).get("trust_remote_code"):
        raise ValueError("Training recipes must not enable remote code")
    if importlib.metadata.version("specforge") != specforge_version:
        raise ValueError("Installed SpecForge does not match the requested version")
    if output.exists():
        raise ValueError("Export directory already exists")
    if snapshot_resolver is None:
        from huggingface_hub import snapshot_download

        def snapshot_resolver(model: str, revision: str) -> str:
            return str(snapshot_download(repo_id=model, revision=revision, token=hf_token()))

    snapshot = snapshot_resolver(target.model_id, target.revision)
    parent = recipe_path.resolve().parent
    model = recipe.setdefault("model", {})
    if recipe.get("training", {}).get("strategy") != "dflash":
        raise ValueError("DFlash2 training requires training.strategy=dflash")
    if not model.get("draft_model_config"):
        raise ValueError("An explicit DFlash2 draft_model_config is required")
    config_path = parent / model["draft_model_config"]  # An absolute path replaces parent.
    data = json.loads(config_path.read_text())
    if data.get("architectures") != ["DFlash2DraftModel"] or "auto_map" in data:
        raise ValueError("Expected a data-only DFlash2DraftModel config")
    model.update(
        target_model_path=snapshot,
        trust_remote_code=False,
        draft_model_config=str(config_path.resolve()),
    )
    for key in ("train_data_path", "prompts_path", "hidden_states_path", "cache_dir"):
        value = recipe.get("data", {}).get(key)
        if value and not Path(value).is_absolute():
            recipe["data"][key] = str((parent / value).resolve())
    run_dir.mkdir(parents=True, exist_ok=True)
    recipe["output_dir"] = str((run_dir / "training").resolve())
    resolved = run_dir / "recipe.yaml"
    resolved.write_text(yaml.safe_dump(recipe, sort_keys=False))
    subprocess.run(
        ["specforge", "train", "--config", str(resolved.resolve())],
        check=True,
        cwd=recipe_path.resolve().parent,
    )
    if not checkpoint.is_dir():
        raise ValueError("Requested training checkpoint does not exist after training")
    subprocess.run(
        [
            "specforge",
            "export",
            "--to",
            "hf",
            "--checkpoint",
            str(checkpoint.resolve()),
            "--draft-config",
            recipe["model"]["draft_model_config"],
            "--embedding-source",
            snapshot,
            "--output-dir",
            str(output.resolve()),
        ],
        check=True,
    )
    validate_checkpoint(output, target.policy.max_checkpoint_bytes)
    (run_dir / "training-record.json").write_text(
        json.dumps(
            {
                "target_id": target.model_id,
                "target_revision": target.revision,
                "competition_id": target.competition_id,
                "recipe_sha256": sha256_file(resolved),
                "specforge_version": specforge_version,
                "export": str(output.resolve()),
            },
            indent=2,
        )
        + "\n"
    )
