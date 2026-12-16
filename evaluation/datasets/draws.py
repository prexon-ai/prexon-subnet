"""Pinned Hugging Face dataset files: listing, fetching and reading rows, and row filters."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from evaluation.config import hf_token
from shared.targets import DatasetPool, TargetConfig

# Keys and tokens that leak into public code: such rows are never drawn, nor published.
SECRET = re.compile(
    r"AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9_-]{20,}"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY|xox[baprs]-[A-Za-z0-9-]{10,}"
)


def keep(text: str, kind: str) -> bool:
    """Whether a row makes a fair prompt: prose that is mostly sentences, or readable code."""
    if not text.strip() or SECRET.search(text):
        return False
    lines = text.splitlines()
    if kind == "code":
        return max(map(len, lines)) <= 1000 and sum(c.isalnum() for c in text) >= len(text) / 4
    # Menus, link lists and tables are mostly short lines: keep pages whose text is sentences.
    sentences = sum(len(line) for line in lines if len(line.split()) >= 8)
    return sentences >= sum(map(len, lines)) / 2


def list_files(pool: DatasetPool, cache: Path) -> list[str]:
    """Every parquet file under the pool's folders, sorted; listed once per pinned revision."""
    listing = cache / "listings" / f"{pool.repo_id.replace('/', '--')}@{pool.revision}.json"
    if listing.exists():
        files: dict[str, list[str]] = json.loads(listing.read_text())
    else:
        from huggingface_hub import HfApi

        api = HfApi(token=hf_token())
        files = {
            folder: sorted(
                entry.path
                for entry in api.list_repo_tree(
                    pool.repo_id,
                    repo_type="dataset",
                    revision=pool.revision,
                    path_in_repo=folder,
                    recursive=True,
                )
                if entry.path.endswith(".parquet") and hasattr(entry, "size")
            )
            for folder in sorted(set(pool.folders))
        }
        listing.parent.mkdir(parents=True, exist_ok=True)
        listing.write_text(json.dumps(files))
    found = sorted({path for folder in pool.folders for path in files.get(folder, [])})
    if not found:
        raise ValueError(f"No parquet files in {pool.repo_id} under {list(pool.folders)}")
    return found


def fetch(pool: DatasetPool, file: str, directory: Path) -> Path:
    # shortcut: downloads whole files (about 3.5 GB a round); read only the drawn row groups
    # over HTTP ranges if download time or disk space ever becomes the limit.
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            pool.repo_id,
            file,
            repo_type="dataset",
            revision=pool.revision,
            token=hf_token(),
            local_dir=directory,
        )
    )


def group_sizes(path: Path) -> list[int]:
    import pyarrow.parquet as pq

    metadata = pq.ParquetFile(path).metadata
    return [metadata.row_group(i).num_rows for i in range(metadata.num_row_groups)]


def read_group(path: Path, group: int, column: str) -> list[str]:
    import pyarrow.parquet as pq

    values = pq.ParquetFile(path).read_row_group(group, columns=[column]).column(0).to_pylist()
    return [value if isinstance(value, str) else "" for value in values]


def load_tokenizer(target: TargetConfig) -> Any:
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ValueError("Drawing prompts requires: uv sync --extra datasets") from exc
    return AutoTokenizer.from_pretrained(
        target.model_id,
        revision=target.revision,
        subfolder=target.tokenizer_subfolder,
        trust_remote_code=False,
        token=hf_token(),
    )
