"""Count the rows of a conversation pool that share a template, for its template cap.

    python -m evaluation.datasets.templates --competition <model id> --pool <category> --cap 5

Reads every file of the pool (downloaded to --files, or the copies already there), counts
the rows a round may draw by template, and writes competitions/templates/<category>.json
with every template that has more rows than the cap. Set the pool's "template_cap" to the
cap and its "templates" to the printed hash. Anyone can run it again to check the file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from evaluation.config import DATASET_CACHE
from evaluation.datasets import draws
from evaluation.datasets.sampling import pool_columns, template_key, usable
from shared import targets
from shared.targets import DatasetPool


def count(pool: DatasetPool, files: Path, longest: int) -> Counter[str]:
    counts: Counter[str] = Counter()
    columns = pool_columns(pool)
    for file in draws.list_files(pool, DATASET_CACHE):
        path = draws.fetch(pool, file, files)
        for group in range(len(draws.group_sizes(path))):
            for record in draws.read_records(path, group, columns):
                found = usable(pool, record, longest)
                if found is not None:
                    counts[template_key(pool, record, found[0])] += 1
        print(f"{file}: {sum(counts.values()):,} rows, {len(counts):,} templates", flush=True)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--competition", required=True)
    parser.add_argument("--pool", required=True, help="the pool's category")
    parser.add_argument("--cap", type=int, required=True)
    parser.add_argument("--files", type=Path, help="where the pool's files are kept")
    args = parser.parse_args()
    target = targets.find_competition(args.competition)
    assert target.datasets is not None
    pool = next(p for p in target.datasets.pools if p.category == args.pool)
    if pool.format == "text" or args.cap < 1:
        parser.error("Template caps are for conversation and question pools, at least 1")
    files = args.files or DATASET_CACHE / "pools" / pool.repo_id.replace("/", "--")
    counts = count(pool, files, target.datasets.longest())
    common = {k: n for k, n in sorted(counts.items()) if n > args.cap}
    data = json.dumps({"cap": args.cap, "counts": common}, separators=(",", ":")).encode()
    path = targets.COMPETITIONS_DIR / "templates" / f"{pool.category}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(data)
    print(
        f"{pool.category}: {sum(counts.values()):,} rows, {len(counts):,} templates, "
        f"{len(common):,} above the cap; {path} sha256 {hashlib.sha256(data).hexdigest()}"
    )


if __name__ == "__main__":
    main()
