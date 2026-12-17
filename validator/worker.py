from __future__ import annotations

import argparse
import asyncio
import fcntl
import io
import os
import signal
import tarfile
import tempfile
import time
from pathlib import Path

import httpx

from shared.artifacts import download_url
from shared.contracts import EvaluationJob, EvaluationResult, JobProgress
from validator.jobs import run_job

LOG_TAIL_BYTES = 1024**2


def upload_logs(url: str, folder: Path, launcher: Path) -> None:
    """Send the end of each log of a failed job to private storage, for diagnosis only."""
    try:
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
            for path in [launcher, *sorted(folder.rglob("*.log"))]:
                if not path.is_file():
                    continue
                with path.open("rb") as log:
                    log.seek(max(0, path.stat().st_size - LOG_TAIL_BYTES))
                    data = log.read(LOG_TAIL_BYTES)
                name = path.name if path == launcher else str(path.relative_to(folder))
                info = tarfile.TarInfo(name)
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
        httpx.put(url, content=buffer.getvalue(), timeout=120).raise_for_status()
    except Exception:
        pass  # Diagnostics must never cost the job its result.


def main() -> None:
    parser = argparse.ArgumentParser(description="Prexon temporary GPU evidence worker")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--job", type=Path)
    source.add_argument("--job-url")
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--result", type=Path)
    destination.add_argument("--result-url")
    parser.add_argument("--progress-url")
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/prexon-worker"))
    args = parser.parse_args()
    os.umask(0o077)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.work_dir) as temp:
        path = args.job or Path(temp) / "job.json"
        if args.job_url:
            download_url(args.job_url, path, 16 * 1024**2)
        job = EvaluationJob.model_validate_json(path.read_bytes())
        # Remote relaunches of the same job cannot run GPU work concurrently.
        with (args.work_dir / f"{job.job_id}.lock").open("w") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return
            cached = args.work_dir / f"{job.job_id}.result.json"
            if cached.exists():
                data = cached.read_bytes()
            else:

                def report(progress: JobProgress) -> None:
                    try:
                        httpx.put(
                            args.progress_url, content=progress.model_dump_json(), timeout=30
                        ).raise_for_status()
                    except httpx.HTTPError:
                        pass  # Progress only feeds the dashboard; the job goes on without it.

                async def execute() -> EvaluationResult:
                    running = asyncio.create_task(
                        run_job(
                            job,
                            Path(temp) / "evaluation",
                            allow_file=bool(args.job),
                            progress=report if args.progress_url else None,
                        )
                    )
                    loop = asyncio.get_running_loop()
                    loop.add_signal_handler(signal.SIGTERM, running.cancel)
                    try:
                        return await asyncio.wait_for(
                            running, max(0.001, job.deadline - time.time())
                        )
                    finally:
                        loop.remove_signal_handler(signal.SIGTERM)

                result: EvaluationResult | None = None
                try:
                    result = asyncio.run(execute())
                finally:
                    # Sent by the validator's launcher; the evaluation's own logs die with `temp`.
                    if (url := os.environ.get("PREXON_LOGS_URL")) and (
                        result is None or result.status == "inconclusive"
                    ):
                        upload_logs(url, Path(temp) / "evaluation", args.work_dir / "launcher.log")
                data = result.model_dump_json().encode()
                cached.write_bytes(data)
            if args.result_url:
                response = httpx.put(args.result_url, content=data, timeout=120)
                response.raise_for_status()
            else:
                args.result.parent.mkdir(parents=True, exist_ok=True)
                args.result.write_bytes(data)


if __name__ == "__main__":
    main()
