"""Validator-specific launch on top of the shared Lium rental client."""

from __future__ import annotations

import json
import shlex
import subprocess

from evaluation.lium_api import LiumClient, worker_settings
from evaluation.ssh import ssh_arguments
from shared.contracts import EvaluationJob

_LAUNCH = """import json,os,subprocess,sys
data=json.load(sys.stdin)
os.makedirs('/tmp/prexon-worker',exist_ok=True)
with open('/tmp/prexon-worker/launcher.log','ab') as log:
 subprocess.Popen([sys.executable,'-m','validator.worker','--job-url',data['job_url'],
                   '--result-url',data['result_url'],'--progress-url',data['progress_url']],
                  stdin=subprocess.DEVNULL,
                  stdout=log,stderr=log,start_new_session=True,
                  env={**os.environ,**data['env'],'PREXON_LOGS_URL':data['logs_url']})
"""


def launch_worker(
    ssh_connect_cmd: str,
    pod_id: str,
    job_url: str,
    result_url: str,
    progress_url: str,
    logs_url: str,
) -> None:
    """Start the worker on a rented machine over SSH; every provider's pods run it the same way."""
    settings = worker_settings()
    subprocess.run(
        [
            *ssh_arguments(ssh_connect_cmd, pod_id),
            "/opt/prexon/.venv/bin/python -c " + shlex.quote(_LAUNCH),
        ],
        input=json.dumps(
            {
                "job_url": job_url,
                "result_url": result_url,
                "progress_url": progress_url,
                # An environment value, not a flag: worker images without log upload ignore it.
                "logs_url": logs_url,
                "env": settings,
            }
        ),
        text=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=30,
        check=True,
    )


class LiumProvider(LiumClient):
    def launch(
        self,
        pod_id: str,
        job: EvaluationJob,
        job_url: str,
        result_url: str,
        progress_url: str,
        logs_url: str,
    ) -> None:
        launch_worker(
            self.status(pod_id)["ssh_connect_cmd"],
            pod_id,
            job_url,
            result_url,
            progress_url,
            logs_url,
        )
