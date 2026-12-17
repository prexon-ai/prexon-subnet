"""Vast.ai rentals for the validator's GPU sessions (https://docs.vast.ai/api-reference).

shortcut: Vast has no rental time limit, so only this validator deletes an instance: at the
session's end or its deadline. If the validator is down for long, a rented
instance keeps billing; add an outside watchdog with its own Vast key if that matters.
"""

from __future__ import annotations

import json
import logging
import math
import shlex
import time
from collections.abc import Collection
from typing import Any

import httpx

from evaluation.config import SSH_PUBLIC_KEY, VAST_BASE_URL, hf_token
from evaluation.lium_api import RentalRefused
from shared.contracts import EvaluationJob
from shared.targets import TargetConfig
from validator.providers.lium import launch_worker

log = logging.getLogger(__name__)

# Vast's names for the GPU types competitions name (hardware.gpu_type, Lium's naming).
GPU_NAMES = {
    "RTX PRO 6000 Blackwell Server Edition": ["RTX PRO 6000 S"],
    "RTX PRO 6000 Blackwell": ["RTX PRO 6000 S", "RTX PRO 6000 WS", "RTX PRO 6000 Max-Q"],
}
# Vast's measured speed score: healthy RTX PRO 6000 hosts list about 280; degraded ones
# (low memory bandwidth, broken benchmarks) list 10 to 240. shortcut: listings miss a GPU that
# throttles under load (a 600 W host ran at 390 MHz, ~6x slower, past max_job_seconds); if jobs
# time out, make the worker check its clock.
MIN_DLPERF = 250
# Vast never gives up on an instance that cannot start (a stuck image pull keeps billing):
# one not running this long after its start counts as failed. The test instance took 19 min.
STARTUP_SECONDS = 3600
# Vast documents that an instance in these states never reaches running.
FAILED_STATUSES = frozenset({"exited", "offline", "unknown"})


class VastProvider:
    def __init__(
        self, api_key: str, max_cost: float, *, client: httpx.Client | None = None
    ) -> None:
        if not api_key:
            raise ValueError("VAST_API_KEY is required for Vast.ai rentals")
        self.max_cost = max_cost
        self.client = client or httpx.Client(
            base_url=VAST_BASE_URL.rstrip("/") + "/",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=30,
        )

    def build_request(
        self, session: dict[str, Any], target: TargetConfig, avoid: Collection[int] = ()
    ) -> dict[str, Any]:
        hf_token()  # The worker downloads the target with it: refuse before renting, not after.
        hardware = target.hardware
        gpus = GPU_NAMES.get(hardware.gpu_type)
        if gpus is None:
            raise ValueError(f"No Vast.ai GPU name for {hardware.gpu_type}")
        hours = max(1, math.ceil((session["deadline"] - session["started_at"]) / 3600))
        price = min(hardware.max_price_per_gpu_hour, self.max_cost / (hardware.gpu_count * hours))
        return {
            "provider": "vast",
            "label": f"prexon-{session['id']}",
            # Vast reports memory in MB and download speed in Mbps.
            "offers": {
                "gpu_name": {"in": gpus},
                "num_gpus": {"eq": hardware.gpu_count},
                "gpu_ram": {"gte": hardware.min_vram_gb * 1000},
                "cpu_cores_effective": {"gte": hardware.min_cpus},
                "cpu_ram": {"gte": hardware.min_ram_gb * 1000},
                "disk_space": {"gte": hardware.min_disk_gb},
                "inet_down": {"gte": hardware.min_download_mbps},
                "dlperf": {"gte": MIN_DLPERF},
                # Machines too slow for an earlier head.
                **({"machine_id": {"notin": sorted(avoid)}} if avoid else {}),
                "dph_total": {"lte": price * hardware.gpu_count},
                "verified": {"eq": True},
                "rentable": {"eq": True},
                "rented": {"eq": False},
                "type": "ondemand",
                # Scores do not depend on speed, but a faster pod finishes sooner: full power
                # first (Vast ignores a second sort key, so rent sorts by price within it).
                "order": [["gpu_max_power", "desc"]],
                "limit": 20,
            },
            "image": target.worker_image,
            "disk": hardware.min_disk_gb,
            "max_price_per_gpu_hour": price,
            # The controller waits this long for an ambiguous rental to surface.
            "termination_hours": hours,
        }

    def rent(self, session_id: str, request: dict[str, Any]) -> str:
        if request.get("provider") != "vast":
            raise RentalRefused(400, "request_for_another_provider")
        # Vast has no idempotency key: a create that looked failed may have rented anyway.
        existing = self.recover(session_id)
        if existing:
            return existing
        response = self.client.post("v0/bundles/", json=request["offers"])
        response.raise_for_status()
        offers = sorted(
            response.json().get("offers") or [],
            key=lambda o: (-(o.get("gpu_max_power") or 0), o.get("dph_total") or 0),
        )
        if not offers:
            raise RentalRefused(409, "no_offer_matches_spec")
        key = SSH_PUBLIC_KEY.expanduser().read_text().strip()
        body = {
            "image": request["image"],
            "disk": request["disk"],
            "label": request["label"],
            "runtype": "ssh",
            "target_state": "running",
            "cancel_unavail": True,
            # The key goes in with the instance; launches retry until SSH accepts it.
            "onstart": "mkdir -p /root/.ssh && echo "
            + shlex.quote(key)
            + " >> /root/.ssh/authorized_keys && chmod 600 /root/.ssh/authorized_keys",
        }
        refused = RentalRefused(409, "offers_taken")
        for offer in offers:
            response = self.client.put(f"v0/asks/{int(offer['id'])}/", json=body)
            if response.status_code in (404, 410):
                continue  # rented by someone else since the search
            if 400 <= response.status_code < 500 and response.status_code != 429:
                data = response.json() if response.content else {}
                refused = RentalRefused(response.status_code, str(data.get("error") or ""))
                if response.status_code in (401, 402, 403):
                    raise refused  # the account, not this offer: no other offer will do
                # One host refusing (Vast says invalid_args for many reasons) leaves the others.
                log.warning(
                    "vast_offer_refused offer=%s status=%s error=%s msg=%s",
                    offer["id"],
                    response.status_code,
                    data.get("error"),
                    data.get("msg"),
                )
                continue
            response.raise_for_status()
            data = response.json()
            if data.get("success") is not True or not data.get("new_contract"):
                raise RuntimeError("Vast.ai did not confirm an instance")
            return str(int(data["new_contract"]))
        raise refused

    def status(self, pod_id: str) -> dict[str, Any]:
        response = self.client.get(f"v0/instances/{int(pod_id)}/")
        if response.status_code == 404:
            return {"status": "deleted"}
        response.raise_for_status()
        instance = response.json().get("instances") or {}
        if not instance:
            return {"status": "deleted"}
        actual = str(instance.get("actual_status") or "").lower()
        price = float(instance.get("dph_total") or 0)
        started = float(instance.get("start_date") or 0)
        age = max(0.0, time.time() - started) if started else 0.0
        if actual == "running":
            state = "running"
        elif actual in FAILED_STATUSES or age > STARTUP_SECONDS:
            state = "failed"
        else:
            state = "pending"
        pod: dict[str, Any] = {
            "status": state,
            "price": price,
            "machine_id": instance.get("machine_id"),
        }
        # Vast reports no spend: the hourly price since the start (bandwidth is extra).
        if started:
            pod["spend_to_date"] = price * age / 3600
        if instance.get("ssh_host") and instance.get("ssh_port"):
            pod["ssh_connect_cmd"] = (
                f"ssh -p {int(instance['ssh_port'])} root@{instance['ssh_host']}"
            )
        return pod

    def recover(self, session_id: str) -> str | None:
        label = f"prexon-{session_id}"
        response = self.client.get(
            "v1/instances/",
            params={
                "select_filters": json.dumps({"label": {"eq": label}}),
                "select_cols": json.dumps(["id", "label"]),
            },
        )
        response.raise_for_status()
        matches = [i for i in response.json().get("instances") or [] if i.get("label") == label]
        if len(matches) > 1:
            raise RuntimeError("Multiple instances found for one rental identity")
        return str(int(matches[0]["id"])) if matches else None

    def delete(self, pod_id: str) -> None:
        response = self.client.delete(f"v0/instances/{int(pod_id)}/")
        if response.status_code != 404:
            response.raise_for_status()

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
