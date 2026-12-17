"""GPU rentals from Lium first, and from Vast.ai when Lium has no machine for the request.

A Vast.ai pod's id is stored as `vast:<instance>`; any other id is Lium's.
"""

from __future__ import annotations

import logging
from collections.abc import Collection
from typing import Any

from evaluation.lium_api import RentalRefused
from shared.contracts import EvaluationJob
from shared.targets import TargetConfig
from validator.providers.lium import LiumProvider
from validator.providers.vast import VastProvider

log = logging.getLogger(__name__)
VAST = "vast:"


class FallbackProvider:
    def __init__(self, lium: LiumProvider | None, vast: VastProvider | None) -> None:
        if lium is None and vast is None:
            raise ValueError("Set LIUM_API_KEY or VAST_API_KEY for GPU rentals")
        self.lium, self.vast = lium, vast

    def build_request(
        self, session: dict[str, Any], target: TargetConfig, avoid: Collection[int] = ()
    ) -> dict[str, Any]:
        """Both providers' requests, leaving out one that cannot build (a stale Lium template)."""
        requests: dict[str, dict[str, Any]] = {}
        for name, provider in (("lium", self.lium), ("vast", self.vast)):
            if provider is None:
                continue
            try:
                requests[name] = provider.build_request(session, target, avoid)
            except Exception as exc:
                log.warning("rental_request_unavailable provider=%s error=%s", name, exc)
        if not requests:
            raise RuntimeError("No GPU provider can build this rental")
        return {
            # The controller reads these: the price ceiling and how long a lost rental lives.
            "max_price_per_gpu_hour": min(r["max_price_per_gpu_hour"] for r in requests.values()),
            "termination_hours": max(r["termination_hours"] for r in requests.values()),
            **requests,
        }

    def rent(self, session_id: str, request: dict[str, Any]) -> str:
        if self.lium is not None and "lium" in request:
            try:
                return self.lium.rent(session_id, request["lium"])
            except RentalRefused as exc:
                if self.vast is None or "vast" not in request:
                    raise
                log.info("lium_refused session=%s reason=%s", session_id, exc.code or exc.status)
        if self.vast is None or "vast" not in request:
            raise RentalRefused(409, "no_provider_for_request")
        return VAST + self.vast.rent(session_id, request["vast"])

    def _route(self, pod_id: str) -> tuple[LiumProvider | VastProvider, str]:
        provider = self.vast if pod_id.startswith(VAST) else self.lium
        if provider is None:
            raise RuntimeError(f"No provider configured for pod {pod_id}")
        return provider, pod_id.removeprefix(VAST)

    def status(self, pod_id: str) -> dict[str, Any]:
        provider, pod = self._route(pod_id)
        return provider.status(pod)

    def delete(self, pod_id: str) -> None:
        provider, pod = self._route(pod_id)
        provider.delete(pod)

    def launch(
        self,
        pod_id: str,
        job: EvaluationJob,
        job_url: str,
        result_url: str,
        progress_url: str,
        logs_url: str,
    ) -> None:
        provider, pod = self._route(pod_id)
        provider.launch(pod, job, job_url, result_url, progress_url, logs_url)

    def recover(self, session_id: str) -> str | None:
        if self.lium is not None and (pod := self.lium.recover(session_id)):
            return pod
        if self.vast is not None and (pod := self.vast.recover(session_id)):
            return VAST + pod
        return None
