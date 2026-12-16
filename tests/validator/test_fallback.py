"""Lium first, Vast.ai when Lium has no machine: the providers themselves are faked."""

import pytest

from evaluation.lium_api import RentalRefused
from tests.factories import target
from validator.providers.fallback import FallbackProvider


class Fake:
    def __init__(self, name, refuse=False, broken=False, pod=None):
        self.name, self.refuse, self.broken, self.pod = name, refuse, broken, pod
        self.calls = []

    def build_request(self, session, target, avoid=()):
        if self.broken:
            raise ValueError("Lium template image does not match the immutable worker image")
        return {"max_price_per_gpu_hour": 3, "termination_hours": 24, "from": self.name}

    def rent(self, session_id, request):
        assert request["from"] == self.name
        if self.refuse:
            raise RentalRefused(409, "no_executor")
        return "7" if self.name == "vast" else "lium-pod"

    def status(self, pod_id):
        self.calls.append(("status", pod_id))
        return {"status": "running"}

    def delete(self, pod_id):
        self.calls.append(("delete", pod_id))

    def recover(self, session_id):
        return self.pod


def test_lium_is_tried_first_and_vast_takes_over_when_lium_has_no_machine():
    lium, vast = Fake("lium"), Fake("vast")
    providers = FallbackProvider(lium, vast)
    request = providers.build_request({}, target())
    assert request["termination_hours"] == 24 and set(request) >= {"lium", "vast"}
    assert providers.rent("s", request) == "lium-pod"
    providers.status("lium-pod")
    assert lium.calls == [("status", "lium-pod")]

    lium.refuse = True
    pod = providers.rent("s", request)
    assert pod == "vast:7"
    providers.status(pod)
    providers.delete(pod)
    assert vast.calls == [("status", "7"), ("delete", "7")]  # Vast sees its own id


def test_a_provider_that_cannot_build_a_request_is_skipped():
    providers = FallbackProvider(Fake("lium", broken=True), Fake("vast"))
    request = providers.build_request({}, target())
    assert "lium" not in request
    assert providers.rent("s", request) == "vast:7"
    with pytest.raises(RuntimeError, match="No GPU provider"):
        FallbackProvider(Fake("lium", broken=True), None).build_request({}, target())


def test_a_refusal_with_nowhere_else_to_go_is_a_refusal():
    with pytest.raises(RentalRefused):
        FallbackProvider(Fake("lium", refuse=True), None).rent("s", {"lium": {"from": "lium"}})
    with pytest.raises(ValueError, match="LIUM_API_KEY or VAST_API_KEY"):
        FallbackProvider(None, None)


def test_recovery_looks_at_both_providers():
    assert FallbackProvider(Fake("lium", pod="p"), Fake("vast", pod="9")).recover("s") == "p"
    assert FallbackProvider(Fake("lium"), Fake("vast", pod="9")).recover("s") == "vast:9"
    assert FallbackProvider(Fake("lium"), Fake("vast")).recover("s") is None
