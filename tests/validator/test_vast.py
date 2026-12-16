"""The Vast.ai provider against a fake Vast API: only the HTTP boundary is replaced."""

import json
import time

import httpx
import pytest

from evaluation.lium_api import FAILED_POD_STATUSES, RentalRefused
from evaluation.ssh import ssh_arguments
from tests.factories import target
from validator.providers.vast import VastProvider

SESSION = {"id": "abc", "started_at": 1000.0, "deadline": 1000.0 + 24 * 3600}


def server_edition():
    t = target()
    hardware = t.hardware.model_copy(
        update={"gpu_type": "RTX PRO 6000 Blackwell", "min_download_mbps": 2000}
    )
    return t.model_copy(update={"hardware": hardware})


def fake_vast(handle):
    """A provider whose requests go to `handle(method, path, body)`; it returns (status, json)."""
    calls = []

    def respond(request):
        body = json.loads(request.content) if request.content else None
        calls.append((request.method, request.url.path, body, dict(request.url.params)))
        status, data = handle(request.method, request.url.path, body)
        return httpx.Response(status, json=data)

    client = httpx.Client(
        base_url="https://console.vast.ai/api/", transport=httpx.MockTransport(respond)
    )
    return VastProvider("key", 100, client=client), calls


def test_the_request_asks_vast_for_the_competition_hardware(set_config):
    set_config(HF_TOKEN="hf_secret")
    provider, calls = fake_vast(lambda *_: (500, {}))
    request = provider.build_request(SESSION, server_edition())
    offers = request["offers"]
    assert offers["gpu_name"] == {"in": ["RTX PRO 6000 S", "RTX PRO 6000 WS", "RTX PRO 6000 Max-Q"]}
    assert offers["gpu_ram"] == {"gte": 80_000}  # Vast counts memory in MB
    assert offers["inet_down"] == {"gte": 2000}  # and download speed in Mbps
    assert offers["dlperf"] == {"gte": 250}  # no degraded hosts
    assert offers["order"] == [["gpu_max_power", "desc"]]  # full power first
    # 100 dollars over 24 hours allows 4.17 an hour, above the competition's own 3.
    assert offers["dph_total"] == {"lte": 3} and request["max_price_per_gpu_hour"] == 3
    assert request["label"] == "prexon-abc" and request["termination_hours"] == 24
    assert "hf_secret" not in json.dumps(request)
    assert calls == []  # building a request rents nothing
    assert "machine_id" not in offers
    avoiding = provider.build_request(SESSION, server_edition(), avoid={9, 7})
    assert avoiding["offers"]["machine_id"] == {"notin": [7, 9]}  # too slow before
    with pytest.raises(ValueError, match="No Vast.ai GPU name"):
        provider.build_request(SESSION, target())


def test_rent_takes_the_cheapest_full_power_offer_still_available(set_config, tmp_path):
    key = tmp_path / "id.pub"
    key.write_text("ssh-ed25519 AAAA prexon-lium\n")
    set_config(HF_TOKEN="hf_secret", SSH_PUBLIC_KEY=key)

    def handle(method, path, body):
        if path == "/api/v1/instances/":
            return 200, {"instances": []}
        if path == "/api/v0/bundles/":
            offers = [
                {"id": 10, "gpu_max_power": 300, "dph_total": 1.0},
                {"id": 13, "gpu_max_power": 600, "dph_total": 1.8},
                {"id": 11, "gpu_max_power": 600, "dph_total": 1.5},
                {"id": 12, "gpu_max_power": 600, "dph_total": 1.6},
            ]
            return 200, {"offers": offers}
        if path == "/api/v0/asks/11/":
            return 404, {"success": False, "error": "invalid_args", "msg": "no_such_ask"}
        if path == "/api/v0/asks/12/":
            return 400, {"success": False, "error": "invalid_args", "msg": "host refused"}
        return 200, {"success": True, "new_contract": 777}

    provider, calls = fake_vast(handle)
    request = provider.build_request(SESSION, server_edition())
    assert provider.rent("abc", request) == "777"
    (_, _, created, _) = calls[-1]
    # 11 (the cheapest at 600 W) was taken since the search and 12's host refused: 13 is
    # next, before 10.
    assert [path for _, path, _, _ in calls if "/asks/" in path] == [
        "/api/v0/asks/11/",
        "/api/v0/asks/12/",
        "/api/v0/asks/13/",
    ]
    assert created["label"] == "prexon-abc" and created["image"] == request["image"]
    assert "ssh-ed25519 AAAA prexon-lium" in created["onstart"]
    assert "hf_secret" not in json.dumps(created)


def test_rent_stops_at_an_account_error_and_reports_the_last_refusal(set_config, tmp_path):
    key = tmp_path / "id.pub"
    key.write_text("ssh-ed25519 AAAA prexon-lium\n")
    set_config(HF_TOKEN="hf_secret", SSH_PUBLIC_KEY=key)
    status = 402

    def handle(method, path, body):
        if path == "/api/v1/instances/":
            return 200, {"instances": []}
        if path == "/api/v0/bundles/":
            return 200, {"offers": [{"id": 1, "gpu_max_power": 600}, {"id": 2}]}
        return status, {"success": False, "error": "refused"}

    provider, calls = fake_vast(handle)
    with pytest.raises(RentalRefused) as refused:
        provider.rent("abc", provider.build_request(SESSION, server_edition()))
    assert refused.value.status == 402 and sum("/asks/" in c[1] for c in calls) == 1
    status = 400  # every host refusing: all offers are tried, and the last refusal is raised
    calls.clear()
    with pytest.raises(RentalRefused) as refused:
        provider.rent("abc", provider.build_request(SESSION, server_edition()))
    assert refused.value.code == "refused" and sum("/asks/" in c[1] for c in calls) == 2


def test_rent_reuses_an_instance_an_earlier_attempt_created(set_config):
    set_config(HF_TOKEN="hf_secret")
    provider, calls = fake_vast(
        lambda method, path, body: (200, {"instances": [{"id": 777, "label": "prexon-abc"}]})
    )
    request = provider.build_request(SESSION, server_edition())
    assert provider.rent("abc", request) == "777"
    assert [path for _, path, _, _ in calls] == ["/api/v1/instances/"]  # no second rental
    assert json.loads(calls[0][3]["select_filters"]) == {"label": {"eq": "prexon-abc"}}


def test_rent_is_refused_without_a_matching_offer_or_with_another_providers_request(
    set_config,
):
    set_config(HF_TOKEN="hf_secret")

    def handle(method, path, body):
        return 200, {"instances": []} if path == "/api/v1/instances/" else {"offers": []}

    provider, _ = fake_vast(handle)
    with pytest.raises(RentalRefused) as refused:
        provider.rent("abc", provider.build_request(SESSION, server_edition()))
    assert refused.value.code == "no_offer_matches_spec"
    with pytest.raises(RentalRefused) as refused:
        provider.rent("abc", {"gpu_type": "RTX PRO 6000", "termination_hours": 4})  # Lium's
    assert refused.value.code == "request_for_another_provider"


def test_status_reports_state_price_spend_and_a_usable_ssh_descriptor(set_config, tmp_path):
    set_config(SSH_KNOWN_HOSTS_DIR=tmp_path)
    now = time.time()
    # (Vast's state, minutes since the instance started)
    states = iter([("loading", 30), ("running", 120), ("exited", 120), ("loading", 61)])

    def handle(method, path, body):
        if path == "/api/v0/instances/404/":
            return 404, {"success": False, "error": "not_found"}
        actual, minutes = next(states)
        instance = {
            "actual_status": actual,
            "dph_total": 1.5,
            "start_date": now - minutes * 60,
            "ssh_host": "ssh5.vast.ai",
            "machine_id": 41,
            "ssh_port": 10882,
        }
        return 200, {"instances": instance}

    provider, _ = fake_vast(handle)
    assert provider.status("777")["status"] == "pending"
    pod = provider.status("777")
    assert pod["status"] == "running" and pod["price"] == 1.5 and pod["machine_id"] == 41
    assert pod["spend_to_date"] == pytest.approx(3.0, rel=0.01)
    argv = ssh_arguments(pod["ssh_connect_cmd"], "777")
    assert argv[argv.index("-p") + 1] == "10882" and "root@ssh5.vast.ai" in argv
    assert provider.status("777")["status"] in FAILED_POD_STATUSES
    stuck = provider.status("777")  # still loading an hour after it started
    assert stuck["status"] in FAILED_POD_STATUSES
    assert provider.status("404")["status"] in FAILED_POD_STATUSES


def test_delete_tolerates_an_instance_that_is_already_gone():
    provider, calls = fake_vast(lambda *_: (404, {"success": False, "error": "not_found"}))
    provider.delete("777")
    assert calls[0][:2] == ("DELETE", "/api/v0/instances/777/")
