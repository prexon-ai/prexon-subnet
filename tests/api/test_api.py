import sys

from fastapi.testclient import TestClient

from api.main import create_app, main


def test_api_offers_upload_authorization_and_nothing_else(tmp_path):
    """Public data is read from public storage; this service only authorizes uploads."""
    client = TestClient(create_app())
    assert client.get("/health").json() == {"status": "ok"}
    assert set(client.get("/openapi.json").json()["paths"]) == {"/health", "/v1/uploads"}
    # Uploads are off until they are configured, and say so in a retryable way.
    assert client.post("/v1/uploads", json={}).status_code == 400
    # api.prexonai.com serves the API at its root; the old /api prefix is gone.
    assert client.post("/api/v1/uploads", json={}).status_code == 404


def test_main_uses_config_port_and_host_override(tmp_path, monkeypatch, set_config):
    calls = []
    monkeypatch.setattr("uvicorn.run", lambda app, *, host, port: calls.append((host, port)))
    set_config(API_HOST="127.0.0.2", API_PORT=9001)
    monkeypatch.setattr(sys, "argv", ["prexon-api"])
    main()
    monkeypatch.setattr(sys, "argv", ["prexon-api", "--host", "0.0.0.0"])
    main()
    assert calls == [("127.0.0.2", 9001), ("0.0.0.0", 9001)]
