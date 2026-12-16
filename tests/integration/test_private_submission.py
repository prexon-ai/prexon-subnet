"""Exercise the role boundaries with real signing, packages and local persistence."""

import time
from types import SimpleNamespace

import httpx
from bittensor_wallet import Keypair
from fastapi.testclient import TestClient

from api.main import create_app
from api.uploads import UploadService
from miner.submit import submit
from shared.artifacts import ArtifactStore
from shared.contracts import Commitment, DashboardSnapshot
from shared.releases import public_release_key
from shared.uploads import submission_key
from tests.factories import evidence
from tests.integration.test_controller import setup_pipeline
from validator.chain import ChainSnapshot
from validator.controller import Controller


def test_signed_upload_chain_similarity_queue_and_winner_release(tmp_path, monkeypatch, set_config):
    controller, state, canonical, chain, provider, target = setup_pipeline(tmp_path)
    hotkey = Keypair.create_from_uri("//Alice")
    now = int(time.time())
    owners = {1: hotkey.ss58_address, 0: "burn"}
    chain.commitments = ()
    chain.current_owners = lambda: owners
    chain.scan = lambda *_: ChainSnapshot(block=100, commitments=chain.commitments)
    staging = ArtifactStore(str(tmp_path / "staging"))
    # The validator reads the uploads bucket (local here); the API presigns into it.
    monkeypatch.setattr("validator.submissions.UPLOAD_STAGING_ROOT", staging.root)
    controller = Controller(controller.targets, state, canonical, chain, provider)
    controller.tick(now)
    # The candidate must arrive through staging; canonical storage has no candidate yet.
    for object_path in (tmp_path / "artifacts/objects").iterdir():
        if object_path.name not in (
            target.qualification_artifact,
            target.public_reference.artifact,
        ):
            object_path.unlink()

    class Presigner:
        def generate_presigned_url(self, operation, **kwargs):
            assert operation == "put_object"
            return "https://s3.hippius.com/staging/" + kwargs["Params"]["Key"]

        def head_object(self, Bucket, Key):  # no hotkey has submitted yet
            error = RuntimeError("missing")
            error.response = {"Error": {"Code": "404"}}
            raise error

        def upload_file(self, source, bucket, key, **_):
            assert key == "used-hotkeys.json"

    set_config(UPLOADS_ENABLED=True)
    monkeypatch.setattr("api.uploads.UPLOAD_STAGING_ROOT", "s3://staging")
    api = TestClient(
        create_app(
            upload_service=UploadService(
                store=ArtifactStore("s3://staging", s3_client=Presigner()),
                public_store=ArtifactStore("s3://public", s3_client=Presigner()),
                clock=time.time,
            ),
        )
    )
    uploaded = []

    def transport(request):
        if request.method == "POST":
            response = api.post(
                request.url.path,
                content=request.content,
                headers={"Content-Type": "application/json"},
            )
            assert response.status_code == 200, response.text
            return httpx.Response(response.status_code, json=response.json())
        assert request.method == "PUT"
        data = request.read()
        assert int(request.headers["Content-Length"]) == len(data)
        staging.write_bytes(request.url.path.removeprefix("/staging/"), data)
        uploaded.append(True)
        return httpx.Response(200)

    def commit(artifact, **_):
        assert uploaded == [True]
        chain.commitments = (
            Commitment(
                netuid=0,
                block=99,
                block_hash="finalized",
                hotkey=hotkey.ss58_address,
                uid=1,
                artifact=artifact,
                submitted_at=now,
            ),
        )

    monkeypatch.setattr("miner.submit.wallet", lambda *_: SimpleNamespace(hotkey=hotkey))
    monkeypatch.setattr("miner.submit.commit_artifact", commit)
    digest = submit(
        tmp_path / "head.tar.gz",
        netuid=0,
        network="finney",
        api_url="https://api.prexonai.com/v1",
        wallet_name="miner",
        wallet_hotkey="default",
        wallet_path="~/.bittensor/wallets",
        targets=(),
        max_upload_bytes=4 * 1024**3 + 2 * 1024**2,
        client=httpx.Client(transport=httpx.MockTransport(transport)),
    )
    assert staging.exists(submission_key(target.competition_id, hotkey.ss58_address, digest))
    assert not canonical.exists(f"objects/{digest}")
    controller.tick(now + 1)
    assert state.target_ready_count(target) == 1
    assert state.similarity_verdict(chain.commitments[0].identity)["outcome"] == "pass"
    assert canonical.exists(f"objects/{digest}")
    # Nothing about the head is published before it has won.
    public = controller.public_store
    pending = DashboardSnapshot.model_validate_json(public.read_bytes("dashboard/snapshot.json"))
    assert (pending.submissions, pending.releases) == ((), ())
    assert provider.rents == []
    controller.tick(now + 21600)
    job = provider.jobs[0]
    result = evidence(job).model_copy(
        update={"started_at": now + 21601, "finished_at": now + 21602}
    )
    canonical.write_bytes(f"jobs/{job.job_id}/result.json", result.model_dump_json().encode())
    controller.tick(now + 21603)
    assert len(state.awards()) == 1
    published = public.read_bytes("dashboard/snapshot.json")
    snapshot = DashboardSnapshot.model_validate_json(published)
    winner, release = snapshot.winners[0], snapshot.releases[0]
    assert (winner.hotkey, winner.share) == (hotkey.ss58_address, 0.5)
    assert release.source_artifact == digest
    # The released package is the exact file the miner uploaded.
    assert public.read_bytes(public_release_key(digest)) == (tmp_path / "head.tar.gz").read_bytes()
    assert b"s3.hippius.com" not in published
    state.close()
