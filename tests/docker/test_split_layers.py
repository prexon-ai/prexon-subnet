import gzip
import hashlib
import importlib.util
import io
import json
import os
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("split_layers", ROOT / "docker" / "split_layers.py")
assert _spec is not None and _spec.loader is not None
split_layers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(split_layers)


def _blob(out: Path, digest: str) -> bytes:
    return (out / "blobs" / "sha256" / digest.removeprefix("sha256:")).read_bytes()


def test_layers_rebuild_the_tree_and_keep_hardlinks_together(tmp_path: Path) -> None:
    src = tmp_path / "src"
    (src / "a" / "b").mkdir(parents=True)
    (src / "c").mkdir()
    (src / "c").chmod(0o1777)
    (src / "a" / "b" / "f").write_bytes(b"hi")
    os.link(src / "a" / "b" / "f", src / "c" / "g")
    (src / "c" / "sym").symlink_to("../a/b/f")
    for i in range(3):
        (src / "a" / "b" / f"big{i}").write_bytes(os.urandom(4_000_000))
        (src / "c" / f"big{i}").write_bytes(os.urandom(4_000_000))
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w") as tar:
        tar.add(src, arcname=".")
    stream.seek(0)
    out = tmp_path / "oci"
    out.mkdir()

    # The compressor holds a few MB before writing, so layers here are several MB.
    layers = split_layers.split(stream, str(out), 3_000_000, {"a/b/f": "7", "c/g": "7"})
    inspect = {"Config": {"Env": ["A=1"], "Cmd": ["sleep", "infinity"], "Hostname": ""}}
    split_layers.write_layout(str(out), layers, inspect, "prexonai/worker:test")

    entry = json.loads((out / "index.json").read_text())["manifests"][0]
    assert entry["annotations"]["io.containerd.image.name"] == "docker.io/prexonai/worker:test"
    manifest = json.loads(_blob(out, entry["digest"]))
    config = json.loads(_blob(out, manifest["config"]["digest"]))
    assert config["config"] == {"Env": ["A=1"], "Cmd": ["sleep", "infinity"]}
    assert len(manifest["layers"]) > 2
    rebuilt = tmp_path / "rebuilt"
    rebuilt.mkdir()
    diff_ids = config["rootfs"]["diff_ids"]
    for layer, diff_id in zip(manifest["layers"], diff_ids, strict=True):
        data = gzip.decompress(_blob(out, layer["digest"]))
        assert "sha256:" + hashlib.sha256(data).hexdigest() == diff_id
        with tarfile.open(fileobj=io.BytesIO(data)) as tar:
            names = tar.getnames()
            assert names, "empty layer"
            assert ("a/b/f" in names) == ("c/g" in names), "hardlink pair split across layers"
            tar.extractall(rebuilt, filter="fully_trusted")

    for path in src.rglob("*"):
        copy = rebuilt / path.relative_to(src)
        assert copy.lstat().st_mode == path.lstat().st_mode, path
        if path.is_symlink():
            assert os.readlink(copy) == os.readlink(path)
        elif path.is_file():
            assert copy.read_bytes() == path.read_bytes()
    assert sorted(p.relative_to(rebuilt) for p in rebuilt.rglob("*")) == sorted(
        p.relative_to(src) for p in src.rglob("*")
    )
    assert (rebuilt / "a" / "b" / "f").stat().st_ino == (rebuilt / "c" / "g").stat().st_ino


def test_image_names_use_containerd_form() -> None:
    assert split_layers._full_name("worker:1") == "docker.io/library/worker:1"
    assert split_layers._full_name("prexonai/worker:1") == "docker.io/prexonai/worker:1"
    assert split_layers._full_name("ghcr.io/x/worker:1") == "ghcr.io/x/worker:1"
