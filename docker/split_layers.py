"""Cut a `docker export` stream into gzip layers and write an OCI image layout for `docker load`.

Used by flatten-image.sh. Each layer restates the directories its files live in, so directory
permissions survive, and hardlinked files always share a layer: overlay2 cannot link across
layers, so a split pair would break the pull on Lium.

    docker export C | python3 -I split_layers.py OUT_DIR LAYER_MB HARDLINKS INSPECT_JSON IMAGE

HARDLINKS is `find / -xdev -type f -links +1 -printf '%i %p\\n'` run in the image; INSPECT_JSON
is `docker image inspect IMAGE`, whose environment, command and labels the new image keeps.
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from collections.abc import Iterable
from typing import IO

CONFIG_KEYS = ["User", "ExposedPorts", "Env", "Entrypoint", "Cmd", "Volumes", "WorkingDir"]
CONFIG_KEYS += ["Labels", "StopSignal"]


def read_hardlinks(lines: Iterable[str]) -> dict[str, str]:
    """Path (as tar names it) -> inode, for every file that has more than one name."""
    group = {}
    for line in lines:
        inode, path = line.rstrip("\n").split(" ", 1)
        group[path.lstrip("/")] = inode
    return group


class _Layer:
    """One layer: a tar stream, hashed uncompressed (its diff_id) and gzipped to a file."""

    def __init__(self, path: str) -> None:
        self.path = path
        self._file = open(path, "wb")
        compressor = shutil.which("pigz") or "gzip"
        self._gzip = subprocess.Popen(
            [compressor, "-6", "-n", "-c"], stdin=subprocess.PIPE, stdout=self._file
        )
        self._hash = hashlib.sha256()
        self.tar = tarfile.open(fileobj=self, mode="w|", format=tarfile.PAX_FORMAT)
        self.dirs: set[str] = set()

    def write(self, data: bytes) -> int:
        self._hash.update(data)
        assert self._gzip.stdin is not None
        self._gzip.stdin.write(data)
        return len(data)

    def size(self) -> int:
        return os.path.getsize(self.path)

    def close(self) -> str:
        self.tar.close()
        assert self._gzip.stdin is not None
        self._gzip.stdin.close()
        if self._gzip.wait() != 0:
            raise RuntimeError(f"compressing {self.path} failed")
        self._file.close()
        return "sha256:" + self._hash.hexdigest()


def split(
    stream: IO[bytes], out: str, target: int, hardlinks: dict[str, str]
) -> list[tuple[str, str]]:
    """Write layers of about `target` compressed bytes to OUT; return (path, diff_id) in order."""
    group_size: dict[str, int] = {}
    for inode in hardlinks.values():
        group_size[inode] = group_size.get(inode, 0) + 1
    seen = dict.fromkeys(group_size, 0)
    dirs: dict[str, tarfile.TarInfo] = {}
    done: list[tuple[str, str]] = []
    layer = _Layer(f"{out}/layer-00.tar.gz")
    cut = False
    source = tarfile.open(fileobj=stream, mode="r|")
    for member in source:
        name = member.name.removeprefix("./").strip("/")
        if name in ("", "."):
            continue
        if cut:  # a new layer opens only when an entry follows, so none is left empty
            done.append((layer.path, layer.close()))
            layer = _Layer(f"{out}/layer-{len(done):02d}.tar.gz")
            cut = False
        member.name = name
        missing = []
        parent = name.rpartition("/")[0]
        while parent and parent not in layer.dirs:
            missing.append(parent)
            parent = parent.rpartition("/")[0]
        for directory in reversed(missing):
            layer.tar.addfile(dirs[directory])
            layer.dirs.add(directory)
        if member.isdir():
            dirs[name] = member
            layer.dirs.add(name)
            layer.tar.addfile(member)
        elif member.isreg():
            layer.tar.addfile(member, source.extractfile(member))
        else:
            if member.islnk():
                member.linkname = member.linkname.removeprefix("./").lstrip("/")
            layer.tar.addfile(member)
        if name in hardlinks:
            seen[hardlinks[name]] += 1
        open_group = any(0 < seen[inode] < size for inode, size in group_size.items())
        cut = not open_group and layer.size() >= target
    done.append((layer.path, layer.close()))
    return done


def _blob(out: str, data: bytes) -> dict[str, object]:
    digest = hashlib.sha256(data).hexdigest()
    with open(f"{out}/blobs/sha256/{digest}", "wb") as f:
        f.write(data)
    return {"digest": "sha256:" + digest, "size": len(data)}


def _full_name(image: str) -> str:
    """docker.io/library/x:tag form, which containerd's image store names loaded images by."""
    first = image.split("/", 1)[0]
    if "/" not in image:
        return "docker.io/library/" + image
    if "." in first or ":" in first or first == "localhost":
        return image
    return "docker.io/" + image


def write_layout(out: str, layers: list[tuple[str, str]], inspect: dict, image: str) -> list[int]:
    """Move the layers into OUT as an OCI image layout tagged IMAGE, with the source's settings.

    Returns the compressed layer sizes."""
    os.makedirs(f"{out}/blobs/sha256", exist_ok=True)
    descriptors = []
    for path, _ in layers:
        digest = hashlib.sha256()
        with open(path, "rb") as f:
            while chunk := f.read(1 << 22):
                digest.update(chunk)
        size = os.path.getsize(path)
        os.rename(path, f"{out}/blobs/sha256/{digest.hexdigest()}")
        descriptors.append(
            {
                "mediaType": "application/vnd.oci.image.layer.v1.tar+gzip",
                "digest": "sha256:" + digest.hexdigest(),
                "size": size,
            }
        )
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    config = {
        "architecture": inspect.get("Architecture", "amd64"),
        "os": inspect.get("Os", "linux"),
        "created": now,
        "config": {k: inspect["Config"][k] for k in CONFIG_KEYS if inspect["Config"].get(k)},
        "rootfs": {"type": "layers", "diff_ids": [diff_id for _, diff_id in layers]},
        "history": [{"created": now, "created_by": f"layer {i}"} for i in range(len(layers))],
    }
    config_blob = _blob(out, json.dumps(config).encode())
    manifest = {
        "schemaVersion": 2,
        "mediaType": "application/vnd.oci.image.manifest.v1+json",
        "config": {"mediaType": "application/vnd.oci.image.config.v1+json", **config_blob},
        "layers": descriptors,
    }
    manifest_blob = _blob(out, json.dumps(manifest).encode())
    annotations = {
        "io.containerd.image.name": _full_name(image),
        "org.opencontainers.image.ref.name": image.rpartition(":")[2],
    }
    index = {
        "schemaVersion": 2,
        "mediaType": "application/vnd.oci.image.index.v1+json",
        "manifests": [
            {
                "mediaType": manifest["mediaType"],
                **manifest_blob,
                "annotations": annotations,
            }
        ],
    }
    with open(f"{out}/index.json", "w") as f:
        json.dump(index, f)
    with open(f"{out}/oci-layout", "w") as f:
        json.dump({"imageLayoutVersion": "1.0.0"}, f)
    return [int(d["size"]) for d in descriptors]


def main() -> None:
    out, layer_mb, hardlinks_path, inspect_path, image = sys.argv[1:6]
    os.makedirs(out, exist_ok=True)
    with open(hardlinks_path) as f:
        hardlinks = read_hardlinks(f)
    with open(inspect_path) as f:
        inspect = json.load(f)[0]
    layers = split(sys.stdin.buffer, out, int(layer_mb) * 1_000_000, hardlinks)
    sizes = write_layout(out, layers, inspect, image)
    total, largest = sum(sizes) / 1e9, max(sizes) / 1e6
    print(f"{len(sizes)} layers, {total:.2f} GB compressed, largest {largest:.0f} MB")


if __name__ == "__main__":
    main()
