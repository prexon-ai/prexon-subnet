#!/usr/bin/env bash
# Repack a Docker image into layers of about LAYER_MB (default 700) MB compressed, keeping its
# environment, command, working directory and labels. Lium re-packs any image of 30 or more
# layers on the machine before starting it (Sysbox cannot start deeper images), which needs room
# for a full extra copy that a one-GPU pod's disk leaves none of; SGLang images have about 70
# layers. One big layer does not work either: Docker Hub cuts a single 16 GB upload partway
# through, while small layers upload separately and a re-run push skips the ones already there.
# The ~16 GB worker becomes about 23 layers. Needs about the compressed size free in TMPDIR.
#
#   docker/flatten-image.sh SOURCE_IMAGE TARGET_IMAGE
set -euo pipefail
source_image=${1:?usage: flatten-image.sh SOURCE_IMAGE TARGET_IMAGE}
target_image=${2:?usage: flatten-image.sh SOURCE_IMAGE TARGET_IMAGE}
here=$(cd "$(dirname "$0")" && pwd)

work=$(mktemp -d)
container=
trap 'rm -rf "$work"; if [ -n "$container" ]; then docker rm -f "$container" >/dev/null; fi' EXIT

# Hardlinked files must share a layer, so list them before cutting.
docker run --rm --network none --entrypoint find "$source_image" \
  / -xdev -type f -links +1 -printf '%i %p\n' >"$work/hardlinks"
docker image inspect "$source_image" >"$work/inspect.json"
container=$(docker create "$source_image")
docker export "$container" | python3 -I "$here/split_layers.py" "$work/oci" "${LAYER_MB:-700}" \
  "$work/hardlinks" "$work/inspect.json" "$target_image"
tar -C "$work/oci" -cf - . | docker load
docker image inspect "$target_image" >/dev/null
