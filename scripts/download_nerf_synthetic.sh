#!/usr/bin/env bash
# Download the NeRF-synthetic (Blender) dataset. Data is not committed.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${ROOT}/data/nerf_synthetic"
mkdir -p "${ROOT}/data"
if [[ -d "${DEST}/lego" ]]; then
  echo "Already present: ${DEST}"
  exit 0
fi
TMP="$(mktemp -d)"
URLS=(
  "https://huggingface.co/datasets/nerfbaselines/nerf-synthetic/resolve/main/nerf_synthetic.zip"
  "https://cseweb.ucsd.edu/~viscomp/projects/LF/papers/ECCV20/nerf/nerf_synthetic.zip"
)
ok=0
for url in "${URLS[@]}"; do
  echo "Trying ${url}"
  if curl -L --fail --retry 3 -o "${TMP}/nerf_synthetic.zip" "${url}"; then
    ok=1
    break
  fi
done
if [[ "${ok}" -ne 1 ]]; then
  echo "Download failed. Fetch nerf_synthetic.zip manually and unpack to ${DEST}"
  exit 1
fi
unzip -q "${TMP}/nerf_synthetic.zip" -d "${ROOT}/data"
# Some archives unpack directly to scene folders.
if [[ ! -d "${DEST}" ]]; then
  mkdir -p "${DEST}"
  for scene in chair drums ficus hotdog lego materials mic ship; do
    if [[ -d "${ROOT}/data/${scene}" ]]; then
      mv "${ROOT}/data/${scene}" "${DEST}/"
    fi
  done
fi
rm -rf "${TMP}"
echo "NeRF-synthetic ready at ${DEST}"
