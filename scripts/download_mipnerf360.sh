#!/usr/bin/env bash
# Download the public Mip-NeRF 360 archive (COLMAP sparse models included).
# Data is not committed. The archive is about 3.6 GB.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${ROOT}/data/mipnerf360"
mkdir -p "${ROOT}/data"
if [[ -d "${DEST}/bonsai/sparse" || -d "${DEST}/bonsai/images" ]]; then
  echo "Already present: ${DEST}"
  exit 0
fi
TMP="$(mktemp -d)"
URLS=(
  "https://storage.googleapis.com/gresearch/refraw360/360_v2.zip"
  "http://storage.googleapis.com/gresearch/refraw360/360_v2.zip"
)
ok=0
for url in "${URLS[@]}"; do
  echo "Trying ${url}"
  if curl -L --fail --retry 3 -o "${TMP}/360_v2.zip" "${url}"; then
    ok=1
    break
  fi
done
if [[ "${ok}" -ne 1 ]]; then
  echo "Download failed. Fetch 360_v2.zip from https://jonbarron.info/mipnerf360/ and unpack to ${DEST}"
  exit 1
fi
unzip -q "${TMP}/360_v2.zip" -d "${TMP}/unpack"
mkdir -p "${DEST}"
# Archives unpack either as scene folders or under a parent directory.
if [[ -d "${TMP}/unpack/bonsai" ]]; then
  mv "${TMP}/unpack/"* "${DEST}/"
else
  found="$(find "${TMP}/unpack" -maxdepth 2 -type d -name bonsai | head -n 1)"
  if [[ -z "${found}" ]]; then
    echo "Could not find bonsai in the archive"
    exit 1
  fi
  mv "$(dirname "${found}")/"* "${DEST}/"
fi
rm -rf "${TMP}"
echo "Mip-NeRF 360 ready at ${DEST}"
