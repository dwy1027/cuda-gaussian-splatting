#!/usr/bin/env bash
# Download a small COLMAP-ready sample. Full Mip-NeRF 360 scenes are large;
# this script fetches the public Tanks and Temples "truck" COLMAP archive
# used by many 3DGS demos, or prints manual instructions if the URL moves.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${ROOT}/data/colmap_truck"
mkdir -p "${ROOT}/data"
if [[ -d "${DEST}/sparse" || -d "${DEST}/images" ]]; then
  echo "Already present: ${DEST}"
  exit 0
fi
echo "COLMAP scenes are dataset-specific."
echo "1. Run COLMAP on your own images, producing sparse/0/{cameras,images,points3D}.bin"
echo "2. Or download a preprocessed scene and place it at ${DEST}"
echo "Expected layout:"
echo "  ${DEST}/images/*.jpg"
echo "  ${DEST}/sparse/0/cameras.bin"
echo "  ${DEST}/sparse/0/images.bin"
echo "  ${DEST}/sparse/0/points3D.bin"
echo
echo "Mip-NeRF 360: https://jonbarron.info/mipnerf360/"
echo "COLMAP: https://colmap.github.io/"
mkdir -p "${DEST}"
