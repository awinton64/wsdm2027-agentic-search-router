#!/usr/bin/env bash
# Build submission.zip for the WSDM Cup 2027 Agentic Search challenge.
#
#   tools/build_submission.sh            # writes build/submission/, build/submission.zip(.sha256)
#   TAG=winton-labs-router:r2 OUT=/some/dir tools/build_submission.sh
#
# The package holds the organizer's starter-kit files (fetched at a pinned commit and verified;
# all unmodified except the one documented Dockerfile.algorithm edit in tools/dockerfile_edit.py)
# plus this repository's method code and README.md, following starter-kit/README.md section 5.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
TAG=${TAG:-winton-labs-router:r2}
OUT=${OUT:-$ROOT/build}
KIT="$OUT/starter-kit"
SUB="$OUT/submission"

"$ROOT/tools/fetch_starter_kit.sh" "$KIT"

rm -rf "$SUB" "$OUT/submission.zip" "$OUT/submission.zip.sha256"
mkdir -p "$SUB/docker"
cp -R "$KIT/algorithms" "$SUB/algorithms"
cp "$KIT/docker/Dockerfile.algorithm" "$KIT/docker/requirements.algorithm.txt" "$SUB/docker/"
python3 "$ROOT/tools/dockerfile_edit.py" apply "$SUB/docker/Dockerfile.algorithm"
cp "$KIT/.dockerignore" "$SUB/.dockerignore"
cp "$ROOT/algorithms/methods/router.py" "$SUB/algorithms/methods/router.py"
mkdir -p "$SUB/algorithms/wl_router"
cp "$ROOT"/algorithms/wl_router/*.py "$SUB/algorithms/wl_router/"
cp "$ROOT/README.md" "$SUB/README.md"

# The exact build command stated in README.md, run inside the package directory.
(cd "$SUB" && docker build --platform linux/amd64 -f docker/Dockerfile.algorithm -t "$TAG" .)
# Unit tests run inside the built image, against exactly the code it ships.
docker run --rm --network none --read-only -v "$ROOT/tests:/tests:ro" --entrypoint python "$TAG" \
  -m unittest discover -s /tests -v
docker save "$TAG" -o "$SUB/algorithm-image.tar"
python3 "$ROOT/tools/scan_image.py" "$SUB/algorithm-image.tar"

(cd "$SUB" && zip -X -q -r ../submission.zip algorithm-image.tar algorithms docker .dockerignore README.md)
if command -v sha256sum >/dev/null 2>&1; then
  (cd "$OUT" && sha256sum submission.zip > submission.zip.sha256)
else
  (cd "$OUT" && shasum -a 256 submission.zip > submission.zip.sha256)
fi
unzip -l "$OUT/submission.zip"
cat "$OUT/submission.zip.sha256"
python3 "$ROOT/tools/check_submission.py" "$OUT/submission.zip" --tag "$TAG" --repo "$ROOT"
