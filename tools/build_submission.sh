#!/usr/bin/env bash
# Build submission.zip for the WSDM Cup 2027 Agentic Search challenge.
#
#   tools/build_submission.sh            # writes build/submission/, build/submission.zip(.sha256)
#   TAG=winton-labs-router:r1 OUT=/some/dir tools/build_submission.sh
#
# The package holds the organizer's unmodified starter-kit files (fetched at a pinned commit)
# plus this repository's method code and README.md, following starter-kit/README.md section 5.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
TAG=${TAG:-winton-labs-router:r1}
OUT=${OUT:-$ROOT/build}
KIT="$OUT/starter-kit"
SUB="$OUT/submission"

"$ROOT/tools/fetch_starter_kit.sh" "$KIT"

rm -rf "$SUB" "$OUT/submission.zip" "$OUT/submission.zip.sha256"
mkdir -p "$SUB/docker"
cp -R "$KIT/algorithms" "$SUB/algorithms"
cp "$KIT/docker/Dockerfile.algorithm" "$KIT/docker/requirements.algorithm.txt" "$SUB/docker/"
cp "$KIT/.dockerignore" "$SUB/.dockerignore"
cp "$ROOT/algorithms/methods/router.py" "$SUB/algorithms/methods/router.py"
mkdir -p "$SUB/algorithms/wl_router"
cp "$ROOT"/algorithms/wl_router/*.py "$SUB/algorithms/wl_router/"
cp "$ROOT/README.md" "$SUB/README.md"

# The exact build command stated in README.md, run inside the package directory.
(cd "$SUB" && docker build --platform linux/amd64 -f docker/Dockerfile.algorithm -t "$TAG" .)
docker save "$TAG" -o "$SUB/algorithm-image.tar"

(cd "$SUB" && zip -X -q -r ../submission.zip algorithm-image.tar algorithms docker .dockerignore README.md)
if command -v sha256sum >/dev/null 2>&1; then
  (cd "$OUT" && sha256sum submission.zip > submission.zip.sha256)
else
  (cd "$OUT" && shasum -a 256 submission.zip > submission.zip.sha256)
fi
unzip -l "$OUT/submission.zip"
cat "$OUT/submission.zip.sha256"
python3 "$ROOT/tools/check_submission.py" "$OUT/submission.zip" --tag "$TAG" --repo "$ROOT"
