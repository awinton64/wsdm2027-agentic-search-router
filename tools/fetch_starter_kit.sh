#!/usr/bin/env bash
# Fetch the organizer's starter-kit files that submission.zip needs, at a pinned commit,
# and verify every file against tools/starter-kit.lock.
#
# These files belong to the WSDM Cup 2027 organizers. Their repository has no license, so
# they are not part of this MIT repository; they are downloaded unmodified from the
# organizer's public GitHub repository when you build a submission.
set -euo pipefail

COMMIT=37ed2830b593f7d089846997cade8a792cfa7cf2
DEST=${1:?usage: tools/fetch_starter_kit.sh DEST_DIR}
HERE=$(cd "$(dirname "$0")" && pwd)
LOCK="$HERE/starter-kit.lock"

if command -v sha256sum >/dev/null 2>&1; then SHA=(sha256sum); else SHA=(shasum -a 256); fi

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
curl -fsSL "https://codeload.github.com/wsdm2027-cup/wsdm2027-cup.github.io/tar.gz/$COMMIT" -o "$TMP/kit.tgz"
mkdir "$TMP/x"
tar -xzf "$TMP/kit.tgz" -C "$TMP/x" --strip-components=1

rm -rf "$DEST"
mkdir -p "$DEST"
grep -v '^#' "$LOCK" | while read -r _ path; do
  mkdir -p "$DEST/$(dirname "$path")"
  cp "$TMP/x/starter-kit/$path" "$DEST/$path"
done
(cd "$DEST" && grep -v '^#' "$LOCK" | "${SHA[@]}" -c --quiet -)
echo "Starter-kit files at $COMMIT verified into $DEST"
