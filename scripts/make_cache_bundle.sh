#!/usr/bin/env bash
# Pack the per-shot cache that scripts/reproduce_paper.sh reads (docs/reproduce.md), for distribution with a release.
#
#   bash scripts/make_cache_bundle.sh [out_dir]    # -> <out_dir>/qeccal-cache-<commit>.tar.gz and .sha256
#
# Contents: results/cache/{soft,learned,prefix,sim,sim_prefix}. Unpack in a clone with
#   tar -xzf qeccal-cache-<commit>.tar.gz -C results/cache
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${1:-dist}"
REV="$(git -c safe.directory='*' rev-parse --short HEAD)"
DIRS="soft learned prefix sim sim_prefix"
for d in $DIRS; do
  [ -e "results/cache/$d" ] || { echo "results/cache/$d missing"; exit 1; }
done
mkdir -p "$OUT"
NAME="qeccal-cache-$REV.tar.gz"
# shellcheck disable=SC2086
tar -czf "$OUT/$NAME" -C results/cache $DIRS
cd "$OUT"
if command -v sha256sum > /dev/null; then sha256sum "$NAME" > "$NAME.sha256"; else shasum -a 256 "$NAME" > "$NAME.sha256"; fi
ls -l "$NAME" && cat "$NAME.sha256"
