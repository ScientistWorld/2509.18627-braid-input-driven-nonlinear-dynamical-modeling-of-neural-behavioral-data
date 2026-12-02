#!/bin/bash
# Download all data and models needed for this environment.
#
# Estimated total download size: 0 GB
# Estimated disk usage after extraction: 0 GB
#
# This benchmark needs no external assets. Its data are agent-authored
# synthetic time series small enough for git: they are tracked under
# data/benchmark/ (about 31 MB; the hidden answers, about 10 MB, are under
# eval/test/answers/) and arrive with the repository clone. Nothing
# is fetched from shared/ or from the internet.

set -e

cd "$(dirname "$0")/.."

mkdir -p data/downloads
if [ ! -f data/benchmark/manifest.json ]; then
  echo "data/benchmark/manifest.json not found: restore it from git (git checkout -- data/benchmark)" >&2
  exit 1
fi
echo "BRAID benchmark data: $(ls data/benchmark/*/*.npz | wc -l) system files under data/benchmark/ (tracked in git)."
