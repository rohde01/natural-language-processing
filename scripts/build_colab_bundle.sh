#!/usr/bin/env bash
# Build the files that notebooks/part6_colab.ipynb expects in /content on Colab: the
# package as a wheel, the Part 6 script and the commit both came from. Refuses to run
# with uncommitted changes, so BUILD_COMMIT always names the code in the wheel.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ -n "$(git status --porcelain -- src scripts pyproject.toml)" ]]; then
    echo "Uncommitted changes in src/, scripts/ or pyproject.toml: commit first." >&2
    exit 1
fi

out=dist/colab-part6
rm -rf "$out"
mkdir -p "$out"
uv build --wheel --out-dir "$out"
cp scripts/run_integrated_qa.py "$out/"
git rev-parse --short HEAD > "$out/BUILD_COMMIT"
ls -l "$out"
echo "Commit: $(cat "$out/BUILD_COMMIT")"
