#!/usr/bin/env bash
# Build the files that notebooks/part6_colab.ipynb (or, with argument 7,
# notebooks/part7_colab.ipynb) expects in /content on Colab: the package as a wheel, the
# training script and the commit both came from; for Part 7 also the question
# translations. Refuses to run with uncommitted changes, so BUILD_COMMIT always names the
# code in the wheel.
set -euo pipefail
cd "$(dirname "$0")/.."

part="${1:-6}"
if [[ "$part" != 6 && "$part" != 7 ]]; then
    echo "usage: $0 [6|7]" >&2
    exit 2
fi
tracked=(src scripts pyproject.toml)
if [[ "$part" == 7 ]]; then
    tracked+=(results/part7-translations.json)
fi
if [[ -n "$(git status --porcelain -- "${tracked[@]}")" ]]; then
    echo "Uncommitted changes in ${tracked[*]}: commit first." >&2
    exit 1
fi

out="dist/colab-part$part"
rm -rf "$out"
mkdir -p "$out"
uv build --wheel --out-dir "$out"
cp scripts/run_integrated_qa.py "$out/"
if [[ "$part" == 7 ]]; then
    cp results/part7-translations.json "$out/"
fi
git rev-parse --short HEAD > "$out/BUILD_COMMIT"
ls -l "$out"
echo "Commit: $(cat "$out/BUILD_COMMIT")"
