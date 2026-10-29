#!/usr/bin/env bash
# Build the ZIP for Digital Exam: the committed code (git archive of HEAD),
# the merged and validated challenge.json, and every genai-logs/ file. The report PDF is
# also uploaded on its own. Refuses to build while anything that would make the hand-in
# incomplete remains: uncommitted changes, an invalid challenge set, TODO markers in the
# report, the draft switch on, or no logs from one of the members.
#
#   bash scripts/build_submission.sh
set -euo pipefail
cd "$(dirname "$0")/.."

fail() { echo "NOT BUILT: $*" >&2; exit 1; }

[[ -z "$(git status --porcelain -- src scripts tests data report results docs pyproject.toml uv.lock)" ]] \
    || fail "uncommitted changes; commit first so the ZIP matches a commit"

uv run python scripts/build_challenge.py >/dev/null || fail "the challenge set is invalid"

todos="$(grep -n '\\todo{' report/sections/*.tex | grep -v ':%' || true)"
[[ -z "$todos" ]] || fail "TODO markers remain in the report:
$todos"
grep -q '^\\draftfalse' report/main.tex || fail "set \\draftfalse in report/main.tex and rebuild"

for member in kvb125 zpn710; do
    compgen -G "genai-logs/*[-_]$member[-_]*.txt" >/dev/null \
        || compgen -G "genai-logs/*[-_]$member[-_]*.pdf" >/dev/null \
        || fail "no genai-logs/ file from $member"
done

commit="$(git rev-parse --short HEAD)"
name="group42-submission-$commit"
out="dist/$name"
rm -rf "$out" "dist/$name.zip"
mkdir -p "$out"
# Only what the hand-in needs: the code with its tests and environment, the Colab
# launchers, the challenge shards, and the results files the scripts read but cannot
# recreate on a CPU. The report PDF is uploaded on its own.
git archive HEAD -- src tests pyproject.toml uv.lock .python-version \
    scripts ':!scripts/build_report.sh' ':!scripts/measure_pages.py' \
    ':!scripts/build_submission.sh' ':!scripts/VENDORED.md' \
    notebooks/part6_colab.ipynb notebooks/part7_colab.ipynb data/challenge/*.json \
    results/part3-span-labelling.json 'results/*-annotations.csv' \
    ':!results/part8-pair-annotations.csv' results/part6-colab results/part7-colab \
    results/part7-translations.json \
    | tar -x -C "$out"
git show HEAD:docs/SUBMISSION-README.md >"$out/README.md"
mkdir -p "$out/report/tables" "$out/genai-logs"
cp challenge.json "$out/"
cp genai-logs/*.txt "$out/genai-logs/" 2>/dev/null || true
cp genai-logs/*.pdf "$out/genai-logs/" 2>/dev/null || true
(cd dist && zip -qr "$name.zip" "$name")
rm -rf "$out"
echo "Built dist/$name.zip from commit $commit:"
echo "  $(ls genai-logs/*.txt genai-logs/*.pdf 2>/dev/null | wc -l | tr -d ' ') log file(s), challenge.json, README.md"
echo "Upload it and report/main.pdf on Digital Exam before 30 Oct 17:00."
