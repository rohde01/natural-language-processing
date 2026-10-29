#!/usr/bin/env bash
# Build the ZIP for Digital Exam: the committed code and report (git archive of HEAD),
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
# Course material and internal notes are not part of the hand-in (code, challenge set
# and logs); the report sources and report/tables/ stay so the scripts and PDF rebuild.
git archive HEAD -- . \
    ':!docs/feedback' ':!docs/README.md' ':!docs/project-description.pdf' \
    ':!notebooks/README.md' ':!report/README.md' ':!report/STYLE-FILES.md' \
    | tar -x -C "$out"
cp challenge.json "$out/"
cp genai-logs/*.txt "$out/genai-logs/" 2>/dev/null || true
cp genai-logs/*.pdf "$out/genai-logs/" 2>/dev/null || true
(cd dist && zip -qr "$name.zip" "$name")
rm -rf "$out"
echo "Built dist/$name.zip from commit $commit:"
echo "  $(ls genai-logs/*.txt genai-logs/*.pdf 2>/dev/null | wc -l | tr -d ' ') log file(s), challenge.json, report/main.pdf"
echo "Upload it and report/main.pdf on Digital Exam before 30 Oct 17:00."
