#!/usr/bin/env bash
#
# Compile report/main.tex and surface the two build-log guards.
#
# report/main.pdf is tracked in git: a current compiled report must be committed
# alongside any edit to the report. Run this before committing report changes.
#
# Overleaf does not push a rebuilt PDF back to GitHub, so after editing in Overleaf
# either run this locally or download the PDF from Overleaf and commit it.

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

if ! command -v tectonic >/dev/null 2>&1; then
    echo "tectonic not found." >&2
    echo "  macOS:   brew install tectonic" >&2
    echo "  Windows: see https://tectonic-typesetting.github.io/install.html" >&2
    echo "Or download the PDF from Overleaf and commit it as report/main.pdf." >&2
    exit 1
fi

log="$(mktemp)"
trap 'rm -f "$log"' EXIT

if ! tectonic -X compile report/main.tex --print >"$log" 2>&1; then
    echo "Build failed:" >&2
    grep -E "^error" "$log" >&2 || tail -20 "$log" >&2
    exit 1
fi

echo "Wrote report/main.pdf"

if grep -q "PAGE LIMIT:" "$log"; then
    echo
    grep -h -o "PAGE LIMIT:.*" "$log" | head -1
    echo "Trim the body: content past the limit is not graded."
fi

todo="$(grep -o "DRAFT: [0-9]* TODO" "$log" | head -1 | grep -oE "[0-9]+" || true)"
if [ -n "$todo" ]; then
    echo "Draft: $todo TODO marker(s) remaining."
fi
