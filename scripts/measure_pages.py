#!/usr/bin/env python
"""Measure how many pages each section and table of the report body takes.

The page budget in ``report/README.md`` is kept per part. This builds a scratch copy of
``report/`` with ``zref-savepos`` markers and prints each section's share, each table's
share and where the body ends, in pages.

How it measures:

- Markers go before and after every body ``\\input{sections/0*}``, at the top and bottom
  of every ``table`` and ``table*``, and before the ``--split`` text, which divides one
  section in two (by default Section 3, between Parts 2 and 5).
- A position is linear: 2 * (page - 1) + column + depth / textheight, so pages are half
  of it.
- A section's share is its start-to-end span, minus the space of floats (with their
  separation from the text) that land inside the span, plus the space of the tables it
  defines, wherever LaTeX put them. A ``table*`` takes both columns of its page.

The defaults are those of the recorded measurements: ``\\draftfalse``, so TODO markers
take no space, and ``\\raggedbottom``, so a stretched column does not inflate the section
that ends it. ``--draft`` measures the draft PDF that the TA reads. Float placement moves
per-section numbers by about 0.01 page between builds; the body end is exact.

Run from the repository root (needs tectonic, like ``scripts/build_report.sh``):

    uv run python scripts/measure_pages.py
    uv run python scripts/measure_pages.py --draft
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "report"

SP_PER_PT = 65536
INCH = 72.27  # TeX points
DEFAULT_SPLIT = r"\paragraph{Learned classifiers.}"

# Page geometry, written to the log once the document starts.
GEOMETRY = (
    "paperheight textheight topmargin headheight headsep voffset oddsidemargin hoffset "
    "columnwidth columnsep textfloatsep dbltextfloatsep intextsep"
).split()


@dataclass
class Float:
    section: str
    env: str  # "table" or "table*"
    label: str


def instrument(build: Path, *, draft: bool, ragged: bool, split: str) -> dict[str, Float]:
    """Add the markers to the copy in ``build``; return the floats by marker id."""
    floats: dict[str, Float] = {}
    for tex in sorted((build / "sections").glob("0*.tex")):
        text = tex.read_text("utf-8")
        envs = re.compile(r"\\begin\{(table\*?)\}(\[[^\]]*\])?(.*?)\\end\{\1\}", re.S)

        def mark(m: re.Match[str], section: str = tex.stem) -> str:
            fid = f"float{len(floats)}"
            label = re.search(r"\\label\{([^}]*)\}", m.group(3))
            floats[fid] = Float(section, m.group(1), label.group(1) if label else fid)
            return (
                f"\\begin{{{m.group(1)}}}{m.group(2) or ''}\\zsavepos{{{fid}-top}}"
                f"{m.group(3)}\\par\\zsavepos{{{fid}-bot}}\\end{{{m.group(1)}}}"
            )

        text = envs.sub(mark, text)
        if split and split in text:
            text = text.replace(split, f"\\zsavepos{{split-{tex.stem}}}{split}", 1)
        tex.write_text(text, "utf-8")

    main = (build / "main.tex").read_text("utf-8")
    preamble = [
        r"\usepackage{zref-savepos,zref-abspage}",
        r"\makeatletter\zref@addprop{savepos}{abspage}\makeatother",
    ]
    if ragged:
        preamble.append(r"\raggedbottom")
    main = main.replace(r"\begin{document}", "\n".join(preamble) + "\n\\begin{document}", 1)
    if not draft:
        main = main.replace(r"\drafttrue", r"\draftfalse")
    lengths = ";".join(f"{name}=\\the\\{name}" for name in GEOMETRY)
    main = main.replace(
        r"\begin{document}", f"\\begin{{document}}\n\\typeout{{GEOMETRY {lengths};END}}", 1
    )
    main = re.sub(
        r"\\input\{sections/(0[^}]*)\}",
        lambda m: (
            f"\\par\\zsavepos{{start-{m.group(1)}}}{m.group(0)}\\par\\zsavepos{{end-{m.group(1)}}}"
        ),
        main,
    )
    (build / "main.tex").write_text(main, "utf-8")
    return floats


def compile_and_read(build: Path) -> tuple[dict[str, float], dict[str, dict[str, int]]]:
    """Build with tectonic; return the geometry (pt) and the markers (sp, page)."""
    result = subprocess.run(
        ["tectonic", "-X", "compile", "main.tex", "--keep-intermediates", "--keep-logs"],
        cwd=build,
        capture_output=True,
        text=True,
    )
    if result.returncode:
        sys.exit("Build failed:\n" + "\n".join(result.stderr.splitlines()[-20:]))
    log = (build / "main.log").read_text("utf-8", errors="replace").replace("\n", "")
    found = re.search(r"GEOMETRY (.*?);END", log)
    if not found:
        sys.exit("Geometry line missing from main.log")
    geometry = {k: float(v) for k, v in re.findall(r"(\w+)=(-?[\d.]+)pt", found.group(1))}
    marks = {}
    aux = (build / "main.aux").read_text("utf-8")
    for name, props in re.findall(r"\\zref@newlabel\{([^}]*)\}\{(.*)\}", aux):
        values = dict(re.findall(r"\\(posx|posy|abspage)\{(-?\d+)\}", props))
        if len(values) == 3:
            marks[name] = {k: int(v) for k, v in values.items()}
    return geometry, marks


def measure(
    geometry: dict[str, float], marks: dict[str, dict[str, int]], floats: dict[str, Float]
) -> list[tuple[str, float]]:
    g = geometry
    top = g["paperheight"] - (INCH + g["voffset"] + g["topmargin"] + g["headheight"] + g["headsep"])
    height = g["textheight"]
    left = INCH + g["hoffset"] + g["oddsidemargin"]
    column_split = left + g["columnwidth"] + g["columnsep"] / 2

    def column(name: str) -> int:
        return 0 if marks[name]["posx"] / SP_PER_PT < column_split else 1

    def linear(name: str) -> float:
        page = marks[name]["abspage"]
        return 2 * (page - 1) + column(name) + (top - marks[name]["posy"] / SP_PER_PT) / height

    # Each float's space in linear units, with the separation that keeps text off it.
    intervals: list[tuple[float, float]] = []
    space: dict[str, float] = {}
    for fid, f in floats.items():
        if f"{fid}-top" not in marks:
            print(f"warning: {f.label} was not placed", file=sys.stderr)
            continue
        wide = f.env == "table*"
        page_top = 2 * (marks[f"{fid}-top"]["abspage"] - 1)
        column_top = page_top + (0 if wide else column(f"{fid}-top"))
        a, b = linear(f"{fid}-top"), linear(f"{fid}-bot")
        if a - column_top < 0.02:  # at the top of the column (or page)
            sep = g["dbltextfloatsep"] if wide else g["textfloatsep"]
        else:  # here, between two paragraphs
            sep = 2 * g["intextsep"]
        a, b = max(a, column_top), min(b + sep / height, column_top + 1)
        intervals += [(a, b), (a + 1, b + 1)] if wide else [(a, b)]
        space[fid] = (2 if wide else 1) * (b - a)

    def net(start: str, end: str, own: list[str]) -> float:
        a, b = linear(start), linear(end)
        span = b - a - sum(max(0.0, min(b, fb) - max(a, fa)) for fa, fb in intervals)
        return (span + sum(space[f] for f in own)) / 2

    sections = sorted(k.removeprefix("start-") for k in marks if k.startswith("start-"))
    rows = [("title block", linear(f"start-{sections[0]}") / 2)]
    for s in sections:
        own = [fid for fid, f in floats.items() if f.section == s and fid in space]
        rows += [(f"  {floats[fid].label} ({floats[fid].env})", space[fid] / 2) for fid in own]
        if f"split-{s}" in marks:
            rows.append(("  text before the split", net(f"start-{s}", f"split-{s}", [])))
            rows.append(("  text from the split", net(f"split-{s}", f"end-{s}", [])))
        rows.append((s, net(f"start-{s}", f"end-{s}", own)))
    rows.append(("body end", linear(f"end-{sections[-1]}") / 2))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--draft", action="store_true", help=r"keep \drafttrue (TODO markers)")
    parser.add_argument("--flushbottom", action="store_true", help=r"measure without \raggedbottom")
    parser.add_argument(
        "--split",
        default=DEFAULT_SPLIT,
        help="text before which a section is split in two ('' for none); default %(default)s",
    )
    parser.add_argument("--keep", type=Path, help="build in this directory and keep it")
    args = parser.parse_args()
    if not shutil.which("tectonic"):
        sys.exit("tectonic not found; see scripts/build_report.sh")

    with tempfile.TemporaryDirectory() as tmp:
        build = args.keep or Path(tmp) / "report"
        if build.exists():
            shutil.rmtree(build)
        shutil.copytree(REPORT, build, ignore=shutil.ignore_patterns("main.pdf"))
        floats = instrument(build, draft=args.draft, ragged=not args.flushbottom, split=args.split)
        rows = measure(*compile_and_read(build), floats)

    width = max(len(name) for name, _ in rows)
    for name, pages in rows:
        print(f"{name:<{width}}  {pages:5.3f}")


if __name__ == "__main__":
    main()
