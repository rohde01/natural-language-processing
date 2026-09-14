# Report

Joint report for the group project. Hand-in **30 October 2026 at 17:00** via Digital
Exam, with the code attached. Ungraded feedback checkpoints on Absalon every Monday
in weeks 36–41 — submit the report with whatever parts exist so far.

## Files

| Path | Purpose |
| --- | --- |
| `main.tex` | Preamble, title block, includes. Rarely edited. |
| `sections/*.tex` | One file per section. **This is where you write.** |
| `custom.bib` | Bibliography |
| `acl.sty`, `acl_natbib.bst` | Vendored ACL style files — see `STYLE-FILES.md`, do not edit |

The split into one file per section is not cosmetic: it is what lets two people, plus
Overleaf, edit the report without conflicting. Two people in different section files
never collide; two people in `main.tex` do.

## Format requirements

From `../docs/project-description.pdf`:

- ACL template, **final** option (non-anonymised). `main.tex` already sets this.
  Never switch to `review` — that anonymises the authors and adds line numbers.
- **5 pages** for a pair (3 + one per member). The limit **includes figures and
  tables**, and content past it is not graded.
- References, the reproducibility appendix, the contribution statement and the AI
  declaration do **not** count. They come after `\label{page:bodyend}` in `main.tex`.
- No separate title page. No abstract.
- Title states the group name and all members; contribution statement goes last.
- English.

## Built-in guards

Two checks run on every full build and write to the log:

- **Page limit** — warns if the body ends past `\pagelimit` (set to 5). Needs two
  passes to resolve the label, which Overleaf and `latexmk` do automatically.
- **Draft markers** — warns with a count of remaining `\todo{}` markers.

`\todo{...}` renders in red while `\drafttrue` is set in `main.tex`. Keep it set for
the weekly feedback submissions: showing the TA what is still missing is useful. Set
`\draftfalse` for the final hand-in and clear anything that still warns.

Do not use `\todo` inside a `\section` or `\subsection` heading — headings are moving
arguments and it double-counts. Put a placeholder in the heading and the `\todo` in
the body.

## Overleaf

The Overleaf project is linked to this GitHub repository through Overleaf's GitHub
integration. Set Overleaf's main document to `report/main.tex`.

**Only kvb125 pushes from Overleaf to GitHub.** Overleaf's git bridge does not merge
well, so a single direction of travel avoids the failure mode where both sides
diverge and someone's writing is lost.

Working rules:

1. In Overleaf, **pull before you push**. If GitHub moved on, pull first.
2. zpn710 edits `sections/*.tex` through normal git branches and PRs, never in
   Overleaf.
3. Do not edit the same section file in Overleaf and in git at the same time. Agree
   who owns which section for a given week.
4. Build artefacts are gitignored. Download the PDF from Overleaf for the weekly
   Absalon submission.

## Building

**`report/main.pdf` is tracked in git and must be current.** A compiled PDF is
committed alongside every edit to the report, so anyone can read the current state
without building it and the weekly Absalon submission is always one download away.

```bash
./scripts/build_report.sh
```

That compiles with `tectonic` (no TeX installation needed — it fetches what it
needs on first run) and prints the two guards: page limit and remaining TODO count.
It is a bash script; on Windows run it from Git Bash.

Because zpn710 edits sections through git rather than Overleaf, a section PR from
that side arrives without a rebuilt `main.pdf`. Either that member installs tectonic
for Windows, or kvb125 rebuilds and commits the PDF after merging. Agree which, and
do not let the tracked PDF drift from the `.tex` sources.

One trap worth knowing: **Overleaf pushes `.tex` changes to GitHub but not a rebuilt
PDF.** After editing in Overleaf and pushing, `report/main.pdf` is stale until
someone rebuilds it. Either run the script locally afterwards, or download the PDF
from Overleaf and commit it as `report/main.pdf`.

`main.pdf` is a binary, so git cannot merge it. If two people ever produce
conflicting versions, take either side and rebuild — the `.tex` files are the source
of truth.
