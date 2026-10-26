# Report

Joint report for the group project. Hand-in **30 October 2026 at 17:00** via Digital
Exam, with the code attached. Ungraded feedback checkpoints on Absalon every Monday
in weeks 36–41 — submit the report with whatever parts exist so far.

## Files

| Path | Purpose |
| --- | --- |
| `main.tex` | Preamble, title block, includes. Rarely edited. |
| `sections/*.tex` | One file per section. **This is where you write.** |
| `tables/*.tex` | **Generated** by `scripts/data_report.py`, `scripts/run_learned_answerability.py` (Table 3, with the Part 2 baselines, and the error-category table), `scripts/run_span_labelling.py` and `scripts/run_language_model.py`; never edited by hand |
| `fonts/` | Vendored Noto fonts for the three scripts (see below) |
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

## Structure

The description asks for a coherent investigation rather than one section per week.
The TA's feedback on Parts 2–3 ([`../docs/feedback/parts-2-3.md`](../docs/feedback/parts-2-3.md))
asked for each method's results right after its description instead of all results at
the end. So §3–§6 are organised by task, one file each, and each section gives its
method first and then its validation results under a run-in **Results.** heading.
Later parts extend the section for their task: Part 5 goes into §3 (answerability)
next to the Part 2 baselines, and extends the same table.

Put each `table` or `table*` at the top of its section's file. LaTeX never places a
full-width `table*` on the page where it is defined, and a one-column table may not
overtake an earlier `table*`. A table defined at the end of a section therefore lands a
page after its results.

## Page budget

Five pages have to hold eight parts. Each part gets a share of the body that roughly
follows the grading weights: core methods 45%, extensions 15%, evaluation and
analysis 25%. Each share counts that part's methods, results, tables and figures
together. When a week's material goes in, measure what every part takes. Build a
copy with `\draftfalse`, so TODO markers take no space, and look at the pages. If an
earlier part is over its share, trim it in the same PR rather than leaving the
squeeze for October.

| Part | Where | Pages |
| --- | --- | --- |
| Title block + introduction | §1 | 0.35 |
| 2 — data report | §2, Tables 1–2 | 0.6 |
| 2 — answerability baselines | §3, Table 3 | 0.5 |
| 3 — span labelling | §4, Table 5 | 0.55 |
| 4 — language models (two experiments) | §5, Table 6 | 0.45 |
| 5 — learned answerability + error analysis | §3, Tables 3–4 | 0.55 |
| 6 — integrated QA + error analysis | §6 | 0.7 |
| 7 — extensions (two) | §7 | 0.55 |
| 8 — challenge set | §8 | 0.45 |
| Limitations + conclusion | §9, §10 (one file) | 0.3 |
| **Total** | | **5.0** |

The shares are targets, not quotas: move space where the analysis is, but take it
from somewhere explicit. Measure with `uv run python scripts/measure_pages.py`, which
builds a `\draftfalse` copy with `zref-savepos` markers around each section and inside
each table, and prints each section's and each table's pages and the body end (`--draft`
measures the PDF the TA reads). A column stretched to the page bottom (`\flushbottom`)
makes the section that ends it look longer than it is, so the script adds
`\raggedbottom`. Part 5 extended Table 3 rather than duplicating it. Part 6 has a
table of its own (Table 7), because SQuAD-v2 metrics are not those of Tables 3 or 5 and
neither table has room for another column group; it compares abstention with Table 3
and spans with Table 5 in the text. Anything needed only for
reproducibility (hyperparameters, grids, timings) belongs in the appendix, which does
not count.

Measured on 21 September 2026 with Part 4 in. Each table is counted in the section
that defines it, with `\draftfalse` and `\raggedbottom`, so neither TODO markers nor a
stretched column inflate a section:

| Part | Before Part 4 | Now | Budget |
| --- | --- | --- | --- |
| Title block + §1 | 0.26 | 0.26 | 0.35 |
| 2 — §2 (Tables 1–2) and §3 (Table 3) | 1.24 (0.67 + 0.57) | 1.05 (0.66 + 0.39) | 1.1 |
| 3 — §4 (Table 4) | 0.70 | 0.58 | 0.55 |
| 4 — §5 (Table 5) | — | 0.52 | 0.45 |
| Headings of the empty §6–§10, and slack | 0.12 | 0.2 | — |
| **Body** | **2.32** | **2.60** | |

Together, the written parts take 2.40 pages against a budget of 2.45. Part 4 went over
its share, as did Part 3 by less. The introduction's unused share covers both. To make
room for Part 4, the Part 4 PR cut about 0.4 page from Parts 2–3:

- Table 3 went from a two-column `table*` to one column with a block of rows per model.
  (Part 5 made it a `table*` again; see the update below.)
- Table 1 lost its per-split "all" rows. The overall counts are in the text.
- Implementation detail moved to the appendix: the rule's word lists and the
  labeller's features.
- Side results the description does not ask for were dropped: the rule's lexical-cue
  variant, the overlap span baseline, the invalid-BIO rate and the alternative-question
  false positives. Their numbers stay in `results/`.
- The TODO placeholders are one line each, so the draft the TA reads shows the real
  length.

Part 2 is still slightly over the TA's rule of thumb of under one page per week. It
includes the Data section, which frames the whole report and now carries the Telugu
finding that Parts 4–6 rely on. The draft PDF with TODO markers is 2.71 pages, against
2.72 before Part 4.

**Update, 28 September 2026 (TA feedback on Parts 2–4,
[`../docs/feedback/parts-2-4.md`](../docs/feedback/parts-2-4.md)).** The Results
paragraphs of §3–§5 now lead with the finding and explain it, instead of listing numbers.
Measured the same way:

| Part | 21 Sep | 28 Sep | Budget |
| --- | --- | --- | --- |
| Title block + §1 | 0.26 | 0.26 | 0.35 |
| 2 — §2 and §3 | 1.05 | 1.06 (0.66 + 0.40) | 1.1 |
| 3 — §4 | 0.58 | 0.60 | 0.55 |
| 4 — §5 | 0.52 | 0.57 | 0.45 |
| **Title, §1, Parts 2–4** | **2.40** | **2.48** | **2.45** |

Title, §1 and Parts 2–4 are now 0.03 page over their combined budget. Most of the
growth is in §5: the Table 5 caption now explains the bold and the "unseen" row, and the
method states the within-language comparison. Both answer TA questions. Parts 5–8,
limitations and conclusion have 2.52 pages left against their 2.55 budget, so they must
come in 0.03 under. The draft PDF with TODO markers is 2.78 pages.

**Update, 28 September 2026 (Part 5: learned answerability).** Part 5 extends §3. A
marker at "Learned classifiers" splits §3's text between Parts 2 and 5, and Table 3's
growth over its Part 2 size is charged to Part 5.

| Part | Before Part 5 | With Part 5 | Budget |
| --- | --- | --- | --- |
| Title block + §1 | 0.26 | 0.26 | 0.35 |
| 2 — §2 and §3 (text, and Table 3 at its Part 2 size) | 1.06 | 1.04 (0.66 + 0.24 + 0.14) | 1.1 |
| 3 — §4 | 0.60 | 0.60 | 0.55 |
| 4 — §5 | 0.57 | 0.57 | 0.45 |
| 5 — §3 (text, Table 3's growth, Table 4) | — | 0.61 (0.40 + 0.10 + 0.11) | 0.55 |
| **Title, §1, Parts 2–5** | **2.48** | **3.07** | **3.0** |

Parts 2 and 5, which share §3, take 1.65 pages together, exactly their combined budget.
Part 5 is 0.06 over its own share, and the Part 2 text in §3 was cut to pay for it. The
Part 2 example of a rule error moved into Part 5's error analysis, and the majority
class left Table 3: its scores follow from Table 1's answerable shares, so the caption
gives its macro-F1. Table 3 is a full-width `table*` again. With three models side by
side it takes the same area as three stacked blocks, and each language's row compares the
models directly. The feature list and the reason the Part 4 perplexity is not a feature
are in the appendix.

The 0.07 page by which Title, §1 and Parts 2–5 exceed their 3.0 is the Part 3–4 overrun
recorded above, less the introduction's slack. Parts 6–8, limitations and conclusion
have 1.93 pages against their 2.0 budget. The draft PDF with TODO markers, as the TA reads
it, goes from 2.78 to 3.34 pages of body.

**Update, 5 October 2026 (TA feedback on Parts 2–5,
[`../docs/feedback/parts-2-5.md`](../docs/feedback/parts-2-5.md)).** The TA asked for
three additions and again named length as the main problem. The additions went in:

- Table 1 has its per-split overall rows back.
- Table 5 gives the empty output's answer-token F1, and its caption names the metric.
- §4 says that the BIO tests pass, and the appendix gives the suite's size.

Cuts across §2–§5 paid for them and for the 0.07-page overrun. Every caption was
shortened. Details moved to the appendix (the `<unk>` threshold's rationale, the
zero-width characters) or were dropped where the report already gives them elsewhere:
the overall counts (now in Table 1), the labeller's settings selection (appendix), and
the script tokens for `when` and `how many` (five of the six are in Table 2). Measured
the same way, with the measurement script rebuilt and now kept in the repository as
`scripts/measure_pages.py`. It credits a `table*` with both columns, and before any edit
it reproduced the 28 September shares. Table 3's 0.22 page is split between Parts 2
and 5 in the same proportion as before.

| Part | 28 Sep | 5 Oct | Budget |
| --- | --- | --- | --- |
| Title block + §1 | 0.26 | 0.26 | 0.35 |
| 2 — §2 and §3 (text, and Table 3 at its Part 2 size) | 1.04 | 1.01 (0.66 + 0.22 + 0.13) | 1.1 |
| 3 — §4 | 0.60 | 0.60 | 0.55 |
| 4 — §5 | 0.57 | 0.53 | 0.45 |
| 5 — §3 (text, Table 3's growth, Table 4) | 0.61 | 0.60 (0.40 + 0.09 + 0.11) | 0.55 |
| **Title, §1, Parts 2–5** | **3.07** | **2.99** (rows rounded) | **3.0** |

Without TODO markers, Part 5 now ends at the foot of page 3, so Parts 6–8, limitations
and conclusion have 2.01 pages against their 2.0 budget. §4 stays at 0.60 because
the additions it gained (test results, the F1 definition in the caption) cost as much
as its cuts. (This update said Part 6 should extend Tables 3 and 5; the Part 6 plan
replaced that with a one-column Table 7, see above.) The draft PDF with TODO markers goes from 3.34 to 3.24 pages of
body.

**Update, 5 October 2026 (Part 6: integrated QA).** §6 holds the method, Table 7 and
the takeaway-first results. The error analysis gives its category counts in the text
rather than in a second table: a 12-row table of categories cost 0.17 page, and the
section came to 0.97 with it. The script still writes `tables/integrated-qa-errors.tex`
(per language) from the annotations, for the record. Measured the same way:

| Part | Budget | 5 Oct (Part 6) |
| --- | --- | --- |
| Title block + §1 | 0.35 | 0.26 |
| 2 — §2 and §3 | 1.1 | 1.01 |
| 3 — §4 | 0.55 | 0.60 |
| 4 — §5 | 0.45 | 0.53 |
| 5 — §3 | 0.55 | 0.60 |
| 6 — §6 (text and Table 7) | 0.7 | 0.71 |
| **Title, §1, Parts 2–6** | **3.7** | **3.70** (rows rounded) |

Parts 7–8, limitations and conclusion have 1.30 pages against their 1.3 budget. Without
TODO markers, the body ends at 3.79 pages, including the stack of empty §7–§10 headings.
The draft PDF with TODO markers, as the TA reads it, has 3.91 pages of body (was 3.24).

**Update, 19 October 2026 (Parts 2–6 TA feedback).** §6 gained the macro-F1-tuned
threshold comparison, both exact-match figures (46% Part 3 code, 50% SQuAD-v2) and the
two uncounted errors (`docs/feedback/parts-2-6.md`). That cost about 0.12 page. Tightening
§6, and moving the cross-fitted F1 figure to the appendix, won most of it back: §6 is
**0.74** (was 0.71, budget 0.7). Title, §1 and Parts 2–6 now take 3.73 pages, so
Parts 7–8, limitations and conclusion have 1.27 against their 1.3 budget. Without TODO
markers the body ends at 3.82 pages (was 3.79), including the empty §7–§10 headings.

**Update, 26 October 2026 (Part 7: extensions).** §8 holds both extensions and Table 8,
whose columns (F1, macro-F1 per method) are cross-fitted throughout. The introduction's
roadmap TODO became three lines. Measured the same way:

| Part | Budget | 19 Oct | 26 Oct (Part 7) |
| --- | --- | --- | --- |
| Title block + §1 | 0.35 | 0.26 | 0.31 |
| 2 — §2 and §3 | 1.1 | 1.01 | 1.01 |
| 3 — §4 | 0.55 | 0.60 | 0.59 |
| 4 — §5 | 0.45 | 0.53 | 0.53 |
| 5 — §3 | 0.55 | 0.60 | 0.60 |
| 6 — §6 | 0.7 | 0.74 | 0.74 |
| 7 — §8 (text and Table 8) | 0.55 | — | 0.56 |
| **Title, §1, Parts 2–7** | **4.25** | | **4.34** |

§8 measures 0.59 with the Limitations heading that follows it in the same file; the
heading is about 0.03. Part 8, limitations and conclusion have about 0.66 page against
their 0.75 budget. Without TODO markers the body ends at 4.41 pages, including the empty
§7, §9 and §10; the draft PDF the TA reads has 4.50 pages of body.

### Final, with Part 8 (26 Oct 2026)

The sections now follow the investigation: Extensions (§7) come before the Challenge Set
(§8), which evaluates them, and Limitations and Conclusion share
`09-limitations-conclusion.tex`. To fit Part 8, §8 and §9–§10 were written to budget and
then trimmed, and a phrase or two came out of §1, §6 and §7. Measured with `\draftfalse`:

| Part | Budget | 26 Oct (final) |
| --- | --- | --- |
| Title block + §1 | 0.35 | 0.31 |
| 2 — §2 and §3 before the split | 1.1 | 0.90 |
| 5 — §3 from the split | 0.55 | 0.72 |
| 3 — §4 | 0.55 | 0.59 |
| 4 — §5 | 0.45 | 0.53 |
| 6 — §6 | 0.7 | 0.73 |
| 7 — §7 | 0.55 | 0.56 |
| 8 — §8 (text and Table 9) | 0.45 | 0.40 |
| Limitations + conclusion | 0.3 | 0.25 |
| **Body** | **5.0** | **4.98** |

(§3 is split at "Learned classifiers"; its tables are credited to the part that defines
them.) With the default `\flushbottom` the body ends at 4.99 pages. There is no slack
left: any addition to the body needs an equal cut.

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

## Compiler and fonts

The report quotes Arabic, Korean and Telugu tokens, which the Times fonts of the ACL
template cannot render. `main.tex` therefore loads script fonts through `fontspec`
and **must be compiled with XeLaTeX**: `scripts/build_report.sh` (tectonic) already
does this; in Overleaf set **Menu → Compiler → XeLaTeX** once.

Fonts are resolved in this order (see the font block in `main.tex`):

1. `report/fonts/` — vendored Noto fonts (SIL Open Font License), each committed
   with its licence file. **This is what Overleaf uses.**
   - `NotoNaskhArabic-Regular.ttf`, version 2.021, from
     <https://github.com/notofonts/notofonts.github.io/tree/main/fonts/NotoNaskhArabic/hinted/ttf>
   - `NotoSansKR-Regular.otf`, version 2.004, from
     <https://github.com/notofonts/noto-cjk/tree/main/Sans/SubsetOTF/KR>. It is an
     `.otf` because the only Korean `.ttf` in that repository is a variable font,
     which XeTeX does not handle well.
   - `NotoSansTelugu-Regular.ttf`, version 2.005, from
     <https://github.com/notofonts/notofonts.github.io/tree/main/fonts/NotoSansTelugu/hinted/ttf>
2. macOS system font files by path (Geeza Pro, Apple SD Gothic Neo, Kohinoor
   Telugu) — a local fallback only; it does not exist on Overleaf.
3. Nothing — glyphs missing, and the build log warns `FONTS:`.

One trap worth knowing: because of fallback 2, a Mac build looks right even if
`report/fonts/` is missing, while Overleaf silently drops every Arabic, Korean and
Telugu glyph. If tokens come out blank on Overleaf, check that the compiler is
XeLaTeX and search the log for `FONTS:`.

Wrap single tokens in `\ar{}`, `\ko{}` or `\te{}`; the generated tables under
`tables/` already do. XeTeX shapes a single Arabic word correctly but does not
reverse the order of several Arabic words, so keep Arabic quotations to one word.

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
