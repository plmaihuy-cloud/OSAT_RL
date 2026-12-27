# Academic revision: mission-risk nonidentifiability

This revision supersedes the scientific claims of the earlier submission package. It is a mathematical and computational study with synthetic observations. It has not been submitted to a journal. Technical file completion does not establish novelty or acceptance.

## Scientific scope
The revised claim is an explicit reset-screening equivalence family, its bias direction, a zero-overhead identification failure inside an expanded catalog, and exposure diversification that restores identification in that four-class catalog. The work does not introduce a general optimization algorithm or demonstrate adaptive superiority. Priority relative to all relevant literature is not established. See the Vietnamese academic review for objections and remaining limitations.

## Reproduce the retained Monte Carlo benchmark
From this directory, with Node.js (tested on Node 22 in GitHub Actions and Node 24 locally):

```bash
node study.cjs
node verify_reference.cjs
```

The study produces 315 summary rows for 45 configurations, seven policies and 1,000 replications each, plus three stress summaries. Policy records share random numbers and are not independent trials. The original reference summaries are in `reference/`. The numerical checker compares all fields with tolerance 1e-9.

## Reproduce the new analysis and four figures
Use Python 3.12 in a fresh environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-analysis.txt
python extend_analysis.py
```

This checks 14,400 family parameter combinations, writes 18 design-bound rows and 15 interval-sensitivity rows, checks 15 finite-size bound pairs against an independent vertex enumeration, and generates four PDF/PNG figures. It reads the retained Monte Carlo reference summaries for Figures 2 and 3; these are not new Monte Carlo replications. Figure 4 is a population-centered planning calculation, not sampled rejection power. The full parameter grid is supplied, including tiny risk gaps.

## Build the documents
Install Pandoc, XeLaTeX and DejaVu fonts using your operating system, then run:

```bash
python build_revision.py
python qa_pdfs.py
```

The build writes the anonymous main PDF/TeX/Word, title page, cover letter, and Vietnamese review PDF. Compile the LaTeX source with XeLaTeX from this directory; the figures directory is required. QA checks text boundaries and renders every page; automated boundary checks do not replace visual review.

## Results and interpretation
`results/extension_summary.json` records structural checks. `results/design_bounds.csv` reports exact and finite-band planning bounds. `results/exact_interval_sensitivity.csv` uses Clopper–Pearson intervals at rounded expected counts and does not estimate power or coverage. All risk conclusions are conditional on the component laws, reset rules and independent binary-batch protocol stated in the manuscript. The diversified program enrolls more items at equal exposure time; it is not necessarily cheaper financially.

The previous GitHub workflow certified the retained benchmark and earlier package, not this entire revision. This revision was executed and rendered locally. The supplied validation report states the checks actually run. The earlier package is retained for traceability and should not be uploaded together as an alternative main manuscript.
