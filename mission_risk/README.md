# Journal-readiness review

The recommended journal is **Journal of Risk and Reliability**, Original Research Article. The reviewed title is **Limits of mission-risk identification in reset-based acceptance testing**. See [journal_review/](journal_review/), the [reviewed manuscript](journal_review/JRR_Reviewed_Manuscript.pdf), and the [Vietnamese critical review](journal_review/JRR_Readiness_Review_VI.pdf).

**Status: HOLD before submission recommendation.** Journal-format corrections are complete, but the nearest-work theorem-level comparison remains open. The public archive download returned HTTP 403 in the recorded source audit. No absolute-priority or acceptance claim is made. No journal submission has occurred. Numerical data remain unchanged.

---

# Current research version

The expanded evidence version is in [evidence_v3/](evidence_v3/): [manuscript](evidence_v3/Mission_Risk_Evidence_Manuscript.pdf), [critical review](evidence_v3/Evidence_Review_VI.pdf), and [reproduction instructions](evidence_v3/README.md).

It evaluates 90 in-catalog and 12 assumption-violating worlds at three sample sizes, with 10,000 replications each. The 102 retained raw count arrays match local and GitHub execution. The [numerical workflow](https://github.com/plmaihuy-cloud/OSAT_RL/actions/runs/52125161783) passed; PDFs were built and visually checked locally. The current paper has seven figures and four tables.

More data quantify conditional performance and expose failure cases. They do not establish absolute priority, universal design superiority, physical-equipment validity, or journal acceptance. A close prior research archive is explicitly discussed. No manuscript has been submitted.

The [academic_revision/](academic_revision/) directory preserves version 2. The earlier submission directory and archive below preserve version 1 for traceability; they are not the current main manuscript.

---

## Archived version 1 instructions

# Pass-rate equivalence and mission-risk bounds

This repository branch contains a computational research article and its reproducibility supplement. All observations are synthetic binomial counts; no controller or EtherCAT data are used.

## Reproduce
From mission_risk/:
```bash
node study.cjs
node verify_reference.cjs
```
The study has 45 synthetic configurations, seven policies and 1,000 replications per configuration, plus three reset-misspecification stress configurations. Shared random numbers induce dependence across policy evaluations. The reference contains 315 summary rows plus three stress summaries. Node.js 22 reruns have matched those summaries with maximum absolute difference zero.

## Build submission files
The workflow .github/workflows/mission-risk.yml installs Pandoc, XeLaTeX and PyMuPDF, reruns the numerical checks, then runs prepare_submission.py. It creates PDF, LaTeX and Word versions, a supplement archive, per-page PNG renders, a preflight report and JRR_Submission_Package.zip. Compile the LaTeX sources with XeLaTeX.

## Files to submit
The submission/ directory contains:
- 01_Manuscript: anonymous main manuscript.
- 02_Title_Page: author details and confirmed declarations, editor-only.
- 03_Cover_Letter.
- 04_Supplementary_Material.zip: source, synthetic reference data and rerun results.
- 05_Preflight_Report.json and 06_Upload_Instructions.md: supporting checks and upload mapping.

Funding and competing-interest declarations were explicitly confirmed by the author for this study. See AUTHOR_CONFIRMATIONS.md. No article has been submitted. Originality, exclusivity and final submission attestations are completed by the author in the journal portal.

## Scientific conclusion
The experiments demonstrate inferential limits and a reset-model observational alias. They do not establish adaptive-audit superiority or physical-equipment reliability. A green workflow validates the checks that ran and is not a guarantee of journal acceptance.
