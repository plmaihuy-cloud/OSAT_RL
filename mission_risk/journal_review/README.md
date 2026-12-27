# JRR journal-readiness review

Recommended title: **Limits of mission-risk identification in reset-based acceptance testing**.

Target: **Proceedings of the Institution of Mechanical Engineers, Part O: Journal of Risk and Reliability**, Original Research Article.

## Status

The journal-format corrections have been completed. The scientific status is **HOLD**: a theorem-level comparison with the closest related public archive remains incomplete. Its landing metadata is accessible; the archive download returned HTTP 403 in the recorded audit. No absolute-priority certificate is required or claimed, but the specific contribution should be distinguished from the closest work before submission is recommended.

The numerical evidence is unchanged. The revised main document contains 7 figures, 3 editable tables, a 156-word abstract and approximately 4,940 whitespace-delimited words. Supplementary Table S1 contains the established-method audit. Vector PDF and EPS artwork can be generated from the original vector files; 300 dpi raster previews are supplied. The manuscript, title page and cover letter use the same title.

## Rebuild the reviewed documents

Use the pinned requirements from `../evidence_v3/requirements.txt`, Pandoc, XeLaTeX, DejaVu fonts and Poppler `pdftops`:

```bash
python prepare_review.py --source ../evidence_v3 --pdf
```

The supplied LaTeX can also be compiled directly from this directory with XeLaTeX and the `figures/` directory present. The latest numerical run and all raw counts remain in `../evidence_v3/execution/`; this review changes the exposition and formatting, not those data.

## Intended upload roles after the scientific hold is resolved

- `JRR_Reviewed_Manuscript`: anonymous main document; Word and LaTeX are supplied in the review archive.
- `JRR_Title_Page`: author details and editor-only identifying information.
- `JRR_Cover_Letter`: author-editable cover letter.
- `JRR_Supplementary_Notes`: supplementary explanation and Table S1.
- `figures/`: separate artwork; vector PDF/EPS preferred for charts.
- The unchanged numerical reproducibility archive: source, protocol, reference data and retained synthetic counts.

`JRR_Readiness_Review_VI` and `JRR_Readiness_Checks.json` are internal review records, not manuscript files to submit as scientific content. Final originality, exclusivity and manuscript approval attestations belong to the human author. No journal submission has been made.

Official journal instructions: https://journals.sagepub.com/author-instructions/pio
