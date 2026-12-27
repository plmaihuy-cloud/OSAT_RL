# Mission-risk research materials for OSAT_RL

Author: Mai Ngoc Huy. Affiliation supplied by the author: WorldQuant University, Washington, DC 20002, USA. Email: plmaihuy@gmail.com. ORCID: 0009-0001-2812-2689.

Target repository: https://github.com/plmaihuy-cloud/OSAT_RL
Intended isolated study directory: mission_risk/

## Upload and run
The bootstrap writes a new directory called mission_risk_repository_update. Upload its CONTENTS into the existing OSAT_RL repository, preserving mission_risk/ and .github/workflows/mission-risk.yml. This adds a dedicated study directory and a distinct workflow filename. Do not overwrite unrelated repository files. If either new path already exists, review it before uploading.

Commit the files, then choose Actions > Reproduce mission-risk study > Run workflow. The proposed workflow also runs for pushes to a branch whose name begins mission-risk/. No credentials are included in the package.

## Execution evidence
The numerical JavaScript code was executed in the tool runtime and produced 315 summary rows from 45 synthetic configurations, seven comparison policies and 1,000 replications per configuration, plus 3,000 deliberate reset-misspecification runs. Nine structural checks passed. The reference CSV and stress JSON contain those executed results.

The Node wrapper, GitHub workflow, Python bootstrap and document build are not claimed as executed here. The reference-comparison logic was checked in a JavaScript test harness, including deliberate perturbation detection. This is distinct from an actual Node/file-system execution on GitHub.

## Scientific scope
No controller or EtherCAT data are required for the mathematical counterexamples. The paper is about inferential limits. It does not establish that adaptive audit selection is superior or that any physical controller meets a reliability target.

## Submission status
TITLE_PAGE.md and the cover letter now contain the known author metadata. The existing repository URL is known; access and this study's publication there remain unverified. Study-specific funding, competing interests and final submission approval remain for author review in AUTHOR_CONFIRMATIONS.md.

The workflow reruns the numerical study, compares it with the reference, exports manuscript.md to manuscript.tex and manuscript.pdf, and separately exports TITLE_PAGE.md. Inspect the compiled equation, table and reference formatting. A green workflow confirms the checks that ran; it does not establish novelty or journal acceptance.
