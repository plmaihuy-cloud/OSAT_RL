# Supplementary notes

## S1. Established ingredients and the restricted claim

The following audit supports the positioning of the manuscript; it is not an exhaustive priority search. The public archive cited as reference 10 overlaps the broad motivation. Its accompanying theorem-level comparison remains open because the source download returned HTTP 403 during this review.

**Supplementary Table S1. Established ingredients and their restricted role.**

| Established foundation | Already available | Restricted role here |
|---|---|---|
| Mission-oriented burn-in [1,7,8] | Reliability and cost objectives under heterogeneity and uncertainty | Defines the decision target; not claimed as new |
| Exposure-duration planning [9] | Changing test time can improve discrimination | Checks identification in the specified reset catalog |
| Discriminating designs [2] | Choose experiments to separate rival models | Supplies a heuristic comparator |
| Linear-fractional programming [3] | Optimize ratios over linear constraints | Computes catalog-conditional bounds |
| Concentration bounds [4] | Finite-sample probability inequalities | Controls the declared independent batches |
| Virtual age [5] | Models between minimal and perfect repair | Represents reset assumptions abstractly |
| Latent identifiability [6] | Distinguishes identifiable and ambiguous latent structures | Motivates the observation-specific reset analysis |


## S2. Numerical conventions and Monte Carlo coverage

The retained JavaScript benchmark uses a decision margin of 1e-12. The Python extension uses a decision margin of 1e-10 and a tolerance of 1e-9 when counting coverage. LP-versus-vertex agreement checks concern sampled endpoint pairs, not rigorous interval-arithmetic certificates.

The row with empirical coverage 94.41% has a simultaneous 95% Monte Carlo interval [93.39%,95.33%] after a Bonferroni correction over 1,890 coverage rows. This interval concerns that row's simulated coverage probability; it is not an interval for an industrial reliability parameter.

For each fixed three-audit program, an error allocation alpha/3 per batch gives joint coverage at least 1-alpha under the stated catalog and independence assumptions. Direct mission follow-up uses its own 95% interval conditional on the number of accepted items. Neither construction is an anytime-valid procedure.

## S3. Reproducibility and scope

No numerical data or scientific estimates were changed by this journal-format review. The original 102 count arrays, source, protocol and hashes are retained in the research archive. The companion package contains the evidence runner and audit so that those counts can be regenerated. Use Python 3.12 and the pinned requirements, run run_evidence.py, then audit_evidence.py.

The study is mathematical and computational. It establishes neither a hardware reset law nor the frequency of ambiguous populations in production. Equal planned exposure time does not equalize item-preparation or financial cost.
