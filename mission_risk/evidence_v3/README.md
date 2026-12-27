# Expanded finite-grid evidence

This is a synthetic evidence extension of the reset-screening manuscript. It is not controller/EtherCAT data and cannot establish absolute priority or journal acceptance.

## Run the complete experiment

Use Python 3.12:

```bash
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run_evidence.py
python audit_evidence.py
```

The default run evaluates 90 in-catalog worlds and 12 stress worlds at three batch sizes, with 10,000 independent pseudorandom replications in ten seed blocks per configuration. It uses three screening programs, two interval constructions, and direct mission follow-up. All count arrays are retained in `execution/counts/`. Those counts are reused across interval methods and thresholds; the 21,420,000 policy-interval evaluations are not independent data sets.

The protocol is frozen locally before execution and hashed. It is not an external preregistration. `--reps`, `--limit`, and `--out` are diagnostic options; such partial runs are not the full evidence set and do not pass the full audit.

The planned exposure-time budget is 180n. Direct follow-up reserves both screening and mission time per enrolled item. The diversified design enrolls more items than split-only designs, so financial cost is not equalized when preparation costs are positive.

## Outputs

- `PROTOCOL.json`: factor levels, thresholds, seed rules, contrasts and scope.
- `summary.csv`: all decision, coverage and error counts with pointwise Monte Carlo intervals.
- `paired_contrasts.csv`: prespecified contrasts by replicate. Intervals are descriptive and pointwise.
- `simultaneous_false_support.csv`: Bonferroni simultaneous upper limits over the declared in-catalog false-support rows.
- `seed_blocks.csv`: results for every independent seed block.
- `solver_checks.csv`: comparison of sampled count realizations against an independent LP formulation.
- `RUN_REPORT.json` and `AUDIT.json`: actual execution and regeneration checks.
- `counts/case_*.npz`: one array of shape (3 sample sizes, 10,000 replications, 9 integer counts) per world, with column names and case metadata.

Coverage for a specified catalog is distinct from robustness to omitted reset mechanisms, dependent batches, or wrong component laws. Stress outcomes must be reported even when unfavorable. More simulation does not repair a structural identification failure or establish that similar theory has not appeared in the literature.

The previous academic revision remains in `../academic_revision/`. The expanded manuscript and evidence report will distinguish the prior deterministic planning illustration from the newly sampled Monte Carlo experiment.
