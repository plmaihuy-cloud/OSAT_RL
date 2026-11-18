# Revision v2.0 (Discover Artificial Intelligence, submission 8b82aaa1)

This folder reproduces every number and figure in the revised manuscript.

## Why it is needed

`OSAT_RL_Final.py` on the main branch still drains unfinished work under FIFO after the horizon (`metrics()`) and generates arrivals at the terminal step. The manuscript results use the corrected terminal boundary: no drain and no terminal arrivals. `scripts/osat_env.py` is the same simulator with both switches (`env.drain`, `env.terminal_arrival`, default off). The old file `report/canonical_evaluation.csv` comes from the drained version and does not match the manuscript tables; `results/rerun_terminal.csv` does.

## Layout (place `revision/` at the repository root)

- `scripts/osat_env.py`: simulator, corrected terminal boundary
- `scripts/ptload.py`, `scripts/policies.py`: read the archived `final_output/best_*.pt` checkpoints and run them greedily in NumPy (PyTorch not required for evaluation)
- `scripts/run_benchmark.py terminal|drain`: 27 scenarios x 10 seeds x 7 policies, plus action logs
- `scripts/run_ablation.py`: four static stage-rule assignments
- `scripts/run_scaling.py size|horizon`: zero-shot scaling experiments
- `scripts/stats.py`: Friedman, Kendall W, Holm-corrected Wilcoxon, bootstrap CIs, analysis by factor level
- `scripts/figs.py`: Figures 1 to 5
- `results/`: all CSV/JSON outputs used in the paper
- `figures/`: Figures 1 to 5 at 300 dpi

## Run (from `revision/results/`)

```
python ../scripts/run_benchmark.py terminal   # about 3 min, writes rerun_terminal.csv
python ../scripts/run_benchmark.py drain      # stopping-rule sensitivity
python ../scripts/run_ablation.py
python ../scripts/run_scaling.py size
python ../scripts/run_scaling.py horizon
python ../scripts/stats.py
python ../scripts/figs.py
```

Checkpoints used: best_ctde.pt (episode 931), best_independent.pt (550), best_flat.pt (832), best_value.pt (787).
Seeds: 100000 + replication + 1000 x scenario index (benchmark); 200000 + 1000 x cell + replication (scaling).
