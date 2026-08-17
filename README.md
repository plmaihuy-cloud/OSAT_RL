.
├── .github/                    # GitHub Actions workflows (optional)
├── data/                       # CSV configuration files for the simulation
│   ├── stage_config_base.csv
│   ├── variability_parameters.csv
│   ├── failure_parameters.csv
│   ├── global_params.csv
│   ├── product_mix.csv
│   ├── demand_patterns.csv
│   └── experiment_conditions.csv
├── final_output/               # Trained models, evaluation logs, and final CSV results
│   ├── best_*.pt               # Best model checkpoints per architecture
│   ├── eval_*.csv              # Evaluation results per architecture
│   ├── eval_heuristics.csv     # Heuristic baselines
│   └── all_evaluations.csv     # Combined master file (1890 rows)
├── report/                     # Generated analysis reports
│   ├── *.png                   # Boxplots, radar chart, trade-off scatter, interaction plots
│   ├── *.csv                   # ANOVA, Tukey, performance tables
│   └── FINAL_REPORT.md         # Summary report
├── OSAT_RL_Final.py            # Main training & evaluation script
├── RL_Final_Report.py          # Analysis & report generation script
└── requirements.txt            # Python dependencies
