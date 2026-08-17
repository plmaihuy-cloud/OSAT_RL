# OSAT RL – Reinforcement Learning for Semiconductor Assembly Scheduling

This repository contains the full implementation and evaluation of a multi‑agent reinforcement learning (MARL) framework for the **OSAT (Outsourced Semiconductor Assembly and Test)** scheduling problem. The project was developed as part of a Master's thesis.

## 🚀 Features
- **4 MARL architectures**: CTDE, Independent, Flat, Value Decomposition
- **PPO** with GAE (Generalized Advantage Estimation)
- **Full‑fidelity simulation** with 5‑minute discrete time steps (dt=5)
- **Comprehensive evaluation** on 27 unique physical scenarios (3 Variability × 3 Demand × 3 Failure) × 10 replications
- **Benchmarking** against traditional heuristics: FIFO, SPT, EDD
- **Statistical validation** via ANOVA, Tukey HSD, Cohen’s d, and paired t‑tests
- **Rich reporting**: boxplots, radar charts, trade‑off scatter plots, interaction plots, and performance tables.

## 📁 Repository Structure
