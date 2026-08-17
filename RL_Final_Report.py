#!/usr/bin/env python3
"""
RL_Final_Report_v2.py

Final statistical validation/report generator for the 6-hour OSAT RL prototype.

Designed for outputs containing:
  eval_ctde.csv
  eval_independent.csv
  eval_flat.csv
  eval_value.csv
  eval_heuristics.csv
  history_*.csv (when available)
  training_config.json (optional)

IMPORTANT:
- Does NOT trust all_evaluations.csv blindly because repeated/mixed evaluation runs
  may overwrite it.
- Reconstructs the canonical evaluation dataset from the per-policy evaluation files.
- Expected default design:
    7 policies x 27 operating scenarios x 10 replications = 1,890 rows.
- Treats all-zero tardiness as non-discriminating for the 6-hour prototype.
- Reports missing training histories explicitly rather than fabricating convergence evidence.

USAGE
-----
Folder:
    python RL_Final_Report_v2.py --results ./final_output --out-dir ./RL_Final_Report

ZIP:
    python RL_Final_Report_v2.py --results ./final_output.zip --out-dir ./RL_Final_Report

Dependencies:
    pip install numpy pandas scipy statsmodels matplotlib
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from scipy import stats
except Exception as e:
    raise SystemExit("scipy is required. Install with: pip install scipy") from e

try:
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    from statsmodels.stats.anova import anova_lm
    from statsmodels.stats.multicomp import pairwise_tukeyhsd
    from statsmodels.stats.multitest import multipletests
except Exception as e:
    raise SystemExit("statsmodels is required. Install with: pip install statsmodels") from e

try:
    import matplotlib.pyplot as plt
except Exception as e:
    raise SystemExit("matplotlib is required. Install with: pip install matplotlib") from e


POLICY_ORDER = [
    "FIFO", "SPT", "EDD",
    "Flat-MARL",
    "H-MARL-Indep",
    "H-MARL-CTDE",
    "H-MARL-Value",
]

RL_POLICIES = ["Flat-MARL", "H-MARL-Indep", "H-MARL-CTDE", "H-MARL-Value"]
HEURISTICS = ["FIFO", "SPT", "EDD"]

METRICS = {
    "throughput": True,
    "makespan": False,
    "flow_time": False,
    "energy_efficiency": False,
    "tardiness": False,
    "oee": True,
}

EXPECTED_EVAL_FILES = {
    "eval_ctde.csv": "H-MARL-CTDE",
    "eval_independent.csv": "H-MARL-Indep",
    "eval_flat.csv": "Flat-MARL",
    "eval_value.csv": "H-MARL-Value",
}

POLICY_ALIASES = {
    "RL": "RL",
    "H-MARL-Independent": "H-MARL-Indep",
    "H-MARL-Indep": "H-MARL-Indep",
    "H-MARL-CTDE": "H-MARL-CTDE",
    "H-MARL-Value": "H-MARL-Value",
    "Flat-MARL": "Flat-MARL",
    "FIFO": "FIFO",
    "SPT": "SPT",
    "EDD": "EDD",
}


def extract_results(path: Path, temp_root: Path) -> Path:
    if path.is_dir():
        return path
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix.lower() != ".zip":
        raise ValueError("--results must be a directory or .zip file")
    target = temp_root / "results"
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "r") as z:
        z.extractall(target)

    # Find directory containing eval files.
    candidates = [target] + [p for p in target.rglob("*") if p.is_dir()]
    scored = []
    for c in candidates:
        score = sum((c / fn).exists() for fn in list(EXPECTED_EVAL_FILES) + ["eval_heuristics.csv"])
        if score:
            scored.append((score, c))
    if not scored:
        raise FileNotFoundError("Could not find eval_*.csv files inside ZIP")
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[0][1]


def normalize_policy(s):
    return POLICY_ALIASES.get(str(s), str(s))


def load_canonical(root: Path):
    frames = []
    audit_rows = []

    for fn, expected_policy in EXPECTED_EVAL_FILES.items():
        p = root / fn
        if not p.exists():
            audit_rows.append({"check": fn, "status": "MISSING", "detail": "Required RL evaluation file not found"})
            continue
        df = pd.read_csv(p)
        if "policy" not in df.columns:
            raise ValueError(f"{fn} has no policy column")
        df["policy"] = df["policy"].map(normalize_policy)

        actual = sorted(df["policy"].dropna().unique().tolist())
        if len(actual) == 1 and actual[0] != expected_policy:
            # Force canonical name only when this file clearly represents one policy.
            df["policy"] = expected_policy
        frames.append(df)
        audit_rows.append({"check": fn, "status": "OK", "detail": f"{len(df)} rows; policy={expected_policy}"})

    hp = root / "eval_heuristics.csv"
    if hp.exists():
        h = pd.read_csv(hp)
        h["policy"] = h["policy"].map(normalize_policy)
        h = h[h["policy"].isin(HEURISTICS)].copy()
        frames.append(h)
        audit_rows.append({"check": "eval_heuristics.csv", "status": "OK", "detail": f"{len(h)} heuristic rows"})
    else:
        audit_rows.append({"check": "eval_heuristics.csv", "status": "MISSING", "detail": "Heuristic evaluation file not found"})

    if not frames:
        raise ValueError("No evaluation files could be loaded")

    df = pd.concat(frames, ignore_index=True)

    needed = ["policy", "variability", "demand", "failure", "replication"] + list(METRICS)
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Evaluation data missing columns: {missing}")

    # Exact duplicate rows should not contribute extra sample size.
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    if len(df) != before:
        audit_rows.append({
            "check": "exact_duplicates",
            "status": "WARNING",
            "detail": f"Removed {before-len(df)} exact duplicate rows"
        })
    else:
        audit_rows.append({"check": "exact_duplicates", "status": "OK", "detail": "No exact duplicate rows"})

    # Standard factor labels
    for c in ["policy", "variability", "demand", "failure"]:
        df[c] = df[c].astype(str)
    df["replication"] = pd.to_numeric(df["replication"], errors="coerce").astype("Int64")

    return df, audit_rows


def ci95(x):
    x = pd.Series(x).dropna().astype(float)
    n = len(x)
    if n == 0:
        return np.nan, np.nan
    mean = x.mean()
    if n == 1:
        return mean, mean
    se = x.std(ddof=1) / math.sqrt(n)
    tcrit = stats.t.ppf(0.975, n - 1)
    return mean - tcrit * se, mean + tcrit * se


def descriptive_summary(df, active_metrics):
    rows = []
    for policy in POLICY_ORDER:
        g = df[df.policy == policy]
        if g.empty:
            continue
        for metric in active_metrics:
            x = g[metric].dropna().astype(float)
            lo, hi = ci95(x)
            rows.append({
                "policy": policy,
                "metric": metric,
                "n": len(x),
                "mean": x.mean(),
                "std": x.std(ddof=1),
                "median": x.median(),
                "ci95_low": lo,
                "ci95_high": hi,
                "min": x.min(),
                "max": x.max(),
                "cv_pct": (100*x.std(ddof=1)/abs(x.mean())) if abs(x.mean()) > 1e-12 else np.nan,
            })
    return pd.DataFrame(rows)


def wide_summary(long_df):
    cols = []
    base = pd.DataFrame({"policy": [p for p in POLICY_ORDER if p in set(long_df.policy)]})
    for metric in long_df.metric.unique():
        m = long_df[long_df.metric == metric][["policy","mean","std","ci95_low","ci95_high"]].copy()
        m = m.rename(columns={
            "mean": f"{metric}_mean",
            "std": f"{metric}_std",
            "ci95_low": f"{metric}_ci95_low",
            "ci95_high": f"{metric}_ci95_high",
        })
        base = base.merge(m, on="policy", how="left")
    return base


def improvement_vs_fifo(df, active_metrics):
    means = df.groupby("policy")[active_metrics].mean(numeric_only=True)
    if "FIFO" not in means.index:
        return pd.DataFrame()
    rows = []
    for p in means.index:
        if p == "FIFO":
            continue
        for metric in active_metrics:
            fifo = float(means.loc["FIFO", metric])
            val = float(means.loc[p, metric])
            higher = METRICS[metric]
            if abs(fifo) < 1e-12:
                pct = np.nan
            elif higher:
                pct = 100.0 * (val - fifo) / abs(fifo)
            else:
                pct = 100.0 * (fifo - val) / abs(fifo)
            rows.append({
                "policy": p,
                "metric": metric,
                "fifo_mean": fifo,
                "policy_mean": val,
                "improvement_pct_direction_adjusted": pct,
                "direction": "higher_better" if higher else "lower_better",
            })
    return pd.DataFrame(rows)


def build_block_key(df):
    return (
        df["variability"].astype(str) + "|" +
        df["demand"].astype(str) + "|" +
        df["failure"].astype(str) + "|" +
        df["replication"].astype(str)
    )


def friedman_tests(df, active_metrics):
    temp = df.copy()
    temp["block"] = build_block_key(temp)
    rows = []
    for metric in active_metrics:
        pivot = temp.pivot_table(index="block", columns="policy", values=metric, aggfunc="mean")
        policies = [p for p in POLICY_ORDER if p in pivot.columns]
        pivot = pivot[policies].dropna()
        if len(policies) < 3 or len(pivot) < 5:
            rows.append({"metric": metric, "n_blocks": len(pivot), "n_policies": len(policies),
                         "chi2": np.nan, "p_value": np.nan, "status": "insufficient"})
            continue
        stat, p = stats.friedmanchisquare(*[pivot[p].values for p in policies])
        rows.append({"metric": metric, "n_blocks": len(pivot), "n_policies": len(policies),
                     "chi2": stat, "p_value": p, "status": "ok"})
    return pd.DataFrame(rows)


def paired_comparisons(df, active_metrics):
    temp = df.copy()
    temp["block"] = build_block_key(temp)
    comparisons = []
    pairs = []
    for rl in RL_POLICIES:
        for baseline in ["FIFO", "SPT", "EDD"]:
            pairs.append((rl, baseline))
    # Also compare hierarchical architectures to Flat
    for rl in ["H-MARL-Indep", "H-MARL-CTDE", "H-MARL-Value"]:
        pairs.append((rl, "Flat-MARL"))

    raw_rows = []
    for metric in active_metrics:
        piv = temp.pivot_table(index="block", columns="policy", values=metric, aggfunc="mean")
        for a,b in pairs:
            if a not in piv.columns or b not in piv.columns:
                continue
            pair = piv[[a,b]].dropna()
            if pair.empty:
                continue
            diff = pair[a] - pair[b]
            if not METRICS[metric]:
                # Positive "directional_diff" always means A is better.
                directional = pair[b] - pair[a]
            else:
                directional = diff

            try:
                # Wilcoxon can fail if all differences are zero.
                w, p = stats.wilcoxon(pair[a], pair[b], alternative="two-sided", zero_method="wilcox")
            except Exception:
                w, p = np.nan, 1.0 if np.allclose(diff, 0) else np.nan

            # Paired Cohen dz
            sd = diff.std(ddof=1)
            dz = diff.mean()/sd if sd and np.isfinite(sd) and abs(sd) > 1e-12 else np.nan
            raw_rows.append({
                "metric": metric,
                "policy_a": a,
                "policy_b": b,
                "n_pairs": len(pair),
                "mean_a": pair[a].mean(),
                "mean_b": pair[b].mean(),
                "mean_raw_difference_a_minus_b": diff.mean(),
                "mean_directional_advantage_a": directional.mean(),
                "wilcoxon_W": w,
                "p_raw": p,
                "cohen_dz_raw_sign": dz,
            })

    out = pd.DataFrame(raw_rows)
    if not out.empty:
        out["p_holm"] = np.nan
        out["significant_holm_0_05"] = False
        for metric, idx in out.groupby("metric").groups.items():
            pvals = out.loc[idx, "p_raw"].fillna(1.0).values
            reject, pcorr, _, _ = multipletests(pvals, alpha=0.05, method="holm")
            out.loc[idx, "p_holm"] = pcorr
            out.loc[idx, "significant_holm_0_05"] = reject
    return out


def factorial_anova(df, active_metrics, out_dir):
    rows = []
    for metric in active_metrics:
        # Balanced prototype model. Demand remains included as an experimental label,
        # but interpretation must respect the 6-hour horizon.
        formula = (
            f"{metric} ~ C(policy) + C(variability) + C(demand) + C(failure) + "
            f"C(policy):C(variability) + C(policy):C(failure)"
        )
        try:
            model = smf.ols(formula, data=df).fit()
            a = anova_lm(model, typ=2)
            a2 = a.reset_index().rename(columns={"index":"effect"})
            a2["metric"] = metric
            resid_ss = float(a.loc["Residual", "sum_sq"]) if "Residual" in a.index else np.nan
            a2["partial_eta_sq"] = a2.apply(
                lambda r: (r["sum_sq"]/(r["sum_sq"]+resid_ss))
                if r["effect"] != "Residual" and np.isfinite(resid_ss) and (r["sum_sq"]+resid_ss)>0
                else np.nan, axis=1
            )
            a2.to_csv(out_dir / f"anova_{metric}.csv", index=False)
            rows.append(a2)
        except Exception as e:
            pd.DataFrame([{"metric":metric,"error":str(e)}]).to_csv(out_dir / f"anova_{metric}.csv", index=False)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def tukey_tests(df, active_metrics, out_dir):
    summaries = []
    for metric in active_metrics:
        try:
            res = pairwise_tukeyhsd(endog=df[metric].astype(float), groups=df["policy"], alpha=0.05)
            tab = pd.DataFrame(data=res._results_table.data[1:], columns=res._results_table.data[0])
            tab.to_csv(out_dir / f"tukey_{metric}.csv", index=False)
            tab.insert(0, "metric", metric)
            summaries.append(tab)
        except Exception as e:
            pd.DataFrame([{"metric":metric,"error":str(e)}]).to_csv(out_dir / f"tukey_{metric}.csv", index=False)
    return pd.concat(summaries, ignore_index=True) if summaries else pd.DataFrame()


def stability(df, active_metrics):
    rows = []
    grp_cols = ["policy", "variability", "demand", "failure"]
    for key, g in df.groupby(grp_cols):
        row = dict(zip(grp_cols, key))
        for metric in active_metrics:
            x = g[metric].dropna().astype(float)
            row[f"{metric}_mean"] = x.mean()
            row[f"{metric}_std"] = x.std(ddof=1)
            row[f"{metric}_cv_pct"] = 100*x.std(ddof=1)/abs(x.mean()) if abs(x.mean()) > 1e-12 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def policy_ranking(df, active_metrics):
    means = df.groupby("policy")[active_metrics].mean(numeric_only=True)
    rank_cols = []
    for metric in active_metrics:
        asc = not METRICS[metric]
        means[f"rank_{metric}"] = means[metric].rank(method="average", ascending=asc)
        rank_cols.append(f"rank_{metric}")
    means["mean_rank"] = means[rank_cols].mean(axis=1)
    means["overall_rank"] = means["mean_rank"].rank(method="min", ascending=True)
    return means.reset_index().sort_values(["overall_rank","mean_rank"])


def training_analysis(root: Path, out_dir: Path):
    rows = []
    expected = {
        "ctde": "history_ctde.csv",
        "independent": "history_independent.csv",
        "flat": "history_flat.csv",
        "value": "history_value.csv",
    }
    for mode, fn in expected.items():
        p = root / fn
        if not p.exists():
            rows.append({
                "mode": mode, "history_file": fn, "status": "missing",
                "episodes": 0, "early100_reward_mean": np.nan,
                "late100_reward_mean": np.nan, "reward_change_pct": np.nan,
                "reward_slope_per_episode": np.nan, "slope_p_value": np.nan,
                "best_observed_reward": np.nan, "best_episode": np.nan,
            })
            continue

        h = pd.read_csv(p)
        h.to_csv(out_dir / f"training_history_{mode}.csv", index=False)
        if "episode" not in h or "reward" not in h:
            rows.append({"mode":mode,"history_file":fn,"status":"invalid","episodes":len(h)})
            continue
        h = h.dropna(subset=["episode","reward"]).copy()
        h["episode"] = pd.to_numeric(h["episode"])
        h["reward"] = pd.to_numeric(h["reward"])

        n = len(h)
        k = min(100, max(1, n//5))
        early = h.nsmallest(k, "episode")["reward"].mean()
        late = h.nlargest(k, "episode")["reward"].mean()
        change = 100*(late-early)/abs(early) if abs(early)>1e-12 else np.nan
        lr = stats.linregress(h["episode"], h["reward"])
        best_idx = h["reward"].idxmax()

        rows.append({
            "mode": mode,
            "history_file": fn,
            "status": "ok",
            "episodes": n,
            "early100_reward_mean": early,
            "late100_reward_mean": late,
            "reward_change_pct": change,
            "reward_slope_per_episode": lr.slope,
            "slope_p_value": lr.pvalue,
            "best_observed_reward": h.loc[best_idx, "reward"],
            "best_episode": h.loc[best_idx, "episode"],
            "final_policy_loss": h["policy_loss"].dropna().iloc[-1] if "policy_loss" in h and h["policy_loss"].notna().any() else np.nan,
            "final_value_loss": h["value_loss"].dropna().iloc[-1] if "value_loss" in h and h["value_loss"].notna().any() else np.nan,
            "final_entropy": h["entropy"].dropna().iloc[-1] if "entropy" in h and h["entropy"].notna().any() else np.nan,
        })

        # Moving average plot
        fig, ax = plt.subplots(figsize=(9,5))
        ax.plot(h["episode"], h["reward"], alpha=0.25, linewidth=0.8, label="Episode reward")
        roll = h["reward"].rolling(window=min(50, max(5, n//20)), min_periods=1).mean()
        ax.plot(h["episode"], roll, linewidth=2, label="Moving average")
        ax.set_title(f"Training reward: {mode}")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Reward")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / f"training_reward_{mode}.png", dpi=180)
        plt.close(fig)

    return pd.DataFrame(rows)


def plot_metric_boxplots(df, active_metrics, out_dir):
    for metric in active_metrics:
        fig, ax = plt.subplots(figsize=(10,5.5))
        data = [df.loc[df.policy == p, metric].dropna().values for p in POLICY_ORDER if p in set(df.policy)]
        labels = [p for p in POLICY_ORDER if p in set(df.policy)]
        ax.boxplot(data, tick_labels=labels, showfliers=False)
        ax.set_title(f"{metric.replace('_',' ').title()} by policy")
        ax.set_ylabel(metric)
        ax.tick_params(axis="x", rotation=30)
        fig.tight_layout()
        fig.savefig(out_dir / f"boxplot_{metric}.png", dpi=180)
        plt.close(fig)


def plot_means_ci(summary_long, active_metrics, out_dir):
    for metric in active_metrics:
        s = summary_long[summary_long.metric == metric].copy()
        if s.empty:
            continue
        order = [p for p in POLICY_ORDER if p in set(s.policy)]
        s["policy"] = pd.Categorical(s["policy"], categories=order, ordered=True)
        s = s.sort_values("policy")
        yerr = np.vstack([s["mean"]-s["ci95_low"], s["ci95_high"]-s["mean"]])
        fig, ax = plt.subplots(figsize=(10,5.5))
        x = np.arange(len(s))
        ax.errorbar(x, s["mean"], yerr=yerr, fmt="o", capsize=4)
        ax.set_xticks(x)
        ax.set_xticklabels(s["policy"].astype(str), rotation=30, ha="right")
        ax.set_title(f"Mean and 95% CI: {metric.replace('_',' ').title()}")
        ax.set_ylabel(metric)
        fig.tight_layout()
        fig.savefig(out_dir / f"mean_ci_{metric}.png", dpi=180)
        plt.close(fig)


def hypothesis_table(df, active_metrics, paired, training):
    rows = []

    # H1: learned policies improve throughput and makespan vs FIFO.
    h1_parts = []
    for p in RL_POLICIES:
        for m in ["throughput","makespan"]:
            if m not in active_metrics:
                continue
            r = paired[(paired.metric==m)&(paired.policy_a==p)&(paired.policy_b=="FIFO")]
            if not r.empty:
                rr = r.iloc[0]
                h1_parts.append(bool(rr["significant_holm_0_05"] and rr["mean_directional_advantage_a"] > 0))
    h1 = "Supported" if h1_parts and all(h1_parts) else ("Partially supported" if h1_parts and any(h1_parts) else "Not supported")
    rows.append({
        "hypothesis":"H1 Scheduling performance",
        "status":h1,
        "basis":"Paired policy-vs-FIFO comparisons for throughput and makespan using matched scenario/replication blocks."
    })

    # H2: lower energy vs FIFO
    if "energy_efficiency" in active_metrics:
        vals=[]
        for p in RL_POLICIES:
            r=paired[(paired.metric=="energy_efficiency")&(paired.policy_a==p)&(paired.policy_b=="FIFO")]
            if not r.empty:
                rr=r.iloc[0]
                vals.append(bool(rr["significant_holm_0_05"] and rr["mean_directional_advantage_a"]>0))
        h2="Supported" if vals and all(vals) else ("Partially supported" if vals and any(vals) else "Not supported")
    else:
        h2="Not evaluated"
    rows.append({
        "hypothesis":"H2 Energy performance",
        "status":h2,
        "basis":"Paired energy-per-unit comparisons against FIFO."
    })

    # H3 robustness: rankings remain evaluable across variability/failure.
    # Conservative status: descriptive unless policy interactions are shown to be stable.
    rows.append({
        "hypothesis":"H3 Robustness",
        "status":"Evaluated descriptively",
        "basis":"Scenario-level stability/CV and factorial policy×variability and policy×failure effects; industrial robustness remains outside the 6-hour prototype."
    })

    # H4 convergence: only histories actually available.
    ok = training[training.status=="ok"].copy()
    if ok.empty:
        h4="Not testable from supplied package"
    else:
        sigpos = ((ok["reward_slope_per_episode"]>0)&(ok["slope_p_value"]<0.05)).sum()
        if len(ok)==4 and sigpos==4:
            h4="Supported across all four supplied histories"
        elif sigpos>0:
            h4=f"Partially supported ({sigpos}/{len(ok)} available histories show significant positive reward slope)"
        else:
            h4="Not supported by available histories"
    rows.append({
        "hypothesis":"H4 Training-convergence stability",
        "status":h4,
        "basis":"Episode-level reward trends from history files actually present in the result package."
    })

    return pd.DataFrame(rows)


def sha256_file(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="final_output directory or ZIP")
    ap.add_argument("--out-dir", default="./RL_Final_Report", help="Report output directory")
    args=ap.parse_args()

    results_path=Path(args.results).resolve()
    out=Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as td:
        root=extract_results(results_path, Path(td))

        df, audit_rows=load_canonical(root)

        # Basic structural audit
        counts=df["policy"].value_counts().to_dict()
        unique_scenarios=df[["variability","demand","failure"]].drop_duplicates()
        reps=sorted(df["replication"].dropna().unique().tolist())
        expected_rows=len(POLICY_ORDER)*len(unique_scenarios)*len(reps)

        audit_rows += [
            {"check":"canonical_total_rows","status":"OK" if len(df)==expected_rows else "WARNING",
             "detail":f"{len(df)} rows; expected from observed design = {expected_rows}"},
            {"check":"policies","status":"OK" if set(POLICY_ORDER).issubset(set(df.policy)) else "WARNING",
             "detail":str(counts)},
            {"check":"unique_operating_scenarios","status":"OK" if len(unique_scenarios)==27 else "WARNING",
             "detail":f"{len(unique_scenarios)} unique variability×demand×failure combinations"},
            {"check":"replications","status":"OK","detail":f"{len(reps)} replications: {reps[:5]}{'...' if len(reps)>5 else ''}"},
        ]

        # Warn if all_evaluations.csv is stale/incomplete
        old = root/"all_evaluations.csv"
        if old.exists():
            try:
                odf=pd.read_csv(old)
                audit_rows.append({
                    "check":"all_evaluations.csv",
                    "status":"OK" if len(odf)==len(df) and set(odf.policy.unique())==set(df.policy.unique()) else "WARNING",
                    "detail":f"Existing file has {len(odf)} rows and policies={sorted(map(str,odf.policy.unique()))}; canonical report uses per-policy files."
                })
            except Exception as e:
                audit_rows.append({"check":"all_evaluations.csv","status":"WARNING","detail":str(e)})

        # Tardiness qualification
        tard_zero=("tardiness" in df and np.allclose(df["tardiness"].fillna(0).values,0))
        if tard_zero:
            audit_rows.append({
                "check":"tardiness",
                "status":"QUALIFICATION",
                "detail":"All tardiness values are zero; excluded from discriminating inferential KPI tests for the 6-hour prototype."
            })

        active_metrics=[m for m in METRICS if not (m=="tardiness" and tard_zero)]

        df.to_csv(out/"canonical_evaluation.csv",index=False)
        pd.DataFrame(audit_rows).to_csv(out/"data_audit.csv",index=False)

        s_long=descriptive_summary(df,active_metrics)
        s_long.to_csv(out/"performance_summary_long.csv",index=False)
        wide_summary(s_long).to_csv(out/"performance_summary.csv",index=False)

        imp=improvement_vs_fifo(df,active_metrics)
        imp.to_csv(out/"improvement_vs_fifo.csv",index=False)

        fried=friedman_tests(df,active_metrics)
        fried.to_csv(out/"friedman_policy_tests.csv",index=False)

        paired=paired_comparisons(df,active_metrics)
        paired.to_csv(out/"paired_policy_comparisons.csv",index=False)

        anova=factorial_anova(df,active_metrics,out)
        anova.to_csv(out/"factorial_anova_all_metrics.csv",index=False)

        tukey=tukey_tests(df,active_metrics,out)
        tukey.to_csv(out/"tukey_all_metrics.csv",index=False)

        stab=stability(df,active_metrics)
        stab.to_csv(out/"stability_analysis.csv",index=False)

        rank=policy_ranking(df,active_metrics)
        rank.to_csv(out/"architecture_ranking.csv",index=False)

        train=training_analysis(root,out)
        train.to_csv(out/"training_convergence.csv",index=False)

        hyp=hypothesis_table(df,active_metrics,paired,train)
        hyp.to_csv(out/"hypothesis_verification.csv",index=False)

        plot_metric_boxplots(df,active_metrics,out)
        plot_means_ci(s_long,active_metrics,out)

        # Read config if present
        cfg={}
        cp=root/"training_config.json"
        if cp.exists():
            try:
                cfg=json.loads(cp.read_text(encoding="utf-8"))
            except Exception:
                cfg={}

        # Narrative report
        means=df.groupby("policy")[active_metrics].mean(numeric_only=True)
        best_lines=[]
        for m in active_metrics:
            if METRICS[m]:
                best=means[m].idxmax()
            else:
                best=means[m].idxmin()
            best_lines.append(f"- {m}: {best} ({means.loc[best,m]:.6g})")

        missing_hist=train.loc[train.status!="ok","mode"].tolist()

        report=[]
        report.append("OSAT RL FINAL VALIDATION REPORT — 6-HOUR PROTOTYPE")
        report.append("="*70)
        report.append("")
        report.append("1. DATASET AUDIT")
        report.append(f"Canonical evaluation rows: {len(df)}")
        report.append(f"Policies: {sorted(df.policy.unique().tolist())}")
        report.append(f"Unique operating scenarios: {len(unique_scenarios)}")
        report.append(f"Replications per policy/scenario design: {len(reps)}")
        report.append(f"Expected balanced size from observed design: {expected_rows}")
        report.append("")
        report.append("The canonical dataset is reconstructed from eval_ctde.csv, eval_independent.csv,")
        report.append("eval_flat.csv, eval_value.csv, and eval_heuristics.csv. Existing all_evaluations.csv")
        report.append("is treated as secondary because mixed evaluation runs can overwrite that file.")
        report.append("")
        report.append("2. PROTOTYPE BOUNDARY")
        report.append(f"Configured horizon: {cfg.get('horizon_h','unknown')} hours; dt_min: {cfg.get('dt_min','unknown')}.")
        report.append("Results are interpreted as controlled computational-prototype evidence, not live-factory validation.")
        if tard_zero:
            report.append("Tardiness is all zero and is therefore not used as a discriminating inferential KPI.")
        report.append("Long-horizon seasonal/surge behavior and factory-calibrated due-date effects remain future work.")
        report.append("")
        report.append("3. BEST POLICY BY DESCRIPTIVE MEAN")
        report.extend(best_lines)
        report.append("")
        report.append("4. GLOBAL POLICY TESTS")
        for _,r in fried.iterrows():
            report.append(f"- {r.metric}: Friedman chi2={r.chi2:.6g}, p={r.p_value:.6g}, blocks={int(r.n_blocks)}")
        report.append("")
        report.append("5. TRAINING EVIDENCE")
        if missing_hist:
            report.append("Missing history files for: "+", ".join(missing_hist)+".")
            report.append("Convergence claims are restricted to histories actually supplied.")
        for _,r in train[train.status=="ok"].iterrows():
            report.append(
                f"- {r['mode']}: episodes={int(r['episodes'])}, "
                f"early reward={r['early100_reward_mean']:.4g}, late reward={r['late100_reward_mean']:.4g}, "
                f"slope={r['reward_slope_per_episode']:.4g}, p={r['slope_p_value']:.4g}, "
                f"best={r['best_observed_reward']:.4g} at ep {int(r['best_episode'])}"
            )
        report.append("")
        report.append("6. HYPOTHESIS STATUS")
        for _,r in hyp.iterrows():
            report.append(f"- {r.hypothesis}: {r.status}. {r.basis}")
        report.append("")
        report.append("7. THESIS INTERPRETATION")
        report.append("Use the 1,890-row canonical dataset as the main evaluation evidence when the default")
        report.append("7-policy × 27-scenario × 10-replication design is present. Do not inflate sample size")
        report.append("with repeated copies of identical policy-labelled scenario structures.")
        report.append("The 6-hour horizon should be described as a resource-constrained prototype horizon.")
        report.append("Future work should extend to multi-day/week horizons, factory-calibrated demand and")
        report.append("due dates, MES/equipment logs, shadow-mode validation, and controlled industrial trials.")

        (out/"statistical_analysis_report.txt").write_text("\n".join(report),encoding="utf-8")

        # Manifest
        files=[p for p in out.iterdir() if p.is_file()]
        manifest=pd.DataFrame([{
            "file":p.name,"bytes":p.stat().st_size,"sha256":sha256_file(p)
        } for p in sorted(files)])
        manifest.to_csv(out/"report_manifest_sha256.csv",index=False)

        print("="*70)
        print("REPORT COMPLETE")
        print("Canonical rows:",len(df))
        print("Policy counts:",df.policy.value_counts().to_dict())
        print("Output:",out)
        print("="*70)


if __name__=="__main__":
    main()
