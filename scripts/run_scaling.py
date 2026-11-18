import os
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
"""Scalability experiments.
size:    machines per stage x k (k=1,2,4,8); arrival rate scales with bottleneck capacity (0.72 load).
horizon: 6, 12, 24 h at k=1.
Learned policies are applied zero-shot (same weights; observation dimension is independent of k)."""
import sys, time, copy
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from osat_env import OSATConfig, OSATSchedulingEnv
from policies import Learned

BASE = OSATConfig(os.path.join(REPO, "data"))
NAMES = {"ctde": "H-MARL-CTDE", "independent": "H-MARL-Indep", "flat": "Flat-MARL", "value": "H-MARL-Value"}
CK = {"ctde": "best_ctde.pt", "independent": "best_independent.pt", "flat": "best_flat.pt", "value": "best_value.pt"}

def scaled_cfg(k):
    c = copy.copy(BASE)
    c.stages = BASE.stages.copy()
    c.stages["num_machines"] = BASE.stages["num_machines"] * k
    cap = (c.stages["num_machines"] / c.stages["base_time_min"]) * 60.0
    c.bottleneck_capacity_h = float(cap.min())
    c.base_arrival_rate_h = 0.72 * c.bottleneck_capacity_h
    return c

def episode(cfg, pol, L, v, d, f, seed, horizon):
    env = OSATSchedulingEnv(cfg, v, d, f, seed=seed, horizon_h=horizon)
    env.drain = False; env.terminal_arrival = False
    wo, go = env.reset(); done = False; lat = []; acts = []
    t0 = time.perf_counter()
    while not done:
        if L is None:
            idx = {"FIFO": 0, "SPT": 1, "EDD": 2}[pol]; wa, ma = [idx] * env.n_stages, 0
        else:
            s = time.perf_counter(); wa, ma = L.act(wo, go); lat.append(time.perf_counter() - s)
            acts += wa
        wo, go, _, done, _ = env.step(wa, ma)
    wall = time.perf_counter() - t0
    m = env.metrics()
    m.update(wall_s=wall, decision_ms=1000 * np.mean(lat) if lat else np.nan,
             spt_share=(np.array(acts) == 1).mean() if acts else np.nan,
             n_machines=sum(len(s) for s in env.machines))
    return m

if __name__ == "__main__":
    exp = sys.argv[1]
    pols = {NAMES[m]: Learned(m, c) for m, c in CK.items()}
    pols.update({"FIFO": None, "SPT": None, "EDD": None})
    rows = []
    grid = [(v, "Steady", f) for v in ["Low", "Medium", "High"] for f in ["Low", "Medium", "High"]]
    if exp == "size":
        settings = [(k, 6.0) for k in [1, 2, 4, 8]]; reps = 5
    else:
        settings = [(1, h) for h in [6.0, 12.0, 24.0]]; reps = 10
    for k, H in settings:
        cfg = scaled_cfg(k)
        for gi, (v, d, f) in enumerate(grid):
            for rep in range(reps):
                seed = 200000 + 1000 * gi + rep
                for name, L in pols.items():
                    rows.append({"exp": exp, "k": k, "horizon_h": H, "policy": name, "variability": v,
                                 "demand": d, "failure": f, "replication": rep,
                                 **episode(cfg, name, L, v, d, f, seed, H)})
        print(exp, k, H, "done", flush=True)
    pd.DataFrame(rows).to_csv(f"scaling_{exp}.csv", index=False)
