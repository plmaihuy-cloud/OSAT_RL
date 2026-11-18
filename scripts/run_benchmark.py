import os
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
"""Re-run the matched 27x10x7 benchmark with terminal (no-drain) KPI measurement.
Also logs per-decision action frequencies and decision latency."""
import sys, time, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from osat_env import OSATConfig, OSATSchedulingEnv
from policies import Learned

CFG = OSATConfig(os.path.join(REPO, "data"))
NAMES = {"ctde": "H-MARL-CTDE", "independent": "H-MARL-Indep", "flat": "Flat-MARL", "value": "H-MARL-Value"}

def scenarios():
    return CFG.conditions[["variability", "demand", "failure"]].drop_duplicates().reset_index(drop=True)

def run_one(policy, v, d, f, seed, horizon_h=6.0, drain=False, scale=1, learned=None, log=None):
    env = OSATSchedulingEnv(CFG, v, d, f, seed=seed, horizon_h=horizon_h)
    env.drain = drain
    env.terminal_arrival = drain
    if scale != 1:
        pass
    wo, go = env.reset()
    done = False
    lat = []
    while not done:
        if learned is not None:
            t0 = time.perf_counter(); wa, ma = learned.act(wo, go); lat.append(time.perf_counter() - t0)
        else:
            idx = {"FIFO": 0, "SPT": 1, "EDD": 2}[policy]; wa, ma = [idx] * env.n_stages, 0
        if log is not None:
            log["worker"].append(wa); log["manager"].append(ma)
        wo, go, _, done, _ = env.step(wa, ma)
    m = env.metrics()
    m["decision_ms"] = 1000 * float(np.mean(lat)) if lat else np.nan
    return m

if __name__ == "__main__":
    drain = len(sys.argv) > 1 and sys.argv[1] == "drain"
    ck = {"ctde": "best_ctde.pt", "independent": sys.argv[2] if len(sys.argv) > 2 else "best_independent.pt",
          "flat": "best_flat.pt", "value": "best_value.pt"}
    pols = {m: Learned(m, c) for m, c in ck.items()}
    rows, actlog = [], {}
    for idx, s in scenarios().iterrows():
        for rep in range(10):
            seed = 100000 + rep + 1000 * idx
            for h in ["FIFO", "SPT", "EDD"]:
                rows.append({"policy": h, "variability": s.variability, "demand": s.demand, "failure": s.failure,
                             "replication": rep, **run_one(h, s.variability, s.demand, s.failure, seed, drain=drain)})
            for m, L in pols.items():
                lg = actlog.setdefault(m, {"worker": [], "manager": []})
                rows.append({"policy": NAMES[m], "variability": s.variability, "demand": s.demand, "failure": s.failure,
                             "replication": rep, **run_one(m, s.variability, s.demand, s.failure, seed, drain=drain, learned=L, log=lg)})
    out = "rerun_drain.csv" if drain else "rerun_terminal.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    freq = {}
    for m, lg in actlog.items():
        w = np.array(lg["worker"]); mg = np.array(lg["manager"])
        freq[NAMES[m]] = {"worker_share": {a: float((w == i).mean()) for i, a in enumerate(["FIFO", "SPT", "EDD"])},
                          "worker_share_by_stage": [{a: float((w[:, k] == i).mean()) for i, a in enumerate(["FIFO", "SPT", "EDD"])} for k in range(w.shape[1])],
                          "manager_share": {g: float((mg == i).mean()) for i, g in enumerate(["FLOW", "DUE_DATE", "THROUGHPUT"])}}
    json.dump(freq, open(out.replace(".csv", "_actions.json"), "w"), indent=1)
    print("saved", out)
