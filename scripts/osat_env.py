
import argparse
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import pandas as pd

# ============================================================================
# DATA STRUCTURES
# ============================================================================

@dataclass
class Job:
    job_id: int
    arrival_min: float
    due_min: float
    product_type: str
    size_factor: float
    stage_ready_min: float
    completion_min: Optional[float] = None

@dataclass
class Machine:
    state: str = "idle"              # idle, busy, down
    remaining_min: float = 0.0
    repair_remaining_min: float = 0.0
    job: Optional[Job] = None
    busy_min: float = 0.0
    down_min: float = 0.0
    idle_min: float = 0.0

# ============================================================================
# CSV PARSING & CONFIG
# ============================================================================

def _read_demand_patterns(path: Path) -> Dict[str, Dict[str, float]]:
    rows = {}
    with open(path, "r", encoding="utf-8-sig") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    for line in lines[1:]:
        parts = [p.strip() for p in line.split(",")]
        name, typ, desc = parts[:3]
        vals = [float(x) for x in parts[3:] if x != ""]
        if name == "Steady":
            rows[name] = {"type": typ, "base": vals[0] if vals else 1.0}
        elif name == "Seasonal":
            rows[name] = {"type": typ, "amplitude": vals[0] if vals else 0.3,
                          "period_h": vals[1] if len(vals) > 1 else 168.0}
        elif name == "Surge":
            rows[name] = {"type": typ, "factor": vals[0] if vals else 1.5,
                          "start_h": vals[1] if len(vals) > 1 else 72.0,
                          "end_h": vals[2] if len(vals) > 2 else 120.0}
    return rows

class OSATConfig:
    def __init__(self, csv_dir: str | Path):
        self.csv_dir = Path(csv_dir)
        self.stages = pd.read_csv(self.csv_dir / "stage_config_base.csv")
        self.var = pd.read_csv(self.csv_dir / "variability_parameters.csv").set_index("variability")
        self.fail = pd.read_csv(self.csv_dir / "failure_parameters.csv").set_index("failure")
        self.global_params = pd.read_csv(self.csv_dir / "global_params.csv").set_index("param")["value"].to_dict()
        self.product_mix = pd.read_csv(self.csv_dir / "product_mix.csv")
        self.demand = _read_demand_patterns(self.csv_dir / "demand_patterns.csv")
        self.conditions = pd.read_csv(self.csv_dir / "experiment_conditions.csv")
        self.planned_lead_h = float(self.global_params.get("planned_lead_time_hours", 168.0))
        self.default_horizon_h = float(self.global_params.get("simulation_duration_hours", 168.0))
        capacities_h = (self.stages["num_machines"] / self.stages["base_time_min"]) * 60.0
        self.bottleneck_capacity_h = float(capacities_h.min())
        self.base_arrival_rate_h = 0.72 * self.bottleneck_capacity_h
        probs = self.product_mix["probability"].to_numpy(float)
        probs = probs / probs.sum()
        self.product_types = self.product_mix["product_type"].astype(str).to_list()
        self.product_probs = probs

# ============================================================================
# OSAT ENVIRONMENT (FULL FIDELITY WITH DT=5)
# ============================================================================

class OSATSchedulingEnv:
    ACTION_NAMES = ["FIFO", "SPT", "EDD"]
    GOAL_NAMES = ["FLOW", "DUE_DATE", "THROUGHPUT"]

    def __init__(self, config: OSATConfig, variability="Medium", demand="Steady",
                 failure="Medium", seed=42, horizon_h=24.0, dt_min=5.0,
                 manager_interval=6, idle_kw=2.8, process_kw=4.5):
        self.cfg = config
        self.variability = variability
        self.demand_name = demand
        self.failure = failure
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        random.seed(self.seed)
        self.horizon_min = float(horizon_h) * 60.0
        self.dt = float(dt_min)  # DEFAULT = 5.0
        self.manager_interval = int(manager_interval)
        self.idle_kw = float(idle_kw)
        self.process_kw = float(process_kw)
        self.n_stages = len(self.cfg.stages)
        self.local_obs_dim = 8 + self.n_stages
        self.manager_goal_dim = len(self.GOAL_NAMES)
        self.worker_obs_dim = self.local_obs_dim + self.manager_goal_dim
        self.global_obs_dim = self.local_obs_dim * self.n_stages + 5
        self._drained = False
        self.reset()

    def reset(self):
        self.t = 0.0
        self.step_count = 0
        self.next_job_id = 0
        self.queues: List[List[Job]] = [[] for _ in range(self.n_stages)]
        self.machines: List[List[Machine]] = []
        for _, s in self.cfg.stages.iterrows():
            self.machines.append([Machine() for _ in range(int(s.num_machines))])
        self.completed: List[Job] = []
        self.total_energy_kwh = 0.0
        self.total_arrivals = 0
        self.manager_goal = 0
        self._drained = False
        self._arrive_jobs(initial=True)
        return self.worker_observations(), self.global_observation()

    def _demand_multiplier(self, t_min: float) -> float:
        spec = self.cfg.demand.get(self.demand_name, {"type": "constant", "base": 1.0})
        h = t_min / 60.0
        if spec["type"] == "constant":
            return float(spec.get("base", 1.0))
        if spec["type"] == "sinusoidal":
            amp = float(spec.get("amplitude", 0.3))
            period = float(spec.get("period_h", 168.0))
            return max(0.05, 1.0 + amp * math.sin(2.0 * math.pi * h / period))
        if spec["type"] == "step":
            factor = float(spec.get("factor", 1.5))
            start = float(spec.get("start_h", 72.0))
            end = float(spec.get("end_h", 120.0))
            return factor if start <= h < end else 1.0
        return 1.0

    def _arrive_jobs(self, initial=False):
        mult = self._demand_multiplier(self.t)
        var_arr = float(self.cfg.var.loc[self.variability, "arrival_rate_multiplier"])
        lam = self.cfg.base_arrival_rate_h * mult * var_arr * (self.dt / 60.0)
        if initial:
            lam *= 0.5
        n = int(self.rng.poisson(max(lam, 0.0)))
        for _ in range(n):
            p = str(self.rng.choice(self.cfg.product_types, p=self.cfg.product_probs))
            size = float(np.clip(self.rng.lognormal(mean=-0.5*0.15**2, sigma=0.15), 0.65, 1.55))
            due = self.t + self.cfg.planned_lead_h * 60.0
            job = Job(self.next_job_id, self.t, due, p, size, self.t)
            self.next_job_id += 1
            self.queues[0].append(job)
            self.total_arrivals += 1

    def _draw_processing_min(self, stage_idx: int, job: Job) -> float:
        s = self.cfg.stages.iloc[stage_idx]
        mean = float(s.base_time_min) * job.size_factor
        cv = float(s.cv) * float(self.cfg.var.loc[self.variability, "cv_multiplier"])
        cv = max(1e-4, cv)
        sigma2 = math.log(1.0 + cv*cv)
        sigma = math.sqrt(sigma2)
        mu = math.log(max(mean, 1e-6)) - 0.5 * sigma2
        return float(max(0.05, self.rng.lognormal(mu, sigma)))

    def _failure_probability(self, stage_idx: int) -> float:
        s = self.cfg.stages.iloc[stage_idx]
        mtbf_h = float(s.mtbf_hours) * float(self.cfg.fail.loc[self.failure, "mtbf_multiplier"])
        return 1.0 - math.exp(-self.dt / max(mtbf_h*60.0, 1.0))

    def _draw_repair_min(self, stage_idx: int) -> float:
        s = self.cfg.stages.iloc[stage_idx]
        mean = max(float(s.mttr_hours)*60.0, self.dt)
        return float(max(self.dt, self.rng.exponential(mean)))

    def _job_key(self, stage_idx: int, job: Job, action: int):
        if action == 0:
            return (job.stage_ready_min, job.job_id)
        if action == 1:
            base = float(self.cfg.stages.iloc[stage_idx].base_time_min)
            return (base * job.size_factor, job.stage_ready_min)
        return (job.due_min, job.stage_ready_min)

    def _dispatch(self, stage_idx: int, action: int):
        q = self.queues[stage_idx]
        if not q:
            return
        for m in self.machines[stage_idx]:
            if m.state == "idle" and q:
                j = min(q, key=lambda x: self._job_key(stage_idx, x, int(action)))
                q.remove(j)
                m.job = j
                m.remaining_min = self._draw_processing_min(stage_idx, j)
                m.state = "busy"

    def _advance_machines(self):
        completed_now = 0
        for si in range(self.n_stages):
            p_fail = self._failure_probability(si)
            for m in self.machines[si]:
                if m.state == "down":
                    m.down_min += self.dt
                    m.repair_remaining_min -= self.dt
                    if m.repair_remaining_min <= 0:
                        m.state = "busy" if m.job is not None else "idle"
                    self.total_energy_kwh += self.idle_kw * self.dt / 60.0
                    continue
                if m.state == "busy":
                    m.busy_min += self.dt
                    self.total_energy_kwh += self.process_kw * self.dt / 60.0
                    if self.rng.random() < p_fail:
                        m.state = "down"
                        m.repair_remaining_min = self._draw_repair_min(si)
                        continue
                    m.remaining_min -= self.dt
                    if m.remaining_min <= 0 and m.job is not None:
                        j = m.job
                        m.job = None
                        m.remaining_min = 0.0
                        m.state = "idle"
                        if si == self.n_stages - 1:
                            j.completion_min = self.t
                            self.completed.append(j)
                            completed_now += 1
                        else:
                            j.stage_ready_min = self.t
                            self.queues[si+1].append(j)
                else:
                    m.idle_min += self.dt
                    self.total_energy_kwh += self.idle_kw * self.dt / 60.0
        return completed_now

    def _dispatch_all(self, worker_actions):
        for si, a in enumerate(worker_actions):
            self._dispatch(si, int(a))

    def _local_obs(self, si: int) -> np.ndarray:
        q = self.queues[si]
        ms = self.machines[si]
        n = max(len(ms), 1)
        idle = sum(m.state == "idle" for m in ms) / n
        busy = sum(m.state == "busy" for m in ms) / n
        down = sum(m.state == "down" for m in ms) / n
        qlen = len(q)
        sample_q = q if len(q) <= 200 else (q[:100] + q[-100:])
        waits = [(self.t - j.stage_ready_min) / 60.0 for j in sample_q]
        slacks = [(j.due_min - self.t) / 60.0 for j in sample_q]
        sizes = [j.size_factor for j in sample_q]
        arr = np.array([
            min(qlen / 50.0, 3.0),
            idle, busy, down,
            min((np.mean(waits) if waits else 0.0) / 24.0, 3.0),
            np.clip((min(slacks) if slacks else self.cfg.planned_lead_h) / max(self.cfg.planned_lead_h, 1.0), -2.0, 2.0),
            min((np.mean(sizes) if sizes else 1.0), 2.0),
            min(sum(len(x) for x in self.queues) / 150.0, 3.0)
        ], dtype=np.float32)
        stage_oh = np.zeros(self.n_stages, dtype=np.float32)
        stage_oh[si] = 1.0
        return np.concatenate([arr, stage_oh])

    def worker_observations(self) -> List[np.ndarray]:
        goal = np.zeros(self.manager_goal_dim, dtype=np.float32)
        goal[self.manager_goal] = 1.0
        return [np.concatenate([self._local_obs(i), goal]) for i in range(self.n_stages)]

    def global_observation(self) -> np.ndarray:
        locals_ = [self._local_obs(i) for i in range(self.n_stages)]
        scenario = np.array([
            self.t / max(self.horizon_min, 1.0),
            self._demand_multiplier(self.t),
            float(self.cfg.var.loc[self.variability, "cv_multiplier"]),
            float(self.cfg.fail.loc[self.failure, "mtbf_multiplier"]),
            len(self.completed) / max(self.total_arrivals, 1)
        ], dtype=np.float32)
        return np.concatenate(locals_ + [scenario])

    def _reward(self, completed_now: int, step_energy_kwh: float) -> float:
        wip = sum(len(q) for q in self.queues) + sum(m.job is not None for stage in self.machines for m in stage)
        if self.t < self.cfg.planned_lead_h * 60.0:
            overdue = 0
        else:
            overdue = sum(sum(self.t > j.due_min for j in q) for q in self.queues)
        if self.manager_goal == 0:
            return 1.8 * completed_now - 0.006 * wip - 0.010 * overdue - 0.0015 * step_energy_kwh
        if self.manager_goal == 1:
            return 1.5 * completed_now - 0.004 * wip - 0.025 * overdue - 0.0010 * step_energy_kwh
        return 2.0 * completed_now - 0.004 * wip - 0.008 * overdue - 0.0012 * step_energy_kwh

    def step(self, worker_actions: List[int], manager_action: Optional[int] = None):
        if manager_action is not None and (self.step_count % self.manager_interval == 0):
            self.manager_goal = int(manager_action)
        self._dispatch_all(worker_actions)
        energy_before = self.total_energy_kwh
        completed_now = self._advance_machines()
        step_energy = self.total_energy_kwh - energy_before
        self.t += self.dt
        self.step_count += 1
        done = self.t >= self.horizon_min
        if (not done) or getattr(self, 'terminal_arrival', False):
            self._arrive_jobs()
        reward = self._reward(completed_now, step_energy)
        return self.worker_observations(), self.global_observation(), reward, done, {}

    def metrics(self) -> Dict[str, float]:
        # Drain logic: after horizon, continue without arrivals to complete remaining jobs
        if (not self._drained) and getattr(self,'drain',False):
            self._drained = True
            orig_t = self.t
            max_drain_steps = 5000
            for _ in range(max_drain_steps):
                if all(len(q)==0 for q in self.queues) and all(m.job is None for stage in self.machines for m in stage):
                    break
                wa = [0] * self.n_stages
                self._dispatch_all(wa)
                self._advance_machines()
                self.t += self.dt
            self.t = orig_t

        horizon_h = self.horizon_min / 60.0
        completed = len(self.completed)
        throughput = completed / max(horizon_h, 1e-9)
        flow = [(j.completion_min - j.arrival_min) / 60.0 for j in self.completed if j.completion_min is not None]
        tard = [max(0.0, (j.completion_min - j.due_min) / 60.0) for j in self.completed if j.completion_min is not None]
        flow_time = float(np.mean(flow)) if flow else float("nan")
        tardiness = float(np.mean(tard)) if tard else float("nan")
        energy_per = self.total_energy_kwh / max(completed, 1)
        machine_time = 0.0
        busy_time = 0.0
        down_time = 0.0
        for stage in self.machines:
            for m in stage:
                machine_time += self.horizon_min
                busy_time += m.busy_min
                down_time += m.down_min
        availability = 1.0 - down_time / max(machine_time, 1e-9)
        utilization = busy_time / max(machine_time, 1e-9)
        completion_ratio = completed / max(self.total_arrivals, 1)
        oee_proxy = 100.0 * max(0.0, min(1.0, availability * min(1.0, utilization/0.85) * completion_ratio))
        if self.completed:
            makespan = (max(j.completion_min for j in self.completed if j.completion_min is not None) - min(j.arrival_min for j in self.completed)) / 60.0
        else:
            makespan = float("nan")
        return {
            "throughput": throughput,
            "makespan": makespan,
            "flow_time": flow_time,
            "energy_efficiency": energy_per,
            "tardiness": tardiness,
            "oee": oee_proxy,
            "completed": completed,
            "arrivals": self.total_arrivals,
        }

# ============================================================================
# PPO AGENTS
# ============================================================================
