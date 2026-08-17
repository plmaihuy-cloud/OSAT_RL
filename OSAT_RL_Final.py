#!/usr/bin/env python3
"""
OSAT_RL_Final.py

Final training and evaluation script for OSAT RL thesis.
dt_min = 5 (full fidelity), ready for 1000 episodes.

USAGE:
    python OSAT_RL_Final.py --csv-dir ./data --out-dir ./final_output --episodes 1000 --horizon-h 6

FEATURES:
- 4 MARL architectures: CTDE, Independent, Flat, Value Decomp
- Full PPO training with GAE
- Evaluation on 27 unique physical scenarios × 10 replications = 270 rows per learned architecture
- Heuristic baselines evaluated once: 27 scenarios × 10 reps × 3 heuristics = 810 rows
- Combined final evaluation = 7 policies × 27 scenarios × 10 reps = 1890 rows
- Checkpoint saving every 100 episodes
- Best model saving
"""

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
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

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
        self._arrive_jobs()
        reward = self._reward(completed_now, step_energy)
        done = self.t >= self.horizon_min
        return self.worker_observations(), self.global_observation(), reward, done, {}

    def metrics(self) -> Dict[str, float]:
        # Drain logic: after horizon, continue without arrivals to complete remaining jobs
        if not self._drained:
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

class MLP(nn.Module):
    def __init__(self, inp: int, out: int, hidden: Tuple[int, ...] = (128, 128)):
        super().__init__()
        layers = []
        d = inp
        for h in hidden:
            layers += [nn.Linear(d, h), nn.Tanh()]
            d = h
        layers.append(nn.Linear(d, out))
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return self.net(x)

class BaseAgent:
    def __init__(self, env, lr=1e-4, gamma=0.995, gae_lambda=0.98, clip=0.15, device="cpu"):
        self.device = torch.device(device)
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip = clip
        self.lr = lr
        self.env = env
        self.n_stages = env.n_stages
        self.worker_obs_dim = env.worker_obs_dim
        self.global_obs_dim = env.global_obs_dim
        self.worker_action_dim = len(env.ACTION_NAMES)
        self.manager_action_dim = len(env.GOAL_NAMES)
        self.opt = None

    def act(self, worker_obs, global_obs, deterministic=False):
        raise NotImplementedError

    def update(self, traj, epochs=10, minibatch=128):
        raise NotImplementedError

    def save(self, path, extra=None):
        raise NotImplementedError

    def load(self, path):
        raise NotImplementedError

# ---------- CTDE ----------
class CTDEAgent(BaseAgent):
    def __init__(self, env, lr=1e-4, gamma=0.995, gae_lambda=0.98, clip=0.15, device="cpu"):
        super().__init__(env, lr, gamma, gae_lambda, clip, device)
        self.worker_actor = MLP(self.worker_obs_dim, self.worker_action_dim).to(self.device)
        self.manager_actor = MLP(self.global_obs_dim, self.manager_action_dim).to(self.device)
        self.critic = MLP(self.global_obs_dim, 1).to(self.device)
        self.opt = optim.Adam(
            list(self.worker_actor.parameters()) +
            list(self.manager_actor.parameters()) +
            list(self.critic.parameters()), lr=lr
        )

    @torch.no_grad()
    def act(self, worker_obs, global_obs, deterministic=False):
        go = torch.tensor(global_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        md = Categorical(logits=self.manager_actor(go))
        ma = torch.argmax(md.logits, dim=-1) if deterministic else md.sample()
        joint_logp = md.log_prob(ma)
        worker_actions = []
        for o in worker_obs:
            ot = torch.tensor(o, dtype=torch.float32, device=self.device).unsqueeze(0)
            d = Categorical(logits=self.worker_actor(ot))
            a = torch.argmax(d.logits, dim=-1) if deterministic else d.sample()
            joint_logp += d.log_prob(a)
            worker_actions.append(int(a.item()))
        value = self.critic(go).squeeze(-1)
        return worker_actions, int(ma.item()), float(joint_logp.item()), float(value.item())

    def _joint_logprob_entropy(self, wo_batch, go_batch, wa_batch, ma_batch):
        md = Categorical(logits=self.manager_actor(go_batch))
        logp = md.log_prob(ma_batch)
        entropy = md.entropy()
        B, S, D = wo_batch.shape
        flat = wo_batch.reshape(B*S, D)
        wd = Categorical(logits=self.worker_actor(flat))
        wa = wa_batch.reshape(B*S)
        wlog = wd.log_prob(wa).reshape(B, S).sum(dim=1)
        went = wd.entropy().reshape(B, S).sum(dim=1)
        return logp + wlog, entropy + went

    def update(self, traj, epochs=10, minibatch=128):
        rewards = np.asarray(traj["reward"], dtype=np.float32)
        values = np.asarray(traj["value"], dtype=np.float32)
        dones = np.asarray(traj["done"], dtype=np.float32)
        next_values = np.r_[values[1:], 0.0].astype(np.float32)
        adv = np.zeros_like(rewards)
        gae = 0.0
        for t in reversed(range(len(rewards))):
            nonterminal = 1.0 - dones[t]
            delta = rewards[t] + self.gamma * next_values[t] * nonterminal - values[t]
            gae = delta + self.gamma * self.gae_lambda * nonterminal * gae
            adv[t] = gae
        returns = adv + values
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        wo = torch.tensor(np.asarray(traj["worker_obs"]), dtype=torch.float32, device=self.device)
        go = torch.tensor(np.asarray(traj["global_obs"]), dtype=torch.float32, device=self.device)
        wa = torch.tensor(np.asarray(traj["worker_actions"]), dtype=torch.long, device=self.device)
        ma = torch.tensor(np.asarray(traj["manager_action"]), dtype=torch.long, device=self.device)
        oldlp = torch.tensor(np.asarray(traj["logp"]), dtype=torch.float32, device=self.device)
        advt = torch.tensor(adv, dtype=torch.float32, device=self.device)
        rett = torch.tensor(returns, dtype=torch.float32, device=self.device)

        N = len(rewards)
        idx = np.arange(N)
        last = {}
        for _ in range(epochs):
            np.random.shuffle(idx)
            for st in range(0, N, minibatch):
                b = idx[st:st+minibatch]
                newlp, ent = self._joint_logprob_entropy(wo[b], go[b], wa[b], ma[b])
                ratio = torch.exp(newlp - oldlp[b])
                s1 = ratio * advt[b]
                s2 = torch.clamp(ratio, 1-self.clip, 1+self.clip) * advt[b]
                policy_loss = -torch.min(s1, s2).mean()
                value = self.critic(go[b]).squeeze(-1)
                value_loss = 0.5 * ((value - rett[b])**2).mean()
                entropy_bonus = ent.mean()
                loss = policy_loss + 0.5 * value_loss - 0.002 * entropy_bonus
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    list(self.worker_actor.parameters()) +
                    list(self.manager_actor.parameters()) +
                    list(self.critic.parameters()), 1.0
                )
                self.opt.step()
                last = {"policy_loss": float(policy_loss.item()),
                        "value_loss": float(value_loss.item()),
                        "entropy": float(entropy_bonus.item())}
        return last

    def save(self, path, extra=None):
        torch.save({
            "worker_actor": self.worker_actor.state_dict(),
            "manager_actor": self.manager_actor.state_dict(),
            "critic": self.critic.state_dict(),
            "extra": extra or {}
        }, path)

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.worker_actor.load_state_dict(ckpt["worker_actor"])
        self.manager_actor.load_state_dict(ckpt["manager_actor"])
        self.critic.load_state_dict(ckpt["critic"])
        return ckpt.get("extra", {})

# ---------- Independent ----------
class IndependentAgent(BaseAgent):
    def __init__(self, env, lr=1e-4, gamma=0.995, gae_lambda=0.98, clip=0.15, device="cpu"):
        super().__init__(env, lr, gamma, gae_lambda, clip, device)
        self.worker_actors = [MLP(self.worker_obs_dim, self.worker_action_dim).to(self.device) for _ in range(self.n_stages)]
        self.manager_actor = MLP(self.global_obs_dim, self.manager_action_dim).to(self.device)
        self.worker_critics = [MLP(self.worker_obs_dim, 1).to(self.device) for _ in range(self.n_stages)]
        self.manager_critic = MLP(self.global_obs_dim, 1).to(self.device)
        all_params = []
        for a in self.worker_actors: all_params += list(a.parameters())
        all_params += list(self.manager_actor.parameters())
        for c in self.worker_critics: all_params += list(c.parameters())
        all_params += list(self.manager_critic.parameters())
        self.opt = optim.Adam(all_params, lr=lr)

    @torch.no_grad()
    def act(self, worker_obs, global_obs, deterministic=False):
        go = torch.tensor(global_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        md = Categorical(logits=self.manager_actor(go))
        ma = torch.argmax(md.logits, dim=-1) if deterministic else md.sample()
        joint_logp = md.log_prob(ma)
        worker_actions = []
        for i, o in enumerate(worker_obs):
            ot = torch.tensor(o, dtype=torch.float32, device=self.device).unsqueeze(0)
            d = Categorical(logits=self.worker_actors[i](ot))
            a = torch.argmax(d.logits, dim=-1) if deterministic else d.sample()
            joint_logp += d.log_prob(a)
            worker_actions.append(int(a.item()))
        value = 0.0
        for i, o in enumerate(worker_obs):
            ot = torch.tensor(o, dtype=torch.float32, device=self.device).unsqueeze(0)
            value += self.worker_critics[i](ot).squeeze(-1).item()
        value += self.manager_critic(go).squeeze(-1).item()
        return worker_actions, int(ma.item()), float(joint_logp.item()), float(value)

    def update(self, traj, epochs=10, minibatch=128):
        """PPO update for separate manager/worker actors using the stored JOINT log-probability.

        The previous implementation compared each component log-probability against the
        old joint log-probability, which makes the PPO ratio inconsistent. This version
        reconstructs the new joint log-probability (manager + all workers), matching what
        act() stored in traj["logp"]. Separate critics are retained and summed to form the
        joint value estimate. Real policy/value/entropy diagnostics are returned.
        """
        rewards = np.asarray(traj["reward"], dtype=np.float32)
        values = np.asarray(traj["value"], dtype=np.float32)
        dones = np.asarray(traj["done"], dtype=np.float32)
        next_values = np.r_[values[1:], 0.0]
        adv = np.zeros_like(rewards)
        gae = 0.0
        for t in reversed(range(len(rewards))):
            nonterminal = 1.0 - dones[t]
            delta = rewards[t] + self.gamma * next_values[t] * nonterminal - values[t]
            gae = delta + self.gamma * self.gae_lambda * nonterminal * gae
            adv[t] = gae
        returns = adv + values
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        wo = torch.tensor(np.asarray(traj["worker_obs"]), dtype=torch.float32, device=self.device)
        go = torch.tensor(np.asarray(traj["global_obs"]), dtype=torch.float32, device=self.device)
        wa = torch.tensor(np.asarray(traj["worker_actions"]), dtype=torch.long, device=self.device)
        ma = torch.tensor(np.asarray(traj["manager_action"]), dtype=torch.long, device=self.device)
        oldlp = torch.tensor(np.asarray(traj["logp"]), dtype=torch.float32, device=self.device)
        advt = torch.tensor(adv, dtype=torch.float32, device=self.device)
        rett = torch.tensor(returns, dtype=torch.float32, device=self.device)

        N = len(rewards)
        idx = np.arange(N)
        last = {}
        for _ in range(epochs):
            np.random.shuffle(idx)
            for st in range(0, N, minibatch):
                b = idx[st:st+minibatch]

                # Rebuild the same JOINT policy log-probability used by act().
                md = Categorical(logits=self.manager_actor(go[b]))
                newlp = md.log_prob(ma[b])
                entropy = md.entropy()

                for i in range(self.n_stages):
                    wd = Categorical(logits=self.worker_actors[i](wo[b, i, :]))
                    newlp = newlp + wd.log_prob(wa[b, i])
                    entropy = entropy + wd.entropy()

                ratio = torch.exp(newlp - oldlp[b])
                s1 = ratio * advt[b]
                s2 = torch.clamp(ratio, 1-self.clip, 1+self.clip) * advt[b]
                policy_loss = -torch.min(s1, s2).mean()

                # Sum the separate critics to match the value returned by act().
                value_total = self.manager_critic(go[b]).squeeze(-1)
                for i in range(self.n_stages):
                    value_total = value_total + self.worker_critics[i](wo[b, i, :]).squeeze(-1)
                value_loss = 0.5 * ((value_total - rett[b])**2).mean()

                entropy_bonus = entropy.mean()
                loss = policy_loss + 0.5 * value_loss - 0.002 * entropy_bonus

                self.opt.zero_grad()
                loss.backward()
                all_params = []
                for a in self.worker_actors:
                    all_params += list(a.parameters())
                all_params += list(self.manager_actor.parameters())
                for c in self.worker_critics:
                    all_params += list(c.parameters())
                all_params += list(self.manager_critic.parameters())
                nn.utils.clip_grad_norm_(all_params, 1.0)
                self.opt.step()

                last = {
                    "policy_loss": float(policy_loss.item()),
                    "value_loss": float(value_loss.item()),
                    "entropy": float(entropy_bonus.item()),
                }
        return last

    def save(self, path, extra=None):
        torch.save({
            "worker_actors": [a.state_dict() for a in self.worker_actors],
            "manager_actor": self.manager_actor.state_dict(),
            "worker_critics": [c.state_dict() for c in self.worker_critics],
            "manager_critic": self.manager_critic.state_dict(),
            "extra": extra or {}
        }, path)

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device)
        for i, a in enumerate(self.worker_actors): a.load_state_dict(ckpt["worker_actors"][i])
        self.manager_actor.load_state_dict(ckpt["manager_actor"])
        for i, c in enumerate(self.worker_critics): c.load_state_dict(ckpt["worker_critics"][i])
        self.manager_critic.load_state_dict(ckpt["manager_critic"])
        return ckpt.get("extra", {})

# ---------- Flat ----------
class FlatAgent(BaseAgent):
    def __init__(self, env, lr=1e-4, gamma=0.995, gae_lambda=0.98, clip=0.15, device="cpu"):
        super().__init__(env, lr, gamma, gae_lambda, clip, device)
        self.total_action_dim = self.n_stages + 1
        self.actor = MLP(self.global_obs_dim, self.total_action_dim * 3).to(self.device)
        self.critic = MLP(self.global_obs_dim, 1).to(self.device)
        self.opt = optim.Adam(list(self.actor.parameters()) + list(self.critic.parameters()), lr=lr)

    @torch.no_grad()
    def act(self, worker_obs, global_obs, deterministic=False):
        go = torch.tensor(global_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        logits = self.actor(go).reshape(-1, self.total_action_dim, 3)
        actions = []
        joint_logp = 0.0
        for i in range(self.total_action_dim):
            d = Categorical(logits=logits[0, i, :])
            a = torch.argmax(d.logits) if deterministic else d.sample()
            actions.append(int(a.item()))
            joint_logp += d.log_prob(a)
        worker_actions = actions[:self.n_stages]
        manager_action = actions[-1]
        value = self.critic(go).squeeze(-1)
        return worker_actions, manager_action, float(joint_logp.item()), float(value.item())

    def update(self, traj, epochs=10, minibatch=128):
        rewards = np.asarray(traj["reward"], dtype=np.float32)
        values = np.asarray(traj["value"], dtype=np.float32)
        dones = np.asarray(traj["done"], dtype=np.float32)
        next_values = np.r_[values[1:], 0.0]
        adv = np.zeros_like(rewards); gae=0.0
        for t in reversed(range(len(rewards))):
            nonterminal = 1.0 - dones[t]
            delta = rewards[t] + self.gamma * next_values[t] * nonterminal - values[t]
            gae = delta + self.gamma * self.gae_lambda * nonterminal * gae
            adv[t] = gae
        returns = adv + values
        adv = (adv - adv.mean()) / (adv.std()+1e-8)

        go = torch.tensor(np.asarray(traj["global_obs"]), dtype=torch.float32, device=self.device)
        wa_all = torch.tensor(np.asarray(traj["worker_actions"]), dtype=torch.long, device=self.device)
        ma_all = torch.tensor(np.asarray(traj["manager_action"]), dtype=torch.long, device=self.device)
        actions_flat = torch.cat([wa_all, ma_all.unsqueeze(1)], dim=1)
        oldlp = torch.tensor(np.asarray(traj["logp"]), dtype=torch.float32, device=self.device)
        advt = torch.tensor(adv, dtype=torch.float32, device=self.device)
        rett = torch.tensor(returns, dtype=torch.float32, device=self.device)

        N = len(rewards); idx = np.arange(N); last={}
        for _ in range(epochs):
            np.random.shuffle(idx)
            for st in range(0,N,minibatch):
                b = idx[st:st+minibatch]
                logits = self.actor(go[b]).reshape(-1, self.total_action_dim, 3)
                newlp = 0.0
                for i in range(self.total_action_dim):
                    d = Categorical(logits=logits[:, i, :])
                    newlp += d.log_prob(actions_flat[b, i])
                ratio = torch.exp(newlp - oldlp[b])
                s1 = ratio * advt[b]
                s2 = torch.clamp(ratio, 1-self.clip, 1+self.clip) * advt[b]
                policy_loss = -torch.min(s1, s2).mean()
                value = self.critic(go[b]).squeeze(-1)
                value_loss = 0.5 * ((value - rett[b])**2).mean()
                entropy_bonus = 0.0
                for i in range(self.total_action_dim):
                    d = Categorical(logits=logits[:, i, :])
                    entropy_bonus += d.entropy().mean()
                loss = policy_loss + 0.5*value_loss - 0.002*entropy_bonus
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(list(self.actor.parameters()) + list(self.critic.parameters()), 1.0)
                self.opt.step()
                last = {"policy_loss": float(policy_loss.item()),
                        "value_loss": float(value_loss.item()),
                        "entropy": float(entropy_bonus.item())}
        return last

    def save(self, path, extra=None):
        torch.save({
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "extra": extra or {}
        }, path)

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        return ckpt.get("extra", {})

# ---------- Value Decomp ----------
class ValueDecompAgent(BaseAgent):
    def __init__(self, env, lr=1e-4, gamma=0.995, gae_lambda=0.98, clip=0.15, device="cpu"):
        super().__init__(env, lr, gamma, gae_lambda, clip, device)
        self.worker_actors = [MLP(self.worker_obs_dim, self.worker_action_dim).to(self.device) for _ in range(self.n_stages)]
        self.manager_actor = MLP(self.global_obs_dim, self.manager_action_dim).to(self.device)
        self.worker_qs = [MLP(self.worker_obs_dim, self.worker_action_dim).to(self.device) for _ in range(self.n_stages)]
        self.manager_q = MLP(self.global_obs_dim, self.manager_action_dim).to(self.device)
        all_params = []
        for a in self.worker_actors: all_params += list(a.parameters())
        all_params += list(self.manager_actor.parameters())
        for q in self.worker_qs: all_params += list(q.parameters())
        all_params += list(self.manager_q.parameters())
        self.opt = optim.Adam(all_params, lr=lr)

    @torch.no_grad()
    def act(self, worker_obs, global_obs, deterministic=False):
        worker_actions = []
        joint_logp = 0.0
        for i, o in enumerate(worker_obs):
            ot = torch.tensor(o, dtype=torch.float32, device=self.device).unsqueeze(0)
            qvals = self.worker_actors[i](ot)
            probs = torch.softmax(qvals, dim=-1)
            if deterministic:
                a = torch.argmax(probs, dim=-1)
            else:
                a = torch.multinomial(probs, 1).squeeze(-1)
            logp = torch.log(probs[0, a.item()] + 1e-8)
            joint_logp += logp
            worker_actions.append(int(a.item()))
        go = torch.tensor(global_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        qm = self.manager_actor(go)
        probs_m = torch.softmax(qm, dim=-1)
        if deterministic:
            ma = torch.argmax(probs_m, dim=-1)
        else:
            ma = torch.multinomial(probs_m, 1).squeeze(-1)
        logp_m = torch.log(probs_m[0, ma.item()] + 1e-8)
        joint_logp += logp_m
        # Value = sum of max Qs
        value = 0.0
        for i, o in enumerate(worker_obs):
            ot = torch.tensor(o, dtype=torch.float32, device=self.device).unsqueeze(0)
            qvals = self.worker_qs[i](ot)
            value += qvals.max().item()
        qm_val = self.manager_q(go)
        value += qm_val.max().item()
        return worker_actions, int(ma.item()), float(joint_logp.item()), float(value)

    def update(self, traj, epochs=10, minibatch=128):
        rewards = np.asarray(traj["reward"], dtype=np.float32)
        values = np.asarray(traj["value"], dtype=np.float32)
        dones = np.asarray(traj["done"], dtype=np.float32)
        next_values = np.r_[values[1:], 0.0]
        adv = np.zeros_like(rewards); gae=0.0
        for t in reversed(range(len(rewards))):
            nonterminal = 1.0 - dones[t]
            delta = rewards[t] + self.gamma * next_values[t] * nonterminal - values[t]
            gae = delta + self.gamma * self.gae_lambda * nonterminal * gae
            adv[t] = gae
        returns = adv + values
        adv = (adv - adv.mean()) / (adv.std()+1e-8)

        wo = torch.tensor(np.asarray(traj["worker_obs"]), dtype=torch.float32, device=self.device)
        go = torch.tensor(np.asarray(traj["global_obs"]), dtype=torch.float32, device=self.device)
        wa = torch.tensor(np.asarray(traj["worker_actions"]), dtype=torch.long, device=self.device)
        ma = torch.tensor(np.asarray(traj["manager_action"]), dtype=torch.long, device=self.device)
        oldlp = torch.tensor(np.asarray(traj["logp"]), dtype=torch.float32, device=self.device)
        advt = torch.tensor(adv, dtype=torch.float32, device=self.device)
        rett = torch.tensor(returns, dtype=torch.float32, device=self.device)

        N = len(rewards); idx = np.arange(N); last={}
        for _ in range(epochs):
            np.random.shuffle(idx)
            for st in range(0,N,minibatch):
                b = idx[st:st+minibatch]
                # Worker logprobs & entropy
                logp_w = 0.0
                entropy = 0.0
                for i in range(self.n_stages):
                    qvals = self.worker_actors[i](wo[b, i, :])
                    probs = torch.softmax(qvals, dim=-1)
                    logp_w += torch.log(probs.gather(1, wa[b, i].unsqueeze(1)).squeeze(1) + 1e-8)
                    entropy += (-probs * torch.log(probs + 1e-8)).sum(dim=1)
                qm = self.manager_actor(go[b])
                probs_m = torch.softmax(qm, dim=-1)
                logp_m = torch.log(probs_m.gather(1, ma[b].unsqueeze(1)).squeeze(1) + 1e-8)
                entropy += (-probs_m * torch.log(probs_m + 1e-8)).sum(dim=1)
                newlp = logp_w + logp_m
                ratio = torch.exp(newlp - oldlp[b])
                s1 = ratio * advt[b]
                s2 = torch.clamp(ratio, 1-self.clip, 1+self.clip) * advt[b]
                policy_loss = -torch.min(s1, s2).mean()
                # Value loss
                value_total = self.manager_q(go[b]).max(dim=1)[0]
                for i in range(self.n_stages):
                    qvals = self.worker_qs[i](wo[b, i, :])
                    value_total += qvals.max(dim=1)[0]
                value_loss = 0.5 * ((value_total - rett[b])**2).mean()
                loss = policy_loss + 0.5*value_loss - 0.002*entropy.mean()
                self.opt.zero_grad()
                loss.backward()
                all_params = []
                for a in self.worker_actors: all_params += list(a.parameters())
                all_params += list(self.manager_actor.parameters())
                for q in self.worker_qs: all_params += list(q.parameters())
                all_params += list(self.manager_q.parameters())
                nn.utils.clip_grad_norm_(all_params, 1.0)
                self.opt.step()
                last = {"policy_loss": float(policy_loss.item()),
                        "value_loss": float(value_loss.item()),
                        "entropy": float(entropy.mean().item())}
        return last

    def save(self, path, extra=None):
        torch.save({
            "worker_actors": [a.state_dict() for a in self.worker_actors],
            "manager_actor": self.manager_actor.state_dict(),
            "worker_qs": [q.state_dict() for q in self.worker_qs],
            "manager_q": self.manager_q.state_dict(),
            "extra": extra or {}
        }, path)

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device)
        for i, a in enumerate(self.worker_actors): a.load_state_dict(ckpt["worker_actors"][i])
        self.manager_actor.load_state_dict(ckpt["manager_actor"])
        for i, q in enumerate(self.worker_qs): q.load_state_dict(ckpt["worker_qs"][i])
        self.manager_q.load_state_dict(ckpt["manager_q"])
        return ckpt.get("extra", {})

# ============================================================================
# AGENT FACTORY
# ============================================================================

def create_agent(mode, env, lr, gamma, gae_lambda, clip, device):
    if mode == "ctde":
        return CTDEAgent(env, lr, gamma, gae_lambda, clip, device)
    elif mode == "independent":
        return IndependentAgent(env, lr, gamma, gae_lambda, clip, device)
    elif mode == "flat":
        return FlatAgent(env, lr, gamma, gae_lambda, clip, device)
    elif mode == "value":
        return ValueDecompAgent(env, lr, gamma, gae_lambda, clip, device)
    else:
        raise ValueError(f"Unknown mode: {mode}")

# ============================================================================
# HELPERS
# ============================================================================

def make_env(cfg, seed, horizon_h, random_scenario=True, variability="Medium", demand="Steady", failure="Medium"):
    if random_scenario:
        rng = np.random.default_rng(seed)
        variability = str(rng.choice(["Low", "Medium", "High"]))
        demand = str(rng.choice(["Steady", "Seasonal", "Surge"]))
        failure = str(rng.choice(["Low", "Medium", "High"]))
    return OSATSchedulingEnv(cfg, variability, demand, failure, seed=seed, horizon_h=horizon_h)

def heuristic_actions(env, name):
    idx = {"FIFO":0, "SPT":1, "EDD":2}[name]
    return [idx] * env.n_stages

# ============================================================================
# MAIN TRAINING & EVALUATION
# ============================================================================

# Policy name mapping for evaluation output
POLICY_NAMES = {
    "ctde": "H-MARL-CTDE",
    "independent": "H-MARL-Indep",
    "flat": "Flat-MARL",
    "value": "H-MARL-Value",
}

def train_agent(cfg, mode, episodes, horizon_h, seed, device, lr, gamma, gae_lambda, clip, epochs, batch, reward_scale, out_dir):
    """Train one agent with given mode and return agent."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    probe_env = make_env(cfg, seed, horizon_h, random_scenario=True)
    agent = create_agent(mode, probe_env, lr, gamma, gae_lambda, clip, device)

    best_reward = -float("inf")
    best_episode = -1
    history = []
    start_time = time.time()

    print(f"\n{'='*60}")
    print(f"Training {mode.upper()} for {episodes} episodes (dt=5)")
    print(f"Horizon: {horizon_h} h, Device: {device}")
    print(f"{'='*60}")

    for ep in range(1, episodes+1):
        env = make_env(cfg, seed + ep*9973, horizon_h, random_scenario=True)
        wo, go = env.reset()
        traj = {k: [] for k in ["worker_obs", "global_obs", "worker_actions",
                                "manager_action", "logp", "value", "reward", "done"]}
        ep_reward = 0.0
        done = False
        step_count = 0
        while not done:
            wa, ma, logp, val = agent.act(wo, go, deterministic=False)
            nwo, ngo, r, done, _ = env.step(wa, ma)
            r_scaled = r * reward_scale
            traj["worker_obs"].append(np.asarray(wo, dtype=np.float32))
            traj["global_obs"].append(np.asarray(go, dtype=np.float32))
            traj["worker_actions"].append(wa)
            traj["manager_action"].append(ma)
            traj["logp"].append(logp)
            traj["value"].append(val)
            traj["reward"].append(r_scaled)
            traj["done"].append(float(done))
            ep_reward += r_scaled
            step_count += 1
            wo, go = nwo, ngo

        losses = agent.update(traj, epochs=epochs, minibatch=batch)
        metrics = env.metrics()

        row = {
            "episode": ep,
            "steps": step_count,
            "reward": ep_reward,
            "scenario_variability": env.variability,
            "scenario_demand": env.demand_name,
            "scenario_failure": env.failure,
            **{k: metrics[k] for k in ["throughput", "flow_time", "energy_efficiency",
                                       "tardiness", "oee", "completed", "arrivals"]},
            **losses,
            "elapsed_sec": time.time() - start_time,
        }
        history.append(row)

        if ep % 100 == 0:
            agent.save(out / f"checkpoint_{mode}_ep{ep}.pt", extra={"episode": ep, "reward": ep_reward})

        if ep_reward > best_reward:
            best_reward = ep_reward
            best_episode = ep
            agent.save(out / f"best_{mode}.pt", extra={"episode": ep, "reward": ep_reward})

        if ep % 50 == 0 or ep == episodes:
            eval_env = make_env(cfg, seed+999, horizon_h, random_scenario=False,
                                variability="Medium", demand="Steady", failure="Medium")
            wo, go = eval_env.reset()
            done = False
            eval_reward = 0.0
            while not done:
                wa, ma, _, _ = agent.act(wo, go, deterministic=True)
                wo, go, r, done, _ = eval_env.step(wa, ma)
                eval_reward += r * reward_scale
            print(f"{mode.upper():10s} | Ep {ep:5d}/{episodes} | Reward: {ep_reward:8.2f} | "
                  f"Eval: {eval_reward:8.2f} | Throughput: {metrics['throughput']:.2f} | "
                  f"Best: {best_reward:.2f} (ep {best_episode}) | Elapsed: {time.time()-start_time:.1f}s")

    # Save final
    agent.save(out / f"final_{mode}.pt", extra={"episodes": episodes, "horizon_h": horizon_h})
    pd.DataFrame(history).to_csv(out / f"history_{mode}.csv", index=False)

    print(f"{mode.upper()} training completed. Best reward: {best_reward:.2f} at ep {best_episode}")
    return agent

def _unique_physical_scenarios(cfg):
    """Return the 27 unique (variability, demand, failure) operating scenarios.

    experiment_conditions.csv may contain one row per legacy policy label. Policy is
    intentionally dropped here so the same physical scenario is not evaluated 7 times.
    """
    cols = ["variability", "demand", "failure"]
    scenarios = cfg.conditions[cols].drop_duplicates().reset_index(drop=True)
    expected = 3 * 3 * 3
    if len(scenarios) != expected:
        print(f"WARNING: expected {expected} unique physical scenarios, found {len(scenarios)}")
    return scenarios


def evaluate_learned_policy(cfg, agent, mode, horizon_h, out_path, replications=10):
    """Evaluate one trained architecture on 27 unique scenarios × replications."""
    scenarios = _unique_physical_scenarios(cfg)
    rows = []
    policy_display = POLICY_NAMES.get(mode, mode.upper())

    print(f"Evaluating {policy_display} on {len(scenarios)} unique scenarios × {replications} replications...")

    for idx, row in scenarios.iterrows():
        for rep in range(replications):
            # Common-random-number seed: identical scenario/rep seed across all policies.
            seed = 100000 + rep + 1000 * idx
            env = OSATSchedulingEnv(
                cfg, row.variability, row.demand, row.failure,
                seed=seed, horizon_h=horizon_h
            )
            wo, go = env.reset()
            done = False
            while not done:
                wa, ma, _, _ = agent.act(wo, go, deterministic=True)
                wo, go, _, done, _ = env.step(wa, ma)
            met = env.metrics()
            rows.append({
                "policy": policy_display,
                "variability": row.variability,
                "demand": row.demand,
                "failure": row.failure,
                "replication": rep,
                **met
            })

    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} rows to {out_path}")
    return df


def evaluate_heuristics(cfg, horizon_h, out_path, replications=10):
    """Evaluate FIFO/SPT/EDD once on the same 27 scenarios × replications."""
    scenarios = _unique_physical_scenarios(cfg)
    rows = []
    print(f"Evaluating FIFO/SPT/EDD on {len(scenarios)} unique scenarios × {replications} replications...")

    for idx, row in scenarios.iterrows():
        for rep in range(replications):
            seed = 100000 + rep + 1000 * idx
            for h_name in ["FIFO", "SPT", "EDD"]:
                env = OSATSchedulingEnv(
                    cfg, row.variability, row.demand, row.failure,
                    seed=seed, horizon_h=horizon_h
                )
                wo, go = env.reset()
                done = False
                while not done:
                    wa = heuristic_actions(env, h_name)
                    ma = 0
                    wo, go, _, done, _ = env.step(wa, ma)
                met = env.metrics()
                rows.append({
                    "policy": h_name,
                    "variability": row.variability,
                    "demand": row.demand,
                    "failure": row.failure,
                    "replication": rep,
                    **met
                })

    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} rows to {out_path}")
    return df

# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="OSAT RL Final with dt=5")
    parser.add_argument("--csv-dir", required=True, help="Directory containing CSV config files")
    parser.add_argument("--out-dir", default="./final_output_dt5", help="Output directory")
    parser.add_argument("--episodes", type=int, default=1000, help="Episodes per architecture")
    parser.add_argument("--horizon-h", type=float, default=6.0, help="Simulation horizon (hours)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", default="cpu", help="'cpu' or 'cuda'")
    parser.add_argument("--modes", default="ctde,independent,flat,value",
                        help="Comma-separated modes to train")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--gamma", type=float, default=0.995, help="Discount factor")
    parser.add_argument("--gae-lambda", type=float, default=0.98, help="GAE lambda")
    parser.add_argument("--clip", type=float, default=0.15, help="PPO clip range")
    parser.add_argument("--epochs", type=int, default=10, help="Number of update epochs")
    parser.add_argument("--batch", type=int, default=128, help="Minibatch size")
    parser.add_argument("--reward-scale", type=float, default=1.0, help="Reward scaling")
    parser.add_argument("--skip-train", action="store_true", help="Skip training, only evaluate existing models")
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Save config
    config = {
        "dt_min": 5.0,
        "episodes": args.episodes,
        "horizon_h": args.horizon_h,
        "seed": args.seed,
        "device": args.device,
        "modes": args.modes.split(","),
        "lr": args.lr,
        "gamma": args.gamma,
        "gae_lambda": args.gae_lambda,
        "clip": args.clip,
        "epochs": args.epochs,
        "batch": args.batch,
        "reward_scale": args.reward_scale,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(out / "training_config.json", "w") as f:
        json.dump(config, f, indent=2)

    cfg = OSATConfig(args.csv_dir)
    modes = args.modes.split(",")

    all_eval_dfs = []

    for mode in modes:
        if not args.skip_train:
            agent = train_agent(
                cfg, mode, args.episodes, args.horizon_h, args.seed, args.device,
                args.lr, args.gamma, args.gae_lambda, args.clip,
                args.epochs, args.batch, args.reward_scale, args.out_dir
            )
        else:
            # Load existing agent
            probe_env = make_env(cfg, args.seed, args.horizon_h, random_scenario=True)
            agent = create_agent(mode, probe_env, args.lr, args.gamma, args.gae_lambda, args.clip, args.device)
            agent.load(out / f"best_{mode}.pt")

        # Evaluate this learned architecture on the 27 UNIQUE physical scenarios.
        eval_path = out / f"eval_{mode}.csv"
        df = evaluate_learned_policy(cfg, agent, mode, args.horizon_h, eval_path, replications=10)
        all_eval_dfs.append(df)

    # Evaluate heuristic baselines ONCE (not once per learned architecture).
    heur_df = evaluate_heuristics(cfg, args.horizon_h, out / "eval_heuristics.csv", replications=10)
    all_eval_dfs.append(heur_df)

    # 4 learned policies × 270 + 3 heuristics × 270 = 1,890 final rows.
    if all_eval_dfs:
        combined = pd.concat(all_eval_dfs, ignore_index=True)
        combined.to_csv(out / "all_evaluations.csv", index=False)
        print(f"\nCombined {len(combined)} rows saved to {out / 'all_evaluations.csv'}")
        if len(modes) == 4 and len(combined) != 1890:
            print(f"WARNING: expected 1890 rows for 4 RL + 3 heuristic policies, got {len(combined)}")

    print("\n" + "="*60)
    print("ALL DONE! Results saved to:", out)
    print("="*60)

if __name__ == "__main__":
    main()