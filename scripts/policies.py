import os
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
"""Deterministic (greedy) execution of the archived learned policies in numpy."""
import numpy as np
from ptload import load, NPMLP

CK = os.path.join(REPO, "final_output/")

class Learned:
    def __init__(self, mode, ckpt):
        self.mode = mode
        sd = load(CK + ckpt)
        self.extra = sd.get("extra", {})
        if mode == "ctde":
            self.worker = NPMLP(sd["worker_actor"]); self.manager = NPMLP(sd["manager_actor"])
            self.actor_nets = [self.worker, self.manager]
            self.all_nets = self.actor_nets + [NPMLP(sd["critic"])]
        elif mode in ("independent", "value"):
            self.workers = [NPMLP(s) for s in sd["worker_actors"]]
            self.manager = NPMLP(sd["manager_actor"])
            self.actor_nets = self.workers + [self.manager]
            crit = sd["worker_critics"] + [sd["manager_critic"]] if mode == "independent" else sd["worker_qs"] + [sd["manager_q"]]
            self.all_nets = self.actor_nets + [NPMLP(s) for s in crit]
        elif mode == "flat":
            self.actor = NPMLP(sd["actor"])
            self.actor_nets = [self.actor]
            self.all_nets = [self.actor, NPMLP(sd["critic"])]

    def act(self, wo, go):
        if self.mode == "ctde":
            ma = int(np.argmax(self.manager(go)))
            wa = [int(np.argmax(self.worker(o))) for o in wo]
        elif self.mode in ("independent", "value"):
            ma = int(np.argmax(self.manager(go)))
            wa = [int(np.argmax(self.workers[i](o))) for i, o in enumerate(wo)]
        else:
            lg = self.actor(go).reshape(-1, 3)
            acts = [int(np.argmax(r)) for r in lg]
            wa, ma = acts[:-1], acts[-1]
        return wa, ma

    def n_params(self, actors_only=True):
        nets = self.actor_nets if actors_only else self.all_nets
        return sum(n.n_params() for n in nets)
