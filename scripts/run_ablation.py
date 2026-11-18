import os
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
from osat_env import OSATSchedulingEnv
from run_benchmark import scenarios, CFG
# stage order: DieAttach, WireBond, Encapsulation, FinalTest, Quality ; 0 FIFO 1 SPT 2 EDD
RULES={'Static-Indep-mimic':[0,1,1,1,1],'Static-CTDE-mimic':[1,2,1,1,1],'SPT-at-bottleneck-only':[0,0,1,0,0],'FIFO-at-bottleneck-else-SPT':[1,1,0,1,1]}
rows=[]
for idx,s in scenarios().iterrows():
    for rep in range(10):
        for n,r in RULES.items():
            e=OSATSchedulingEnv(CFG,s.variability,s.demand,s.failure,seed=100000+rep+1000*idx,horizon_h=6.0); e.drain=False; e.terminal_arrival=False
            e.reset(); done=False
            while not done: _,_,_,done,_=e.step(r,2)
            rows.append(dict(policy=n,variability=s.variability,demand=s.demand,failure=s.failure,replication=rep,**e.metrics()))
pd.DataFrame(rows).to_csv('ablation_static.csv',index=False)
