import numpy as np, pandas as pd, json
from scipy import stats
d=pd.concat([pd.read_csv('rerun_terminal.csv'),pd.read_csv('ablation_static.csv')])
K=['throughput','flow_time','energy_efficiency','oee','makespan']
better={'throughput':1,'flow_time':-1,'energy_efficiency':-1,'oee':1,'makespan':-1}
d['block']=d.variability+'|'+d.demand+'|'+d.failure+'|'+d.replication.astype(str)
MAIN=['EDD','FIFO','Flat-MARL','H-MARL-CTDE','H-MARL-Indep','H-MARL-Value','SPT']
out={}
# Friedman + Kendall W
fr=[]
for k in K:
    w=d[d.policy.isin(MAIN)].pivot(index='block',columns='policy',values=k)[MAIN]
    chi,p=stats.friedmanchisquare(*[w[c] for c in MAIN]); n,kk=w.shape
    fr.append(dict(kpi=k,chi2=chi,p=p,kendall_W=chi/(n*(kk-1)),n=n))
fr=pd.DataFrame(fr); print(fr.round(4).to_string()); fr.to_csv('t_friedman.csv',index=False)
# paired contrasts with bootstrap CIs
rng=np.random.default_rng(7)
def holm(ps):
    ps=np.asarray(ps); o=np.argsort(ps); m=len(ps); adj=np.empty(m); run=0
    for i,j in enumerate(o):
        run=max(run,(m-i)*ps[j]); adj[j]=min(1,run)
    return adj
rows=[]
for ref in ['FIFO','SPT']:
    for pol in ['H-MARL-CTDE','H-MARL-Indep','Flat-MARL','H-MARL-Value'] + (['SPT'] if ref=='FIFO' else []):
        for k in K[:4]:
            w=d.pivot_table(index='block',columns='policy',values=k)
            diff=(w[pol]-w[ref]).values*better[k]
            base=w[ref].mean()
            bs=[rng.choice(diff,len(diff)).mean() for _ in range(5000)]
            nz=diff[diff!=0]
            if len(nz)>0:
                st=stats.wilcoxon(w[pol],w[ref],zero_method='wilcox'); p=st.pvalue
                r=stats.rankdata(np.abs(nz)); rb=(r[nz>0].sum()-r[nz<0].sum())/r.sum()
            else: p=1.0; rb=0.0
            rows.append(dict(ref=ref,policy=pol,kpi=k,mean_gain=diff.mean(),ci_lo=np.percentile(bs,2.5),ci_hi=np.percentile(bs,97.5),
                 pct_gain=100*diff.mean()/base,pct_lo=100*np.percentile(bs,2.5)/base,pct_hi=100*np.percentile(bs,97.5)/base,
                 win=(diff>0).mean(),tie=(diff==0).mean(),loss=(diff<0).mean(),p_raw=p,rank_biserial=rb))
c=pd.DataFrame(rows)
for ref in ['FIFO','SPT']:
    m=c.ref==ref; c.loc[m,'p_holm']=holm(c.loc[m,'p_raw'])
print(c.round(4).to_string()); c.to_csv('t_contrasts.csv',index=False)
# conditional: learned minus SPT by factor level
cond=[]
for fac in ['variability','demand','failure']:
    for lvl in ['Low','Medium','High','Steady','Seasonal','Surge']:
        s=d[d[fac]==lvl]
        if s.empty: continue
        w=s.pivot_table(index='block',columns='policy',values=['throughput','flow_time'])
        for pol in ['H-MARL-CTDE','H-MARL-Indep']:
            for k in ['throughput','flow_time']:
                diff=(w[k][pol]-w[k]['SPT']).values*better[k]
                bs=[rng.choice(diff,len(diff)).mean() for _ in range(3000)]
                cond.append(dict(factor=fac,level=lvl,policy=pol,kpi=k,gain_vs_SPT=diff.mean(),lo=np.percentile(bs,2.5),hi=np.percentile(bs,97.5),win=(diff>0).mean(),loss=(diff<0).mean()))
cond=pd.DataFrame(cond); print(cond.round(4).to_string()); cond.to_csv('t_conditional.csv',index=False)
# per-policy summary with CI
sm=d.groupby('policy')[K].agg(['mean','std','count'])
sm.to_csv('t_summary.csv')
