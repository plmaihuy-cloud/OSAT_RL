import json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#52514e','axes.labelcolor':'#0b0b0b','xtick.color':'#52514e','ytick.color':'#52514e','savefig.dpi':300})
O='../figures/'
COL={'H-MARL-CTDE':'#2a78d6','H-MARL-Indep':'#1baf7a','Flat-MARL':'#eda100','H-MARL-Value':'#e87ba4','SPT':'#52514e','FIFO':'#9a9893','EDD':'#c9c7c0'}
ORDER=['FIFO','EDD','SPT','Flat-MARL','H-MARL-Value','H-MARL-CTDE','H-MARL-Indep']
def box(ax,x,y,w,h,t,fc='#eef4fc',ec='#2a78d6',fs=8.5,bold=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.01,rounding_size=0.015',fc=fc,ec=ec,lw=1))
    ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs,weight='bold' if bold else 'normal',wrap=True)
def arr(ax,a,b,txt=None,c='#52514e'):
    ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='-|>',color=c,lw=1))
    if txt: ax.text((a[0]+b[0])/2,(a[1]+b[1])/2+0.015,txt,ha='center',fontsize=7,color='#52514e')
# ---------- Fig 1 architecture
fig,ax=plt.subplots(figsize=(7.4,3.9)); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis('off')
F=6.9
box(ax,0.005,0.42,0.17,0.26,'OSAT simulator state\nqueues, machine\nstates (idle, busy,\ndown), WIP, clock,\nscenario context',fc='#f4f4f2',ec='#52514e',fs=F)
box(ax,0.23,0.63,0.25,0.25,'Manager policy\ninput: global obs. (70-d)\noutput: goal g in {FLOW,\nDUE_DATE, THROUGHPUT}\nheld for 6 epochs (30 min)',fs=F)
box(ax,0.23,0.17,0.25,0.30,'Stage-worker policies (5)\ninput: local obs. (13-d)\n+ one-hot goal (3-d)\noutput: rule a_i in\n{FIFO, SPT, EDD}',fs=F)
box(ax,0.55,0.42,0.19,0.26,'Dispatch primitives\nidle machines at\nstage i pull the job\nwith the smallest\nkey under a_i',fc='#fdf3e7',ec='#eb6834',fs=F)
box(ax,0.80,0.42,0.20,0.26,'Stochastic transition\n(dt = 5 min)\nprocessing, failures,\nrepairs, Poisson\narrivals, energy',fc='#f4f4f2',ec='#52514e',fs=F)
arr(ax,(0.175,0.62),(0.23,0.72)); arr(ax,(0.17,0.48),(0.23,0.34)); arr(ax,(0.355,0.63),(0.355,0.47))
ax.text(0.365,0.575,'g',fontsize=8,color='#52514e')
arr(ax,(0.48,0.34),(0.55,0.50)); ax.text(0.50,0.37,'a_1..a_5',fontsize=7,color='#52514e')
arr(ax,(0.74,0.55),(0.80,0.55))
ax.plot([0.90,0.90,0.09],[0.42,0.10,0.10],color='#52514e',lw=1); arr(ax,(0.09,0.10),(0.09,0.42))
ax.text(0.55,0.04,'next state s(t+1); step reward r(t) used only in training; terminal KPI vector at t = 6 h',ha='center',fontsize=7,color='#52514e')
ax.text(0.5,0.985,'Coordination variants: CTDE (shared worker actor + centralized critic); Independent (per-stage actor-critics);\nFlat (one joint actor, no hierarchy); Value-oriented (per-stage actor and Q heads)',ha='center',va='top',fontsize=6.8)
fig.savefig(O+'fig1_architecture.png',bbox_inches='tight'); plt.close()
# ---------- Fig 2 flowchart
fig,ax=plt.subplots(figsize=(7.2,4.6)); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis('off')
ax.text(0.22,0.97,'(a) One decision epoch (Δt = 5 min)',ha='center',weight='bold',fontsize=8.5)
steps=['Observe state sₜ\n(local + global features)','Manager goal (every 6th epoch)\nworker rule per stage','Dispatch: idle machines\npull jobs by rule key','Advance machines: busy → down\n(p_fail), repair, completion','Move finished jobs downstream;\nrecord completions, energy','t ← t + Δt; if t < H:\nPoisson arrivals at stage 1','t = H (6 h)? → stop\nno drain, no terminal arrival']
y=0.86
for i,s in enumerate(steps):
    box(ax,0.06,y-0.085,0.32,0.085,s,fc='#f4f4f2' if i not in (1,6) else '#eef4fc',ec='#52514e' if i not in (1,6) else '#2a78d6',fs=7.3)
    if i<len(steps)-1: arr(ax,(0.22,y-0.085),(0.22,y-0.115))
    y-=0.118
ax.annotate('',xy=(0.06,0.82),xytext=(0.06,0.24),arrowprops=dict(arrowstyle='-|>',color='#52514e',lw=1,connectionstyle='arc,angleA=180,angleB=180,armA=18,armB=18,rad=0'))
ax.text(0.015,0.53,'loop',rotation=90,fontsize=7,color='#52514e',va='center')
ax.text(0.72,0.97,'(b) Experimental pipeline',ha='center',weight='bold',fontsize=8.5)
p=['Configuration CSVs: 5 stages, 17 machines,\nbase times, CVs, MTBF, MTTR, product mix','Training (per architecture): 1,000 PPO episodes,\nrandom scenario per episode, seed 42','Checkpoint selection: best_*.pt (highest\ntraining-episode return), frozen weights','Matched evaluation: 27 scenarios × 10 seeds\nseed = 100000 + rep + 1000·scenario','7 policies on identical seed blocks\n→ 1,890 terminal KPI vectors','Friedman (block = scenario × seed) → Holm-\ncorrected Wilcoxon, bootstrap 95% CIs','Diagnostics: action logs, static-rule ablation,\nsize and horizon scaling, drain sensitivity']
y=0.86
for i,s in enumerate(p):
    box(ax,0.52,y-0.085,0.42,0.085,s,fc='#fdf3e7' if i in (4,) else '#f4f4f2',ec='#eb6834' if i==4 else '#52514e',fs=7.3)
    if i<len(p)-1: arr(ax,(0.73,y-0.085),(0.73,y-0.115))
    y-=0.118
arr(ax,(0.38,0.47),(0.52,0.47),'used inside')
fig.savefig(O+'fig2_flowchart.png',bbox_inches='tight'); plt.close()
# ---------- Fig 3 CI
d=pd.read_csv('rerun_terminal.csv'); c=pd.read_csv('t_contrasts.csv')
K=[('throughput','Throughput (jobs/h)'),('flow_time','Mean flow time (h)'),('energy_efficiency','Energy per job (kWh)'),('oee','OEE proxy (%)')]
fig,axs=plt.subplots(2,4,figsize=(7.4,4.4))
for j,(k,lab) in enumerate(K):
    ax=axs[0,j]; g=d.groupby('policy')[k]; m=g.mean()[ORDER]; se=1.96*g.std()[ORDER]/np.sqrt(270)
    ax.errorbar(m.values,range(7),xerr=se.values,fmt='none',ecolor='#52514e',elinewidth=1,capsize=2)
    ax.scatter(m.values,range(7),c=[COL[p] for p in ORDER],s=28,zorder=3,edgecolor='white',linewidth=0.8)
    ax.set_yticks(range(7)); ax.set_yticklabels(ORDER if j==0 else [],fontsize=7); ax.set_title(lab,fontsize=8); ax.tick_params(axis='x',labelsize=7)
    ax.grid(axis='x',color='#e8e7e3',lw=0.6)
    ax=axs[1,j]; pols=['SPT','Flat-MARL','H-MARL-Value','H-MARL-CTDE','H-MARL-Indep']; s=c[(c.ref=='FIFO')&(c.kpi==k)].set_index('policy').loc[pols]
    ax.axvline(0,color='#52514e',lw=0.8)
    ax.errorbar(s.pct_gain,range(len(pols)),xerr=[s.pct_gain-s.pct_lo,s.pct_hi-s.pct_gain],fmt='none',ecolor='#52514e',elinewidth=1,capsize=2)
    ax.scatter(s.pct_gain,range(len(pols)),c=[COL[p] for p in pols],s=28,zorder=3,edgecolor='white',linewidth=0.8)
    ax.set_yticks(range(len(pols))); ax.set_yticklabels(pols if j==0 else [],fontsize=7); ax.tick_params(axis='x',labelsize=7)
    ax.set_xlabel('Paired gain vs FIFO (%)',fontsize=7); ax.grid(axis='x',color='#e8e7e3',lw=0.6)
fig.text(0.01,0.97,'(a) Mean ± 95% CI, n = 270 per policy',fontsize=8,weight='bold'); fig.text(0.01,0.48,'(b) Direction-adjusted paired gain vs FIFO, 95% block-bootstrap CI (positive = better)',fontsize=8,weight='bold')
fig.tight_layout(rect=(0,0,1,0.96),h_pad=2.2); fig.savefig(O+'fig3_ci.png',bbox_inches='tight'); plt.close()
# ---------- Fig 4 actions + ablation
A=json.load(open('rerun_terminal_actions.json')); pols=['H-MARL-CTDE','H-MARL-Indep','Flat-MARL','H-MARL-Value']; st=['Die attach','Wire bond','Encapsulation*','Final test','Quality']
fig,axs=plt.subplots(1,2,figsize=(7.4,2.9),gridspec_kw={'width_ratios':[1.25,1]})
ax=axs[0]; M=np.array([[A[p]['worker_share_by_stage'][s]['SPT'] for s in range(5)] for p in pols])
im=ax.imshow(M,cmap='Blues',vmin=0,vmax=1,aspect='auto')
for i in range(4):
    for s in range(5):
        sh=A[pols[i]]['worker_share_by_stage'][s]; dom=max(sh,key=sh.get)
        ax.text(s,i,f"{dom}\n{sh[dom]*100:.0f}%",ha='center',va='center',fontsize=6.5,color='white' if M[i,s]>0.6 else '#0b0b0b')
ax.set_xticks(range(5)); ax.set_xticklabels(st,fontsize=7,rotation=20); ax.set_yticks(range(4)); ax.set_yticklabels(pols,fontsize=7)
ax.set_title('(a) Dominant rule per stage (shade = SPT share)',fontsize=8); ax.spines[:].set_visible(False)
cb=fig.colorbar(im,ax=ax,fraction=0.04,pad=0.02); cb.ax.tick_params(labelsize=6)
ab=pd.concat([d,pd.read_csv('ablation_static.csv')]).groupby('policy').flow_time.agg(['mean','std'])
order=['FIFO','FIFO-at-bottleneck-else-SPT','H-MARL-Value','Flat-MARL','Static-Indep-mimic','H-MARL-Indep','SPT-at-bottleneck-only','H-MARL-CTDE','Static-CTDE-mimic','SPT']
ab=ab.loc[order]; ax=axs[1]; ci=1.96*ab['std']/np.sqrt(270)
cols=[COL.get(p,'#eb6834') for p in order]
ax.barh(range(len(order)),ab['mean'],xerr=ci,color=cols,height=0.62,error_kw=dict(lw=0.8,capsize=1.5,ecolor='#52514e'))
ax.set_yticks(range(len(order))); ax.set_yticklabels([o if o in COL else o.replace('-',' ') for o in order],fontsize=6.5); ax.set_xlim(0.5,0.73)
ax.set_xlabel('Mean flow time (h), 95% CI',fontsize=7); ax.tick_params(axis='x',labelsize=7); ax.set_title('(b) Learned vs static stage-rule ablation',fontsize=8)
fig.tight_layout(); fig.savefig(O+'fig4_actions.png',bbox_inches='tight'); plt.close()
print('ok')
# ---------- Fig 5 scalability
ts=pd.read_csv('t_scaling_size.csv'); th=pd.read_csv('t_scaling_horizon.csv'); sz=pd.read_csv('scaling_size.csv')
fig,axs=plt.subplots(1,3,figsize=(7.4,2.6))
P=['SPT','H-MARL-Indep','H-MARL-CTDE','Flat-MARL','H-MARL-Value']
for ax,t,key,xl in [(axs[0],ts,'k','Capacity scale k (machines × k)'),(axs[1],th,'horizon_h','Evaluation horizon (h)')]:
    for i,p in enumerate(P):
        s=t[(t.policy==p)&(t.ref=='FIFO')].sort_values(key); x=np.arange(len(s))+(i-2)*0.07
        ax.errorbar(x,s.flow_gain_pct,yerr=[s.flow_gain_pct-s.lo,s.hi-s.flow_gain_pct],color=COL[p],marker='o',ms=4,lw=1.5,capsize=2,label=p)
    ax.axhline(0,color='#52514e',lw=0.8); ax.set_xticks(range(len(s))); ax.set_xticklabels([str(int(v)) for v in s[key]],fontsize=7)
    ax.set_xlabel(xl,fontsize=7); ax.tick_params(labelsize=7); ax.grid(axis='y',color='#e8e7e3',lw=0.6)
axs[0].set_ylabel('Flow-time gain vs FIFO (%)',fontsize=7); axs[0].set_title('(a) System size',fontsize=8); axs[1].set_title('(b) Horizon (k = 1)',fontsize=8)
ax=axs[2]; g=sz.groupby(['n_machines','policy']).wall_s.mean().unstack()
for p in ['SPT','H-MARL-Indep','H-MARL-CTDE']:
    ax.plot(g.index,g[p],marker='o',ms=4,lw=1.5,color=COL[p],label=p)
ax.set_xscale('log',base=2); ax.set_xticks(g.index); ax.set_xticklabels([str(int(v)) for v in g.index],fontsize=7)
ax.set_xlabel('Machines in system',fontsize=7); ax.set_ylabel('Wall time per 6-h episode (s)',fontsize=7); ax.tick_params(labelsize=7); ax.set_title('(c) Simulation cost',fontsize=8)
ax.grid(color='#e8e7e3',lw=0.6)
h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,loc='lower center',ncol=5,fontsize=7,frameon=False,bbox_to_anchor=(0.5,-0.04))
fig.tight_layout(rect=(0,0.07,1,1)); fig.savefig(O+'fig5_scaling.png',bbox_inches='tight'); plt.close()
