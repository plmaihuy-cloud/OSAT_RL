from pathlib import Path
import json, math, itertools
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.stats import beta as beta_dist
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent
(P/"figures").mkdir(exist_ok=True)
(P/"results").mkdir(exist_ok=True)
B=60.; lam=math.log(2); mission=120.; pi=.2
def co(m,T):
 return np.array([1.,math.exp(-lam*T/B),math.exp(-lam*(T/B)**2/m),math.exp(-lam*(T/B)**2)])
s=co(1,B)
f=np.array([0.,1-math.exp(-lam*mission/B),1-math.exp(-lam*(mission/B)**2),1-math.exp(-lam*((1+mission/B)**2-1))])
b=s*f
w=np.array([.8,0.,0.,.2])
def bounds(rows,n=None,alpha=.05,allocation=None,method="hoeffding"):
 rows=np.asarray(rows); J=len(rows); q=rows@w
 if n is None:
  Aeq=np.vstack([np.r_[s,0.],np.r_[np.ones(4),-1.],np.column_stack([rows,-q])])
  beq=np.r_[1.,0.,np.zeros(J)]; Aub=None; bub=None
 else:
  counts=n*np.asarray(allocation if allocation is not None else np.ones(J))
  if method=="exact":
   k=np.rint(counts*q).astype(int); delta=alpha/J
   lo=np.array([0 if x==0 else beta_dist.ppf(delta/2,x,int(N)-x+1) for x,N in zip(k,counts)])
   hi=np.array([1 if x==N else beta_dist.ppf(1-delta/2,x+1,int(N)-x) for x,N in zip(k,counts)])
  else:
   h=np.sqrt(math.log(2*J/alpha)/(2*counts))
   lo=np.maximum(0,q-h); hi=np.minimum(1,q+h)
  Aeq=np.vstack([np.r_[s,0.],np.r_[np.ones(4),-1.]])
  beq=np.array([1.,0.])
  Aub=np.vstack([np.column_stack([rows,-hi]),np.column_stack([-rows,lo])]);bub=np.zeros(2*J)
 ans=[]
 for sign in [1,-1]:
  res=linprog(np.r_[sign*b,0.],A_ub=Aub,b_ub=bub,A_eq=Aeq,b_eq=beq,bounds=[(0,None)]*5,method="highs")
  if not res.success:raise RuntimeError(res.message)
  ans.append(sign*res.fun)
 return ans
designs={
 "Zero overhead, split-only":[co(1,60),co(2,60),co(12,60)],
 "Unit overhead, split-only":[co(1,60),co(2,59),co(12,49)],
 "Zero overhead, varied exposure":[co(1,60),co(12,60),co(1,30)]}
design=[]
for name,rows in designs.items():
 M=np.vstack([np.ones(4),rows]);sv=np.linalg.svd(M,compute_uv=False);rank=int(np.linalg.matrix_rank(M,tol=1e-12))
 for n in [1000,10000,100000,1000000,10000000,None]:
  alloc=[1,1,2] if name=="Zero overhead, varied exposure" else [1,1,1]
  lo,hi=bounds(rows,n,allocation=alloc);design.append(dict(design=name,n="exact" if n is None else n,allocation=str(alloc),planned_time_per_base_n=180,rank=rank,condition_number=None if rank<4 else float(sv[0]/sv[-1]),lower=lo,upper=hi,width=hi-lo,true_risk=float(b@w/(s@w)),decision="reject" if lo>.09375 else "support" if hi<.09375 else "unresolved"))
pd.DataFrame(design).to_csv(P/"results/design_bounds.csv",index=False)
exact_sensitivity=[]
for name,rows in designs.items():
 for n in [1000,10000,100000,1000000,10000000]:
  alloc=[1,1,2] if name=="Zero overhead, varied exposure" else [1,1,1]
  lo,hi=bounds(rows,n,allocation=alloc,method="exact")
  exact_sensitivity.append(dict(design=name,n=n,lower=lo,upper=hi,width=hi-lo,decision="reject" if lo>.09375 else "support" if hi<.09375 else "unresolved"))
pd.DataFrame(exact_sensitivity).to_csv(P/"results/exact_interval_sensitivity.csv",index=False)
def enumeration_bounds(rows,n,allocation):
 rows=np.asarray(rows);q=rows@w;h=np.sqrt(math.log(2*len(rows)/.05)/(2*n*np.asarray(allocation)))
 lo=np.maximum(0,q-h);hi=np.minimum(1,q+h)
 A=np.vstack([-np.eye(3),np.ones((1,3)),rows[:,1:]-rows[:,[0]],-rows[:,1:]+rows[:,[0]]])
 z=np.r_[np.zeros(3),1,hi-rows[:,0],rows[:,0]-lo];values=[]
 for idx in itertools.combinations(range(len(z)),3):
  aa=A[list(idx)];zz=z[list(idx)]
  if abs(np.linalg.det(aa))<1e-13:continue
  v=np.linalg.solve(aa,zz)
  if np.max(A@v-z)<=1e-9:
   ww=np.r_[1-v.sum(),v];values.append(float(b@ww/(s@ww)))
 return [min(values),max(values)]
max_enum_error=0.
for name,rows in designs.items():
 for n in [1000,10000,100000,1000000,10000000]:
  alloc=[1,1,2] if name=="Zero overhead, varied exposure" else [1,1,1]
  lp=bounds(rows,n,allocation=alloc);en=enumeration_bounds(rows,n,alloc)
  max_enum_error=max(max_enum_error,max(abs(np.array(lp)-np.array(en))))
assert max_enum_error<1e-8
family=[]
for beta,la,y,m,c,pr in itertools.product([.4,.7,.9,1.1,1.5,2,3,5],[.1,math.log(2),2],[.25,.5,1,2,4,8],[2,4,8,12],[0,.001,.01,.03,.06],[.01,.05,.2,.4,.8]):
 x=1-c*(m-1)
 if x<=0:continue
 A=math.exp(-la*x);C=math.exp(-la*x**beta);D=math.exp(-la*m**(1-beta)*x**beta)
 theta=(C-A)/(D-A)
 factor=pr*math.exp(-la)/(1-pr+pr*math.exp(-la))
 hT=la*((1+y)**beta-1);hE=la*y;hW=la*y**beta
 gap=factor*((1-theta)*math.exp(-hE)*(-math.expm1(-(hT-hE)))+theta*math.exp(-hW)*(-math.expm1(-(hT-hW))))
 residual=abs((1-theta)*A+theta*D-C)
 assert -1e-12<=theta<=1+1e-12 and gap*(beta-1)>0 and residual<1e-12
 family.append(dict(beta=beta,lambda_=la,mission_ratio=y,sessions=m,overhead_ratio=c,prevalence=pr,fitted_theta=theta,risk_gap=gap,observation_residual=residual))
pd.DataFrame(family).to_csv(P/"results/alias_family_grid.csv",index=False)
# Numerical checks of LP transformation against known limits and independent simplex enumeration.
zero=next(d for d in design if d["design"]=="Zero overhead, split-only" and d["n"]=="exact")
assert abs(zero["lower"]-1/12)<1e-8
assert abs(zero["upper"]-.11067708333333333)<1e-8
assert zero["rank"]==3
for d in design:
 assert d["lower"]-1e-9<=d["true_risk"]<=d["upper"]+1e-9
exact=[d for d in design if d["n"]=="exact"]
assert all(d["width"]<1e-7 for d in exact if d["rank"]==4)
# Figures generated from executed reference summaries and declared deterministic planning scenarios.
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,"savefig.bbox":"tight"})
def save(name):
 plt.savefig(P/"figures"/(name+".pdf"));plt.savefig(P/"figures"/(name+".png"),dpi=180);plt.close()
theta=np.linspace(0,1,201);risk=pi*(.375+.09375*theta)/(1-.5*pi)
fig,ax=plt.subplots(1,2,figsize=(8,3))
ax[0].plot(theta,np.full_like(theta,.9),color="#244d79");ax[0].set(xlabel="Fault-mixture fraction",ylabel="Screen PASS probability",ylim=(.86,.94))
ax[1].plot(theta,risk*100,color="#244d79");ax[1].axhline(9.375,color="#9c3c29",ls="--",label="Decision threshold")
ax[1].set(xlabel="Fault-mixture fraction",ylabel="Conditional mission risk (%)");ax[1].legend(frameon=False)
fig.tight_layout();save("fig1_pass_equivalence")
df=pd.read_csv(P/"reference/summary.csv");d=df[(df.n==100000)&(df.pi==.2)]
def mc_error(probabilities,N=1000):
 p=np.asarray(probabilities,dtype=float);k=np.rint(N*p).astype(int)
 lo=np.array([0. if v==0 else beta_dist.ppf(.025,v,N-v+1) for v in k])
 hi=np.array([1. if v==N else beta_dist.ppf(.975,v+1,N-v) for v in k])
 return 100*np.vstack([p-lo,hi-p])
fig,ax=plt.subplots(figsize=(6.6,3.3))
for policy,label,style in [("repeat","Repeated continuous","--"),("fixed2","Fixed 2 sessions",":"),("fixed12","Fixed 12 = selected","-"),("direct","Direct mission follow-up","-.")]:
 q=d[d.policy==policy].sort_values("theta");pr=q.support+q.reject
 ax.errorbar(q.theta,100*pr,yerr=mc_error(pr),fmt="o",linestyle=style,capsize=3,label=label)
ax.set(xlabel="Fault-mixture fraction",ylabel="Resolved decisions (%)",ylim=(-3,105));ax.legend(frameon=False,ncol=2,fontsize=8.5);save("fig2_resolution")
stress=pd.DataFrame(json.loads((P/"reference/stress.json").read_text()))
fig,ax=plt.subplots(figsize=(6.5,3))
ax.errorbar(stress.n,100*stress.coverage,yerr=mc_error(stress.coverage),fmt="o-",capsize=3,label="Risk-interval coverage")
ax.errorbar(stress.n,100*stress.support,yerr=mc_error(stress.support),fmt="s--",capsize=3,label="False support")
ax.set_xscale("log")
ax.set(xlabel="Items per screening stage",ylabel="Replications (%)",ylim=(-3,105));ax.legend(frameon=False);save("fig3_misspecification")
fig,axs=plt.subplots(1,2,figsize=(8.3,3.2))
colors=["#7b5c9b","#b35b28","#244d79"]
for (name,rows),color in zip(designs.items(),colors):
 q=[d for d in design if d["design"]==name and d["n"]!="exact"]
 label={"Zero overhead, split-only":"Split; zero reset cost","Unit overhead, split-only":"Split; unit reset cost","Zero overhead, varied exposure":"Varied exposure; zero cost"}[name]
 x=[d["n"] for d in q];axs[0].semilogx(x,[100*d["width"] for d in q],"o-",color=color,label=label)
 axs[1].semilogx(x,[100*d["lower"] for d in q],"o-",color=color,label=name)
axs[0].set(xlabel="Base planning batch size",ylabel="Risk width (percentage points)")
axs[1].set(xlabel="Base planning batch size",ylabel="Lower risk bound (%)")
axs[1].axhline(9.375,color="black",ls="--",lw=1)
axs[0].legend(frameon=False,fontsize=8.5);fig.tight_layout();save("fig4_design_identification")
summary=dict(family_cases=len(family),maximum_observation_residual=max(d["observation_residual"] for d in family),minimum_absolute_risk_gap=min(abs(d["risk_gap"]) for d in family),lp_vertex_enumeration_max_error=max_enum_error,checks="passed",exact_designs=exact,planning_rows=len(design),exact_interval_sensitivity_rows=len(exact_sensitivity),scope="Population-centered Hoeffding bands and exact-binomial intervals at rounded expected counts are deterministic planning illustrations, not Monte Carlo power estimates.")
(P/"results/extension_summary.json").write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))

