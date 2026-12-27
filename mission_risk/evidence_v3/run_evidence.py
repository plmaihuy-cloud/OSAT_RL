"""Prespecified finite-grid evidence extension; no hardware observations."""
from pathlib import Path
from functools import lru_cache
import argparse, hashlib, itertools, json, math, time
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.stats import beta as beta_dist

ROOT=Path(__file__).resolve().parent
ALPHA=.05
BASE_SEED=2026122701
N_VALUES=[1000,10000,100000]
DESIGNS=['split_zero','split_unit','diversified']
METHODS=['hoeffding','clopper_pearson']
MIXTURES=[[.8,0,0,.2],[.8,.1,.1,0],[.95,.0125,.0125,.025]]

def cases():
    out=[]
    for beta,lam,y,w in itertools.product([.7,1.,1.2,2.,3.],[.35,math.log(2),1.2],[.5,2.],MIXTURES):
        out.append(dict(kind='in_catalog',beta=beta,lam=lam,y=y,w=w,rho=None,correlation=0.,fit_beta=beta,fit_lam=lam))
    base=dict(beta=2.,lam=math.log(2),y=2.,w=[.8,0,0,.2],correlation=0.,fit_beta=2.,fit_lam=math.log(2))
    for rho in [.25,.5,.75]:out.append(dict(base,kind='omitted_partial_reset',rho=rho))
    for corr in [.0001,.001,.01]:out.append(dict(base,kind='dependent_batches',rho=None,correlation=corr))
    for mult,shift in [(.95,0),(1.05,0),(1,-.1),(1,.1),(.95,-.1),(1.05,.1)]:
        out.append(dict(base,kind='wrong_component_laws',rho=None,w=[.8,.05,.05,.1],fit_beta=2+shift,fit_lam=math.log(2)*mult))
    for i,c in enumerate(out):c['case_id']=i
    return out

def protocol():
    return dict(protocol_version=1,date='2026-12-27',repetitions=10000,independent_seed_blocks=10,
        seed_block_size=1000,base_seed=BASE_SEED,n_values=N_VALUES,alpha=ALPHA,
        threshold_offsets=[-.005,0,.005],threshold_rule='true risk plus offset; exclude values outside (0,1), before sampling',
        world_count=102,in_catalog_worlds=90,stress_worlds=12,designs=DESIGNS,interval_methods=METHODS,
        direct_comparator='95% Clopper-Pearson interval on failures among screened survivors',
        budget='180*n planned exposure units; direct enrollment floor(3*n/(1+mission_ratio))',
        cost_limit='Exposure time only; diversified program uses 4n items vs 3n for split programs. Preparation cost not equalized.',
        common_randomness='The target-screen count is shared among the three screening programs within each replicate; other batches and direct follow-up are separately sampled.',
        raw_data='Compressed integer batch counts, seed identifiers and case definitions retained; interval methods and thresholds reuse those counts.',
        primary_contrasts='Diversified minus split_unit and direct, paired by replicate, on correct decisions at offsets +/-0.005. Descriptive pointwise intervals; no superiority selected after execution.',
        multiplicity='Pointwise CP intervals plus Bonferroni simultaneous upper limits for false-support rates across the declared in-catalog rows.',
        computation='Vectorized active-constraint enumeration, checked against Charnes-Cooper linear programs on sampled count realizations.',
        scope='Fixed known component laws and independent binary batches for in-catalog guarantees. Stress cases deliberately violate those assumptions. No industrial prevalence or absolute priority claim.',
        registration_status='Locally frozen protocol before this run, not an external preregistration.',cases=cases())

def audit_probability(beta,lam,m,active,rho):
    duration=active/m;age=0.;hazard=0.
    for _ in range(m):
        hazard+=lam*((age+duration)**beta-age**beta)
        age=rho*(age+duration)
    return math.exp(-hazard)

def model(c,fit=False):
    beta=c['fit_beta'] if fit else c['beta'];lam=c['fit_lam'] if fit else c['lam'];y=c['y']
    def row(m,active):
        return np.array([1.,math.exp(-lam*active),math.exp(-lam*m**(1-beta)*active**beta),math.exp(-lam*active**beta)])
    rows={'split_zero':np.array([row(1,1),row(2,1),row(12,1)]),
          'split_unit':np.array([row(1,1),row(2,59/60),row(12,49/60)]),
          'diversified':np.array([row(1,1),row(12,1),row(1,.5)])}
    s=row(1,1);f=np.array([0.,-math.expm1(-lam*y),-math.expm1(-lam*y**beta),-math.expm1(-lam*((1+y)**beta-1))]);b=s*f
    if fit:return rows,s,b
    w=np.array(c['w']);q={name:r@w for name,r in rows.items()};truth=float(b@w/(s@w));target=float(s@w)
    if c['rho'] is not None:
        rho=c['rho'];pi=w[3]
        schedules={'split_zero':[(1,1),(2,1),(12,1)],'split_unit':[(1,1),(2,59/60),(12,49/60)],'diversified':[(1,1),(12,1),(1,.5)]}
        q={name:np.array([1-pi+pi*audit_probability(beta,lam,m,t,rho) for m,t in ss]) for name,ss in schedules.items()}
        truth=float(pi*math.exp(-lam)*(-math.expm1(-lam*((rho+y)**beta-rho**beta)))/target)
    return q,target,truth

def intervals(k,N,method,alpha=ALPHA):
    k=np.asarray(k);N=np.broadcast_to(np.asarray(N),k.shape)
    if method=='hoeffding':
        h=np.sqrt(np.log(2/alpha)/(2*np.maximum(1,N)));p=k/np.maximum(1,N)
        lo=np.maximum(0,p-h);hi=np.minimum(1,p+h)
    else:
        lo=beta_dist.ppf(alpha/2,k,N-k+1);hi=beta_dist.ppf(1-alpha/2,k+1,N-k)
        lo=np.where(k==0,0.,lo);hi=np.where(k==N,1.,hi)
    return np.where(N==0,0.,lo),np.where(N==0,1.,hi)

@lru_cache(None)
def geometry(key):
    rows=np.array(key).reshape(3,4);D=rows[:,1:]-rows[:,[0]]
    A=np.vstack([-np.eye(3),np.ones((1,3)),D,-D]);indices=[];inverses=[]
    for idx in itertools.combinations(range(10),3):
        mat=A[list(idx)]
        if np.linalg.matrix_rank(mat,tol=1e-12)<3:continue
        indices.append(idx);inverses.append(np.linalg.inv(mat))
    return A,np.array(indices),np.array(inverses)

def endpoints(rows,s,b,lo,hi):
    A,indices,inverses=geometry(tuple(rows.flatten()));R=len(lo);lower=np.full(R,np.nan);upper=np.full(R,np.nan)
    for first in range(0,R,250):
        l=lo[first:first+250];h=hi[first:first+250];z=np.column_stack([np.zeros((len(l),3)),np.ones(len(l)),h-rows[:,0],rows[:,0]-l])
        v=np.einsum('vij,rvj->rvi',inverses,z[:,indices],optimize=False)
        feasible=np.all(np.einsum('ki,rvi->rvk',A,v,optimize=False)<=z[:,None,:]+1e-10,axis=2)
        den=s[0]+np.einsum('rvi,i->rv',v,s[1:]-s[0],optimize=False)
        risk=(b[0]+np.einsum('rvi,i->rv',v,b[1:]-b[0],optimize=False))/den
        vals_lo=np.min(np.where(feasible,risk,np.inf),axis=1);vals_hi=np.max(np.where(feasible,risk,-np.inf),axis=1)
        valid=np.any(feasible,axis=1)
        lower[first:first+len(l)]=np.where(valid,vals_lo,np.nan);upper[first:first+len(l)]=np.where(valid,vals_hi,np.nan)
    return lower,upper

def lp_endpoints(rows,s,b,lo,hi):
    Aeq=np.vstack([np.r_[s,0],np.r_[np.ones(4),-1]]);beq=[1,0]
    Aub=np.vstack([np.column_stack([rows,-hi]),np.column_stack([-rows,lo])]);ans=[]
    for sign in [1,-1]:
        r=linprog(np.r_[sign*b,0],A_ub=Aub,b_ub=np.zeros(6),A_eq=Aeq,b_eq=beq,bounds=[(0,None)]*5,method='highs')
        if r.status==2:return [np.nan,np.nan]
        if not r.success:raise RuntimeError(r.message)
        ans.append(sign*r.fun)
    return ans

def draw(rng,N,p,size,corr):
    if corr:
        precision=1/corr-1;p=rng.beta(p*precision,(1-p)*precision,size=size)
    return rng.binomial(N,p,size=size)

def generate(c,n,reps):
    q,target,truth=model(c);parts=[]
    for block,start in enumerate(range(0,reps,1000)):
        size=min(1000,reps-start);rng=np.random.default_rng(np.random.SeedSequence([BASE_SEED,c['case_id'],n,block]))
        a=np.zeros((size,9),dtype=np.uint32);corr=c['correlation']
        a[:,0]=draw(rng,n,target,size,corr)
        for j,name in enumerate(DESIGNS):
            N=np.array([n,2*n]) if name=='diversified' else np.array([n,n])
            for k in range(2):a[:,1+2*j+k]=draw(rng,int(N[k]),float(q[name][k+1]),size,corr)
        Nd=int(3*n/(1+c['y']));a[:,7]=draw(rng,Nd,target,size,corr)
        a[:,8]=draw(rng,a[:,7],truth,size,corr)
        parts.append(a)
    return np.concatenate(parts),truth

def cp_summary(k,N,delta=.05):
    lo=0. if k==0 else float(beta_dist.ppf(delta/2,k,N-k+1));hi=1. if k==N else float(beta_dist.ppf(1-delta/2,k+1,N-k))
    return lo,hi

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--reps',type=int,default=10000);ap.add_argument('--limit',type=int);ap.add_argument('--out',default='execution');args=ap.parse_args()
    out=ROOT/args.out;out.mkdir(exist_ok=True);(out/'counts').mkdir(exist_ok=True)
    prot=protocol();protocol_bytes=(json.dumps(prot,indent=2,sort_keys=True)+'\n').encode();(out/'PROTOCOL.json').write_bytes(protocol_bytes)
    protocol_hash=hashlib.sha256(protocol_bytes).hexdigest();print(json.dumps(dict(protocol_sha256=protocol_hash,reps=args.reps,limit=args.limit)),flush=True)
    summaries=[];paired=[];block_rows=[];checks=[];worlds=cases()[:args.limit];begin=time.monotonic();max_error=0.;lp_checked=0
    for c in worlds:
        rows,s,b=model(c,fit=True);raw=[]
        for n in N_VALUES:
            counts,truth=generate(c,n,args.reps);raw.append(counts);pred={}
            for j,name in enumerate(DESIGNS):
                k=counts[:,[0,1+2*j,2+2*j]];N=np.array([n,n,2*n if name=='diversified' else n])
                for method in METHODS:
                    lo,hi=intervals(k,N,method,ALPHA/3);L,U=endpoints(rows[name],s,b,lo,hi);policy=name+'__'+method;pred[policy]=(L,U)
                    # Both the middle run and a boundary-order realization are independently checked.
                    if n==10000:
                        for r in sorted(set([args.reps//2,int(np.argmin(k[:,0]))])):
                            ref=np.array(lp_endpoints(rows[name],s,b,lo[r],hi[r]));got=np.array([L[r],U[r]])
                            if not np.array_equal(np.isfinite(ref),np.isfinite(got)):raise AssertionError(('Feasibility mismatch',c['case_id'],name,method,r,ref,got))
                            error=0 if not np.isfinite(ref).all() else float(np.max(np.abs(ref-got)));max_error=max(max_error,error);lp_checked+=1
                            if error>1e-7:raise AssertionError(('Endpoint mismatch',error,c['case_id'],name,method))
                            checks.append(dict(case_id=c['case_id'],n=n,policy=policy,replicate=r,error=error))
            pred['direct__clopper_pearson']=intervals(counts[:,8],counts[:,7],'clopper_pearson',ALPHA)
            decisions={}
            for offset in [-.005,0.,.005]:
                epsilon=truth+offset
                if not 0<epsilon<1:continue
                for policy,(L,U) in pred.items():
                    valid=np.isfinite(L)&np.isfinite(U);support=valid&(U<epsilon-1e-10);reject=valid&(L>epsilon+1e-10)
                    correct=support if offset>0 else reject if offset<0 else np.zeros(args.reps,dtype=bool)
                    cov=valid&(L<=truth+1e-9)&(U>=truth-1e-9);wrong_support=support&(offset<=0);wrong_reject=reject&(offset>=0)
                    decisions[(offset,policy)]=correct.astype(float)
                    record=dict(case_id=c['case_id'],kind=c['kind'],beta=c['beta'],lam=c['lam'],mission_ratio=c['y'],n=n,reps=args.reps,policy=policy,truth=truth,threshold_offset=offset,epsilon=epsilon,
                        support_count=int(support.sum()),reject_count=int(reject.sum()),correct_count=int(correct.sum()),coverage_count=int(cov.sum()),incompatible_count=int((~valid).sum()),false_support_count=int(wrong_support.sum()),false_reject_count=int(wrong_reject.sum()),
                        mean_width=float(np.nanmean(U-L)) if valid.any() else None)
                    for metric in ['correct','coverage','false_support','false_reject','incompatible']:
                        count=record[metric+'_count'];low,high=cp_summary(count,args.reps);record[metric+'_rate']=count/args.reps;record[metric+'_mc_low']=low;record[metric+'_mc_high']=high
                    summaries.append(record)
                    for block,start in enumerate(range(0,args.reps,1000)):
                        v=correct[start:start+1000];block_rows.append(dict(case_id=c['case_id'],n=n,policy=policy,threshold_offset=offset,block=block,reps=len(v),correct_count=int(v.sum())))
                if offset:
                    for method in METHODS:
                        candidate='diversified__'+method
                        for comparator in ['split_unit__'+method,'split_zero__'+method,'direct__clopper_pearson']:
                            difference=decisions[(offset,candidate)]-decisions[(offset,comparator)];mean=float(difference.mean());se=float(difference.std(ddof=1)/math.sqrt(args.reps))
                            paired.append(dict(case_id=c['case_id'],kind=c['kind'],n=n,threshold_offset=offset,candidate=candidate,comparator=comparator,mean_difference=mean,mc_se=se,pointwise_low=mean-1.96*se,pointwise_high=mean+1.96*se))
        np.savez_compressed(out/'counts'/('case_%03d.npz'%c['case_id']),counts=np.stack(raw),n_values=N_VALUES,columns=np.array(['target','zero_m2','zero_m12','unit_m2','unit_m12','div_m12','div_half','direct_survivors','direct_failures']),case_json=json.dumps(c))
        if (c['case_id']+1)%5==0 or c==worlds[-1]:print(json.dumps(dict(completed_worlds=c['case_id']+1,total_worlds=len(worlds),elapsed_seconds=round(time.monotonic()-begin,1))),flush=True)
    df=pd.DataFrame(summaries);df.to_csv(out/'summary.csv',index=False);pd.DataFrame(paired).to_csv(out/'paired_contrasts.csv',index=False);pd.DataFrame(block_rows).to_csv(out/'seed_blocks.csv',index=False);pd.DataFrame(checks).to_csv(out/'solver_checks.csv',index=False)
    family=df[(df.kind=='in_catalog')&(df.threshold_offset<=0)];J=len(family)
    upper=np.where(family.false_support_count.to_numpy()==args.reps,1,beta_dist.ppf(1-ALPHA/max(1,J),family.false_support_count+1,args.reps-family.false_support_count))
    family=family.copy();family['simultaneous_false_support_upper']=upper;family.to_csv(out/'simultaneous_false_support.csv',index=False)
    report=dict(protocol_sha256=protocol_hash,reps=args.reps,worlds=len(worlds),in_catalog_worlds=sum(c['kind']=='in_catalog' for c in worlds),stress_worlds=sum(c['kind']!='in_catalog' for c in worlds),independent_world_sample_size_configurations=len(worlds)*len(N_VALUES),replicate_configuration_runs=len(worlds)*len(N_VALUES)*args.reps,policy_interval_evaluations=len(worlds)*len(N_VALUES)*args.reps*7,summary_rows=len(df),paired_contrast_rows=len(paired),lp_endpoint_pairs_checked=lp_checked,max_lp_vertex_discrepancy=max_error,all_checks_passed=True,elapsed_seconds=round(time.monotonic()-begin,1),raw_counts_bytes=sum(p.stat().st_size for p in (out/'counts').glob('*.npz')),counts_semantics='Synthetic batch counts. Shared among interval methods and thresholds; policy evaluations are not independent experiments.',smallest_pointwise_precision_example=cp_summary(args.reps//2,args.reps))
    (out/'RUN_REPORT.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
