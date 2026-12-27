from pathlib import Path
import argparse, hashlib, json, platform
import numpy as np
import pandas as pd
import scipy
from run_evidence import cases, generate, protocol

P=Path(__file__).resolve().parent
ap=argparse.ArgumentParser();ap.add_argument('--out',default='execution');args=ap.parse_args();O=P/args.out
r=json.loads((O/'RUN_REPORT.json').read_text());assert r['worlds']==102 and r['reps']==10000 and r['all_checks_passed']
assert r['max_lp_vertex_discrepancy']<1e-7 and r['lp_endpoint_pairs_checked']==1224
prot=(json.dumps(protocol(),indent=2,sort_keys=True)+'\n').encode();assert hashlib.sha256(prot).hexdigest()==r['protocol_sha256']
df=pd.read_csv(O/'summary.csv');assert len(df)==6426
assert not df.duplicated(['case_id','n','policy','threshold_offset']).any()
for name in ['support','reject','correct','coverage','incompatible','false_support','false_reject']:
    assert df[name+'_count'].between(0,10000).all()
    if name+'_rate' in df:
        assert np.max(np.abs(df[name+'_rate']-df[name+'_count']/10000))<1e-12
assert (df.support_count+df.reject_count+df.incompatible_count<=10000).all()
files=sorted((O/'counts').glob('*.npz'));assert len(files)==102
array_hashes={}
for c,path in zip(cases(),files):
    d=np.load(path);a=d['counts'];assert a.shape==(3,10000,9) and a.dtype==np.uint32
    assert json.loads(str(d['case_json']))==c
    for j,n in enumerate(d['n_values']):
        assert (a[j,:,:6]<=n).all() and (a[j,:,6]<=2*n).all()
        assert (a[j,:,8]<=a[j,:,7]).all()
        assert (a[j,:,7]<=int(3*n/(1+c['y']))).all()
    array_hashes[path.name]=hashlib.sha256(a.tobytes()).hexdigest()
for case_id in [0,89,90,93,96,101]:
    a=np.load(O/'counts'/('case_%03d.npz'%case_id))['counts']
    for j,n in enumerate([1000,10000,100000]):
        regenerated,_=generate(cases()[case_id],n,10000);assert np.array_equal(a[j],regenerated)
metadata=dict(audit_passed=True,python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__,protocol_sha256=r['protocol_sha256'],runner_sha256=hashlib.sha256((P/'run_evidence.py').read_bytes()).hexdigest(),raw_count_files=len(files),regenerated_case_ids=[0,89,90,93,96,101],raw_count_array_sha256=array_hashes,
    limitations='Regeneration and numerical agreement validate execution, not the model, industrial prevalence, universal optimality or priority over prior publications.')
(O/'AUDIT.json').write_text(json.dumps(metadata,indent=2));print(json.dumps({k:v for k,v in metadata.items() if k!='raw_count_array_sha256'},indent=2))
