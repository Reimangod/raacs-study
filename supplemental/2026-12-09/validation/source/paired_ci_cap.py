"""Counterfactual complete H6 runs: D_score=64 on the random streams of audited D128 runs."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import hashlib,json,sqlite3,subprocess,sys
from pathlib import Path
import numpy as np
from ci_factorial import FactorialEngine,SEEDS,SCORE_BASE,physical,write,OUTPUT,Journal,strip,Independent,load_trajectory
from analyze_ci_factorial import verify

BASE=OUTPUT/'ci-score-paired-v1'
CASE='H6_R2.2'
def run(seed):
    parent=SCORE_BASE/'runs/full/full'/CASE/str(seed)
    reference=json.loads((parent/'result.json').read_text())
    rid=reference['run_id'];folder=BASE/'runs'/str(seed);data=folder/'construction'
    if (folder/'result.json').exists():return
    cfg=dict(case=CASE,criterion='full',score_cap=64,search_cap=128,final_cap=128,seed=seed)
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/'started.json').open('x') as file:json.dump(cfg,file)
    m,h,g=physical(CASE);journal=Journal(m,data,rid,100000,ledger_path=data/'ledger.sqlite')
    try:
        engine=FactorialEngine(m,h,g,journal,data,100000,300,K=1,candidate_cap=64,criterion='full',scope='full',score_cap=64,search_cap=128)
        result=engine.run();member,=result.pop('final_members')
        counts=member['member']['observed'];final,_=engine.bundle_cache.evaluate(counts,128)
        assert sum(counts.values())+result['pilot_model_shots']==100000
        write(folder/'result.json',dict(config=cfg,run_id=rid,final_counts=counts,final=strip(final),actual_QPU_shots=0,**result))
    finally:journal.close()

def events(path):
    with sqlite3.connect(f'file:{path}/construction/draws.sqlite?mode=ro',uri=True) as db:
        return {eid:(json.loads(q),hashlib.sha256(raw).hexdigest()) for eid,q,raw in db.execute('SELECT id,request,counts FROM draws')}
def analyze():
    model=Independent(CASE);rows=[]
    for seed in SEEDS:
        parent=SCORE_BASE/'runs/full/full'/CASE/str(seed);child=BASE/'runs'/str(seed)
        x=events(parent);y=events(child);same=x.keys()&y.keys()
        # Payload contains compressed numpy archives whose zip metadata is fixed.
        assert all(x[k]==y[k] for k in same)
        six=lambda q:q['role']=='initial-HF' or (q['role'][0]=='beam-screen' and q['role'][1]<=6)
        assert {k for k,(q,_) in x.items() if six(q)}=={k for k,(q,_) in y.items() if six(q)}
        E64=verify(child,model)
        E128=json.loads((parent/'result.json').read_text())['primary']['energy_Ha']
        rows.append(dict(seed=seed,E64=E64,E128=E128,d128_minus_d64_mHa=1000*(E128-E64),
                         common_requests=len(same),common_model_shots=sum(x[k][0]['shots'] for k in same)))
    dif=np.array([r['d128_minus_d64_mHa'] for r in rows]);rng=np.random.default_rng(122121)
    write(BASE/'analysis.json',dict(rows=rows,mean_mHa=dif.mean(),median_mHa=np.median(dif),
          paired_bootstrap95_mHa=np.quantile(rng.choice(dif,(50000,len(dif))).mean(axis=1),[.025,.975]),
          positive=int(sum(dif>1e-5)),negative=int(sum(dif< -1e-5)),actual_QPU_shots=0))

if __name__=='__main__':
    if len(sys.argv)>1:run(int(sys.argv[1]))
    else:
        write(BASE/'protocol.json',dict(case=CASE,pairs=len(SEEDS),seeds=list(SEEDS),old='audited main full-rule D128 trial',
            new='D_score64, D_search128, D_final128. Separate journal, original per-trial RNG identity. Identical requests use identical random streams. Verify raw shot ledgers and all common events.',
            scope='Post-hoc causal numerical check on the original 20 parent randomizations; not an independent molecular replication.',
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
        for seed in SEEDS:
            with (BASE/f'{seed}.log').open('a') as log:
                subprocess.run([sys.executable,__file__,str(seed)],stdout=log,stderr=log,check=True)
        analyze()
