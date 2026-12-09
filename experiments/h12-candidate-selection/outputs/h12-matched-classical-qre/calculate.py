"""Apply CEN2 and exact spin-complete dimension selection; solve all equal-size controls."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import sys,csv,json
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import subprocess
from collections import defaultdict
import numpy as np
from scipy.sparse.linalg import eigsh
from prepare import OUT,case,qbase,qfinite,occ,groups,pack_exact
import qre_inputs
import qre_classical_pool_controls as controls
from qre_sparse_ci import singlet_basis
from qre_candidate_selection import ranked_bundles

def run(chunk):
    design=list(csv.DictReader((OUT/'design.csv').open()))
    rows=[r for r in design if (int(r['seed'])%100-0)//5==chunk]
    assert len(rows)==80
    qre_inputs.BASE=controls.QBASE=qbase
    ev=controls.Evaluator(OUT)
    R=OUT.parent/'h12-cas-raacs-new20'
    control=json.loads((R/'ci/classical/result.json').read_text())['results'][0]['energy_Ha']
    with np.load(OUT.parent/'h12-aic-20261209/bundle/space-1.8.npz') as z:C=z['classical'];assert np.array_equal(z['B'],ev.B)
    known=set(C)|set(ev.B)
    ranked=np.unique(occ(ev.sector[ev.hci>0]))
    @lru_cache(None)
    def checked_slow(x):
        return bool(np.any(np.bitwise_count(ev.B^x)<=4))
    def inspected(ids):
        ids=np.asarray(ids,np.int64)
        fast=np.isin(occ(ids),ranked)
        return set(ids[fast])|{x for x in ids[~fast] if checked_slow(int(x))}
    refs={}; records={}; memo={}
    out=OUT/'selected';out.mkdir(exist_ok=True)
    for r in rows:
        name,ref,source,arm=r['name'],r['reference'],r['source'],r['arm'];seed=int(r['seed'])
        add=np.load(OUT/'proposals'/(name+'.npy'));assert len(add)==int(r['K'])
        if ref not in refs:
            if source=='RAACS':
                t=json.loads((R/'trials/1.8'/str(seed)/'readout.json').read_text())
                raw=set(map(int,t['counts']));valid=sum(t['counts'].values())
                with np.load(R/'ci'/str(seed)/'CEN2.npz') as z:ids=z['ids']
                E=json.loads((R/'ci'/str(seed)/'result.json').read_text())['results'][0]['energy_Ha']
            else:
                fol=qfinite/str(seed)/'10000'
                with np.load(fol/'observations.npz') as z:raw=set(z['ids']);valid=int(z['counts'].sum())
                with np.load(fol/'selection.npz') as z:ids=z['ids']
                E=json.loads((fol/'result.json').read_text())['energy_Ha']
            measured=inspected(sorted(raw-known))
            refs[ref]=(ids,E,measured,measured.intersection(ids),valid)
        pool=np.union1d(C,add)
        if arm=='source' or arm=='head-to-head' and np.array_equal(add,np.load(OUT/'proposals'/(ref+'.npy'))):
            final=refs[ref][0]
        else:
            score=ev.scores(pool)['CEN2']
            g=groups(pool);vals=dict(zip(pool,score))
            order=[v for k,v in ranked_bundles(g,vals) if sum(vals[x] for x in v)>0]
            final=np.union1d(ev.B,pack_exact(order,20000-len(ev.B)))
        assert len(final)==20000 and np.isin(ev.B,final).all() and np.isin(np.setdiff1d(final,ev.B),pool).all()
        np.save(out/(name+'.npy'),final)
        records[name]=(r,add,final)
    ids=np.unique(np.concatenate([f for _,_,f in records.values()]))
    H=ev.ci.matrix(ids).tocsr();Q=singlet_basis(ids,12)
    def solve(final):
        key=final.tobytes()
        if key not in memo:
            ix=np.searchsorted(ids,final);ham=H[ix][:,ix];q=Q[ix];q=q[:,np.unique(q.indices)]
            A=(q.T@(ham@q)).tocsr()
            w,v=eigsh(A,k=1,which='SA',tol=1e-11,v0=np.random.default_rng(76251).normal(size=A.shape[0]),ncv=48)
            E=float(w[0]);c=q@v[:,0]
            residual=float(np.linalg.norm(ham@c-E*c));assert residual<1e-8
            # Independent integral contraction for first, and then one in twenty spaces.
            if len(memo)%20==0:assert np.linalg.norm(ev.action.action(final,c,final)-E*c)<1e-8
            memo[key]=E,residual
        return memo[key]
    outputs=[]
    for name,(r,add,final) in records.items():
        refids,prevE,direct,target,valid=refs[r['reference']]
        E,residual=solve(final)
        if r['arm']=='source': assert abs(E-prevE)<1e-8
        promoted=np.intersect1d(add,final)
        tested=inspected(promoted)
        if r['arm'] in ('random','HCI-next'):assert len(tested)==len(promoted)
        z=dict(**r,valid_source_shots=valid,energy_Ha=E,gain_mHa=1000*(control-E),residual_Ha=residual,
               admitted=len(promoted),tested_admitted=len(tested),direct_tested_original=len(direct),
               direct_tested_source_target=len(target),direct_tested_in_pool=len(direct.intersection(add)),
               direct_tested_in_final=len(direct.intersection(final)),source_target_in_pool=len(target.intersection(add)),
               source_target_in_final=len(target.intersection(final)))
        outputs.append(z)
    with (OUT/f'chunk-{chunk}.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=outputs[0]);w.writeheader();w.writerows(outputs)
    print('verified',chunk,len(outputs),flush=True)

def child(i):
    with (OUT/f'chunk-{i}.log').open('w') as f:
        subprocess.run([sys.executable,'-u',__file__,str(i)],stderr=subprocess.STDOUT,stdout=f,check=True)
if __name__=='__main__':
    if len(sys.argv)>1:run(int(sys.argv[1]))
    else:
        with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(child,range(4)))
