"""Fixed-D H12 reanalysis of exact and finite QRE proposals using the RAACS HCI baseline."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[k]='1'
import sys,json,csv
from collections import defaultdict
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.sparse.linalg import eigsh
out=Path(__file__).resolve().parent
root=out.parents[1]
sys.path.insert(0,str(root/'work/raacs-validation-20261201'))
from qualification import OUTPUT,digest
import qre_inputs
from qre_candidate_selection import pack
from qre_sparse_ci import SparseCI,singlet_basis
from audit_qre_workflow import FullSectorAction

def run(d, hf_input=False):
    case='H12_R'+d
    old=OUTPUT/'qre-full-workflow-v1'
    finite=OUTPUT/'qre-finite-sampling-v1/runs/projected'
    qre_inputs.BASE=old if d=='1.8' else OUTPUT/'h12-two-bonds-a100-v1/classical'
    qb=qre_inputs.BASE
    meta,h,g,ref,_=qre_inputs.load(case)
    base=json.loads((qb/'baseline'/case/'result.json').read_text())['energy_Ha']
    with np.load(qb/'baseline'/case/'baseline.npz') as z:
        sec,r,hci,B=z['sector_ids'],z['residual'],z['hci'],z['ids']
    with np.load(root/f'outputs/h12-aic-20261209/bundle/space-{d}.npz') as z:
        C=z['classical'];assert np.array_equal(z['B'],B) and z['energy']==base
    known=set(B)|set(C)
    assert set(ref)<=set(B)
    a=np.zeros(len(sec),np.int64);b=a.copy()
    for i in range(12):
        a|=((sec>>(23-2*i))&1)<<i;b|=((sec>>(22-2*i))&1)<<i
    labels=((a|b)<<12)|(a&b)
    def lab(ids):
        return labels[np.searchsorted(sec,ids)]
    def expand(ids):
        return sec[np.isin(labels,np.unique(lab(ids)))]
    hci_keys=set(labels[hci>0])
    def signatures(x):
        bits=[1<<i for i in range(24) if (int(x)>>i)&1]
        return (int(x)^i^j for i,j in combinations(bits,2))
    checked={s for x in B for s in signatures(x)}
    @lru_cache(maxsize=None)
    def unseen(x):
        return (x not in known and labels[np.searchsorted(sec,x)] not in hci_keys and
                not any(s in checked for s in signatures(x)))
    folder=qb/'tabulated-transport'/case
    acc=json.loads((folder/'result.json').read_text())['projection_acceptance']
    with np.load(folder/'state.npz') as z:
        assert np.array_equal(sec,z['ids']);prob=abs(z['amplitudes'])**2
    if hf_input:
        from qre_math import generator,evolve,projection_mask
        from qre_tabulated_transport import TABLE
        state=np.zeros(len(sec));state[np.searchsorted(sec,meta['hf_id'])]=1.0
        keep=projection_mask(sec,12,[0,1],[10,11])
        for step,(i,j,k,l) in enumerate(TABLE[float(d)],1):
            state=evolve(state,generator(sec,12,(i,j),(k,l)),.15)
            if step==5:
                acc=float(state[keep]@state[keep]);state[~keep]=0;state/=np.sqrt(acc)
        assert abs(float(state@state)-1)<1e-10
        prob=abs(state)**2
    def groups(ids):
        result=defaultdict(list)
        for x,key in zip(ids,lab(ids)):result[int(key)].append(int(x))
        return result
    ext=np.setdiff1d(sec[prob>0],B)
    exact_pool,_=pack(groups(expand(ext)),dict(zip(ext,prob[np.searchsorted(sec,ext)])),30000)
    if d=='1.8' and not hf_input:
        with np.load(old/'selection-v2'/case/'pools.npz') as z:
            assert np.array_equal(exact_pool,z['quantum'])
    trials=[]
    for seed in range(8100,8120):
        if d=='1.8' and not hf_input:
            with np.load(finite/str(seed)/'10000/observations.npz') as z:
                ids=z['ids'];accepted=int(z['counts'].sum())
        else:
            rng=np.random.default_rng(int(digest(['H12-HF-QRE-'+d if hf_input else 'H12-1.2-finite-QRE-v1',seed])[:16],16))
            accepted=rng.binomial(10000,acc);counts=rng.multinomial(accepted,prob/prob.sum())
            ids=sec[counts>0]
        external=np.setdiff1d(ids,B)
        qp=expand(external)
        assert len(qp)<=30000
        if d=='1.8' and not hf_input:
            with np.load(finite/str(seed)/'10000/selection.npz') as z:
                assert np.array_equal(qp,z['quantum_pool'])
        trials.append((seed,accepted,ids,qp))
    universe=np.unique(np.concatenate([B,C,exact_pool]+[x[3] for x in trials]))
    solver=SparseCI(meta,h,g,sec);H=solver.matrix(universe).tocsr();Q=singlet_basis(universe,12)
    full=FullSectorAction(meta,h,g)
    cache={}
    def energy(qp,rule):
        pool=np.union1d(C,qp); key=(pool.tobytes(),rule)
        if key in cache:return cache[key]
        ix=np.searchsorted(universe,pool);P=H[ix][:,ix]
        diag=P.diagonal();diff=base-diag;den=np.where(diff>0,1.,-1.)*np.maximum(abs(diff),1e-12)
        residual=r[np.searchsorted(sec,pool)]
        eff=residual
        if rule=='CEN2':
            a0=residual/den;a1=(residual+P@a0-diag*a0)/den
            eff=residual+P@a1-diag*a1
        vals=abs(eff)**2/abs(den)
        added,_=pack(groups(pool),dict(zip(pool,vals)),20000-len(B),exact=True)
        final=np.union1d(B,added);assert len(final)==20000
        ix=np.searchsorted(universe,final);q=Q[ix];q=q[:,np.unique(q.indices)]
        ham=H[ix][:,ix];A=(q.T@(ham@q)).tocsr()
        w,v=eigsh(A,k=1,which='SA',tol=1e-11,v0=np.random.default_rng(76251).normal(size=A.shape[0]),ncv=48)
        E=float(w[0]);c=q@v[:,0];res=np.linalg.norm(ham@c-E*c)
        assert res<1e-8
        if not cache or np.array_equal(pool,np.union1d(C,exact_pool)):
            assert np.linalg.norm(full.action(final,c,final)-E*c)<1e-8
        cache[key]=(E,set(map(int,final)));return cache[key]
    empty=np.array([],np.int64)
    control,_=energy(empty,'CEN2')
    measured=json.loads((root/f'outputs/h12-aic-20261209/cpu-{d}.json').read_text())
    assert abs(control-measured['reference']['energy_Ha'])<1e-8
    rows=[]
    for seed,accepted,raw,qp in [('exact',None,None,exact_pool)]+trials:
        outside=set() if raw is None else set(map(int,raw))-known
        new=set(x for x in outside if unseen(x))
        gains={}
        for rule in ('EN','CEN2'):
            E,final=energy(qp,rule)
            if d=='1.8' and not hf_input and rule=='CEN2' and raw is not None:
                ref_E=json.loads((finite/str(seed)/'10000/result.json').read_text())['energy_Ha']
                assert abs(E-ref_E)<1e-8
            final_ex=final-known
            row=dict(distance_A=d,seed=seed,rule=rule,accepted=accepted,
              direct=None if raw is None else len(raw),outside_retained=None if raw is None else len(outside),
              direct_HCI_unseen=None if raw is None else len(new),direct_HCI_unseen_admitted=None if raw is None else len(new&final),
              direct_outside_retained_admitted=None if raw is None else len(outside&final),
              admitted_outside_retained_with_spin_completion=len(final_ex),
              zero_residual_admitted=sum(r[np.searchsorted(sec,x)]==0 for x in final_ex),
              energy_Ha=E,gain_mHa=1000*(control-E),unseen_only_gain_mHa=None,unseen_marginal_gain_mHa=None)
            if rule=='CEN2' and raw is not None:
                Enew,_=energy(expand(np.array(sorted(new),np.int64)),rule)
                Eknown,_=energy(expand(np.array(sorted(outside-new),np.int64)),rule)
                row.update(unseen_only_gain_mHa=1000*(control-Enew),unseen_marginal_gain_mHa=1000*(Eknown-E))
            rows.append(row)
        print(d,seed,rows[-1]['gain_mHa'],flush=True)
    prefix='hf-input-qre' if hf_input else 'qre'
    with (out/f'{prefix}-{d}.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
if __name__=='__main__':run(sys.argv[1], '--hf' in sys.argv[2:])
