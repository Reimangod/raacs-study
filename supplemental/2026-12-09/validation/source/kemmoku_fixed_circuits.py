"""Isolate Kemmoku et al. Eqs 15–20 on previously measured RAACS circuits."""
from qualification import OUTPUT,physical,write,digest,np
from spin_budget import Cache
from raacsnext.sampler import balanced_counts
from scipy.linalg import eigh
from collections import defaultdict
from threadpoolctl import threadpool_limits
from pathlib import Path
import json,hashlib,sys
DIR=OUTPUT/'published-controls-audit-v1'
SPEC=dict(source='arXiv:2604.09756v1 Sec II.3 Eqs 15–20 local refinement only',systems=['BeH2_R2.5','H6_R2.2'],
    sample='all 80 previously verified joint-K2/K4, D128 runs; 20 seeds per system and K; pools of 64 candidate evaluations and 100000 simulator shots',
    per_circuit='identical archived final histograms and D128 spin-completed singlet ground states; no GQE/Transformer training',
    support='union of determinants in component CI calculation spaces, including spin completion and zero coefficient coordinates',
    rank='compare mixed CI coefficient squared to balanced measured frequency on identical union, equal deterministic tie by determinant ID at 1e-14',
    caps=[16,64,128],matrix='whiten overlap discarding eigenvalues below 1e-10; solve projected H; require unique lowest root in retained span',
    final='take first min(cap,union size) determinants, diagonalize physical H within their strict singlet subspace; identical final determinant count, report singlet dimensions',
    sensitivity='compare also to native RAACS frequency selection with complete spin groups; different allowed spaces; strict singlet throughout',
    endpoint='paired differences within identical bank; descriptive exploratory mean and paired 95% seed bootstrap by molecule and K; no paper-to-paper speed or total GQE performance claim')
def calculate_trial(record,cache,with_ids=False):
    cfg=record['config']; ms=record['final_members'];hist=[{int(k):v for k,v in r['observed'].items()} for r in ms]
    assert all(sum(h.values())==r['final_shots'] for r,h in zip(ms,hist))
    pooled,_=balanced_counts(hist,int(digest([cfg,'primary','balance'])[:16],16))
    assert abs(cache.evaluate(pooled,128)[0]['energy_Ha']-record['primary']['energy_Ha'])<1e-9
    local=[cache.evaluate(h,128)[0] for h in hist]
    ids=sorted(set().union(*(s['ids'] for s in local)))
    positions={x:i for i,x in enumerate(ids)}
    V=np.zeros((len(ids),len(local)))
    for j,sol in enumerate(local):
        V[[positions[i] for i in sol['ids']],j]=sol['coefficients']
    H=cache.solver.backend.matrix(ids,ids)
    w,U=eigh(V.T@V); mask=w>1e-10
    X=V@(U[:,mask]/np.sqrt(w[mask]))
    assert np.max(abs(X.T@X-np.eye(X.shape[1])))<1e-8
    E,C=eigh(X.T@H@X)
    assert len(E)==1 or E[1]-E[0]>1e-9
    state=X@C[:,0]
    assert abs(state@H@state-E[0])<1e-8 and E[0]<=min(s['energy_Ha'] for s in local)+1e-8
    order1=sorted(ids,key=lambda x:(-round(float(state[positions[x]]**2),14),x))
    order2=sorted(ids,key=lambda x:(-pooled.get(x,0),x))
    results=[]
    for cap in SPEC['caps']:
        def solve(order):
            key=tuple(sorted(order[:cap]))
            if key not in cache.cache:cache.cache[key]=cache.solver.solve(key)
            return cache.cache[key]
        a,b=solve(order1),solve(order2);native,_=cache.evaluate(pooled,cap)
        assert a['actual_d']==b['actual_d']
        if len(ids)<=cap:assert abs(a['energy_Ha']-b['energy_Ha'])<1e-9
        results.append(dict(cap=cap,actual_D=a['actual_d'],rank=int(mask.sum()),union_size=len(ids),singlet_mix=a['singlet_dimension'],
               singlet_frequency=b['singlet_dimension'],mix_Ha=a['energy_Ha'],frequency_Ha=b['energy_Ha'],native_D=native['actual_d'],
               native_Ha=native['energy_Ha'],mixed_before_truncation_Ha=float(E[0]),tied_at_frequency_boundary=(len(ids)>cap and pooled.get(order2[cap-1],0)==pooled.get(order2[cap],0))))
        if with_ids and cap==16:
            results[-1].update(mix_ids=a['ids'],frequency_ids=b['ids'])
    return results
def main():
    rows=[]
    for case in SPEC['systems']:
        meta,h,g=physical(case);cache=Cache(meta,h,g)
        for k in [2,4]:
            for seed in range(120900,120920):
                p=OUTPUT/f'bank-d128-v1/runs/{case}/joint-{k}/{seed}/result.json'
                rec=json.loads(p.read_text())
                assert (rec['config']['case'],rec['config']['seed'],rec['config']['K'])==(case,seed,k)
                for r in calculate_trial(rec,cache):
                    rows.append(dict(case=case,K=k,seed=seed,input_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),**r))
    assert len(rows)==240
    rng=np.random.default_rng(1211827);summary=[]
    for case in SPEC['systems']:
        for k in (2,4):
            for d in SPEC['caps']:
                g=[r for r in rows if (r['case'],r['K'],r['cap'])==(case,k,d)]
                dif=np.array([(r['mix_Ha']-r['frequency_Ha'])*1000 for r in g])
                dif2=np.array([(r['mix_Ha']-r['native_Ha'])*1000 for r in g])
                summary.append(dict(case=case,K=k,cap=d,mean_mix_minus_freq_mHa=float(dif.mean()),interval=np.quantile(rng.choice(dif,(20000,20)).mean(axis=1),[.025,.975]).tolist(),
                    improved=int((dif<-1e-5).sum()),tied=int((abs(dif)<=1e-5).sum()),worse=int((dif>1e-5).sum()),
                    truncated=sum(r['union_size']>d for r in g),mean_mix_minus_native_mHa=float(dif2.mean()),same_singlet_dimension=sum(r['singlet_mix']==r['singlet_frequency'] for r in g)))
    write(DIR/'kemmoku-local-refinement.json',dict(rows=rows,summary=summary,new_shots=0,new_circuit_constructions=0))
if __name__=='__main__':
    if '--register' in sys.argv:
        (DIR/'kemmoku-protocol.json').write_text(json.dumps(SPEC,indent=2))
    else:
        assert json.loads((DIR/'kemmoku-protocol.json').read_text())==SPEC
        with threadpool_limits(limits=1):main()
