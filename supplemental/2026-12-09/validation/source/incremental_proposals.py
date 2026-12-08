"""Posthoc incremental utility of measured RAACS proposals at a fixed baseline.

This reuses paid observations from old circuits, not a new QRE implementation.
All classical one-hop connections are enumerated before any pool capacity.
EN and published CEN2 rerank complete spin bundles in a single final pass.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,hashlib,time,csv
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import numpy as np
from qualification import OUTPUT,physical,write,digest
from classical_controls import Solver,spin_complete,populations,product_ids,strip

def bundles(ids,n):
    groups=defaultdict(list)
    for x in sorted(set(ids)):
        a,b=populations(x,n);groups[(a|b,a&b)].append(x)
    return dict(groups)

def pack(groups,scores,cap):
    selected=[]
    for key,ids in sorted(groups.items(),key=lambda kv:(-sum(scores.get(x,0.) for x in kv[1]),kv[0])):
        weight=sum(scores.get(x,0.) for x in ids)
        if weight>1e-16 and len(selected)+len(ids)<=cap:selected.extend(ids)
    return sorted(selected)

def rank_scores(H,r,E,rule):
    raw=E-np.diag(H)
    den=np.where(raw>0,1.,-1.)*np.maximum(abs(raw),1e-12)
    if rule=='EN':effective=r
    elif rule=='CEN2':
        off=H-np.diag(np.diag(H));a0=r/den;a1=(r+off@a0)/den;effective=r+off@a1
    else:raise ValueError(rule)
    return abs(effective)**2/abs(den)

def qualify():
    H=np.array([[2.,.2,0],[.2,3.,.3],[0,.3,4.]])
    r=np.array([.1,0,0]);result=rank_scores(H,r,0,'CEN2')
    # The third candidate receives two candidate-candidate propagation steps.
    expected=np.array([(.1+.2*.2*.1/(2*3))**2/2,(-.2*.1/2)**2/3,(.3*.2*.1/(3*2))**2/4])
    assert np.max(abs(result-expected))<1e-16 and rank_scores(H,r,0,'EN')[2]==0
    rng=np.random.default_rng(202612062);maxdiff=0.
    for _ in range(30):
        H=rng.normal(size=(12,12));H=(H+H.T)/2;r=rng.normal(size=12);E=-4.
        den=np.array([(1 if E-H[i,i]>0 else -1)*max(abs(E-H[i,i]),1e-12) for i in range(12)])
        a0=r/den;a1=np.array([(r[i]+sum(H[i,j]*a0[j] for j in range(12) if j!=i))/den[i] for i in range(12)])
        eff=np.array([r[i]+sum(H[i,j]*a1[j] for j in range(12) if j!=i) for i in range(12)])
        maxdiff=max(maxdiff,float(max(abs(rank_scores(H,r,E,'CEN2')-abs(eff)**2/abs(den)))))
    assert maxdiff<1e-10
    return dict(status='PASSED',three_step_chain=True,independent_scalar_recurrences=30,max_difference=maxdiff)

def main():
    root=OUTPUT/'incremental-proposals-v1';root.mkdir(exist_ok=True)
    if (root/'results.json').exists():raise RuntimeError('Already terminal')
    protocol=dict(cases=['BeH2_R2.5','H6_R2.2'],seeds=list(range(120510,120520)),final_D_caps=[32,64,128],
        classical_pool_caps=[32,128,'all'],ranking=['EN','CEN2'],baseline='previous deterministic EN-sum greedy D16, frozen coefficients',
        source='bank-budget free joint-K4 final paid samples, no reoptimization for the baseline',
        branches=['classical','measured_only','union','classical_plus_random'],
        pool_construction='Classical HCI bundle ranking; all direct connections before capacity. Measured pool all observed complete spin bundles excluding baseline.',
        random='Uniform whole-bundle selection within each bundle-size stratum, matching measured bundle count and determinant cardinality exactly; not uniform individual determinant sampling.',
        selection='single pass sum of EN or CEN2 scores per spin bundle, skip nonfitting or score<=1e-16; preserve baseline, no quota reserved for measured proposals',
        CEN2_source='https://arxiv.org/html/2611.12672v1 equations S7-S10; signed denominator magnitude floor1e-12',
        actual_QPU_shots=0,new_circuit_constructions=0,comparison_scope='posthoc incremental value of existing measured pools; not original QRE benchmark',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    write(root/'protocol.json',protocol);write(root/'qualification.json',qualify())
    baselines=json.loads((OUTPUT/'classical-spin-budget/results.json').read_text())['results']
    refs={r['case']:r['reference_energy_Ha'] for r in json.loads((OUTPUT/'qualification/summary.json').read_text())['cases']}
    rows=[];sources=[];baseline_info=[];selection_cache={};t=time.perf_counter()
    for case in protocol['cases']:
        m,h,g=physical(case);solver=Solver(m,h,g);backend=solver.backend
        old=next(r for r in baselines if r['case']==case and r['D_cap']==16 and r['criterion']=='en_energy_importance' and not r['per_determinant'])
        base=solver.solve(old['final']['ids']);B=set(base['ids']);ext=solver.diagnostics(base)
        assert abs(base['energy_Ha']-old['final']['energy_Ha'])<1e-10
        direct=spin_complete(list(ext['ids']),m['norb']);direct=sorted(set(direct)-B)
        hci=dict(zip(map(int,ext['ids']),map(float,ext['hci_importance'])))
        classical={str(cap):(direct if cap=='all' else pack(bundles(direct,m['norb']),hci,cap)) for cap in protocol['classical_pool_caps']}
        strings=[sum(1<<i for i in c) for c in combinations(range(m['norb']),m['nalpha'])]
        sector=product_ids(strings,m['norb']);universe=bundles(set(sector)-B,m['norb']);by_size=defaultdict(list)
        for key,group in universe.items():by_size[len(group)].append(key)
        baseline_info.append(dict(case=case,baseline=strip(base),direct_connection_pool=len(direct),classical_pool_sizes={k:len(v) for k,v in classical.items()}))
        for seed in protocol['seeds']:
            folder=OUTPUT/'bank-budget/runs/free/joint-K4'/case/str(seed)
            counts=json.loads((folder/'independent-final.json').read_text())['counts'];measured=sorted(set(spin_complete([int(x) for x in counts],m['norb']))-B)
            mg=bundles(measured,m['norb']);need=defaultdict(int)
            for group in mg.values():need[len(group)]+=1
            rng=np.random.default_rng(int(digest(['incremental-random',case,seed])[:16],16));random_pool=[]
            for size,num in sorted(need.items()):
                chosen=rng.choice(len(by_size[size]),num,replace=False)
                for i in chosen:random_pool.extend(universe[by_size[size][i]])
            assert len(random_pool)==len(measured) and len(set(random_pool))==len(measured)
            sources.append(dict(case=case,seed=seed,path=str(folder.relative_to(OUTPUT)),
                counts_sha256=hashlib.sha256((folder/'independent-final.json').read_bytes()).hexdigest()))
            for pool_cap,Hids in classical.items():
                Hset=set(Hids);Qset=set(measured)
                pools=dict(classical=Hset,measured_only=Qset,union=Hset|Qset,classical_plus_random=Hset|set(random_pool))
                for branch,pool in pools.items():
                    ids=sorted(pool-B);groups=bundles(ids,m['norb']);Hpp=backend.matrix(ids,ids);residual=backend.matrix(ids,base['ids'])@base['coefficients']
                    for rule in protocol['ranking']:
                        values=rank_scores(Hpp,residual,base['energy_Ha'],rule);scores=dict(zip(ids,map(float,values)))
                        for D in protocol['final_D_caps']:
                            added=pack(groups,scores,D-len(B));selected=sorted(B|set(added));key=(case,tuple(selected))
                            if key not in selection_cache:selection_cache[key]=strip(solver.solve(selected))
                            sol=selection_cache[key];assert sol['actual_d']<=D and sol['energy_Ha']>=refs[case]-1e-8
                            assert spin_complete(selected,m['norb'])==selected
                            zero={x for x,v in zip(ids,residual) if abs(v)<1e-12}
                            rows.append(dict(case=case,seed=seed,pool_cap=pool_cap,D_cap=D,rule=rule,branch=branch,
                                baseline_d=len(B),classical_pool_d=len(Hset),measured_pool_d=len(Qset),pool_d=len(ids),
                                measured_exclusive_pool_d=len(Qset-Hset),selected_measured_exclusive=len(set(added)&(Qset-Hset)),
                                selected_exclusive_zero_residual=len(set(added)&(Qset-Hset)&zero),
                                actual_d=sol['actual_d'],singlet_dimension=sol['singlet_dimension'],energy_Ha=sol['energy_Ha'],
                                error_mHa=1000*(sol['energy_Ha']-refs[case]),baseline_gain_mHa=1000*(base['energy_Ha']-sol['energy_Ha']),
                                ids=selected,score_pool_H_entries=len(ids)**2+len(ids)*len(B)))
        print(json.dumps(dict(case=case,rows=len(rows),unique_selected_spaces=len(selection_cache))),flush=True)
    write(root/'results.json',dict(status='COMPLETED',protocol=protocol,baselines=baseline_info,sources=sources,rows=rows,
        unique_CI_spaces=len(selection_cache),wall_seconds=time.perf_counter()-t,
        scope='Repeated classical rows share fixed pools and baseline; do not treat them as independent classical replicates. Total caps, actual D can differ.'))
    with (root/'trials.csv').open('w') as f:
        flat=[{k:v for k,v in r.items() if k!='ids'} for r in rows];w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
    print(json.dumps(dict(status='COMPLETED',readouts=len(rows),new_constructions=0)),flush=True)

if __name__=='__main__':main()
