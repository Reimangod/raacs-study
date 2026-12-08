"""Compare proposal sources by expand/diagonalize/compress, then one SCI update.

Uses existing independent final RAACS measurements, never exact circuit support.
The common initial selected state is the first classical-pilot 20k state.
This is a controlled proposal-source experiment, not native end-to-end RAACS.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import argparse
from collections import Counter,defaultdict
import hashlib
import json
import time
import traceback
import numpy as np
from pyscf import fci
from qualification import ROOT,OUTPUT,write,digest
from h12_raacs_proposals import BASE as RBASE
from h12_iterative_classical_pilot import BASE as PBASE,QBASE,CASE
from qre_inputs import load
from qre_sparse_ci import SparseCI,occupation_groups
from qre_classical_pool_controls import complete_groups
from qre_candidate_selection import pack
from audit_qre_workflow import FullSectorAction

BASE=OUTPUT/'h12-expand-compare-v1'
SEEDS=tuple(range(7000,7020));BRANCHES=('RAACS','classical','random')


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def setup():
    m,h,g,_,_=load(CASE)
    with np.load(QBASE/'baseline'/CASE/'baseline.npz') as z:B=z['ids'];c0=z['coefficients'];sector=z['sector_ids']
    with np.load(PBASE/'rounds/1/state.npz') as z:ids=z['ids'];c=z['coefficients']
    E=json.loads((PBASE/'rounds/1/result.json').read_text())['energy_Ha']
    return m,h,g,B,c0,sector,dict(ids=ids,coefficients=c,energy_Ha=E)


def register():
    protocol=dict(case=CASE,source='20 existing native-B4 constructions, independent final counts; no resampling',
        seeds=SEEDS,branches=BRANCHES,conditions=60,common_initial_state='Classical pilot round1: D20000, protected baseline14463',
        expansion='RAACS observed complete spin bundles outside initial state; classical/random match count of each bundle size',
        classical='All initial-state direct external candidates ranked by summed squared first-order coefficient, within each size bin',
        random='Uniform complete bundles within each size bin, outside initial state',
        stages=['Diagonalize union of initial space and proposals','Protect baseline and compress by expanded-CI coefficient squared to exact D20000','One common all-core ASCI-inspired D20000 update'],
        primary='Final best variational D20000 energy including initial, compressed and continued states; intermediate larger-space energy is diagnostic only',
        paired_unit='One source construction defines a bundle-size quota for all3branches;60conditions share20sources',
        timing='Separate newly measured postprocessing CPU, audit CPU, and historical RAACS construction/full-process CPU; no exact QPU-time or contemporaneous end-to-end matching',
        random_seed_domain='H12-expand-random-v1',target_FCI_used=False,actual_QPU_shots=0,
        source_sha256=sha(ROOT/'h12_expand_compare.py'))
    if (BASE/'protocol.json').exists():assert json.loads((BASE/'protocol.json').read_text())==json.loads(json.dumps(protocol))
    else:write(BASE/'protocol.json',protocol)


def prepare():
    register()
    if (BASE/'preparation.json').exists():return
    if (BASE/'prepare-started.json').exists():raise RuntimeError('Reconcile incomplete preparation')
    write(BASE/'prepare-started.json',dict(pid=os.getpid(),unix=time.time()))
    start=time.process_time();m,h,g,B,c0,sector,current=setup();ci=SparseCI(m,h,g,sector)
    r,hci=ci.external(current);raw=sector[hci>0];groups=complete_groups(raw,12)
    pool=np.array(sorted(x for members in groups.values() for x in members),np.int64)
    d=current['energy_Ha']-ci.diagonal(pool);d=np.where(d>0,1.,-1.)*np.maximum(abs(d),1e-12)
    amplitude=r[np.searchsorted(sector,pool)]/d;scoremap=dict(zip(map(int,pool),map(float,amplitude**2)))
    bins=defaultdict(list)
    for key,ids in groups.items():bins[len(ids)].append((sum(scoremap[x] for x in ids),key,ids))
    for size in bins:bins[size].sort(key=lambda x:(-x[0],x[1]))
    classical_preparation_CPU=time.process_time()-start
    audit=FullSectorAction(m,h,g);independent=audit.action(current['ids'],current['coefficients'],sector)
    external=~np.isin(sector,current['ids']);delta=float(np.max(abs(independent[external]-r[external])));assert delta<1e-9
    universe=occupation_groups(np.setdiff1d(sector,current['ids']),12);random_bins=defaultdict(list)
    for key,ids in sorted(universe.items()):random_bins[len(ids)].append(ids)
    rows=[];source_manifest=[]
    for seed in SEEDS:
        source=RBASE/'runs/native-B4'/str(seed);record=json.loads((source/'result.json').read_text());assert record['status']=='COMPLETED'
        obs=json.loads((source/'observations.json').read_text())['final_counts']
        measured=complete_groups(map(int,obs),12);allids=np.array(sorted(x for ids in measured.values() for x in ids),np.int64)
        raacs=np.setdiff1d(allids,current['ids']);quotas=Counter(map(len,occupation_groups(raacs,12).values()))
        classical=[];random=[];rng=np.random.default_rng(int(digest(['H12-expand-random-v1',seed])[:16],16))
        for size,number in sorted(quotas.items()):
            assert len(bins[size])>=number
            classical.extend(x for _,_,ids in bins[size][:number] for x in ids)
            for j in rng.choice(len(random_bins[size]),number,replace=False):random.extend(random_bins[size][j])
        folder=BASE/'proposals'/str(seed);folder.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(folder/'pools.npz',RAACS=raacs,classical=np.array(sorted(classical),np.int64),random=np.array(sorted(random),np.int64))
        row=dict(seed=seed,added_D=len(raacs),quota_by_bundle_size=dict(quotas),
            historical_RAACS_construction_CPU_seconds=record['construction_CPU_seconds'],
            historical_RAACS_total_CPU_seconds=record['total_CPU_seconds'],model_shots=record['total_model_shots'],
            model_CNOT_applications=record['costs']['all_model_CNOT_applications'],
            pools_sha256=sha(folder/'pools.npz'))
        write(folder/'result.json',row);rows.append(row)
        for name in ('result.json','observations.json'):source_manifest.append(dict(path=str((source/name).relative_to(OUTPUT)),sha256=sha(source/name)))
    write(BASE/'preparation.json',dict(status='PASSED',classical_candidate_D=len(pool),
        classical_preparation_CPU_seconds=classical_preparation_CPU,independent_residual_error_Ha=delta,
        source_manifest=source_manifest,rows=rows,initial_state_sha256=sha(PBASE/'rounds/1/state.npz'),
        baseline_sha256=sha(QBASE/'baseline'/CASE/'baseline.npz')))
    print(json.dumps(dict(status='PREPARED',conditions=60,max_added=max(r['added_D'] for r in rows))),flush=True)


def audit_state(action,solution):
    ids,c,E=solution['ids'],solution['coefficients'],solution['energy_Ha'];hc=action.action(ids,c,ids)
    err=abs(float(c@hc)-E);res=float(np.linalg.norm(hc-E*c));s2=float(fci.spin_op.spin_square(action.vector(ids,c),12,(6,6))[0])
    assert err<1e-9 and res<1e-7 and abs(s2)<1e-8
    return dict(energy_error_Ha=err,residual_Ha=res,spin_square=s2)


def run(branch,seed):
    assert branch in BRANCHES and seed in SEEDS;register()
    folder=BASE/'runs'/branch/str(seed)
    if (folder/'result.json').exists():return
    if (folder/'started.json').exists():raise RuntimeError('Reconcile existing nonterminal condition')
    prep=json.loads((BASE/'preparation.json').read_text());assert prep['status']=='PASSED'
    proposal=next(r for r in prep['rows'] if r['seed']==seed)
    path=BASE/'proposals'/str(seed)/'pools.npz';assert sha(path)==proposal['pools_sha256']
    write(folder/'started.json',dict(pid=os.getpid(),unix=time.time()))
    start_cpu=time.process_time();start_wall=time.perf_counter()
    try:
        m,h,g,B,c0,sector,initial=setup();ci=SparseCI(m,h,g,sector)
        with np.load(path) as z:extra=z[branch]
        assert len(extra)==proposal['added_D'] and not np.intersect1d(extra,initial['ids']).size
        setup_cpu=time.process_time()-start_cpu;algorithm_cpu=setup_cpu
        astart=time.process_time();action=FullSectorAction(m,h,g);audit_cpu=time.process_time()-astart
        stages=[];best=dict(stage='initial',energy_Ha=initial['energy_Ha'],D=20000)
        def save(name,solution,elapsed_algorithm):
            nonlocal audit_cpu,best
            astart=time.process_time();checks=audit_state(action,solution);audit_cpu+=time.process_time()-astart
            np.savez_compressed(folder/f'{name}.npz',ids=solution['ids'],coefficients=solution['coefficients'])
            if name!='expanded' and solution['energy_Ha']<best['energy_Ha']:best=dict(stage=name,energy_Ha=solution['energy_Ha'],D=len(solution['ids']))
            row=dict(stage=name,energy_Ha=solution['energy_Ha'],D=len(solution['ids']),
                singlet_dimension=solution['singlet_dimension'],algorithm_CPU_seconds=elapsed_algorithm,
                validation=checks,best_final_D20000=best,state_sha256=sha(folder/f'{name}.npz'))
            stages.append(row);write(folder/'progress.json',dict(stages=stages))
        s=time.process_time();expanded=ci.solve(np.union1d(initial['ids'],extra),initial=(initial['ids'],initial['coefficients']))
        algorithm_cpu+=time.process_time()-s;assert expanded['energy_Ha']<=initial['energy_Ha']+1e-8
        save('expanded',expanded,algorithm_cpu)
        s=time.process_time();outside=~np.isin(expanded['ids'],B);ids=expanded['ids'][outside];coef=expanded['coefficients'][outside]
        keep,_=pack(occupation_groups(ids,12),dict(zip(map(int,ids),map(float,coef**2))),20000-len(B),exact=True)
        compressed=ci.solve(np.union1d(B,keep),initial=(B,c0));algorithm_cpu+=time.process_time()-s
        save('compressed',compressed,algorithm_cpu)
        s=time.process_time();r,hci=ci.external(compressed);oldextra=np.setdiff1d(compressed['ids'],B)
        groups=complete_groups(np.union1d(sector[hci>0],oldextra),12);pool=np.array(sorted(x for ids in groups.values() for x in ids),np.int64)
        den=compressed['energy_Ha']-ci.diagonal(pool);den=np.where(den>0,1.,-1.)*np.maximum(abs(den),1e-12)
        predicted=r[np.searchsorted(sector,pool)]/den;mask=~np.isin(compressed['ids'],B)
        predicted[np.searchsorted(pool,compressed['ids'][mask])]=compressed['coefficients'][mask]
        added,_=pack(groups,dict(zip(map(int,pool),map(float,predicted**2))),20000-len(B),exact=True)
        continued=ci.solve(np.union1d(B,added),initial=(B,c0));algorithm_cpu+=time.process_time()-s
        save('continued',continued,algorithm_cpu)
        assert len(compressed['ids'])==len(continued['ids'])==20000
        result=dict(status='COMPLETED',branch=branch,seed=seed,stages=stages,best_final_D20000=best,
            proposal=proposal,algorithm_CPU_seconds=algorithm_cpu,setup_CPU_seconds=setup_cpu,audit_CPU_seconds=audit_cpu,
            total_process_CPU_seconds=time.process_time()-start_cpu,total_wall_seconds=time.perf_counter()-start_wall,
            classical_proposal_generation_CPU_seconds=prep['classical_preparation_CPU_seconds'] if branch=='classical' else None,
            quantum_model_shots=proposal['model_shots'] if branch=='RAACS' else 0,actual_QPU_shots=0,
            source_sha256=sha(ROOT/'h12_expand_compare.py'),target_FCI_used=False,
            scope='One common initial selected state; matched expansion shape; reused measured proposals; historical cost accounting only')
        write(folder/'result.json',result)
        print(json.dumps(dict(branch=branch,seed=seed,best=best,CPU=algorithm_cpu)),flush=True)
    except BaseException as exc:
        write(folder/'failure.json',dict(error=repr(exc),traceback=traceback.format_exc()));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--branch',choices=BRANCHES);p.add_argument('--seed',type=int);a=p.parse_args()
    if a.prepare:prepare()
    else:run(a.branch,a.seed)
