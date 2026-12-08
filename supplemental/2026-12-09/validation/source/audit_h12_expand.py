"""Verify proposal matching, expansion/compression and all saved energies."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from collections import Counter,defaultdict
import json
import numpy as np
from qualification import ROOT,OUTPUT,write,digest
from h12_expand_compare import BASE,RBASE,PBASE,QBASE,CASE,SEEDS,BRANCHES,setup,sha
from qre_sparse_ci import SparseCI,occupation_groups
from qre_classical_pool_controls import complete_groups
from qre_candidate_selection import pack
from audit_qre_workflow import FullSectorAction
from audit_report_h12_iterative_pilot import independent_packing


def main():
    terminal=json.loads((BASE/'terminal.json').read_text());assert terminal['completed']==terminal['expected']==60
    assert json.loads((BASE/'classical-timing/terminal.json').read_text())['timing_repetitions']==3
    protocol=json.loads((BASE/'protocol.json').read_text());assert protocol['source_sha256']==sha(ROOT/'h12_expand_compare.py')
    prep=json.loads((BASE/'preparation.json').read_text());assert prep['status']=='PASSED'
    assert sha(PBASE/'rounds/1/state.npz')==prep['initial_state_sha256']
    assert sha(QBASE/'baseline'/CASE/'baseline.npz')==prep['baseline_sha256']
    for record in prep['source_manifest']:assert sha(OUTPUT/record['path'])==record['sha256']
    m,h,g,B,c0,sector,initial=setup();ci=SparseCI(m,h,g,sector);action=FullSectorAction(m,h,g)
    r,hci=ci.external(initial);groups=complete_groups(sector[hci>0],12);pool=np.array(sorted(x for v in groups.values() for x in v),np.int64)
    den=initial['energy_Ha']-ci.diagonal(pool);den=np.where(den>0,1.,-1.)*np.maximum(abs(den),1e-12)
    amplitude=r[np.searchsorted(sector,pool)]/den;weights=dict(zip(map(int,pool),map(float,amplitude**2)))
    bins=defaultdict(list)
    for key,ids in groups.items():bins[len(ids)].append((sum(weights[x] for x in ids),key,ids))
    for size in bins:bins[size].sort(key=lambda item:(-item[0],item[1]))
    random_bins=defaultdict(list)
    for key,ids in sorted(occupation_groups(np.setdiff1d(sector,initial['ids']),12).items()):random_bins[len(ids)].append(ids)
    rows=[];selection_replays=[]
    for seed in SEEDS:
        row=next(r for r in prep['rows'] if r['seed']==seed);p=BASE/'proposals'/str(seed)/'pools.npz'
        assert sha(p)==row['pools_sha256']
        obs=json.loads((RBASE/'runs/native-B4'/str(seed)/'observations.json').read_text())['final_counts']
        observed=complete_groups(map(int,obs),12);q=np.setdiff1d(np.array(sorted(x for v in observed.values() for x in v),np.int64),initial['ids'])
        quotas=Counter(map(len,occupation_groups(q,12).values()));classical=[];random=[]
        rng=np.random.default_rng(int(digest(['H12-expand-random-v1',seed])[:16],16))
        for size,number in sorted(quotas.items()):
            classical.extend(x for _,_,ids in bins[size][:number] for x in ids)
            for j in rng.choice(len(random_bins[size]),number,replace=False):random.extend(random_bins[size][j])
        expected=dict(RAACS=q,classical=np.array(sorted(classical),np.int64),random=np.array(sorted(random),np.int64))
        for branch in BRANCHES:
            with np.load(p) as z:extra=z[branch]
            assert np.array_equal(extra,expected[branch]) and Counter(map(len,occupation_groups(extra,12).values()))==quotas
            folder=BASE/'runs'/branch/str(seed);result=json.loads((folder/'result.json').read_text())
            assert result['status']=='COMPLETED' and result['source_sha256']==protocol['source_sha256']
            assert result['quantum_model_shots']==(100000 if branch=='RAACS' else 0)
            assert result['actual_QPU_shots']==0 and not result['target_FCI_used']
            previous_CPU=0;best=initial['energy_Ha'];solutions={}
            for stage in result['stages']:
                path=folder/f"{stage['stage']}.npz";assert sha(path)==stage['state_sha256']
                with np.load(path) as z:ids=z['ids'];c=z['coefficients']
                assert np.all(np.isin(B,ids)) and abs(np.linalg.norm(c)-1)<1e-10
                assert stage['algorithm_CPU_seconds']>previous_CPU;previous_CPU=stage['algorithm_CPU_seconds']
                assert len(ids)==(20000+len(extra) if stage['stage']=='expanded' else 20000)
                hc=action.action(ids,c,ids);energy=float(c@hc);residual=float(np.linalg.norm(hc-energy*c))
                assert abs(energy-stage['energy_Ha'])<1e-9 and residual<1e-7
                assert abs(stage['validation']['spin_square'])<1e-8
                if stage['stage']!='expanded':best=min(best,energy)
                assert abs(best-stage['best_final_D20000']['energy_Ha'])<1e-9
                rows.append(dict(branch=branch,seed=seed,stage=stage['stage'],energy_error_Ha=abs(energy-stage['energy_Ha']),residual_Ha=residual))
                solutions[stage['stage']]=dict(ids=ids,coefficients=c,energy_Ha=energy)
            expanded=solutions['expanded'];compressed=solutions['compressed'];continued=solutions['continued']
            assert np.array_equal(expanded['ids'],np.union1d(initial['ids'],extra))
            assert expanded['energy_Ha']<=initial['energy_Ha']+1e-8 and compressed['energy_Ha']>=expanded['energy_Ha']-1e-8
            mask=~np.isin(expanded['ids'],B)
            chosen=independent_packing(expanded['ids'][mask],expanded['coefficients'][mask],20000-len(B))
            assert np.array_equal(compressed['ids'],np.union1d(B,chosen))
            if seed==SEEDS[0]:
                rr,hh=ci.external(compressed);gg=complete_groups(np.union1d(sector[hh>0],np.setdiff1d(compressed['ids'],B)),12)
                pp=np.array(sorted(x for v in gg.values() for x in v),np.int64)
                dd=compressed['energy_Ha']-ci.diagonal(pp);dd=np.where(dd>0,1.,-1.)*np.maximum(abs(dd),1e-12)
                predicted=rr[np.searchsorted(sector,pp)]/dd;mask=~np.isin(compressed['ids'],B)
                predicted[np.searchsorted(pp,compressed['ids'][mask])]=compressed['coefficients'][mask]
                chosen=independent_packing(pp,predicted,20000-len(B));assert np.array_equal(continued['ids'],np.union1d(B,chosen))
                selection_replays.append(dict(branch=branch,seed=seed))
            assert abs(best-result['best_final_D20000']['energy_Ha'])<1e-9
    timing=[];reference_ids={};reference_energies={}
    for repeat in range(3):
        folder=BASE/'classical-timing'/str(repeat);rr=json.loads((folder/'result.json').read_text())
        assert rr['status']=='COMPLETED' and rr['source_sha256']==sha(ROOT/'h12_classical_timing.py')
        for row in rr['rows']:
            path=folder/f"state-{row['step']}.npz";assert sha(path)==row['state_sha256']
            with np.load(path) as z:ids=z['ids'];c=z['coefficients']
            assert len(ids)==20000 and np.all(np.isin(B,ids)) and abs(np.linalg.norm(c)-1)<1e-10
            if repeat==0:
                hc=action.action(ids,c,ids);assert abs(float(c@hc)-row['energy_Ha'])<1e-9
                reference_ids[row['step']]=ids;reference_energies[row['step']]=row['energy_Ha']
            else:
                assert np.array_equal(ids,reference_ids[row['step']]) and abs(row['energy_Ha']-reference_energies[row['step']])<1e-9
        timing.append(dict(repeat=repeat,CI_updates=len(rr['rows']),algorithm_CPU_seconds=rr['algorithm_CPU_seconds'],stop=rr['stop']))
    report=dict(status='PASSED',source_constructions_reused=20,new_constructions=0,proposal_conditions=60,
        independently_rechecked_energies=len(rows),all_compressions_replayed=True,continued_selections_replayed=selection_replays,
        timing_repetitions=timing,checks=rows,actual_QPU_shots=0,
        scope='Matched expansion shape; historical proposal-cost accounting; not matched QPU runtime or all-method resource superiority')
    write(BASE/'audit.json',report);print(json.dumps({k:v for k,v in report.items() if k!='checks'}),flush=True)


if __name__=='__main__':main()
