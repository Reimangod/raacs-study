"""Audit measurement ledgers, whole-spin bundles, source identity and expanded CEN2 action."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import hashlib
import json
import sqlite3
from io import BytesIO
import numpy as np
from qualification import OUTPUT, ROOT, write
from h12_raacs_proposals import BASE as RBASE, MODES, SEEDS
from h12_proposal_comparison import BASE
from qre_classical_pool_controls import BASE as CBASE, Evaluator, complete_groups, QBASE, CASE
from h12_rich_classical import BASE as XBASE
from qre_sparse_ci import occupation_groups
from benchmark.integral_connections import _enumerate


def audit_scores():
    ev=Evaluator(CBASE/'audit-unused');rng=np.random.default_rng(20261203);rows=[]
    files=list((CBASE/'runs').glob('*/scores.npz'))+list((CBASE/'common-backend-controls').glob('*/scores.npz'))
    for p in sorted(files):
        with np.load(p) as z:
            ids=z['ids'];r=z['residual'];den=z['denominator'];saved=z['CEN2']
        diagonal=ev.action.diagonal(ids);a0=r/den
        off0=ev.action.action(ids,a0,ids)-diagonal*a0
        a1=(r+off0)/den;off1=ev.action.action(ids,a1,ids)-diagonal*a1
        indices=np.unique(np.r_[rng.choice(len(ids),24,replace=False),np.argsort(saved)[-8:]])
        errors=[]
        for index in indices:
            raw=ids[index]
            external,couplings,_=_enumerate(np.uint64(raw),ev.m['n_qubits'],ev.h,ev.g,ev.m['core_energy'],1e-12)
            positions=np.searchsorted(ids,external);keep=positions<len(ids)
            keep[keep]&=ids[positions[keep]]==external[keep]
            action0=float(couplings[keep]@a0[positions[keep]])
            action1=float(couplings[keep]@a1[positions[keep]])
            predicted=abs(r[index]+action1)**2/abs(den[index])
            errors.append([abs(action0-off0[index]),abs(action1-off1[index]),abs(predicted-saved[index])])
        maximum=np.max(errors,axis=0)
        assert max(maximum)<1e-10
        rows.append(dict(path=str(p.relative_to(OUTPUT)),candidate_D=len(ids),checked_rows=len(indices),
            max_offdiagonal_a0_error_Ha=maximum[0],max_offdiagonal_a1_error_Ha=maximum[1],max_CEN2_error_Ha=maximum[2]))
    assert len(rows)==6
    write(CBASE/'independent-row-audit.json',dict(status='PASSED',checks=rows,
        method='Slater-Condon exhaustive connected-row enumeration against full-sector PySCF action; includes random and largest-score rows'))
    return rows


def main():
    score_rows=audit_scores()
    terminal=json.loads((RBASE/'terminal.json').read_text());assert terminal['completed']==40 and terminal['failed']==0
    expected_sources=hashlib.sha256((ROOT/'h12_raacs_proposals.py').read_bytes()).hexdigest()
    draws=0;allshots=0;maxparity=0.;source_rows=[]
    for mode in MODES:
        for seed in SEEDS:
            folder=RBASE/'runs'/mode/str(seed);d=json.loads((folder/'result.json').read_text())
            assert d['status']=='COMPLETED' and d['source_sha256']==expected_sources
            assert d['actual_QPU_shots']==0 and d['total_model_shots']==100000
            conn=sqlite3.connect(f'file:{folder/"draws.sqlite"}?mode=ro&immutable=1',uri=True)
            count=0;shots=0;cnot=0
            for request,blob,metadata in conn.execute('SELECT request,counts,metadata FROM draws'):
                request=json.loads(request);metadata=json.loads(metadata)
                with np.load(BytesIO(blob)) as z:
                    assert len(z['ids'])==len(z['counts']) and len(set(z['ids']))==len(z['ids'])
                    assert np.all(z['counts']>0) and np.sum(z['counts'])==request['shots']
                assert metadata['actual_raw_model_shots']==request['shots']
                shots+=request['shots'];count+=1;cnot+=request['shots']*metadata['sampling_resources']['cnot_count']
            conn.close()
            assert shots==100000 and count==d['costs']['draws'] and cnot==d['costs']['all_model_CNOT_applications']
            observations=json.loads((folder/'observations.json').read_text())
            assert sum(observations['construction_archive'].values())==d['pilot_model_shots']
            assert observations['final_balancing']['source_observations']==d['raw_final_shots']
            assert sum(observations['final_counts'].values())==observations['final_balancing']['used_existing_observations']
            assert d['raw_final_shots']+d['pilot_model_shots']==shots
            maxparity=max(maxparity,max(m['parity']['probability_error'] for m in d['members']))
            draws+=count;allshots+=shots
            source_rows.append(dict(mode=mode,seed=seed,draws=count,shots=shots,completed_depth=d['completed_depth'],stop=d['construction_stop_reason']))
    comparison_rows=[]
    with np.load(QBASE/'baseline'/CASE/'baseline.npz') as z:protected=z['ids']
    with np.load(QBASE/'selection-v2'/CASE/'pools.npz') as z:classical=z['classical']
    known=set(map(int,protected))|set(map(int,classical))
    for mode,seed,random in [(m,s,False) for m in MODES for s in SEEDS]+[('native-B4',s,True) for s in SEEDS]:
        label=mode+('-random' if random else '');folder=BASE/'runs'/label/str(seed)
        d=json.loads((folder/'result.json').read_text());assert d['status']=='COMPLETED'
        source=RBASE/'runs'/mode/str(seed)/'result.json'
        assert d['proposal']['source_sha256']==hashlib.sha256(source.read_bytes()).hexdigest()
        with np.load(folder/'proposal.npz') as z:pool=z['pool'];exclusive=z['exclusive'];real=z['real_RAACS_exclusive']
        observations=json.loads((source.parent/'observations.json').read_text())['final_counts']
        groups=complete_groups(map(int,observations),12)
        expected=np.array(sorted(set(x for members in groups.values() for x in members)-known),np.int64)
        assert np.array_equal(real,expected) and not (set(map(int,exclusive))&known)
        assert np.array_equal(pool,np.union1d(classical,exclusive))
        if not random:assert np.array_equal(real,exclusive)
        assert len(pool)==30000+len(exclusive) and not np.setdiff1d(exclusive,pool).size
        if random:
            assert sorted(map(len,occupation_groups(exclusive,12).values()))==sorted(map(len,occupation_groups(real,12).values()))
        for row in d['results']:
            assert row['D']==20000
            if not d['exact_identical_pool_reuses_audited_classical_solution']:
                assert row['independent_energy_error_Ha']<1e-9 and row['independent_residual_Ha']<1e-7 and abs(row['spin_square'])<1e-8
                with np.load(folder/'ci/union'/f"{row['rule']}.npz") as z:chosen=z['ids']
                assert len(chosen)==20000 and np.all(np.isin(protected,chosen))
                assert len(np.intersect1d(chosen,exclusive))==row['selected_exclusive_D']
        comparison_rows.append(dict(label=label,seed=seed,exclusive_D=len(exclusive),rules=[r['rule'] for r in d['results']]))
    assert len(comparison_rows)==60
    rich=json.loads((XBASE/'terminal.json').read_text());assert rich['completed']==40
    with np.load(CBASE/'runs/pool-all-direct/scores.npz') as z:richpool=z['ids']
    richknown=set(map(int,protected))|set(map(int,richpool))
    for row in rich['results']:
        source=RBASE/'runs'/row['mode']/str(row['seed'])/'result.json'
        assert hashlib.sha256(source.read_bytes()).hexdigest()==row['source_sha256']
        observations=json.loads((source.parent/'observations.json').read_text())['final_counts']
        groups=complete_groups(map(int,observations),12)
        exclusive=np.array(sorted(set(x for members in groups.values() for x in members)-richknown),np.int64)
        assert len(exclusive)==row['exclusive_to_full_direct_pool_D']
        assert row['D']==20000 and row['independent_energy_error_Ha']<1e-9 and row['independent_residual_Ha']<1e-7 and abs(row['spin_square'])<1e-8
        if row['exact_identical_pool_reuse']:assert len(exclusive)==0
        else:
            path=XBASE/'ci'/f"{row['mode']}-{row['seed']}"
            with np.load(path/'scores.npz') as z:assert np.array_equal(z['ids'],np.union1d(richpool,exclusive))
            with np.load(path/'CEN2.npz') as z:chosen=z['ids']
            assert len(chosen)==20000 and np.all(np.isin(protected,chosen))
            assert len(np.intersect1d(chosen,exclusive))==row['selected_exclusive_D']
    failed_shots=0;failed_draws=0
    for p in (RBASE/'failed-attempts').glob('*/*/draws.sqlite'):
        mode,seed=p.parts[-3],p.parts[-2]
        previous=sqlite3.connect(f'file:{p}?mode=ro&immutable=1',uri=True)
        current=sqlite3.connect(f'file:{RBASE/"runs"/mode/seed/"draws.sqlite"}?mode=ro&immutable=1',uri=True)
        for eid,request,blob in previous.execute('SELECT id,request,counts FROM draws'):
            new=current.execute('SELECT request,counts FROM draws WHERE id=?',(eid,)).fetchone()
            assert new is not None and json.loads(new[0])==json.loads(request)
            with np.load(BytesIO(blob)) as oldz,np.load(BytesIO(new[1])) as newz:
                assert np.array_equal(oldz['ids'],newz['ids']) and np.array_equal(oldz['counts'],newz['counts'])
            failed_shots+=json.loads(request)['shots'];failed_draws+=1
        previous.close();current.close()
    write(BASE/'audit.json',dict(status='PASSED',new_constructions=40,postprocessing_conditions=60,
        modeled_shots_in_successful_constructions=allshots,journal_draws=draws,max_compiled_circuit_probability_error=maxparity,
        actual_QPU_shots=0,sources=source_rows,comparisons=comparison_rows,independent_classical_score_audits=score_rows,
        rich_classical_postprocessing_conditions=40,
        failed_infrastructure_model_shots=failed_shots,failed_infrastructure_draws=failed_draws,
        failed_draws_exactly_match_reconstructed_trial_prefixes=True,
        infrastructure_failures='Preserved in h12-raacs-proposals-v1 and v2/failed-attempts; excluded from scientific trial counts and separately costed',
        scope='One geometry, fixed-baseline augmentation; no resource-matched superiority claim'))
    print(json.dumps(dict(status='PASSED',constructions=40,comparisons=60,draws=draws,modeled_shots=allshots)))


if __name__=='__main__':main()
