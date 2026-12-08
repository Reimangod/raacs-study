"""Audit cumulative attempted shots, rejection, observations, and candidate construction."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import hashlib
import json
import numpy as np
from qualification import ROOT,write,digest
from qre_finite_prepare import BASE,QBASE,CASE,BRANCHES,SEEDS,CHECKPOINTS
from qre_classical_pool_controls import complete_groups,Evaluator
from qre_sparse_ci import occupation_groups
from qre_candidate_selection import pack


def main():
    assert json.loads((BASE/'terminal.json').read_text())['completed']==40
    preparation=json.loads((BASE/'preparation.json').read_text());protocol=json.loads((BASE/'protocol.json').read_text())
    assert preparation['status']=='PASSED' and protocol['planned_attempts_total']==40000000
    source_hash=hashlib.sha256((ROOT/'qre_finite_sampling.py').read_bytes()).hexdigest()
    ev=Evaluator(BASE/'audit-unused')
    with np.load(QBASE/'selection-v2'/CASE/'pools.npz') as z:classical=z['classical']
    with np.load(QBASE/'inputs'/CASE/'reference.npz') as z:
        refkey='ids' if 'ids' in z.files else 'reference_ids'
        assert set(map(int,z[refkey]))<=set(map(int,ev.B))
    fixed=set(map(int,ev.B));rows=[];totals={};replayed_final_CI_selections=[]
    exact_selected={}
    for branch in BRANCHES:
        with np.load(BASE/'exact-controls'/branch/'CEN2.npz') as z:
            exact_selected[branch]=set(map(int,z['ids']))-fixed-set(map(int,classical))
        meta=next(r for r in preparation['branches'] if r['branch']==branch)
        file=BASE/'distributions'/branch/'state.npz'
        assert hashlib.sha256(file.read_bytes()).hexdigest()==meta['distribution_sha256']
        with np.load(file) as z:ids=z['ids'];probability=z['probability']
        assert np.array_equal(ids,ev.sector) and abs(probability.sum()-1)<1e-12
        branch_totals=dict(attempts=0,accepted=0,rejected=0,external_draws=0)
        for seed in SEEDS:
            folder=BASE/'runs'/branch/str(seed);result=json.loads((folder/'result.json').read_text())
            assert result['status']=='COMPLETED' and result['source_sha256']==source_hash and result['distribution_sha256']==meta['distribution_sha256']
            seed_value=int(digest(['finite-QRE-attempted-trajectory-v1',branch,seed])[:16],16)
            assert int(result['rng_seed'])==seed_value
            rng=np.random.default_rng(seed_value);cumulative=np.zeros(len(ids),np.int64);accepted=0;previous=0
            for attempted in CHECKPOINTS:
                out=folder/str(attempted);r=json.loads((out/'result.json').read_text())
                new_attempts=attempted-previous;new_accepted=int(rng.binomial(new_attempts,meta['acceptance_probability']))
                increment=rng.multinomial(new_accepted,probability);cumulative+=increment;accepted+=new_accepted
                nonzero=np.flatnonzero(cumulative);newnonzero=np.flatnonzero(increment)
                with np.load(out/'observations.npz') as z:
                    assert np.array_equal(z['ids'],ids[nonzero]) and np.array_equal(z['counts'],cumulative[nonzero])
                    assert np.array_equal(z['increment_ids'],ids[newnonzero]) and np.array_equal(z['increment_counts'],increment[newnonzero])
                assert r['new_attempts']==new_attempts and r['new_accepted']==new_accepted and r['accepted_shots']==accepted
                assert r['rejected_shots']+accepted==attempted and r['symmetry_rejected_shots']==0
                observed={int(ids[k]):int(cumulative[k]) for k in nonzero if int(ids[k]) not in fixed}
                assert len(observed)==r['distinct_external_observed'] and sum(observed.values())==r['external_draws']
                assert r['baseline_reference_hits']+r['external_draws']==accepted
                assert r['distinct_external_observed']+r['repeated_external_draws']==r['external_draws']
                # Independently replay the whole-bundle frequency greedy packing.
                groups=complete_groups(observed,12)
                order=sorted(groups.items(),key=lambda item:(-sum(observed.get(x,0) for x in item[1]),item[0]))
                expected=[]
                for _,members in order:
                    if len(expected)+len(members)<=30000:expected.extend(members)
                with np.load(out/'selection.npz') as z:quantum=z['quantum_pool'];pool=z['candidate_pool'];chosen=z['ids'];c=z['coefficients']
                assert np.array_equal(quantum,np.array(sorted(expected)))
                assert np.array_equal(pool,np.union1d(classical,quantum))
                assert len(chosen)==20000 and np.all(np.isin(ev.B,chosen)) and abs(np.linalg.norm(c)-1)<1e-10
                assert r['D']==20000 and r['independent_energy_error_Ha']<1e-9 and r['independent_residual_Ha']<1e-7 and abs(r['spin_square'])<1e-8
                assert r['reference_preparation_calls']==attempted and r['transport_generator_applications']==10*attempted
                assert r['membership_projection_executions']==(attempted if branch=='projected' else 0)
                if seed==SEEDS[0]:
                    scores=ev.scores(pool)['CEN2'];added,_=pack(occupation_groups(pool,12),dict(zip(map(int,pool),map(float,scores))),20000-len(ev.B),exact=True)
                    assert np.array_equal(chosen,np.union1d(ev.B,added))
                    independent_E=float(c@ev.action.action(chosen,c,chosen));assert abs(independent_E-r['energy_Ha'])<1e-9
                    replayed_final_CI_selections.append(dict(branch=branch,attempts=attempted,independent_energy_error=abs(independent_E-r['energy_Ha'])))
                completed=set(x for members in groups.values() for x in members)
                rows.append(dict(branch=branch,seed=seed,attempted_shots=attempted,accepted_shots=accepted,
                    quantum_pool_D=len(quantum),distinct_external=r['distinct_external_observed'],
                    ideal_selected_exclusive_D=len(exact_selected[branch]),
                    ideal_selected_exclusive_covered_before_pool_cap=len(exact_selected[branch]&completed),
                    ideal_selected_exclusive_covered_after_pool_cap=len(exact_selected[branch]&set(map(int,quantum)))))
                previous=attempted
            branch_totals['attempts']+=previous;branch_totals['accepted']+=accepted
            branch_totals['rejected']+=previous-accepted;branch_totals['external_draws']+=r['external_draws']
        assert branch_totals['attempts']==20000000;totals[branch]=branch_totals
    for component in ('reference-circuit','projector-circuit'):
        record=json.loads((BASE/component/'result.json').read_text());assert record['status']=='PASSED'
        name='reference.qpy' if component=='reference-circuit' else 'projector.qpy'
        assert hashlib.sha256((BASE/component/name).read_bytes()).hexdigest()==record['QPY_sha256']
    result=dict(status='PASSED',independent_sampling_trajectories=40,cumulative_readout_conditions=120,
        total_attempted_preparations=sum(r['attempts'] for r in totals.values()),actual_QPU_shots=0,
        totals=totals,coverage_rows=rows,recomputed_CEN2_selections=replayed_final_CI_selections,
        distribution_identity='Binomial accepted count followed by conditional multinomial is exactly the joint multinomial over reject and accepted outcomes',
        checkpoints_are_not_independent_replicates=True,reference_preparation_is_not_free=True,
        scope='Ideal-reference finite sampling; no hardware fidelity/noise or optimized-state-preparation reproduction')
    write(BASE/'audit.json',result);print(json.dumps({k:v for k,v in result.items() if k not in ('coverage_rows','recomputed_CEN2_selections')}),flush=True)


if __name__=='__main__':main()
