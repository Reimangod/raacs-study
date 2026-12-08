"""Prepare projected/unprojected exact distributions with the same CAS reference."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import hashlib
import json
import time
import numpy as np
from qualification import ROOT,OUTPUT,write
from qre_inputs import BASE as QBASE,load
from qre_math import sector_ids,generator,evolve,projection_mask
from qre_tabulated_transport import singlet_residual
from qre_candidate_selection import pack
from qre_classical_pool_controls import complete_groups,Evaluator

BASE=OUTPUT/'qre-finite-sampling-v1'
CASE='H12_R1.8'
BRANCHES=('projected','unprojected')
SEEDS=tuple(range(8100,8120))
CHECKPOINTS=(10000,100000,1000000)


def prepare():
    if (BASE/'preparation.json').exists():return json.loads((BASE/'preparation.json').read_text())
    if (BASE/'prepare-started.json').exists():raise RuntimeError('Reconcile unfinished preparation')
    m,h,g,refids,refc=load(CASE);ranking=json.loads((QBASE/'generator-ranking'/CASE/'result.json').read_text())
    write(BASE/'prepare-started.json',dict(pid=os.getpid(),unix=time.time()))
    ids=sector_ids(12,6,6);initial=np.zeros(len(ids));initial[np.searchsorted(ids,refids)]=refc
    states={branch:initial.copy() for branch in BRANCHES};mask=projection_mask(ids,12,[0,1],[10,11]);acceptance=1.
    for step,entry in enumerate(ranking['ranked_generators'][:10],1):
        G=generator(ids,12,entry['source'],entry['target'])
        for branch in BRANCHES:states[branch]=evolve(states[branch],G,.15)
        if step==5:
            acceptance=float(np.dot(states['projected'][mask],states['projected'][mask]))
            states['projected'][~mask]=0;states['projected']/=np.sqrt(acceptance)
    with np.load(QBASE/'tabulated-transport'/CASE/'state.npz') as z:
        assert np.array_equal(ids,z['ids']);error=float(np.max(abs(states['projected']-z['amplitudes'])))
    assert error<1e-12
    previous=json.loads((QBASE/'tabulated-transport'/CASE/'result.json').read_text())
    assert abs(acceptance-previous['projection_acceptance'])<1e-12
    ev=Evaluator(BASE/'exact-controls');fixed=set(map(int,ev.B))|set(map(int,refids));rows=[]
    with np.load(QBASE/'selection-v2'/CASE/'pools.npz') as z:classical=z['classical'];oldQ=z['quantum']
    for branch,state in states.items():
        splus=singlet_residual(state,ids,12);assert splus<1e-8
        probability=abs(state)**2;probability/=probability.sum()
        folder=BASE/'distributions'/branch;folder.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(folder/'state.npz',ids=ids,amplitudes=state,probability=probability)
        outside=np.array([int(x) for x,p in zip(ids,probability) if p>0 and int(x) not in fixed],np.int64)
        groups=complete_groups(outside,12);values={int(x):float(probability[np.searchsorted(ids,x)]) for x in outside}
        pool,decisions=pack(groups,values,30000)
        np.savez_compressed(folder/'exact-quantum-pool.npz',ids=pool)
        if branch=='projected':assert np.array_equal(pool,oldQ)
        result=ev.evaluate(branch,np.union1d(classical,pool),rules=('CEN2',))
        rows.append(dict(branch=branch,acceptance_probability=acceptance if branch=='projected' else 1.,
            final_Splus_norm=splus,exact_pool_D=len(pool),exact_energy_Ha=result['results'][0]['energy_Ha'],
            probability_outside_baseline_reference=float(sum(values.values())),
            distribution_sha256=hashlib.sha256((folder/'state.npz').read_bytes()).hexdigest()))
    protocol=dict(case=CASE,branches=BRANCHES,seeds=SEEDS,attempted_checkpoints=CHECKPOINTS,
        independent_sampling_trajectories=40,postprocessing_checkpoints=120,
        planned_attempts_total=40000000,checkpoints_are_cumulative=True,
        probability_model='Exact CAS reference, exact spin-adapted transport; ideal flag measurement; no device noise',
        rejected_attempts_charged=True,symmetry_rejections=0,
        late_transport_policy='No early termination; all10generator applications per attempted preparation',
        per_attempt_reference_preparation_calls=1,reference_gate_count=None,
        gate_count_caveat='The paper939ZZPhase total belongs to an approximate-reference hardware circuit and is not assigned to this ideal-reference distribution',
        quantum_pool='observed counts by spatial occupation, exclusion of protected/reference support, complete spin bundles, descending observed counts up to30000',
        classical_pool_D=30000,protected_baseline_D=14463,final_D=20000,final_rule='CEN2',
        all_results_CPU_simulation=True,actual_QPU_shots=0,target_FCI_used=False,
        scope='Finite sampling and projection ablation; not resource-matched RAACS comparison or hardware reproduction',
        source_sha256=hashlib.sha256((ROOT/'qre_finite_prepare.py').read_bytes()).hexdigest())
    write(BASE/'protocol.json',protocol)
    report=dict(status='PASSED',projected_state_error_vs_prior=error,branches=rows)
    write(BASE/'preparation.json',report);print(json.dumps(report),flush=True);return report


if __name__=='__main__':prepare()
