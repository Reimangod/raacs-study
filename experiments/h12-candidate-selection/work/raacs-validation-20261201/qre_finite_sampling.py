"""Exact multinomial readouts with attempted-shot accounting and retained raw increments."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import argparse
import hashlib
import json
import time
import traceback
import numpy as np
from pyscf import fci
from qualification import ROOT,write,digest
from qre_finite_prepare import BASE,CASE,QBASE,BRANCHES,SEEDS,CHECKPOINTS
from qre_classical_pool_controls import Evaluator,complete_groups
from qre_candidate_selection import pack
from qre_sparse_ci import occupation_groups


def run(branch,seed):
    assert branch in BRANCHES and seed in SEEDS
    folder=BASE/'runs'/branch/str(seed)
    if (folder/'result.json').exists():return json.loads((folder/'result.json').read_text())
    if (folder/'started.json').exists():raise RuntimeError('Reconcile incomplete trajectory; no blind resampling')
    preparation=json.loads((BASE/'preparation.json').read_text());assert preparation['status']=='PASSED'
    meta=next(r for r in preparation['branches'] if r['branch']==branch)
    file=BASE/'distributions'/branch/'state.npz'
    assert hashlib.sha256(file.read_bytes()).hexdigest()==meta['distribution_sha256']
    with np.load(file) as z:ids=z['ids'];probability=z['probability']
    ev=Evaluator(folder/'unused');assert np.array_equal(ids,ev.sector)
    with np.load(QBASE/'selection-v2'/CASE/'pools.npz') as z:classical=z['classical']
    fixed=set(map(int,ev.B));known=fixed|set(map(int,classical))
    seed_value=int(digest(['finite-QRE-attempted-trajectory-v1',branch,seed])[:16],16)
    rng=np.random.default_rng(seed_value);write(folder/'started.json',dict(pid=os.getpid(),unix=time.time(),rng_seed=str(seed_value)))
    wall,cpu=time.perf_counter(),time.process_time();counts=np.zeros(len(ids),np.int64);previous=0;accepted=0;rows=[]
    try:
        for attempted in CHECKPOINTS:
            new_attempts=attempted-previous
            new_accepted=int(rng.binomial(new_attempts,meta['acceptance_probability']))
            increment=rng.multinomial(new_accepted,probability)
            counts+=increment;accepted+=new_accepted
            out=folder/str(attempted);out.mkdir(parents=True,exist_ok=True)
            nonzero=np.flatnonzero(counts);newnonzero=np.flatnonzero(increment)
            np.savez_compressed(out/'observations.npz',ids=ids[nonzero],counts=counts[nonzero],
                increment_ids=ids[newnonzero],increment_counts=increment[newnonzero])
            observed={int(ids[k]):int(counts[k]) for k in nonzero if int(ids[k]) not in fixed}
            groups=complete_groups(observed,ev.m['norb']);quantum,decisions=pack(groups,observed,30000)
            pool=np.union1d(classical,quantum);score=ev.scores(pool)['CEN2']
            added,_=pack(occupation_groups(pool,12),dict(zip(map(int,pool),map(float,score))),20000-len(ev.B),exact=True)
            selected=np.union1d(ev.B,added);solution=ev.ci.solve(selected,initial=(ev.B,ev.c0));c=solution['coefficients'];E=solution['energy_Ha']
            action=ev.action.action(selected,c,selected);independent_E=float(c@action);residual=float(np.linalg.norm(action-E*c))
            s2=float(fci.spin_op.spin_square(ev.action.vector(selected,c),12,(6,6))[0])
            assert abs(independent_E-E)<1e-9 and residual<1e-7 and abs(s2)<1e-8
            np.savez_compressed(out/'selection.npz',quantum_pool=quantum,candidate_pool=pool,ids=selected,coefficients=c)
            exclusive=np.array(sorted(set(map(int,quantum))-known),np.int64);selected_exclusive=np.intersect1d(exclusive,selected)
            baseline_hits=accepted-sum(observed.values());repeated_external=sum(observed.values())-len(observed)
            row=dict(branch=branch,seed=seed,attempted_shots=attempted,new_attempts=new_attempts,
                accepted_shots=accepted,new_accepted=new_accepted,rejected_shots=attempted-accepted,
                symmetry_rejected_shots=0,baseline_reference_hits=baseline_hits,
                external_draws=sum(observed.values()),distinct_external_observed=len(observed),repeated_external_draws=repeated_external,
                quantum_pool_D=len(quantum),union_pool_D=len(pool),exclusive_quantum_D=len(exclusive),
                selected_exclusive_D=len(selected_exclusive),
                selected_exclusive_zero_direct_D=int(np.count_nonzero(ev.r[np.searchsorted(ids,selected_exclusive)]==0)),
                energy_Ha=E,D=len(selected),singlet_dimension=solution['singlet_dimension'],
                independent_energy_error_Ha=abs(independent_E-E),independent_residual_Ha=residual,spin_square=s2,
                reference_preparation_calls=attempted,transport_generator_applications=10*attempted,
                membership_projection_executions=attempted if branch=='projected' else 0,
                reference_preparation_gate_count=None,total_two_qubit_gate_count=None,
                cumulative_CPU_seconds=time.process_time()-cpu,cumulative_wall_seconds=time.perf_counter()-wall,
                actual_QPU_shots=0)
            write(out/'result.json',row);rows.append(row);previous=attempted
            print(json.dumps(dict(branch=branch,seed=seed,attempts=attempted,accepted=accepted,energy=E,pool=len(quantum))),flush=True)
        report=dict(status='COMPLETED',branch=branch,seed=seed,checkpoints=rows,
            total_unique_attempts=CHECKPOINTS[-1],actual_QPU_shots=0,
            source_sha256=hashlib.sha256((ROOT/'qre_finite_sampling.py').read_bytes()).hexdigest(),
            distribution_sha256=meta['distribution_sha256'],rng_seed=str(seed_value))
        write(folder/'result.json',report);return report
    except BaseException as exc:
        write(folder/'failure.json',dict(status='FAILED',error=repr(exc),traceback=traceback.format_exc()));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--branch',choices=BRANCHES,required=True);p.add_argument('--seed',type=int,required=True)
    a=p.parse_args();run(a.branch,a.seed)
