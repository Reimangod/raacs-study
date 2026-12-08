"""Fixed-size spin-string replacement using classical integrals only."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
from functools import lru_cache
import hashlib,json,time
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from qualification import OUTPUT,write
from large_fixed_bank_energy import PHYSICAL,solve_space, Solver
from classical_controls import spin_squared_action,product_ids
from paperstudy.ci import blocked_to_interleaved

BASE=OUTPUT/'fe-classical-exchange-v1'
CASE='FE2S2-40-P2'
def main():
    write(BASE/'protocol.json',dict(case=CASE,initial=['EN_sum','coupling_max','DOCI'],R=12,D=144,
        proposal_pool='Union of the HF-based EN and maximum-coupling top 12 and the top 32 HF-forced DOCI spin strings. Purely classical; no RAACS strings in pool.',
        search='Protect HF; evaluate every single replacement against the exact lowest strict singlet energy. Take lowest candidate, tie by string IDs within 1e-10 Ha. Stop when improvement below 1e-8 Ha or after 12 rounds.',
        cost='Full classical pool preparation and repeated scoring are not cost-matched with fixed archived circuit. Report pool size, evaluations and timing. Initial pool construction uses archived deterministic classical calculations.',
        case_selection='Chosen because the previously measured 12 strings permit exhaustive fixed-size swaps cheaply; post hoc development test.',
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    meta=json.loads((PHYSICAL/CASE/'problem.json').read_text())
    with np.load(PHYSICAL/CASE/'integrals.npz') as z: h,g=z['h1'],z['eri']
    solver=Solver(meta,h,g);n=meta['norb'];hf=(1<<meta['nalpha'])-1
    ctl=next(x for x in json.loads((OUTPUT/'large-classical-hf-v1/summary.json').read_text())['cases'] if x['case']==CASE)
    doci=json.loads((OUTPUT/'large-doci-v1'/f'{CASE}.json').read_text())
    starts={r['rule']:r['solution']['strings'] for r in ctl['controls']}
    starts['DOCI']=doci['results'][0]['final']['strings']
    pool=sorted(set().union(*map(set,starts.values()),doci['results'][1]['final']['strings']))
    assert len(pool)==len(set(pool)) and all(len(s)==12 and hf in s for s in starts.values())
    begin=time.process_time(); wall=time.monotonic()
    ids=product_ids(pool,n)
    where={det:i for i,det in enumerate(ids)}
    H=solver.backend.matrix(ids,ids)
    S=np.zeros_like(H)
    for j,det in enumerate(ids):
        for x,num in spin_squared_action(det,n).items():
            if x in where: S[where[x],j]=num
    assert np.max(abs(S-S.T))<1e-10
    grid={a:{b:where[blocked_to_interleaved(a|(b<<n),n)] for b in pool} for a in pool}
    @lru_cache(None)
    def energy(strings):
        idx=np.sort([grid[a][b] for a in strings for b in strings])
        ss=S[np.ix_(idx,idx)]
        # S^2 is positive semidefinite, so the nullspace of its compression is
        # the intersection of its exact nullspace with the selected product space.
        vals,Q=eigh(ss,subset_by_value=(-1e-8,1e-9),check_finite=False)
        assert len(vals)>0 and min(vals)>-1e-9
        projected=Q.T@H[np.ix_(idx,idx)]@Q
        return float(eigh(projected,subset_by_index=(0,0),eigvals_only=True,check_finite=False)[0])
    cache_preparation_CPU=time.process_time()-begin
    branches=[]
    for method,initial in starts.items():
        tick=time.process_time();current=tuple(sorted(initial));E=energy(current);stages=[]
        stop='ROUND_LIMIT'
        for step in range(1,13):
            trials=[]
            for removed in sorted(set(current)-{hf}):
                for added in sorted(set(pool)-set(current)):
                    target=tuple(sorted(set(current)-{removed}|{added}))
                    trials.append((energy(target),removed,added,target))
            low=min(t[0] for t in trials)
            proposed,removed,added,target=min((t for t in trials if t[0]<=low+1e-10),key=lambda t:(t[1],t[2]))
            stages.append(dict(step=step,starting_Ha=E,lowest_candidate_Ha=low,chosen_Ha=proposed,removed=removed,added=added,neighbours=len(trials)))
            if E-proposed<=1e-8:
                stop='NO_IMPROVING_SINGLE_REPLACEMENT'
                break
            current=target;E=proposed
        search_seconds=time.process_time()-tick
        checks=solve_space(solver,meta,h,g,current)
        assert abs(checks['singlet_energy_Ha']-E)<1e-9
        before=solve_space(solver,meta,h,g,initial)
        assert abs(before['singlet_energy_Ha']-energy(tuple(sorted(initial))))<1e-9
        branches.append(dict(method=method,initial_Ha=before['singlet_energy_Ha'],final_Ha=E,final_strings=current,
                termination=stop,stages=stages,final_validation=checks,search_CPU=search_seconds))
        write(BASE/'progress.json',dict(branches=branches));print(method,E,stop,len(stages),flush=True)
    circuit_E=ctl['circuit_frequency_Ha']
    for branch in branches:branch['classical_minus_fixed_bank_mHa']=1000*(branch['final_Ha']-circuit_E)
    write(BASE/'result.json',dict(branches=branches,pool_strings=pool,distinct_trial_spaces=energy.cache_info().misses,
        neighbour_evaluations=sum(s['neighbours'] for b in branches for s in b['stages']),
        precomputed_determinants=len(ids),matrix_preparation_CPU=cache_preparation_CPU,algorithm_and_validation_CPU=time.process_time()-begin,
        wall_seconds=time.monotonic()-wall,circuit_fixed_bank_Ha=circuit_E,actual_QPU_shots=0))
if __name__=='__main__':
    main()
