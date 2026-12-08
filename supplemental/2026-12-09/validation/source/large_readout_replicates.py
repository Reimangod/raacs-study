"""Separate finite readout, frequency truncation and circuit-support error on fresh banks."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
from collections import Counter
import hashlib,json,time
from pathlib import Path
import numpy as np
from qualification import OUTPUT,write,digest
from large_fixed_bank_energy import PHYSICAL,Solver,solve_space,ordered_map,populations
from large_depth_trial import CASES,SEEDS,DIR as SOURCE
from paperstudy.sparse_raacs import evolve
from paperstudy.ci import common_strings,interleaved_to_blocked
from pyscf.fci import selected_ci,direct_spin1

BASE=OUTPUT/'large-readout-replicates-v1'
SHOTS=(1000,10000,100000,1000000)

def run(case,seed,path):
    out=BASE/'runs'/case/str(seed)
    if (out/'result.json').exists():
        return
    meta=json.loads((PHYSICAL/case/'problem.json').read_text());n=meta['norb']
    with np.load(PHYSICAL/case/'integrals.npz') as z:h,g=z['h1'],z['eri']
    for name,v in [('h1',h),('eri',g)]:
        assert hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()==meta['physical_arrays_sha256'][name]
    old=json.loads(path.read_text())
    assert old['problem_id']==meta['problem_id'] and old['config']['CPU_cap']==60 and old['config']['max_depth']==8 and old['config']['seed']==seed
    banks=[]
    for member,stored in zip(old['members'],old['exact_probabilities_by_member'],strict=True):
        state={meta['hf_id']:1.+0j}
        for a in member['actions']:state=evolve(state,a,2*n)
        prob={x:abs(a)**2 for x,a in state.items() if abs(a)**2>1e-24}
        assert abs(sum(prob.values())-1)<1e-10
        prob={x:v/sum(prob.values()) for x,v in prob.items()}
        assert set(prob)==set(map(int,stored)) and max(abs(prob[x]-stored[str(x)]) for x in prob)<1e-12
        banks.append(prob)
    ids=sorted(set().union(*(set(p) for p in banks)));mix=np.array([[b.get(x,0.) for x in ids] for b in banks])
    hf=(1<<meta['nalpha'])-1
    solver=Solver(meta,h,g)
    cache={}
    def product(strings):
        key=tuple(sorted(strings))
        if key not in cache:
            cache[key]=solve_space(solver,meta,h,g,key)
        return cache[key]
    def rank(hist,exact):
        freq=Counter()
        for x,v in zip(ids,hist):
            if v>0:
                for y in populations(x,n):freq[y]+=v
        candidates=sorted((y for y in freq if y!=hf),key=lambda y:(-(round(freq[y],14) if exact else freq[y]),y))
        return sorted([hf]+candidates[:31]),sorted(set(freq)|{hf})
    ideal,all_strings=rank(mix.mean(axis=0),True)
    assert ideal==old['exact_probability']['strings']
    ideal_E=product(ideal)['singlet_energy_Ha']
    assert abs(ideal_E-old['exact_probability']['singlet_energy_Ha'])<1e-8
    all_E=product(all_strings)['singlet_energy_Ha']
    raw=solver.solve(ids)
    sc=selected_ci.SelectedCI();ne=(meta['nalpha'],meta['nbeta']);ss=np.array(all_strings)
    positions,signs=ordered_map(ids,all_strings,n)
    cv=np.zeros(len(ss)**2);c=raw['coefficients'];cv[positions]=signs*c
    input_vec=selected_ci._as_SCIvector(cv.reshape(len(ss),-1),(ss,ss))
    hc=np.asarray(sc.contract_2e(direct_spin1.absorb_h1e(h,g,n,ne,.5),input_vec,n,ne)).ravel()+meta['core_energy']*cv
    raw_delta=abs(float(cv@hc)-raw['energy_Ha'])
    assert raw_delta<1e-8 and all_E<=min(raw['energy_Ha'],ideal_E)+1e-8
    rows=[]
    for shots in SHOTS:
        each,remainder=divmod(shots,len(banks))
        for repeat in range(30):
            randseed=int(digest(['large-readout-replicates-v1',case,seed,shots,repeat])[:16],16)
            rng=np.random.default_rng(randseed)
            counts=sum((rng.multinomial(each+(i<remainder),p/p.sum()) for i,p in enumerate(mix)),start=np.zeros(len(ids),np.int64))
            assert counts.sum()==shots
            chosen,_=rank(counts,False)
            blocked=[interleaved_to_blocked(x,n) for x,nobs in zip(ids,counts) if nobs]
            replay,_=common_strings(blocked,counts[counts>0],n,ne,32)
            assert chosen==replay.tolist()
            energy=product(chosen)['singlet_energy_Ha']
            assert energy>=all_E-1e-8
            rows.append(dict(shots=shots,repeat=repeat,rng_seed=str(randseed),counts=counts.tolist(),strings=chosen,
                         error_vs_ideal_mHa=1000*(energy-ideal_E),energy_Ha=energy))
    write(out/'result.json',dict(case=case,source_seed=seed,source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
          raw_support=ids,probability_by_member=mix,raw_support_E=raw['energy_Ha'],raw_support_singlet_dim=raw['singlet_dimension'],
          raw_independent_energy_error_Ha=raw_delta,raw_full_S2_norm=raw['full_S2_vector_norm'],
          all_strings=all_strings,full_product_E=all_E,ideal_E=ideal_E,ideal_strings=ideal,rows=rows,
          solutions=list(cache.values()),actual_QPU_shots=0))
    print(case,seed,len(ids),len(all_strings),len(cache),flush=True)

def main():
    write(BASE/'protocol.json',dict(cases=CASES,source_seeds=SEEDS,settings='each new L8/T60 construction; fixed circuits; 5 independent banks per case',
          budgets=SHOTS,repetitions=30,primary='Mean within-construction deviation from ideal R32 (within bank), then summarize across the five independent constructions',
          support='Full observed ideal determinant support above 1e-24; full product of supported alpha and beta strings including HF distinct from raw support; both singlet restricted. Ideal frequency truncation R32 and finite-readout frequencies compared at same cap.',
          budget_accounting='Each bank gets 30 repetitions at each total shot budget, shared evenly across bank members; these independent readouts are distinct from construction. Actual hardware shots zero.',
          script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    for seed in SEEDS:
        for case in CASES:
            file=SOURCE/'runs'/case/'L8-T60'/str(seed)/'result.json'
            while not file.exists():time.sleep(20)
            run(case,seed,file)
    groups=[]
    for case in CASES:
        data=[json.loads((BASE/'runs'/case/str(seed)/'result.json').read_text()) for seed in SEEDS]
        for shots in SHOTS:
            per=[np.mean([r['error_vs_ideal_mHa'] for r in x['rows'] if r['shots']==shots]) for x in data]
            groups.append(dict(case=case,shots=shots,mean_of_five_mHa=np.mean(per),by_construction_mHa=per))
    write(BASE/'analysis.json',dict(groups=groups,independent_banks=10,new_conditional_readouts=1200,
          modeled_shots=10*30*sum(SHOTS),actual_QPU_shots=0))
if __name__=='__main__':main()
