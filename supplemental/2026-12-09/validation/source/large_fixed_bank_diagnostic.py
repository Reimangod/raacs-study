"""Fresh finite-shot coverage experiments on four archived B4 circuit banks.

Construction is NOT rerun; historical circuits are fixed inputs. The diagnostic
separates missing probability support from insufficient readout shots. It does
not evaluate large-system energies or claim independent algorithm validation.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import sys,json,hashlib,time
import numpy as np
from qualification import ROOT,OUTPUT,ORIGINAL,write,digest
sys.path.insert(0,str(ROOT/'native'))
from paperstudy.sparse_raacs import evolve,local_unitary
from paperstudy.ci import interleaved_to_blocked,common_strings


def main():
    old=ORIGINAL/'outputs/raacs-frontier-research-loop-2026-10-25/runs/B4'
    physical=ORIGINAL/'outputs/raacs-lucj-sqdrift-paper-aligned-plan-2026-10-25/execution-v1/data/physical'
    cases=('NAPH20-BLOCK-BOYS','N2-32-R1p2-P2','N2-32-R2p4-P2','FE2S2-40-P2')
    protocol=dict(cases=cases,original_construction_seed=74001,new_readout_seeds=list(range(120400,120430)),
        readout_shots=[1000,10000,100000,1000000],target_R=32,nominal_product_dimension=1024,
        scope='fixed historical B4 circuit banks; fresh readout repetitions, not fresh construction trials',
        actual_QPU_shots=0,energy_evaluated=False,source_sha256=hashlib.sha256(__import__('pathlib').Path(__file__).read_bytes()).hexdigest())
    destination=OUTPUT/'large-fixed-bank-v2'
    write(destination/'protocol.json',protocol);allrows=[]
    for case in cases:
        path=old/case/'74001/result.json';d=json.loads(path.read_text());m=json.loads((physical/case/'problem.json').read_text())
        if d['problem_id']!=m['problem_id']:raise RuntimeError('Historical circuit/input identity mismatch')
        n=m['n_qubits'];norb=m['norb'];mask=(1<<norb)-1
        banks=[];union={};spin_support=set();times=[];structural_union=set()
        for member in d['members']:
            structural={m['hf_id']}
            for a in member['actions']:
                if min(abs(np.sin(a['theta'])),abs(np.cos(a['theta'])))<1e-10:
                    raise RuntimeError('Structural bound implementation assumes nonzero sine and cosine')
                src=sum(1<<(n-1-q) for q in a['source']);dst=sum(1<<(n-1-q) for q in a['target'])
                structural=structural|{x^(src|dst) for x in structural if ((x&src)==src and not(x&dst)) or ((x&dst)==dst and not(x&src))}
            structural_union.update(structural)
            local_unitary.cache_clear();tick=time.perf_counter();state={m['hf_id']:1.+0j}
            for a in member['actions']:state=evolve(state,a,n)
            times.append(time.perf_counter()-tick)
            p={x:float(abs(c)**2) for x,c in state.items() if abs(c)**2>1e-24};norm=sum(p.values())
            if abs(norm-1)>1e-10:raise RuntimeError('State norm failure')
            p={x:v/norm for x,v in p.items()};banks.append(p)
            for x,v in p.items():
                union[x]=union.get(x,0.)+v/len(d['members']);y=interleaved_to_blocked(x,norb);spin_support.update([y&mask,y>>norb])
        spin_support.add((1<<m['nalpha'])-1)
        structural_strings={(1<<m['nalpha'])-1}
        for x in structural_union:
            y=interleaved_to_blocked(x,norb);structural_strings.update([y&mask,y>>norb])
        if not set(union)<=structural_union:raise RuntimeError('Probability support exceeds structural support')
        allids=sorted(union);per_member=np.array([[p.get(x,0.) for x in allids] for p in banks])
        repeats=[]
        for shots in protocol['readout_shots']:
            allocation=np.array([shots//len(banks)+(i<shots%len(banks)) for i in range(len(banks))])
            expected_unique=float(np.sum(1-np.prod((1-per_member)**allocation[:,None],axis=0)))
            for seed in protocol['new_readout_seeds']:
                rng=np.random.default_rng(int(digest([case,shots,seed,'fixed-bank-readout'])[:16],16));counts=np.zeros(len(allids),np.int64)
                for pi,ni in zip(per_member,allocation):counts+=rng.multinomial(int(ni),pi/pi.sum())
                used=counts>0;raw=np.array(allids,dtype=np.uint64)[used]
                blocked=np.array([interleaved_to_blocked(int(x),norb) for x in raw],np.uint64)
                strings,info=common_strings(blocked,counts[used].astype(np.uint64),norb,(m['nalpha'],m['nbeta']),32)
                repeats.append(dict(shots=shots,seed=seed,unique_observed_determinants=int(used.sum()),
                    selected_spin_strings=strings.tolist(),expected_unique_observed_determinants=expected_unique,**info))
        result=dict(case=case,source_file=str(path),source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            problem_id=m['problem_id'],member_count=len(banks),QE_counts=[len(x['actions']) for x in d['members']],
            exact_union_determinant_support=len(union),exact_available_spin_strings=len(spin_support),
            structural_upper_bound_determinants=len(structural_union),structural_upper_bound_spin_strings=len(structural_strings),
            structural_target_R32_impossible=len(structural_strings)<32,
            historical_construction_stop=d['construction_stop_reason'],historical_completed_depth=d['completed_depth'],
            maximum_possible_product_dimension=min(32,len(spin_support))**2,
            target_R32_possible=len(spin_support)>=32,member_probability_support=[len(p) for p in banks],
            exact_simulation_seconds=times,repetitions=repeats,energy_evaluated=False,
            probability_ids=allids,probabilities_by_member=per_member.tolist(),support_probability_floor=1e-24,
            scope='one archived construction seed; no generalization to all constructions')
        write(destination/f'{case}.json',result);allrows.append(result)
        print(json.dumps({k:v for k,v in result.items() if k not in ['repetitions','probability_ids','probabilities_by_member']}),flush=True)
    write(destination/'summary.json',dict(status='COMPLETED',cases=[{k:v for k,v in r.items() if k not in ['repetitions','probability_ids','probabilities_by_member']} for r in allrows]))


if __name__=='__main__':main()
