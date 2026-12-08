"""Compare matched 20k determinant energies; count only directly sampled configurations."""
import argparse
import gzip
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[name]='1'

from collections import Counter, defaultdict
import csv
from functools import lru_cache
from itertools import combinations
import json
import numpy as np

from prepare import HERE, SEEDS
from qualification import OUTPUT, write
from adapt_math import Pauli
from build_adapt import grow
from qre_candidate_selection import pack
from qre_classical_pool_controls import Evaluator, complete_groups
from qre_sparse_ci import occupation_groups, occupation_key
from paperstudy.sparse_raacs import evolve

def ideal_states(specification, hf):
    for row in specification['entries']:
        state={hf:1.+0j}
        for op in row['logical_parameters']:
            if row['method']=='adapt':
                label,theta=op
                state=grow(state,Pauli(label),theta)
            else:
                state=evolve(state,op,24)
        yield row,state


def ideal_rows(specification, hf):
    rows=[]
    for row,state in ideal_states(specification,hf):
        keys=sorted(state)
        probabilities=np.array([abs(state[x])**2 for x in keys])
        # Paired draws for native and identity-folded RAACS, which have the same distribution.
        channel={'raacs':0,'fold':0,'adapt':1,'hf':2}[row['method']]
        rng=np.random.default_rng([48209,row['seed'],row['member'],channel])
        drawn=rng.multinomial(row['shots'],probabilities/probabilities.sum())
        rows.append(dict(**row,counts={x:int(c) for x,c in zip(keys,drawn) if c}))
    return rows


def ten_occupied_spin_orbitals(det):
    occupied=[1<<bit for bit in range(24) if (int(det)>>bit)&1]
    return (int(det)^a^b for a,b in combinations(occupied,2))


def analyze(mode, seeds=tuple(SEEDS)):
    if mode not in {'live','offline','ideal-live'}:
        raise ValueError(mode)
    circuits_source=HERE/('offline' if mode=='offline' else 'live')
    where=HERE/mode
    pre=json.loads((circuits_source/'preflight.json').read_text())
    where.mkdir(exist_ok=True)
    ev=Evaluator(where/'unused')
    physics=OUTPUT/'qre-full-workflow-v1'
    with np.load(physics/'selection-v2/H12_R1.8/pools.npz') as z:
        classical=np.union1d(z['classical'],z['reference_outside_baseline'])
    assert len(ev.B)==14463 and len(classical)==30000
    retained=set(ev.B)|set(classical)
    seen_spin_keys={occupation_key(int(x),12)[:2] for x in ev.sector[ev.hci>0]}
    signatures={key for x in ev.B for key in ten_occupied_spin_orbitals(x)}

    @lru_cache(maxsize=None)
    def unseen_by_hci(det):
        # Two 12-electron configurations differ by at most two excitations
        # precisely when they have ten or more occupied spin orbitals in common.
        return (occupation_key(det,12)[:2] not in seen_spin_keys
                and not any(key in signatures for key in ten_occupied_spin_orbitals(det)))

    cache={}
    def solve(raw):
        completed={x for v in complete_groups(raw,12).values() for x in v}
        pool=np.union1d(classical,np.array(sorted(completed-retained),np.int64))
        key=pool.tobytes()
        if key not in cache:
            values=dict(zip(map(int,pool),map(float,ev.scores(pool)['CEN2'])))
            added,_=pack(occupation_groups(pool,12),values,20000-len(ev.B),exact=True)
            ids=np.union1d(ev.B,added)
            assert len(ids)==20000
            z=ev.ci.solve(ids,initial=(ev.B,ev.c0))
            energy=z['energy_Ha']
            assert np.linalg.norm(ev.action.action(ids,z['coefficients'],ids)-energy*z['coefficients'])<1e-8
            cache[key]=energy,set(map(int,ids))
        return cache[key]
    E0,_=solve(set())
    assert abs(E0+5.684344501759477)<1e-9
    if mode=='live':
        counts_path = where / 'counts.json'
        if counts_path.is_file():
            record = json.loads(counts_path.read_text())
        else:
            with gzip.open(counts_path.with_suffix('.json.gz'), 'rt', encoding='utf-8') as file:
                record = json.load(file)
        rows=record['rows']
    else:
        record=dict(qpu_seconds=0,job_id=None)
        rows=ideal_rows(pre,ev.m['hf_id'])
    ideal_support=defaultdict(set)
    for row,state in ideal_states(pre,ev.m['hf_id']):
        ideal_support[(row['seed'],row['method'])].update(x for x,amplitude in state.items() if abs(amplitude)**2>1e-24)
    counts=defaultdict(Counter)
    for row in rows:
        counts[(row['seed'],row['method'])].update({int(x):int(y) for x,y in row['counts'].items()})
    output=[]
    for seed in seeds:
        for method in ('raacs','adapt','hf','fold'):
            hist=counts[(seed,method)];assert sum(hist.values())==16384
            valid={x for x in hist if (x&0xaaaaaa).bit_count()==6 and (x&0x555555).bit_count()==6}
            exposed=valid-retained
            unseen={x for x in exposed if unseen_by_hci(x)}
            E,final=solve(exposed)
            E_drop,after_drop=solve(exposed-unseen)
            unseen_groups={occupation_key(x,12)[:2] for x in unseen}
            outside_groups={x for x in exposed if occupation_key(x,12)[:2] not in unseen_groups}
            E_drop_groups,without_groups=solve(outside_groups)
            assert unseen.isdisjoint(without_groups)
            ideal=ideal_support[(seed,method)]
            output.append(dict(seed=seed,method=method,shots=16384,valid_shots=sum(hist[x] for x in valid),
                               valid_unique=len(valid),outside_retained=len(exposed),HCI_unseen=len(unseen),
                               HCI_unseen_admitted=len(unseen&final),unseen_admitted_ids=sorted(unseen&final),
                               ideal_support_unique=len(ideal),observed_outside_ideal_support=len(valid-ideal),
                               unseen_admitted_outside_ideal_support=len((unseen&final)-ideal),
                               direct_outside_retained_admitted=len(exposed&final),
                               final_determinants=20000,
                               unseen_reintroduced_by_spin_completion=len(unseen&after_drop),
                               energy_Ha=E,without_unseen_Ha=E_drop,gain_mHa=1000*(E0-E),
                               drop_cost_mHa=1000*(E_drop-E),without_unseen_spin_bundles_Ha=E_drop_groups,
                               drop_spin_bundles_cost_mHa=1000*(E_drop_groups-E)))
            print(seed,method,len(unseen&final),round(1000*(E0-E),6),round(1000*(E_drop-E),6),flush=True)
    name='energies' if seeds==tuple(SEEDS) else 'energies-'+'-'.join(map(str,seeds))
    write(where/f'{name}.json',dict(mode=mode,qpu_seconds=record['qpu_seconds'],HCI_CEN2_energy_Ha=E0,rows=output))
    with (where/f'{name}.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(output[0]));writer.writeheader();writer.writerows(output)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode', choices=('live', 'offline', 'ideal-live'))
    parser.add_argument('--seeds', nargs='+', type=int, choices=SEEDS)
    args=parser.parse_args()
    analyze(args.mode,tuple(args.seeds or SEEDS))
