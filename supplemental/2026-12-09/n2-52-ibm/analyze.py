"""Evaluate the same N2 measurement histograms by common CEN2 and direct QSCI readout."""
import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import gzip
import json
from pathlib import Path
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[name]='1'

import numpy as np
from build_raacs import HERE, WORKSPACE, SEEDS, molecule, write
from selected_ci import NamedCI, NORB, D_FINAL, CLASSICAL_D, BASE_D, spin_bundles
from qre_candidate_selection import pack
from qre_sparse_ci import occupation_groups, occupation_key
from paperstudy.ci import interleaved_to_blocked

LIVE=HERE/'live'
METHODS=('raacs','lucj','hf')
ALPHA=sum(1<<(51-2*i) for i in range(NORB))
BETA=ALPHA>>1

def valid(det):
    return (det&ALPHA).bit_count()==(det&BETA).bit_count()==5

def histograms():
    counts_path = LIVE / 'counts.json'
    if counts_path.is_file():
        record = json.loads(counts_path.read_text())
    else:
        with gzip.open(counts_path.with_suffix('.json.gz'), 'rt', encoding='utf-8') as file:
            record = json.load(file)
    hist=defaultdict(Counter)
    for row in record['rows']:
        hist[row['block'],row['method']].update({int(x):int(n) for x,n in row['counts'].items()})
    assert set(hist)=={(seed,method) for seed in SEEDS for method in METHODS}
    assert len({sum(h.values()) for h in hist.values()})==1
    return record,hist

class CEN2:
    def __init__(self,solver):
        self.solver=solver
        with np.load(WORKSPACE/'hci.npz') as z:
            self.B=z['baseline']
            self.classical=z['classical']
            self.r=z['residual']
            self.energy=float(z['baseline_energy'])
            self.external=z['external_ids']
        assert len(self.B)==BASE_D and len(self.classical)==CLASSICAL_D
        self.b_set=set(self.B)
        self.retained=self.b_set|set(self.classical)
        self.hci_tested_spin={occupation_key(int(x),NORB)[:2] for x in self.external}
        self.baseline_list=list(map(int,self.B))

    def unseen(self,raw):
        return {x for x in raw if x not in self.retained and occupation_key(x,NORB)[:2] not in self.hci_tested_spin
                and all((x^y).bit_count()>4 for y in self.baseline_list)}

    @lru_cache(maxsize=16)
    def rank(self,proposed):
        union=np.union1d(self.classical,np.array(sorted(set(proposed)-self.retained),np.int64))
        idx=np.minimum(np.searchsorted(self.external,union),len(self.external)-1)
        r=np.where(self.external[idx]==union,self.r[idx],0.)
        H=self.solver.matrix(union)
        diagonal=H.diagonal()
        den=self.energy-diagonal
        den=np.where(den>0,1.,-1.)*np.maximum(abs(den),1e-12)
        a0=r/den
        a1=(r+H@a0-diagonal*a0)/den
        scores=dict(zip(map(int,union),abs(r+H@a1-diagonal*a1)**2/abs(den)))
        return occupation_groups(union,NORB),scores

    def fit(self,raw,d):
        extras=spin_bundles(raw)
        complete=tuple(sorted(x for group in extras.values() for x in group if x not in self.retained))
        groups,scores=self.rank(complete)
        added,_=pack(groups,scores,d-len(self.B),exact=True)
        ids=np.union1d(self.B,added)
        result=self.solve(tuple(map(int,ids)))
        assert len(ids)==d
        return ids,result

    @lru_cache(maxsize=64)
    def solve(self,ids):
        E,_,s,res=self.solver.solve(ids)
        return E,s,res

def raw_qsci(solver,obs,hf,R):
    groups={k:v for k,v in spin_bundles(obs).items() if hf not in v}
    chosen,_=pack(groups,obs,R-1)
    ids=np.union1d(chosen,[hf])
    E,_,s,res=solver.solve(ids)
    return dict(qsci_energy_Ha=E,qsci_D=len(ids),qsci_singlet_D=s,qsci_ritz_residual_Ha=res)

def run(block=None):
    record,hist=histograms()
    m,h,g,data=molecule()
    solver=NamedCI(m,h,g)
    cen=CEN2(solver)
    fixed={d:cen.fit(set(),d)[1][0] for d in D_FINAL}
    name='analysis' if block is None else f'analysis-{block}'
    checkpoint=LIVE/f'{name}-progress.json'
    results=json.loads(checkpoint.read_text()) if checkpoint.is_file() else []
    completed={(r['block'],r['method'],r['D']) for r in results}
    for (seed,method),counts in sorted(hist.items()):
        if block is not None and seed!=block:
            continue
        if all((seed,method,d) in completed for d in D_FINAL):
            continue
        obs=Counter({x:c for x,c in counts.items() if valid(x)})
        raw=set(obs)
        novel=cen.unseen(raw)
        outside=raw-cen.retained
        for d in D_FINAL:
            ids,(e,s,res)=cen.fit(outside,d)
            final=set(map(int,ids))
            row=dict(block=seed,method=method,D=d,raw_shots=sum(counts.values()),valid_shots=sum(obs.values()),
                     distinct_valid=len(obs),direct_outside_retained=len(outside),direct_HCI_unseen=len(novel),
                     adopted_outside_retained=len(final&outside),adopted_HCI_unseen=len(final&novel),
                     adopted_HCI_unseen_ids=sorted(final&novel),energy_Ha=e,delta_mHa=1000*(fixed[d]-e),
                     energy_error_to_published_SHCI_mHa=1000*(e-data.sci_energy),singlet_D=s,ritz_residual_Ha=res,
                     **raw_qsci(solver,obs,m['hf_id'],d))
            if d==D_FINAL[-1]:
                whole_groups={occupation_key(x,NORB)[:2] for x in novel}
                removed={x for x in outside if occupation_key(x,NORB)[:2] not in whole_groups}
                ablated_ids,(drop,_,_)=cen.fit(removed,d)
                assert novel.isdisjoint(ablated_ids)
                row['drop_HCI_unseen_groups_mHa']=1000*(drop-e)
            else:
                row['drop_HCI_unseen_groups_mHa']=None
            results.append(row)
        write(checkpoint,results)
        print(seed,method,results[-1]['valid_shots'],results[-1]['delta_mHa'],flush=True)
    write(LIVE/f'{name}.json',dict(job_id=record.get('job_id'),qpu_seconds=record['qpu_seconds'],
                                  HCI_plus_CEN2_Ha=fixed,published_SHCI_Ha=data.sci_energy,rows=results))
    with (LIVE/('energies.csv' if block is None else f'energies-{block}.csv')).open('w') as out:
        w=csv.DictWriter(out,fieldnames=results[0]);w.writeheader();w.writerows(results)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--block',type=int,choices=SEEDS)
    run(parser.parse_args().block)
