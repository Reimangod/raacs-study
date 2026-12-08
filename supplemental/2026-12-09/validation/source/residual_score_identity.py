"""Check a restricted algebraic overlap with EN/accessibility generator scores.

The QRE-like comparator below deliberately uses the RAACS local QE pool and
the SAME denominator regularization. It is NOT a reproduction of QRE's
spin-adapted fermionic pool, correlated reference, projection or CEN2 admission.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys,json,hashlib
from pathlib import Path
import numpy as np
from qualification import ROOT,OUTPUT,CASES,physical,write
sys.path.insert(0,str(ROOT/'native'))
from benchmark.integral_hamiltonian import IntegralHamiltonian
from benchmark.integral_connections import IntegralConnections
from benchmark.local_sampler_primitives import local_proposals
from classical_controls import Solver,product_ids


def compare(meta,h,g,ids,c,E):
    backend=IntegralHamiltonian(h,g,meta['core_energy']);connections=IntegralConnections(backend,parent_cap=None)
    ci=dict(selected_ids=ids,coefficients=np.asarray(c),energy_Ha=E)
    proposals,_=local_proposals(backend,connections,ci,128,32,False)
    ext=connections.external(ids,c,E,denominator_floor=1e-4)
    en=dict(zip(map(int,ext['ids']),map(float,ext['en_energy_importance'])))
    rows=[]
    for p in proposals:
        gc=p['operator'].action(dict(zip(ids,c)))
        accessibility_score=sum(abs(amp)*en.get(int(x),0.) for x,amp in gc.items() if x not in set(ids))
        rows.append(dict(operator=str(p['operator']),RAACS_residual_priority=p['residual_priority'],
                         same_pool_accessibility_EN_score=float(accessibility_score),
                         absolute_difference=float(abs(p['residual_priority']-accessibility_score))))
    return rows


def main():
    records=[]
    classical=json.loads((OUTPUT/'classical-controls/results.json').read_text())['results']
    for case in CASES:
        m,h,g=physical(case)
        hf=compare(m,h,g,[m['hf_id']],np.array([1.]),m['hf_energy_Ha'])
        if max(x['absolute_difference'] for x in hf)>1e-9:raise RuntimeError('HF one-parent identity failed')
        ref=next(r for r in classical if r['case']==case and r['method']=='classical_product_greedy' and r['criterion']=='en_energy_importance' and r['R']==4 and r['parent_cap'] is None)
        s=Solver(m,h,g).solve(ref['final']['ids'])
        multi=compare(m,h,g,s['ids'],s['coefficients'],s['energy_Ha'])
        records.append(dict(case=case,HF_only=hf,multi_configuration_reference=multi,
            HF_max_difference=max(x['absolute_difference'] for x in hf),
            multi_configuration_max_difference=max((x['absolute_difference'] for x in multi),default=0.)))
    write(OUTPUT/'residual-score-identity/results.json',dict(status='COMPLETED',cases=records,
        scope='restricted common-QE-pool comparison with identical EN denominator floor=1e-4; not full QRE algorithm equivalence',
        finding='At a single-HF reference, each eligible local excitation has one target, so the residual priority reduces to its ordinary EN importance. Away from that limit, path-weight partitioning and accessibility amplitudes need not agree.',
        reference='https://arxiv.org/html/2611.12672v1 equation (4)',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    print(json.dumps([{k:v for k,v in r.items() if k not in ['HF_only','multi_configuration_reference']} for r in records]),flush=True)


if __name__=='__main__':main()
