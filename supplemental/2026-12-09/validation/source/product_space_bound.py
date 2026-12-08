"""Exhaustive optimum in the small HF-first common-spin-string space family.

This diagnoses a readout-space restriction; it is not a scalable classical
algorithm or a bound for arbitrary D-determinant SCI spaces.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
from itertools import combinations
from math import comb
from pathlib import Path
import csv,time,json,hashlib
from qualification import OUTPUT,CASES,physical,write
from classical_controls import Solver,product_ids


def main():
    protocol=dict(cases=CASES,R=[3,4],family='one common alpha/beta spin-string set, containing HF spin string; Cartesian product and exact S=0 projection',
        selection_information='molecular integrals and electron numbers only; no FCI eigenvector',
        interpretation='exact minimum only within this restricted family and these small fixtures; not a scalable discovery algorithm',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    write(OUTPUT/'product-space-bound/protocol.json',protocol);results=[]
    for case in CASES:
        m,h,g=physical(case);hf=(1<<m['nalpha'])-1
        strings=sorted(sum(1<<i for i in x) for x in combinations(range(m['norb']),m['nalpha']))
        others=[x for x in strings if x!=hf]
        for R in protocol['R']:
            solver=Solver(m,h,g);cpu=time.process_time();t=time.perf_counter();best=None;rows=[]
            for extra in combinations(others,R-1):
                chosen=sorted([hf,*extra]);sol=solver.solve(product_ids(chosen,m['norb']))
                row=dict(spin_strings=','.join(map(str,chosen)),energy_Ha=sol['energy_Ha'],singlet_dimension=sol['singlet_dimension'])
                rows.append(row)
                if best is None or sol['energy_Ha']<best['energy_Ha']:
                    best=dict(energy_Ha=sol['energy_Ha'],spin_strings=chosen,singlet_dimension=sol['singlet_dimension'])
            expected=comb(len(others),R-1)
            if len(rows)!=expected:raise RuntimeError('Incomplete exhaustive enumeration')
            path=OUTPUT/'product-space-bound'/f'{case}-R{R}-all.csv'
            with path.open('w') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
            result=dict(case=case,R=R,actual_d=R**2,spaces_enumerated=len(rows),expected_spaces=expected,best=best,
                CPU_seconds=time.process_time()-cpu,wall_seconds=time.perf_counter()-t,
                all_energies_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),FCI_used=False)
            write(OUTPUT/'product-space-bound'/f'{case}-R{R}.json',result);results.append(result)
            print(json.dumps(result),flush=True)
    write(OUTPUT/'product-space-bound/summary.json',dict(status='COMPLETED',results=results))


if __name__=='__main__':main()
