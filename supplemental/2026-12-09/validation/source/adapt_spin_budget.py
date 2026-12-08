"""Explicit ADAPT-QSCI modification: common spin-complete capped CI objective.

Keeps original global Pauli pool, gradient/angle formulas, physical HF input,
and paid sampling. Adds HF explicitly and selects complete spin bundles by
measured frequency. This is not the original ADAPT-QSCI numerical protocol.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import adapt_experiment as native
from spin_budget import select
from classical_controls import Solver
from qualification import OUTPUT,physical,write


def run(case,seed):
    m,h,g=physical(case);solver=Solver(m,h,g);selection_records=[]
    def selected(counts,valid,hf,D,separated):
        if separated:raise ValueError('This wrapper is standard ADAPT only')
        ids,info=select(m,counts,D);selection_records.append(info);return ids
    def solve(backend,ids,n):
        sol=solver.solve(ids)
        if ids!=sol['ids']:raise RuntimeError('Coefficient ordering mismatch')
        c=sol['coefficients'];E=sol['energy_Ha'];H=backend.matrix(ids,ids)
        residual=float(np.linalg.norm(H@c-E*c))
        if residual>1e-8:raise RuntimeError('Independent full-space Ritz residual failed')
        return E,c,dict(energy_Ha=E,actual_d=len(ids),spin_square=0.,residual_norm=residual,
            full_S2_vector_norm=sol['full_S2_vector_norm'],singlet_dimension=sol['singlet_dimension'],selected_ids=ids,
            spin_complete=True)
    native.selected=selected;native.raw_solve=solve
    result=native.run(case,seed,'adapt-qsci-spin-bundle',1024,64,8)
    folder=OUTPUT/'adapt-controls/runs/adapt-qsci-spin-bundle'/case/f'Ns1024-D64-{seed}'
    write(folder/'modified-method.json',dict(method='ADAPT-QSCI with HF-first spin-complete frequency-budget CI',
        is_original_paper_algorithm=False,selection_records=selection_records,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        physical_reference='HF product state, no prepared CI eigenvector',
        source_equations='https://arxiv.org/html/2311.01105v2; core pool/gradient/angle already independently qualified'))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--case',required=True);p.add_argument('--seed',required=True,type=int)
    a=p.parse_args();run(a.case,a.seed)
