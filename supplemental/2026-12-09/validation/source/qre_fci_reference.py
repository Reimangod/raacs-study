"""Full target FCI reference for scoring only; never loaded by QRE selection."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,time,json
import numpy as np
from pyscf import fci,lib
from qualification import write
from qre_inputs import BASE,load

def run(case):
    out=BASE/'audit-only-FCI'/case
    if (out/'result.json').exists():return
    if (out/'started.json').exists():raise RuntimeError('Reconcile prior FCI job')
    lib.num_threads(1);m,h,g,_,_=load(case);n=m['norb'];ne=(m['nalpha'],m['nbeta'])
    write(out/'started.json',dict(pid=os.getpid(),unix=time.time()));t=time.perf_counter()
    solver=fci.direct_spin1.FCI();solver.conv_tol=1e-11;solver.conv_tol_residual=1e-7;solver.max_cycle=300;solver.max_space=30;solver.lindep=1e-18
    E,c=solver.kernel(h,g,n,ne,ecore=m['core_energy']);s2,multiplicity=fci.spin_op.spin_square(c,n,ne)
    h2=solver.absorb_h1e(h,g,n,ne,.5);res=float(np.linalg.norm(solver.contract_2e(h2,c,n,ne)-(E-m['core_energy'])*c))
    if not solver.converged or res>1e-6 or abs(s2)>1e-6:raise RuntimeError(f'FCI convergence/spin: {solver.converged} {res} {s2}')
    np.savez_compressed(out/'fci.npz',coefficients=c)
    result=dict(status='PASSED',case=case,energy_Ha=float(E),residual=res,spin_square=float(s2),dimension=c.size,
        wall_seconds=time.perf_counter()-t,scope='Reference scoring only; algorithm modules never load this directory')
    write(out/'result.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--case',required=True);a=p.parse_args();run(a.case)
