"""Use a smaller CASCI calculation as a classical sampling distribution at fixed R."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[name]='1'
import hashlib,json,math,time
from pathlib import Path
import numpy as np
from pyscf import fci
from qualification import OUTPUT,write
from large_reference import frozen
from large_fixed_bank_energy import CASES,PHYSICAL,Solver,solve_space

BASE=OUTPUT/'large-cas-proposal-v1'
def trial(case,width):
    p=PHYSICAL/case
    m=json.loads((p/'problem.json').read_text())
    with np.load(p/'integrals.npz') as z:h,g=z['h1'],z['eri']
    for name,v in [('h1',h),('eri',g)]:
        assert hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()==m['physical_arrays_sha256'][name]
    lo=0 if case.startswith('N2') else m['norb']-width
    hi=lo+width;k=m['nalpha']-lo
    h1,g2,core=frozen(h,g,m['core_energy'],lo,hi)
    clock=time.process_time(); wall=time.monotonic()
    solver=fci.direct_spin0.FCI()
    solver.conv_tol=1e-13;solver.conv_tol_residual=1e-7;solver.lindep=1e-20;solver.max_space=24;solver.max_cycle=350
    solver.pspace_size=0;solver.verbose=0
    dim=math.comb(width,k);guess=np.zeros((dim,dim));guess[0,0]=1
    energy,vec=solver.kernel(h1,g2,width,(k,k),ci0=guess,ecore=core)
    assert solver.converged and abs(np.vdot(vec,vec)-1)<1e-8
    total=(vec**2).sum(axis=0)+(vec**2).sum(axis=1)
    strs=(fci.cistring.make_strings(range(width),k)<<lo)|((1<<lo)-1)
    hf=(1<<m['nalpha'])-1
    rank=sorted((i for i,s in enumerate(strs) if s!=hf),key=lambda i:(-round(float(total[i]),14),int(strs[i])))
    r=32 if case.startswith('N2') else 12
    selected=sorted([hf]+[int(strs[i]) for i in rank[:r-1]])
    assert len(selected)==r
    selection_cpu=time.process_time()-clock;selection_wall=time.monotonic()-wall
    solver_full=Solver(m,h,g)
    result=solve_space(solver_full,m,h,g,selected)
    assert result['actual_D']==r*r and result['singlet_energy_Ha']>=energy-1e-7
    s2=float(np.linalg.norm(fci.spin_op.contract_ss(vec,width,(k,k))))
    assert s2<1e-5
    # The prior diagnostic and RAACS energies first enter here, after the selection.
    independent=json.loads((OUTPUT/'large-reference-v1/recalculation'/case/f'{lo}-{hi}'/'result.json').read_text())
    assert abs(independent['energy_Ha']-energy)<1e-7
    ref=json.loads((OUTPUT/'large-fixed-bank-energy-v1'/f'{case}.json').read_text())['summary']
    assert len(ref['ideal_strings'])==r
    write(BASE/case/f'{width}.json',dict(case=case,width=width,lo=lo,active_electrons=2*k,pair_strings=dim,
       dimension=dim**2,subspace_FCI_Ha=energy,subspace_FCI_S2_norm=s2,selection_CPU=selection_cpu,
       selection_wall=selection_wall,final=result,actual_QPU_shots=0,
       classical_minus_circuit_mHa=1000*(result['singlet_energy_Ha']-ref['ideal_energy_Ha']),
       independent_CAS_E_difference_Ha=energy-independent['energy_Ha'],total_CPU_with_audit=time.process_time()-clock))
    print(case,width,result['singlet_energy_Ha'],flush=True)

if __name__=='__main__':
    write(BASE/'protocol.json',dict(cases=CASES,widths=[8,10,12],R_by_case=[32,32,12],
       method='Obtain a classical coefficient vector by truncated fixed-orbital CASCI, then rank full-space spin strings by sum of alpha and beta occupation-string probabilities. Force HF and use exact singlet physical diagonalization in R x R.',
       scope='System-matched actual product dimension. Intermediate classical CI dimension can be larger than final CI. Compare all widths, no post-hoc best as sole comparator. Not a CPU-time-matched or native QRE test.',
       source='Original physical integrals and fixed HF occupations only used to rank; no self-reported full-system FCI, DMRG, or RAACS observations.',
       script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    for w in (8,10,12):
        for case in CASES:
            trial(case,w)
    write(BASE/'terminal.json',dict(completed=9))
