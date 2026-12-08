"""Check whether a classical gain persists at no greater determinant AND singlet dimension."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[name]='1'
import hashlib,json,math
from pathlib import Path
import numpy as np
from pyscf import fci
from large_cas_proposal import CASES,BASE as ORIGINAL,PHYSICAL,frozen,Solver,solve_space
from classical_controls import product_ids,projector
from qualification import OUTPUT,write

BASE=OUTPUT/'large-cas-singlet-cap-v1'
def main():
    write(BASE/'protocol.json',dict(cases=CASES,preselected_width=8,source='Lowest (least expensive) predeclared width in CASCI experiment. Retain prefix of same ranked spin strings, subject to both size bounds.',
         bounds='At most the fixed-bank R and at most the actual dimension of its strict singlet eigenspace; take maximal prefix satisfying both.',
         reuse='Archived ideal fixed-bank output; no random trials, no time matching.',
         software_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    rows=[]
    for case in CASES:
        width=8;m=json.loads((PHYSICAL/case/'problem.json').read_text())
        with np.load(PHYSICAL/case/'integrals.npz') as z:h,g=z['h1'],z['eri']
        w=json.loads((ORIGINAL/case/'8.json').read_text());lo=w['lo'];k=m['nalpha']-lo
        heff,ger,core=frozen(h,g,m['core_energy'],lo,lo+width)
        s=fci.direct_spin0.FCI();s.conv_tol=1e-13;s.conv_tol_residual=1e-7;s.lindep=1e-20;s.max_space=24;s.max_cycle=350
        s.pspace_size=0;s.verbose=0;dim=math.comb(width,k);guess=np.zeros((dim,dim));guess[0,0]=1
        e,v=s.kernel(heff,ger,width,(k,k),ci0=guess,ecore=core);assert s.converged and abs(e-w['subspace_FCI_Ha'])<1e-9
        p=(v*v).sum(axis=0)+(v*v).sum(axis=1)
        strings=(fci.cistring.make_strings(range(width),k)<<lo)|((1<<lo)-1)
        hf=(1<<m['nalpha'])-1
        order=[hf]+[int(strings[i]) for i in sorted((i for i,st in enumerate(strings) if st!=hf),key=lambda i:(-round(float(p[i]),14),int(strings[i])))]
        old=json.loads((OUTPUT/'large-fixed-bank-energy-v1'/f'{case}.json').read_text())
        ideal=old['summary']['ideal_strings'];orig=next(r for r in old['spaces'] if r['strings']==ideal)
        r=len(ideal);max_s=orig['singlet_dimension']
        assert sorted(order[:r])==w['final']['strings']
        dims=[]
        for j in range(1,r+1):
            dims.append(projector(product_ids(order[:j],m['norb']),m['norb']).shape[1])
        assert dims==sorted(dims)
        sel=max(i+1 for i,d in enumerate(dims) if d<=max_s)
        result=solve_space(Solver(m,h,g),m,h,g,sorted(order[:sel]))
        assert result['actual_D']<=orig['actual_D'] and result['singlet_dimension']<=max_s
        rows.append(dict(case=case,reference_R=r,reference_singlet_dimension=max_s,reference_D=orig['actual_D'],
               chosen_R=sel,ordered_singlet_dimensions=dims,final=result,reference_Ha=orig['singlet_energy_Ha'],
               classical_minus_fixed_circuit_mHa=1000*(result['singlet_energy_Ha']-orig['singlet_energy_Ha'])))
    write(BASE/'result.json',dict(rows=rows,actual_QPU_shots=0))
    print([(r['case'],r['chosen_R'],r['classical_minus_fixed_circuit_mHa']) for r in rows])
if __name__=='__main__':main()
