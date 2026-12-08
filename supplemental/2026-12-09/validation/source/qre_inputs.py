"""H12/STO-3G physical inputs and centered CAS(8,8) QRE reference.

Only the reduced CAS reference is available to the proposed method. Full CAS12
FCI data, if computed later, must be stored in separate audit-only artifacts.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,hashlib,json,time
from collections import defaultdict
import numpy as np
from pyscf import gto,scf,mcscf,ao2mo,lib,fci
from qualification import OUTPUT,write,digest
from benchmark.integral_hamiltonian import IntegralHamiltonian
from classical_controls import spin_complete,spin_squared_action
from qre_math import embed_pyscf_ci

BASE=OUTPUT/'qre-full-workflow-v1'

def build(R,n=12):
    case=f'H{n}_R{R:.1f}';folder=BASE/'inputs'/case
    if (folder/'qualification.json').exists():return json.loads((folder/'qualification.json').read_text())
    lib.num_threads(1);start=time.perf_counter();geometry=[('H',(0,0,i*R)) for i in range(n)]
    mol=gto.M(atom=geometry,unit='Angstrom',basis='sto-3g',charge=0,spin=0,symmetry=False,verbose=0)
    mf=scf.RHF(mol);mf.conv_tol=1e-12;mf.conv_tol_grad=1e-10;mf.max_cycle=200;mf.kernel()
    assert mf.converged
    h=mf.mo_coeff.T@mf.get_hcore()@mf.mo_coeff;g=ao2mo.restore(1,ao2mo.kernel(mol,mf.mo_coeff),n);core=float(mol.energy_nuc())
    active=n-4;cas=mcscf.CASCI(mf,active,(active//2,active//2));cas.fcisolver.conv_tol=1e-13;cas.fcisolver.max_cycle=300
    cas.fcisolver.conv_tol_residual=1e-9;cas.fcisolver.max_space=60;cas.fcisolver.lindep=1e-20
    cas.kernel();assert cas.fcisolver.converged
    strings=fci.cistring.make_strings(range(active),active//2)
    reference=embed_pyscf_ci(cas.ci,strings,n,2,active,2)
    ids=np.array(sorted(reference));coeff=np.array([reference[x] for x in ids]);backend=IntegralHamiltonian(h,g,core)
    # Full embedded CAS-space residual independently computed by Slater-Condon.
    action=np.empty(len(ids))
    for k in range(0,len(ids),128):action[k:k+128]=backend.matrix(ids[k:k+128],ids)@coeff
    E=float(np.dot(coeff,action));residual=float(np.linalg.norm(action-cas.e_tot*coeff))
    if abs(E-cas.e_tot)>1e-8 or residual>1e-8:
        diagnostic=dict(independent_energy_Ha=E,pyscf_energy_Ha=float(cas.e_tot),energy_difference_Ha=E-float(cas.e_tot),residual=residual)
        write(folder/'initial-mapping-diagnostic.json',diagnostic)
        raise RuntimeError(f'Reduced-CAS mapping check failed: {diagnostic}')
    rank=np.lexsort((ids,-abs(coeff)**2));number=int(np.searchsorted(np.cumsum(abs(coeff[rank])**2),.99)+1)
    retained=np.array(spin_complete(ids[rank[:number]],n));truncated=np.array([reference[x] for x in retained]);norm=float(np.linalg.norm(truncated));truncated/=norm
    spin_action=defaultdict(float)
    for x,c in zip(retained,truncated):
        for y,value in spin_squared_action(int(x),n).items():spin_action[y]+=value*c
    spin_residual=float(np.linalg.norm(list(spin_action.values())));assert spin_residual<1e-8
    folder.mkdir(parents=True,exist_ok=True);np.savez_compressed(folder/'integrals.npz',h1=h,eri=g)
    np.savez_compressed(folder/'reference.npz',ids=retained,coefficients=truncated)
    np.savez_compressed(folder/'reference-audit.npz',full_ids=ids,full_coefficients=coeff,orbital_coefficients=mf.mo_coeff,orbital_energies=mf.mo_energy)
    m=dict(case=case,norb=n,n_qubits=2*n,nalpha=n//2,nbeta=n//2,hf_id=sum(1<<(2*n-1-q) for q in range(n)),
        core_energy=core,hf_energy_Ha=float(mf.e_tot),geometry_Angstrom=geometry,basis='STO-3G',charge=0,spin=0,
        orbital_basis='canonical RHF, symmetry=False',reference_active_orbitals=list(range(2,n-2)),
        frozen_occupied_reference=[0,1],frozen_empty_reference=[n-2,n-1],problem_id=digest([h,g,core]),
        artifact_hashes={p:hashlib.sha256((folder/p).read_bytes()).hexdigest() for p in ('integrals.npz','reference.npz')})
    write(folder/'physical.json',m)
    q=dict(status='PASSED',case=case,full_reduced_CAS_dimension=len(ids),reduced_CAS_energy_Ha=float(cas.e_tot),
        independent_CAS_energy_difference_Ha=E-float(cas.e_tot),independent_CAS_residual=residual,
        reference_before_spin_completion=number,reference_dimension=len(retained),reference_retained_weight=norm**2,
        truncated_reference_S2_residual=spin_residual,wall_seconds=time.perf_counter()-start,
        full_target_FCI_used=False,scope='Physical Hamiltonian and reduced CAS reference, not full QRE workflow')
    write(folder/'qualification.json',q);print(json.dumps(q),flush=True);return q

def load(case):
    folder=BASE/'inputs'/case;m=json.loads((folder/'physical.json').read_text())
    for name,sha in m['artifact_hashes'].items():assert hashlib.sha256((folder/name).read_bytes()).hexdigest()==sha
    with np.load(folder/'integrals.npz') as a:h=a['h1'].copy();g=a['eri'].copy()
    with np.load(folder/'reference.npz') as a:ids=a['ids'].copy();c=a['coefficients'].copy()
    return m,h,g,ids,c

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--R',type=float,required=True);p.add_argument('--n',type=int,default=12);a=p.parse_args();build(a.R,a.n)
