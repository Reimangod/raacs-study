"""Independent molecular fixtures for arXiv:2311.01105v2 numerical settings.

Reference-state coefficients are stored separately and are not loaded by the
ADAPT trial runner. Published R values are explicit reproduction parameters.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,hashlib,time
from itertools import combinations
import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from pyscf import gto,scf,ao2mo,fci,mcscf,lib
import openfermion as of
from openfermion.chem.molecular_data import spinorb_from_spatial
from qualification import OUTPUT,write,digest
from benchmark.integral_hamiltonian import IntegralHamiltonian
from adapt_math import paper_pool

INPUTS=OUTPUT/'adapt-paper-reproduction/inputs'
CASES={'H4_R1.0':dict(element='H',atoms=4,R=1.,norb=4,nelec=4,paper_R=14,Ns=100000),
       'H6_R1.0':dict(element='H',atoms=6,R=1.,norb=6,nelec=6,paper_R=119,Ns=5000000)}
for R in (1.1,1.3,1.5,1.7,2.):CASES[f'N2_R{R:.1f}']=dict(element='N',atoms=2,R=R,norb=6,nelec=6,paper_R=52,Ns=5000000)

def load(case):
    folder=INPUTS/case;m=json.loads((folder/'physical.json').read_text())
    for name,sha in m['artifact_hashes'].items():assert hashlib.sha256((folder/name).read_bytes()).hexdigest()==sha
    with np.load(folder/'integrals.npz',allow_pickle=False) as a:h=a['h1'].copy();g=a['eri'].copy()
    H=sparse.load_npz(folder/'hamiltonian.npz');return m,h,g,H

def build(case,spec):
    folder=INPUTS/case
    if (folder/'qualification.json').exists():return json.loads((folder/'qualification.json').read_text())
    lib.num_threads(1);start=time.perf_counter()
    atoms=[(spec['element'],(0,0,i*spec['R'])) for i in range(spec['atoms'])]
    use_symmetry=spec.get('symmetry',False)
    mol=gto.M(atom=atoms,unit='Angstrom',basis='sto-3g',charge=0,spin=0,symmetry=use_symmetry,verbose=0)
    mf=scf.RHF(mol);mf.conv_tol=1e-12;mf.conv_tol_grad=1e-10;mf.max_cycle=200;mf.kernel()
    if not mf.converged:raise RuntimeError('RHF did not converge')
    ncore=(mol.nelectron-spec['nelec'])//2;n=spec['norb'];nq=2*n;na=nb=spec['nelec']//2
    cas=mcscf.CASCI(mf,n,(na,nb));h,core=cas.get_h1eff();g=ao2mo.restore(1,cas.get_h2eff(),n)
    solver=fci.direct_spin1.FCI();solver.conv_tol=1e-12;solver.max_cycle=200
    E,ci=solver.kernel(h,g,n,(na,nb),ecore=core)
    if not solver.converged:raise RuntimeError('Reference FCI did not converge')
    one,two=spinorb_from_spatial(h,g.transpose(0,2,3,1));H=of.get_sparse_operator(of.InteractionOperator(core,one,.5*two),n_qubits=nq).tocsr()
    hf=sum(1<<(nq-1-q) for q in range(2*na));sector=[]
    for a in combinations(range(n),na):
        for b in combinations(range(n),nb):sector.append(sum(1<<(nq-1-2*i) for i in a)+sum(1<<(nq-2-2*i) for i in b))
    sector=sorted(sector);Hs=H[sector][:,sector].toarray();ew,ev=eigh(Hs);reference=ev[:,0]
    order=np.lexsort((sector,-abs(reference)**2));weights=abs(reference[order])**2
    Rdelta=int(np.searchsorted(np.cumsum(weights),1-1e-4)+1)
    top=[sector[i] for i in order[:spec['paper_R']]];top_E=float(eigh(H[top][:,top].toarray(),eigvals_only=True)[0])
    backend=IntegralHamiltonian(h,g,core);matrix_difference=float(np.max(abs(backend.matrix(sector,sector)-Hs)))
    S=of.get_sparse_operator(of.s_squared_operator(n),n_qubits=nq).tocsr()
    spin=float(np.vdot(reference,S[sector][:,sector]@reference).real)
    checks=dict(FCI_vs_independent_diagonalization_Ha=float(E-ew[0]),HF_energy_difference_Ha=float(H[hf,hf].real-mf.e_tot),
        Slater_Condon_vs_OpenFermion_max_Ha=matrix_difference,reference_spin_square=spin,
        FCI_eigenpair_residual=float(np.linalg.norm(Hs@reference-ew[0]*reference)))
    if max(abs(x) for x in checks.values())>1e-8:raise RuntimeError(checks)
    folder.mkdir(parents=True,exist_ok=True);np.savez_compressed(folder/'integrals.npz',h1=h,eri=g)
    sparse.save_npz(folder/'hamiltonian.npz',H)
    np.savez_compressed(folder/'reference-audit-only.npz',sector_ids=sector,coefficients=reference,orbital_coefficients=mf.mo_coeff,orbital_energies=mf.mo_energy)
    physical=dict(problem_id=digest([h,g,float(core)]),case=case,norb=n,n_qubits=nq,nalpha=na,nbeta=nb,hf_id=hf,
        hf_energy_Ha=float(mf.e_tot),core_energy=float(core),basis='STO-3G',geometry_Angstrom=atoms,charge=0,spin=0,
        orbital_basis=f'canonical RHF, symmetry={use_symmetry}, ascending orbital energy',frozen_doubly_occupied_orbitals=list(range(ncore)),
        active_orbitals=list(range(ncore,ncore+n)),artifact_hashes={name:hashlib.sha256((folder/name).read_bytes()).hexdigest() for name in ('integrals.npz','hamiltonian.npz')})
    write(folder/'physical.json',physical)
    result=dict(status='PASSED',case=case,checks=checks,reference_energy_Ha=float(ew[0]),published_R=spec['paper_R'],
        R_from_1_minus_1e4_weight=Rdelta,published_R_matches_computed=(Rdelta==spec['paper_R']),
        top_published_R_energy_error_mHa=1000*(top_E-ew[0]),pool_size=len(paper_pool(nq)),
        sector_dimension=len(sector),physical_sha256=hashlib.sha256((folder/'physical.json').read_bytes()).hexdigest(),
        wall_seconds=time.perf_counter()-start,FCI_use='reproduction input qualification and scoring only; no FCI coefficients in algorithm',
        paper='https://arxiv.org/html/2311.01105v2 Sec4.1/4.2 and SI S1-S3')
    write(folder/'qualification.json',result);print(json.dumps(result),flush=True);return result

def main():
    rows=[build(case,spec) for case,spec in CASES.items()]
    write(INPUTS/'qualification.json',dict(status='PASSED',cases=rows,scope='physical inputs; does not assert algorithm trajectories reproduce published figures'))

if __name__=='__main__':main()
