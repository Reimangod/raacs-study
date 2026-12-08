"""Qualify author integrals; solve nested CI spaces and repeat N2 FCI independently."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import hashlib,json,lzma,math,sys,time
from pathlib import Path
import numpy as np
from pyscf import ao2mo, fci, lib, symm
from pyscf.fci import direct_spin1_symm
from qualification import OUTPUT,write
from large_fixed_bank_energy import PHYSICAL,CASES
from benchmark.integral_hamiltonian import IntegralHamiltonian

BASE=OUTPUT/'large-reference-v1'
ARCHIVE=BASE/'author-archive'
def physical(case):
    source=(ARCHIVE/f'{case}.json.xz').read_bytes()
    m=json.loads((PHYSICAL/case/'problem.json').read_text())
    assert hashlib.sha256(source).hexdigest()==m['source']['archive_sha256']
    ref=json.loads(lzma.decompress(source))
    n=ref['norb']
    h=np.asarray(ref['one_body_integrals'])
    g=ao2mo.restore(1,np.asarray(ref['two_body_integrals']),n)
    if ref['mo_coeff'] is not None:
        U=np.asarray(ref['mo_coeff'])
        assert np.max(abs(U.T@U-np.eye(n)))<1e-12
        h=U.T@h@U
        g=np.einsum('pqrs,pi,qj,rk,sl->ijkl',g,U,U,U,U,optimize=True)
    assert ref['nelec']==[m['nalpha'],m['nbeta']] and n==m['norb']
    assert m['hf_id']==sum(1<<(2*n-1-j) for j in range(2*m['nalpha']))
    assert ref['core_energy']==m['core_energy'] and ref['hf_energy']==m['hf_energy_Ha']
    with np.load(PHYSICAL/case/'integrals.npz') as z:
        for key,v in [('h1',h),('eri',g)]:
            assert np.array_equal(v,z[key])
            assert hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()==m['physical_arrays_sha256'][key]
    hf=m['hf_id']
    assert abs(IntegralHamiltonian(h,g,m['core_energy']).matrix([hf],[hf])[0,0]-m['hf_energy_Ha'])<1e-8
    return m,ref,h,g

def frozen(h,g,core,lo,hi):
    f=np.arange(lo); sl=slice(lo,hi)
    e=core+2*h.diagonal()[:lo].sum()
    heff=h[sl,sl].copy()
    for i in f:
        e+=sum(2*g[i,i,j,j]-g[i,j,j,i] for j in f)
        heff+=2*g[sl,sl,i,i]-g[sl,i,i,sl]
    return heff,np.ascontiguousarray(g[sl,sl,sl,sl]),e

def fit(case,lo,hi):
    output=BASE/'recalculation'/case/f'{lo}-{hi}'
    if (output/'result.json').exists():
        return
    output.mkdir(exist_ok=True,parents=True)
    m,ref,h,g=physical(case)
    t,cpu=time.monotonic(),time.process_time()
    n=hi-lo; k=m['nalpha']-lo
    heff,ger,ec=frozen(h,g,m['core_energy'],lo,hi)
    # Compare a block of determinants before/after freezing, including off-diagonal elements.
    from itertools import combinations
    nr=m['norb']
    def bit_id(alpha,beta,orb):
        return sum(1<<(2*orb-1-2*i) for i in alpha)+sum(1<<(2*orb-2-2*i) for i in beta)
    rng=np.random.default_rng(19432)
    occ=list(combinations(range(n),k))
    small=[];large=[]
    for _ in range(24):
        a=occ[rng.integers(len(occ))];b=occ[rng.integers(len(occ))]
        small.append(bit_id(a,b,n))
        large.append(bit_id(list(range(lo))+[i+lo for i in a],list(range(lo))+[i+lo for i in b],nr))
    block_delta=float(np.max(abs(IntegralHamiltonian(heff,ger,ec).matrix(small,small)-
                    IntegralHamiltonian(h,g,m['core_energy']).matrix(large,large))))
    assert block_delta<1e-9
    spatial=None; leakage=0.
    if case.startswith('N2'):
        labels=[symm.irrep_name2id('Dooh',v)%10 for v in ref['orbital_symmetries'][2:]]
        assert len(labels)==m['norb']
        spatial=np.array(labels[lo:hi])
        pair=spatial[:,None]^spatial
        leakage=max(np.max(abs(heff[pair!=0]),initial=0.),
                    np.max(abs(ger[(pair[:,:,None,None]^pair[None,None,:,:])!=0]),initial=0.))
        assert leakage<1e-9
        solver=direct_spin1_symm.FCI()
        solver.orbsym=spatial
        solver.wfnsym=0
    else:
        solver=fci.direct_spin0.FCI()
    solver.max_memory=1400
    solver.max_cycle=350
    solver.max_space=20
    solver.conv_tol=1e-13
    solver.conv_tol_residual=8e-8
    solver.lindep=1e-20
    solver.pspace_size=0
    solver.verbose=0
    with (output/'started.json').open('x') as file:
        json.dump(dict(pid=os.getpid(),unix=time.time(),lo=lo,hi=hi),file)
    dimension=math.comb(n,k)
    guess=np.zeros((dimension,dimension))
    guess[0,0]=1.
    E,vec=solver.kernel(heff,ger,n,(k,k),ci0=guess,ecore=ec)
    del guess
    assert solver.converged and np.isfinite(E) and abs(np.linalg.norm(vec)-1)<1e-8
    # Unrestricted Ms=0 Hamiltonian action independently of D2h compression.
    absorbed=fci.direct_spin1.absorb_h1e(heff,ger,n,(k,k),.5)
    hc=fci.direct_spin1.contract_2e(absorbed,vec,n,(k,k))
    residual=float(np.linalg.norm(hc-(E-ec)*vec))
    rayleigh=float(np.vdot(hc,vec).real+ec)
    del hc
    svec=fci.spin_op.contract_ss(vec,n,(k,k))
    s2=float(np.vdot(svec,vec).real);s2res=float(np.linalg.norm(svec))
    if not (residual<2e-6 and abs(rayleigh-E)<1e-8 and s2res<5e-5):
        raise ArithmeticError(f'Unqualified state: E={E}, residual={residual}, Rayleigh={rayleigh}, S2 norm={s2res}')
    exact=lo==0 and hi==m['norb']
    result=dict(case=case,lo_inclusive=lo,hi_exclusive=hi,active_electrons=2*k,active_orbitals=n,
        determinant_dimension=math.comb(n,k)**2,energy_Ha=E,rayleigh_Ha=rayleigh,residual_Ha=residual,
        spin_square=s2,S2_action_norm=s2res,full_parent_active_space=exact,
        max_frozen_block_error_Ha=block_delta,symmetry_leak_Ha=leakage,actual_QPU_shots=0,
        source_integrals_sha256=m['physical_arrays_sha256'],frozen_occupied=list(range(lo)),
        frozen_empty=list(range(hi,m['norb'])),wall_seconds=time.monotonic()-t,CPU_seconds=time.process_time()-cpu,
        comparison_author_FCI_Ha=(E-ref['fci_energy']) if exact and ref['fci_energy'] is not None else None)
    write(output/'result.json',result)
    print(case,lo,hi,E,residual,s2res,flush=True)

def catalogue():
    rows=[]
    for case in CASES:
        m,ref,h,g=physical(case)
        refval=ref['fci_energy'] if ref['fci_energy'] is not None else ref['sci_energy']
        hist=json.loads((OUTPUT/'large-fixed-bank-energy-v1'/f'{case}.json').read_text())['summary']
        rows.append(dict(case=case,problem_id=m['problem_id'],origin=m['source'],spin_input=ref['spin'],
            integrals_identical=True,applied_archive_orbital_rotation=ref['mo_coeff'] is not None,
            core_identical=True,archive_FCI=ref['fci_energy'],archive_SCI=ref['sci_energy'],
            archive_CISD=ref['cisd_energy'],archive_core_Ha=ref['core_energy'],archive_HF=ref['hf_energy'],
            ideal_fixed_bank_Ha=hist['ideal_energy_Ha'],difference_from_external_reference_mHa=1000*(hist['ideal_energy_Ha']-refval),
            source_spin_wavefunction_available=ref['fci_vec'] is not None))
    write(BASE/'archive-comparison.json',dict(rows=rows))

if __name__=='__main__':
    lib.num_threads(1)
    if len(sys.argv)>1:
        fit(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
    else:
        catalogue()
