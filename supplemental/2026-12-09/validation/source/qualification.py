"""Independent numerical qualification of the pinned RAACS inputs and runtime."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key] = '1'
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[3]/'reference'))
import hashlib
import itertools
import json
import time
import numpy as np
import scipy.sparse as sp
from pyscf import fci, lib
from benchmark.integral_hamiltonian import IntegralHamiltonian

ORIGINAL = Path('/LOCAL_STUDY_SOURCES')
REFERENCES = ORIGINAL/'ceo-sampler-benchmark/results/standard-v1/references'
OUTPUT = Path(os.environ.get('RAACS_VALIDATION_OUTPUT', ROOT.parents[1]/'h12-inputs'))
CASES = ('LiH_R1.5','LiH_R3.0','BeH2_R1.3','BeH2_R2.5','H6_R1.4','H6_R2.2')

def plain(x):
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,np.generic): return x.item()
    raise TypeError(type(x).__name__)

def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,default=plain).encode()).hexdigest()

def write(path,x):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    data=json.dumps(x,sort_keys=True,indent=2,default=plain,allow_nan=False)+'\n'
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(data);tmp.replace(path)

def physical(case):
    folder=REFERENCES/case
    ref=json.loads((folder/'reference.json').read_text())
    data=(folder/'reference.npz').read_bytes()
    if hashlib.sha256(data).hexdigest()!=ref['artifact_sha256']['reference.npz']:
        raise ValueError('Input checksum mismatch')
    with np.load(folder/'reference.npz',allow_pickle=False) as a:
        h,g=a['h1'].copy(),a['eri'].copy()
    backend=IntegralHamiltonian.from_saved_integrals(h,g,ref['hf_id'],ref['rhf_energy'])
    meta=dict(problem_id=digest([h,g,backend.core]),norb=ref['n_orbitals'],n_qubits=ref['n_qubits'],
              hf_id=ref['hf_id'],hf_energy_Ha=ref['rhf_energy'],core_energy=backend.core,
              nalpha=ref['nalpha'],nbeta=ref['nbeta'])
    return meta,h,g

def qualify(case):
    start=time.perf_counter();m,h,g=physical(case);folder=REFERENCES/case
    reference=json.loads((folder/'reference.json').read_text())
    archived=sp.load_npz(folder/'hamiltonian.npz')
    ids=[]
    for a in itertools.combinations(range(m['norb']),m['nalpha']):
        for b in itertools.combinations(range(m['norb']),m['nbeta']):
            ids.append(sum(1<<(m['n_qubits']-1-2*i) for i in a)+sum(1<<(m['n_qubits']-2-2*i) for i in b))
    ids=np.array(sorted(ids))
    backend=IntegralHamiltonian(h,g,m['core_energy'])
    matrix=backend.matrix(ids,ids)
    matrix_difference=float(np.max(abs(matrix-archived[ids][:,ids].toarray())))
    eigenvalues,eigenvectors=np.linalg.eigh(matrix)
    solver=fci.direct_spin1.FCI();solver.verbose=0;solver.conv_tol=1e-12
    energy,ci=solver.kernel(h,g,m['norb'],(m['nalpha'],m['nbeta']),ecore=m['core_energy'])
    s2=float(fci.spin_op.spin_square(ci,m['norb'],(m['nalpha'],m['nbeta']))[0])
    errors=dict(matrix_max_abs_difference_Ha=matrix_difference,
                sector_ground_minus_saved_FCI_Ha=float(eigenvalues[0]-reference['fci_energy']),
                pyscf_ground_minus_saved_FCI_Ha=float(energy-reference['fci_energy']),
                HF_matrix_minus_saved_HF_Ha=float(archived[m['hf_id'],m['hf_id']].real-reference['rhf_energy']),
                eigenpair_residual=float(np.linalg.norm(matrix@eigenvectors[:,0]-eigenvalues[0]*eigenvectors[:,0])),
                FCI_spin_square=s2)
    passed=all(abs(x)<1e-8 for x in errors.values()) and solver.converged
    result=dict(case=case,passed=bool(passed),checks=errors,sector_dimension=len(ids),
                reference_energy_Ha=float(energy),seconds=time.perf_counter()-start,
                source_reference_sha256=hashlib.sha256((folder/'reference.json').read_bytes()).hexdigest(),
                reference_coefficients_used_in_sampler=False)
    write(OUTPUT/'qualification'/f'{case}.json',result)
    print(json.dumps(result),flush=True)
    if not passed: raise RuntimeError('Qualification failed: '+case)
    return result

if __name__=='__main__':
    lib.num_threads(1)
    rows=[qualify(case) for case in CASES]
    write(OUTPUT/'qualification/summary.json',{'all_passed':all(r['passed'] for r in rows),'cases':rows})
