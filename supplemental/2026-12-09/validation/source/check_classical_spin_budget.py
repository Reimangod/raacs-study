"""Independent archived-H/OpenFermion check of all D64 classical outputs."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import json
import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from openfermion import get_sparse_operator,s_squared_operator
from qualification import OUTPUT,REFERENCES,physical,write

rows=[]
for r in json.loads((OUTPUT/'classical-spin-budget/results.json').read_text())['results']:
    if r['D_cap']!=64: continue
    m,_,_=physical(r['case']); ids=r['final']['ids']
    H=sparse.load_npz(REFERENCES/r['case']/'hamiltonian.npz')
    S=get_sparse_operator(s_squared_operator(m['norb']),n_qubits=m['n_qubits']).tocsr()
    block=S[ids][:,ids].toarray(); w,v=eigh(block); Q=v[:,abs(w)<1e-10]
    energy=float(eigh(Q.T@H[ids][:,ids].toarray()@Q,eigvals_only=True)[0])
    outside=S[:,ids].tolil(); outside[ids,:]=0
    closure=float(sparse.linalg.norm(outside.tocsr()))
    delta=abs(energy-r['final']['energy_Ha'])
    assert delta<1e-10 and closure<1e-12 and len(ids)<=64
    rows.append(dict(case=r['case'],criterion=r['criterion'],per_determinant=r['per_determinant'],
                     actual_d=len(ids),singlet_dimension=Q.shape[1],energy_Ha=energy,
                     independent_energy_difference_Ha=delta,S2_outside_norm=closure))
out=dict(status='PASSED',conditions=len(rows),checks=rows,
         scope='Independent selected-space energy and spin closure; no new optimization trials')
write(OUTPUT/'classical-spin-budget/independent-check.json',out)
print(json.dumps(dict(status=out['status'],conditions=len(rows),max_energy_difference_Ha=max(r['independent_energy_difference_Ha'] for r in rows))))
