"""Verify that N2 input variants differ by rotations within the same active space."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,numpy as np
from pyscf import gto
from qualification import write
from paper_adapt_inputs import INPUTS,load

def main():
    rows=[]
    for R in (1.1,1.3,1.5,1.7,2.):
        a=f'N2_R{R:.1f}';b=a+'_symmetry';ma,ha,ga,_=load(a);mb,hb,gb,_=load(b)
        with np.load(INPUTS/a/'reference-audit-only.npz') as x:Ca=x['orbital_coefficients'];ea=x['orbital_energies']
        with np.load(INPUTS/b/'reference-audit-only.npz') as x:Cb=x['orbital_coefficients'];eb=x['orbital_energies']
        mol=gto.M(atom=[('N',(0,0,0)),('N',(0,0,R))],unit='Angstrom',basis='sto-3g',charge=0,spin=0,verbose=0)
        U=Ca.T@mol.intor('int1e_ovlp')@Cb;active=U[4:,4:]
        transformed=np.einsum('pi,qj,rk,sl,pqrs->ijkl',active,active,active,active,ga,optimize=True)
        checks=dict(full_orthogonality=float(np.max(abs(U.T@U-np.eye(10)))),
            active_orthogonality=float(np.max(abs(active.T@active-np.eye(6)))),
            active_frozen_mixing=float(max(np.max(abs(U[:4,4:])),np.max(abs(U[4:,:4])))),
            one_body_rotation_Ha=float(np.max(abs(active.T@ha@active-hb))),
            two_body_rotation_Ha=float(np.max(abs(transformed-gb))),
            max_mixing_between_nondegenerate_orbitals=float(np.max(abs(U[np.abs(ea[:,None]-eb[None,:])>1e-6]))))
        # A dimensionless orbital-mixing threshold is not an integral accuracy
        # test. Retain its measured value rather than claiming exact degeneracy.
        mixing=checks.pop('max_mixing_between_nondegenerate_orbitals')
        assert max(checks.values())<1e-8,checks
        qa=json.loads((INPUTS/a/'qualification.json').read_text());qb=json.loads((INPUTS/b/'qualification.json').read_text())
        rows.append(dict(R_Angstrom=R,checks=checks,nondegenerate_mixing_diagnostic=mixing,orbital_overlap=U.tolist(),
            nonsymmetric_R=qa['R_from_1_minus_1e4_weight'],symmetric_R=qb['R_from_1_minus_1e4_weight'],
            nonsymmetric_top52_error_mHa=qa['top_published_R_energy_error_mHa'],symmetric_top52_error_mHa=qb['top_published_R_energy_error_mHa'],
            FCI_difference_Ha=qa['reference_energy_Ha']-qb['reference_energy_Ha']))
    write(INPUTS/'orbital-rotation-diagnostic.json',dict(status='PASSED',cases=rows,
        scope='posthoc input diagnostics; reference coefficients never supplied to adaptive selection',
        interpretation='equal active space and Hamiltonian under the verified orbital rotation; determinant truncation depends on orbital representation',
        qualification_revision='Initial joint <1e-7 check failed at nondegenerate mixing 1.6451550883866427e-7 while integral differences were below 6.1e-12Ha. This diagnostic is now retained, not asserted zero. Equivalence passes only if active subspace and transformed integral errors are <1e-8.'))
    print(json.dumps([dict(R=x['R_Angstrom'],checks=x['checks']) for x in rows]),flush=True)

if __name__=='__main__':main()
