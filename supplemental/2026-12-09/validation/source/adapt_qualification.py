"""Independent operator, gradient, angle and preparation qualification."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import sys,json,hashlib
import numpy as np
import scipy.sparse as sp
from scipy.linalg import eigh
from qualification import ROOT,OUTPUT,REFERENCES,CASES,physical,write
sys.path.insert(0,str(ROOT/'native'))
from adapt_math import (Pauli,paper_pool,NamedHamiltonian,gradient_data,standard_angle,
    hf_matrices,hf_gradient,hf_root,hf_angle,update_state,circuit,perturbative_target,prepare_target)
from qiskit.quantum_info import Statevector,Pauli as QPauli
from classical_controls import populations


def orbital_energies(m,h,g):
    na=m['nalpha'];f=h+2*np.einsum('pqii->pq',g[:,:,:na,:na])-np.einsum('piiq->pq',g[:,:na,:na,:])
    if np.max(abs(f-np.diag(np.diag(f))))>2e-5:raise RuntimeError('Noncanonical RHF orbitals')
    return np.diag(f)


def source_hashes():
    return {p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in ['adapt_math.py','adapt_qualification.py']}


def qualify():
    assert len(paper_pool(8))==164 and len(paper_pool(12))==1050
    rng=np.random.default_rng(20261201);rows=[]
    for case in CASES:
        m,h,g=physical(case);n=m['n_qubits'];hf=m['hf_id'];H=sp.load_npz(REFERENCES/case/'hamiltonian.npz');backend=NamedHamiltonian(H)
        valid=np.array([x for x in range(1<<n) if tuple(a.bit_count() for a in populations(x,m['norb']))==(m['nalpha'],m['nbeta'])])
        pool=paper_pool(n);ids=rng.choice(valid,size=min(12,len(valid)),replace=False);c=rng.normal(size=len(ids));c/=np.linalg.norm(c)
        state=np.zeros(1<<n,complex);state[ids]=c;A=backend.expectation(ids,c)
        gradients=gradient_data(backend,ids,c,pool)
        errors={'operator':0.,'gradient':0.,'angle_minimum':0.,'hf_gradient':0.,'hf_root':0.}
        test_indices=sorted(set([int(np.argmax([abs(x['C']) for x in gradients])),*map(int,rng.choice(len(pool),16,replace=False))]))
        for index in test_indices:
            p=pool[index];pc=QPauli(p.label).to_matrix(sparse=True)@state;ii,vv=p.act(ids,c)
            actual=np.zeros_like(state);actual[ii]=vv;errors['operator']=max(errors['operator'],float(np.max(abs(actual-pc))))
            step=1e-5
            def E(t):
                v=state*np.cos(t)+1j*pc*np.sin(t);return float(np.vdot(v,H@v).real)
            finite=(E(step)-E(-step))/(2*step);C=gradients[index]['C'];errors['gradient']=max(errors['gradient'],abs(finite-C))
            B=backend.expectation(ii,vv);theta,minimum=standard_angle(A,B,C)
            expected=(A+B)/2-.5*np.hypot(A-B,C)
            errors['angle_minimum']=max(errors['angle_minimum'],abs(E(theta)-expected),abs(minimum-expected))
        # Non-HF random reference verifies overlap-derivative terms, including rS != 0.
        ids2=np.array([x for x in ids if x!=hf]);c2=rng.normal(size=len(ids2));c2/=np.linalg.norm(c2)
        state2=np.zeros(1<<n,complex);state2[ids2]=c2;A2=backend.expectation(ids2,c2);EHF=float(H[hf,hf].real)
        v=float((H.getrow(hf)@state2)[0].real);gg=gradient_data(backend,ids2,c2,pool,hf=hf)
        r_indices=sorted(set(test_indices+[int(np.argmax([abs(x['rS']) for x in gg]))]))
        for index in r_indices:
            p=pool[index];ii,vv=p.act(ids2,c2);data=dict(EHF=EHF,A=A2,B=backend.expectation(ii,vv),v=v,**gg[index])
            finite=(hf_root(1e-5,**data)-hf_root(-1e-5,**data))/(2e-5)
            analytic=hf_gradient(EHF,A2,data['C'],v,data['rH'],data['rS'])
            errors['hf_gradient']=max(errors['hf_gradient'],abs(finite-analytic))
            rotated=update_state(state2,p,.173);hfvector=np.zeros(1<<n);hfvector[hf]=1;V=np.column_stack([hfvector,rotated])
            hd=V.conj().T@(H@V);sd=V.conj().T@V;hm,sm=hf_matrices(.173,**data)
            direct=eigh(hd,sd,eigvals_only=True)[0]
            errors['hf_root']=max(errors['hf_root'],abs(direct-hf_root(.173,**data)),float(np.max(abs(hd-hm))),float(np.max(abs(sd-sm))))
        target_ids,target_c=perturbative_target(backend,valid,hf,orbital_energies(m,h,g),n)
        preparation_failure=None;fidelity=None;preparation_error=None;rotations=[]
        try:
            prepared,rotations,fidelity=prepare_target(n,hf,target_ids,target_c,pool)
            qc=circuit(n,hf,rotations);independent=Statevector.from_instruction(qc).data
            preparation_error=float(1-abs(np.vdot(prepared,independent))**2)
        except RuntimeError as exc:
            if not str(exc).startswith('INITIAL_PREPARATION_FIDELITY_NOT_REACHED'):raise
            preparation_failure=str(exc)
        if max(errors.values())>1e-7 or (preparation_error is not None and abs(preparation_error)>1e-9) or (fidelity is not None and fidelity<1-1e-10):
            raise RuntimeError('ADAPT math qualification failed: '+repr(errors))
        rows.append(dict(case=case,pool_size=len(pool),errors=errors,preparation_fidelity=fidelity,
            preparation_rotation_count=len(rotations),independent_preparation_infidelity=preparation_error,
            HF_separated_preparation_supported=preparation_failure is None,preparation_failure=preparation_failure,passed=True))
    result=dict(all_passed=True,tests=rows,software=source_hashes(),
        scope='mathematical implementation qualification; HF-separated preparation support is case-specific; not a reproduction of published benchmark figures')
    write(OUTPUT/'adapt-controls/qualification.json',result);return result


if __name__=='__main__':print(json.dumps(qualify()),flush=True)
