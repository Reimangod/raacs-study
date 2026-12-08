"""Independent OpenFermion and dense-exponential checks of QRE dynamics."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import hashlib,json
import numpy as np
from scipy.linalg import expm
import openfermion as of
from qualification import ROOT,write
from qre_inputs import BASE
from qre_math import sector_ids,generator,evolve,projection_mask,transport_terms

def main():
    errors=dict(operator=0.,evolution=0.,spin_commutator=0.,inverse=0.,pair_multiplicity=0.)
    rows=[];rng=np.random.default_rng(120801)
    for n in (4,6):
        ids=sector_ids(n,n//2,n//2);S=of.get_sparse_operator(of.s_squared_operator(n),n_qubits=2*n).tocsr()[ids][:,ids]
        examples=[((0,),(n-1,)),((0,1),(n-2,n-1)),((0,0),(n-1,n-1)),((0,1),(n-1,n-1)),((0,1),(1,n-1))]
        for source,target in examples:
            T=of.FermionOperator()
            for term in transport_terms(source,target):T+=of.FermionOperator(tuple((q,int(create)) for q,create in term),1.)
            reference=of.get_sparse_operator(T-of.hermitian_conjugated(T),n_qubits=2*n).tocsr()[ids][:,ids]
            G=generator(ids,n,source,target);diff=(G-reference).toarray();errors['operator']=max(errors['operator'],float(np.max(abs(diff))))
            errors['spin_commutator']=max(errors['spin_commutator'],float(np.max(abs((G@S-S@G).toarray()))))
            inverse=generator(ids,n,target,source);errors['inverse']=max(errors['inverse'],float(np.max(abs((G+inverse).toarray()))))
            v=rng.normal(size=len(ids));v/=np.linalg.norm(v)
            errors['evolution']=max(errors['evolution'],float(np.max(abs(evolve(v,G,.15)-expm(.15*reference.toarray())@v))))
            rows.append(dict(norb=n,source=source,target=target,dimension=len(ids),nonzeros=G.nnz))
        keep=projection_mask(ids,n,[0],[n-1]);Q=np.diag(keep.astype(float))
        errors['spin_commutator']=max(errors['spin_commutator'],float(np.max(abs(Q@S-S@Q))))
    # EqS1 repeated indices carry factor 2: a normalized HF pair rotates with 2theta.
    ids=sector_ids(2,1,1);G=generator(ids,2,(0,0),(1,1));v=np.zeros(len(ids));v[np.searchsorted(ids,12)]=1
    rotated=evolve(v,G,.15);errors['pair_multiplicity']=abs(abs(rotated[np.searchsorted(ids,3)])**2-np.sin(.30)**2)
    assert max(errors.values())<1e-10,errors
    result=dict(status='PASSED',tests=rows,errors=errors,source='https://arxiv.org/html/2611.12672v1 EqS1-S3',
        software={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in ('qre_math.py','qre_inputs.py','qualify_qre_math.py')},
        scope='generator normalization, fermionic signs, inverse orientation, S2 conservation, projection, exact evolution; not generator selection')
    write(BASE/'math-qualification.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':main()
