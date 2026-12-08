"""Independent full active-space check for the reference used by PDF table 32."""
from audit_published_comparisons import OUT,BASE,CASES
from qualification import np,write
from pyscf.fci import direct_spin1,spin_op
from pyscf import lib
from scipy.sparse.linalg import LinearOperator,eigsh
from pyscf.fci import cistring
from threadpoolctl import threadpool_limits
from math import comb
from pathlib import Path
import traceback
import hashlib,json,statistics
def run():
    raw=json.loads((OUT/'audit.json').read_text())['rows']
    refs=[statistics.mean(r['final_energy_Ha'])-r['error_mHa']/1000 for r in raw if r['case']==CASES[-2]]
    assert max(refs)-min(refs)<1e-9
    phys=BASE/'outputs/raacs-lucj-sqdrift-paper-aligned-plan-2026-10-25/execution-v1/data/physical'/CASES[-2]
    m=json.loads((phys/'problem.json').read_text());n=m['norb'];ne=(m['nalpha'],m['nbeta']);size=comb(n,ne[0])
    assert ne==(5,5) and n==10
    with np.load(phys/'integrals.npz') as z:h,g=z['h1'],z['eri']
    for key,x in [('h1',h),('eri',g)]:assert hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()==m['physical_arrays_sha256'][key]
    H=direct_spin1.absorb_h1e(h,g,n,ne,.5)
    records=[]
    hf=np.zeros((size,size));hf[0,0]=1.
    rng=np.random.default_rng(1262005);random=rng.normal(size=hf.shape);random/=np.linalg.norm(random)
    for label,v in [('HF',hf),('random_Ms0',random)]:
        links=cistring.gen_linkstr_index_trilidx(range(n),ne[0])
        def act(x):
            return direct_spin1.contract_2e(H,x.reshape(size,size),n,ne,link_index=(links,links)).ravel()
        op=LinearOperator((size*size,size*size),matvec=act,dtype=np.float64)
        w,vec=eigsh(op,k=1,which='SA',v0=v.ravel(),tol=1e-12,ncv=28,maxiter=1500)
        c=vec[:,0].reshape(size,size);e=float(w[0]+m['core_energy'])
        residual=np.linalg.norm(act(c.ravel())-w[0]*c.ravel())
        ss=spin_op.spin_square(c,n,ne)[0]
        assert residual<1e-8 and abs(ss)<1e-8,(label,residual,ss)
        # Check reference agreement only after both independent starts have finished.
        records.append(dict(start=label,energy_Ha=float(e),spin_square=float(ss),residual_Ha=float(residual),norm=float(np.linalg.norm(c))))
    assert abs(records[0]['energy_Ha']-records[1]['energy_Ha'])<1e-8
    write(OUT/'naphthalene-fci.json',dict(case=CASES[-2],norb=n,nelec=ne,fixed_Ms0_dimension=size*size,reported_reference_Ha=refs[0],roots=records,
         integrals_sha256=hashlib.sha256((phys/'integrals.npz').read_bytes()).hexdigest(),FCI_method='unrestricted Ms=0 PySCF Hamiltonian action, scipy ARPACK SA, two independent starting vectors',difference_from_table_Ha=records[0]['energy_Ha']-refs[0],used_for_circuit_selection=False))
if __name__=='__main__':
    lib.num_threads(1)
    try:
        with threadpool_limits(limits=1):run()
    except Exception:
        (OUT/'naphthalene-error.txt').write_text(traceback.format_exc())
        raise
