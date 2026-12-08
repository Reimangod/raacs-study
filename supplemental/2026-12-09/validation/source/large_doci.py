"""Use seniority-zero CI to rank spin strings from integrals and HF alone."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[name]='1'
import hashlib,json,time
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh
from large_fixed_bank_energy import PHYSICAL,CASES,Solver,solve_space
from qualification import OUTPUT,write

BASE=OUTPUT/'large-doci-v1'
def pair_matrix(meta,h,g):
    n=meta['norb']; k=meta['nalpha']
    strings=np.array(sorted(sum(1<<i for i in occ) for occ in combinations(range(n),k)),np.int64)
    X=((strings[:,None]>>np.arange(n))&1)
    indices=np.arange(len(strings))
    coul=g[np.arange(n)[:,None],np.arange(n)[:,None],np.arange(n),np.arange(n)]
    exch=g[np.arange(n)[:,None],np.arange(n),np.arange(n),np.arange(n)[:,None]]
    diag=meta['core_energy']+2*X@h.diagonal()+np.sum((X@(2*coul-exch))*X,axis=1)
    rows=[indices];cols=[indices];values=[diag]
    for i,j in combinations(range(n),2):
        selected=indices[(X[:,i]==1)&(X[:,j]==0)]
        peers=np.searchsorted(strings,strings[selected]^((1<<i)|(1<<j)))
        rows.extend([selected,peers]);cols.extend([peers,selected])
        term=np.full(len(selected),exch[i,j])
        values.extend([term,term])
    H=coo_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),shape=(len(strings),len(strings))).tocsr()
    H.eliminate_zeros()
    return strings,H

def run(case):
    meta=json.loads((PHYSICAL/case/'problem.json').read_text())
    with np.load(PHYSICAL/case/'integrals.npz') as z:h,g=z['h1'],z['eri']
    for name,v in [('h1',h),('eri',g)]:
        assert hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()==meta['physical_arrays_sha256'][name]
    c0=time.process_time(); w0=time.monotonic()
    strings,H=pair_matrix(meta,h,g)
    rng=np.random.default_rng(122025)
    ref0=rng.normal(size=len(strings))
    e,c=eigsh(H,k=1,which='SA',tol=1e-12,v0=ref0)
    v=c[:,0];energy=e[0];res=np.linalg.norm(H@v-energy*v)
    assert res<1e-8
    ranking=sorted(range(1,len(strings)),key=lambda i:(-round(v[i]**2,14),int(strings[i])))
    assert strings[0]==(1<<meta['nalpha'])-1
    selection_CPU=time.process_time()-c0;selection_wall=time.monotonic()-w0
    solver=Solver(meta,h,g);n=meta['norb']
    def det(s):
        return sum(3<<(2*(n-i-1)) for i in range(n) if s&(1<<i))
    # Include connected and disconnected determinant pairs in a direct matrix comparison.
    sub=set(rng.choice(len(strings),18,replace=False).tolist())|{0}
    for j in sorted(sub):
        sub.update(H.getrow(j).indices[:5].tolist())
    sub=sorted(sub);ids=[det(int(strings[i])) for i in sub]
    delta=float(np.max(abs(solver.backend.matrix(ids,ids)-H[sub][:,sub].toarray())))
    assert delta<1e-8
    e2,_=eigsh(H,k=1,which='SA',tol=1e-12,v0=rng.normal(size=len(strings)))
    assert abs(e2[0]-energy)<1e-9
    # The historic fixed bank determines only the comparison dimensions, never the rankings.
    historical=json.loads((OUTPUT/'large-fixed-bank-energy-v1'/f'{case}.json').read_text())['summary']
    ranks=sorted({len(historical['ideal_strings']),32})
    rows=[]
    for r in ranks:
        tick=time.process_time()
        chosen=sorted(map(int,strings[[0]+ranking[:r-1]]))
        result=solve_space(solver,meta,h,g,chosen)
        projection_CPU=time.process_time()-tick
        assert result['actual_D']==r*r
        comparable=r==len(historical['ideal_strings'])
        rows.append(dict(R=r,final=result,projection_and_verification_CPU=projection_CPU,
            same_actual_dimension_as_fixed_bank=comparable,
            DOCI_selected_minus_fixed_bank_mHa=1000*(result['singlet_energy_Ha']-historical['ideal_energy_Ha']) if comparable else None))
    write(BASE/f'{case}.json',dict(case=case,problem_id=meta['problem_id'],pair_dimension=len(strings),pair_energy_Ha=energy,
        nnz=H.nnz,pair_residual_Ha=res,second_start_difference_Ha=float(e2[0]-energy),
        max_Slater_Condon_element_discrepancy_Ha=delta,checked_elements=len(sub)**2,selection_CPU=selection_CPU,
        selection_wall=selection_wall,results=rows,total_CPU_including_verification=time.process_time()-c0,actual_QPU_shots=0))
    print(case,[(r['R'],r['final']['singlet_energy_Ha'],r['DOCI_selected_minus_fixed_bank_mHa']) for r in rows],flush=True)

if __name__=='__main__':
    write(BASE/'protocol.json',dict(cases=CASES,method='Single fixed-orbital DOCI diagonalization. Select the HF string plus the largest squared coefficients (tie to 1e-14 then integer ID). Diagonalize the physical Hamiltonian in the exact singlet subspace of the selected alpha/beta product.',
          comparator='Same orbital representation and actual R as each previously saved ideal fixed bank. In Fe2S2 additionally evaluate R32 separately. Selection uses no archived exact energy, reference amplitudes, or measurement outcomes.',
          size='Report full DOCI search dimension separately from final product dimension. Unmatched classical cost; deterministic, one archived source circuit bank per system.',
          software_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    for case in CASES:
        run(case)
