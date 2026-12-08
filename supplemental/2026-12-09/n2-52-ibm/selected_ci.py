"""Spin-complete selected CI for the published 26-orbital active space."""
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh
from numba import njit

from build_raacs import WORKSPACE, molecule, write
from benchmark.integral_connections import _enumerate, _diagonals
from benchmark.integral_hamiltonian import _element, _popcount
from qre_sparse_ci import occupation_groups, singlet_basis
from qre_candidate_selection import pack
from classical_controls import spin_complete

NORB = 26
FLOOR = 1e-12
D_FINAL = (256,512,1024)
BASE_D = 128
CLASSICAL_D = 4096

@njit(cache=True)
def search_entries(ids, h, g, core):
    """Sparse column entries indexed in the listed space, using 64-bit determinant IDs."""
    ptr = np.zeros(len(ids)+1,np.int64)
    n = 2*len(h)
    diagonal = _diagonals(ids,n,h,g,core)
    columns = []
    numbers = []
    for i in range(len(ids)):
        other, values, _ = _enumerate(ids[i],n,h,g,core,FLOOR)
        found = np.searchsorted(ids,other)
        count = 1
        for k in range(len(found)):
            j = found[k]
            if j < len(ids) and ids[j] == other[k]:
                count += 1
        col = np.empty(count,np.int32)
        val = np.empty(count,np.float64)
        col[0] = i
        val[0] = diagonal[i]
        t = 1
        for k in range(len(found)):
            j = found[k]
            if j < len(ids) and ids[j] == other[k]:
                col[t] = j
                val[t] = values[k]
                t += 1
        ptr[i+1] = ptr[i]+count
        columns.append(col)
        numbers.append(val)
    rows = np.empty(ptr[-1],np.int32)
    data = np.empty(ptr[-1],np.float64)
    for i in range(len(ids)):
        rows[ptr[i]:ptr[i+1]] = columns[i]
        data[ptr[i]:ptr[i+1]] = numbers[i]
    return data,rows,ptr


@njit(cache=True)
def indexed_entries(ids,h,g,core):
    """Index common occupied orbitals to skip configurations outside the CI space."""
    signatures_per_det=45  # Choose two of the ten occupied spin orbitals to omit.
    signatures=np.empty(len(ids)*signatures_per_det,dtype=np.uint64)
    occupied=np.empty(10,dtype=np.uint64)
    for i in range(len(ids)):
        mask=ids[i]
        for j in range(10):
            occupied[j]=mask^(mask&(mask-np.uint64(1)))
            mask^=occupied[j]
        assert mask==0 and occupied[9]>0
        cursor=i*signatures_per_det
        for j in range(9):
            for k in range(j+1,10):
                signatures[cursor]=ids[i]^occupied[j]^occupied[k]
                cursor+=1
    order=np.argsort(signatures)
    keys=signatures[order]
    ptr=np.zeros(len(ids)+1,dtype=np.int64)
    columns=[]
    numbers=[]
    row_scratch=np.empty(len(ids),dtype=np.int32)
    values_scratch=np.empty(len(ids))
    for i in range(len(ids)):
        count=0
        for position in range(i*signatures_per_det,(i+1)*signatures_per_det):
            signature=signatures[position]
            lo=np.searchsorted(keys,signature)
            hi=np.searchsorted(keys,signature,side='right')
            for k in range(lo,hi):
                j=order[k]//signatures_per_det
                if j<=i:
                    continue
                shared=ids[i]&ids[j]
                canonical=shared
                if _popcount(shared)==9:
                    canonical=shared&(shared-np.uint64(1))
                if canonical!=signature:
                    continue
                v=_element(ids[j],ids[i],2*len(h),h,g,core)
                if abs(v)>FLOOR:
                    row_scratch[count]=j
                    values_scratch[count]=v
                    count+=1
        ptr[i+1]=ptr[i]+count
        columns.append(row_scratch[:count].copy())
        numbers.append(values_scratch[:count].copy())
    rows=np.empty(ptr[-1],dtype=np.int32)
    data=np.empty(ptr[-1])
    for i in range(len(ids)):
        rows[ptr[i]:ptr[i+1]]=columns[i]
        data[ptr[i]:ptr[i+1]]=numbers[i]
    return data,rows,ptr

@njit(cache=True)
def residual_and_heatbath(ids, coeff, h, g, core):
    residual = {np.uint64(0):0.}
    scores = {np.uint64(0):0.}
    for i in range(len(ids)):
        targets, values, _ = _enumerate(ids[i],2*len(h),h,g,core,FLOOR)
        for k in range(len(targets)):
            x = targets[k]
            val = values[k]*coeff[i]
            residual[x] = residual.get(x,0.)+val
            scores[x] = max(scores.get(x,0.),abs(val))
    residual.pop(np.uint64(0))
    scores.pop(np.uint64(0))
    for i in ids:
        residual.pop(i,0.)
        scores.pop(i,0.)
    out = np.array(list(scores),dtype=np.uint64)
    out.sort()
    r = np.empty(len(out))
    hci = np.empty(len(out))
    for i in range(len(out)):
        r[i] = residual[out[i]]
        hci[i] = scores[out[i]]
    return out,r,hci

class NamedCI:
    def __init__(self,m,h,g):
        self.m=m
        self.h=np.ascontiguousarray(h,dtype=np.float64)
        self.g=np.ascontiguousarray(g,dtype=np.float64)
        self.core=float(m['core_energy'])

    def matrix(self,ids):
        ids=np.ascontiguousarray(ids,dtype=np.uint64)
        assert np.all(ids[1:]>ids[:-1])
        data,rows,ptr=indexed_entries(ids,self.h,self.g,self.core)
        lower=sparse.csc_matrix((data,rows,ptr),shape=(len(ids),len(ids)))
        return (lower+lower.T+sparse.diags(_diagonals(ids,52,self.h,self.g,self.core))).tocsr()

    def solve(self,ids):
        ids=np.asarray(ids,np.int64)
        h=self.matrix(ids)
        q=singlet_basis(ids,NORB)
        block=(q.T@(h@q)).tocsr()
        d=block.shape[0]
        if d<3:
            w,v=eigh(block.toarray(),subset_by_index=(0,0))
        else:
            v0=np.random.default_rng(7937).normal(size=d)
            w,v=eigsh(block,k=1,which='SA',v0=v0,tol=1e-12,maxiter=1500)
        c=q@v[:,0]
        r=float(np.linalg.norm(h@c-float(w[0])*c))
        assert r<1e-8,(w[0],r,len(ids))
        return float(w[0]),c,d,r

    def external(self,ids,coeff):
        return residual_and_heatbath(np.asarray(ids,np.uint64),coeff,self.h,self.g,self.core)

def spin_bundles(ids):
    return {key:spin_complete([group[0]],NORB) for key,group in occupation_groups(ids,NORB).items()}

def heatbath_pool(available,values,capacity,reserve=0):
    keep=values>1e-15
    weights=dict(zip(map(int,available[keep]),map(float,values[keep])))
    available=available[keep]
    groups=occupation_groups(available,NORB)
    ranks=sorted(groups,key=lambda k:(-sum(weights[x] for x in groups[k]),k))
    # The rank is the same as for the fully spin-completed groups, whose added
    # members have zero individual HCI weight. Keep ample rows for exact packing.
    groups={k:spin_complete([groups[k][0]],NORB) for k in ranks[:3*capacity+20]}
    return pack(groups,weights,capacity,reserve_closed=reserve,exact=True)[0]

def build_classical():
    m,h,g,_=molecule()
    solver=NamedCI(m,h,g)
    b=np.array([m['hf_id']],np.int64)
    stages=[]
    previous=None
    for total in (32,64,BASE_D):
        E,c,_,r=solver.solve(b)
        assert previous is None or E<=previous+1e-9
        previous=E
        det,_,heat=solver.external(b,c)
        add=heatbath_pool(det,heat,total-len(b),reserve=1)
        b=np.union1d(b,add)
        assert len(b)==total
        stages.append(dict(before_growth_energy_Ha=E,new_D=len(b),ritz_residual_Ha=r))
    E,c,_,r=solver.solve(b)
    outside,residual,heat=solver.external(b,c)
    classical=heatbath_pool(outside,heat,CLASSICAL_D,reserve=2)
    np.savez_compressed(WORKSPACE/'hci.npz',baseline=b,coefficients=c,baseline_energy=E,
                        classical=classical,external_ids=outside,residual=residual)
    write(WORKSPACE/'hci.json',dict(protected=len(b),candidates=len(classical),baseline_energy_Ha=E,
                                    ritz_residual_Ha=r,stages=stages,
                                    discovered_nonzero_candidates=len(outside)))
    print('HCI',len(b),len(classical),E,flush=True)

if __name__=='__main__':
    build_classical()
