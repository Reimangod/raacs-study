"""Spin-complete selected CI without dense selected-space Hamiltonians.

A sparse singlet basis is assembled independently per spatial occupation.
Connection enumeration is exhaustive above the explicitly recorded 1e-12 floor.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from functools import lru_cache
from collections import defaultdict
from itertools import combinations
import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from scipy.sparse.linalg import LinearOperator,eigsh
from numba import njit
from benchmark.integral_connections import _enumerate,_diagonals
from benchmark.integral_hamiltonian import _diagonal

@njit(cache=True)
def sparse_counts(ids,lookup,n,h,g,core,floor):
    count=np.empty(len(ids),np.int64)
    for k in range(len(ids)):
        external,values,_=_enumerate(np.uint64(ids[k]),n,h,g,core,floor)
        number=1
        for x in external:
            if lookup[x]>=0:number+=1
        count[k]=number
    return count

@njit(cache=True)
def sparse_entries(ids,lookup,n,h,g,core,floor,ptr):
    rows=np.empty(ptr[-1],np.int32);values_out=np.empty(ptr[-1])
    for k in range(len(ids)):
        start=ptr[k];rows[start]=k;values_out[start]=_diagonal(np.uint64(ids[k]),n,h,g,core);start+=1
        external,values,_=_enumerate(np.uint64(ids[k]),n,h,g,core,floor)
        for j in range(len(external)):
            row=lookup[external[j]]
            if row>=0:rows[start]=row;values_out[start]=values[j];start+=1
    return rows,values_out

@njit(cache=True)
def external_scores(ids,c,selected_lookup,sector_lookup,sector_size,n,h,g,core,floor):
    residual=np.zeros(sector_size);hci=np.zeros(sector_size);visited=0
    for k in range(len(ids)):
        external,values,nvisited=_enumerate(np.uint64(ids[k]),n,h,g,core,floor);visited+=nvisited
        for j in range(len(external)):
            x=external[j]
            if selected_lookup[x]>=0:continue
            ix=sector_lookup[x];term=values[j]*c[k]
            residual[ix]+=term;hci[ix]=max(hci[ix],abs(term))
    return residual,hci,visited

def occupation_key(x,n):
    a=sum(1<<i for i in range(n) if x&(1<<(2*n-1-2*i)))
    b=sum(1<<i for i in range(n) if x&(1<<(2*n-2-2*i)))
    return a|b,a&b,a

def occupation_groups(ids,n):
    groups=defaultdict(list)
    for x0 in ids:
        x=int(x0);union,double,a=occupation_key(x,n);groups[(union,double)].append(x)
    return dict(groups)

@lru_cache(None)
def spin_block(m):
    masks=sorted(sum(1<<i for i in comb) for comb in combinations(range(m),m//2));lookup={x:i for i,x in enumerate(masks)}
    S=np.eye(len(masks))*(m/2)
    for j,x in enumerate(masks):
        for a in range(m):
            if not ((x>>a)&1):continue
            for b in range(m):
                if (x>>b)&1:continue
                S[lookup[x^(1<<a)^(1<<b)],j]=1.
    w,v=eigh(S);Q=v[:,abs(w)<1e-10]
    assert Q.shape[1] and np.max(abs(S@Q))<1e-10
    return lookup,Q

def singlet_basis(ids,n):
    groups=defaultdict(list)
    for row,x0 in enumerate(ids):
        union,double,a=occupation_key(int(x0),n);singles=union^double
        positions=[p for p in range(n) if (singles>>p)&1]
        mask=sum(1<<i for i,p in enumerate(positions) if (a>>p)&1)
        groups[(union,double)].append((row,mask))
    rows=[];cols=[];data=[];offset=0
    for (union,double),members in sorted(groups.items()):
        m=(union^double).bit_count();lookup,Q=spin_block(m)
        if len(members)!=len(lookup):raise RuntimeError('Incomplete spin bundle')
        for row,mask in members:
            v=Q[lookup[mask]];keep=np.flatnonzero(abs(v)>1e-15)
            rows.extend([row]*len(keep));cols.extend(offset+keep);data.extend(v[keep])
        offset+=Q.shape[1]
    return sparse.coo_matrix((data,(rows,cols)),shape=(len(ids),offset)).tocsr()

class SparseCI:
    def __init__(self,m,h,g,sector):
        self.m=m;self.h=np.ascontiguousarray(h);self.g=np.ascontiguousarray(g);self.sector=np.asarray(sector,np.int64)
        self.sector_lookup=np.full(1<<m['n_qubits'],-1,np.int32);self.sector_lookup[self.sector]=np.arange(len(sector),dtype=np.int32)
        self.floor=1e-12;self.counter=dict(connection_entries_examined=0,sparse_matrix_builds=0)

    def matrix(self,ids):
        ids=np.asarray(ids,np.int64);lookup=np.full(1<<self.m['n_qubits'],-1,np.int32);lookup[ids]=np.arange(len(ids),dtype=np.int32)
        args=(ids,lookup,self.m['n_qubits'],self.h,self.g,self.m['core_energy'],self.floor)
        counts=sparse_counts(*args);ptr=np.r_[0,np.cumsum(counts)].astype(np.int64);rows,data=sparse_entries(*args,ptr)
        H=sparse.csc_matrix((data,rows,ptr),shape=(len(ids),len(ids)));H.sort_indices()
        difference=H-H.T
        if difference.nnz and np.max(abs(difference.data))>1e-10:raise RuntimeError('Hamiltonian not Hermitian')
        self.counter['sparse_matrix_builds']+=1
        return H

    def solve(self,ids,initial=None):
        ids=np.asarray(sorted(set(map(int,ids))),np.int64);H=self.matrix(ids);Q=singlet_basis(ids,self.m['norb']);d=Q.shape[1]
        if d<=2:
            w,v=eigh((Q.T@H@Q).toarray());E=float(w[0]);c=np.asarray(Q@v[:,0])
        else:
            A=LinearOperator((d,d),matvec=lambda v:Q.T@(H@(Q@v)),dtype=float)
            rng=np.random.default_rng(120802);v0=rng.normal(size=d)
            if initial is not None:
                oldids,oldc=initial;full=np.zeros(len(ids));ix=np.searchsorted(ids,oldids)
                assert np.all(ids[ix]==oldids);full[ix]=oldc;v0=Q.T@full+1e-6*v0
            w,v=eigsh(A,k=1,which='SA',tol=1e-11,maxiter=2000,v0=v0,ncv=min(40,d));E=float(w[0]);c=np.asarray(Q@v[:,0])
        residual=float(np.linalg.norm(H@c-E*c))
        if residual>1e-8:raise RuntimeError(f'CI residual {residual}')
        return dict(ids=ids,coefficients=c,energy_Ha=E,actual_D=len(ids),singlet_dimension=d,residual=residual,H_nonzeros=H.nnz)

    def external(self,sol):
        ids=sol['ids'];lookup=np.full(1<<self.m['n_qubits'],-1,np.int32);lookup[ids]=np.arange(len(ids),dtype=np.int32)
        r,hci,visited=external_scores(ids,sol['coefficients'],lookup,self.sector_lookup,len(self.sector),
            self.m['n_qubits'],self.h,self.g,self.m['core_energy'],self.floor)
        self.counter['connection_entries_examined']+=visited
        return r,hci

    def diagonal(self,ids):return _diagonals(np.asarray(ids,np.uint64),self.m['n_qubits'],self.h,self.g,self.m['core_energy'])
