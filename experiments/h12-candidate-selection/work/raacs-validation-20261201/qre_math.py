"""Spin-free QRE generators and exact sector evolution; no author code copied.

Generator convention is arXiv:2611.12672v1 Eq(S1), including repeated-index
multiplicities, unit spin-component coefficients, and orientation.
"""
from itertools import combinations
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import expm_multiply

def sector_ids(n,na,nb):
    aa=np.array([sum(1<<(2*n-1-2*i) for i in c) for c in combinations(range(n),na)],np.int64)
    bb=np.array([sum(1<<(2*n-2-2*i) for i in c) for c in combinations(range(n),nb)],np.int64)
    return np.sort((aa[:,None]+bb[None,:]).ravel())

def elementary_action(ids,nq,operators):
    """Apply a product listed left-to-right; returns source/target/sign arrays."""
    source=np.arange(len(ids));targets=np.array(ids,dtype=np.int64,copy=True);values=np.ones(len(ids))
    for q,create in reversed(operators):
        bit=1<<(nq-1-q);keep=((targets&bit)!=0)!=bool(create)
        source=source[keep];targets=targets[keep];values=values[keep]
        values*=np.where(np.bitwise_count(targets>>(nq-q))%2==0,1,-1)
        targets^=bit
    return source,targets,values

def transport_terms(source,target):
    if len(source)==1:
        i,=source;a,=target
        return [((2*a+s,True),(2*i+s,False)) for s in (0,1)]
    i,j=source;a,b=target
    return [((2*a+s,True),(2*b+t,True),(2*j+t,False),(2*i+s,False)) for s in (0,1) for t in (0,1)]

def generator(ids,n,source,target):
    rows=[];cols=[];values=[]
    for term in transport_terms(source,target):
        col,ket,val=elementary_action(ids,2*n,term);row=np.searchsorted(ids,ket)
        if np.any(row>=len(ids)) or np.any(ids[row]!=ket):raise RuntimeError('Sector not closed under generator')
        rows.append(row);cols.append(col);values.append(val)
    T=sparse.coo_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),shape=(len(ids),len(ids))).tocsr()
    T.sum_duplicates();G=(T-T.T).tocsr();G.eliminate_zeros()
    if (G+G.T).nnz:raise RuntimeError('Generator is not anti-Hermitian')
    return G

def evolve(state,G,angle):
    out=expm_multiply(angle*G,state,traceA=0.)
    if abs(np.linalg.norm(out)-np.linalg.norm(state))>1e-10:raise RuntimeError('Transport norm changed')
    return out

def projection_mask(ids,n,frozen_occupied,frozen_empty):
    occupied=sum(1<<(2*n-1-q) for p in frozen_occupied for q in (2*p,2*p+1))
    empty=sum(1<<(2*n-1-q) for p in frozen_empty for q in (2*p,2*p+1))
    return ~(((ids&occupied)==occupied)&((ids&empty)==0))

def embed_pyscf_ci(ci,strings,n,active_start,active_n,ncore):
    """PySCF alpha-block/beta-block CI to interleaved Fock determinants."""
    result={};core=sum(1<<(2*n-1-q) for q in range(2*ncore))
    for ia,a0 in enumerate(strings):
        a=int(a0)
        for ib,b0 in enumerate(strings):
            b=int(b0);x=core
            for p in range(active_n):
                if (a>>p)&1:x|=1<<(2*n-1-2*(p+active_start))
                if (b>>p)&1:x|=1<<(2*n-2-2*(p+active_start))
            inversions=sum((a>>(p+1)).bit_count() for p in range(active_n) if (b>>p)&1)
            result[x]=float(ci[ia,ib])*(-1 if inversions%2 else 1)
    return result
