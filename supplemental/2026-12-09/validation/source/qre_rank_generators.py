"""QRE Eq4: generator eligibility from reference-to-baseline H connections."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,hashlib,json,time
import numpy as np
from numba import njit
from qualification import ROOT,write
from qre_inputs import BASE,load
from qre_math import elementary_action,transport_terms
from qre_sparse_ci import SparseCI
from qre_tabulated_transport import TABLE
from benchmark.integral_connections import _enumerate

@njit(cache=True)
def eligible_keys(reference_ids,baseline_lookup,n,h,g,core):
    flags=np.zeros(n*n+n**4,np.bool_);visited=0
    for x in reference_ids:
        ys,values,count=_enumerate(np.uint64(x),2*n,h,g,core,1e-12);visited+=count
        for y in ys:
            if baseline_lookup[y]<0:continue
            difference=np.uint64(x)^y;src=np.empty(2,np.int64);dst=np.empty(2,np.int64);ns=nd=0
            for q in range(2*n):
                bit=np.uint64(1)<<np.uint64(2*n-1-q)
                if difference&bit:
                    if np.uint64(x)&bit:src[ns]=q//2;ns+=1
                    else:dst[nd]=q//2;nd+=1
            if ns==1:flags[src[0]*n+dst[0]]=True
            elif ns==2:flags[n*n+((src[0]*n+src[1])*n+dst[0])*n+dst[1]]=True
    return np.flatnonzero(flags),visited

def action(reference_ids,c,n,source,target):
    targets=[];values=[]
    for term in transport_terms(source,target):
        for op,sign in ((term,1), (tuple((q,not create) for q,create in reversed(term)),-1)):
            col,ket,v=elementary_action(reference_ids,2*n,op);targets.append(ket);values.append(sign*v*c[col])
    ids,inverse=np.unique(np.concatenate(targets),return_inverse=True)
    amplitudes=np.bincount(inverse,weights=np.concatenate(values),minlength=len(ids))
    return ids,amplitudes

def run(case):
    folder=BASE/'generator-ranking'/case
    if (folder/'result.json').exists():return json.loads((folder/'result.json').read_text())
    start=time.perf_counter();m,h,g,refids,c=load(case);n=m['norb']
    baseline_meta=json.loads((BASE/'baseline'/case/'result.json').read_text())
    with np.load(BASE/'baseline'/case/'baseline.npz') as z:
        B=z['ids'];r=z['residual'];sector=z['sector_ids']
    backend=SparseCI(m,h,g,sector);lookup=np.full(1<<(2*n),-1,np.int32);lookup[B]=np.arange(len(B),dtype=np.int32)
    codes,visited=eligible_keys(refids,lookup,n,np.ascontiguousarray(h),np.ascontiguousarray(g),m['core_energy'])
    diag=backend.diagonal(sector);den=np.maximum(abs(baseline_meta['energy_Ha']-diag),1e-12);EN=abs(r)**2/den
    EN[np.searchsorted(sector,np.union1d(B,refids))]=0.;rows=[]
    for key in codes:
        key=int(key)
        if key<n*n:source=[key//n];target=[key%n]
        else:
            q=key-n*n;b=q%n;q//=n;a=q%n;q//=n;j=q%n;i=q//n;source=[i,j];target=[a,b]
        ids,q=action(refids,c,n,source,target);ix=np.searchsorted(sector,ids);assert np.all(sector[ix]==ids)
        score=float(np.dot(abs(q),EN[ix]));rows.append(dict(source=source,target=target,score_Ha=score,reference_action_norm=float(np.linalg.norm(q))))
    rows.sort(key=lambda x:(-x['score_Ha'],x['source'],x['target']))
    R=float(case.split('_R')[1]);published=TABLE[R];positions={(tuple(r['source']),tuple(r['target'])):k for k,r in enumerate(rows)}
    comparison=[]
    for order,(i,j,a,b) in enumerate(published,1):
        key=((i,j),(a,b));index=positions.get(key)
        comparison.append(dict(published_order=order,source=[i,j],target=[a,b],our_rank=None if index is None else index+1,
            our_score_Ha=None if index is None else rows[index]['score_Ha']))
    published_scores_1p8=[215.290,181.883,144.590,141.075,126.651,111.473,97.941,93.226,87.665,81.297]
    if R==1.8:
        for row,value in zip(comparison,published_scores_1p8):row['published_score_Ha']=value*1e-6;row['difference_Ha']=row['our_score_Ha']-value*1e-6 if row['our_score_Ha'] is not None else None
    result=dict(status='COMPLETED',case=case,eligible_generator_count=len(rows),ranked_generators=rows,
        comparison_to_table=comparison,top10_set_matches=set(positions[k] for k in positions if k in {((i,j),(a,b)) for i,j,a,b in published})==set(range(10)),
        eligibility='Hamiltonian connections >1e-12 from any retained reference determinant to baseline; canonical ascending spatial source/target pairs; both orientations retained',
        tie_policy='descending score, then lexicographic source and target; author tie ordering unavailable',
        denominator_floor_Ha=1e-12,generator_normalization='unit spin coefficients; no action normalization',
        H_entries_examined_for_eligibility=visited,wall_seconds=time.perf_counter()-start,
        baseline_sha256=baseline_meta['baseline_sha256'],source_sha256=hashlib.sha256((ROOT/'qre_rank_generators.py').read_bytes()).hexdigest())
    write(folder/'result.json',result);print(json.dumps({k:v for k,v in result.items() if k!='ranked_generators'}),flush=True);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--case',required=True);a=p.parse_args();run(a.case)
