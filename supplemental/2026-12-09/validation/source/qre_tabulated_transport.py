"""Execute the published ordered QRE generators, without recomputing ranking.

This isolates reference preparation, exact spin-adapted evolution and projection.
It is not a full QRE result until the HCI baseline and final ranking are verified.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,hashlib,json,time
import numpy as np
from qualification import ROOT,write
from qre_inputs import BASE,load
from qre_math import sector_ids,generator,evolve,projection_mask,elementary_action

# Numerical data transcribed from Table S1, arXiv:2611.12672v1. Orders matter.
TABLE={
1.2:[(0,2,9,11),(0,3,8,11),(0,1,10,11),(8,9,2,3),(2,3,8,9),(9,9,2,2),(2,2,9,9),(8,8,3,3),(3,3,8,8),(1,2,9,10)],
1.3:[(0,1,10,11),(1,2,9,10),(0,3,8,11),(1,3,8,10),(0,4,7,11),(0,2,9,11),(1,4,7,10),(1,1,10,10),(0,0,11,11),(1,4,6,9)],
1.4:[(1,2,9,10),(0,1,10,11),(0,2,9,11),(1,3,8,10),(1,4,7,10),(0,3,8,11),(1,1,10,10),(0,4,7,11),(0,0,11,11),(9,9,2,2)],
1.5:[(0,1,10,11),(0,2,9,11),(1,3,8,10),(0,0,11,11),(1,2,9,10),(1,1,10,10),(0,4,7,11),(0,3,8,11),(1,4,7,10),(1,5,6,10)],
1.6:[(0,1,10,11),(1,2,9,10),(0,3,8,11),(1,3,8,10),(0,2,9,11),(1,1,10,10),(0,4,7,11),(0,5,6,11),(1,4,7,10),(1,5,6,10)],
1.7:[(0,1,10,11),(0,2,9,11),(1,1,10,10),(1,3,8,10),(0,3,8,11),(0,4,7,11),(1,2,9,10),(0,5,6,11),(0,0,11,11),(1,4,7,10)],
1.8:[(0,1,10,11),(1,2,9,10),(0,2,9,11),(1,3,8,10),(0,3,8,11),(1,4,7,10),(1,1,10,10),(1,5,6,10),(0,4,7,11),(0,0,11,11)]}
PUBLISHED_ROUNDED={1.2:.23,1.3:.34,1.4:.34,1.5:.35,1.6:.35,1.7:.35,1.8:.34}

def singlet_residual(state,ids,n):
    other=sector_ids(n,n//2+1,n//2-1);out=np.zeros(len(other))
    for p in range(n):
        col,target,value=elementary_action(ids,2*n,[(2*p,True),(2*p+1,False)])
        row=np.searchsorted(other,target);assert np.all(other[row]==target)
        out[row]+=value*state[col]
    return float(np.linalg.norm(out))

def run(R):
    case=f'H12_R{R:.1f}';folder=BASE/'tabulated-transport'/case
    if (folder/'result.json').exists():return json.loads((folder/'result.json').read_text())
    if (folder/'started.json').exists():raise RuntimeError('Reconcile incomplete transport')
    m,h,g,refids,c=load(case);start=time.perf_counter();cpu=time.process_time()
    write(folder/'started.json',dict(pid=os.getpid(),unix=time.time(),R=R))
    ids=sector_ids(12,6,6);state=np.zeros(len(ids));state[np.searchsorted(ids,refids)]=c
    initial_S=singlet_residual(state,ids,12);keep=projection_mask(ids,12,[0,1],[10,11]);history=[];acceptance=None
    for k,(i,j,a,b) in enumerate(TABLE[R],1):
        G=generator(ids,12,(i,j),(a,b));state=evolve(state,G,.15)
        row=dict(step=k,source=[i,j],target=[a,b],angle=.15,generator_nonzeros=G.nnz,norm=float(np.linalg.norm(state)))
        if k==5:
            acceptance=float(np.dot(state[keep],state[keep]));state[~keep]=0;state/=np.sqrt(acceptance);row['projection_acceptance']=acceptance
        history.append(row)
        write(folder/'status.json',dict(pid=os.getpid(),completed_steps=k,history=history))
    final_S=singlet_residual(state,ids,12)
    assert max(initial_S,final_S)<1e-8
    np.savez_compressed(folder/'state.npz',ids=ids,amplitudes=state)
    r=dict(status='COMPLETED',case=case,history=history,projection_acceptance=acceptance,
        published_rounded_acceptance=PUBLISHED_ROUNDED[R],difference_to_rounded=acceptance-PUBLISHED_ROUNDED[R],
        matches_rounding_interval=abs(acceptance-PUBLISHED_ROUNDED[R])<=.005,
        initial_Splus_norm=initial_S,final_Splus_norm=final_S,sector_dimension=len(ids),
        reference_dimension=len(refids),state_probabilities_above_1e24=int(np.count_nonzero(abs(state)**2>1e-24)),
        final_in_reference_occupation_sector_probability=float(np.dot(state[~keep],state[~keep])),
        norm=float(np.linalg.norm(state)),wall_seconds=time.perf_counter()-start,CPU_seconds=time.process_time()-cpu,
        actual_QPU_shots=0,reference_preparation='ideal reduced CAS coefficients, as in paper statevector benchmark; no hardware resource claim',
        generator_selection='published TableS1, no HCI-based ranking yet',full_QRE_workflow=False,
        physical_sha256=hashlib.sha256((BASE/'inputs'/case/'physical.json').read_bytes()).hexdigest(),
        state_sha256=hashlib.sha256((folder/'state.npz').read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256((ROOT/'qre_tabulated_transport.py').read_bytes()).hexdigest())
    write(folder/'result.json',r);print(json.dumps(r),flush=True);return r

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--R',type=float,required=True);a=p.parse_args();run(a.R)
