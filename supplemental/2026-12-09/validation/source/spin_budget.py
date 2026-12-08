"""Common spin-complete determinant-budget control, not a published algorithm.

Group by spatial occupations, complete every admitted group in M_S=0, and
maximize retained measured frequency by a deterministic 0/1 knapsack. HF is
always present. No FCI coefficients, energies or residuals enter selection.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from collections import defaultdict
from itertools import combinations
import json
import numpy as np
from qualification import OUTPUT,physical,write,REFERENCES
from classical_controls import populations,spin_complete,Solver,product_ids


def bundles(meta,weights,exact=False):
    groups={};hf=meta['hf_id'];ha,hb=populations(hf,meta['norb']);hfkey=(ha|hb,ha&hb)
    for x,w in weights.items():
        x=int(x);a,b=populations(x,meta['norb'])
        if (a.bit_count(),b.bit_count())!=(meta['nalpha'],meta['nbeta']) or w<=(1e-24 if exact else 0):continue
        key=(a|b,a&b)
        if key not in groups:groups[key]=dict(ids=spin_complete([x],meta['norb']),weight=0.,observed=[])
        groups[key]['weight']+=w;groups[key]['observed'].append(x)
    if hfkey not in groups:groups[hfkey]=dict(ids=spin_complete([hf],meta['norb']),weight=0.,observed=[])
    for group in groups.values():
        group['score']=int(round(group['weight']*1e14)) if exact else int(group['weight'])
    return groups,hfkey


def pack(groups,hfkey,cap):
    hf=groups[hfkey]
    if len(hf['ids'])>cap:raise ValueError('HF spin bundle exceeds budget')
    # cost -> (retained frequency, ordered bundle keys)
    dp={len(hf['ids']):(hf['score'],(hfkey,))}
    for key,g in sorted(groups.items()):
        if key==hfkey:continue
        for cost,(weight,keys) in list(dp.items()):
            nc=cost+len(g['ids'])
            if nc>cap:continue
            candidate=(weight+g['score'],keys+(key,))
            if nc not in dp or candidate[0]>dp[nc][0] or (candidate[0]==dp[nc][0] and candidate[1]<dp[nc][1]):dp[nc]=candidate
    cost,(weight,keys)=min(dp.items(),key=lambda x:(-x[1][0],x[0],x[1][1]))
    ids=sorted(x for key in keys for x in groups[key]['ids'])
    if len(ids)!=cost or len(ids)!=len(set(ids)):raise RuntimeError('Bundle accounting failure')
    return ids,dict(actual_d=cost,selected_bundle_keys=[list(k) for k in keys],selected_bundle_count=len(keys),
        candidate_bundle_count=len(groups),selected_frequency_score=weight,
        observed_selected_determinants=sum(len(groups[k]['observed']) for k in keys),
        additional_spin_completion_determinants=cost-sum(len(groups[k]['observed']) for k in keys))


def select(meta,weights,cap=64,exact=False):
    if meta['nalpha']!=meta['nbeta']:raise ValueError('This control is M_S=0 only')
    groups,hfkey=bundles(meta,weights,exact);ids,info=pack(groups,hfkey,cap)
    return ids,dict(D_cap=cap,exact_probability=exact,**info)


class Cache:
    def __init__(self,meta,h,g,backend=None):
        self.meta=meta;self.solver=Solver(meta,h,g)
        if backend is not None:self.solver.backend=backend
        self.cache={};self.hits=0
    def evaluate(self,weights,cap=64,exact=False):
        ids,info=select(self.meta,weights,cap,exact);key=tuple(ids)
        if key not in self.cache:self.cache[key]=self.solver.solve(ids)
        else:self.hits+=1
        return self.cache[key],info


def qualify():
    from openfermion import get_sparse_operator,s_squared_operator
    from scipy.linalg import eigh
    import scipy.sparse as sp
    rng=np.random.default_rng(20261202);rows=[];brute_checks=0
    for trial in range(50):
        # Generic bundle knapsack, brute-forced over all subsets.
        gs={(0,0):dict(ids=[0],score=3,observed=[0])};cursor=1
        for j in range(8):
            n=int(rng.integers(1,7));gs[(j+1,0)]=dict(ids=list(range(cursor,cursor+n)),score=int(rng.integers(0,30)),observed=[]);cursor+=n
        cap=int(rng.integers(2,25));ids,info=pack(gs,(0,0),cap);best=-1
        for mask in range(1<<8):
            keys=[(0,0)]+[(j+1,0) for j in range(8) if mask>>j&1]
            if sum(len(gs[k]['ids']) for k in keys)<=cap:best=max(best,sum(gs[k]['score'] for k in keys))
        if info['selected_frequency_score']!=best:raise RuntimeError('Knapsack optimum mismatch')
        brute_checks+=1
    for case in ('BeH2_R2.5','H6_R2.2'):
        m,h,g=physical(case);ss=[sum(1<<q for q in c) for c in combinations(range(m['norb']),m['nalpha'])]
        sector=product_ids(ss,m['norb']);counts={x:int(w) for x,w in zip(sector,rng.permutation(np.arange(1,len(sector)+1)))}
        H=sp.load_npz(REFERENCES/case/'hamiltonian.npz');S=get_sparse_operator(s_squared_operator(m['norb']),n_qubits=m['n_qubits']).tocsr()
        for cap in (16,64):
            ids,info=select(m,counts,cap);outside=[x for x in sector if x not in set(ids)]
            leakage=float(abs(S[outside][:,ids]).sum())
            if leakage>1e-10 or spin_complete(ids,m['norb'])!=ids:raise RuntimeError('Not spin complete')
            s=Cache(m,h,g);sol,_=s.evaluate(counts,cap)
            w,v=eigh(S[ids][:,ids].toarray());Q=v[:,abs(w)<1e-10]
            expected=float(eigh(Q.conj().T@H[ids][:,ids].toarray()@Q,eigvals_only=True)[0])
            if abs(expected-sol['energy_Ha'])>1e-9:raise RuntimeError('Independent singlet energy mismatch')
            rows.append(dict(case=case,D_cap=cap,actual_d=len(ids),spin_leakage=leakage,
                independent_energy_error_Ha=abs(expected-sol['energy_Ha']),singlet_dimension=sol['singlet_dimension']))
    result=dict(status='PASSED',knapsack_bruteforce_checks=brute_checks,rows=rows,
        selection='frequency only, spin-complete bundles, HF forced, maximum total D cap; underfill retained')
    write(OUTPUT/'spin-budget-qualification.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':qualify()
