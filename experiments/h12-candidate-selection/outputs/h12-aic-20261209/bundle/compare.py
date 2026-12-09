"""Independent final sampling, CEN2 selection and singlet diagonalization. Float64."""
import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy import sparse

HERE=Path(__file__).resolve().parent
SEEDS=range(7000,7003)

def sample(circuit,xp,host):
    counts=Counter()
    errors=[]
    for index,member in enumerate(circuit['members']):
        ids=[circuit['hf']]
        v=xp.ones(1,dtype=xp.complex128)
        for gate in member['gates']:
            bits=[23-q for q in gate['axes']]
            m=np.array(gate['real'])+1j*np.array(gate['imag'])
            mask=sum(1<<b for b in bits)
            paths=[]
            for col,det in enumerate(ids):
                local=sum(((det>>b)&1)<<(len(bits)-1-j) for j,b in enumerate(bits))
                for row in np.flatnonzero(m[:,local]):
                    dest=(det&~mask)|sum(((int(row)>>(len(bits)-1-j))&1)<<b for j,b in enumerate(bits))
                    paths.append((dest,col,m[row,local]))
            reachable=sorted({x for x,_,_ in paths})
            index_of={x:i for i,x in enumerate(reachable)}
            trans=np.zeros((len(reachable),len(ids)),dtype=np.complex128)
            for dest,col,value in paths: trans[index_of[dest],col]=value
            v=xp.asarray(trans)@v
            ids=reachable
        p=xp.abs(v)**2
        oracle=dict(zip(member['ideal_support'],member['probs']))
        err=float(max(abs(a-oracle.get(det,0)) for det,a in zip(ids,host(p))))
        if err>1e-10 or abs(float(p.sum())-1)>1e-10:
            raise RuntimeError('Circuit probability validation failed')
        errors.append(err)
        k=len(circuit['members'])
        shots=10000//k+int(index<10000%k)
        # Identical uniforms for CPU validation and GPU sampling.
        rng=np.random.default_rng(np.random.SeedSequence([805121, circuit['seed'],index]))
        cdf=xp.cumsum(p/p.sum());cdf[-1]=1.
        draws=host(xp.searchsorted(cdf,xp.asarray(rng.random(shots)),side='right'))
        counts.update(ids[i] for i in draws)
    assert sum(counts.values())==10000
    return counts,max(errors)

def pack(groups,score,capacity):
    rank=sorted(((key,members,float(sum(score[i] for i in members))) for key,members in groups.items()),
                key=lambda row:(-row[2],row[0]))
    rank=[r for r in rank if r[2]>0]
    feasible=[0]*(len(rank)+1);feasible[-1]=1
    mask=(1<<(capacity+1))-1
    for i in range(len(rank)-1,-1,-1):
        size=len(rank[i][1]);feasible[i]=(feasible[i+1]|(feasible[i+1]<<size))&mask
    assert feasible[0]>>capacity&1
    selected=[]
    for i,(_,members,_) in enumerate(rank):
        remaining=capacity-len(selected)-len(members)
        if remaining>=0 and feasible[i+1]>>remaining&1:selected.extend(members)
    assert len(selected)==capacity
    return selected

def calculate(d,mode):
    start=time.monotonic()
    if mode=='a100':
        import cupy as xp
        from cupyx.scipy.sparse import csr_matrix as device_sparse
        from cupyx.scipy.sparse.linalg import eigsh
        name=xp.cuda.runtime.getDeviceProperties(0)['name'].decode()
        if 'A100' not in name: raise RuntimeError('A100 required: '+name)
        host=xp.asnumpy
    else:
        import numpy as xp
        from scipy.sparse.linalg import eigsh
        device_sparse=sparse.csr_matrix
        host=np.asarray
        name='CPU validation'
    with np.load(HERE/f'space-{d}.npz') as z: data=dict(z)
    det=data['ids'];H=sparse.load_npz(HERE/f'H-{d}.npz')
    Q=sparse.load_npz(HERE/f'Q-{d}.npz')
    B=set(map(int,data['B']));C=set(map(int,data['classical']))
    assert not B&C
    retained=B|C
    key_by_id={int(i):tuple(map(int,k)) for i,k in zip(det,data['keys'])}
    by_key=defaultdict(list)
    for i in det: by_key[key_by_id[int(i)]].append(int(i))
    scored=set(map(int,data['raw'][data['hci_scored']]))
    seen=set(map(int,data['raw'][data['hci_seen']]))|C|B
    cache={}
    def solve(raw):
        keys={key_by_id[i] for i in raw}
        extra=frozenset(x for key in keys for x in by_key[key] if x not in retained)
        if extra in cache: return cache[extra]
        pool=np.array(sorted(C|extra),np.int64)
        idx=np.searchsorted(det,pool)
        P=device_sparse(H[idx][:,idx].tocsr())
        diag=P.diagonal()
        den=data['energy'].item()-diag
        den=xp.where(den>0,1.,-1.)*xp.maximum(xp.abs(den),1e-12)
        r=xp.asarray(data['residual'][idx])
        a0=r/den
        a1=(r+P@a0-diag*a0)/den
        val=host(xp.abs(r+P@a1-diag*a1)**2/xp.abs(den))
        groups=defaultdict(list)
        for i,x in enumerate(pool):groups[key_by_id[int(x)]].append(i)
        additions=pool[pack(groups,val,20000-len(B))]
        final=np.array(sorted(B|set(additions)),np.int64)
        assert len(final)==20000
        ix=np.searchsorted(det,final)
        basis=Q[ix]; cols=np.unique(basis.indices)
        basis=basis[:,cols].tocsr()
        q=device_sparse(basis);ham=device_sparse(H[ix][:,ix].tocsr())
        block=(q.T@(ham@q)).tocsr()
        initial=xp.asarray(np.random.default_rng(76251).normal(size=len(cols)))
        w,v=eigsh(block,k=1,which='SA',v0=initial,tol=1e-11,maxiter=4000,ncv=48)
        E=float(w[0]);coeff=q@v[:,0]
        residual=float(xp.linalg.norm(ham@coeff-E*coeff))
        if residual>1e-8: raise RuntimeError(f'Ritz residual {residual}')
        result=dict(energy_Ha=E,determinants=len(final),singlet_dimension=len(cols),
                    ritz_residual_Ha=residual,spin_completed_extra=len(extra),
                    adopted_extra=sorted(int(x) for x in extra.intersection(final)),
                    selected_ids_sha256=hashlib.sha256(final.astype('<i8').tobytes()).hexdigest())
        cache[extra]=result
        return result
    base=solve(set())
    rows=[]
    for seed in SEEDS:
        circuit=json.loads((HERE/f'circuit-{d}-{seed}.json').read_text())
        counts,p_error=sample(circuit,xp,host); obs=set(counts)
        assert obs<=set(map(int,data['raw']))
        raw_new=obs-seen
        parents=circuit['classical_connection_parents']
        evaluated=set(circuit['classical_evaluated_products'])
        strict_new={x for x in raw_new if x not in evaluated and all((x^p).bit_count()>4 for p in parents)}
        groups=dict(pool_outside=obs-(C|B),unscored=obs-(scored|C|B),
                    hci_unseen=raw_new,unseen_both=strict_new,
                    seen_only=(obs-(C|B))-strict_new,
                    hci_seen_only=(obs-(C|B))-raw_new)
        results={}
        for label,source in groups.items():
            sol=solve(source)
            results[label]=dict(**sol,gain_mHa=1000*(base['energy_Ha']-sol['energy_Ha']),
                                admitted_direct=sorted(source.intersection(sol['adopted_extra'])))
        marginal=1000*(results["seen_only"]["energy_Ha"]-results["pool_outside"]["energy_Ha"])
        rows.append(dict(seed=seed,direct=len(obs),in_retained=len(obs&(C|B)),
                         strict_marginal_gain_mHa=marginal,
                         hci_unseen_marginal_gain_mHa=1000*(results['hci_seen_only']['energy_Ha']-results['pool_outside']['energy_Ha']),
                         hci_seen=len(obs&seen),seen_by_either=len(obs-strict_new),
                         new_direct_ids={k:sorted(v) for k,v in groups.items()},
                         direct_counts=dict(sorted(counts.items())),max_probability_error=p_error,
                         construction_shots=circuit['construction_shots'],independent_final_shots=10000,
                         results=results))
    return dict(distance_A=d,hardware=name,backend=mode,baseline_D=len(B),classical_candidates=len(C),
                reference=base,rows=rows,elapsed_seconds=time.monotonic()-start)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--device',choices=['a100','cpu'],default='a100')
    p.add_argument('--distance',choices=['1.2','1.8'],required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    r=calculate(args.distance,args.device)
    with args.out.open('x') as f: json.dump(r,f,indent=2,allow_nan=False)
    for row in r['rows']:
        print(r['hardware'],r['distance_A'],row['seed'],row['direct'],row['hci_seen'],
              {k:round(v['gain_mHa'],6) for k,v in row['results'].items()},flush=True)
