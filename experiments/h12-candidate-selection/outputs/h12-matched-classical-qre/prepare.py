"""Construct equal-cardinality, spin-complete proposals without looking at final energies."""
from pathlib import Path
import os,sys,json,csv
from collections import defaultdict
import numpy as np
OUT=Path(__file__).resolve().parent
work=OUT.parent.parent/'work/raacs-validation-20261201'
sys.path.insert(0,str(work))
from qre_candidate_selection import ranked_bundles
from qualification import OUTPUT
qbase=OUTPUT/'qre-full-workflow-v1'
qfinite=OUTPUT/'qre-finite-sampling-v1/runs/projected'
case='H12_R1.8'
def occ(ids):
    a=np.zeros_like(ids);b=a.copy()
    for i in range(12):
        a|=((ids>>(23-2*i))&1)<<i
        b|=((ids>>(22-2*i))&1)<<i
    return ((a|b)<<12)|(a&b)

def groups(ids):
    grouped=defaultdict(list)
    for x,k in zip(ids,occ(ids)):
        grouped[int(k)].append(int(x))
    return dict(grouped)

def pack_exact(order,cap,allow_less=False):
    # Suffix bitsets encode reachable dimensions. Prefer the highest-ranked
    # group whenever the remaining exact dimension can still be reached.
    sizes=[len(g) for g in order]; mask=(1<<(cap+1))-1
    suffix=[1]*(len(order)+1)
    for i in range(len(order)-1,-1,-1):
        suffix[i]=suffix[i+1]|((suffix[i+1]<<sizes[i])&mask)
    if allow_less:
        cap=suffix[0].bit_length()-1
    assert (suffix[0]>>cap)&1
    result=[]
    for i,g in enumerate(order):
        if cap>=len(g) and ((suffix[i+1]>>(cap-len(g)))&1):
            result.extend(g);cap-=len(g)
        if not cap: break
    assert cap==0
    return np.array(sorted(result),np.int64)

def main():
    (OUT/'proposals').mkdir(exist_ok=True)
    with np.load(qbase/'baseline'/case/'baseline.npz') as z:
        sec,hci,B=z['sector_ids'],z['hci'],z['ids']
    with np.load(OUT.parent/'h12-aic-20261209/bundle/space-1.8.npz') as z:
        C=z['classical'];assert np.array_equal(B,z['B'])
    with np.load(qbase/'selection-v2'/case/'pools.npz') as z: assert np.array_equal(C,z['classical'])
    code=occ(sec)
    eligible=sec[np.isin(code,np.unique(code[hci>0]))]
    outside=np.setdiff1d(eligible,np.union1d(C,B));eg=groups(outside)
    ranks=dict(zip(sec[hci>0],hci[hci>0]))
    order=[g for k,g in ranked_bundles(eg,ranks)]
    assert all(sum(ranks.get(x,0.) for x in g)>0 for g in order)
    candidates={}
    rows=[]
    def save(name,add,ref,source,seed,arm,rep=0):
        assert len(np.unique(add))==len(add) and np.intersect1d(add,np.union1d(B,C)).size==0
        np.save(OUT/'proposals'/(name+'.npy'),add)
        rows.append(dict(name=name,reference=ref,source=source,seed=seed,arm=arm,rep=rep,K=len(add)))
    for i in range(20):
        source_data={}
        for mode,seed in [('RAACS',7100+i),('QRE',8100+i)]:
            if mode=='RAACS':
                path=OUT.parent/'h12-cas-raacs-new20'
                trial=json.loads((path/'trials/1.8'/str(seed)/'readout.json').read_text())
                hist={int(k):v for k,v in trial['counts'].items()}
                with np.load(path/'ci'/str(seed)/'scores.npz') as z:pool=z['ids']
            else:
                path=qfinite/str(seed)/'10000'
                with np.load(path/'observations.npz') as z:hist=dict(zip(map(int,z['ids']),map(int,z['counts'])))
                with np.load(path/'selection.npz') as z:pool=z['candidate_pool']
            add=np.setdiff1d(pool,C); gs=groups(add)
            assert np.array_equal(add,sec[np.isin(code,list(gs))])
            assert np.isin(list(gs),occ(np.array(sorted(hist)))).all()
            priority=[g for k,g in ranked_bundles(gs,hist)]
            ref=mode+str(seed)
            save(ref,add,ref,mode,seed,'source')
            source_data[mode]=(add,priority,ref,seed)
            for rep in range(6):
                name=ref+('-next' if rep==0 else f'-rand{rep}')
                if not rep:
                    if len(add) not in candidates: candidates[len(add)]=pack_exact(order,len(add))
                    supplement=candidates[len(add)]
                else:
                    rng=np.random.default_rng(np.random.SeedSequence([120912,seed,rep]))
                    supplement=pack_exact([order[j] for j in rng.permutation(len(order))],len(add))
                assert len(supplement)==len(add)
                save(name,supplement,ref,mode,seed,'HCI-next' if rep==0 else 'random',rep)
        # Pair runs by their pre-existing seed order. Truncate QRE by observed
        # shot count, using the RAACS addition count as the budget.
        ra,rord,rref,rs=source_data['RAACS'];qa,qord,qref,qs=source_data['QRE']
        cap=min(len(ra),len(qa))
        while cap:
            rcut=pack_exact(rord,cap,True);qcut=pack_exact(qord,cap,True)
            if len(rcut)==len(qcut)==cap: break
            cap=min(len(rcut),len(qcut))
        assert cap>0
        for ref,arr,source,seed in [(rref,rcut,'RAACS',rs),(qref,qcut,'QRE',qs)]:
            save(ref+'-matched',arr,ref,source,seed,'head-to-head')
    with (OUT/'design.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print(len(rows),'arms;',len(eg),'eligible remaining spatial configurations;',len(outside),'determinants')
if __name__=='__main__':main()
