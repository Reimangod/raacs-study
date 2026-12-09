"""Native RAACS B4 search with QRE's normalized multiconfiguration reference as input."""
import os
for var in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[var]="1"
import sys,json,hashlib
from collections import Counter
from functools import lru_cache
from pathlib import Path
import numpy as np
from qiskit import QuantumCircuit
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
sys.path.insert(0,str(ROOT/'work/raacs-validation-20261201'))
from qualification import OUTPUT,digest,write
import qre_inputs
from paperstudy.sparse_raacs import local_unitary,evolve
from benchmark.local_sampler_primitives import LocalQE
from benchmark.ansatz import resources,measurement_equivalent_circuit
from frontierloop.spin_beam import SpinBeamEngine
from frontierloop.journal import circuit_id,normalized
import frontierloop.io as fio
fio.ROOT=OUT

def initial_dir(d):
    return OUTPUT/('qre-full-workflow-v1' if d=='1.8' else 'h12-two-bonds-a100-v1/classical')

def apply_gate(ids,amps,action):
    src,dst,theta=action
    axes,U=local_unitary(src,dst,theta)
    bits=[23-q for q in axes]
    placed=np.array([sum(((i>>(len(bits)-1-j))&1)<<bit for j,bit in enumerate(bits)) for i in range(len(U))])
    cols=np.zeros(len(ids),int)
    for j,bit in enumerate(bits):cols|=((ids>>bit)&1)<<(len(bits)-1-j)
    dest=[];weights=[]
    for row in range(len(U)):
        factor=U[row,cols];keep=factor!=0
        if keep.any():
            dest.append((ids[keep]&~int(max(placed)))|placed[row]);weights.append(factor[keep]*amps[keep])
    raw=np.concatenate(dest); vals=np.concatenate(weights); order=np.argsort(raw,kind='stable')
    keys,start=np.unique(raw[order],return_index=True)
    merged=np.add.reduceat(vals[order],start);keep=merged!=0
    assert abs(np.vdot(merged,merged).real-1)<1e-10
    return keys[keep],merged[keep]

class CASJournal:
    def __init__(self,ids,amps,identity):
        self.initial=(ids,amps); self.run_id=identity; self.log=[]
    @lru_cache(maxsize=40)
    def state(self,actions):
        if not actions:return self.initial
        return apply_gate(*self.state(actions[:-1]),actions[-1])
    def distribution(self,actions):
        keys=tuple((tuple(a['source']),tuple(a['target']),float(a['theta'])) for a in actions)
        ids,c=self.state(keys)
        return ids,c
    def measure(self,meta,actions,shots,role):
        # The native bank splits its remaining budget here after construction.
        # Use the fixed, independent 10,000-shot readout below instead.
        if isinstance(role,list) and role[0]=='independent-final':
            return {'actions':normalized(actions)}
        cid=circuit_id(meta,actions);q=QuantumCircuit(24)
        for a in actions:q=LocalQE(tuple(a['source']),tuple(a['target']),24).append(q,a['theta'])
        ids,c=self.distribution(actions);p=abs(c)**2
        seed=int(digest([self.run_id,role])[:16],16)
        hist=np.random.default_rng(seed).multinomial(shots,p/p.sum())
        obs={int(x):int(k) for x,k in zip(ids[hist>0],hist[hist>0])}
        assert sum(obs.values())==shots
        cost=resources(measurement_equivalent_circuit(q)[0],len(actions),len(actions))
        self.log.append(dict(role=role,shots=shots,counts=obs,actions=normalized(actions)))
        return dict(id=cid,actions=actions,observed=obs,circuit=q,metadata=dict(sampling_resources=cost,preparation_resources=cost.copy()))

def run(d,seed):
    case='H12_R'+d; qre_inputs.BASE=initial_dir(d)
    m,h,g,ids,c=qre_inputs.load(case); folder=OUT/'trials'/d/str(seed);folder.mkdir(parents=True,exist_ok=True)
    resultfile=folder/'readout.json'
    if resultfile.exists():return
    assert len(ids)==(185 if d=='1.2' else 798) and abs(c@c-1)<1e-10
    runid=digest(['H12-new-RAACS-construction-v1','native-B4',seed,m['problem_id']])
    journal=CASJournal(ids,c.astype(complex),runid)
    engine=SpinBeamEngine(m,h,g,journal,folder,100000,600)
    engine.construction_cap=14880
    result=engine.run();bank=result.pop('final_members');counts=Counter()
    members=[]
    for index,row in enumerate(bank):
        acts=row['member']['actions'];bits,amp=journal.distribution(acts)
        independent=dict(zip(map(int,ids),map(complex,c)))
        for act in acts: independent=evolve(independent,act,24,max_states=853776)
        dmap=dict(zip(map(int,bits),amp))
        error=max(abs(dmap.get(x,0)-independent.get(x,0)) for x in dmap.keys()|independent.keys())
        assert error<1e-10
        p=abs(amp)**2;cdf=np.cumsum(p/p.sum());cdf[-1]=1.
        rng=np.random.default_rng(np.random.SeedSequence([805121,seed,index]))
        n=10000//len(bank)+int(index<10000%len(bank))
        samples=bits[np.searchsorted(cdf,rng.random(n),side='right')]
        counts.update(map(int,samples))
        members.append(dict(actions=acts,shots=n,support=len(bits),verification_max_amplitude_error=error))
    shots=sum(x['shots'] for x in journal.log)
    assert shots==result['pilot_model_shots'] and sum(counts.values())==10000
    for x in counts:assert (x&0x555555).bit_count()==(x&0xaaaaaa).bit_count()==6
    write(folder/'pilot.json',journal.log)
    write(resultfile,dict(distance=d,seed=seed,counts=dict(counts),members=members,depth=result['completed_depth'],
         stop=result['construction_stop_reason'],pilot_shots=shots,cpu_seconds=result['construction_CPU_seconds'],
         reference_sha256=m['artifact_hashes']['reference.npz'],reference_support=len(ids),final_shots=10000))
    print(d,seed,result['completed_depth'],shots,len(counts),flush=True)
if __name__=='__main__':
    for seed in (7000,7001,7002):run(sys.argv[1],seed)
