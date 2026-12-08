"""Compile, preflight and run the 52-data-qubit N2 comparison as one IBM job."""
import argparse
from collections import Counter
import hashlib
import json
import time

import ffsim
import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, qpy
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

from build_raacs import HERE, WORKSPACE, SEEDS, molecule, write
from layout import service
from raacsnext.sampler import circuit_from_actions

LIVE = HERE/'live'
CLAIM=LIVE/'submit.started'
RECORD=LIVE/'job.json'
OLD_QPU=114
LOCAL_LIMIT=360
REMOTE_LIMIT=420
SHOTS=32768
METHODS=('raacs','lucj','hf')

def measure(circuit, indices):
    circuit=circuit.copy()
    circuit.add_register(ClassicalRegister(52,'config'))
    circuit.measure(range(52),indices)
    return circuit

def metrics(c,backend):
    times=[0.]*c.num_qubits
    used=set()
    def two(x):
        return x.operation.num_qubits==2 and x.operation.name not in {'barrier','delay'}
    for inst in c.data:
        name=inst.operation.name
        wires=tuple(c.find_bit(q).index for q in inst.qubits)
        if name!='barrier':
            used.update(wires)
            prop=backend.target[name].get(wires)
            if prop is None or prop.duration is None:
                if name not in {'rz','id'}:
                    raise RuntimeError('Missing calibrated duration for '+name)
                delay=0.
            else:
                delay=float(prop.duration)
        else:
            delay=0.
        stop=max((times[i] for i in wires),default=0)+delay
        for i in wires: times[i]=stop
    reset=backend.target['reset'] if 'reset' in backend.target else {}
    init=max((prop.duration for wire in used if (prop:=reset.get((wire,))) and prop.duration is not None),default=0.)
    return dict(native_2q=sum(two(i) for i in c.data),native_2q_depth=c.depth(two),
                physical_used=len(used),circuit_seconds=max(times)+init)

def prepare():
    m,_,_,data=molecule()
    l=json.loads((WORKSPACE/'layout.json').read_text())
    backend=service().backend(l['backend'])
    if backend.num_qubits!=156 or not backend.status().operational:
        raise RuntimeError('The preregistered 156-qubit backend is not operational')
    reps=float(backend.default_rep_delay)
    blocked=l['physical_data_layout']
    interleaved_bits=[51-2*i for i in range(26)]+[50-2*i for i in range(26)]
    raacs_layout=[None]*52
    for bit,physical in zip(interleaved_bits,blocked):
        raacs_layout[bit]=physical

    def compile_best(logical,initial,lucj=False):
        candidates=[]
        for seed in (17,41,83):
            pm=generate_preset_pass_manager(backend=backend,optimization_level=3,initial_layout=initial,seed_transpiler=seed)
            if lucj:pm.pre_init=ffsim.qiskit.PRE_INIT
            out=pm.run(logical)
            info=metrics(out,backend)
            candidates.append((out,info,seed))
        out,info,seed=min(candidates,key=lambda x:(x[1]['native_2q'],x[1]['native_2q_depth'],x[2]))
        out.metadata={}
        return out,dict(**info,transpiler_seed=seed)

    hf,hi=compile_best(measure(circuit_from_actions(m,[]),list(range(52))),raacs_layout)
    with np.load(WORKSPACE/f"lucj-{l['cross_links']}.npz",allow_pickle=False) as z:
        op=ffsim.UCJOpSpinBalanced(diag_coulomb_mats=z['coulomb'],orbital_rotations=z['rotation'],
                                  final_orbital_rotation=z['final_rotation'])
    # Check the comparison's two spin-sector conventions independently of the final state.
    ffsim_hf=ffsim.qiskit.PrepareHartreeFockJW(26,(5,5)).definition.decompose()
    assert set(ffsim_hf.count_ops())-{'global_phase'}=={'x'}
    x_positions=[ffsim_hf.find_bit(inst.qubits[0]).index for inst in ffsim_hf.data if inst.operation.name=='x']
    assert sum(1<<interleaved_bits[i] for i in x_positions)==m['hf_id']

    logical=QuantumCircuit(52)
    logical.append(ffsim.qiskit.PrepareHartreeFockJW(26,(5,5)),range(52))
    logical.append(ffsim.qiskit.UCJOpSpinBalancedJW(op),range(52))
    lucj,li=compile_best(measure(logical,interleaved_bits),blocked,True)
    print('LUCJ',li,flush=True)
    pairs=[]
    for seed in SEEDS:
        bank=json.loads((WORKSPACE/f'bank-{seed}.json').read_text())
        assert bank['meta']['problem_id']==m['problem_id']
        pubs=[(lucj,dict(**li,method='lucj',block=seed,member=0,shots=SHOTS)),
              (hf,dict(**hi,method='hf',block=seed,member=0,shots=SHOTS))]
        for i,mem in enumerate(bank['members']):
            n=len(bank['members'])
            shot=SHOTS//n+int(i<SHOTS%n)
            circuit,info=compile_best(measure(circuit_from_actions(m,mem['actions']),list(range(52))),raacs_layout)
            pubs.append((circuit,dict(**info,method='raacs',block=seed,member=i,shots=shot)))
        for i in np.random.default_rng(seed).permutation(len(pubs)):
            pairs.append(pubs[i])
    circuits=[q for q,_ in pairs]
    rows=[info for _,info in pairs]
    assert sum(r['shots'] for r in rows)==393216
    def estimate():return sum((reps+r['circuit_seconds'])*r['shots']+2 for r in rows)
    if estimate()>LOCAL_LIMIT:
        for r in rows:r['shots']//=2
    if estimate()>LOCAL_LIMIT:
        raise RuntimeError('Even the halved shot budget exceeds the registered QPU limit')
    LIVE.mkdir(exist_ok=True)
    path=LIVE/'circuits.qpy'
    with path.open('wb') as out:qpy.dump(circuits,out)
    preflight=dict(backend=backend.name,data_qubits=52,entries=rows,layout=l,
                   qpy_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),rep_delay=reps,
                   shots=sum(r['shots'] for r in rows),estimated_qpu_seconds=estimate(),
                   assumed_overhead_seconds_per_pub=2,previous_H12_seconds=OLD_QPU,
                   max_execution_time_seconds=REMOTE_LIMIT)
    write(LIVE/'preflight.json',preflight)
    print(preflight['backend'],preflight['shots'],preflight['estimated_qpu_seconds'],flush=True)

def run():
    client=service()
    from qiskit_ibm_runtime import SamplerV2
    if RECORD.is_file():
        job=client.job(json.loads(RECORD.read_text())['job_id'])
    else:
        if CLAIM.exists():
            raise RuntimeError('Previous submission outcome is unresolved. Check IBM Workloads before any new submission.')
        pre=json.loads((LIVE/'preflight.json').read_text())
        assert pre['estimated_qpu_seconds']<=LOCAL_LIMIT and OLD_QPU+REMOTE_LIMIT<600
        path=LIVE/'circuits.qpy'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==pre['qpy_sha256']
        with path.open('rb') as f:circuits=qpy.load(f)
        rows=pre['entries']
        assert len(circuits)==len(rows) and set(r['method'] for r in rows)==set(METHODS)
        counts=Counter()
        for r in rows:counts[(r['block'],r['method'])]+=r['shots']
        assert len(counts)==12 and len(set(counts.values()))==1
        backend=client.backend(pre['backend'])
        opts=dict(max_execution_time=REMOTE_LIMIT,
                  execution=dict(rep_delay=pre['rep_delay'],init_qubits=True),
                  twirling=dict(enable_gates=False,enable_measure=False),
                  dynamical_decoupling=dict(enable=False),
                  environment=dict(job_tags=['n2-52-raacs-lucj-hf']))
        sampler=SamplerV2(mode=backend,options=opts)
        with CLAIM.open('x') as f:
            json.dump(dict(backend=backend.name,sha256=pre['qpy_sha256'],max_execution_time=REMOTE_LIMIT),f)
        job=sampler.run([(c,None,r['shots']) for c,r in zip(circuits,rows)])
        write(RECORD,dict(backend=backend.name,job_id=job.job_id()))
        print('Submitted',job.job_id(),flush=True)
    while not job.in_final_state():
        print(job.status(),flush=True)
        time.sleep(20)
    pre=json.loads((LIVE/'preflight.json').read_text())
    results=job.result()
    assert len(results)==len(pre['entries'])
    obs=[]
    for row,item in zip(pre['entries'],results):
        counts=item.data.config.get_int_counts()
        assert sum(counts.values())==row['shots']
        obs.append(dict(**row,counts=counts))
    spans=[]
    for span in results.metadata.get('execution',{}).get('execution_spans',[]):
        per=Counter()
        for i in span.pub_idxs:per[pre['entries'][i]['method']]+=int(span.mask(i).sum())
        spans.append(dict(duration_seconds=(span.stop-span.start).total_seconds(),shots_by_method=per))
    write(LIVE/'counts.json',dict(job_id=job.job_id(),backend=pre['backend'],qpu_seconds=job.usage(),
                                 rows=obs,execution_spans=spans))
    print('Complete',job.job_id(),job.usage(),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['prepare','run'])
    {'prepare':prepare,'run':run}[p.parse_args().action]()
