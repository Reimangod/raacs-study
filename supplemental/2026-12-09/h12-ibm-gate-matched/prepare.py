"""Freeze matched H12 IBM circuits. Invocation without --live only uses the saved topology."""
import argparse
import json
from pathlib import Path
import sys

import networkx as nx
import numpy as np
from qiskit import ClassicalRegister, qpy, transpile
from qiskit.quantum_info import Operator
from qiskit.transpiler import CouplingMap

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE/'sdk'))
sys.path.insert(0, str(HERE.parent/'validation'/'source'))
from qualification import OUTPUT, write
from adapt_math import circuit
from qre_inputs import load
from raacsnext.sampler import circuit_from_actions

SEEDS = range(7000,7006)
ROUTE_SEEDS = (17,41,83)

def measures(c):
    c = c.copy()
    c.add_register(ClassicalRegister(24,'config'))
    c.measure(range(24),c.cregs[0])
    return c

def metrics(c):
    def two(inst):
        return inst.operation.num_qubits == 2 and inst.operation.name not in {'barrier','delay'}
    return sum(two(x) for x in c.data),c.depth(two)

def fold(c):
    out = c.copy_empty_like()
    insertions = 0
    count = metrics(c)[0]
    for instruction in c.data:
        out.append(instruction)
        op = instruction.operation
        if op.num_qubits != 2 or op.name not in {'cz','ecr','cx'}:
            continue
        if insertions >= count//2:
            continue
        U = Operator(op).data
        if not np.allclose(U@U,np.eye(4),atol=1e-12):
            raise RuntimeError('Fold gate is not self-inverse')
        out.barrier(*instruction.qubits)
        out.append(instruction)
        out.barrier(*instruction.qubits)
        out.append(instruction)
        out.barrier(*instruction.qubits)
        insertions += 1
    assert metrics(out)[0] == metrics(c)[0]+2*insertions and insertions>0
    return out

def backend_service():
    from qiskit_ibm_runtime import QiskitRuntimeService
    return QiskitRuntimeService(name='raacs-h12')

def build(live=False, backend_name=None):
    meta,*_ = load('H12_R1.8')
    if live:
        service=backend_service()
        candidates=[b for b in service.backends(min_num_qubits=156,operational=True,simulator=False) if b.num_qubits==156]
        backend=service.backend(backend_name) if backend_name else min(candidates,key=lambda b:(b.status().pending_jobs,b.name))
        if backend.num_qubits != 156 or not backend.status().operational:
            raise RuntimeError('A usable 156-qubit IBM backend is required')
        edges=list(backend.coupling_map)
        rep_delay=float(backend.default_rep_delay)
    else:
        config=json.loads((HERE.parent/'ibm-10min-benchmark-20261208/fez-topology.json').read_text())
        edges=config['coupling_map']
        rep_delay=250e-6
    graph=nx.Graph(edges)
    patch=list(nx.bfs_tree(graph,min(nx.center(graph))))[:24]
    cmap=CouplingMap([(patch.index(a),patch.index(b)) for a,b in edges if a in patch and b in patch])
    def compiled(q):
        candidates=[]
        for seed in ROUTE_SEEDS:
            kwargs=dict(optimization_level=3,seed_transpiler=seed)
            if live:
                out=transpile(q,backend=backend,initial_layout=patch,**kwargs)
            else:
                out=transpile(q,basis_gates=['rz','sx','x','cz'],coupling_map=cmap,initial_layout=list(range(24)),**kwargs)
            candidates.append(out)
        return min(candidates,key=metrics)
    hf=compiled(measures(circuit_from_actions(meta,[])))
    banks={}
    for seed in SEEDS:
        source=OUTPUT/f'h12-raacs-proposals-v2/runs/native-B4/{seed}/result.json'
        run=json.loads(source.read_text())
        assert run['status']=='COMPLETED' and run['input_problem_id']==meta['problem_id']
        banks[seed]=[(compiled(measures(circuit_from_actions(meta,m['actions']))),m['actions']) for m in run['members']]
    # A single common rectangle retains all preselected RAACS banks, independent of outcomes.
    all_resources=[metrics(q) for bank in banks.values() for q,_ in bank]
    cap_count=max(x[0] for x in all_resources)
    cap_depth=max(x[1] for x in all_resources)
    entries=[];pubs=[]
    for seed in SEEDS:
        rotations=json.loads((HERE/f'adapt-{seed}.json').read_text())['angles']
        for step in range(len(rotations),0,-1):
            ac=compiled(measures(circuit(24,meta['hf_id'],rotations[:step])))
            count,depth=metrics(ac)
            if count<=cap_count and depth<=cap_depth:
                break
        else:raise RuntimeError(f'No nontrivial ADAPT prefix under the common caps for {seed}')
        bank=banks[seed]
        rows=[('raacs',i,q,actions) for i,(q,actions) in enumerate(bank)]
        rows.extend([('adapt',0,ac,rotations[:step]),('hf',0,hf,[])])
        rows.extend(('fold',i,fold(q),actions) for i,(q,actions) in enumerate(bank))
        for j in np.random.default_rng(seed).permutation(len(rows)):
            label,index,q,actions=rows[j]
            gate_count,depth=metrics(q)
            n=len(bank) if label in {'raacs','fold'} else 1
            shots=16384//n+int(index<16384%n)
            if live:
                duration=0.
                end=[0.]*q.num_qubits
                for item in q.data:
                    wires=tuple(q.find_bit(w).index for w in item.qubits)
                    start=max((end[w] for w in wires),default=0)
                    if item.operation.name=='barrier':
                        delta=0
                    else:
                        prop=backend.target[item.operation.name].get(wires)
                        if prop is None or prop.duration is None:
                            if item.operation.name not in {'rz','id'}: raise RuntimeError('Missing instruction duration')
                            delta=0
                        else: delta=float(prop.duration)
                    for wire in wires:end[wire]=start+delta
                used={q.find_bit(w).index for item in q.data if item.operation.name=='measure' for w in item.qubits}
                reset=backend.target['reset'] if 'reset' in backend.target else {}
                init=max((prop.duration for wire in used if (prop:=reset.get((wire,))) and prop.duration is not None),default=0.)
                duration=max(end)+init
            else: duration=100e-6
            entries.append(dict(seed=seed,method=label,member=index,shots=shots,gate_count=gate_count,depth=depth,
                                assumed_or_computed_circuit_seconds=duration,logical_parameters=actions))
            pubs.append(q)
    estimate=sum((rep_delay+x['assumed_or_computed_circuit_seconds'])*x['shots']+2 for x in entries)
    preflight=dict(backend=backend.name if live else 'offline FakeFez coupling map',
                   description='Shared per-circuit native 2q count and depth limits apply to RAACS and ADAPT. Folded RAACS is a separate noise control.',
                   caps=[cap_count,cap_depth],physical_initial_layout=patch,entries=entries,
                   shots=sum(x['shots'] for x in entries),rep_delay_seconds=rep_delay,estimated_usage_seconds=estimate,
                   overhead_assumption='2 seconds for every PUB, before live dry-run',
                   live_backend_used=live)
    where=HERE/('live' if live else 'offline')
    where.mkdir(exist_ok=True)
    with (where/'circuits.qpy').open('wb') as handle:qpy.dump(pubs,handle)
    write(where/'preflight.json',preflight)
    print(preflight['backend'],preflight['caps'],preflight['shots'],preflight['estimated_usage_seconds'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--live',action='store_true');p.add_argument('--backend')
    opts=p.parse_args();build(opts.live,opts.backend)
