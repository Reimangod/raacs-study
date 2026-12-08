"""Compare measured Z-distributions and compiled resource increments at fixed parents."""
import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","RAYON_NUM_THREADS"):
    os.environ[key]="1"
import math,json
from collections import defaultdict
from itertools import product
import numpy as np
from qiskit import transpile
from qiskit.transpiler import CouplingMap
from qiskit.quantum_info import Statevector
from qualification import OUTPUT,physical,write
from audit_score_v2 import load_trajectory
from score_search_v2 import BASE,CASES,operator_pool
from benchmark.ansatz import measurement_equivalent_circuit
from raacsnext.sampler import circuit_from_actions

directory=OUTPUT/"fixed-parent-connectivity-v1"
settings=dict(seeds=[921,922,923],basis=["rz","sx","x","cx"],optimization_level=3,layout="identity",
    coupling=["all-to-all","bidirectional line"],candidate_angle=math.pi/8,
    scope="2 frozen trajectories, all 8 depths; proposals selected by the 4 residual-score variants; no noise or QPU execution.")
directory.mkdir(exist_ok=True)
write(directory/"protocol.json",settings)
ablations=json.loads((OUTPUT/"fixed-parent-exhaustive-v1/ablations.json").read_text())["rows"]
rows=[];deviation=0.
for case in CASES:
    m,*_=physical(case)
    ops=operator_pool(m["n_qubits"])
    for record in load_trajectory(BASE/"runs/full/full"/case/"120900")["records"]:
        depth=record["call"]
        context=next(x for x in ablations if x["case"]==case and x["depth"]==depth)
        parent,=record["parents"]
        qc=circuit_from_actions(m,parent["actions"])
        rules={k:v for k,v in context["top2"].items() if k.startswith("W")}
        def gates(circuit):
            return (int(circuit.count_ops().get("cx",0)),int(circuit.depth(filter_function=lambda inst:inst.operation.name=="cx")))
        originals={-1:qc}
        for idx in {i for selected in rules.values() for i in selected}:
            originals[idx]=ops[idx].append(qc,math.pi/8)
        topology={"all-to-all":CouplingMap.from_full(qc.num_qubits),"line":CouplingMap.from_line(qc.num_qubits)}
        for idx,original in originals.items():
            sampled,_=measurement_equivalent_circuit(original)
            expected=np.abs(Statevector.from_instruction(original).data)**2
            for name,cmap in topology.items():
                for seed in settings["seeds"]:
                    routed=transpile(sampled,basis_gates=settings["basis"],coupling_map=cmap,
                        optimization_level=3,initial_layout=list(range(qc.num_qubits)),seed_transpiler=seed)
                    edges=set(cmap.get_edges())
                    assert all(tuple(routed.find_bit(q).index for q in inst.qubits) in edges for inst in routed.data if len(inst.qubits)==2)
                    physical_probs=np.abs(Statevector.from_instruction(routed).data)**2
                    perm=routed.layout.final_index_layout()
                    logical=np.arange(1<<qc.num_qubits)
                    mapping=sum(((logical>>i)&1)<<j for i,j in enumerate(perm))
                    delta=float(np.max(np.abs(physical_probs[mapping]-expected)))
                    assert delta<1e-9
                    deviation=max(delta,deviation)
                    n,d=gates(routed)
                    rows.append(dict(case=case,depth=depth,operator=idx,topology=name,seed=seed,CNOT_count=n,CNOT_depth=d,
                        logical_cost=parent["details"][idx]["cost"] if idx>=0 else None,probability_error=delta,top2=rules))
write(directory/"result.json",dict(rows=rows,compiled_circuits=len(rows),max_probability_error=deviation,
                                    new_shots=0,actual_QPU_shots=0))
print(len(rows),deviation)
