"""Ideal one-step CI energies for every operator on previously fixed RAACS parents."""
import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="1"
import json,math,lzma,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
from score_search_v2 import BASE,CASES
from audit_score_v2 import Independent,load_trajectory
from paperstudy.sparse_raacs import evolve
from spin_budget import select
from classical_controls import Solver
from qiskit.quantum_info import Statevector
from raacsnext.sampler import circuit_from_actions
from qualification import write,OUTPUT

out=OUTPUT/"fixed-parent-exhaustive-v1"
angles=[math.pi/8,-math.pi/8,math.pi/4,-math.pi/4]
out.mkdir(exist_ok=True)
assert not (out/"result.json").exists()
write(out/"protocol.json",dict(cases=CASES,seed=120900,scope="full",criterion="full",
    stages=list(range(1,9)),angles=angles,D=128,methods=["actual_RAACS","gradient","gradient_per_cost"],
    diagnostic="Ideal one-step CI energies. All 570 operators and four angles; also report best among gamma-positive operators. Compare max two operators per selection rule. No main trial uses this information."))
stages=[]
with lzma.open(out/"candidates.jsonl.xz","wt") as stream:
    for case in CASES:
        model=Independent(case)
        solver=Solver(model.m,model.h,model.g)
        folder=BASE/"runs/full/full"/case/"120900"
        for record in load_trajectory(folder)["records"]:
            parent,=record["parents"]
            _,hc,_,ref=model.scores(record,"full")
            circuit=circuit_from_actions(model.m,parent["actions"])
            state={model.m["hf_id"]:1.+0j}
            for act in parent["actions"]:
                state=evolve(state,act,model.m["n_qubits"])
            top={}; ranks={}; energies={}; best_ids={}; allowed=[]
            for index,(op,detail) in enumerate(zip(model.ops,parent["details"],strict=True)):
                assert tuple(detail["operator"]["source"])==op.source and tuple(detail["operator"]["target"])==op.target
                if detail["eligible"]:
                    allowed.append(index)
                    gradient=abs(2*sum(np.conj(hc[model.index[x]])*a for x,a in op.action(ref).items()).real)
                    assert detail["cost"]>=1
                    ranks[index]=(gradient,gradient/detail["cost"])
                values=[]
                spaces=[]
                for angle in angles:
                    child=evolve(state,dict(source=op.source,target=op.target,theta=angle),model.m["n_qubits"])
                    prob={x:abs(a)**2 for x,a in child.items()}
                    norm=sum(prob.values());assert abs(norm-1)<1e-10
                    ids,_=select(model.m,{x:p/norm for x,p in prob.items()},128,exact=True)
                    values.append(model.independent_energy(ids));spaces.append(ids)
                energies[index]=min(values);best_ids[index]=spaces[int(np.argmin(values))]
                stream.write(json.dumps([case,record["call"],index,op.source,op.target,detail["eligible"],values])+"\n")
            top["actual_RAACS"]=[model.opindex[(tuple(item["source"]),tuple(item["target"]))] for item in parent["selected"]]
            for j,name in enumerate(("gradient","gradient_per_cost")):
                top[name]=sorted(allowed,key=lambda i:(-ranks[i][j],model.ops[i]))[:2]
            global_best=min(energies.values()); eligible_best=min(energies[i] for i in allowed)
            choices={name:min(indices,key=energies.get) for name,indices in top.items()}
            to_check=set(choices.values())|{min(energies,key=energies.get),min(allowed,key=energies.get)}
            for index in to_check:
                native=solver.solve(best_ids[index])
                assert abs(native["energy_Ha"]-energies[index])<1e-9
                q=model.ops[index].append(circuit,angles[0])
                exact=abs(Statevector.from_instruction(q).data)**2
                op=model.ops[index]
                child=evolve(state,dict(source=op.source,target=op.target,theta=angles[0]),model.m["n_qubits"])
                vector=np.zeros_like(exact)
                for x,a in child.items():vector[x]=abs(a)**2
                assert np.max(abs(vector-exact))<1e-10
            stages.append(dict(case=case,depth=record["call"],allowed=len(allowed),top2=top,all_best_Ha=global_best,
                eligible_best_Ha=eligible_best,loss_mHa={name:1000*(energies[idx]-eligible_best) for name,idx in choices.items()},
                independent_energies=len(to_check)))
assert len(stages)==16
write(out/"result.json",dict(stages=stages,candidate_evaluations=16*570*4,source_trajectories=2,new_shots=0,
    source_hashes={case:hashlib.sha256((BASE/"runs/full/full"/case/"120900/construction/score-trajectories.json.xz").read_bytes()).hexdigest() for case in CASES}))
for case in CASES:
    rows=[s for s in stages if s["case"]==case]
    print(case, {n:[round(s["loss_mHa"][n],4) for s in rows] for n in rows[0]["top2"]},flush=True)
