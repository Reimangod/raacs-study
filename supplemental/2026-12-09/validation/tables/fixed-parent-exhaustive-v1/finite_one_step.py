"""Post-hoc finite-shot check for the large, oppositely directed examples."""
import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="1"
import json,math,hashlib
import numpy as np
from collections import Counter
from score_search_v2 import BASE
from qualification import OUTPUT,write
from audit_score_v2 import Independent,load_trajectory
from spin_budget import select
from classical_controls import Solver
from paperstudy.sparse_raacs import evolve
from raacsnext.sampler import circuit_from_actions
from benchmark.ansatz import measurement_equivalent_circuit,resources

directory=OUTPUT/"fixed-parent-exhaustive-v1"
out=directory/"finite-sampling"
out.mkdir(exist_ok=True)
stages=json.loads((directory/"result.json").read_text())["stages"]
contexts=[("H6_R2.2",8),("BeH2_R2.5",2)]
write(out/"protocol.json",dict(contexts=contexts,sampling_repetitions=200,screening_shots=64,heldout_shots=95872,
    study="Post hoc two contrasting contexts. RNG streams shared for identical candidate and repetition; disjoint held-out stream. Within-rule tie break by compiled resources then operator index and angle index. Different from native circuit-hash tie break.",
    unit="conditional resampling of one fixed parent per context; no new independent circuit construction"))
results=[]
for case,depth in contexts:
    model=Independent(case)
    solver=Solver(model.m,model.h,model.g)
    context=next(s for s in stages if s["case"]==case and s["depth"]==depth)
    record=load_trajectory(BASE/"runs/full/full"/case/"120900")["records"][depth-1]
    parent,=record["parents"]; parent_circuit=circuit_from_actions(model.m,parent["actions"])
    source={model.m["hf_id"]:1.+0j}
    for act in parent["actions"]:
        source=evolve(source,act,model.m["n_qubits"])
    methods=context["top2"];candidates={};keys={}
    for index in sorted(set(i for ids in methods.values() for i in ids)):
        op=model.ops[index]
        for j,theta in enumerate((-math.pi/4,-math.pi/8,math.pi/8,math.pi/4)):
            child=evolve(source,dict(source=op.source,target=op.target,theta=theta),model.m["n_qubits"])
            ids=sorted(child);weights=np.array([abs(child[x])**2 for x in ids]);weights/=weights.sum()
            candidates[index,j]=(ids,weights)
            qc=op.append(parent_circuit,theta)
            res=resources(measurement_equivalent_circuit(qc)[0],depth,depth)
            keys[index,j]=(res["cnot_depth"],res["cnot_count"],res.get("total_depth",res.get("total_unitary_depth")),index,j)
    def evaluate(trial,candidate,shots):
        ids,weights=candidates[candidate]
        seed=int.from_bytes(hashlib.sha256(str((case,depth,trial,candidate,shots)).encode()).digest()[:8],"big")
        rng=np.random.default_rng(seed)
        counts={x:int(n) for x,n in zip(ids,rng.multinomial(shots,weights)) if n}
        selected,_=select(model.m,counts,128)
        e=model.independent_energy(selected)
        if trial==0:
            assert abs(solver.solve(selected)["energy_Ha"]-e)<1e-9
        return e
    experiment=[]
    evaluated=0
    for trial in range(200):
        screen={c:evaluate(trial,c,64) for c in candidates}
        chosen={}
        for rule,indices in methods.items():
            pool=[c for c in candidates if c[0] in indices]
            best=min(screen[c] for c in pool)
            chosen[rule]=min((c for c in pool if screen[c]<=best+1e-8),key=keys.get)
        heldout={c:evaluate(trial,c,95872) for c in sorted(set(chosen.values()))}
        evaluated+=len(heldout)
        experiment.append(dict(trial=trial,selections=chosen,energies_Ha={rule:heldout[c] for rule,c in chosen.items()}))
    write(out/f"{case}-depth-{depth}.json",dict(rows=experiment,candidates=len(candidates)))
    contrast={}
    for rule in ["gradient","gradient_per_cost"]:
        diff=np.array([1000*(t["energies_Ha"]["actual_RAACS"]-t["energies_Ha"][rule]) for t in experiment])
        rng=np.random.default_rng(120907)
        interval=np.quantile(rng.choice(diff,(10000,len(diff))).mean(1),[.025,.975])
        contrast[rule]=dict(RAACS_minus_other_mHa=float(diff.mean()),conditional_paired_bootstrap95_mHa=interval.tolist(),
                            RAACS_lower=int(sum(diff < -1e-5)),other_lower=int(sum(diff>1e-5)))
    results.append(dict(case=case,depth=depth,model_shots=200*len(candidates)*64+95872*evaluated,
                        unique_screen_histograms=200*len(candidates),unique_heldout_histograms=evaluated,contrasts=contrast))
write(out/"result.json",dict(contexts=results,new_constructions=0,actual_QPU_shots=0))
print(json.dumps(results))
