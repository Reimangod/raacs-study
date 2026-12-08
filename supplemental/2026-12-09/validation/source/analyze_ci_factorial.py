"""Verify the cap used at each decision before estimating factorial contrasts."""
import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="1"

from collections import defaultdict
from io import BytesIO
import json
import sqlite3
import sys
from itertools import product
import numpy as np
from audit_score_v2 import Independent,load_trajectory,journal_digest
from ci_factorial import BASE,SCORE_BASE,SCORE_RULES,CASES,CAP_PAIRS,SEEDS
from qualification import write
from spin_budget import select
from paperstudy.sparse_raacs import evolve

def verify(folder,model):
    result=json.loads((folder/"result.json").read_text())
    config=result["config"]
    trail=load_trajectory(folder)["records"]
    archive=defaultdict(int)
    depth_values=defaultdict(list)
    before={}
    paid=0
    final_counts=None
    meta=model.m
    with sqlite3.connect(f"file:{folder}/construction/draws.sqlite?mode=ro",uri=True) as db:
        for eid,req,payload in db.execute("SELECT id,request,counts FROM draws ORDER BY rowid"):
            q=json.loads(req)
            assert journal_digest(q)==eid
            assert str(int(journal_digest([result["run_id"],q["role"]])[:16],16))==q["seed"]
            with np.load(BytesIO(payload),allow_pickle=False) as z:
                counts=dict(zip(map(int,z["ids"]),map(int,z["counts"])))
            state={meta["hf_id"]:1.+0j}
            for action in q["actions"]:
                state=evolve(state,action,meta["n_qubits"])
            ids=sorted(state)
            weights=np.array([abs(state[x])**2 for x in ids])
            sampled=np.random.default_rng(int(q["seed"])).multinomial(q["shots"],weights/weights.sum())
            assert counts=={k:int(v) for k,v in zip(ids,sampled) if v}
            paid+=sum(counts.values())
            if q["role"][0]=="independent-final":
                assert final_counts is None
                final_counts=counts
                continue
            if q["role"][0]=="beam-screen":
                depth=q["role"][1]
                if depth not in before:
                    before[depth]=select(meta,archive,config["score_cap"])[0]
                dets,_=select(meta,counts,config["search_cap"])
                depth_values[depth].append(model.independent_energy(dets))
            for x,n in counts.items():
                archive[x]+=n
    assert paid==100000 and final_counts=={int(x):n for x,n in result["final_counts"].items()}
    for record in trail:
        depth=record["call"]
        if depth not in before:
            assert result["completed_depth"]<depth
            continue
        assert before[depth]==record["CI_ids"]
        assert abs(model.independent_energy(before[depth])-record["CI_energy_Ha"])<1e-9
        stage=json.loads((folder/"construction/stages"/f"{depth}.json").read_text())
        if stage["completed"]:
            assert abs(min(depth_values[depth])-stage["frontier_energy_Ha"])<1.1e-8
    dets,_=select(meta,final_counts,128)
    assert dets==result["final"]["ids"]
    energy=model.independent_energy(dets)
    assert abs(energy-result["final"]["energy_Ha"])<1e-9
    return energy

def main(pilot):
    if not pilot:
        assert json.loads((BASE/"terminal.json").read_text())["completed"]==240
        audit=json.loads((SCORE_BASE/"main-audit.json").read_text())
        assert audit["status"]=="PASSED" and audit["trials"]==560
    cells=defaultdict(list)
    validated=0
    contrasts=[]
    rng=np.random.default_rng(2026120209)
    for case in CASES:
        model=Independent(case)
        for rule in SCORE_RULES:
            for score,search in CAP_PAIRS:
                for seed in SEEDS:
                    folder=BASE/"runs"/case/rule/f"{score}-{search}"/str(seed)
                    if pilot and not (folder/"result.json").exists():
                        continue
                    energy=verify(folder,model)
                    cells[case,rule,score,search].append(energy)
                    validated+=1
                    if pilot:
                        print("Verified complete trajectory",case,rule,score,search,seed,flush=True)
                        return
            if pilot:
                continue
            for seed in SEEDS:
                folder=SCORE_BASE/"runs/full"/rule/case/str(seed)
                result=json.loads((folder/"result.json").read_text())
                cells[case,rule,128,128].append(result["primary"]["energy_Ha"])
            means=[];boot=[]
            for score,search in ((64,64),(64,128),(128,64),(128,128)):
                y=np.array(cells[case,rule,score,search])*1000
                assert len(y)==20
                means.append(y.mean())
                boot.append(rng.choice(y,(20000,20)).mean(axis=1))
            for name,weights in {"D_score":[-.5,-.5,.5,.5],"D_search":[-.5,.5,-.5,.5],"interaction":[1,-1,-1,1]}.items():
                estimate=float(np.dot(weights,means))
                draws=np.array(weights)@np.array(boot)
                ci=np.quantile(draws,[.025,.975])
                family=np.quantile(draws,[.025/12,1-.025/12])
                contrasts.append(dict(case=case,criterion=rule,effect=name,estimate_mHa=estimate,
                    unadjusted95_mHa=ci.tolist(),Bonferroni95_mHa=family.tolist()))
    if not pilot:
        assert validated==240 and len(contrasts)==12
        write(BASE/"analysis.json",dict(verified_new=validated,verified_reused=80,model_shots_new=24000000,contrasts=contrasts))
if __name__=="__main__":
    main("--pilot" in sys.argv)
