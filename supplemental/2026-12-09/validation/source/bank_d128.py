"""Allocate one shared candidate and sampling budget across jointly or independently built circuits."""
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
import hashlib,itertools,json,sys,subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from qualification import OUTPUT,write,physical,digest
from score_search_v2 import BASE as SCORE,CASES,Engine,Journal
from audit_score_v2 import Independent
from classical_controls import strip
from spin_budget import Cache
from raacsnext.sampler import balanced_counts
from paperstudy.sparse_raacs import evolve
DIR=OUTPUT/"bank-d128-v1"
def run_one(case,seed,K,mode):
    config=dict(case=case,seed=seed,K=K,mode=mode,scope="full",criterion="full",candidate_cap=64,D=128,shots=100000,total_CPU_cap=300)
    folder=DIR/"runs"/case/f"{mode}-{K}"/str(seed)
    if (folder/"result.json").exists():
        assert json.loads((folder/"result.json").read_text())["config"]==config
        return
    folder.mkdir(exist_ok=True,parents=True)
    with (folder/"started.json").open("x") as f:json.dump(config,f)
    meta,h,g=physical(case);groups=1 if mode=="joint" else K
    finals=[];child_results=[];ci=Cache(meta,h,g);independent=Independent(case)
    for idx in range(groups):
        data=folder/f"child-{idx}";identity=digest(["bank-d128-v1",config,idx,meta["problem_id"]]);shots=100000//groups
        journal=Journal(meta,data,identity,shots,ledger_path=data/"ledger.sqlite")
        try:
            engine=Engine(meta,h,g,journal,data,shots,300/groups,K=K if mode=="joint" else 1,
                         candidate_cap=64//groups,criterion="full",scope="full")
            result=engine.run();members=result.pop("final_members")
            assert result["pilot_model_shots"]+sum(row["shots"] for row in members)==shots
            result.update(run_id=identity,costs=journal.cost());child_results.append(result)
        finally:
            journal.close()
        for row in members:
            m=row["member"]
            state={meta["hf_id"]:1.+0j}
            for a in m["actions"]:state=evolve(state,a,meta["n_qubits"])
            prob={int(x):float(abs(c)**2) for x,c in state.items()}
            assert abs(sum(prob.values())-1)<1e-10
            finals.append(dict(id=m["id"],child=idx,actions=m["actions"],observed=m["observed"],
                        final_shots=row["shots"],probabilities=prob,resources=m["metadata"]["sampling_resources"]))
    counted=[m["observed"] for m in finals]
    def readout(keep,tag):
        counts,balance=balanced_counts([counted[i] for i in keep],int(digest([config,tag,"balance"])[:16],16))
        sol,_=ci.evaluate(counts,128);err=abs(sol["energy_Ha"]-independent.independent_energy(sol["ids"]))
        assert err<1e-8
        return dict(**strip(sol),balance=balance)
    primary=readout(list(range(len(finals))),"primary")
    removal=[]
    if len(finals)>1:
        for remove in range(len(finals)):
            partial=readout([i for i in range(len(finals)) if i!=remove],f"omit-{remove}")
            removal.append(1000*(partial["energy_Ha"]-primary["energy_Ha"]))
    support=[{x for x,p in member["probabilities"].items() if p>1e-24} for member in finals]
    overlaps=[len(support[i]&support[j])/len(support[i]|support[j]) for i,j in itertools.combinations(range(len(finals)),2)]
    write(folder/"result.json",dict(config=config,children=child_results,final_members=finals,primary=primary,
          actual_members=len(finals),distinct_members=len({m["id"] for m in finals}),final_union_support=len(set.union(*support)),
          pairwise_Jaccard=overlaps,leave_one_out_energy_change_mHa=removal,actual_QPU_shots=0,model_shots=100000))
def controller():
    DIR.mkdir(exist_ok=True)
    p=dict(cases=CASES,modes=["joint","independent"],K=[2,4],seed_labels=list(range(120900,120920)),new_constructions=160,
        common_K1_trials=40,baseline="score-search-v2 full scope full score 20 seeds for each of two cases",
        limits=dict(total_candidate_evaluations=64,total_model_shots=100000,total_CPU_seconds=300,max_QE=8,D_score=128,D_search=128,D_final=128),
        estimands="Primary 4 contrasts joint minus independent at each K and molecule. K versus K1 secondary. Both modes pay all attempts. Split candidate, shot and CPU caps evenly across independent constructions.",
        primary="finite-shot independently measured final singlet energy; unpaired bootstrap interval per contrast; Holm on four studentized two-sample permutation tests",
        secondary="actual bank size and unique members, number of candidate evaluations, gate applications, union and pairwise overlap. Leave-one-out also changes readout size; diagnostic only.",
        scope="K4 at 64 candidate evaluations may explore fewer circuit layers. Shared cap comparison. Not a claim at all budgets.")
    path=DIR/"protocol.json"
    if path.exists():assert json.loads(path.read_text())==json.loads(json.dumps(p))
    else:write(path,p)
    def launch(job):
        seed,case,mode,k=job
        with (DIR/f"{case}-{mode}-{k}-{seed}.log").open("a") as f:
            subprocess.run(["rtk","proxy",sys.executable,__file__,case,str(seed),str(k),mode],stdout=f,stderr=f,check=True)
    jobs=itertools.product(range(120900,120920),CASES,["joint","independent"],[2,4])
    with ThreadPoolExecutor(max_workers=2) as pool:
        for k,_ in enumerate(pool.map(launch,jobs),1):write(DIR/"progress.json",dict(completed_in_launch_order=k))
    assert len(list(DIR.glob("runs/*/*/*/result.json")))==160
    write(DIR/"terminal.json",dict(completed=160))
if __name__=="__main__":
    if len(sys.argv)==1:controller()
    else:run_one(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4])
