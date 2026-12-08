"""Fresh B4 constructions for the stretched N2 and Fe2S2 resource interventions."""
import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="1"
import sys,itertools,json,hashlib,subprocess
from pathlib import Path
import numpy as np
from qualification import OUTPUT,write,digest
from run_experiment import SpinBeamEngine,Journal
from paperstudy.sparse_raacs import evolve
from paperstudy.ci import common_strings,interleaved_to_blocked
from raacsnext.sampler import balanced_counts
from large_fixed_bank_energy import PHYSICAL,solve_space
from classical_controls import Solver,populations
from large_depth_loop import run_depth
DIR=OUTPUT/"large-depth-v1"
CASES=("N2-32-R2p4-P2","FE2S2-40-P2")
CONDITIONS=((8,60),(8,300),(16,300));SEEDS=list(range(121020,121025))
def trial(case,seed,length,cap):
    config=dict(case=case,seed=seed,max_depth=length,CPU_cap=cap,shots=100000,K=4,R_final=32)
    folder=DIR/"runs"/case/f"L{length}-T{cap}"/str(seed)
    if (folder/"result.json").exists():
        assert json.loads((folder/"result.json").read_text())["config"]==config
        return
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/"started.json").open("x") as f:json.dump(config,f)
    physical=PHYSICAL/case;meta=json.loads((physical/"problem.json").read_text())
    with np.load(physical/"integrals.npz",allow_pickle=False) as z:h,g=z["h1"],z["eri"]
    for name,x in (("h1",h),("eri",g)):
        assert hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()==meta["physical_arrays_sha256"][name]
    rid=digest(["large-depth-v1",config,meta["problem_id"]])
    folder_data=folder/"construction"
    journal=Journal(meta,folder_data,rid,100000,ledger_path=folder_data/"ledger.sqlite")
    try:
        engine=SpinBeamEngine(meta,h,g,journal,folder_data,100000,cap)
        result=run_depth(engine,length);bank=result.pop("final_members");costs=journal.cost()
    finally:journal.close()
    assert result["pilot_model_shots"]+sum(r["shots"] for r in bank)==100000
    members=[];probs=[];freq={}
    for row in bank:
        m=row["member"];state={meta["hf_id"]:1.+0j}
        for action in m["actions"]:state=evolve(state,action,meta["n_qubits"])
        prob={x:abs(c)**2 for x,c in state.items() if abs(c)**2>1e-24};norm=sum(prob.values())
        assert abs(norm-1)<1e-10
        probs.append({x:p/norm for x,p in prob.items()})
        members.append(dict(actions=m["actions"],shots=row["shots"],observed=m["observed"],resources=m["metadata"]["sampling_resources"]))
        for x,p in probs[-1].items():
            for s in populations(x,meta["norb"]):freq[s]=freq.get(s,0.)+p/len(bank)
    counts,balance=balanced_counts([m["observed"] for m in members],int(digest([rid,"final-balance"])[:16],16))
    strings,_=common_strings([interleaved_to_blocked(x,meta["norb"]) for x in counts],list(counts.values()),meta["norb"],(meta["nalpha"],meta["nbeta"]),32)
    hf=(1<<meta["nalpha"])-1
    ideal=sorted([hf]+sorted((s for s in freq if s!=hf),key=lambda s:(-round(freq[s],14),s))[:31])
    solver=Solver(meta,h,g)
    readout=solve_space(solver,meta,h,g,strings.tolist())
    exact=readout if strings.tolist()==ideal else solve_space(solver,meta,h,g,ideal)
    write(folder/"result.json",dict(config=config,run_id=rid,problem_id=meta["problem_id"],actual_QPU_shots=0,
        costs=costs,model_shots=100000,available_spin_strings=len(set(freq)|{hf}),members=members,
        exact_probabilities_by_member=probs,final=readout,exact_probability=exact,balance=balance,**result))
def main():
    DIR.mkdir(exist_ok=True)
    write(DIR/"protocol.json",dict(cases=CASES,conditions=CONDITIONS,seeds=SEEDS,new_trials=30,
        primary="Independent final measurements, singlet variational energy at R<=32",controls="Native B4 screen R16, joint R64, 100000 total attempts, half reserved for final. L8/T60 vs L8/T300 and L8/T300 vs L16/T300. L is allowed maximum.",
        recorded="Completed depth, lengths of final retained members, termination reason, pilot spend, available spin strings, actual final dimension, same-budget ideal distribution.",
        inference="Independent randomized constructions, n=5 per cell; exploratory effects. All CPU-capped stops retained, report raw outcomes; no FCI supplied."))
    for seed,(length,cap),case in itertools.product(SEEDS,CONDITIONS,CASES):
        log=DIR/f"{case}-{length}-{cap}-{seed}.log"
        with log.open("a") as f:
            subprocess.run(["rtk","proxy",sys.executable,__file__,case,str(seed),str(length),str(cap)],stdout=f,stderr=f,check=True)
    write(DIR/"terminal.json",dict(completed=len(list((DIR/"runs").glob("*/*/*/result.json")))))
if __name__=="__main__":
    if len(sys.argv)==1:main()
    else:trial(sys.argv[1],*map(int,sys.argv[2:]))
