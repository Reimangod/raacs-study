"""Cross the two search-space caps, with a fixed independent D128 final evaluation."""
import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="1"

from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

from score_search_v2 import Engine, CASES, BASE as SCORE_BASE
from qualification import OUTPUT, physical, write, digest
from frontierloop.journal import Journal
from classical_controls import strip
from audit_score_v2 import Independent, load_trajectory

BASE=OUTPUT/"ci-factorial-v1"
SCORE_RULES=("full","CIgradient")
CAP_PAIRS=((64,64),(64,128),(128,64))
SEEDS=range(120900,120920)

class FactorialEngine(Engine):
    def __init__(self,*args,score_cap,search_cap,**kwargs):
        self.score_cap=score_cap
        self.search_cap=search_cap
        super().__init__(*args,**kwargs)

    def evaluation(self,counts,cap):
        before=len(self.bundle_cache.cache)
        solution,info=self.bundle_cache.evaluate(counts,cap)
        if len(self.bundle_cache.cache)>before:
            self.ci_calls+=1
        else:
            self.ci_cache_hits+=1
        return solution,info

    def raw_ci(self,member):
        solution,info=self.evaluation(member["observed"],self.score_cap)
        return dict(selected_ids=solution["ids"],coefficients=solution["coefficients"],
                    energy_Ha=solution["energy_Ha"],actual_dimension=solution["actual_d"],
                    singlet_dimension=solution["singlet_dimension"],D_cap=self.score_cap,
                    spin_complete=True,full_S2_vector_norm=solution["full_S2_vector_norm"],selection=info)

    def energy(self,bank_members,r=8):
        # K=1; balanced_counts keeps every observation of the only member.
        self.boundary()
        single,=bank_members
        solution,_=self.evaluation(single["observed"],self.search_cap)
        return solution["energy_Ha"]

def run_trial(case,criterion,score_cap,search_cap,seed):
    folder=BASE/"runs"/case/criterion/f"{score_cap}-{search_cap}"/str(seed)
    folder.mkdir(parents=True,exist_ok=True)
    config=dict(case=case,criterion=criterion,score_cap=score_cap,search_cap=search_cap,final_cap=128,
                seed=seed,scope="full",K=1,shots=100000,candidate_cap=64,CPU_cap=300)
    if (folder/"result.json").exists():
        assert json.loads((folder/"result.json").read_text())["config"]==config
        return
    with (folder/"started.json").open("x") as f:
        json.dump(config,f)
    meta,h,g=physical(case)
    run_id=digest(["ci-factorial-v1",config,meta["problem_id"]])
    data=folder/"construction"
    journal=Journal(meta,data,run_id,100000,ledger_path=data/"ledger.sqlite")
    try:
        engine=FactorialEngine(meta,h,g,journal,data,100000,300,K=1,candidate_cap=64,criterion=criterion,
                               scope="full",score_cap=score_cap,search_cap=search_cap)
        result=engine.run()
        final,=result.pop("final_members")
        result["costs"]=journal.cost()
    finally:
        journal.close()
    counts=final["member"]["observed"]
    assert final["shots"]==sum(counts.values())==100000-result["pilot_model_shots"] and final["shots"]>=50000
    solution,info=engine.bundle_cache.evaluate(counts,128)
    records=load_trajectory(folder)["records"]
    assert all(len(rec["CI_ids"])<=score_cap for rec in records)
    independent=Independent(case)
    assert abs(solution["energy_Ha"]-independent.independent_energy(solution["ids"]))<1e-9
    write(folder/"result.json",dict(config=config,run_id=run_id,final=strip(solution),selection=info,
         final_counts=counts,final_actions=final["member"]["actions"],final_shots=final["shots"],
         new_model_shots=100000,actual_QPU_shots=0,**result))

def protocol():
    return dict(design="Two-way factorial for D_score and D_search, all D_final=128.",
        systems=list(CASES),criteria=list(SCORE_RULES),conditions=[[64,64],[64,128],[128,64],[128,128]],
        K=1,operator_scope="full",seed_labels=list(SEEDS),each_condition_independently_randomized=True,
        source_128_128=str(SCORE_BASE/"runs/full"),primary="finite independent final variational singlet energy, Ha",
        estimands="Within each case and rule: mean effect of increasing D_score, averaged over D_search; mean effect of increasing D_search, averaged over D_score; difference of differences.",
        inference="Each cell 20 independent constructions. Stratified independent bootstrap intervals (20,000 repetitions) for 12 contrasts, unadjusted and Bonferroni simultaneous 95%. Exploratory development molecules.",
        additional_constructions=240,reused_existing_128_128=80,max_candidate_evaluations=64,CPU_seconds_cap=300,
        total_model_shots_per_trial=100000,final_shots_minimum=50000,workers=2)

def launch():
    BASE.mkdir(exist_ok=True)
    document=BASE/"protocol.json"
    if document.exists():
        assert json.loads(document.read_text())==protocol()
    else:
        write(document,protocol())
    jobs=[(case,rule,ds,de,seed) for seed,case,rule,(ds,de) in product(SEEDS,CASES,SCORE_RULES,CAP_PAIRS)]
    def run(job):
        case,rule,ds,de,seed=job
        log=BASE/f"{case}-{rule}-{ds}-{de}-{seed}.log"
        with log.open("a") as f:
            subprocess.run(["rtk","proxy",sys.executable,__file__,case,rule,str(ds),str(de),str(seed)],stdout=f,stderr=f,check=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        for completed,_ in enumerate(pool.map(run,jobs),1):
            write(BASE/"progress.json",dict(completed_in_launch_order=completed,planned=len(jobs)))
    assert len(list((BASE/"runs").glob("*/*/*/*/result.json")))==240
    write(BASE/"terminal.json",dict(completed=240,actual_QPU_shots=0,model_shots=24000000))

if __name__=="__main__":
    if len(sys.argv)==1:
        launch()
    else:
        case,rule,ds,de,seed=sys.argv[1:]
        run_trial(case,rule,int(ds),int(de),int(seed))
