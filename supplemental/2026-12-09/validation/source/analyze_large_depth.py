"""Replay construction observations and summarize capped large-system trials."""
import os
for n in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[n]="1"
import hashlib,json,sqlite3,sys
from io import BytesIO
import numpy as np
from large_depth_trial import DIR,PHYSICAL,CASES,CONDITIONS,SEEDS,write,evolve,balanced_counts,common_strings,interleaved_to_blocked,digest
from audit_score_v2 import journal_digest
def verify(folder):
    r=json.loads((folder/"result.json").read_text());cfg=r["config"]
    meta=json.loads((PHYSICAL/cfg["case"]/"problem.json").read_text());paid=final_paid=draws=0;members=[]
    assert meta["problem_id"]==r["problem_id"]
    data=folder/"construction"
    with sqlite3.connect(f"file:{data}/draws.sqlite?mode=ro",uri=True) as db,sqlite3.connect(f"file:{data}/ledger.sqlite?mode=ro",uri=True) as ledger:
        for eid,raw,payload in db.execute("SELECT id,request,counts FROM draws ORDER BY rowid"):
            q=json.loads(raw);seed=int(journal_digest([r["run_id"],q["role"]])[:16],16)
            assert int(q["seed"])==seed and eid==journal_digest(q)
            entry=ledger.execute("SELECT actual,state,artifact_digest FROM draws WHERE event=? AND run=?",(eid,r["run_id"])).fetchone()
            assert entry==(q["shots"],"COMPLETED",hashlib.sha256(payload).hexdigest())
            state={meta["hf_id"]:1.+0j}
            for a in q["actions"]:state=evolve(state,a,meta["n_qubits"])
            ids=sorted(state);prob=np.array([abs(state[x])**2 for x in ids])
            expected=np.random.default_rng(seed).multinomial(q["shots"],prob/prob.sum())
            with np.load(BytesIO(payload),allow_pickle=False) as z:counts=dict(zip(map(int,z["ids"]),map(int,z["counts"])))
            assert counts=={x:int(n) for x,n in zip(ids,expected) if n}
            paid+=q["shots"];draws+=1
            if q["role"][0]=="independent-final":
                member=r["members"][len(members)]
                assert member["observed"]=={str(x):n for x,n in counts.items()} and member["actions"]==q["actions"]
                final_paid+=q["shots"];members.append(counts)
    assert paid==100000 and final_paid>=50000 and paid-final_paid==r["pilot_model_shots"]
    hist,_=balanced_counts(members,int(digest([r["run_id"],"final-balance"])[:16],16))
    strings,_=common_strings([interleaved_to_blocked(x,meta["norb"]) for x in hist],list(hist.values()),meta["norb"],(meta["nalpha"],meta["nbeta"]),32)
    assert strings.tolist()==r["final"]["strings"]
    assert r["final"]["max_PySCF_H_action_discrepancy_Ha"]<1e-8 and r["final"]["full_S2_action_norm"]<1e-8
    return dict(**cfg,depth=r["completed_depth"],stop=r["construction_stop_reason"],actions=[len(m["actions"]) for m in r["members"]],
        support_strings=r["available_spin_strings"],actual_dimension=r["final"]["actual_D"],energy_Ha=r["final"]["singlet_energy_Ha"],
        exact_frequency_energy_Ha=r["exact_probability"]["singlet_energy_Ha"],draws=draws,actual_CPU_seconds=r["construction_CPU_seconds"])
def main(pilot):
    if not pilot:assert json.loads((DIR/"terminal.json").read_text())["completed"]==30
    rows=[];groups=[]
    for case in CASES:
        for length,cpu in CONDITIONS:
            condition=[]
            for seed in SEEDS:
                folder=DIR/"runs"/case/f"L{length}-T{cpu}"/str(seed)
                if pilot and not (folder/"result.json").exists():continue
                row=verify(folder);rows.append(row);condition.append(row)
                if pilot:print(row,flush=True);return
            assert len(condition)==5
            groups.append(dict(case=case,max_depth=length,CPU_cap=cpu,
                mean_energy_Ha=float(np.mean([r["energy_Ha"] for r in condition])),
                energies_Ha=[r["energy_Ha"] for r in condition],stops=[r["stop"] for r in condition],
                depths=[r["depth"] for r in condition],mean_support_strings=float(np.mean([r["support_strings"] for r in condition]))))
    write(DIR/"analysis.json",dict(groups=groups,rows=rows,verified_shots=len(rows)*100000,actual_QPU_shots=0))
if __name__=="__main__":main("--pilot" in sys.argv)
