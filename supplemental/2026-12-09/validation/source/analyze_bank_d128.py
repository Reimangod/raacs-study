"""Replay each child's paid draws and audit the balanced final statistics."""
import hashlib,json,sqlite3,itertools,sys
from io import BytesIO
import numpy as np
from bank_d128 import DIR,CASES,SCORE,Independent,evolve,balanced_counts,digest,write
from audit_score_v2 import journal_digest
from spin_budget import select
from report_score_v2 import contrast

def verify(folder,model):
    r=json.loads((folder/"result.json").read_text());cfg=r["config"];members=[];shots=0;applications=0;draws=0
    for idx,child in enumerate(r["children"]):
        paid=candidates=0;seen={}
        data=folder/f"child-{idx}"
        with sqlite3.connect(f"file:{data}/draws.sqlite?mode=ro",uri=True) as db, sqlite3.connect(f"file:{data}/ledger.sqlite?mode=ro",uri=True) as ledger:
            for eid,request,payload,metadata in db.execute("SELECT id,request,counts,metadata FROM draws ORDER BY rowid"):
                q=json.loads(request); md=json.loads(metadata)
                assert eid==journal_digest(q) and q["seed"]==str(int(journal_digest([child["run_id"],q["role"]])[:16],16))
                entry=ledger.execute("SELECT actual,state,artifact_digest FROM draws WHERE event=? AND run=?",(eid,child["run_id"])).fetchone()
                assert entry==(q["shots"],"COMPLETED",hashlib.sha256(payload).hexdigest())
                state={model.m["hf_id"]:1.+0j}
                for action in q["actions"]:state=evolve(state,action,model.m["n_qubits"])
                ids=sorted(state);p=np.array([abs(state[x])**2 for x in ids])
                draw=np.random.default_rng(int(q["seed"])).multinomial(q["shots"],p/p.sum())
                expected={x:int(v) for x,v in zip(ids,draw) if v}
                with np.load(BytesIO(payload),allow_pickle=False) as z: observed=dict(zip(map(int,z["ids"]),map(int,z["counts"])))
                assert expected==observed
                paid+=q["shots"];applications+=q["shots"]*md["sampling_resources"]["cnot_count"];draws+=1
                if q["role"][0]=="independent-final":
                    seen[q["circuit_id"]]=observed
                if q["role"][0]=="beam-screen":candidates+=1
        for member in r["final_members"]:
            if member["child"]==idx:
                counts=seen.pop(member["id"]);assert counts=={int(x):v for x,v in member["observed"].items()}
                members.append(counts)
        assert not seen and paid==100000//len(r["children"]) and candidates==child["candidate_draws"]<=64//len(r["children"])
        shots+=paid
    counts,_=balanced_counts(members,int(digest([cfg,"primary","balance"])[:16],16))
    ids,_=select(model.m,counts,128)
    assert ids==r["primary"]["ids"] and shots==100000 and applications==sum(c["costs"]["all_model_CNOT_applications"] for c in r["children"])
    energy=model.independent_energy(ids)
    assert abs(energy-r["primary"]["energy_Ha"])<1e-8
    return dict(case=cfg["case"],mode=cfg["mode"],K=cfg["K"],seed=cfg["seed"],energy_Ha=energy,draws=draws,CNOT_applications=applications,
                actual_members=len(members),support=r["final_union_support"],overlap=r["pairwise_Jaccard"])
def main(pilot=False):
    if not pilot:
        assert json.loads((DIR/"terminal.json").read_text())["completed"]==160
        assert json.loads((SCORE/"main-audit.json").read_text())["trials"]==560
    rows=[];comparisons=[];secondary=[]
    rng=np.random.default_rng(12103177)
    for case in CASES:
        model=Independent(case)
        for file in sorted((DIR/"runs"/case).glob("*/*/result.json")):
            rows.append(verify(file.parent,model))
            if pilot:print("Confirmed",rows[-1],flush=True);return
        base=[json.loads((SCORE/"runs/full/full"/case/str(s)/"result.json").read_text())["primary"]["energy_Ha"] for s in range(120900,120920)]
        for K in (2,4):
            vals={mode:np.array([r["energy_Ha"] for r in rows if r["case"]==case and r["K"]==K and r["mode"]==mode])*1000 for mode in ["joint","independent"]}
            assert all(len(a)==20 for a in vals.values())
            comparisons.append(dict(case=case,K=K,**contrast(vals["joint"],vals["independent"],rng)))
            for mode,y in vals.items():
                secondary.append(dict(case=case,K=K,mode=mode,mean_minus_K1_mHa=float(y.mean()-1000*np.mean(base))))
    running=0.
    for j,r in enumerate(sorted(comparisons,key=lambda r:r["permutation_p"])):
        running=max(running,min(1.,(4-j)*r["permutation_p"]));r["Holm_p"]=running
    assert len(rows)==160
    write(DIR/"analysis.json",dict(verified=160,reused_K1=40,rows=rows,primary_joint_minus_independent=comparisons,secondary=secondary))
if __name__=="__main__":main("--pilot" in sys.argv)
