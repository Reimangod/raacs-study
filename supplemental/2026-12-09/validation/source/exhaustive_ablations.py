"""Match all deterministic score ablations to the same exhaustive candidate energies."""
import json,lzma
from collections import defaultdict
import numpy as np
from qualification import OUTPUT,write
from score_search_v2 import BASE,CASES
from audit_score_v2 import Independent,load_trajectory

directory=OUTPUT/"fixed-parent-exhaustive-v1"
reference=json.loads((directory/"result.json").read_text())["stages"]
energies=defaultdict(dict)
with lzma.open(directory/"candidates.jsonl.xz","rt") as f:
    for line in f:
        case,depth,index,src,dst,allowed,values=json.loads(line)
        energies[case,depth][index]=min(values)
rows=[]
for case in CASES:
    model=Independent(case)
    for record in load_trajectory(BASE/"runs/full/full"/case/"120900")["records"]:
        depth=record["call"];context=next(s for s in reference if s["case"]==case and s["depth"]==depth)
        parent,=record["parents"]; scores=defaultdict(dict)
        _,hc,en,ref=model.scores(record,"full")
        for i,detail in enumerate(parent["details"]):
            if not detail["eligible"]:
                continue
            op=model.ops[i]; gamma=detail["gamma"];cost=detail["cost"]
            assert record["operators"][i]["operator"]==detail["operator"]
            w=record["operators"][i]["residual_priority"]
            act=op.action(ref)
            gradient=abs(2*sum(np.conj(hc[model.index[x]])*a for x,a in act.items()).real)
            for rule,value in dict(W_gamma_C=w*gamma/cost,W_C=w/cost,W_gamma=w*gamma,W=w,
                        gradient=gradient,gradient_C=gradient/cost,
                        QRE_like=sum(abs(a)*en[model.index[x]] for x,a in act.items() if x not in ref)).items():
                scores[rule][i]=float(value)
        choices={rule:sorted(s,key=lambda i:(-s[i],model.ops[i]))[:2] for rule,s in scores.items()}
        assert set(choices["W_gamma_C"])==set(context["top2"]["actual_RAACS"])
        loss={rule:1000*(min(energies[case,depth][i] for i in chosen)-context["eligible_best_Ha"])
              for rule,chosen in choices.items()}
        assert abs(loss["gradient"]-context["loss_mHa"]["gradient"])<1e-8
        equiv={}
        for rule,chosen in choices.items():
            s=scores[rule];cut=s[chosen[1]];tol=1e-12*max(1,abs(cut))
            mandatory=[i for i in s if s[i]>cut+tol]
            boundary=[i for i in s if abs(s[i]-cut)<=tol]
            assert len(mandatory)<2
            mandatory_min=min([energies[case,depth][i] for i in mandatory],default=float('inf'))
            ranked=sorted(energies[case,depth][i] for i in boundary)
            best=min(mandatory_min,ranked[0])
            worst=min(mandatory_min,ranked[-(2-len(mandatory))])
            equiv[rule]=[1000*(e-context["eligible_best_Ha"]) for e in (best,worst)]
        rows.append(dict(case=case,depth=depth,top2=choices,loss_mHa=loss,near_tie_loss_range_mHa=equiv))
write(directory/"ablations.json",dict(rows=rows,post_hoc=True,new_model_shots=0,new_candidate_evaluations=0,
            near_tie_score_tolerance="1e-12 * max(1, abs(cutoff score)) within each method"))
print(json.dumps([r for r in rows if (r["case"],r["depth"]) in [("H6_R2.2",8),("BeH2_R2.5",2)]]))
