"""Does the joint excitation probability affect circuit selection beyond one-orbital marginals?"""
import json,lzma,math
from collections import defaultdict
from qualification import OUTPUT,write
from audit_score_v2 import load_trajectory
from score_search_v2 import BASE,CASES
DIR=OUTPUT/"joint-marginal-v1"
DIR.mkdir(exist_ok=True)
write(DIR/"protocol.json",dict(cases=CASES,seed=120900,scope="full",criterion="full",all_depths=True,
    design="Replace the empirical joint activation probability by a bidirectional product of the empirical single-orbital marginals; hold W,C,eligibility,tie policy and parent fixed. This diagnostic transfers one idea, not Weaving et al.'s full determinant proposal algorithm."))
energies=defaultdict(dict)
with lzma.open(OUTPUT/"fixed-parent-exhaustive-v1/candidates.jsonl.xz","rt") as f:
    for line in f:
        case,depth,i,_,_,_,values=json.loads(line)
        energies[case,depth][i]=min(values)
rows=[]
for case in CASES:
    for rec in load_trajectory(BASE/"runs/full/full"/case/"120900")["records"]:
        depth=rec["call"];parent,=rec["parents"];counts={int(x):n for x,n in parent["observed"].items()};count=sum(counts.values())
        n=12;occ=[sum(v for x,v in counts.items() if x>>(n-1-i)&1)/count for i in range(n)]
        scores={};joint_scores={};mismatches=0;falsepos=0;maxgap=0.
        for i,d in enumerate(parent["details"]):
            op=d["operator"];a=op["source"];b=op["target"]
            def prob(from_,to):
                return math.prod(occ[q] for q in from_)*math.prod(1-occ[q] for q in to)
            product_prob=prob(a,b)+prob(b,a)
            observed_joint=sum(v for x,v in counts.items()
                if (all(x>>(n-1-q)&1 for q in a) and all(not(x>>(n-1-q)&1) for q in b))
                or (all(x>>(n-1-q)&1 for q in b) and all(not(x>>(n-1-q)&1) for q in a)))/count
            assert abs(observed_joint-d["gamma"])<1e-14
            delta=abs(product_prob-observed_joint);mismatches+=delta>1e-12
            maxgap=max(maxgap,delta);falsepos+=observed_joint==0 and product_prob>1e-12
            if d["eligible"]:
                w=rec["operators"][i]["residual_priority"]
                scores[i]=w*product_prob/d["cost"];joint_scores[i]=d["score"]
        # The original list is exhaustive and in native lexicographic operator order.
        top=lambda values:sorted(values,key=lambda index:(-values[index],index))[:2]
        native=top(joint_scores);changed=top(scores)
        selected={(tuple(op['source']),tuple(op['target'])) for op in parent["selected"]}
        assert {(tuple(parent['details'][i]['operator']['source']),tuple(parent['details'][i]['operator']['target'])) for i in native}==selected
        energy=energies[case,depth]
        gap=1000*(min(energy[i] for i in changed)-min(energy[i] for i in native))
        rows.append(dict(case=case,depth=depth,n_operators=570,nonidentical=mismatches,max_probability_difference=maxgap,
            zero_joint_positive_product=falsepos,actual=native,product=changed,changed=set(native)!=set(changed),product_minus_joint_mHa=gap))
write(DIR/"result.json",dict(rows=rows,new_candidate_evaluations=0,new_shots=0,source_trajectories=2))
print([(r["case"],r["depth"],r["product_minus_joint_mHa"]) for r in rows if r["changed"]])
