"""Check how often the score and search caps can actually affect a decision."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
from collections import Counter
from io import BytesIO
import json,sqlite3
from pathlib import Path
import numpy as np
from ci_factorial import BASE, SCORE_BASE, SCORE_RULES,CASES,SEEDS
from qualification import physical,write
from spin_budget import select
from audit_score_v2 import load_trajectory

def main():
    assert json.loads((BASE/'analysis.json').read_text())['verified_new']==240
    rows=[]
    for case in CASES:
        m,_,_=physical(case)
        for rule in SCORE_RULES:
            for s,t in ((64,64),(64,128),(128,64),(128,128)):
                for seed in SEEDS:
                    path=(SCORE_BASE/'runs/full'/rule/case/str(seed)) if s==t==128 else (BASE/'runs'/case/rule/f'{s}-{t}'/str(seed))
                    archive=Counter();diff_a=[];diff_c=Counter();total_c=Counter();done=set()
                    trail=load_trajectory(path)['records']
                    with sqlite3.connect(f'file:{path}/construction/draws.sqlite?mode=ro',uri=True) as db:
                        for req,payload in db.execute('SELECT request,counts FROM draws ORDER BY rowid'):
                            q=json.loads(req)
                            with np.load(BytesIO(payload)) as z:counts=dict(zip(map(int,z['ids']),map(int,z['counts'])))
                            role=q['role'][0]
                            if role=='independent-final':continue
                            if role=='beam-screen':
                                step=q['role'][1]
                                if step not in done:
                                    a,b=[select(m,archive,cap)[0] for cap in (64,128)]
                                    assert trail[step-1]['CI_ids']==(a if s==64 else b)
                                    if a!=b:diff_a.append(step)
                                    done.add(step)
                                a,b=[select(m,counts,cap)[0] for cap in (64,128)]
                                total_c[step]+=1;diff_c[step]+=int(a!=b)
                            archive.update(counts)
                    rows.append(dict(case=case,rule=rule,score_cap=s,search_cap=t,seed=seed,
                              score_space_changed_depths=diff_a,candidate_spaces_changed_by_depth=diff_c,considered_by_depth=total_c))
    groups=[]
    for case in CASES:
        for rule in SCORE_RULES:
            subset=[r for r in rows if r['case']==case and r['rule']==rule]
            groups.append(dict(case=case,rule=rule,trajectories=len(subset),
                 score_cap_distinguishable_trajectories=sum(bool(r['score_space_changed_depths']) for r in subset),
                 score_cap_distinguishable_contexts=sum(len(r['score_space_changed_depths']) for r in subset),
                 candidate_cap_distinguishable_draws=sum(sum(r['candidate_spaces_changed_by_depth'].values()) for r in subset),
                 candidate_draws=sum(sum(r['considered_by_depth'].values()) for r in subset),
                 score_decisions=sum(len(r['considered_by_depth']) for r in subset)))
    write(BASE/'cap-binding.json',dict(rows=rows,groups=groups))
    print(groups,flush=True)
if __name__=='__main__':main()
