"""Retain every within-spin occupation correlation and remove only cross-spin correlations."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
from collections import Counter
from pathlib import Path
import json
import numpy as np
from joint_marginal_replication import (BASE as PREVIOUS, SOURCE, SEEDS, CASES, ANGLES,
        OUTPUT, Independent, Solver, select, evolve, sha, load_trajectory, write)


def trial(case, seed, model, solver):
    previous = json.loads((PREVIOUS/'runs'/case/f'{seed}.json').read_text())
    records = load_trajectory(SOURCE/'runs/full/full'/case/str(seed))['records']
    n = model.m['n_qubits']
    amask = sum(1<<(n-1-q) for q in range(0,n,2))
    bmask = ((1<<n)-1)^amask
    rows=[]
    for rec, baseline in zip(records,previous['rows'],strict=True):
        parent, = rec['parents']
        counts = {int(x):v for x,v in parent['observed'].items()}
        A,B = Counter(),Counter()
        for x,v in counts.items():
            A[x&amask] += v
            B[x&bmask] += v
        total=sum(counts.values())
        # Integer counts over every independent pair of complete sampled spin strings.
        null={a|b:u*v for a,u in A.items() for b,v in B.items()}
        assert sum(null.values())==total**2
        assert all(sum(v for x,v in null.items() if (x&amask)==a)==total*u for a,u in A.items())
        assert all(sum(v for x,v in null.items() if (x&bmask)==b)==total*u for b,u in B.items())
        ranking=[]
        for i, d in enumerate(parent['details']):
            if not d['eligible']:
                continue
            op=model.ops[i]
            src=sum(1<<(n-1-j) for j in op.source)
            dst=sum(1<<(n-1-j) for j in op.target)
            def active(x):
                return (x&src==src and not x&dst) or (x&dst==dst and not x&src)
            gamma=sum(v for x,v in null.items() if active(x))/total**2
            observed=sum(v for x,v in counts.items() if active(x))/total
            assert abs(observed-d['gamma'])<1e-14
            if (src|dst)&amask==0 or (src|dst)&bmask==0:
                assert abs(observed-gamma)<1e-14
            ranking.append((rec['operators'][i]['residual_priority']*gamma/d['cost'],i))
        chosen=[i for _,i in sorted(ranking,key=lambda p:(-p[0],p[1]))[:2]]
        state={model.m['hf_id']:1.+0j}
        for action in parent['actions']:
            state=evolve(state,action,n)
        energies=[]
        for i in chosen:
            op=model.ops[i]
            for angle in ANGLES:
                child=evolve(state,dict(source=op.source,target=op.target,theta=angle),n)
                probs={x:abs(a)**2 for x,a in child.items()}
                norm=sum(probs.values())
                ids,_=select(model.m,{x:p/norm for x,p in probs.items()},128,exact=True)
                E=model.independent_energy(ids)
                energies.append(E)
                if E==min(energies):
                    best_ids=ids
        assert abs(min(energies)-solver.solve(best_ids)['energy_Ha'])<1e-9
        rows.append(dict(depth=rec['call'], spin_product=chosen,joint=baseline['selected']['joint'],
             energy_Ha=min(energies),spin_product_minus_joint_mHa=1000*(min(energies)-baseline['energy']['joint']),
             original_support=len(counts), recombined_support=len(null)))
    return rows


def main():
    out=OUTPUT/'joint-spin-blocks-v1'
    write(out/'protocol.json',dict(source='same 38 trajectory, 304 fixed-parent contexts',
          comparison='Product of empirical full alpha-string and full beta-string distributions; preserves all within-spin correlations and both particle numbers exactly. Cross-spin correlations removed only in score, strictly positive empirical joint eligibility retained.',
          trials='19 trajectories per molecule; bootstrap over whole trajectories; Bonferroni family of two means, exploratory mechanism comparison',
          evaluated='Each rule retains two operators and four angles; independent Hamiltonian and spin-pure energy check; exact child sampling at D128',
          source_sha256=sha(Path(__file__))))
    rng=np.random.default_rng(121303)
    summary=[]
    for case in CASES:
        model=Independent(case)
        solver=Solver(model.m,model.h,model.g)
        grouped=[]
        for seed in SEEDS:
            rows=trial(case,seed,model,solver)
            write(out/'runs'/case/f'{seed}.json',dict(rows=rows,seed=seed,case=case))
            grouped.append(rows)
        diff=np.array([[r['spin_product_minus_joint_mHa'] for r in rows] for rows in grouped])
        y=diff.mean(axis=1)
        summary.append(dict(case=case,mean_mHa=diff.mean(),changed=sum(set(r['spin_product'])!=set(r['joint']) for rows in grouped for r in rows),
               simultaneous95_mHa=np.quantile(rng.choice(y,(50000,len(y))).mean(axis=1),[.0125,.9875]),
               mean_by_depth_mHa=diff.mean(axis=0),positive=int((diff>1e-5).sum()),negative=int((diff< -1e-5).sum())))
    write(out/'result.json',dict(summary=summary,physical_shots=0,new_constructions=0))
if __name__=='__main__':
    main()
