"""Test joint activations against a maximum-entropy fixed-Nalpha,Nbeta null."""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path
import numpy as np
from scipy.special import softmax
from scipy.optimize import least_squares
from joint_marginal_replication import (BASE as PREVIOUS, SOURCE, SEEDS, CASES, ANGLES, Independent,
        Solver, select, evolve, sha, load_trajectory, OUTPUT, write)

BASE = OUTPUT/'joint-number-conditioned-v1'


def fixed_spin(occupation, electrons):
    """The maximum entropy distribution on fixed particle number with these means."""
    n = len(occupation)
    fixed = np.flatnonzero(occupation==1.)
    free = np.flatnonzero((occupation>0.) & (occupation<1.))
    left = electrons-len(fixed)
    configurations = list(combinations(range(len(free)),left))
    X = np.zeros((len(configurations), len(free)))
    for i,ones in enumerate(configurations):
        X[i,list(ones)] = 1.
    if len(free) > 1:
        A = X[:,:-1]
        target = occupation[free[:-1]]
        def moments(t):
            p = softmax(A@t)
            return p@A-target
        def jacobian(t):
            p = softmax(A@t)
            centered = A-p@A
            return centered.T@(centered*p[:,None])
        fit = least_squares(moments, np.zeros(A.shape[1]), jac=jacobian,
                            ftol=1e-15, xtol=1e-15, gtol=1e-15, max_nfev=1000)
        param = np.r_[fit.x,0.]
        # Permutational symmetry implies identical parameters for equal means.
        for v in np.unique(occupation[free]):
            mask = occupation[free]==v
            param[mask] = np.mean(param[mask])
        probability = softmax(X@param)
    else:
        probability = np.ones(len(configurations))/len(configurations)
    patterns = np.zeros((len(X),n),dtype=int)
    patterns[:,fixed] = 1
    patterns[:,free] = X
    mismatch = max(abs(probability@patterns-occupation))
    assert mismatch < 1e-8 and np.all(patterns.sum(axis=1)==electrons)
    return patterns, probability, mismatch


def trial(case,seed,model,solver):
    folder = SOURCE/'runs/full/full'/case/str(seed)
    archive = json.loads((PREVIOUS/'runs'/case/f'{seed}.json').read_text())
    rows = []
    for record, old in zip(load_trajectory(folder)['records'],archive['rows'],strict=True):
        parent, = record['parents']
        counts = {int(det):count for det,count in parent['observed'].items()}
        n = model.m['n_qubits']
        occ = np.average([[(det>>i)&1 for i in reversed(range(n))] for det in counts],axis=0,weights=list(counts.values()))
        alpha,pa,ea = fixed_spin(occ[::2],model.m['nalpha'])
        beta,pb,eb = fixed_spin(occ[1::2],model.m['nbeta'])
        @lru_cache(None)
        def component(spin,src,dst):
            patterns,p = (alpha,pa) if spin==0 else (beta,pb)
            ok = np.all(patterns[:,list(src)]==1,axis=1) & np.all(patterns[:,list(dst)]==0,axis=1)
            return sum(p[ok])
        def transition(src,dst):
            return np.prod([component(spin,tuple(i//2 for i in src if i%2==spin),
                                 tuple(i//2 for i in dst if i%2==spin)) for spin in (0,1)])
        scores = {}
        for i, detail in enumerate(parent['details']):
            if detail['eligible']:
                op = model.ops[i]
                gamma = transition(op.source,op.target)+transition(op.target,op.source)
                scores[i] = record['operators'][i]['residual_priority']*gamma/detail['cost']
        order = sorted(scores, key=lambda i:(-scores[i],i))
        cutoff = scores[order[1]]
        tol = 1e-10*max(1,abs(cutoff))
        mandatory = [i for i in order if scores[i] > cutoff+tol]
        ties = sorted(i for i in order if abs(scores[i]-cutoff)<=tol)
        choices = mandatory+ties[:2-len(mandatory)]
        state={model.m['hf_id']:1.+0j}
        for action in parent['actions']:
            state=evolve(state,action,n)
        E = {}
        for i in mandatory+ties:
            op=model.ops[i]
            best=float('inf')
            for angle in ANGLES:
                child=evolve(state,dict(source=op.source,target=op.target,theta=angle),n)
                prob={x:abs(a)**2 for x,a in child.items()}
                norm=sum(prob.values())
                ids,_=select(model.m,{x:p/norm for x,p in prob.items()},128,exact=True)
                value=model.independent_energy(ids)
                if value<best:
                    best=value
                    best_ids=ids
            assert abs(solver.solve(best_ids)['energy_Ha']-best)<1e-9
            E[i]=best
        fixedbest=min((E[i] for i in mandatory),default=float('inf'))
        sorted_ties=sorted(E[i] for i in ties)
        bestcase=min(fixedbest,sorted_ties[0])
        worstcase=min(fixedbest,sorted_ties[-(2-len(mandatory))])
        native=old['energy']['joint']
        deterministic=min(E[i] for i in choices)
        rows.append(dict(depth=record['call'],null_minus_joint_mHa=1000*(deterministic-native),
              tie_range_mHa=[1000*(e-native) for e in (bestcase,worstcase)], changed=set(choices)!=set(old['selected']['joint']),
              conditioned=choices, measured_joint=old['selected']['joint'], max_marginal_error=max(ea,eb),
              ties=len(ties),evaluations=4*len(E)))
    return rows


def main():
    write(BASE/'protocol.json',dict(source='38 independent native-score trajectories, same parents as prior replication',
        comparator='Maximum Shannon entropy matching all individual spin-orbital occupancies on the fixed Nalpha,Nbeta sector. Independent alpha and beta with separately fitted fixed-number exponential families.',
        primary='Ideal best-of-eight D128 one-step CI energy, fixed-number null minus empirical joint; no changes to positive joint eligibility,W,C.',
        tie='If within 1e-10*max(1,abs(cutoff)), resolve by canonical operator order; also report all eligible near-tie outcomes.',
        intervals='Per-molecule bootstrap 50k over 19 whole trajectories. Bonferroni simultaneous 95% for two means. Additional analysis chosen after observing naive product contrast.',
        source_sha256=sha(Path(__file__))))
    summaries=[]
    rng=np.random.default_rng(121311)
    for case in CASES:
        model=Independent(case)
        solver=Solver(model.m,model.h,model.g)
        results=[]
        for seed in SEEDS:
            p=BASE/'runs'/case/f'{seed}.json'
            if not p.exists():
                write(p,dict(case=case,seed=seed,rows=trial(case,seed,model,solver)))
            results.append(json.loads(p.read_text())['rows'])
        diff=np.array([[r['null_minus_joint_mHa'] for r in rows] for rows in results])
        sensitivity=np.array([[r['tie_range_mHa'] for r in rows] for rows in results])
        means=diff.mean(axis=1)
        boot=rng.choice(means,(50000,len(means))).mean(axis=1)
        # Confidence intervals on the extremal contrasts are descriptive sensitivity checks.
        extreme_boot=[rng.choice(sensitivity[:,:,k].mean(axis=1),(50000,len(means))).mean(axis=1) for k in (0,1)]
        summaries.append(dict(case=case,mean_mHa=np.mean(diff),bonferroni95_mHa=np.quantile(boot,[.0125,.9875]),
            mean_by_depth_mHa=diff.mean(axis=0),tie_sensitivity_mean_mHa=sensitivity.mean(axis=(0,1)),
            tie_sensitivity_interval_mHa=[np.quantile(extreme_boot[0],.0125),np.quantile(extreme_boot[1],.9875)],
            changed=sum(r['changed'] for rows in results for r in rows),positive=int((diff>1e-5).sum()),negative=int((diff< -1e-5).sum()),
            max_marginal_error=max(r['max_marginal_error'] for rows in results for r in rows),
            ideal_evaluations=sum(r['evaluations'] for rows in results for r in rows)))
    write(BASE/'result.json',dict(summary=summaries,new_quantum_shots=0,new_constructions=0))
    print(json.dumps([dict(case=r['case'],mean=r['mean_mHa']) for r in summaries]))
if __name__=='__main__':
    main()
