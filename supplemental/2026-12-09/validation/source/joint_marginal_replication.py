"""Fixed-parent comparisons conditional on independent native-score trajectories."""
import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
import json
import math
from pathlib import Path
import numpy as np
from score_search_v2 import CASES, BASE as SOURCE
from audit_score_v2 import Independent, load_trajectory
from qualification import OUTPUT, write
from h12_expand_compare import sha
from spin_budget import select
from classical_controls import Solver
from paperstudy.sparse_raacs import evolve

BASE = OUTPUT/'joint-marginal-replication-v1'
ANGLES = (math.pi/8, -math.pi/8, math.pi/4, -math.pi/4)
SEEDS = range(120901, 120920)


def trial(case, seed, model, solver):
    directory = SOURCE/'runs/full/full'/case/str(seed)
    trajectory = load_trajectory(directory)['records']
    rows = []
    for stage in trajectory:
        parent, = stage['parents']
        occupancy_counts = {int(det): count for det, count in parent['observed'].items()}
        n = model.m['n_qubits']
        total = sum(occupancy_counts.values())
        occ = [sum(v for det, v in occupancy_counts.items() if det >> (n-i-1) & 1)/total for i in range(n)]
        rankings = {'joint': {}, 'product': {}}
        for i, info in enumerate(parent['details']):
            if not info['eligible']:
                continue
            op = model.ops[i]
            assert op.source == tuple(info['operator']['source']) and op.target == tuple(info['operator']['target'])
            def product(src, dst):
                return math.prod(occ[j] for j in src) * math.prod(1-occ[j] for j in dst)
            weight = stage['operators'][i]['residual_priority']
            rankings['product'][i] = weight*(product(op.source, op.target)+product(op.target, op.source))/info['cost']
            joint = weight*info['gamma']/info['cost']
            assert abs(joint-info['score']) < 1e-12
            rankings['joint'][i] = info['score']
        top = {rule: sorted(values, key=lambda i: (-values[i], model.ops[i]))[:2] for rule, values in rankings.items()}
        observed = {model.opindex[(tuple(op['source']), tuple(op['target']))] for op in parent['selected']}
        assert set(top['joint']) == observed
        state = {model.m['hf_id']: 1.+0j}
        for action in parent['actions']:
            state = evolve(state, action, n)
        values = {}
        spaces = {}
        for i in sorted(set(top['joint']+top['product'])):
            op = model.ops[i]
            for j, angle in enumerate(ANGLES):
                child = evolve(state, dict(source=op.source, target=op.target, theta=angle), n)
                prob = {det: abs(a)**2 for det, a in child.items()}
                norm = sum(prob.values())
                assert abs(norm-1) < 1e-10
                ids, _ = select(model.m, {k: p/norm for k, p in prob.items()}, 128, exact=True)
                values[i,j] = model.independent_energy(ids)
                spaces[i,j] = ids
        energies = {}
        for rule, chosen in top.items():
            best = min((k for k in values if k[0] in chosen), key=values.get)
            energies[rule] = values[best]
            assert abs(solver.solve(spaces[best])['energy_Ha']-energies[rule]) < 1e-9
        rows.append(dict(depth=stage['call'], changed=set(top['joint']) != set(top['product']),
                         selected=top, energy=energies, product_minus_joint_mHa=1000*(energies['product']-energies['joint']),
                         candidate_energies=[(i,j,e) for (i,j),e in values.items()]))
    assert len(rows) == 8
    write(BASE/'runs'/case/f'{seed}.json', dict(case=case, seed=seed, rows=rows,
          source_run_sha256=sha(directory/'result.json'), source_trajectory_sha256=sha(directory/'construction/score-trajectories.json.xz')))


def main():
    protocol = dict(cases=CASES, excluded_previously_inspected_seed=120900, seeds=list(SEEDS), all_stages=list(range(1,9)),
        design='Fixed observed native-score parent; replace only joint activation probability with product of marginal occupations, keep positive-joint eligibility and all other terms fixed.',
        primary='Per-case mean product minus joint best ideal one-step singlet energy, D128, two operators times four angles. Both retain same tie policy. Each trajectory weighted equally.',
        intervals='19 independent original trajectories per molecule, resample trajectories preserving all 8 depths; 97.5% percentile intervals for 2 contrasts (Bonferroni 95% family).',
        scope='Post-hoc extension to remaining seeds on development molecules. No product-policy rollouts or finite-shot child selection. Zero physical shots.',
        script_sha256=sha(Path(__file__)))
    write(BASE/'protocol.json', protocol)
    summary = []
    rng = np.random.default_rng(121244)
    for case in CASES:
        model = Independent(case)
        solver = Solver(model.m, model.h, model.g)
        all_rows = []
        for seed in SEEDS:
            file = BASE/'runs'/case/f'{seed}.json'
            if not file.exists():
                trial(case, seed, model, solver)
            record = json.loads(file.read_text())
            assert record['seed'] == seed and record['case'] == case
            all_rows.append(record['rows'])
        diff = np.array([[r['product_minus_joint_mHa'] for r in rows] for rows in all_rows])
        trajectory_means = diff.mean(axis=1)
        draws = rng.choice(trajectory_means, (50000, len(SEEDS))).mean(axis=1)
        summary.append(dict(case=case, trajectories=len(SEEDS), stages=diff.size,
            changed=sum(r['changed'] for rows in all_rows for r in rows),
            positive=int((diff>1e-5).sum()), negative=int((diff< -1e-5).sum()),
            equal=int((abs(diff)<=1e-5).sum()), mean_mHa=float(diff.mean()),
            trajectory_interval_family95=np.quantile(draws,[.0125,.9875]).tolist(),
            candidate_angle_evaluations=sum(len(r['candidate_energies']) for rows in all_rows for r in rows),
            mean_by_depth=diff.mean(axis=0).tolist(), per_trajectory=trajectory_means.tolist()))
    write(BASE/'result.json', dict(summary=summary, new_constructions=0, actual_QPU_shots=0))
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
