"""Construct whole trajectories with a product of measured one-orbital marginals."""
import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'
from dataclasses import asdict
import json
import math
from pathlib import Path
import subprocess
import sys
import numpy as np
from score_search_v2 import Engine, CASES, BASE as ORIGINAL
from qualification import OUTPUT, write, digest, physical
from frontierloop.journal import Journal
from audit_score_v2 import Independent, load_trajectory
from analyze_ci_factorial import verify
from report_score_v2 import contrast
from classical_controls import strip

BASE = OUTPUT/'marginal-rollout-v1'
SEEDS = range(121200, 121220)


class MarginalEngine(Engine):
    def parent_proposals(self, parent, proposed):
        native = super().parent_proposals(parent, proposed)
        record = self.score_records[-1]['parents'][-1]
        counts = parent['observed']
        n = self.meta['n_qubits']
        total = sum(counts.values())
        occ = [sum(v for x,v in counts.items() if (x >> (n-i-1)) & 1)/total for i in range(n)]
        ranked = []
        for detail, proposal in zip(record['details'], proposed, strict=True):
            op = proposal['operator']
            if not detail['eligible']:
                continue
            forward = math.prod(occ[i] for i in op.source)*math.prod(1-occ[i] for i in op.target)
            backward = math.prod(occ[i] for i in op.target)*math.prod(1-occ[i] for i in op.source)
            score = proposal['residual_priority']*(forward+backward)/detail['cost']
            detail.update(score=score, product_probability=forward+backward)
            ranked.append((score, op, proposal))
        if not ranked:
            return native
        selected = [p for _, _, p in sorted(ranked, key=lambda item: (-item[0], item[1]))[:2]]
        record['selected'] = [asdict(p['operator']) for p in selected]
        return selected


def trial(case, seed):
    folder = BASE/'runs'/case/str(seed)
    if (folder/'result.json').exists():
        return
    cfg = dict(case=case, seed=seed, rule='product of one-orbital marginals', score_cap=128, search_cap=128, final_cap=128)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/'started.json').open('x') as f:
        json.dump(cfg, f)
    m,h,g = physical(case)
    rid = digest(['marginal-rollout-v1', cfg, m['problem_id']])
    journal = Journal(m, folder/'construction', rid, 100000, ledger_path=folder/'construction/ledger.sqlite')
    try:
        engine = MarginalEngine(m,h,g,journal,folder/'construction',100000,300,K=1,candidate_cap=64,criterion='full',scope='full')
        r = engine.run()
        member, = r.pop('final_members')
        counts = member['member']['observed']
        final, _ = engine.bundle_cache.evaluate(counts,128)
        assert r['pilot_model_shots']+member['shots'] == 100000
        write(folder/'result.json', dict(config=cfg, run_id=rid, final_counts=counts, final=strip(final),
              costs=journal.cost(), model_shots=100000, actual_QPU_shots=0, **r))
    finally:
        journal.close()


def analysis():
    rng = np.random.default_rng(121202)
    rows = []
    for case in CASES:
        model = Independent(case)
        energies = []
        for seed in SEEDS:
            folder = BASE/'runs'/case/str(seed)
            energies.append(1000*verify(folder, model))
            for rec in load_trajectory(folder)['records']:
                parent, = rec['parents']
                counts = {int(x):n for x,n in parent['observed'].items()}
                q = model.m['n_qubits']
                occ = np.average([[(x >> i)&1 for i in reversed(range(q))] for x in counts],
                                 axis=0, weights=list(counts.values()))
                rank = []
                for row, op, term in zip(parent['details'], model.ops, rec['operators'], strict=True):
                    src = sum(1<<(q-1-i) for i in op.source)
                    dst = sum(1<<(q-1-i) for i in op.target)
                    possible = any(((x&src)==src and not x&dst) or ((x&dst)==dst and not x&src) for x in counts)
                    assert row['eligible'] == possible
                    if possible:
                        a,b = list(op.source), list(op.target)
                        g = np.prod(occ[a])*np.prod(1-occ[b])+np.prod(occ[b])*np.prod(1-occ[a])
                        assert abs(g-row['product_probability']) < 1e-12
                        score = term['residual_priority']*g/row['cost']
                        assert abs(score-row['score']) < 1e-12
                        rank.append((row['score'], op))
                if rank:
                    expected = [asdict(op) for _,op in sorted(rank, key=lambda v: (-v[0],v[1]))[:2]]
                    assert json.loads(json.dumps(expected)) == parent['selected']
        joint = [1000*json.loads((ORIGINAL/'runs/full/full'/case/str(i)/'result.json').read_text())['primary']['energy_Ha']
                 for i in range(120900,120920)]
        rows.append(dict(case=case, product_mean_Ha=np.mean(energies)/1000,joint_mean_Ha=np.mean(joint)/1000,
                         **contrast(np.array(energies), np.array(joint), rng)))
    highest = 0.
    for i, row in enumerate(sorted(rows,key=lambda r:r['permutation_p'])):
        highest = max(highest, min(1.,(2-i)*row['permutation_p']))
        row['Holm_p'] = highest
    write(BASE/'analysis.json',dict(comparisons=rows, new_trials=40, reused_joint=40, model_shots_new=4000000, actual_QPU_shots=0))


def main():
    write(BASE/'protocol.json',dict(cases=CASES, seeds=list(SEEDS), new_constructed=40, reused_native_joint=40,
         primary='Final measured singlet D128 energy, product minus joint, two molecule-specific independent-sample differences; Holm permutation p.',
         fixed='same positive empirical joint eligibility, W, C, full 570 operators, K1, D128 score/search/final, 64 candidate cap, 8 excitations, 100000 model shots; zero QPU shots',
         results_scope='Exploratory development systems; joint trajectories from audited score-search-v2. This is a ranking ablation, not an implementation of Weaving et al.',
         base_criterion_field='full identifies parent implementation; config.rule identifies the applied substitution.'))
    for seed in SEEDS:
        for case in CASES:
            with (BASE/f'{seed}-{case}.log').open('a') as log:
                subprocess.run([sys.executable, __file__, case, str(seed)], stdout=log,stderr=subprocess.STDOUT, check=True)
    analysis()


if __name__ == '__main__':
    if len(sys.argv) == 3:
        trial(sys.argv[1], int(sys.argv[2]))
    else:
        main()
