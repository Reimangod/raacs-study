"""Larger classical candidate pools at fixed final D, with explicit cost scope.

Full-sector PySCF action is an exact small-system implementation of CEN2,
not a claim of scalable or optimized classical runtime. No target FCI is read.
"""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import json
import hashlib
import time
import numpy as np
from pyscf import fci
from qualification import ROOT, OUTPUT, write
from qre_inputs import BASE as QBASE, load
from qre_sparse_ci import SparseCI, occupation_groups
from qre_candidate_selection import pack
from classical_controls import spin_complete
from audit_qre_workflow import FullSectorAction

BASE = OUTPUT / 'qre-classical-pool-controls-v1'
CASE = 'H12_R1.8'


def complete_groups(ids, n):
    groups = occupation_groups(ids, n)
    return {key: spin_complete([members[0]], n) for key, members in groups.items()}


class Evaluator:
    def __init__(self, output):
        self.output = output
        self.m, self.h, self.g, _, _ = load(CASE)
        self.bmeta = json.loads((QBASE / 'baseline' / CASE / 'result.json').read_text())
        with np.load(QBASE / 'baseline' / CASE / 'baseline.npz') as z:
            self.B, self.c0, self.sector = z['ids'], z['coefficients'], z['sector_ids']
            self.r, self.hci = z['residual'], z['hci']
        self.action = FullSectorAction(self.m, self.h, self.g)
        self.ci = SparseCI(self.m, self.h, self.g, self.sector)

    def scores(self, pool):
        diagonal = self.action.diagonal(pool)
        raw = self.bmeta['energy_Ha'] - diagonal
        den = np.where(raw > 0, 1., -1.) * np.maximum(abs(raw), 1e-12)
        r = self.r[np.searchsorted(self.sector, pool)]
        a0 = r / den
        a1 = (r + self.action.action(pool, a0, pool) - diagonal*a0) / den
        effective = r + self.action.action(pool, a1, pool) - diagonal*a1
        return dict(EN=abs(r)**2/abs(den), CEN2=abs(effective)**2/abs(den),
                    residual=r, denominator=den)

    def evaluate(self, name, pool, rules=('EN', 'CEN2')):
        folder = self.output / name
        if (folder / 'result.json').exists():
            old = json.loads((folder / 'result.json').read_text())
            assert old['pool_sha256'] == hashlib.sha256(np.asarray(pool, np.int64).tobytes()).hexdigest()
            return old
        if (folder / 'started.json').exists():
            raise RuntimeError('Reconcile unfinished evaluation: ' + name)
        pool = np.asarray(sorted(set(map(int, pool))), np.int64)
        assert not np.intersect1d(pool, self.B).size
        write(folder / 'started.json', dict(pid=os.getpid(), unix=time.time()))
        wall, cpu = time.perf_counter(), time.process_time()
        scores = self.scores(pool)
        score_seconds = time.perf_counter()-wall
        np.savez_compressed(folder / 'scores.npz', ids=pool, **scores)
        groups = occupation_groups(pool, self.m['norb'])
        rows = []
        for rule in rules:
            values = dict(zip(map(int, pool), map(float, scores[rule])))
            added, decisions = pack(groups, values, 20000-len(self.B), exact=True)
            ids = np.union1d(self.B, added)
            solution = self.ci.solve(ids, initial=(self.B, self.c0))
            c = solution['coefficients']; energy = solution['energy_Ha']
            independent_action = self.action.action(ids, c, ids)
            independent_E = float(c @ independent_action)
            residual = float(np.linalg.norm(independent_action-energy*c))
            s2 = float(fci.spin_op.spin_square(self.action.vector(ids, c), self.m['norb'],
                (self.m['nalpha'], self.m['nbeta']))[0])
            assert abs(independent_E-energy) < 1e-9 and residual < 1e-7 and abs(s2) < 1e-8
            np.savez_compressed(folder / f'{rule}.npz', ids=ids, coefficients=c)
            write(folder / f'{rule}-decisions.json', decisions)
            rows.append(dict(rule=rule, energy_Ha=energy, D=len(ids),
                singlet_dimension=solution['singlet_dimension'], eigen_residual=solution['residual'],
                independent_energy_error_Ha=abs(independent_E-energy), independent_residual_Ha=residual,
                spin_square=s2, final_H_nonzeros=solution['H_nonzeros'],
                gain_over_baseline_mHa=1000*(self.bmeta['energy_Ha']-energy)))
        result = dict(status='COMPLETED', name=name, candidate_D=len(pool), results=rows,
            pool_sha256=hashlib.sha256(pool.tobytes()).hexdigest(), score_wall_seconds=score_seconds,
            total_wall_seconds=time.perf_counter()-wall, total_CPU_seconds=time.process_time()-cpu,
            actual_QPU_shots=0, target_FCI_used=False,
            cost_scope='Full sector PySCF contractions for candidate scores; not an optimized/runtime-matched HCI implementation')
        write(folder / 'result.json', result)
        print(json.dumps(result), flush=True)
        return result


def main():
    BASE.mkdir(parents=True, exist_ok=True)
    protocol = dict(case=CASE, capacities=[49154, 100000, 'all_directly_HCI_connected_spin_completed'],
        protected_baseline_D=14463, final_D=20000, rules=['EN', 'CEN2'],
        pool_selection='HCI summed over whole spin bundles; reserve2closed-shell; exact-cardinality feasibility',
        purpose='Separate candidate-source effects from increasing the classical candidate pool',
        no_runtime_equivalence_claim=True, target_FCI_used=False,
        source_sha256=hashlib.sha256((ROOT/'qre_classical_pool_controls.py').read_bytes()).hexdigest())
    if (BASE/'protocol.json').exists():
        assert json.loads((BASE/'protocol.json').read_text()) == protocol
    else:
        write(BASE/'protocol.json', protocol)
    ev = Evaluator(BASE/'runs')
    # Qualification against the independently audited original 30k pool scores.
    old = QBASE/'selection-v2'/CASE
    with np.load(old/'classical-scores.npz') as z:
        pool = z['ids']; expected = {k:z[k] for k in ('EN','CEN2')}
    actual = ev.scores(pool)
    errors = {k:float(np.max(abs(actual[k]-expected[k]))) for k in expected}
    assert max(errors.values()) < 1e-14
    write(BASE/'score-qualification.json', dict(status='PASSED', max_abs_errors_Ha=errors,
        comparison='Full-sector PySCF action versus prior selected-space Slater-Condon CEN2'))
    start=time.perf_counter()
    groups = complete_groups(ev.sector[ev.hci>0], ev.m['norb'])
    values = {int(x):float(v) for x,v in zip(ev.sector,ev.hci) if v>0}
    all_ids = np.array(sorted(x for ids in groups.values() for x in ids), np.int64)
    assert not np.intersect1d(all_ids, ev.B).size
    write(BASE/'candidate-construction.json', dict(raw_direct_candidates=int(np.count_nonzero(ev.hci)),
        spin_complete_D=len(all_ids), groups=len(groups), wall_seconds=time.perf_counter()-start,
        baseline_coupling_floor_Ha=1e-12))
    rows=[]
    for cap in (49154,100000):
        pool, decisions = pack(groups, values, cap, reserve_closed=2, exact=True)
        write(BASE/f'pool-{cap}-decisions.json', decisions)
        rows.append(ev.evaluate(f'pool-{cap}', pool))
    rows.append(ev.evaluate('pool-all-direct', all_ids))
    write(BASE/'terminal.json', dict(status='COMPLETED', conditions=3, final_CI_results=6, results=rows))


if __name__ == '__main__':
    main()
