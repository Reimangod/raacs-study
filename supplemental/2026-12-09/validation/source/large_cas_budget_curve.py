"""Compare a single classical ranking to all 30 circuits at their realized CI budgets."""
import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '1'
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np
from pyscf import fci
from qualification import OUTPUT, write
from large_cas_proposal import BASE as PREVIOUS, PHYSICAL, frozen, Solver, solve_space
from large_depth_trial import CASES, SEEDS, CONDITIONS, DIR as CIRCUITS

BASE = OUTPUT / 'large-cas-budget-curve-v1'

def load(path):
    return json.loads(path.read_text())

def build_curve(case):
    folder = PHYSICAL / case
    m = load(folder / 'problem.json')
    with np.load(folder / 'integrals.npz') as data:
        h, g = data['h1'], data['eri']
    for name, tensor in [('h1', h), ('eri', g)]:
        assert hashlib.sha256(np.ascontiguousarray(tensor).tobytes()).hexdigest() == m['physical_arrays_sha256'][name]
    previous = load(PREVIOUS / case / '8.json')
    lo = previous['lo']
    count = m['nalpha'] - lo
    h1, g2, core = frozen(h, g, m['core_energy'], lo, lo + 8)
    ci = fci.direct_spin0.FCI()
    ci.conv_tol, ci.conv_tol_residual, ci.lindep = 1e-13, 1e-7, 1e-20
    ci.max_space, ci.max_cycle, ci.pspace_size, ci.verbose = 24, 350, 0, 0
    dimension = math.comb(8, count)
    guess = np.zeros((dimension, dimension))
    guess[0, 0] = 1
    energy, v = ci.kernel(h1, g2, 8, (count, count), ci0=guess, ecore=core)
    assert ci.converged and abs(energy-previous['subspace_FCI_Ha']) < 1e-9
    weights = (v*v).sum(axis=1) + (v*v).sum(axis=0)
    labels = (fci.cistring.make_strings(range(8), count) << lo) | ((1 << lo) - 1)
    hf = (1 << m['nalpha']) - 1
    rank = [hf] + sorted((int(t) for t in labels if t != hf), key=lambda t: (-round(float(weights[np.where(labels == t)[0][0]]), 14), t))
    old_R = len(previous['final']['strings'])
    assert sorted(rank[:old_R]) == previous['final']['strings']
    solver = Solver(m, h, g)
    curve = []
    for r in range(1, 33):
        row = solve_space(solver, m, h, g, rank[:r])
        assert row['actual_D'] == r*r and row['full_S2_action_norm'] < 1e-8
        if curve:
            assert row['singlet_dimension'] >= curve[-1]['singlet_dimension']
            assert row['singlet_energy_Ha'] <= curve[-1]['singlet_energy_Ha'] + 1e-9
        curve.append(row)
    assert abs(curve[old_R-1]['singlet_energy_Ha'] - previous['final']['singlet_energy_Ha']) < 1e-9
    write(BASE / f'{case}.json', dict(case=case, problem_id=m['problem_id'], ordering=rank, curve=curve))

def compare():
    rows, groups = [], []
    for case in CASES:
        classical = load(BASE / f'{case}.json')
        for length, cpu in CONDITIONS:
            group = []
            for seed in SEEDS:
                source = CIRCUITS / 'runs' / case / f'L{length}-T{cpu}' / str(seed) / 'result.json'
                if not source.exists():
                    continue
                result = load(source)
                assert result['problem_id'] == classical['problem_id']
                final = result['final']
                D, singlets = final['actual_D'], final['singlet_dimension']
                equal_D = classical['curve'][math.isqrt(D)-1]
                assert equal_D['actual_D'] == D
                dual = max((x for x in classical['curve'] if x['actual_D'] <= D and x['singlet_dimension'] <= singlets), key=lambda x:x['actual_D'])
                diff = lambda x: 1000*(x['singlet_energy_Ha'] - final['singlet_energy_Ha'])
                group.append(dict(case=case, depth_cap=length, cpu_cap=cpu, seed=seed, source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                              circuit_D=D, circuit_singlets=singlets, circuit_Ha=final['singlet_energy_Ha'],
                              same_D_difference_mHa=diff(equal_D), dual_D=dual['actual_D'], dual_singlets=dual['singlet_dimension'],
                              dual_difference_mHa=diff(dual)))
            rows.extend(group)
            if len(group) == len(SEEDS):
                means = {key:np.mean([x[key] for x in group]) for key in ('same_D_difference_mHa','dual_difference_mHa')}
                groups.append(dict(case=case, depth_cap=length, cpu_cap=cpu, n=len(group), **means,
                                   dual_lower=sum(x['dual_difference_mHa'] < -1e-5 for x in group)))
    complete = len(rows) == 30 and (CIRCUITS / 'analysis.json').exists()
    write(BASE / ('analysis.json' if complete else 'progress.json'), dict(complete=complete, rows=rows, complete_groups=groups, actual_QPU_shots=0))

if __name__ == '__main__':
    if '--compare' not in sys.argv:
        write(BASE / 'protocol.json', dict(cases=CASES, planned=30, settings=CONDITIONS, seeds=SEEDS,
            classical='One fixed 8-orbital CASCI spin-string ranking for each molecule, HF forced. Compute and audit all 32 nested prefixes per molecule, independent of circuit outputs.',
            primary='Classical minus finite-measurement circuit singlet energy per source run. Match both realized determinant and singlet dimensions by the largest eligible prefix. Report same determinant count alone as secondary.',
            limitations='Post hoc comparison, same final dimensions but different preparation and classical work. Compare only complete cells in primary reporting. Previously observed historical and partial circuit results informed question.',
            script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
        for case in CASES:
            build_curve(case)
    compare()
