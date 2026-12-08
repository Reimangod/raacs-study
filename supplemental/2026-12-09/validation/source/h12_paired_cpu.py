"""Timed H12 continuation from a common spin-pure selected state."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
            'VECLIB_MAXIMUM_THREADS', 'RAYON_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sqlite3
import subprocess
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits, threadpool_info
from qualification import ROOT, OUTPUT, write, digest
from h12_raacs_proposals import physical, Journal, SpinBeamEngine, balanced_counts
from h12_expand_compare import QBASE, PBASE, CASE, sha, audit_state, FullSectorAction
from qre_sparse_ci import SparseCI, occupation_groups
from qre_classical_pool_controls import complete_groups
from qre_candidate_selection import pack

BASE = OUTPUT / 'h12-paired-cpu-v1'
BUDGETS = (30, 60, 100, 300)
SEEDS = tuple(range(121100, 121120))
METHODS = ('RAACS', 'classical')
INITIAL_FILE = PBASE / 'rounds/1/state.npz'
BASELINE_FILE = QBASE / 'baseline' / CASE / 'baseline.npz'


def register():
    order = list(SEEDS)
    rng = random.Random(121199)
    rng.shuffle(order)
    first = list(METHODS) * (len(order) // 2)
    rng.shuffle(first)
    schedule = [(seed, method) for seed, leading in zip(order, first)
                for method in (leading, next(m for m in METHODS if m != leading))]
    protocol = dict(seeds=SEEDS, schedule=schedule, primary_CPU_seconds=100, CPU_budgets=BUDGETS,
        primary='paired RAACS minus classical best completed D20000 energy, mHa; positive favors classical',
        uncertainty='paired seed bootstrap 95% percentile interval of mean at 100 s, conditional on one geometry; other budgets descriptive',
        case=CASE, spin='singlet', shared_state_sha256=sha(INITIAL_FILE), protected_baseline_sha256=sha(BASELINE_FILE),
        common_start='provided D20000 singlet; generation excluded for both; reading inputs and building solver charged',
        construction='fresh native B4, HF start; 100000 model shots, CPU cap 60s; balanced final measurements only',
        selection='add measured complete spin bundles; solve and compress to D20000; same classical updates thereafter',
        classical='all-core ASCI-inspired protected baseline; stop on repeated space or 300 s',
        eligible='D20000 only, inclusive deadline; keep lowest completed variational energy including common initial',
        time='current single-thread process CPU after imports; includes setup, hardware simulation, journals, and selection; performance counters taken before independent post-run audit and artifact export',
        wall='separate monotonic wall clock; not substituted for CPU budget',
        isolation='qualifying pair under current load excluded; confirmatory pairs sequential after three prior experiment controllers and audits finish; no control of unrelated OS activity',
        actual_QPU_shots=0, target_FCI_used_in_decisions=False, source_sha256=sha(Path(__file__)))
    path = BASE / 'protocol.json'
    if path.exists():
        assert json.loads(path.read_text()) == json.loads(json.dumps(protocol))
    else:
        write(path, protocol)
    return schedule


def next_ids(ci, sector, current, protected):
    residual, connectivity = ci.external(current)
    retained = np.setdiff1d(current['ids'], protected)
    groups = complete_groups(np.union1d(sector[connectivity > 0], retained), 12)
    pool = np.array(sorted(det for bundle in groups.values() for det in bundle), dtype=np.int64)
    denominator = current['energy_Ha'] - ci.diagonal(pool)
    denominator = np.where(denominator > 0, 1., -1.) * np.maximum(abs(denominator), 1e-12)
    scores = residual[np.searchsorted(sector, pool)] / denominator
    keep = ~np.isin(current['ids'], protected)
    scores[np.searchsorted(pool, current['ids'][keep])] = current['coefficients'][keep]
    added, _ = pack(groups, dict(zip(map(int, pool), map(float, scores**2))), 20000-len(protected), exact=True)
    return np.union1d(protected, added)


def observations(folder, seed, meta, h, g):
    identity = digest(['h12-paired-cpu-v1', seed, meta['problem_id']])
    journal = Journal(meta, folder, identity, 100000, ledger_path=folder/'ledger.sqlite')
    try:
        engine = SpinBeamEngine(meta, h, g, journal, folder, 100000, 60)
        result = engine.run()
        members = result.pop('final_members')
        histograms = [row['member']['observed'] for row in members]
        seed_balance = int(digest(['balance', identity])[:16], 16)
        counts, _ = balanced_counts(histograms, seed_balance)
        shots = int(result['pilot_model_shots']) + sum(row['shots'] for row in members)
        assert shots == 100000 and journal.replayed_draws == 0
        return counts, dict(shots=shots, costs=journal.cost(), depth=result['completed_depth'],
                            stopping=result['construction_stop_reason'], run_id=identity,
                            balance_seed=seed_balance, member_ids=[row['member']['id'] for row in members],
                            counts=counts)
    finally:
        journal.close()


def timed(method, seed, folder):
    records, states = [], []
    wall0, cpu0 = time.perf_counter(), time.process_time()
    def mark(stage, state=None):
        elapsed, wall = time.process_time()-cpu0, time.perf_counter()-wall0
        row = dict(stage=stage, cpu=elapsed, wall=wall)
        if state is not None:
            row.update(D=len(state['ids']), energy_Ha=state['energy_Ha'])
            states.append((stage, state))
        records.append(row)
    meta, h, g = physical()
    with np.load(BASELINE_FILE) as data:
        protected, c0, sector = data['ids'], data['coefficients'], data['sector_ids']
    with np.load(INITIAL_FILE) as data:
        current = dict(ids=data['ids'], coefficients=data['coefficients'],
                       energy_Ha=json.loads((PBASE/'rounds/1/result.json').read_text())['energy_Ha'])
    initial = current
    assert len(current['ids']) == 20000 and len(protected) == 14463
    ci = SparseCI(meta, h, g, sector)
    mark('setup')
    shot_record = None
    if method == 'RAACS':
        counts, shot_record = observations(folder, seed, meta, h, g)
        mark('construction')
        groups = complete_groups(map(int, counts), 12)
        proposed = np.array(sorted(x for bundle in groups.values() for x in bundle), dtype=np.int64)
        union = np.union1d(current['ids'], proposed)
        shot_record['added_D'] = len(union)-len(current['ids'])
        if len(union) > 20000:
            expanded = ci.solve(union, initial=(current['ids'], current['coefficients']))
            mark('expanded', expanded)
            outside = ~np.isin(union, protected)
            extra = union[outside]
            weights = dict(zip(map(int, extra), map(float, expanded['coefficients'][outside]**2)))
            selected, _ = pack(occupation_groups(extra, 12), weights, 20000-len(protected), exact=True)
            current = ci.solve(np.union1d(protected, selected), initial=(protected, c0))
            mark('compressed', current)
    seen = {current['ids'].tobytes()}
    step = 0
    stop = 'budget'
    while time.process_time()-cpu0 < max(BUDGETS):
        step += 1
        ids = next_ids(ci, sector, current, protected)
        assert len(ids) == 20000
        if ids.tobytes() in seen:
            mark('repeated_space')
            stop = 'cycle'
            break
        seen.add(ids.tobytes())
        current = ci.solve(ids, initial=(protected, c0))
        mark(f'update-{step}', current)
    # No audit or state-file I/O before the final timed event.
    audit = FullSectorAction(meta, h, g)
    states.insert(0, ('initial', initial))
    validation = {}
    for label, state in states:
        validation[label] = audit_state(audit, state)
        path = folder / f'{label}.npz'
        np.savez_compressed(path, ids=state['ids'], coefficients=state['coefficients'])
        validation[label]['sha256'] = sha(path)
        assert np.all(np.isin(protected, state['ids']))
    if shot_record:
        with sqlite3.connect(folder/'draws.sqlite') as db:
            requests = [json.loads(row[0]) for row in db.execute('SELECT request FROM draws')]
        assert sum(r['shots'] for r in requests) == shot_record['shots']
    choices = {}
    for budget in BUDGETS:
        eligible = [dict(stage='initial', energy_Ha=initial['energy_Ha'], D=20000, cpu=0)]
        eligible.extend(row for row in records if row.get('D') == 20000 and row['cpu'] <= budget)
        choices[budget] = min(eligible, key=lambda row: row['energy_Ha'])
    return dict(method=method, seed=seed, records=records, choices=choices,
                validation=validation, measurement=shot_record, stop=stop, actual_QPU_shots=0,
                initial_energy_Ha=initial['energy_Ha'], environment=threadpool_info())


def run(method, seed):
    assert method in METHODS and seed in (*SEEDS, 121099)
    group = 'engineering' if seed == 121099 else 'runs'
    folder = BASE / group / str(seed) / method
    if (folder/'result.json').exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/'started.json').open('x') as file:
        json.dump(dict(pid=os.getpid(), unix=time.time()), file)
    try:
        with threadpool_limits(limits=1):
            result = timed(method, seed, folder)
        write(folder/'result.json', dict(status='COMPLETED', **result))
        print(json.dumps(dict(seed=seed, method=method, choices=result['choices'])), flush=True)
    except BaseException:
        write(folder/'failure.json', dict(traceback=traceback.format_exc()))
        raise


def controller(pilot):
    schedule = register()
    if pilot:
        schedule = [(121099, method) for method in METHODS]
    for seed, method in schedule:
        subprocess.run([sys.executable, __file__, '--method', method, '--seed', str(seed)], check=True)
    write(BASE/('engineering-terminal.json' if pilot else 'terminal.json'), dict(status='COMPLETED', trials=len(schedule)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--method', choices=METHODS)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    if args.method:
        run(args.method, args.seed)
    else:
        controller(args.pilot)
