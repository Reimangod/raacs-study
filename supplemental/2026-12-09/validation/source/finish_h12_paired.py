"""Check the pilot, wait for local batch jobs, then run and audit sequential timing blocks."""
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import time
from h12_paired_cpu import (BASE, OUTPUT, ROOT, BUDGETS, SEEDS, METHODS, physical, write,
                             sha, np, balanced_counts, QBASE, CASE, complete_groups)
from paperstudy.sparse_raacs import evolve
from audit_score_v2 import journal_digest


def audit_trial(folder):
    data = json.loads((folder/'result.json').read_text())
    assert all(pool['num_threads']==1 for pool in data['environment'])
    validation = data['validation']
    for stage, info in validation.items():
        assert info['sha256'] == sha(folder/f'{stage}.npz') and info['residual_Ha']<1e-7
        assert abs(info['spin_square'])<1e-8 and abs(info['energy_error_Ha'])<1e-9
    for clock in ('cpu', 'wall'):
        times = [r[clock] for r in data['records']]
        assert times == sorted(times) and min(times) >= 0
    for cap in BUDGETS:
        eligible = [(0., data['initial_energy_Ha'], 'initial')]
        eligible += [(r['cpu'], r['energy_Ha'], r['stage']) for r in data['records']
                     if r['cpu'] <= cap and r.get('D')==20000]
        expected = min(eligible,key=lambda row:row[1])
        result = data['choices'][str(cap)]
        assert (result['cpu'], result['energy_Ha'], result['stage'])==expected
    if data['method']=='classical':
        assert data['measurement'] is None
        return data
    measurement = data['measurement']
    meta, _, _ = physical()
    paid = 0
    final = []
    with sqlite3.connect(f'file:{folder}/draws.sqlite?mode=ro',uri=True) as db, sqlite3.connect(f'file:{folder}/ledger.sqlite?mode=ro',uri=True) as ledger:
        for eid, request, payload in db.execute('SELECT id,request,counts FROM draws ORDER BY rowid'):
            q = json.loads(request)
            assert eid == journal_digest(q) and int(q['seed'])==int(journal_digest([measurement['run_id'],q['role']])[:16],16)
            assert ledger.execute('SELECT actual,state,artifact_digest FROM draws WHERE event=? AND run=?',(eid,measurement['run_id'])).fetchone()==(q['shots'],'COMPLETED',hashlib.sha256(payload).hexdigest())
            state = {meta['hf_id']:1.+0j}
            for action in q['actions']:
                state = evolve(state,action,meta['n_qubits'])
            ids = sorted(state)
            probability = np.array([abs(state[x])**2 for x in ids])
            draw = np.random.default_rng(int(q['seed'])).multinomial(q['shots'],probability/probability.sum())
            expected = {x:int(v) for x,v in zip(ids,draw) if v}
            with np.load(BytesIO(payload)) as z:
                observed = dict(zip(map(int,z['ids']),map(int,z['counts'])))
            assert expected==observed
            paid += q['shots']
            if q['role'][0]=='independent-final':
                assert q['circuit_id']==measurement['member_ids'][len(final)]
                final.append(observed)
    balanced,_ = balanced_counts(final,measurement['balance_seed'])
    assert paid==100000 and balanced=={int(x):v for x,v in measurement['counts'].items()}
    with np.load(folder/'initial.npz') as z:
        initial = z['ids']
    union = np.union1d(initial,[x for group in complete_groups(balanced,12).values() for x in group])
    assert len(union)-len(initial)==measurement['added_D']
    if len(union)>len(initial):
        with np.load(folder/'expanded.npz') as z:
            assert np.array_equal(z['ids'],union)
    return data


def analysis(pilot):
    seeds = [121099] if pilot else SEEDS
    rows = []
    reference = json.loads((QBASE/'audit-only-FCI'/CASE/'result.json').read_text())['energy_Ha']
    for seed in seeds:
        trials = {m:audit_trial(BASE/('engineering' if pilot else 'runs')/str(seed)/m) for m in METHODS}
        for t in BUDGETS:
            row = dict(seed=seed, CPU_budget=t)
            for method, data in trials.items():
                pick = data['choices'][str(t)]
                row[method] = dict(stage=pick['stage'], cpu=pick['cpu'], error_mHa=1000*(pick['energy_Ha']-reference))
            row['difference_mHa'] = row['RAACS']['error_mHa']-row['classical']['error_mHa']
            rows.append(row)
    effects = []
    rng = np.random.default_rng(121280)
    for t in BUDGETS:
        y = np.array([r['difference_mHa'] for r in rows if r['CPU_budget']==t])
        effects.append(dict(CPU_budget=t, mean_difference_mHa=float(y.mean()),
                           bootstrap95_mHa=None if pilot else np.quantile(rng.choice(y,(50000,len(y))).mean(axis=1),[.025,.975]).tolist()))
    write(BASE/('engineering-audit.json' if pilot else 'analysis.json'),dict(rows=rows, effects=effects, paired_blocks=len(seeds),
          status='PASSED', actual_QPU_shots=0))


def wait_for(files):
    while not all(f.exists() for f in files):
        time.sleep(20)


if __name__ == '__main__':
    wait_for([BASE/'engineering-terminal.json'])
    analysis(True)
    wait_for([OUTPUT/name/'analysis.json' for name in ('ci-factorial-v1','bank-d128-v1','large-depth-v1','marginal-rollout-v1')])
    subprocess.run([sys.executable,str(ROOT/'h12_paired_cpu.py')],check=True)
    analysis(False)
