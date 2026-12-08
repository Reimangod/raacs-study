"""Evaluate actual, spin-completed finite-shot proposals in the unchanged fixed-D protocol."""
from pathlib import Path
from functools import lru_cache
import csv
import sys
import hashlib
import json
import time

from construct import OUT, SEEDS
sys.path.insert(0,str(OUT.parent/'h12-cas-raacs'))
import build
import numpy as np
import qre_classical_pool_controls as controls
from qre_candidate_selection import pack

case = 'H12_R1.8'
qbase = build.initial_dir('1.8')
build.qre_inputs.BASE = controls.QBASE = qbase
ev = controls.Evaluator(OUT/'ci')
refhash = hashlib.sha256((qbase/'inputs'/case/'reference.npz').read_bytes()).hexdigest()
with np.load(OUT.parent/'h12-aic-20261209/bundle/space-1.8.npz') as z:
    classical = z['classical']
    assert np.array_equal(z['B'],ev.B)
assert len(classical)==30000 and len(ev.B)==14463
protected = set(ev.B)
known = protected|set(classical)

def occ(ids):
    a = np.zeros_like(ids)
    b = a.copy()
    for i in range(12):
        a |= ((ids>>(23-2*i))&1)<<i
        b |= ((ids>>(22-2*i))&1)<<i
    return ((a|b)<<12)|(a&b)

examined_groups = set(occ(ev.sector[ev.hci>0]))
@lru_cache(None)
def unseen(x):
    return x not in known and occ(np.array([x]))[0] not in examined_groups and np.min(np.bitwise_count(ev.B^x))>4

def pool_from(raw,hist):
    external=set(raw)-protected
    bundles=controls.complete_groups(external,12)
    quantum,_=pack(bundles,hist,30000)
    return np.union1d(classical,quantum)

def solve(name,pool):
    sol = ev.evaluate(name,pool,rules=('CEN2',))['results'][0]
    with np.load(ev.output/name/'CEN2.npz') as z:
        ids = z['ids']
    assert sol['D']==len(np.unique(ids))==20000 and protected<=set(ids)
    return sol,ids

def evaluate(seed,control):
    folder = OUT/'trials/1.8'/str(seed)
    measured = json.loads((folder/'readout.json').read_text())
    hist = {int(x):n for x,n in measured['counts'].items()}
    assert measured['seed']==seed and measured['reference_sha256']==refhash and measured['reference_support']==798
    assert sum(hist.values())==10000 and [m['shots'] for m in measured['members']]==[2500]*4
    assert measured['depth']==8 and measured['pilot_shots']==14880
    new = {x for x in hist if unseen(x)}
    pool=pool_from(hist,hist)
    sol,final=solve(str(seed),pool)
    admitted = sorted(new.intersection(final))
    without = pool_from(set(hist)-new,hist) if new else pool
    e_without = sol['energy_Ha'] if np.array_equal(without,pool) else solve(str(seed)+'-without-unseen',without)[0]['energy_Ha']
    build.write(folder/'novelty.json',dict(unseen_direct=sorted(new),unseen_admitted=admitted))
    return dict(seed=seed,depth=measured['depth'],circuits=len(measured['members']),pilot_shots=measured['pilot_shots'],
                final_shots=sum(hist.values()),direct_observed=len(hist),direct_outside_retained=len(set(hist)-known),
                unseen_observed=len(new),unseen_admitted=len(admitted),pool_D=len(pool),final_D=len(final),
                HCI_CEN2_Ha=control,energy_Ha=sol['energy_Ha'],gain_mHa=1000*(control-sol['energy_Ha']),
                unseen_ablation_mHa=1000*(e_without-sol['energy_Ha']),residual_Ha=sol['independent_residual_Ha'])

def main():
    old = OUT.parent/'h12-cas-raacs'/'analysis/1.8/classical'
    sol,ids = solve('classical',classical)
    with np.load(old/'CEN2.npz') as z:
        assert np.array_equal(ids,z['ids'])
    control = sol['energy_Ha']
    assert abs(control-json.loads((old/'result.json').read_text())['results'][0]['energy_Ha'])<1e-9
    pending=set(SEEDS)
    rows=[]
    while pending:
        ready=[s for s in sorted(pending) if (OUT/'trials/1.8'/str(s)/'readout.json').exists()]
        for s in ready:
            row=evaluate(s,control)
            print('RESULT',s,row['unseen_admitted'],row['gain_mHa'],flush=True)
            rows.append(row)
            tmp=OUT/'results.tmp'
            with tmp.open('w') as f:
                writer=csv.DictWriter(f,fieldnames=row)
                writer.writeheader()
                writer.writerows(sorted(rows,key=lambda r:r['seed']))
            tmp.replace(OUT/'results.csv')
            pending.remove(s)
        if pending and not ready:
            time.sleep(5)

if __name__=='__main__':
    main()
