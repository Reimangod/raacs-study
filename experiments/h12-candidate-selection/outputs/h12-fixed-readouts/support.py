"""Audit how often the fixed circuits can directly sample an HCI-uninspected determinant."""
import sys
from pathlib import Path
from functools import lru_cache
import json
OUT = Path(__file__).resolve().parent
original = OUT.parent/'h12-cas-raacs'
sys.path.insert(0,str(original))
import build
import numpy as np
qre = build.qre_inputs
qre.BASE = build.initial_dir('1.8')
case = 'H12_R1.8'
_,_,_,ref,c = qre.load(case)
with np.load(qre.BASE/'baseline'/case/'baseline.npz') as f:
    b = f['ids']
    scored = f['sector_ids'][f['hci']>0]
with np.load(OUT.parent/'h12-aic-20261209/bundle/space-1.8.npz') as f:
    known = set(b)|set(f['classical'])
def labels(ids):
    a = np.zeros_like(ids); beta = a.copy()
    for i in range(12):
        a |= ((ids>>(23-2*i))&1)<<i
        beta |= ((ids>>(22-2*i))&1)<<i
    return ((a|beta)<<12)|(a&beta)
tested_labels = set(labels(scored))
@lru_cache(None)
def uninspected(x):
    return x not in known and labels(np.array([x]))[0] not in tested_labels and np.bitwise_count(b^x).min()>4

report = {}
for bank in (7000,7001,7002):
    trial = json.loads((original/'trials/1.8'/str(bank)/'readout.json').read_text())
    journal = build.CASJournal(ref,c.astype(complex),str(bank))
    log_miss = {}
    log_no_unseen = 0.
    expected_shots = 0.
    for member in trial['members']:
        ids,amps = journal.distribution(member['actions'])
        prob=abs(amps)**2
        prob/=prob.sum()
        keep = np.array([uninspected(int(x)) for x in ids])
        pnew = prob[keep]
        expected_shots += member['shots']*float(pnew.sum())
        log_no_unseen += member['shots']*np.log1p(-float(pnew.sum()))
        for x,lp in zip(ids[keep],member['shots']*np.log1p(-pnew)):
            log_miss[int(x)] = log_miss.get(int(x),0.) + float(lp)
    report[bank] = dict(expected_unseen_distinct_direct=float(sum(-np.expm1(v) for v in log_miss.values())),
                        expected_unseen_shots=expected_shots,
                        probability_any_unseen_direct=float(-np.expm1(log_no_unseen)))
(OUT/'support.json').write_text(json.dumps(report,indent=2)+'\n')
print(report)
