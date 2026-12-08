"""Check each raw readout, HCI novelty, selected IDs, and published energy against the saved inputs."""
import csv
from itertools import combinations
import json
from collections import Counter
from pathlib import Path
import hashlib
import sys
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'h12-cas-raacs'))
import build
import numpy as np
from qre_sparse_ci import occupation_key

case='H12_R1.8'
q=build.qre_inputs
q.BASE=build.initial_dir('1.8')
m,h,g,ref,c=q.load(case)
with np.load(OUT.parent/'h12-aic-20261209/bundle/space-1.8.npz') as z:
    B=z['B'];classical=z['classical']
with np.load(q.BASE/'baseline'/case/'baseline.npz') as z:
    assert np.array_equal(B,z['ids'])
    scored=z['sector_ids'][z['hci']>0]
    sector=z['sector_ids']
def fragments(x):
    bits=[1<<i for i in range(24) if (x>>i)&1]
    return (x^a^b for a,b in combinations(bits,2))
tested={f for x in B for f in fragments(int(x))}
groups={occupation_key(int(x),12)[:2] for x in scored}
known=set(B)|set(classical)
rows=list(csv.DictReader((OUT/'results.csv').open()))
assert len(rows)==20 and len({r['seed'] for r in rows})==20
checks=[]
for row in rows:
    s=int(row['seed'])
    folder=OUT/'trials/1.8'/str(s)
    readout=json.loads((folder/'readout.json').read_text())
    amps=build.CASJournal(ref,c.astype(complex),str(s))
    counts=Counter()
    for i,member in enumerate(readout['members']):
        ids,a=amps.distribution(member['actions'])
        p=abs(a)**2;cdf=np.cumsum(p/p.sum());cdf[-1]=1
        rng=np.random.default_rng(np.random.SeedSequence([805121,s,i]))
        counts.update(map(int,ids[np.searchsorted(cdf,rng.random(member['shots']),side='right')]))
    assert counts=={int(k):v for k,v in readout['counts'].items()}
    assert np.array_equal(sorted(counts),sector[np.searchsorted(sector,sorted(counts))])
    new={x for x in set(counts)-known if occupation_key(x,12)[:2] not in groups and not any(f in tested for f in fragments(x))}
    with np.load(OUT/'ci'/str(s)/'CEN2.npz') as z:final=z['ids']
    novelty=json.loads((folder/'novelty.json').read_text())
    admitted=new.intersection(final)
    assert sorted(new)==novelty['unseen_direct'] and sorted(admitted)==novelty['unseen_admitted']
    assert len(new)==int(row['unseen_observed']) and len(admitted)==int(row['unseen_admitted'])
    assert len(np.unique(final))==20000 and set(B)<=set(final)
    result=json.loads((OUT/'ci'/str(s)/'result.json').read_text())['results'][0]
    assert abs(float(row['energy_Ha'])-result['energy_Ha'])<1e-12 and result['independent_residual_Ha']<1e-7
    assert abs(float(row['gain_mHa'])-1000*(float(row['HCI_CEN2_Ha'])-result['energy_Ha']))<1e-9
    actions=sorted(json.dumps(x['actions'],sort_keys=True) for x in readout['members'])
    checks.append(dict(seed=s,admitted_ids=sorted(admitted),bank_hash=hashlib.sha256(json.dumps(actions).encode()).hexdigest()))
build.write(OUT/'audit.json',dict(verified=len(checks),distinct_banks=len({x['bank_hash'] for x in checks}),runs=checks))
print('All banks verified.')
