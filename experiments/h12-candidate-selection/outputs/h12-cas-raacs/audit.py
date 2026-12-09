"""Validate reported direct novelty by exhaustive distance to all protected determinants."""
import json,csv,hashlib
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parent; root=p.parent; old=root/'raacs-validation-2026-12-01'
audit=[]
for d in ('1.2','1.8'):
    refbase=old/('qre-full-workflow-v1' if d=='1.8' else 'h12-two-bonds-a100-v1/classical')
    case='H12_R'+d
    reference=refbase/'inputs'/case/'reference.npz'
    with np.load(reference) as data:ref=data['ids']
    with np.load(refbase/'baseline'/case/'baseline.npz') as data:
        B=data['ids'];sec=data['sector_ids'];score=data['hci']
    raw=sec[score>0]
    def occupancy_codes(values):
        a=np.zeros_like(values);b=a.copy()
        for i in range(12):
            a|=(values>>(23-2*i)&1)<<i;b|=(values>>(22-2*i)&1)<<i
        return (a|b)*4096+(a&b)
    ranked=np.unique(occupancy_codes(raw))
    with np.load(root/f'h12-aic-20261209/bundle/space-{d}.npz') as space:
        C=space['classical'];assert np.array_equal(B,space['B'])
    assert len(C)==30000 and set(ref)<=set(B)
    for location in (p,p/'cpu60'):
        with (location/f'trials-{d}.csv').open() as f:rows=list(csv.DictReader(f))
        for row in rows:
            seed=row['seed'];folder=location/'trials'/d/seed
            observed=json.loads((folder/'readout.json').read_text())
            assert observed['reference_sha256']==hashlib.sha256(reference.read_bytes()).hexdigest()
            assert sum(observed['counts'].values())==10000
            ids=np.array(list(map(int,observed['counts'])),np.int64)
            cand=np.setdiff1d(ids,np.union1d(C,B))
            cand=cand[~np.isin(occupancy_codes(cand),ranked)]
            untested=[int(x) for x in cand if np.bitwise_count(B^x).min()>4]
            checked=json.loads((folder/'novelty.json').read_text())
            assert sorted(untested)==checked['hci_unseen_observed']
            with np.load(location/'analysis'/d/(seed+'-all')/'CEN2.npz') as z: final=z['ids']
            chosen=np.intersect1d(final,untested).astype(int).tolist()
            assert len(final)==20000 and chosen==checked['hci_unseen_observed_admitted'] and len(chosen)==int(row['unseen_admitted'])
            result=json.loads((location/'analysis'/d/(seed+'-all')/'result.json').read_text())['results'][0]
            assert abs(result['energy_Ha']-float(row['energy_Ha']))<1e-12
            assert result['independent_residual_Ha']<1e-7 and abs(result['spin_square'])<1e-8
            audit.append(dict(case=case,seed=seed,condition='cpu60' if location!=p else '8-stage',unseen_verified=len(untested),
                              admitted_verified=len(chosen),independent_residual_Ha=result['independent_residual_Ha']))
(p/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
print('PASS',len(audit),'matched final spaces')
