"""Check candidate membership, nesting, final selections and direct-identity counts."""
from pathlib import Path
from collections import Counter
import numpy as np
import sys,csv,json
from prepare import OUT,case,qbase,occ,groups,qfinite
from qre_candidate_selection import pack
from qre_sparse_ci import occupation_groups
import qre_inputs
import qre_classical_pool_controls as controls
qre_inputs.BASE=controls.QBASE=qbase
ev=controls.Evaluator(OUT)
rows=list(csv.DictReader((OUT/'results.csv').open()))
assert len(rows)==320 and len(set(r['name'] for r in rows))==320
with np.load(OUT.parent/'h12-aic-20261209/bundle/space-1.8.npz') as z:C=z['classical']
R=OUT.parent/'h12-cas-raacs-new20'
seccode=occ(ev.sector);known=set(ev.B)|set(C)
q_old={r['seed']:r for r in csv.DictReader((OUT.parent/'h12-qre-raacs-comparison/qre-1.8.csv').open()) if r['rule']=='CEN2'}
ra_old={r['seed']:r for r in csv.DictReader((R/'results.csv').open())}
for r in rows:
    key=r['name'];s=r['seed'];arm=r['arm'];source=r['source']
    cand=np.load(OUT/'proposals'/(key+'.npy'))
    final=np.load(OUT/'selected'/(key+'.npy'))
    assert np.isin(ev.B,final).all() and len(set(final))==20000 and len(set(cand))==int(r['K'])
    assert not known.intersection(cand)
    assert len(set(final)-known)==int(r['admitted'])
    if arm=='source':
        if source=='RAACS':
            trial=json.loads((R/'trials/1.8'/s/'readout.json').read_text())
            novel=json.loads((R/'trials/1.8'/s/'novelty.json').read_text())
            direct=set(map(int,trial['counts']))-known-set(novel['unseen_direct'])
            assert len(direct)==int(r['direct_tested_original']) and len(direct.intersection(final))==int(r['direct_tested_in_final'])
            old=ra_old[s]
        else:
            old=q_old[s]
            assert int(old['direct_outside_retained_admitted'])-int(old['direct_HCI_unseen_admitted'])==int(r['direct_tested_in_final'])
        assert abs(float(r['gain_mHa'])-float(old['gain_mHa']))<1e-6
# Independently apply original exact-cardinality packing and per-orbital group keys.
for key in ('RAACS7100','RAACS7100-next','RAACS7100-rand1','QRE8100-matched'):
    cand=np.load(OUT/'proposals'/(key+'.npy'))
    assert np.array_equal(cand,ev.sector[np.isin(seccode,occ(cand))])
    pool=np.union1d(C,cand)
    values=ev.scores(pool)['CEN2']
    ex,_=pack(occupation_groups(pool,12),dict(zip(pool,values)),20000-len(ev.B),exact=True)
    assert np.array_equal(np.union1d(ex,ev.B),np.load(OUT/'selected'/(key+'.npy')))
print('Verified 320 rows, 40 original results, and four independent selections.')
