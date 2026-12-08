"""Resample only the final circuit measurements of the three saved H12 banks."""
from pathlib import Path
from functools import lru_cache
from collections import Counter
import sys
import hashlib
import json
import csv
import os

for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[name] = '1'
import numpy as np
from scipy.sparse.linalg import eigsh

OUT = Path(__file__).resolve().parent
previous = OUT.parent / 'h12-cas-raacs'
sys.path.insert(0, str(previous))
import build
from build import qre_inputs
import qre_classical_pool_controls as controls
from qre_candidate_selection import pack
from qre_sparse_ci import occupation_groups, singlet_basis

case = 'H12_R1.8'
qre_inputs.BASE = controls.QBASE = build.initial_dir('1.8')
ev = controls.Evaluator(OUT)
meta, h, g, ref, coeff = qre_inputs.load(case)
reference_hash = hashlib.sha256((qre_inputs.BASE/'inputs'/case/'reference.npz').read_bytes()).hexdigest()
with np.load(OUT.parent/'h12-aic-20261209/bundle/space-1.8.npz') as saved:
    classical = saved['classical']
    assert np.array_equal(saved['B'],ev.B) and len(classical)==30000
protected = set(ev.B)
known = protected | set(classical)
assert set(ref)<=protected and len(ref)==798 and len(protected)==14463
def codes(ids):
    a = np.zeros_like(ids)
    b = a.copy()
    for i in range(12):
        a |= ((ids>>(23-2*i))&1)<<i
        b |= ((ids>>(22-2*i))&1)<<i
    return ((a|b)<<12)|(a&b)
ranked = set(codes(ev.sector[ev.hci>0]))
@lru_cache(None)
def unseen(x):
    return (x not in known and int(codes(np.array([x]))[0]) not in ranked
            and not np.any(np.bitwise_count(ev.B ^ x)<=4))

old_rows = {int(row['seed']):row for row in csv.DictReader((previous/'trials-1.8.csv').open())}
finals = {}
measurements = {}
def select(pool):
    score = ev.scores(pool)['CEN2']
    extra,_ = pack(occupation_groups(pool,12),dict(zip(pool,score)),20000-len(protected),exact=True)
    final = np.union1d(ev.B,extra)
    assert len(final)==20000 and protected<=set(final)
    return final

finals['control'] = select(classical)
def verify_previous(label,final):
    with np.load(previous/'analysis'/'1.8'/label/'CEN2.npz') as old:
        assert np.array_equal(final,old['ids'])
verify_previous('classical',finals['control'])
metadata = {}
for bank in (7000,7001,7002):
    readout_file = previous/'trials'/'1.8'/str(bank)/'readout.json'
    old = json.loads(readout_file.read_text())
    assert old['reference_sha256']==reference_hash and old['depth']==8 and len(old['members'])==4
    metadata[str(bank)] = dict(file_sha256=hashlib.sha256(readout_file.read_bytes()).hexdigest(),
                               pilot_shots=old['pilot_shots'],reference_sha256=reference_hash)
    journal = build.CASJournal(ref,coeff.astype(complex),str(bank))
    distributions = []
    for member in old['members']:
        ids,amps = journal.distribution(member['actions'])
        assert member['shots']==2500 and len(ids)==member['support']
        prob = abs(amps)**2
        cdf = np.cumsum(prob/prob.sum())
        cdf[-1] = 1.
        distributions.append((ids,cdf))
    for rep in range(11):
        hist = Counter()
        for j,(ids,cdf) in enumerate(distributions):
            key = [805121,bank,j] if rep==0 else [805122,bank,rep,j]
            rng = np.random.default_rng(np.random.SeedSequence(key))
            hist.update(map(int,ids[np.searchsorted(cdf,rng.random(2500),side='right')]))
        assert sum(hist.values())==10000
        if rep==0:
            assert {int(k):v for k,v in old['counts'].items()}==hist
        raw = np.array(sorted(hist),dtype=np.int64)
        assert np.array_equal(raw, ev.sector[np.searchsorted(ev.sector,raw)])
        external = set(hist)-protected
        bundles = controls.complete_groups(external,12)
        quantum,_ = pack(bundles,hist,30000)
        final = select(np.union1d(classical,quantum))
        if rep==0:
            verify_previous(str(bank)+'-all',final)
        new = np.array([x for x in raw if unseen(int(x))],dtype=np.int64)
        admitted = np.intersect1d(final,new)
        finals[bank,rep] = final
        measurements[bank,rep] = dict(direct=len(raw),unseen_observed=len(new),unseen_admitted=len(admitted))
        np.savez_compressed(OUT/f'{bank}-{rep:02d}.npz',observed=raw,counts=[hist[x] for x in raw],
                            quantum_pool=quantum,final=final,unseen=new,admitted=admitted)
        print('selected',bank,rep,len(new),len(admitted),flush=True)
(OUT/'frozen-inputs.json').write_text(json.dumps(metadata,indent=2)+'\n')
universe = np.unique(np.concatenate(list(finals.values())))
H = ev.ci.matrix(universe).tocsr()
Q = singlet_basis(universe,12)
def solve(final):
    ix = np.searchsorted(universe,final)
    ham = H[ix][:,ix]
    q = Q[ix]
    q = q[:,np.unique(q.indices)]
    A = (q.T@(ham@q)).tocsr()
    w,v = eigsh(A,k=1,which='SA',tol=1e-11,ncv=48,v0=np.random.default_rng(76251).normal(size=A.shape[0]))
    E = float(w[0])
    c = q@v[:,0]
    assert np.linalg.norm(ham@c-E*c)<1e-8
    residual = float(np.linalg.norm(ev.action.action(final,c,final)-E*c))
    assert residual < 1e-8
    return E,residual

control,_ = solve(finals['control'])
assert abs(control-float(old_rows[7000]['HCI_CEN2_Ha']))<1e-9
rows = []
for (bank,rep),measurement in measurements.items():
    E,residual = solve(finals[bank,rep])
    if rep==0:
        assert abs(E-float(old_rows[bank]['energy_Ha']))<1e-9
        assert measurement['unseen_admitted']==int(old_rows[bank]['unseen_admitted'])
        continue
    row = dict(bank=bank,repeat=rep,shots=10000,final_D=20000,energy_Ha=E,HCI_CEN2_Ha=control,
               gain_mHa=1000*(control-E),**measurement,residual_Ha=residual)
    print('solved',row,flush=True)
    rows.append(row)
with (OUT/'results.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
summary = {}
for name in ('gain_mHa','unseen_admitted','unseen_observed'):
    mat = np.array([[r[name] for r in rows if r['bank']==bank] for bank in (7000,7001,7002)])
    means = mat.mean(axis=1)
    assert mat.shape==(3,10)
    ssb = float(10*np.sum((means-means.mean())**2))
    ssw = float(np.sum((mat-means[:,None])**2))
    within = ssw/27
    between = max(0,ssb/30-(2/3)*within/10)
    summary[name] = dict(means=means.tolist(),sd=mat.std(axis=1,ddof=1).tolist(),min=mat.min(axis=1).tolist(),
                         max=mat.max(axis=1).tolist(),positive=(mat>0).sum(axis=1).tolist(),
                         within_ss=ssw,between_ss=ssb,observed_between_fraction=ssb/(ssw+ssb) if ssw+ssb else None,
                         fixed_bank_noise_adjusted_between_fraction=between/(between+within) if between+within else None)
(OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print('COMPLETE',json.dumps(summary),flush=True)
