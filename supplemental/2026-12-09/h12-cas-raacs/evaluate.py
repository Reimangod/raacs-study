"""Apply the existing HCI/CEN2 comparison and direct-observation novelty audit."""
import os
for var in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[var]="1"
import json,sys,csv,time
from pathlib import Path
from itertools import combinations
from statistics import mean
import numpy as np
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1]
sys.path.insert(0,str(ROOT/'work/raacs-validation-20261201'))
from qualification import OUTPUT,write
import qre_inputs
import qre_classical_pool_controls as controls
from qre_candidate_selection import pack
from qre_sparse_ci import occupation_key

def run(d):
    case='H12_R'+d
    controls.CASE=case
    controls.QBASE=qre_inputs.BASE=OUTPUT/('qre-full-workflow-v1' if d=='1.8' else 'h12-two-bonds-a100-v1/classical')
    ev=controls.Evaluator(OUT/'analysis'/d)
    with np.load(ROOT/f'outputs/h12-aic-20261209/bundle/space-{d}.npz') as z:
        C=z['classical'];assert np.array_equal(z['B'],ev.B) and len(C)==30000
    reference=np.load(qre_inputs.BASE/'inputs'/case/'reference.npz')['ids']
    assert set(reference)<=set(ev.B)
    fixed=set(map(int,ev.B));known=fixed|set(C)
    sec=ev.sector;a=np.zeros_like(sec);b=a.copy()
    for i in range(12):
        a|=((sec>>(23-2*i))&1)<<i;b|=((sec>>(22-2*i))&1)<<i
    labels=((a|b)<<12)|(a&b);scored_groups=set(labels[ev.hci>0])
    def fragments(x):
        bits=[1<<i for i in range(24) if (int(x)>>i)&1]
        return (int(x)^p^q for p,q in combinations(bits,2))
    checked={s for x in fixed for s in fragments(x)}
    def unseen(x):
        key=labels[np.searchsorted(sec,x)]
        return x not in known and key not in scored_groups and not any(s in checked for s in fragments(x))
    def solve(label,pool):
        record=ev.evaluate(label,pool,rules=('CEN2',))['results'][0]
        with np.load(ev.output/label/'CEN2.npz') as z: ids=set(map(int,z['ids']))
        assert record['D']==len(ids)==20000 and fixed<=ids
        return record,ids
    control,_=solve('classical',C)
    expected=json.loads((ROOT/f'outputs/h12-aic-20261209/cpu-{d}.json').read_text())['reference']
    assert abs(control['energy_Ha']-expected['energy_Ha'])<1e-8
    def extend(ids,hist):
        if not ids:return C
        groups=controls.complete_groups(ids,12)
        qp,_=pack(groups,{x:hist[x] for x in ids},30000)
        return np.union1d(C,qp)
    rows=[]
    for seed in (7000,7001,7002):
        file=OUT/'trials'/d/str(seed)/'readout.json'
        deadline=time.monotonic()+2400
        while not file.exists() and time.monotonic()<deadline:time.sleep(2)
        trial=json.loads(file.read_text())
        obs={int(x):n for x,n in trial['counts'].items()};outside=set(obs)-known
        new={x for x in outside if unseen(x)}
        pool=extend(set(obs)-fixed,obs)
        sol,ids=solve(str(seed)+'-all',pool)
        reduced=extend(set(obs)-fixed-new,obs)
        if np.array_equal(pool,reduced):re=sol
        else:re,_=solve(str(seed)+'-without-unseen',reduced)
        admitted=sorted(new&ids)
        write(OUT/'trials'/d/str(seed)/'novelty.json',dict(hci_unseen_observed=sorted(new),
             hci_unseen_observed_admitted=admitted,outside_retained_observed_admitted=sorted(outside&ids)))
        row=dict(distance_A=d,seed=seed,energy_Ha=sol['energy_Ha'],HCI_CEN2_Ha=control['energy_Ha'],
                 gain_mHa=1000*(control['energy_Ha']-sol['energy_Ha']),direct=len(obs),outside_retained=len(outside),
                 unseen=len(new),unseen_admitted=len(admitted),outside_retained_admitted=len(outside&ids),
                 unseen_marginal_mHa=1000*(re['energy_Ha']-sol['energy_Ha']),final_D=sol['D'],
                 pilot_shots=trial['pilot_shots'],final_shots=sum(obs.values()),depth=trial['depth'],n_circuits=len(trial['members']),
                 construction_cpu_s=trial['cpu_seconds'],verification_residual=sol['independent_residual_Ha'])
        rows.append(row);print('RESULT',row,flush=True)
    with (OUT/f'trials-{d}.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':
    if '--cpu60' in sys.argv[2:]:OUT=OUT/'cpu60'
    run(sys.argv[1])
