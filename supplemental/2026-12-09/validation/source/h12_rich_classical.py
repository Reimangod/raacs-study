"""Does RAACS still add value once all directly coupled classical candidates are available?"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import hashlib
import json
import time
import numpy as np
from qualification import ROOT,OUTPUT,write
from h12_raacs_proposals import BASE as RBASE, MODES, SEEDS
from qre_classical_pool_controls import BASE as CBASE, Evaluator, complete_groups

BASE=OUTPUT/'h12-rich-classical-v1'


def main():
    protocol=dict(modes=MODES,seeds=SEEDS,source='independent final observed configurations, spin completed',
        classical_pool='all directly HCI-connected candidates, spin completed;308934',
        final_D=20000,protected_baseline_D=14463,rule='CEN2',
        scope='postprocessing the same40sources; not40additional independent constructions',
        resource_matching=False,source_sha256=hashlib.sha256((ROOT/'h12_rich_classical.py').read_bytes()).hexdigest())
    path=BASE/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==json.loads(json.dumps(protocol))
    else:write(path,protocol)
    with np.load(CBASE/'runs/pool-all-direct/scores.npz') as z:classical=z['ids']
    old=json.loads((CBASE/'runs/pool-all-direct/result.json').read_text())
    oldrow=next(r for r in old['results'] if r['rule']=='CEN2')
    ev=Evaluator(BASE/'ci');known=set(map(int,ev.B))|set(map(int,classical));rows=[]
    for mode in MODES:
        for seed in SEEDS:
            output=BASE/'runs'/mode/str(seed)/'result.json'
            if output.exists():rows.append(json.loads(output.read_text()));continue
            source=RBASE/'runs'/mode/str(seed)
            if not (source/'result.json').exists():continue
            observed=json.loads((source/'observations.json').read_text())['final_counts']
            groups=complete_groups(map(int,observed),12)
            exclusive=np.array(sorted(set(x for ids in groups.values() for x in ids)-known),np.int64)
            if len(exclusive):
                value=ev.evaluate(f'{mode}-{seed}',np.union1d(classical,exclusive),rules=('CEN2',))
                r=value['results'][0]
                with np.load(BASE/'ci'/f'{mode}-{seed}'/'CEN2.npz') as z:chosen=z['ids']
                selected=len(np.intersect1d(chosen,exclusive));reused=False
            else:r=dict(oldrow);selected=0;reused=True
            row=dict(mode=mode,seed=seed,exclusive_to_full_direct_pool_D=len(exclusive),
                selected_exclusive_D=selected,**r,
                improvement_over_rich_classical_mHa=1000*(oldrow['energy_Ha']-r['energy_Ha']),
                exact_identical_pool_reuse=reused,
                source_sha256=hashlib.sha256((source/'result.json').read_bytes()).hexdigest())
            write(output,row);rows.append(row)
            print(json.dumps(row),flush=True)
    write(BASE/'terminal.json',dict(status='COMPLETED' if len(rows)==40 else 'PARTIAL',completed=len(rows),expected=40,results=rows))


if __name__=='__main__':main()
