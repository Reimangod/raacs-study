"""Re-read the last completed native bank at or before 60 construction CPU seconds."""
import sys,json,time
from collections import Counter
from pathlib import Path
from build import OUT,initial_dir,qre_inputs,CASJournal,circuit_id,np,write
d=sys.argv[1];qre_inputs.BASE=initial_dir(d)
m,h,g,ref,co=qre_inputs.load('H12_R'+d)
for seed in (7000,7001,7002):
    primary=OUT/'trials'/d/str(seed)
    file=primary/'readout.json'
    deadline=time.monotonic()+2400
    while not file.exists() and time.monotonic()<deadline:time.sleep(2)
    full=json.loads(file.read_text())
    best=max((x for p in (primary/'stages').glob('*.json') if (x:=json.loads(p.read_text())).get('completed') and x['construction_CPU_seconds']<=60),key=lambda x:x['depth'])
    actions={circuit_id(m,row['actions']):row['actions'] for row in json.loads((primary/'pilot.json').read_text())}
    members=sorted(best['best_bank_ids']);counts=Counter();record=[]
    simulator=CASJournal(ref,co,'final-cpu-checkpoint')
    for k,cid in enumerate(members):
        acts=actions[cid];ids,amp=simulator.distribution(acts)
        n=10000//len(members)+(k<10000%len(members));p=abs(amp)**2;cdf=np.cumsum(p/p.sum());cdf[-1]=1.
        samples=ids[np.searchsorted(cdf,np.random.default_rng(np.random.SeedSequence([805121,seed,k])).random(n),side='right')]
        counts.update(map(int,samples));record.append(dict(actions=acts,shots=n))
    assert sum(counts.values())==10000
    write(OUT/'cpu60'/'trials'/d/str(seed)/'readout.json',dict(distance=d,seed=seed,counts=dict(counts),
          members=record,pilot_shots=best['pilot_used'],depth=best['depth'],cpu_seconds=best['construction_CPU_seconds'],
          final_shots=10000,reference_sha256=full['reference_sha256']))
    print(d,seed,best['depth'],flush=True)
