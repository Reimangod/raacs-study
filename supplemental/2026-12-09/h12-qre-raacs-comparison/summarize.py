import csv,json,statistics
from pathlib import Path
here=Path(__file__).resolve().parent
summary=[]
for d in ('1.2','1.8'):
    base=json.loads((here.parent/f'h12-aic-20261209/cpu-{d}.json').read_text())
    control=base['reference']['energy_Ha']
    cols=['energy_Ha','gain_mHa','direct','outside_retained','direct_HCI_unseen','direct_HCI_unseen_admitted',
          'direct_outside_retained_admitted','admitted_outside_retained_with_spin_completion','unseen_only_gain_mHa','unseen_marginal_gain_mHa']
    def emit(label,rows):
        means={k:statistics.mean(float(r[k]) for r in rows) if all(r.get(k) not in (None,'') for r in rows) else None for k in cols}
        summary.append(dict(distance_A=d,method=label,n=len(rows),**means,min_gain_mHa=min(float(r['gain_mHa']) for r in rows),max_gain_mHa=max(float(r['gain_mHa']) for r in rows)))
    emit('HCI+CEN2',[dict(energy_Ha=control,gain_mHa=0)])
    raacs=[]
    for r in base['rows']:
        u=r['results']['pool_outside'];raw=set(r['new_direct_ids']['hci_unseen'])
        raacs.append(dict(energy_Ha=u['energy_Ha'],gain_mHa=u['gain_mHa'],direct=r['direct'],outside_retained=r['direct']-r['in_retained'],
            direct_HCI_unseen=len(raw),direct_HCI_unseen_admitted=len(raw.intersection(u['admitted_direct'])),direct_outside_retained_admitted=len(u['admitted_direct']),
            admitted_outside_retained_with_spin_completion=len(u['adopted_extra']),unseen_only_gain_mHa=r['results']['hci_unseen']['gain_mHa'],unseen_marginal_gain_mHa=r['hci_unseen_marginal_gain_mHa']))
    emit('RAACS+CEN2 10000',raacs)
    with (here/f'qre-{d}.csv').open() as f:rows=list(csv.DictReader(f))
    assert len(rows)==42
    for rule in ('EN','CEN2'):
        for exact in (False,True):
            emit('QRE+'+rule+(' exact' if exact else ' 10000'),[r for r in rows if r['rule']==rule and (r['seed']=='exact')==exact])
    with (here/f'hf-input-qre-{d}.csv').open() as f:hfrows=list(csv.DictReader(f))
    for exact in (False,True):
        emit('HF-input QRE+CEN2'+(' exact' if exact else ' 10000'),[r for r in hfrows if r['rule']=='CEN2' and (r['seed']=='exact')==exact])
with (here/'summary.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
for r in summary:
    print(r['distance_A'],r['method'],*(round(float(r[k]),4) if r.get(k)!=None else '-' for k in cols+['min_gain_mHa','max_gain_mHa']))
