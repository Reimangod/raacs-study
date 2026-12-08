import csv,json
from statistics import mean
from pathlib import Path

home=Path(__file__).resolve().parent
def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))
prior=read(home.parent/'h12-qre-raacs-comparison/summary.csv')
rows=[]
for distance in ('1.2','1.8'):
    new=read(home/f'trials-{distance}.csv')
    assert len(new)==3 and all(int(r['final_D'])==20000 and int(r['final_shots'])==10000 for r in new)
    def average(key):return mean(float(r[key]) for r in new)
    for label,old_label in [('HF-RAACS','RAACS+CEN2 10000'),('CAS-RAACS',None),('CAS-QRE','QRE+CEN2 10000')]:
        if old_label:
            old=next(r for r in prior if r['distance_A']==distance and r['method']==old_label)
            row=dict(trials=int(old['n']),mean_gain_mHa=float(old['gain_mHa']),mean_energy_Ha=float(old['energy_Ha']),
                     mean_direct=float(old['direct']),mean_unseen=float(old['direct_HCI_unseen']),
                     mean_unseen_admitted=float(old['direct_HCI_unseen_admitted']),mean_unseen_marginal_mHa=float(old['unseen_marginal_gain_mHa']))
        else:
            row=dict(trials=len(new),mean_gain_mHa=average('gain_mHa'),mean_energy_Ha=average('energy_Ha'),mean_direct=average('direct'),
                     mean_unseen=average('unseen'),mean_unseen_admitted=average('unseen_admitted'),mean_unseen_marginal_mHa=average('unseen_marginal_mHa'))
        rows.append(dict(distance_A=distance,method=label,**row));print(rows[-1])
with (home/'summary.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
