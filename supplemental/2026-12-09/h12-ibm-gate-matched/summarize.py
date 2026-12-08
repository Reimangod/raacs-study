"""Aggregate paired blocks; all energies use a fixed 20,000-determinant CI."""
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean, stdev

HERE=Path(__file__).resolve().parent
METHODS={'raacs':'RAACS','adapt':'ADAPT-QSCI','hf':'HF対照','fold':'ゲート追加RAACS'}
FIELDS=('gain_mHa','drop_cost_mHa','drop_spin_bundles_cost_mHa','HCI_unseen','HCI_unseen_admitted',
        'outside_retained','valid_shots','valid_unique','observed_outside_ideal_support',
        'unseen_admitted_outside_ideal_support','unseen_reintroduced_by_spin_completion')

def load_cases(folder):
    combined=folder/'energies.json'
    if combined.is_file():
        data=json.loads(combined.read_text())
    else:
        blocks=[json.loads(file.read_text()) for file in sorted(folder.glob('energies-*.json'))]
        if not blocks:
            raise FileNotFoundError(combined)
        data={k:v for k,v in blocks[0].items() if k!='rows'}
        assert all({k:v for k,v in x.items() if k!='rows'}==data for x in blocks)
        data['rows']=[x for block in blocks for x in block['rows']]
    rows={}
    for row in data['rows']:
        key=(row['seed'],row['method'])
        assert key not in rows and row['final_determinants']==20000 and row['shots']==16384
        rows[key]=row
    assert set(rows)=={(s,m) for s in range(7000,7006) for m in METHODS}
    if not combined.is_file():
        combined.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
        with (folder/'energies.csv').open('w') as handle:
            writer=csv.DictWriter(handle,fieldnames=list(data['rows'][0]))
            writer.writeheader()
            writer.writerows(data['rows'])
    return data,rows

def summarize():
    live=HERE/'live'
    data,rows=load_cases(live)
    _,ideal=load_cases(HERE/'ideal-live')
    assert data['mode']=='live' and data['qpu_seconds']>0
    pre=json.loads((live/'preflight.json').read_text())
    assert set(METHODS)=={x['method'] for x in pre['entries']} and pre['shots']==393216
    tables=[]
    for k,m in METHODS.items():
        one=[x for (_,method),x in rows.items() if method==k]
        sim=[x for (_,method),x in ideal.items() if method==k]
        resources=[r for r in pre['entries'] if r['method']==k]
        assert len(one)==len(sim)==6
        tables.append(dict(method=k,mean_energy_Ha=mean(x['energy_Ha'] for x in one),
            **{f'mean_{field}':mean(x[field] for x in one) for field in FIELDS},
            total_unseen_admitted=sum(x['HCI_unseen_admitted'] for x in one),
            distinct_unseen_admitted_across_blocks=len({d for x in one for d in x['unseen_admitted_ids']}),
            gain_mHa_sd=stdev(x['gain_mHa'] for x in one),
            mean_ideal_gain_mHa=mean(x['gain_mHa'] for x in sim),
            max_native_2q=max(x['gate_count'] for x in resources),
            max_native_2q_depth=max(x['depth'] for x in resources),
            weighted_mean_native_2q=sum(x['shots']*x['gate_count'] for x in resources)/98304))
    paired=[]
    for seed in range(7000,7006):
        r=rows[seed,'raacs']
        a=rows[seed,'adapt']
        f=rows[seed,'fold']
        h=rows[seed,'hf']
        paired.append(dict(seed=seed,RAACS_over_ADAPT_mHa=r['gain_mHa']-a['gain_mHa'],
            RAACS_over_HF_mHa=r['gain_mHa']-h['gain_mHa'],
            RAACS_over_folded_mHa=r['gain_mHa']-f['gain_mHa'],
            RAACS_HCI_unseen_admitted=r['HCI_unseen_admitted'],RAACS_HCI_unseen_drop_mHa=r['drop_cost_mHa']))
    for name,table in [('means.csv',tables),('paired-differences.csv',paired)]:
        with (live/name).open('w') as handle:
            writer=csv.DictWriter(handle,fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    print(f"{pre['backend']}, actual QPU {data['qpu_seconds']:.3f}s")
    for row in tables:
        print(row)
    for row in paired:
        print(row)

if __name__=='__main__':
    summarize()
