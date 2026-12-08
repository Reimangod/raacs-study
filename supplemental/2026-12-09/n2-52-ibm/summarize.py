"""Combine the energy results and compare the three methods within each method of reading."""
from collections import defaultdict
from pathlib import Path
from statistics import mean
import csv
import gzip
import json

HERE=Path(__file__).resolve().parent
LIVE=HERE/'live'
METHODS=('raacs','lucj','hf')
SEEDS=(5201,5202,5203,5204)
CAPS=(256,512,1024)

def read(name):
    path = LIVE / name
    if name == 'counts.json' and not path.is_file():
        with gzip.open(path.with_suffix('.json.gz'), 'rt', encoding='utf-8') as file:
            return json.load(file)
    return json.loads(path.read_text())

def table(name,rows):
    with (LIVE/name).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def summarize():
    pre=read('preflight.json')
    raw=read('counts.json')
    if (LIVE/'analysis.json').is_file():
        rr=read('analysis.json')
    else:
        reports=[read(f'analysis-{s}.json') for s in SEEDS[1:]]
        rr={k:v for k,v in reports[0].items() if k!='rows'}
        assert all(r.get('job_id')==rr.get('job_id') and r['qpu_seconds']==rr['qpu_seconds'] for r in reports)
        assert all(all(abs(r['HCI_plus_CEN2_Ha'][str(d)]-rr['HCI_plus_CEN2_Ha'][str(d)])<1e-9 for d in CAPS) for r in reports)
        first=[r for r in read('analysis-progress.json') if r['block']==SEEDS[0]]
        assert len(first)==len(CAPS)*len(METHODS)
        rr['rows']=first+[r for report in reports for r in report['rows']]
        (LIVE/'analysis.json').write_text(json.dumps(rr,indent=2)+'\n')
        table('energies.csv',rr['rows'])
    assert raw.get('job_id')==rr.get('job_id') and raw['qpu_seconds']==rr['qpu_seconds']
    if (LIVE/'sqd.json').is_file():
        sqd=read('sqd.json')['rows']
    else:
        packs=[read(f'sqd-{k}.json') for k in METHODS]
        assert all(s.get('job_id')==raw.get('job_id') for s in packs)
        sqd=[r for x in packs for r in x['rows']]
    assert { (r['block'],r['method']) for r in sqd}=={(s,m) for s in SEEDS for m in METHODS}
    assert len(rr['rows'])==len(SEEDS)*len(METHODS)*len(CAPS)
    qpu=raw['qpu_seconds']
    total=qpu+pre['previous_H12_seconds']
    assert sum(r['shots'] for r in pre['entries'])==sum(sum(n['counts'].values()) for n in raw['rows'])
    print('backend',raw['backend'],'QPU',qpu,'combined H12',total, 'shots',pre['shots'])
    c_all=[]
    s_all=[]
    for method in METHODS:
        pubs=[r for r in pre['entries'] if r['method']==method]
        s=[r for r in sqd if r['method']==method]
        n=sum(p['shots'] for p in pubs)
        s_all.append(dict(method=method,mean_D=mean(x['D'] for x in s),mean_error_mHa=mean(x['error_to_published_SHCI_mHa'] for x in s),
                          mean_energy_Ha=mean(x['energy_Ha'] for x in s),mean_spin_square=mean(x['spin_square'] for x in s)))
        for cap in CAPS:
            a=[r for r in rr['rows'] if r['method']==method and r['D']==cap]
            assert len(a)==4 and all(r['ritz_residual_Ha']<1e-8 for r in a)
            b=dict(method=method,final_D=cap,raw_shots_per_block=n//4,
                   weighted_native_2q=sum(r['native_2q']*r['shots'] for r in pubs)/n,
                   max_native_2q_depth=max(r['native_2q_depth'] for r in pubs),
                   mean_valid_shots=mean(r['valid_shots'] for r in a),mean_valid_unique=mean(r['distinct_valid'] for r in a),
                   mean_energy_Ha=mean(r['energy_Ha'] for r in a),mean_error_mHa=mean(r['energy_error_to_published_SHCI_mHa'] for r in a),
                   mean_gain_mHa=mean(r['delta_mHa'] for r in a),
                   mean_unseen_direct=mean(r['direct_HCI_unseen'] for r in a),
                   adopted_unseen_sum=sum(r['adopted_HCI_unseen'] for r in a),
                   mean_drop_unseen_mHa=mean(r['drop_HCI_unseen_groups_mHa'] for r in a) if cap==1024 else None,
                   raw_QSCI_mean_D=mean(r['qsci_D'] for r in a),
                   raw_QSCI_mean_error_mHa=mean(1000*(r['qsci_energy_Ha']-rr['published_SHCI_Ha']) for r in a))
            c_all.append(b)
            if cap==1024:print(b)
    for s in s_all:print('SQD',s)
    table('cen2-means.csv',c_all)
    table('sqd-means.csv',s_all)
    table('sqd-all.csv',sqd)

if __name__=='__main__':
    summarize()
