"""Postprocess old fixed circuits with the new common total spin-complete cap."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,csv,hashlib
import numpy as np
from collections import defaultdict
from qualification import OUTPUT,physical,write
from spin_budget import Cache
from classical_controls import strip
from readout_crosscheck import counts_from_journal


def main():
    out=OUTPUT/'spin-budget-crossreadout';out.mkdir(exist_ok=True)
    refs={r['case']:r['reference_energy_Ha'] for r in json.loads((OUTPUT/'qualification/summary.json').read_text())['cases']}
    sources=[]
    for case in ('BeH2_R2.5','H6_R2.2'):
        for seed in range(120410,120420):
            for space in ('product','raw'):
                sources.append((case,'RAACS-'+space+'-aligned',seed,OUTPUT/'runs'/f'phase3-{space}-D64-both'/case/str(seed),'raacs'))
            for method in ('adapt-qsci','hf-separated-exact2'):
                sources.append((case,method+'-Ns1024',seed,OUTPUT/'adapt-controls/runs'/method/case/f'Ns1024-D64-{seed}','adapt'))
    rows=[];caches={};audits=[];details=[]
    for case,method,seed,folder,kind in sources:
        result=json.loads((folder/'result.json').read_text())
        if kind=='raacs':
            counts=counts_from_journal(folder);probs={}
            for member in result['members']:
                for x,p in zip(member['probability_ids'],member['probability_values']):probs[int(x)]=probs.get(int(x),0.)+p/len(result['members'])
            cost=result['costs']['all_model_CNOT_applications']
        else:
            counts={int(x):int(v) for x,v in json.loads((folder/'samples/independent-final.json').read_text())['counts'].items()}
            with np.load(folder/'final-state.npz',allow_pickle=False) as data:state=data['state'];probs={int(x):float(abs(state[x])**2) for x in np.flatnonzero(abs(state)**2>1e-24)}
            cost=result['total_CNOT_applications']
        if sum(counts.values())+result['pilot_model_shots']!=100000:raise RuntimeError('Budget mismatch')
        if case not in caches:
            m,h,g=physical(case);caches[case]=Cache(m,h,g)
        for cap in (16,32,64,128):
            for exact,weights in ((False,counts),(True,probs)):
                sol,info=caches[case].evaluate(weights,cap,exact)
                if sol['energy_Ha']<refs[case]-1e-8 or sol['actual_d']>cap:raise RuntimeError('Energy/budget invariant')
                rows.append(dict(case=case,method=method,seed=seed,D_cap=cap,exact_probability=exact,
                    actual_d=sol['actual_d'],singlet_dimension=sol['singlet_dimension'],energy_Ha=sol['energy_Ha'],
                    error_mHa=1000*(sol['energy_Ha']-refs[case]),additional_spin_completion_determinants=info['additional_spin_completion_determinants'],
                    all_model_CNOT_applications=cost,source=str(folder.relative_to(OUTPUT))))
                details.append(dict(case=case,method=method,seed=seed,solution=strip(sol),selection=info))
        audits.append(dict(path=str(folder.relative_to(OUTPUT)),sha256=hashlib.sha256((folder/'result.json').read_bytes()).hexdigest()))
    groups=defaultdict(list)
    for r in rows:
        if not r['exact_probability']:groups[(r['case'],r['method'],r['D_cap'])].append(r)
    summary=[]
    for (case,method,cap),group in sorted(groups.items()):
        summary.append(dict(case=case,method=method,D_cap=cap,n=len(group),mean_error_mHa=float(np.mean([r['error_mHa'] for r in group])),
            sd_error_mHa=float(np.std([r['error_mHa'] for r in group],ddof=1)),min_actual_d=min(r['actual_d'] for r in group),
            max_actual_d=max(r['actual_d'] for r in group),exact_cap_fill_count=sum(r['actual_d']==cap for r in group)))
    for name,data in [('results',rows),('summary',summary)]:
        with (out/(name+'.csv')).open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    write(out/'audit.json',dict(status='COMPLETED',sources=len(sources),readout_rows=len(rows),summary=summary,details=details,source_audit=audits,
        source_sha256=hashlib.sha256(__import__('pathlib').Path(__file__).read_bytes()).hexdigest(),
        scope='same fixed circuits and final observations; no additional construction or model shots; not reoptimized for bundle selection'))
    print(json.dumps(dict(status='COMPLETED',sources=len(sources),readouts=len(rows),D64=[r for r in summary if r['D_cap']==64])),flush=True)


if __name__=='__main__':main()
