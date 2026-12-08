"""Cross-evaluate frozen measured outputs in two explicitly different spaces.

No circuit is reoptimized. Both controls keep HF explicitly and use exact S=0.
Raw16 uses up to 16 observed determinants; product-R4 may include unobserved
Cartesian combinations. This measures postprocessing sensitivity, not a fair
reoptimized algorithm ranking on the alternative objective.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import json,csv,sqlite3,time,hashlib
from io import BytesIO
from pathlib import Path
from collections import defaultdict
import numpy as np
from qualification import OUTPUT,physical,write
from classical_controls import Solver,populations


def counts_from_journal(folder):
    db=sqlite3.connect('file:'+str(folder/'draws.sqlite')+'?mode=ro',uri=True);counts=defaultdict(int);draws=0
    for request,payload in db.execute('SELECT request,counts FROM draws'):
        q=json.loads(request)
        if not isinstance(q['role'],list) or q['role'][0]!='independent-final':continue
        with np.load(BytesIO(payload),allow_pickle=False) as a:
            for x,v in zip(a['ids'],a['counts']):counts[int(x)]+=int(v)
        draws+=1
    db.close()
    if not draws:raise RuntimeError('Missing independent final counts')
    return dict(counts)


def main():
    tick=time.perf_counter();rows=[];cache={}
    refs={x['case']:x['reference_energy_Ha'] for x in json.loads((OUTPUT/'qualification/summary.json').read_text())['cases']}
    sources=[]
    for f in sorted((OUTPUT/'runs').glob('phase*/*/*/result.json')):
        d=json.loads(f.read_text());c=d['config']
        if not c['variant'].startswith(('phase1-','phase2-')):continue
        if 4 not in c['final_R']:continue
        sources.append((f,d,c['case'],c['variant'],c['seed'],'raacs'))
    for f in sorted((OUTPUT/'adapt-controls/runs').glob('*/*/*/result.json')):
        d=json.loads(f.read_text());c=d['config']
        if not 120310<=c['seed']<120320:continue
        sources.append((f,d,c['case'],c['method']+'-Ns'+str(c['shots_per_iteration']),c['seed'],'adapt'))
    for f,d,case,method,seed,kind in sources:
        m,h,g=physical(case)
        if kind=='raacs':
            counts=counts_from_journal(f.parent);product=next(r for r in d['readouts'] if r['R']==4)
            expected=100000-d['pilot_model_shots'];native_spin=None;native_energy=None
        else:
            counts={int(x):int(v) for x,v in json.loads((f.parent/'samples/independent-final.json').read_text())['counts'].items()}
            product=d['common_final'];expected=d['final_model_shots'];native_spin=d['raw_native_final']['spin_square'];native_energy=d['raw_native_final']['energy_Ha']
        if sum(counts.values())!=expected:raise RuntimeError('Final sample accounting mismatch')
        valid={x:v for x,v in counts.items() if tuple(z.bit_count() for z in populations(x,m['norb']))==(m['nalpha'],m['nbeta'])}
        rank=sorted((x for x in valid if x!=m['hf_id']),key=lambda x:(-valid[x],x));ids=sorted([m['hf_id'],*rank[:15]])
        key=(case,tuple(ids))
        if key not in cache:cache[key]=Solver(m,h,g).solve(ids)
        sol=cache[key];E=sol['energy_Ha']
        if E<refs[case]-1e-8:raise RuntimeError('Variational energy violation')
        rows.append(dict(case=case,method=method,seed=seed,raw_HF_first_actual_d=len(ids),raw_singlet_dimension=sol['singlet_dimension'],
            raw_HF_first_singlet_energy_Ha=E,raw_HF_first_singlet_error_mHa=1000*(E-refs[case]),
            product_actual_d=product['actual_d'],product_error_mHa=1000*(product['energy_Ha']-refs[case]),
            original_ADAPT_native_energy_Ha=native_energy,original_ADAPT_native_spin_square=native_spin,
            HF_was_observed=m['hf_id'] in counts,source=str(f.relative_to(OUTPUT))))
    destination=OUTPUT/'readout-crosscheck';destination.mkdir(exist_ok=True)
    with (destination/'results.csv').open('w') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    grouped=defaultdict(list)
    for r in rows:grouped[(r['case'],r['method'])].append(r)
    summary=[]
    for (case,method),rs in sorted(grouped.items()):
        summary.append(dict(case=case,method=method,n=len(rs),mean_raw_singlet_error_mHa=float(np.mean([x['raw_HF_first_singlet_error_mHa'] for x in rs])),
            mean_product_error_mHa=float(np.mean([x['product_error_mHa'] for x in rs])),
            min_raw_d=min(x['raw_HF_first_actual_d'] for x in rs),max_raw_d=max(x['raw_HF_first_actual_d'] for x in rs)))
    write(destination/'summary.json',dict(status='COMPLETED',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        rows=len(rows),unique_selected_space_solves=len(cache),wall_seconds=time.perf_counter()-tick,summary=summary,
        scope='posthoc cross-readout of fixed independently sampled circuits; not reoptimized for the alternative space',
        common_spin_constraint='exact S=0 in both spaces; native ADAPT unprojected spin expectation also recorded',
        raw_control='known HF plus up to 15 most frequent valid observed determinants, then exact S=0; no spin completion additions'))
    print(json.dumps(dict(rows=len(rows),unique_selected_spaces=len(cache),status='COMPLETED')),flush=True)


if __name__=='__main__':main()
