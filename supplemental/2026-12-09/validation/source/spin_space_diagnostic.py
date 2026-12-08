"""Separate spin projection from support generation on fixed final samples.

No resampling or circuit retraining. Spin completion is an expanded-space
diagnostic and MUST NOT be reported as an equal-D64 performance comparison.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,csv,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
from qualification import OUTPUT,physical,write
from classical_controls import Solver,spin_complete,strip
from alignment_experiment import select_raw
from adapt_experiment import raw_solve
from readout_crosscheck import counts_from_journal


def main():
    out=OUTPUT/'spin-space-diagnostic';out.mkdir(exist_ok=True)
    audit=json.loads((OUTPUT/'phase3-analysis/audit.json').read_text())
    if audit['status']!='COMPLETED':raise RuntimeError('Registered experiments not audited')
    refs={r['case']:r['reference_energy_Ha'] for r in json.loads((OUTPUT/'qualification/summary.json').read_text())['cases']}
    sources=[]
    for case in ('BeH2_R2.5','H6_R2.2'):
        for seed in range(120410,120420):
            for space in ('product','raw'):
                sources.append((case,f'RAACS-{space}-aligned',seed,OUTPUT/'runs'/f'phase3-{space}-D64-both'/case/str(seed),'raacs'))
            for method in ('adapt-qsci','hf-separated-exact2'):
                sources.append((case,method,seed,OUTPUT/'adapt-controls/runs'/method/case/f'Ns1024-D64-{seed}','adapt'))
    rows=[];solvers={};cache={};details=[]
    for case,method,seed,folder,kind in sources:
        if case not in solvers:
            m,h,g=physical(case);solvers[case]=(m,Solver(m,h,g))
        m,s=solvers[case]
        if kind=='raacs':counts=counts_from_journal(folder)
        else:counts={int(k):int(v) for k,v in json.loads((folder/'samples/independent-final.json').read_text())['counts'].items()}
        ids=select_raw(m,counts,64);completed=spin_complete(ids,m['norb'])
        E,_,raw=raw_solve(s.backend,ids,m['norb'])
        sols=[]
        for chosen in (ids,completed):
            key=(case,tuple(chosen))
            if key not in cache:cache[key]=strip(s.solve(chosen))
            sols.append(cache[key])
        projected,expanded=sols
        if expanded['energy_Ha']>projected['energy_Ha']+1e-8:raise RuntimeError('Nested singlet-space energy violation')
        if E>projected['energy_Ha']+1e-8:raise RuntimeError('Projection variational ordering violation')
        if min(E,expanded['energy_Ha'])<refs[case]-1e-8:raise RuntimeError('Ground-energy bound violation')
        row=dict(case=case,method=method,seed=seed,original_D=len(ids),singlet_dimension=projected['singlet_dimension'],
            spin_completed_D=len(completed),completed_singlet_dimension=expanded['singlet_dimension'],
            unprojected_error_mHa=1000*(E-refs[case]),unprojected_S2=raw['spin_square'],
            fixed_support_singlet_error_mHa=1000*(projected['energy_Ha']-refs[case]),
            spin_completed_singlet_error_mHa=1000*(expanded['energy_Ha']-refs[case]),
            projection_energy_increase_mHa=1000*(projected['energy_Ha']-E),
            completion_energy_decrease_mHa=1000*(projected['energy_Ha']-expanded['energy_Ha']),
            source=str(folder.relative_to(OUTPUT)))
        rows.append(row);details.append(dict(source=row['source'],source_result_sha256=hashlib.sha256((folder/'result.json').read_bytes()).hexdigest(),
            unprojected=raw,projected=projected,expanded=expanded))
    groups=defaultdict(list)
    for row in rows:groups[(row['case'],row['method'])].append(row)
    summary=[]
    for (case,method),group in sorted(groups.items()):
        row=dict(case=case,method=method,n=len(group))
        for key in ('unprojected_error_mHa','unprojected_S2','fixed_support_singlet_error_mHa','spin_completed_singlet_error_mHa',
                    'projection_energy_increase_mHa','completion_energy_decrease_mHa'):
            row['mean_'+key]=float(np.mean([r[key] for r in group]))
        for key in ('original_D','singlet_dimension','spin_completed_D','completed_singlet_dimension'):
            row['min_'+key]=min(r[key] for r in group);row['max_'+key]=max(r[key] for r in group)
        summary.append(row)
    for name,data in [('results',rows),('summary',summary)]:
        with (out/(name+'.csv')).open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    write(out/'audit.json',dict(status='COMPLETED',sources=len(rows),summary=summary,details=details,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        exact_policy='HF-first up to64 observed determinants, fixed-support S0 versus full spin completion',
        scope='fixed measured circuits; expansion changes determinant budget, no extra model shots',
        limitation='Unprojected native energy may have spin contamination; fixed-support S0 projection can discard useful nonsinglet combinations. Spin completion uses additional unobserved determinants and classical resources.'))
    print(json.dumps(dict(status='COMPLETED',sources=len(rows),summary=summary)),flush=True)


if __name__=='__main__':main()
