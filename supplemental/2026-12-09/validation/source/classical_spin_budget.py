"""Deterministic spin-complete greedy controls at the same determinant cap.

One whole spatial-occupation bundle is admitted each iteration using summed
external EN or HCI importance, optionally per added determinant. This is an
explicit small-system control, not claimed to be optimized HCI/CIPSI software.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,csv,time,hashlib
from pathlib import Path
from collections import defaultdict
from qualification import OUTPUT,physical,write
from classical_controls import Solver,populations,spin_complete,strip


def run(case,cap,criterion,per_determinant):
    m,h,g=physical(case);solver=Solver(m,h,g);ids=[m['hf_id']];history=[];start=time.process_time();stop='NO_FITTING_POSITIVE_BUNDLE'
    for iteration in range(cap):
        sol=solver.solve(ids);row=dict(iteration=iteration,**strip(sol));history.append(row)
        if len(ids)==cap:stop='DIMENSION_CAP';break
        ext=solver.diagnostics(sol);groups={}
        for x,w in zip(ext['ids'],ext[criterion]):
            if w<=1e-16:continue
            a,b=populations(int(x),m['norb']);key=(a|b,a&b)
            if key not in groups:groups[key]=dict(additions=sorted(set(spin_complete([int(x)],m['norb']))-set(ids)),weight=0.)
            groups[key]['weight']+=float(w)
        eligible=[(k,r) for k,r in groups.items() if r['additions'] and len(ids)+len(r['additions'])<=cap]
        if not eligible:break
        key,chosen=min(eligible,key=lambda kv:(-kv[1]['weight']/(len(kv[1]['additions']) if per_determinant else 1),kv[0]))
        row.update(chosen_bundle=list(key),added_d=len(chosen['additions']),external_weight=chosen['weight'])
        ids=sorted(set(ids)|set(chosen['additions']))
    return dict(case=case,D_cap=cap,criterion=criterion,per_determinant=per_determinant,
        final=strip(sol),history=history,CPU_seconds=time.process_time()-start,stop=stop,
        quantum_shots=0,CI_solves=solver.solves,named_H_requests=solver.backend.matrix_entry_requests,
        reference_coefficients_used=False,optimized_HCI_implementation=False)


def main():
    out=OUTPUT/'classical-spin-budget';out.mkdir(exist_ok=True)
    if (out/'results.json').exists():raise RuntimeError('Already terminal')
    protocol=dict(cases=['BeH2_R2.5','H6_R2.2'],D_caps=[16,32,64,128],criteria=['en_energy_importance','hci_importance'],
        per_determinant=[False,True],parent_cap=None,EN_denominator_floor=1e-4,
        selection='add one entire highest-scoring fitting external spin bundle, never delete an admitted bundle',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    write(out/'protocol.json',protocol);rows=[];summary=[]
    refs={r['case']:r['reference_energy_Ha'] for r in json.loads((OUTPUT/'qualification/summary.json').read_text())['cases']}
    for case in protocol['cases']:
        for cap in protocol['D_caps']:
            for criterion in protocol['criteria']:
                for per in protocol['per_determinant']:
                    r=run(case,cap,criterion,per);rows.append(r);s=r['final']
                    if s['energy_Ha']<refs[case]-1e-8 or s['actual_d']>cap:raise RuntimeError('Energy/budget invariant')
                    summary.append(dict(case=case,D_cap=cap,criterion=criterion,per_determinant=per,
                        actual_d=s['actual_d'],singlet_dimension=s['singlet_dimension'],energy_Ha=s['energy_Ha'],
                        error_mHa=1000*(s['energy_Ha']-refs[case]),CPU_seconds=r['CPU_seconds'],stop=r['stop']))
    write(out/'results.json',dict(status='COMPLETED',protocol=protocol,results=rows,
        scope='32 deterministic configurations, not statistical repeats; all variants reported; no FCI-guided choice of a winning rule'))
    with (out/'summary.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    print(json.dumps(dict(status='COMPLETED',runs=len(rows),D64=[r for r in summary if r['D_cap']==64])),flush=True)


if __name__=='__main__':main()
