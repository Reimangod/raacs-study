"""Validate continued states and the charged-cost timeline before budget summaries."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json
import numpy as np
from qualification import ROOT,write
from h12_expand_compare import BASE,SEEDS,setup,sha
from audit_qre_workflow import FullSectorAction


def main():
    out=BASE/'budget-extension';terminal=json.loads((out/'terminal.json').read_text());assert terminal['completed']==terminal['expected']==20
    protocol=json.loads((out/'protocol.json').read_text());assert protocol['source_sha256']==sha(ROOT/'h12_expand_budget.py')
    m,h,g,B,c0,sector,initial=setup();action=FullSectorAction(m,h,g);checks=[];totals=0
    for seed in SEEDS:
        parent_path=BASE/'runs/RAACS'/str(seed)/'result.json';parent=json.loads(parent_path.read_text())
        folder=out/'runs'/str(seed);record=json.loads((folder/'result.json').read_text())
        assert record['status']=='COMPLETED' and record['parent_sha256']==sha(parent_path)
        assert record['source_sha256']==protocol['source_sha256'] and record['actual_QPU_shots']==0
        old_CPU=0.;best=parent['best_final_D20000']['energy_Ha']
        for row in record['rows']:
            p=folder/f"state-{row['step']}.npz";assert sha(p)==row['state_sha256']
            with np.load(p) as z:ids=z['ids'];c=z['coefficients']
            assert len(ids)==20000 and np.all(np.isin(B,ids)) and abs(np.linalg.norm(c)-1)<1e-10
            hc=action.action(ids,c,ids);E=float(c@hc);res=float(np.linalg.norm(hc-E*c))
            assert abs(E-row['energy_Ha'])<1e-9 and res<1e-7 and abs(row['validation']['spin_square'])<1e-8
            assert row['extension_algorithm_CPU_seconds']>old_CPU;old_CPU=row['extension_algorithm_CPU_seconds']
            for label,source_key in [('full','historical_RAACS_total_CPU_seconds'),('construction','historical_RAACS_construction_CPU_seconds')]:
                expected=parent['proposal'][source_key]+parent['algorithm_CPU_seconds']+old_CPU
                assert abs(row[f'combined_{label}_source_CPU_seconds']-expected)<1e-9
            best=min(best,E);assert abs(row['best_energy_Ha']-best)<1e-9
            checks.append(dict(seed=seed,step=row['step'],energy_error_Ha=abs(E-row['energy_Ha']),residual_Ha=res));totals+=1
        final_full=parent['proposal']['historical_RAACS_total_CPU_seconds']+parent['algorithm_CPU_seconds']+record['extension_algorithm_CPU_seconds']
        assert record['stop'] in ('ROUND_START_CPU_LIMIT','REPEATED_SELECTED_SPACE')
        if record['stop']=='ROUND_START_CPU_LIMIT':assert final_full>=120
    write(out/'audit.json',dict(status='PASSED',sources=20,independently_rechecked_states=totals,checks=checks,
        new_constructions=0,actual_QPU_shots=0,cost_scope='Historical source cost plus contemporaneous postprocessing/continuation CPU; no QPU wall-time model'))
    print(json.dumps(dict(status='PASSED',sources=20,states=totals)))


if __name__=='__main__':main()
