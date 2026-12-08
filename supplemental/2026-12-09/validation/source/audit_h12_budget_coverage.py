"""Check repaired states and100CPU coverage under the cheaper accounting scope."""
import json
import numpy as np
from qualification import ROOT,write
from h12_expand_compare import BASE,setup,sha
from audit_qre_workflow import FullSectorAction


def main():
    out=BASE/'budget-coverage-repair-v1';terminal=json.loads((out/'terminal.json').read_text())
    assert terminal['status']=='COMPLETED';m,h,g,B,c0,sector,initial=setup();action=FullSectorAction(m,h,g);checks=[]
    for seed in terminal['repaired_sources']:
        p=json.loads((BASE/'runs/RAACS'/str(seed)/'result.json').read_text());ep=BASE/'budget-extension/runs'/str(seed)/'result.json';e=json.loads(ep.read_text())
        folder=out/str(seed);record=json.loads((folder/'result.json').read_text())
        assert record['status']=='COMPLETED' and record['parent_extension_sha256']==sha(ep)
        assert record['source_sha256']==sha(ROOT/'repair_h12_budget_coverage.py')
        old=0.
        for row in record['rows']:
            path=folder/f"state-{row['step']}.npz";assert sha(path)==row['state_sha256']
            with np.load(path) as z:ids=z['ids'];c=z['coefficients']
            assert len(ids)==20000 and np.all(np.isin(B,ids)) and abs(np.linalg.norm(c)-1)<1e-10
            hc=action.action(ids,c,ids);E=float(c@hc);res=float(np.linalg.norm(hc-E*c))
            assert abs(E-row['energy_Ha'])<1e-9 and res<1e-7 and abs(row['validation']['spin_square'])<1e-8
            assert row['repair_algorithm_CPU_seconds']>old;old=row['repair_algorithm_CPU_seconds']
            for label,key in [('construction','historical_RAACS_construction_CPU_seconds'),('full','historical_RAACS_total_CPU_seconds')]:
                expected=p['proposal'][key]+p['algorithm_CPU_seconds']+e['extension_algorithm_CPU_seconds']+old
                assert abs(expected-row[f'combined_{label}_source_CPU_seconds'])<1e-9
            checks.append(dict(seed=seed,step=row['step'],energy_error_Ha=abs(E-row['energy_Ha']),residual_Ha=res))
    assert len(terminal['coverage'])==20
    for row in terminal['coverage']:assert row['covered_CPU_seconds']>=100 or row['stop']=='REPEATED_SELECTED_SPACE'
    report=dict(status='PASSED',repaired_sources=terminal['repaired_sources'],states=len(checks),checks=checks,
        all20sources_cover_cheaper100CPU_budget=True,reason='Coverage defect in earlier stopping rule repaired without changing completed trajectories')
    write(out/'audit.json',report);print(json.dumps(report))


if __name__=='__main__':main()
