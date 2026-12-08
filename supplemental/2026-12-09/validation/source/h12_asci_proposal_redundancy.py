"""Diagnose the structural limitation of merely appending proposals to all-core ASCI."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json
import numpy as np
from qualification import OUTPUT,write
from qre_inputs import load
from qre_classical_pool_controls import complete_groups
from audit_qre_workflow import FullSectorAction
from h12_expand_compare import BASE,RBASE,PBASE,QBASE,CASE,sha


def main():
    m,h,g,_,_=load(CASE);action=FullSectorAction(m,h,g);proposals=[]
    for mode in ('native-B4','modified-D64'):
        for seed in range(7000,7020):
            p=RBASE/'runs'/mode/str(seed)/'observations.json';obs=json.loads(p.read_text())['final_counts']
            groups=complete_groups(map(int,obs),12)
            proposals.append((mode,seed,np.array(sorted(x for v in groups.values() for x in v),np.int64),sha(p)))
    with np.load(QBASE/'selection-v2'/CASE/'pools.npz') as z:proposals.append(('ideal-QRE',0,z['quantum'],sha(QBASE/'selection-v2'/CASE/'pools.npz')))
    with np.load(QBASE/'baseline'/CASE/'baseline.npz') as z:B=z['ids'];oldids=B;oldc=z['coefficients'];sector=z['sector_ids']
    rows=[]
    for step in range(1,10):
        with np.load(PBASE/'rounds'/str(step)/'ranking.npz') as z:pool=z['ids'];predicted=z['predicted_coefficients']
        known=np.union1d(oldids,pool)
        full=action.action(oldids,oldc,sector)
        outside=~np.isin(sector,known);max_omitted=float(np.max(abs(full[outside])))
        assert max_omitted<1e-10
        for mode,seed,quantum,source_hash in proposals:
            added=np.setdiff1d(quantum,known)
            largest=float(np.max(abs(full[np.searchsorted(sector,added)]))) if len(added) else 0.
            assert largest<1e-10
            rows.append(dict(context_step=step,mode=mode,seed=seed,new_proposal_D=len(added),
                independent_new_residual_max_Ha=largest,source_sha256=source_hash,
                zero_scored_by_exhaustive_connection_model=True,
                positive_score_count_unchanged=int(np.count_nonzero(predicted**2>0))))
        with np.load(PBASE/'rounds'/str(step)/'state.npz') as z:oldids=z['ids'];oldc=z['coefficients']
    result=dict(status='PASSED',contexts=9,proposal_sources=41,context_source_checks=len(rows),rows=rows,
        coupling_floor_Ha=1e-12,actual_QPU_shots=0,new_constructions=0,
        statement='Appending configurations outside exhaustive direct-neighbor candidate space supplies zero first-order scores in this model; zero-score bundles are excluded by the existing pack rule.',
        limitation='This is an algorithmic redundancy result for all-core first-order selection, not evidence that quantum proposals are useless under a different admission rule.')
    write(BASE/'asci-redundancy.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='rows'}),flush=True)


if __name__=='__main__':main()
