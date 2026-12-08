"""Protected HCI baseline in QRE supplemental S1.B, without a scientific D cap."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,hashlib,json,time
import numpy as np
from qualification import ROOT,write
from qre_inputs import BASE,load
from qre_math import sector_ids
from qre_sparse_ci import SparseCI
from classical_controls import spin_complete

def run(case):
    folder=BASE/'baseline'/case
    if (folder/'result.json').exists():return json.loads((folder/'result.json').read_text())
    if (folder/'started.json').exists():raise RuntimeError('Reconcile active/incomplete baseline')
    m,h,g,refids,refc=load(case);sector=sector_ids(m['norb'],m['nalpha'],m['nbeta']);solver=SparseCI(m,h,g,sector)
    start=time.perf_counter();cpu=time.process_time();write(folder/'started.json',dict(pid=os.getpid(),unix=time.time(),case=case))
    ids=refids;history=[];initial=None;previous=None
    for step in range(100):
        if len(ids)>50000:raise RuntimeError('Engineering memory guard exceeded; no truncated scientific result')
        sol=solver.solve(ids,initial=initial)
        if previous is not None:assert sol['energy_Ha']<=previous+1e-8
        previous=sol['energy_Ha'];r,hci=solver.external(sol)
        added=sector[hci>.0023];nextids=np.array(spin_complete(list(ids)+list(added),m['norb']),np.int64)
        number=len(nextids)-len(ids);row=dict(step=step,energy_Ha=sol['energy_Ha'],D=len(ids),
            singlet_dimension=sol['singlet_dimension'],residual=sol['residual'],H_nonzeros=sol['H_nonzeros'],
            threshold_qualified=len(added),spin_complete_additions=number,wall_seconds=time.perf_counter()-start)
        history.append(row);write(folder/'history.json',history);print(json.dumps(dict(case=case,**row)),flush=True)
        initial=(sol['ids'],sol['coefficients']);ids=nextids
        if number<.01*sol['actual_D']:
            # Keep the final additions, then diagonalize again as required by S1.B.
            if number:sol=solver.solve(ids,initial=initial);r,hci=solver.external(sol)
            break
    else:raise RuntimeError('Iteration guard exceeded')
    np.savez_compressed(folder/'baseline.npz',ids=sol['ids'],coefficients=sol['coefficients'],sector_ids=sector,residual=r,hci=hci)
    result=dict(status='COMPLETED',case=case,epsilon_Ha=.0023,stop='NEW_ADDITIONS_LESS_THAN_ONE_PERCENT_RETAINED',
        history=history,energy_Ha=sol['energy_Ha'],D=sol['actual_D'],singlet_dimension=sol['singlet_dimension'],
        final_eigen_residual=sol['residual'],reference_dimension=len(refids),coupling_floor_Ha=solver.floor,
        counter=solver.counter,CPU_seconds=time.process_time()-cpu,wall_seconds=time.perf_counter()-start,
        physical_sha256=hashlib.sha256((BASE/'inputs'/case/'physical.json').read_bytes()).hexdigest(),
        baseline_sha256=hashlib.sha256((folder/'baseline.npz').read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256((ROOT/'qre_baseline.py').read_bytes()).hexdigest(),
        no_FCI_information_used=True,reference_preparation='truncated centered reduced-CAS support',scientific_D_cap=None)
    write(folder/'result.json',result);print(json.dumps(result),flush=True);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--case',required=True);a=p.parse_args();run(a.case)
