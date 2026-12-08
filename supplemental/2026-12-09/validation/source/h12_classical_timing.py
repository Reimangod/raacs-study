"""Remeasure the pure classical continuation from the common 20k initial state."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,time,traceback
import numpy as np
from qualification import write
from h12_expand_compare import BASE,setup,sha,audit_state
from qre_sparse_ci import SparseCI,occupation_groups
from qre_classical_pool_controls import complete_groups
from qre_candidate_selection import pack
from audit_qre_workflow import FullSectorAction


def run(repeat):
    folder=BASE/'classical-timing'/str(repeat)
    if (folder/'result.json').exists():return
    if (folder/'started.json').exists():raise RuntimeError('Reconcile timing run')
    write(folder/'started.json',dict(pid=os.getpid(),unix=time.time()))
    cpu0=time.process_time();wall0=time.perf_counter()
    try:
        m,h,g,B,c0,sector,current=setup();ci=SparseCI(m,h,g,sector);algorithm=time.process_time()-cpu0
        a0=time.process_time();action=FullSectorAction(m,h,g);audit_cpu=time.process_time()-a0
        initial=current;rows=[];seen={current['ids'].tobytes()};best=current['energy_Ha'];stop='MAX_ROUNDS';cycle=None
        for step in range(1,13):
            if algorithm>=120:stop='ROUND_START_CPU_LIMIT';break
            start=time.process_time();r,hci=ci.external(current)
            groups=complete_groups(np.union1d(sector[hci>0],np.setdiff1d(current['ids'],B)),12)
            pool=np.array(sorted(x for v in groups.values() for x in v),np.int64)
            den=current['energy_Ha']-ci.diagonal(pool);den=np.where(den>0,1.,-1.)*np.maximum(abs(den),1e-12)
            coeff=r[np.searchsorted(sector,pool)]/den;mask=~np.isin(current['ids'],B)
            coeff[np.searchsorted(pool,current['ids'][mask])]=current['coefficients'][mask]
            added,_=pack(groups,dict(zip(map(int,pool),map(float,coeff**2))),20000-len(B),exact=True);ids=np.union1d(B,added)
            if ids.tobytes() in seen:
                algorithm+=time.process_time()-start;stop='REPEATED_SELECTED_SPACE';cycle=step;break
            seen.add(ids.tobytes());current=ci.solve(ids,initial=(B,c0));algorithm+=time.process_time()-start
            a0=time.process_time();checks=audit_state(action,current);audit_cpu+=time.process_time()-a0
            best=min(best,current['energy_Ha']);path=folder/f'state-{step}.npz';np.savez_compressed(path,ids=ids,coefficients=current['coefficients'])
            row=dict(step=step,energy_Ha=current['energy_Ha'],best_energy_Ha=best,algorithm_CPU_seconds=algorithm,
                audit_CPU_seconds=audit_cpu,state_sha256=sha(path),validation=checks)
            rows.append(row);write(folder/'progress.json',dict(rows=rows));print(json.dumps(dict(repeat=repeat,**row)),flush=True)
        write(folder/'result.json',dict(status='COMPLETED',repeat=repeat,rows=rows,stop=stop,cycle_proposal=cycle,
            algorithm_CPU_seconds=algorithm,audit_CPU_seconds=audit_cpu,total_process_CPU_seconds=time.process_time()-cpu0,
            total_wall_seconds=time.perf_counter()-wall0,initial_energy_Ha=initial['energy_Ha'],
            scope='Timing repetition of one deterministic algorithm; not independent scientific trial; same common initial20kstate',
            source_sha256=sha(__file__),actual_QPU_shots=0))
    except BaseException as exc:
        write(folder/'failure.json',dict(error=repr(exc),traceback=traceback.format_exc()));raise


if __name__=='__main__':
    from pathlib import Path
    # sha expects a Path. Keep the run source explicit for provenance.
    __file__=Path(__file__)
    for repeat in range(3):run(repeat)
    write(BASE/'classical-timing/terminal.json',dict(status='COMPLETED',timing_repetitions=3,independent_scientific_trajectories=1))
