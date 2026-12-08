"""Continue every RAACS-augmented state to cover recorded CPU budgets.

The source-construction cost is historical, not rerun here. Report that boundary.
Overshooting iterations are retained but excluded from earlier budget outputs.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,json,time,traceback
import numpy as np
from qualification import ROOT,write
from h12_expand_compare import BASE,SEEDS,setup,sha,audit_state
from qre_sparse_ci import SparseCI,occupation_groups
from qre_classical_pool_controls import complete_groups
from qre_candidate_selection import pack
from audit_qre_workflow import FullSectorAction


def register():
    protocol=dict(seeds=SEEDS,branch='RAACS',budget_checkpoints_CPU_seconds=[30,60,100],
        extension_round_start_combined_CPU_limit=120,max_extension_updates=12,
        cost='Previously recorded source full-process CPU + newly measured expand/compress/first-update CPU + extension search/CI CPU',
        secondary_cost='Historical construction CPU only; excludes source final work and validation',
        best_output='Lowest completed physical variational energy at D20000 by each budget; exclude overshoots; initial state always available',
        stopping='Repeated selected space,120CPU before next round,or12updates; retain best state even through energy increases',
        inference='Exploratory retrospective source-cost accounting; no physical QPU runtime, no contemporaneous end-to-end replay',
        source_sha256=sha(ROOT/'h12_expand_budget.py'))
    p=BASE/'budget-extension/protocol.json'
    if p.exists():assert json.loads(p.read_text())==json.loads(json.dumps(protocol))
    else:write(p,protocol)


def run(seed):
    register();assert seed in SEEDS
    folder=BASE/'budget-extension/runs'/str(seed)
    if (folder/'result.json').exists():return
    if (folder/'started.json').exists():raise RuntimeError('Reconcile partial extension')
    source=BASE/'runs/RAACS'/str(seed);parent=json.loads((source/'result.json').read_text());assert parent['status']=='COMPLETED'
    write(folder/'started.json',dict(pid=os.getpid(),unix=time.time(),parent_sha256=sha(source/'result.json')))
    cpu0=time.process_time();wall0=time.perf_counter()
    try:
        m,h,g,B,c0,sector,initial=setup();ci=SparseCI(m,h,g,sector)
        with np.load(source/'continued.npz') as z:current=dict(ids=z['ids'],coefficients=z['coefficients'])
        current['energy_Ha']=parent['stages'][-1]['energy_Ha'];algorithm=time.process_time()-cpu0
        a0=time.process_time();action=FullSectorAction(m,h,g);audit_cpu=time.process_time()-a0
        construction=parent['proposal']['historical_RAACS_construction_CPU_seconds'];source_total=parent['proposal']['historical_RAACS_total_CPU_seconds']
        parent_CPU=parent['algorithm_CPU_seconds'];seen={current['ids'].tobytes()};rows=[];stop='MAX_UPDATES'
        best=parent['best_final_D20000']['energy_Ha']
        for step in range(1,13):
            if source_total+parent_CPU+algorithm>=120:stop='ROUND_START_CPU_LIMIT';break
            start=time.process_time();r,hci=ci.external(current)
            groups=complete_groups(np.union1d(sector[hci>0],np.setdiff1d(current['ids'],B)),12)
            pool=np.array(sorted(x for v in groups.values() for x in v),np.int64)
            den=current['energy_Ha']-ci.diagonal(pool);den=np.where(den>0,1.,-1.)*np.maximum(abs(den),1e-12)
            predicted=r[np.searchsorted(sector,pool)]/den;mask=~np.isin(current['ids'],B)
            predicted[np.searchsorted(pool,current['ids'][mask])]=current['coefficients'][mask]
            keep,_=pack(groups,dict(zip(map(int,pool),map(float,predicted**2))),20000-len(B),exact=True);ids=np.union1d(B,keep)
            if ids.tobytes() in seen:
                algorithm+=time.process_time()-start;stop='REPEATED_SELECTED_SPACE';break
            seen.add(ids.tobytes());current=ci.solve(ids,initial=(B,c0));algorithm+=time.process_time()-start
            a0=time.process_time();checks=audit_state(action,current);audit_cpu+=time.process_time()-a0
            path=folder/f'state-{step}.npz';np.savez_compressed(path,ids=ids,coefficients=current['coefficients'])
            best=min(best,current['energy_Ha'])
            row=dict(step=step,energy_Ha=current['energy_Ha'],best_energy_Ha=best,D=len(ids),
                extension_algorithm_CPU_seconds=algorithm,combined_full_source_CPU_seconds=source_total+parent_CPU+algorithm,
                combined_construction_source_CPU_seconds=construction+parent_CPU+algorithm,
                validation=checks,state_sha256=sha(path))
            rows.append(row);write(folder/'progress.json',dict(rows=rows,stop=None));print(json.dumps(dict(seed=seed,**row)),flush=True)
        write(folder/'result.json',dict(status='COMPLETED',seed=seed,stop=stop,rows=rows,
            extension_algorithm_CPU_seconds=algorithm,audit_CPU_seconds=audit_cpu,total_process_CPU_seconds=time.process_time()-cpu0,
            total_wall_seconds=time.perf_counter()-wall0,parent_sha256=sha(source/'result.json'),
            source_sha256=sha(ROOT/'h12_expand_budget.py'),actual_QPU_shots=0,new_source_constructions=0))
    except BaseException as exc:
        write(folder/'failure.json',dict(error=repr(exc),traceback=traceback.format_exc()));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',required=True,type=int);a=p.parse_args();run(a.seed)
