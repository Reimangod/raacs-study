"""Protected, spin-complete ASCI-inspired reselection; a disclosed classical pilot.

All current determinants are the core. Incumbent coefficients and external
first-order amplitudes compete by squared norm per whole spin bundle. This
differs from optimized ASCI and retains the common protected HCI baseline.
No target FCI, quantum samples, or exact target coefficients are used.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import hashlib
import json
import time
import traceback
import numpy as np
from pyscf import fci
from qualification import ROOT,OUTPUT,write
from qre_inputs import BASE as QBASE,load
from qre_sparse_ci import SparseCI,occupation_groups
from qre_classical_pool_controls import complete_groups
from qre_candidate_selection import pack
from audit_qre_workflow import FullSectorAction

BASE=OUTPUT/'h12-iterative-classical-pilot-v1'
CASE='H12_R1.8'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    if (BASE/'result.json').exists():
        print((BASE/'result.json').read_text());return
    if (BASE/'started.json').exists():raise RuntimeError('Reconcile existing pilot before retrying')
    protocol=dict(case=CASE,final_D=20000,protected_D=14463,max_rounds=12,round_start_CPU_limit_seconds=300,
        candidate_generation='All single/double connections from all current determinants; |H_ij| floor1e-12Ha',
        ranking='Current nonprotected coefficients squared; external |sum_j H_ij c_j/(E-H_ii)|^2; sum over whole spin bundles',
        packing='Priority order with suffix exact-cardinality feasibility; baseline always retained',
        next_state='Always proposed CI, even if energy increases; retain best completed variational output separately',
        stops=['repeated exact selected space','12 completed rounds','300CPU seconds before starting next round'],
        CPU_scope='Incremental search+selection+CI, excludes separately measured independent validation and shared baseline preparation; not a hard deadline',
        paper='https://arxiv.org/abs/1603.02686',
        differences_from_ASCI=['Protected14463baseline','Whole-spin-bundle squared-norm ranking','Exact-cardinality packing','No optimized core pruning'],
        actual_QPU_shots=0,target_FCI_used=False,quantum_proposals_used=False,
        source_sha256=sha(ROOT/'h12_iterative_classical_pilot.py'),
        input_physical_sha256=sha(QBASE/'inputs'/CASE/'physical.json'),baseline_sha256=sha(QBASE/'baseline'/CASE/'baseline.npz'))
    write(BASE/'protocol.json',protocol);write(BASE/'started.json',dict(pid=os.getpid(),unix=time.time()))
    wall0=time.perf_counter();cpu0=time.process_time()
    try:
        m,h,g,_,_=load(CASE)
        with np.load(QBASE/'baseline'/CASE/'baseline.npz') as z:B=z['ids'];c0=z['coefficients'];sector=z['sector_ids']
        bmeta=json.loads((QBASE/'baseline'/CASE/'result.json').read_text())
        ci=SparseCI(m,h,g,sector);fixed=set(map(int,B))
        current=dict(ids=B,coefficients=c0,energy_Ha=bmeta['energy_Ha'])
        setup_CPU=time.process_time()-cpu0
        action=FullSectorAction(m,h,g)
        algorithm_CPU=setup_CPU;validation_CPU=0.;rows=[];seen={sha(QBASE/'baseline'/CASE/'baseline.npz')}
        best=None;stop='MAX_ROUNDS'
        for step in range(1,13):
            if algorithm_CPU>=300:stop='ROUND_START_CPU_LIMIT';break
            start=time.process_time();wstart=time.perf_counter();out=BASE/'rounds'/str(step)
            r,hci=ci.external(current)
            raw=sector[hci>0]
            incumbent_extra=np.array([int(x) for x in current['ids'] if int(x) not in fixed],np.int64)
            groups=complete_groups(np.union1d(raw,incumbent_extra),m['norb'])
            pool=np.array(sorted(x for members in groups.values() for x in members),np.int64)
            diagonal=ci.diagonal(pool);den=current['energy_Ha']-diagonal
            den=np.where(den>0,1.,-1.)*np.maximum(abs(den),1e-12)
            predicted=r[np.searchsorted(sector,pool)]/den
            incumbent_mask=~np.isin(current['ids'],B);oldextras=current['ids'][incumbent_mask]
            predicted[np.searchsorted(pool,oldextras)]=current['coefficients'][incumbent_mask]
            added,decisions=pack(groups,dict(zip(map(int,pool),map(float,abs(predicted)**2))),20000-len(B),exact=True)
            chosen=np.union1d(B,added);selected_hash=hashlib.sha256(chosen.tobytes()).hexdigest()
            if selected_hash in seen:
                algorithm_CPU+=time.process_time()-start;stop='REPEATED_SELECTED_SPACE'
                write(out/'cycle.json',dict(step=step,selected_sha256=selected_hash,algorithm_CPU_seconds=algorithm_CPU));break
            seen.add(selected_hash)
            selection_CPU=time.process_time()-start
            solution=ci.solve(chosen,initial=(B,c0));solve_CPU=time.process_time()-start-selection_CPU
            algorithm_CPU+=selection_CPU+solve_CPU
            vstart=time.process_time()
            # New physical representation checks both external residual and final energy.
            full=action.action(current['ids'],current['coefficients'],sector)
            external=~np.isin(sector,current['ids'])
            residual_delta=float(np.max(abs(full[external]-r[external])))
            hc=action.action(chosen,solution['coefficients'],chosen)
            energy_delta=abs(float(solution['coefficients']@hc)-solution['energy_Ha'])
            eigen_residual=float(np.linalg.norm(hc-solution['energy_Ha']*solution['coefficients']))
            s2=float(fci.spin_op.spin_square(action.vector(chosen,solution['coefficients']),12,(6,6))[0])
            assert residual_delta<1e-9 and energy_delta<1e-9 and eigen_residual<1e-7 and abs(s2)<1e-8
            validation_CPU+=time.process_time()-vstart
            out.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(out/'state.npz',ids=chosen,coefficients=solution['coefficients'])
            np.savez_compressed(out/'ranking.npz',ids=pool,predicted_coefficients=predicted)
            new_best=best is None or solution['energy_Ha']<best['energy_Ha']
            if new_best:best=dict(step=step,energy_Ha=solution['energy_Ha'],algorithm_CPU_seconds=algorithm_CPU)
            row=dict(step=step,energy_Ha=solution['energy_Ha'],previous_energy_Ha=current['energy_Ha'],
                D=len(chosen),singlet_dimension=solution['singlet_dimension'],candidate_D=len(pool),raw_connected_D=len(raw),
                added_vs_previous_D=len(np.setdiff1d(chosen,current['ids'])),removed_vs_previous_D=len(np.setdiff1d(current['ids'],chosen)),
                selection_CPU_seconds=selection_CPU,CI_CPU_seconds=solve_CPU,algorithm_CPU_seconds=algorithm_CPU,
                validation_CPU_seconds=validation_CPU,elapsed_wall_seconds=time.perf_counter()-wall0,
                independent_residual_difference_Ha=residual_delta,independent_energy_error_Ha=energy_delta,
                independent_eigen_residual_Ha=eigen_residual,spin_square=s2,best_so_far=best,
                connection_entries_examined=ci.counter['connection_entries_examined'],state_sha256=sha(out/'state.npz'),
                ranking_sha256=sha(out/'ranking.npz'),whole_spin_bundles_selected=len(decisions))
            rows.append(row);write(out/'result.json',row);write(BASE/'progress.json',dict(rounds=rows,best=best))
            print(json.dumps(row),flush=True);current=solution
        result=dict(status='COMPLETED_PILOT',stop=stop,rounds=rows,best=best,algorithm_CPU_seconds=algorithm_CPU,
            setup_CPU_seconds=setup_CPU,validation_CPU_seconds=validation_CPU,total_process_CPU_seconds=time.process_time()-cpu0,
            total_wall_seconds=time.perf_counter()-wall0,common_baseline_preparation_CPU_seconds=bmeta['CPU_seconds'],
            actual_QPU_shots=0,target_FCI_used=False,quantum_proposals_used=False,
            source_sha256=protocol['source_sha256'],scope='One deterministic classical trajectory; not optimizedASCI or resource-matchedRAACScomparison')
        write(BASE/'result.json',result);print(json.dumps(dict(status=result['status'],stop=stop,rounds=len(rows),best=best)),flush=True)
    except BaseException as exc:
        write(BASE/'failure.json',dict(error=repr(exc),traceback=traceback.format_exc()));raise


if __name__=='__main__':main()
