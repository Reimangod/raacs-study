"""QRE/HCI candidate construction, EN/CEN2 selection, and final singlet CI.

Original statevector benchmark dimensions (30k pools, 20k final determinants).
No use of the full-target FCI reference in selection or stopping.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,hashlib,json,time
import numpy as np
from qualification import ROOT,write
from qre_inputs import BASE,load
from qre_sparse_ci import SparseCI,occupation_groups
from classical_controls import spin_complete

def ranked_bundles(groups,values):
    return sorted(groups.items(),key=lambda item:(-sum(values.get(x,0.) for x in item[1]),item[0]))

def pack(groups,values,capacity,reserve_closed=0,exact=False):
    order=ranked_bundles(groups,values);reserved=[]
    if reserve_closed:
        reserved=[key for key,ids in order if len(ids)==1][:reserve_closed]
        if len(reserved)!=reserve_closed:raise RuntimeError('Not enough reserved closed-shell configurations')
    selected=[x for key in reserved for x in groups[key]];decisions=[]
    order=[(key,ids) for key,ids in order if key not in reserved and sum(values.get(x,0.) for x in ids)>0]
    suffix=None
    if exact:
        # Lexicographic inclusion in score order, subject to reachable exact D.
        # This fills an implementation detail not specified in the paper.
        suffix=[0]*(len(order)+1);suffix[-1]=1;mask=(1<<(capacity+1))-1
        for j in range(len(order)-1,-1,-1):suffix[j]=(suffix[j+1]|(suffix[j+1]<<len(order[j][1])))&mask
        if not ((suffix[0]>>(capacity-len(selected)))&1):raise RuntimeError('Exact dimension unreachable by complete bundles')
    for j,(key,ids) in enumerate(order):
        score=sum(values.get(x,0.) for x in ids)
        remainder=capacity-len(selected)-len(ids)
        if remainder>=0 and (suffix is None or ((suffix[j+1]>>remainder)&1)):
            selected.extend(ids);decisions.append(dict(key=key,size=len(ids),score=score))
    if exact:assert len(selected)==capacity
    return np.array(sorted(selected),np.int64),decisions

def run(case):
    out=BASE/'selection-v2'/case
    if (out/'result.json').exists():return json.loads((out/'result.json').read_text())
    if (out/'started.json').exists():raise RuntimeError('Reconcile unfinished selection')
    m,h,g,refids,refc=load(case);bdir=BASE/'baseline'/case;tdir=BASE/'tabulated-transport'/case
    bmeta=json.loads((bdir/'result.json').read_text());tmeta=json.loads((tdir/'result.json').read_text())
    ranking=json.loads((BASE/'generator-ranking'/case/'result.json').read_text())
    selected_generators=ranking['ranked_generators'][:10]
    for gen,executed in zip(selected_generators,tmeta['history']):
        if gen['source']!=executed['source'] or gen['target']!=executed['target']:
            raise RuntimeError('Computed generator order differs from executed table; run ranked circuit before selection')
    with np.load(bdir/'baseline.npz') as z:B=z['ids'];c0=z['coefficients'];sector=z['sector_ids'];residual=z['residual'];hci=z['hci']
    with np.load(tdir/'state.npz') as z:assert np.array_equal(z['ids'],sector);probabilities=abs(z['amplitudes'])**2
    fixed=set(map(int,np.union1d(B,refids)));backend=SparseCI(m,h,g,sector);start=time.perf_counter()
    protocol=dict(case=case,pool_capacity=30000,final_D=20000,baseline_D=len(B),rules=['HCI','EN','CEN2'],
        branches=['classical','classical+QRE'],reference_outside_baseline_in_all_branches=True,
        exact_probability_proposals=True,measurement_cost_assigned=False,actual_QPU_shots=0,
        physical_source=m['problem_id'],generator_order_independently_recomputed=True,
        selection='sum determinant scores within complete spin bundles; descending score, lexicographic spatial occupation ties; admit in priority order only if exact remaining cardinality is reachable from later bundles; zero-score bundles excluded',
        packing_disclosure='Paper does not specify exact-cardinality packing details. Earlier naive greedy attempt stopped at19997 and was rejected. This implementation uses suffix subset-sum feasibility, not maximization of total score.',
        classical_pool='reserve top2 closed-shell configurations, fill remaining29998 by HCI bundle scores',
        quantum_pool='sum exact accepted probabilities per spatial occupation after baseline/reference exclusion; spin complete, capacity30000',
        CEN2='signed denominator floor1e-12Ha; two off-diagonal candidate propagation steps; baseline fixed',
        baseline_source_sha256=bmeta['baseline_sha256'],state_source_sha256=tmeta['state_sha256'],
        source_sha256=hashlib.sha256((ROOT/'qre_candidate_selection.py').read_bytes()).hexdigest())
    write(out/'protocol.json',protocol);write(out/'started.json',dict(pid=os.getpid(),unix=time.time()))
    h_ids=spin_complete(sector[hci>0],m['norb']);h_ids=sorted(set(h_ids)-fixed)
    hgroups=occupation_groups(h_ids,m['norb']);hvals={int(x):float(hci[k]) for k,x in enumerate(sector) if hci[k]>0}
    classical,hdecisions=pack(hgroups,hvals,30000,reserve_closed=2);assert len(classical)==30000
    observed=[int(sector[k]) for k in np.flatnonzero(probabilities>0) if int(sector[k]) not in fixed]
    qgroups0=occupation_groups(observed,m['norb']);qgroups={key:spin_complete([members[0]],m['norb']) for key,members in qgroups0.items()}
    qvals={x:float(probabilities[np.searchsorted(sector,x)]) for x in observed}
    quantum,qdecisions=pack(qgroups,qvals,30000);assert len(quantum)==30000
    outside=np.array(sorted(set(map(int,refids))-set(map(int,B))),np.int64)
    pools=dict(classical=np.union1d(classical,outside),union=np.union1d(np.union1d(classical,quantum),outside))
    np.savez_compressed(out/'pools.npz',classical=classical,quantum=quantum,reference_outside_baseline=outside)
    write(out/'pool-decisions.json',dict(classical=hdecisions,quantum=qdecisions))
    results=[]
    for branch,pool in pools.items():
        print(json.dumps(dict(case=case,branch=branch,pool_D=len(pool),stage='building_candidate_H')),flush=True)
        H=backend.matrix(pool);diag=H.diagonal();den=bmeta['energy_Ha']-diag;den=np.where(den>0,1.,-1.)*np.maximum(abs(den),1e-12)
        r=residual[np.searchsorted(sector,pool)];a0=r/den;a1=(r+H@a0-diag*a0)/den;effective=r+H@a1-diag*a1
        scores=dict(EN=abs(r)**2/abs(den),CEN2=abs(effective)**2/abs(den),HCI=hci[np.searchsorted(sector,pool)])
        np.savez_compressed(out/f'{branch}-scores.npz',ids=pool,residual=r,denominator=den,**scores)
        groups=occupation_groups(pool,m['norb'])
        for rule in ('HCI','EN','CEN2') if branch=='classical' else ('EN','CEN2'):
            values=dict(zip(map(int,pool),map(float,scores[rule])));added,decisions=pack(groups,values,20000-len(B),exact=True)
            if len(added)+len(B)!=20000:raise RuntimeError(f'Final dimension not exact: {branch} {rule} {len(added)+len(B)}')
            ids=np.union1d(B,added);solution=backend.solve(ids,initial=(B,c0));name=f'{branch}-{rule}'
            np.savez_compressed(out/f'{name}.npz',ids=solution['ids'],coefficients=solution['coefficients'])
            write(out/f'{name}-decisions.json',decisions)
            exclusive=np.setdiff1d(quantum,classical);selected_exclusive=np.intersect1d(added,exclusive)
            row=dict(branch=branch,rule=rule,D=solution['actual_D'],singlet_dimension=solution['singlet_dimension'],
                energy_Ha=solution['energy_Ha'],eigen_residual=solution['residual'],H_nonzeros=solution['H_nonzeros'],
                gain_over_baseline_mHa=1000*(bmeta['energy_Ha']-solution['energy_Ha']),
                selected_QRE_exclusive=len(selected_exclusive),
                selected_QRE_exclusive_zero_direct_residual=int(np.count_nonzero(residual[np.searchsorted(sector,selected_exclusive)]==0)),
                candidate_D=len(pool),candidate_H_nonzeros=H.nnz,wall_seconds=time.perf_counter()-start)
            results.append(row);write(out/'progress.json',dict(results=results));print(json.dumps(row),flush=True)
        del H
    result=dict(status='COMPLETED',case=case,protocol=protocol,results=results,
        QRE_pool_D=len(quantum),classical_pool_D=len(classical),pool_overlap=len(np.intersect1d(classical,quantum)),
        wall_seconds=time.perf_counter()-start,actual_QPU_shots=0,full_goal_complete=False)
    write(out/'result.json',result);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--case',required=True);a=p.parse_args();run(a.case)
