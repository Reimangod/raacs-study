"""Factor target/operator screening and finite-gamma exclusions in fixed states.

No new construction or modeled shots. These 16 within-trajectory contexts
are correlated diagnostics, never independent performance trials.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,math
import numpy as np
from qualification import write
from score_search_v2 import BASE,CASES
from audit_score_v2 import Independent,load_trajectory
from paperstudy.sparse_raacs import evolve
from benchmark.ansatz import measurement_equivalent_circuit,resources
from raacsnext.sampler import circuit_from_actions
from qiskit.quantum_info import Statevector

def main():
    rows=[];bounds=[]
    for case in CASES:
        independent=Independent(case);m=independent.m;na=m['nalpha'];nb=m['nbeta'];n=m['norb']
        degree=na*(n-na)+nb*(n-nb)+math.comb(na,2)*math.comb(n-na,2)+math.comb(nb,2)*math.comb(n-nb,2)+na*nb*(n-na)*(n-nb)
        actual_degree=int(independent.complete_mask.sum(axis=0).max());assert actual_degree<=degree<128
        bounds.append(dict(case=case,norb=n,nalpha=na,nbeta=nb,max_structural_single_double_neighbors=degree,
                           max_nonzero_neighbors_at_floor=actual_degree,parent_cap128_can_truncate=False))
        folder=BASE/'runs/full/full'/case/'120900';trajectory=load_trajectory(folder)
        for rec in trajectory['records']:
            assert len(rec['parents'])==1
            parent=rec['parents'][0];ids=rec['CI_ids'];ii=[independent.index[x] for x in ids];c=np.asarray(rec['CI_coefficients']);E=rec['CI_energy_Ha']
            Wfull,hv,en,reference=independent.scores(rec,'full')
            outside=np.flatnonzero(np.any(independent.complete_mask[:,ii],axis=1));outside=np.array([i for i in outside if i not in ii])
            matrix=independent.H[:,ii];terms=abs(matrix*c);hci=terms.max(axis=1)
            order=sorted(outside,key=lambda i:(-hci[i],independent.sector[i]))
            gamma=np.array([x['gamma'] for x in parent['details']]);cost=np.array([x['cost'] or 1. for x in parent['details']])
            assert len(gamma)==len(independent.ops)
            state={m['hf_id']:1.+0j}
            for action in parent['actions']:state=evolve(state,action,m['n_qubits'])
            norm=sum(abs(v)**2 for v in state.values());probs={x:abs(v)**2/norm for x,v in state.items()}
            truegamma=[]
            for op in independent.ops:
                src=sum(1<<(m['n_qubits']-1-q) for q in op.source);dst=sum(1<<(m['n_qubits']-1-q) for q in op.target)
                truegamma.append(sum(p for x,p in probs.items() if ((x&src)==src and not x&dst) or ((x&dst)==dst and not x&src)))
            truegamma=np.array(truegamma);eligible=gamma>0;trueeligible=truegamma>1e-12;falsezero=trueeligible&~eligible
            qc=circuit_from_actions(m,parent['actions']);old=resources(measurement_equivalent_circuit(qc)[0],len(parent['actions']),len(parent['actions']))
            dense=abs(Statevector.from_instruction(qc).data)**2;sparse=np.zeros_like(dense)
            for x,p in probs.items():sparse[x]=p
            probability_error=float(np.max(abs(dense-sparse)));assert probability_error<1e-10
            for i in np.flatnonzero(falsezero):
                q,_=measurement_equivalent_circuit(independent.ops[i].append(qc,np.pi/8));new=resources(q,len(parent['actions'])+1,len(parent['actions'])+1)
                cost[i]=1+max(0,new['cnot_count']-old['cnot_count'])+.5*max(0,new['cnot_depth']-old['cnot_depth'])
            gradients=[];qre=[]
            for op in independent.ops:
                action=op.action(reference)
                gradients.append(abs(2*sum(np.conj(hv[independent.index[x]])*a for x,a in action.items()).real))
                qre.append(sum(abs(a)*en[independent.index[x]] for x,a in action.items() if x not in reference))
            entries=[]
            for target_mode in ('128','all'):
                targets=order[:128] if target_mode=='128' else order
                t=terms[targets];total=t.sum(axis=1);label=independent.labels[np.ix_(targets,ii)]
                valid=(t>1e-14)&(total[:,None]>1e-14)&(label>=0)
                weights=en[targets,None]*t/np.maximum(total[:,None],1e-100)
                W=np.bincount(label[valid],weights=weights[valid],minlength=len(independent.ops))
                common=np.zeros(len(independent.ops));np.maximum.at(common,label[valid],t[valid])
                preselected=sorted(np.flatnonzero(common>0),key=lambda i:(-common[i],independent.ops[i]))[:32]
                for operator_mode in ('32','all'):
                    candidates=preselected if operator_mode=='32' else list(range(len(independent.ops)))
                    allowed=[i for i in candidates if eligible[i]]
                    metrics={'full':W*gamma/cost,'residual':W,'CIgradient':np.array(gradients),'same_pool_QRE':np.array(qre)}
                    top={key:sorted(allowed,key=lambda i:(-value[i],independent.ops[i]))[:2] for key,value in metrics.items()}
                    entries.append(dict(targets=target_mode,operators=operator_mode,target_count=len(targets),candidate_count=len(candidates),
                                        eligible_count=len(allowed),sum_W=float(W.sum()),top2=top,
                                        top2_scores={key:[float(metrics[key][i]) for i in indices] for key,indices in top.items()}))
            native=next(e for e in entries if e['targets']=='all' and e['operators']=='all')
            actual=[independent.opindex[(tuple(p['source']),tuple(p['target']))] for p in parent['selected']]
            # The independent H can differ at roundoff; check score optimality
            # and record any near-tie rather than forcing operator identity.
            scores=Wfull*gamma/cost;allowed=np.flatnonzero(eligible)
            cut=min((scores[i] for i in actual),default=0);omitted=[i for i in allowed if i not in actual]
            violation=max((scores[i] for i in omitted),default=0)-cut;assert violation<1e-9
            ideal=sorted(np.flatnonzero(trueeligible),key=lambda i:(-Wfull[i]*truegamma[i]/cost[i],independent.ops[i]))[:2]
            rows.append(dict(case=case,source_seed=120900,call=rec['call'],CI_dimension=len(ids),parent_model_shots=sum(parent['observed'].values()),
                variants=entries,positive_true_gamma=int(trueeligible.sum()),false_zero_gamma=int(falsezero.sum()),
                false_zero_with_W_above_1em12=int(np.sum(falsezero&(Wfull>1e-12))),
                independent_parent_probability_error=probability_error,
                ideal_gamma_top2=ideal,observed_gamma_selected=actual,ideal_top2_contains_false_zero=bool(any(falsezero[i] for i in ideal)),
                expected_false_zero_counts={str(N):float(np.sum((1-truegamma[trueeligible])**N)) for N in (32,64,128,512,2048)},
                independent_top2_matches_record=set(native['top2']['full'])==set(actual),max_ranking_roundoff_violation=float(max(0,violation))))
    assert len(rows)==16
    comparisons=[]
    for method in ('full','residual','CIgradient','same_pool_QRE'):
        for left,right,name in [(('128','32'),('all','32'),'target_cap_only_with32operators'),
                                (('128','32'),('128','all'),'operator_cap_only_with128targets'),
                                (('128','32'),('all','all'),'both_caps_removed')]:
            changed=0
            for r in rows:
                a=next(v for v in r['variants'] if (v['targets'],v['operators'])==left)
                b=next(v for v in r['variants'] if (v['targets'],v['operators'])==right)
                changed+=set(a['top2'][method])!=set(b['top2'][method])
            comparisons.append(dict(method=method,comparison=name,contexts_changed=changed,contexts=16))
    result=dict(status='COMPLETED_DIAGNOSTIC',new_constructions=0,new_model_shots=0,actual_QPU_shots=0,
                correlated_contexts=16,independent_performance_trials=False,bounds=bounds,rows=rows,comparisons=comparisons,
                scope='Fixed contexts from2predeclared full/full seed120900 trajectories; rank changes do not establish energy improvement')
    write(BASE/'fixed-context-diagnostic.json',result)
    print(json.dumps(dict(contexts=16,bounds=bounds,comparisons=comparisons,
                         contexts_with_false_zero=sum(r['false_zero_gamma']>0 for r in rows),
                         contexts_ideal_top2_contains_false_zero=sum(r['ideal_top2_contains_false_zero'] for r in rows))),flush=True)

if __name__=='__main__':main()
