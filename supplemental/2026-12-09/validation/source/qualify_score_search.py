"""Check scores on complete engineering trajectories using archived H."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json
import numpy as np
from scipy import sparse
from qiskit.quantum_info import Statevector
from qualification import OUTPUT,REFERENCES,physical,write,digest
from score_search_experiment import CRITERIA
from benchmark.local_sampler_primitives import LocalQE
from benchmark.ansatz import measurement_equivalent_circuit,resources
from raacsnext.sampler import circuit_from_actions
from frontierloop.beam import BeamEngine
from types import SimpleNamespace

def main():
    case='H6_R2.2';m,_,_=physical(case);H=sparse.load_npz(REFERENCES/case/'hamiltonian.npz')
    rows=[];scores_checked=native_checks=finite_checks=0;max_error=max_gradient_error=0.
    for criterion in CRITERIA:
        folder=OUTPUT/'score-search-v1-engineering/cap232'/criterion/'runs/matched232/joint-K4'/case/'120600'
        result=json.loads((folder/'result.json').read_text());child=result['children'][0]
        assert result['total_model_shots']==100000 and child['candidate_cap']==232
        trajectory=json.loads((folder/'children/0/score-trajectories.json').read_text())
        assert trajectory['criterion']==criterion
        for record in trajectory['records']:
            ids=record['CI_ids'];c=np.array(record['CI_coefficients'],complex);E=record['CI_energy_Ha']
            v=np.zeros(H.shape[0],complex);v[ids]=c;hv=H@v
            assert np.linalg.norm(hv[ids]-E*c)<1e-8
            residual=hv-E*v;en=abs(residual)**2/np.maximum(abs(E-H.diagonal()),1e-4);en[ids]=0
            lookup={tuple(row['operator']['source']+row['operator']['target']):row for row in record['operators']}
            for parent in record['parents']:
                counts={int(k):v for k,v in parent['observed'].items()};qc=circuit_from_actions(m,parent['actions'])
                old=resources(measurement_equivalent_circuit(qc)[0],len(parent['actions']),len(parent['actions']))
                candidates=[];nativeproposals=[]
                for d in parent['details']:
                    op=LocalQE(tuple(d['operator']['source']),tuple(d['operator']['target']),m['n_qubits'])
                    original=lookup[op.source+op.target];W=original['residual_priority']
                    src=sum(1<<(m['n_qubits']-1-q) for q in op.source);dst=sum(1<<(m['n_qubits']-1-q) for q in op.target)
                    gamma=sum(n for x,n in counts.items() if ((x&src)==src and not(x&dst)) or ((x&dst)==dst and not(x&src)))/sum(counts.values())
                    assert abs(gamma-d['gamma'])<1e-14
                    nativeproposals.append(dict(operator=op,residual_priority=W))
                    if not d['eligible']:assert gamma==0 and criterion!='full_no_positive_filter';continue
                    if d['cost'] is not None:
                        q,_=measurement_equivalent_circuit(op.append(qc,np.pi/8));r=resources(q,len(parent['actions'])+1,len(parent['actions'])+1)
                        cost=1+max(0,r['cnot_count']-old['cnot_count'])+.5*max(0,r['cnot_depth']-old['cnot_depth'])
                        assert cost==d['cost']
                    if criterion in ('full','full_no_positive_filter'):expected=W*gamma/cost
                    elif criterion=='noactivation':expected=W/cost
                    elif criterion=='noresource':expected=W*gamma
                    elif criterion=='residual':expected=W
                    elif criterion in ('CIgradient','same_pool_QRE'):
                        action=op.action(dict(zip(ids,c)))
                        expected=abs(2*sum(np.conj(hv[x])*a for x,a in action.items()).real) if criterion=='CIgradient' else sum(abs(a)*en[x] for x,a in action.items() if x not in ids)
                        if criterion=='CIgradient' and finite_checks<8 and expected>1e-6:
                            eps=1e-5
                            plus=Statevector(v).evolve(op.circuit(eps)).data;minus=Statevector(v).evolve(op.circuit(-eps)).data
                            numerical=abs(((np.vdot(plus,H@plus)-np.vdot(minus,H@minus))/(2*eps)).real)
                            max_gradient_error=max(max_gradient_error,abs(numerical-expected));finite_checks+=1
                    elif criterion=='random':expected=int(digest(['score-random',child['run_id'],record['call'],parent['parent_id'],op.identity])[:16],16)/2**64
                    error=abs(expected-d['score']);max_error=max(max_error,error);scores_checked+=1
                    assert error<1e-8
                    candidates.append((d['score'],op))
                if not parent['fallback']:
                    selected=[op for _,op in sorted(candidates,key=lambda z:(-z[0],z[1]))[:2]]
                    actual=[LocalQE(tuple(x['source']),tuple(x['target']),m['n_qubits']) for x in parent['selected']]
                    assert selected==actual
                    if criterion=='full':
                        member=dict(observed=counts,circuit=qc,actions=parent['actions'],metadata=dict(sampling_resources=old))
                        expected_native=BeamEngine.parent_proposals(SimpleNamespace(boundary=lambda:None),member,nativeproposals)
                        assert [p['operator'] for p in expected_native]==actual;native_checks+=1
        rows.append(dict(criterion=criterion,candidates=result['total_candidate_draws'],stop=child['construction_stop_reason'],fallbacks=child['score_fallback_calls']))
    assert native_checks>0 and finite_checks>0 and max_gradient_error<1e-7
    audit=dict(status='PASSED',engineering_trials=len(rows),score_values_checked=scores_checked,
        max_score_difference=max_error,native_full_rank_checks=native_checks,
        independent_gradient_finite_differences=finite_checks,max_gradient_difference=max_gradient_error,
        trials=rows,scope='Ranking formulas and full engine pilot; no full QRE implementation claim')
    write(OUTPUT/'score-search-v1-qualification.json',audit);print(json.dumps(audit),flush=True)

if __name__=='__main__':main()
