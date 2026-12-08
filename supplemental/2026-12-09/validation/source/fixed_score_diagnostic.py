"""Exact one-step diagnostic of scores on the SAME frozen candidate pools.

Not a new sampling algorithm or full QRE implementation. References and parent
circuits come from paid observations in old native RAACS trajectories. Exact
probabilities are used only to assess a counterfactual one-parent replacement.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,sqlite3,time,hashlib,csv
from pathlib import Path
from io import BytesIO
from collections import defaultdict
from dataclasses import asdict
import numpy as np
from qualification import OUTPUT,physical,write,digest
from classical_controls import Solver,populations,product_ids
from alignment_experiment import select_raw
from benchmark.integral_connections import IntegralConnections
from benchmark.local_sampler_primitives import local_proposals,observed_ci
from benchmark.ansatz import resources,measurement_equivalent_circuit
from frontierloop.beam import activation_fraction
from raacsnext.sampler import circuit_from_actions,merge_counts
from paperstudy.sparse_raacs import evolve


def main():
    out=OUTPUT/'fixed-score-diagnostic';out.mkdir(exist_ok=True)
    if (out/'results.json').exists():raise RuntimeError('Already completed; do not rerun')
    protocol=dict(cases=['BeH2_R2.5','H6_R2.2'],construction_seed=120200,source_variant='phase2-native',
        pre_depths=[2,5,8],final_D=64,spaces=['raw','product'],angles=[-np.pi/4,-np.pi/8,np.pi/8,np.pi/4],
        candidate_pool='identical native local HCI-preselected32, target128, proposal raw CI64, parent cap128',
        reference='same measured-archive CI vector for W, QRE-like score, and CI gradient',
        comparison='exact equal-weight circuit mixture after replacing one parent; choose best of four fixed angles',
        exact_probabilities_only_for_diagnostics=True,actual_QPU_shots=0,
        QRE_scope='same QE pool and denominator floor1e-4; no QRE reference preparation, projector, CEN2, or full method claim',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    write(out/'protocol.json',protocol);tick=time.perf_counter();allrows=[];decisions=[];cache={};hashes=[]
    for case in protocol['cases']:
        m,h,g=physical(case);solver=Solver(m,h,g);backend=solver.backend
        connections=IntegralConnections(backend,parent_cap=128)
        folder=OUTPUT/'runs'/protocol['source_variant']/case/str(protocol['construction_seed'])
        db=sqlite3.connect('file:'+str(folder/'draws.sqlite')+'?mode=ro',uri=True);draws=[]
        for q,payload,metadata in db.execute('SELECT request,counts,metadata FROM draws ORDER BY rowid'):
            request=json.loads(q)
            with np.load(BytesIO(payload),allow_pickle=False) as data:counts={int(x):int(v) for x,v in zip(data['ids'],data['counts'])}
            draws.append(dict(request=request,counts=counts,metadata=json.loads(metadata)))
        db.close();hashes.append(dict(path=str((folder/'draws.sqlite').relative_to(OUTPUT)),sha256=hashlib.sha256((folder/'draws.sqlite').read_bytes()).hexdigest()))
        def energy(prob,space):
            if space=='raw':ids=select_raw(m,prob,64,True)
            else:
                freq=defaultdict(float)
                for x,p in prob.items():
                    if p<=1e-24:continue
                    a,b=populations(x,m['norb']);freq[a]+=p;freq[b]+=p
                hf=(1<<m['nalpha'])-1
                ss=[hf]+sorted((x for x in freq if x!=hf),key=lambda x:(-round(freq[x],14),x))[:7]
                ids=product_ids(ss,m['norb'])
            key=(case,tuple(ids))
            if key not in cache:cache[key]=solver.solve(ids)['energy_Ha']
            return cache[key]
        def probability(actions):
            state={m['hf_id']:1.+0j}
            for action in actions:state=evolve(state,action,m['n_qubits'])
            norm=sum(abs(v)**2 for v in state.values())
            if abs(norm-1)>1e-10:raise RuntimeError('Norm failure')
            return {x:float(abs(v)**2/norm) for x,v in state.items()}
        def mix(probs):
            total=defaultdict(float)
            for p in probs:
                for x,v in p.items():total[x]+=v/len(probs)
            return dict(total)
        for depth in protocol['pre_depths']:
            stage_path=folder/'stages'/f'{depth}.json';stage=json.loads(stage_path.read_text())
            hashes.append(dict(path=str(stage_path.relative_to(OUTPUT)),sha256=hashlib.sha256(stage_path.read_bytes()).hexdigest()))
            available=[row for row in draws if row['request']['role']=='initial-HF' or
                       (isinstance(row['request']['role'],list) and row['request']['role'][0]=='beam-screen' and row['request']['role'][1]<depth)]
            byid={row['request']['circuit_id']:row for row in available}
            parents=[byid[x] for x in stage['frontier_ids']]
            archive=merge_counts([row['counts'] for row in available]);ci=observed_ci(backend,archive,m['hf_id'],m['nalpha'],m['nbeta'],64)
            proposals,scope=local_proposals(backend,connections,ci,128,32,True)
            ext=connections.external(ci['selected_ids'],ci['coefficients'],ci['energy_Ha'],denominator_floor=1e-4)
            en=dict(zip(map(int,ext['ids']),map(float,ext['en_energy_importance'])))
            reference=dict(zip(ci['selected_ids'],ci['coefficients']));existing=set(reference)
            probs=[probability(p['request']['actions']) for p in parents]
            before={space:energy(mix(probs),space) for space in protocol['spaces']}
            for parent_index,parent in enumerate(parents):
                actions=parent['request']['actions'];circuit=circuit_from_actions(m,actions)
                old=parent['metadata']['sampling_resources'];candidate_rows=[]
                for j,p in enumerate(proposals):
                    op=p['operator'];gamma=activation_fraction(op,parent['counts'])
                    qc,_=measurement_equivalent_circuit(op.append(circuit,np.pi/8))
                    rr=resources(qc,len(actions)+1,len(actions)+1)
                    cost=1+max(0,rr['cnot_count']-old['cnot_count'])+.5*max(0,rr['cnot_depth']-old['cnot_depth'])
                    W=p['residual_priority'];qre=sum(abs(a)*en.get(int(x),0.) for x,a in op.action(reference).items() if x not in existing)
                    score=dict(full=W*gamma/cost,noactivation=W/cost,noresource=W*gamma,residual=W,
                        CIgradient=abs(p['ci_gradient_proxy']),same_pool_QRE=float(qre),
                        random=int(digest([case,depth,parent_index,j,'fixed-score-random'])[:16],16)/2**64)
                    outcomes={space:[] for space in protocol['spaces']}
                    for angle in protocol['angles']:
                        child=probability(actions+[{**asdict(op),'theta':float(angle)}])
                        replacement=list(probs);replacement[parent_index]=child;distribution=mix(replacement)
                        for space in protocol['spaces']:outcomes[space].append(energy(distribution,space))
                    row=dict(case=case,pre_depth=depth,parent_id=parent['request']['circuit_id'],candidate=j,
                        operator=str(op),activation=gamma,resource_denominator=cost,scores=score,
                        reference_CI_dimension=len(ci['selected_ids']),outcomes=outcomes,
                        best_gain_mHa={space:1000*(before[space]-min(values)) for space,values in outcomes.items()})
                    allrows.append(row);candidate_rows.append((op,row))
                for criterion in list(candidate_rows[0][1]['scores'])+['full_without_positive_filter']:
                    eligible=candidate_rows if criterion=='full_without_positive_filter' else [(op,r) for op,r in candidate_rows if r['activation']>0]
                    if not eligible:continue
                    key='full' if criterion=='full_without_positive_filter' else criterion
                    selected=sorted(eligible,key=lambda x:(-x[1]['scores'][key],x[0]))[:2]
                    for space in protocol['spaces']:
                        best=max(r['best_gain_mHa'][space] for _,r in eligible)
                        chosen=max(r['best_gain_mHa'][space] for _,r in selected)
                        decisions.append(dict(case=case,pre_depth=depth,parent_id=parent['request']['circuit_id'],space=space,
                            criterion=criterion,candidates=len(eligible),selected_candidates=[r['candidate'] for _,r in selected],
                            best_available_gain_mHa=best,selected_gain_mHa=chosen,regret_mHa=best-chosen,
                            selected_reaches_best=abs(best-chosen)<1e-6))
                write(out/'status.json',dict(case=case,depth=depth,parent_index=parent_index,candidate_rows=len(allrows),decisions=len(decisions)))
    grouped=defaultdict(list)
    for r in decisions:grouped[(r['case'],r['space'],r['criterion'])].append(r)
    summary=[dict(case=k[0],space=k[1],criterion=k[2],contexts=len(v),
                  mean_regret_mHa=float(np.mean([r['regret_mHa'] for r in v])),
                  mean_selected_gain_mHa=float(np.mean([r['selected_gain_mHa'] for r in v])),
                  best_hit_fraction=float(np.mean([r['selected_reaches_best'] for r in v]))) for k,v in sorted(grouped.items())]
    write(out/'results.json',dict(status='COMPLETED',protocol=protocol,source_hashes=hashes,candidates=allrows,
        decisions=decisions,summary=summary,unique_CI_spaces=len(cache),wall_seconds=time.perf_counter()-tick,
        limitation='Six frozen snapshots from two previously studied trajectories; correlated parent contexts, not independent optimization trials or a full QRE comparison'))
    with (out/'summary.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    print(json.dumps(dict(status='COMPLETED',candidate_rows=len(allrows),decisions=len(decisions),unique_CI_spaces=len(cache))),flush=True)


if __name__=='__main__':main()
