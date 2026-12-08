"""Separate QRE-like accessibility weighting from target-list truncation."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json
from qualification import OUTPUT,physical,write
from classical_controls import Solver
from benchmark.local_sampler_primitives import LocalQE
from benchmark.integral_connections import IntegralConnections
import numpy as np

def main():
    rows=[];snapshots=[]
    for case in ('BeH2_R2.5','H6_R2.2'):
        m,h,g=physical(case);solver=Solver(m,h,g);connections=IntegralConnections(solver.backend,parent_cap=128)
        source=OUTPUT/'score-search-v1/cap232/full/runs/matched232/joint-K4'/case/'120610/children/0/score-trajectories.json'
        for rec in json.loads(source.read_text())['records']:
            c=np.array(rec['CI_coefficients']);ids=rec['CI_ids'];ref=dict(zip(ids,c));E=rec['CI_energy_Ha']
            ext=connections.external(ids,c,E,denominator_floor=1e-4);en=dict(zip(map(int,ext['ids']),map(float,ext['en_energy_importance'])))
            order=np.lexsort((ext['ids'],-ext['hci_importance']))[:128];targets=set(map(int,ext['ids'][order]));sc={}
            for p in rec['operators']:
                o=p['operator'];op=LocalQE(tuple(o['source']),tuple(o['target']),o['n_qubits']);action=op.action(ref)
                all_score=sum(abs(a)*en.get(x,0.) for x,a in action.items() if x not in ref)
                target_score=sum(abs(a)*en.get(x,0.) for x,a in action.items() if x in targets)
                sc[op.identity]=(op,all_score,target_score,p['residual_priority'])
            for parent in rec['parents']:
                eligible=[d for d in parent['details'] if d['gamma']>0]
                if not eligible:continue
                def top(index):return [d['id'] for d in sorted(eligible,key=lambda d:(-sc[d['id']][index],sc[d['id']][0]))[:2]]
                alltop,cuttop,Wtop=top(1),top(2),top(3)
                rows.append(dict(case=case,call=rec['call'],parent_id=parent['parent_id'],external_targets=len(en),scored_targets=len(targets),
                    target_cut_changes_QRE_top2=set(alltop)!=set(cuttop),matched_targets_QRE_differs_W=set(cuttop)!=set(Wtop),
                    maximum_QRE_target_cut_difference=max(abs(s[1]-s[2]) for s in sc.values()),
                    maximum_matched_target_QRE_minus_W=max(abs(s[2]-s[3]) for s in sc.values())))
            snapshots.append(dict(case=case,call=rec['call'],parent_connection_truncated=ext['parent_truncated']))
    summary=[]
    for case in ('BeH2_R2.5','H6_R2.2'):
        g=[r for r in rows if r['case']==case]
        summary.append(dict(case=case,correlated_parent_contexts=len(g),QRE_target_cut_changes_top2=sum(r['target_cut_changes_QRE_top2'] for r in g),
            matched_targets_QRE_differs_W=sum(r['matched_targets_QRE_differs_W'] for r in g),
            max_target_cut_score_difference=max(r['maximum_QRE_target_cut_difference'] for r in g),
            max_matched_target_QRE_W_difference=max(r['maximum_matched_target_QRE_minus_W'] for r in g)))
    write(OUTPUT/'score-search-v1/target-scope-diagnostic.json',dict(status='COMPLETED',rows=rows,snapshots=snapshots,summary=summary,
        scope='two fixed full-score production trajectories; correlated contexts; no reoptimization, no new shots',
        clarification='same_pool_QRE matches the operator pool but sums over all returned external targets; RAACS W uses HCI-top128 targets. This diagnostic isolates that extra difference.'))
    print(json.dumps(summary),flush=True)

if __name__=='__main__':main()
