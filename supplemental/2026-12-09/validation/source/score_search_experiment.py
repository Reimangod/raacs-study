"""End-to-end score ablation with the qualified D64 spin-complete objective.

Same-pool QRE is only a ranking control, never the full published algorithm.
The native fallback is retained and counted. Diagnostic counterfactual scores
are computed only during postprocessing, so they do not use trial CPU budgets.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,json,time
from dataclasses import asdict
import numpy as np
import bank_budget_experiment as bank
from qualification import OUTPUT,write,digest
from frontierloop.beam import activation_fraction
from benchmark.local_sampler_primitives import local_proposals
from benchmark.ansatz import measurement_equivalent_circuit,resources

CRITERIA=('full','noactivation','noresource','residual','CIgradient','same_pool_QRE','random','full_no_positive_filter')

class ScoreEngine(bank.Engine):
    criterion='full'
    forced_cap=64
    def __init__(self,*args,**kwargs):
        kwargs['candidate_cap']=self.forced_cap
        super().__init__(*args,**kwargs);self.score_records=[];self.fallback_calls=0

    def global_proposals(self,parents):
        self.proposal_ci=self.raw_ci({'observed':self.archive})
        proposed,scope=local_proposals(self.backend,self.connections,self.proposal_ci,128,32,self.criterion=='CIgradient')
        self.proposal_calls+=1
        if self.criterion=='same_pool_QRE':
            ext=self.connections.external(self.proposal_ci['selected_ids'],self.proposal_ci['coefficients'],
                self.proposal_ci['energy_Ha'],denominator_floor=1e-4)
            self.en=dict(zip(map(int,ext['ids']),map(float,ext['en_energy_importance'])))
        self.score_records.append(dict(call=self.proposal_calls,CI_ids=self.proposal_ci['selected_ids'],
            CI_coefficients=self.proposal_ci['coefficients'],CI_energy_Ha=self.proposal_ci['energy_Ha'],
            operators=[dict(operator=asdict(p['operator']),residual_priority=p['residual_priority'],
                common_bank_priority=p['common_bank_priority'],ci_gradient_proxy=p['ci_gradient_proxy']) for p in proposed],
            scope=scope,parents=[]))
        return proposed,scope

    def parent_proposals(self,parent,proposed):
        ranked=[];details=[]
        reference=dict(zip(self.proposal_ci['selected_ids'],self.proposal_ci['coefficients']))
        for p in proposed:
            self.boundary();op=p['operator'];gamma=activation_fraction(op,parent['observed'])
            eligible=gamma>0 or self.criterion=='full_no_positive_filter'
            cost=None;score=None
            if eligible:
                W=p['residual_priority']
                if self.criterion in ('full','noactivation','full_no_positive_filter'):
                    q,_=measurement_equivalent_circuit(op.append(parent['circuit'],np.pi/8))
                    rr=resources(q,len(parent['actions'])+1,len(parent['actions'])+1)
                    old=parent['metadata']['sampling_resources']
                    cost=1+max(0,rr['cnot_count']-old['cnot_count'])+.5*max(0,rr['cnot_depth']-old['cnot_depth'])
                if self.criterion in ('full','full_no_positive_filter'):score=W*gamma/cost
                elif self.criterion=='noactivation':score=W/cost
                elif self.criterion=='noresource':score=W*gamma
                elif self.criterion=='residual':score=W
                elif self.criterion=='CIgradient':score=abs(p['ci_gradient_proxy'])
                elif self.criterion=='same_pool_QRE':
                    score=sum(abs(a)*self.en.get(int(x),0.) for x,a in op.action(reference).items() if x not in reference)
                elif self.criterion=='random':
                    score=int(digest(['score-random',self.journal.run_id,self.proposal_calls,parent['id'],op.identity])[:16],16)/2**64
                else:raise ValueError(self.criterion)
                ranked.append((float(score),p))
            details.append(dict(operator=asdict(op),id=op.identity,gamma=gamma,cost=cost,score=score,eligible=eligible))
        fallback=not ranked
        if fallback:
            self.fallback_calls+=1;selected=self.proposals(parent)[0][:2]
        else:selected=[p for _,p in sorted(ranked,key=lambda z:(-z[0],z[1]['operator']))[:2]]
        self.score_records[-1]['parents'].append(dict(parent_id=parent['id'],actions=parent['actions'],
            observed=parent['observed'],details=details,selected=[asdict(p['operator']) for p in selected],fallback=fallback))
        return selected

    def run(self):
        result=super().run()
        write(self.directory/'score-trajectories.json',dict(criterion=self.criterion,records=self.score_records,
            fallback_calls=self.fallback_calls,reference='paid observed-archive CI, not sampler wavefunction'))
        result.update(score_criterion=self.criterion,score_fallback_calls=self.fallback_calls)
        return result


def run(case,seed,criterion,cap,engineering=False):
    if criterion not in CRITERIA or cap not in (64,232):raise ValueError('Unregistered condition')
    # The runner and journals remain the qualified prior implementation.
    # Namespace is included in the hashed run ID and therefore all RNG streams.
    ScoreEngine.criterion=criterion;ScoreEngine.forced_cap=cap;bank.Engine=ScoreEngine
    namespace=f'score-search-v1'+('-engineering' if engineering else '')+f'/cap{cap}/{criterion}'
    result=bank.run(case,seed,'joint',4,f'matched{cap}',namespace)
    directory=OUTPUT/namespace/f'runs/matched{cap}/joint-K4'/case/str(seed)
    write(directory/'score-protocol.json',dict(criterion=criterion,actual_candidate_cap=cap,
        D_cap=64,K=4,max_QE_length=8,total_model_shots=100000,
        CPU_cap=60,engineering=engineering,common_pool='HCI-preselected local QE32, target128, observed archive CI64',
        source='score_search_experiment.py',full_QRE_implementation=False))
    assert all(c['candidate_cap']==cap for c in result['children'])
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--case',required=True);p.add_argument('--seed',required=True,type=int)
    p.add_argument('--criterion',required=True);p.add_argument('--cap',required=True,type=int);p.add_argument('--engineering',action='store_true')
    a=p.parse_args();run(a.case,a.seed,a.criterion,a.cap,a.engineering)
