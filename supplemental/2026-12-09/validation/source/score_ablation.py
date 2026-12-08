"""One-factor RAACS score ablations, retaining a common proposal preselection.

The positive-activation eligibility filter remains in ALL arms. The noactivation
arm removes only its multiplicative weight, not the filter. These local-bank
gradient controls are not original global-pool ADAPT-QSCI.
"""
import argparse
import numpy as np
import run_experiment as base
from benchmark.local_sampler_primitives import local_proposals
from benchmark.ansatz import resources,measurement_equivalent_circuit
from frontierloop.beam import activation_fraction
from qualification import digest


class ScoreEngine(base.ControlledEngine):
    def __init__(self,*args,score_mode='native',**kwargs):
        self.score_mode=score_mode;self.selection_audit=[]
        super().__init__(*args,**kwargs)

    def global_proposals(self,parents):
        if self.score_mode!='gradient':return super().global_proposals(parents)
        ci=self.raw_ci({'observed':self.archive})
        proposed,scope=local_proposals(self.backend,self.connections,ci,128,32,True)
        self.proposal_calls+=1
        return proposed,scope

    def parent_proposals(self,parent,proposed):
        if self.score_mode=='native':return super().parent_proposals(parent,proposed)
        ranked=[];audit=[]
        for p in proposed:
            self.boundary();gamma=activation_fraction(p['operator'],parent['observed'])
            if gamma<=0:continue
            q=p['operator'].append(parent['circuit'],np.pi/8);q,_=measurement_equivalent_circuit(q)
            rr=resources(q,len(parent['actions'])+1,len(parent['actions'])+1)
            old=parent['metadata']['sampling_resources']
            cost=1+max(0,rr['cnot_count']-old['cnot_count'])+.5*max(0,rr['cnot_depth']-old['cnot_depth'])
            w=p['residual_priority']
            if self.score_mode=='noresource':value=w*gamma
            elif self.score_mode=='noactivation':value=w/cost
            elif self.score_mode=='residual':value=w
            elif self.score_mode=='gradient':value=abs(p['ci_gradient_proxy'])
            elif self.score_mode=='random':
                value=int(digest(['random-ablation',self.journal.run_id,parent['id'],str(p['operator'])])[:16],16)/2**64
            else:raise ValueError('Unknown ablation')
            ranked.append((value,p))
            audit.append(dict(operator=str(p['operator']),residual_priority=w,activation=gamma,
                              resource_denominator=cost,selection_value=value))
        fallback=not bool(ranked)
        self.selection_audit.append(dict(parent_id=parent['id'],mode=self.score_mode,
            active_eligible=len(ranked),fallback=fallback,rank_inputs=audit))
        if fallback:return self.proposals(parent)[0][:2]
        return [p for _,p in sorted(ranked,key=lambda z:(-z[0],z[1]['operator']))[:2]]

    def run(self):
        result=super().run()
        result.update(score_mode=self.score_mode,score_selection_audit=self.selection_audit,
                      positive_activation_filter_preserved=True,
                      local_gradient_control_is_original_ADAPT_QSCI=False)
        return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--case',required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--variant',required=True);p.add_argument('--screen-r',type=int,default=4)
    p.add_argument('--joint-r',type=int,default=4);p.add_argument('--bank-size',type=int,default=4)
    p.add_argument('--final-r',type=int,nargs='+',default=[4]);p.add_argument('--mode',default='native',
        choices=['native','noresource','noactivation','residual','gradient','random'])
    a=p.parse_args()
    if a.mode!='native' and a.mode not in a.variant:raise ValueError('Variant must identify its score mode')
    base.ControlledEngine=lambda *args,**kw:ScoreEngine(*args,score_mode=a.mode,**kw)
    base.run(a.case,a.seed,a.variant,a.screen_r,a.joint_r,a.bank_size,a.final_r)
