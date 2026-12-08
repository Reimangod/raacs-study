"""D128/K1 score comparison with qualified singlet CI at all three stages.

Full-pool means all canonical number/Sz-preserving local QE generators, no
parent/target/operator count caps. The 1e-12 coupling floor remains explicit.
This is a modified RAACS control, not an original-method reproduction.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import argparse,gzip,lzma,hashlib,json,time,traceback
from dataclasses import asdict
from itertools import combinations
from functools import lru_cache
import numpy as np
from qualification import OUTPUT,physical,write,digest,plain
import bank_budget_experiment as bank
from score_search_experiment import ScoreEngine
from benchmark.local_sampler_primitives import LocalQE,excitation_between,ci_gradient
from benchmark.integral_connections import IntegralConnections
from raacsnext.policy import action_key
from raacsnext.sampler import balanced_counts
from frontierloop.journal import Journal
from paperstudy.sparse_raacs import evolve
from spin_budget import Cache
from classical_controls import strip
from qiskit.quantum_info import Statevector

BASE=OUTPUT/'score-search-v2'
CRITERIA=('full','noactivation','noresource','residual','CIgradient','same_pool_QRE','random')
CASES=('BeH2_R2.5','H6_R2.2')
SCOPES=('bounded','full')

@lru_cache(None)
def operator_pool(n):
    ops=[]
    for arity in (1,2):
        supports=list(combinations(range(n),arity))
        for i,src in enumerate(supports):
            for dst in supports[i+1:]:
                if set(src).isdisjoint(dst) and sum(q%2 for q in src)==sum(q%2 for q in dst):
                    ops.append(LocalQE(src,dst,n))
    return tuple(sorted(ops))

def build_proposals(backend,connections,ci,scope,gradient=False):
    ext=connections.external(ci['selected_ids'],ci['coefficients'],ci['energy_Ha'],denominator_floor=1e-4)
    order=np.lexsort((ext['ids'],-ext['hci_importance']))
    if scope=='bounded':order=order[:128]
    targets=ext['ids'][order];weights=ext['en_energy_importance'][order]
    matrix=backend.matrix(targets,ci['selected_ids']) if len(targets) else np.empty((0,len(ci['selected_ids'])))
    entries={}
    def empty(op):return dict(operator=op,residual_priority=0.,common_bank_priority=0.)
    for x,weight,row in zip(targets,weights,matrix):
        terms=abs(row*ci['coefficients']);total=float(terms.sum())
        if total<=1e-14:continue
        for y,term in zip(ci['selected_ids'],terms):
            if term<=1e-14:continue
            op=excitation_between(y,int(x),backend.n_qubits)
            if op is None:continue
            p=entries.setdefault(op,empty(op));p['residual_priority']+=float(weight*term/total)
            p['common_bank_priority']=max(p['common_bank_priority'],float(term))
    nonzero_patterns=len(entries)
    if scope=='full':
        for op in operator_pool(backend.n_qubits):entries.setdefault(op,empty(op))
        selected=[entries[op] for op in sorted(entries)]
    elif scope=='bounded':selected=sorted(entries.values(),key=lambda p:(-p['common_bank_priority'],p['operator']))[:32]
    else:raise ValueError(scope)
    for p in selected:p['ci_gradient_proxy']=None
    if gradient:
        if scope=='full':
            # All matrix elements needed for H|c> are already available from
            # untruncated single/double external connections and internal H.
            hv=dict(zip(map(int,ext['ids']),ext['partial_residual']))
            hv.update(zip(ci['selected_ids'],backend.matrix(ci['selected_ids'],ci['selected_ids'])@ci['coefficients']))
            reference=dict(zip(ci['selected_ids'],ci['coefficients']))
            for p in selected:
                action=p['operator'].action(reference)
                p['ci_gradient_proxy']=float(2*sum(np.conj(hv.get(x,0))*a for x,a in action.items()).real)
        else:
            for p in selected:p['ci_gradient_proxy']=ci_gradient(backend,p['operator'],ci)
    info=dict(returned_external_targets=len(ext['ids']),screened_targets_considered=len(targets),
              unique_nonzero_path_patterns=nonzero_patterns,returned_operator_candidates=len(selected),
              target_ids=list(map(int,targets)),parent_cap=connections.parent_cap,coupling_floor=connections.floor,
              parent_truncated=ext['parent_truncated'],residual_scope=ext['residual_scope'],
              full_pool_constructed=scope=='full',FCI_used=False)
    return selected,info,ext

class Engine(ScoreEngine):
    def __init__(self,*args,criterion,scope,**kwargs):
        self.criterion=criterion;self.scope=scope
        super().__init__(*args,**kwargs)
        self.connections=IntegralConnections(self.backend,coupling_floor=1e-12,parent_cap=128 if scope=='bounded' else None)

    def raw_ci(self,member):
        before=len(self.bundle_cache.cache)
        sol,info=self.bundle_cache.evaluate(member['observed'],128)
        if len(self.bundle_cache.cache)>before:self.ci_calls+=1
        else:self.ci_cache_hits+=1
        return dict(selected_ids=sol['ids'],coefficients=sol['coefficients'],energy_Ha=sol['energy_Ha'],
                    actual_dimension=sol['actual_d'],singlet_dimension=sol['singlet_dimension'],
                    D_cap=128,spin_complete=True,full_S2_vector_norm=sol['full_S2_vector_norm'],selection=info)

    def energy(self,bank_members,r=8):
        self.boundary();order=sorted(bank_members,key=action_key)
        counts,_=balanced_counts([m['observed'] for m in order],int(digest(
            ['balanced-pilot',self.journal.run_id,[(m['id'],sorted(m['observed'].items())) for m in order]])[:16],16))
        return self.raw_ci(dict(observed=counts))['energy_Ha']

    def global_proposals(self,parents):
        self.boundary();self.proposal_ci=self.raw_ci(dict(observed=self.archive))
        proposed,scope,ext=build_proposals(self.backend,self.connections,self.proposal_ci,self.scope,self.criterion=='CIgradient')
        self.proposal_calls+=1
        if self.criterion=='same_pool_QRE':self.en=dict(zip(map(int,ext['ids']),map(float,ext['en_energy_importance'])))
        self.score_records.append(dict(call=self.proposal_calls,CI_ids=self.proposal_ci['selected_ids'],
            CI_coefficients=self.proposal_ci['coefficients'],CI_energy_Ha=self.proposal_ci['energy_Ha'],
            CI_spin_norm=self.proposal_ci['full_S2_vector_norm'],CI_selection=self.proposal_ci['selection'],
            operators=[dict(operator=asdict(p['operator']),residual_priority=p['residual_priority'],
                common_bank_priority=p['common_bank_priority'],ci_gradient_proxy=p['ci_gradient_proxy']) for p in proposed],
            scope=scope,parents=[]))
        return proposed,scope

    def run(self):
        result=bank.Engine.run(self)
        # Opaque IDs are exactly reconstructible from the complete operator
        # fields. Avoid storing their repeated hexadecimal spelling; no score,
        # observation, candidate, or random seed is discarded.
        for record in self.score_records:
            for parent in record['parents']:
                for detail in parent['details']:
                    op=detail['operator']
                    assert detail['id']==LocalQE(tuple(op['source']),tuple(op['target']),op['n_qubits']).identity
                    del detail['id']
        data=json.dumps(dict(criterion=self.criterion,scope=self.scope,records=self.score_records,
                             fallback_calls=self.fallback_calls,operator_IDs_reconstructible_from_fields=True),default=plain,allow_nan=False).encode()
        path=self.directory/'score-trajectories.json.xz';path.write_bytes(lzma.compress(data))
        result.update(score_criterion=self.criterion,score_scope=self.scope,score_fallback_calls=self.fallback_calls,
                      connection_statistics=asdict(self.connections.statistics))
        return result

def run(case,seed,criterion,scope,engineering=False):
    assert case in CASES and criterion in CRITERIA and scope in SCOPES
    config=dict(case=case,seed=int(seed),criterion=criterion,scope=scope,engineering=engineering,
                D_score=128,D_search=128,D_final=128,K=1,max_QE_length=8,candidate_cap=64,
                total_model_shots=100000,CPU_cap=300,modified_RAACS=True,
                CI_rule='HF-forced frequency knapsack, spin-complete, strict singlet',
                parent_cap=128 if scope=='bounded' else None,coupling_floor=1e-12,denominator_floor=1e-4)
    folder=BASE/('engineering' if engineering else 'runs')/scope/criterion/case/str(seed)
    if (folder/'result.json').exists():
        old=json.loads((folder/'result.json').read_text());assert old['config']==config;return old
    if (folder/'started.json').exists():raise RuntimeError('Reconcile nonterminal trial before rerun '+str(folder))
    write(folder/'started.json',dict(config=config,pid=os.getpid(),unix=time.time()))
    start=time.perf_counter();cpu=time.process_time();m,h,g=physical(case)
    rid=digest(['score-search-v2',config,m['problem_id']]);journal=None
    try:
        journal=Journal(m,folder/'construction',rid,100000,ledger_path=folder/'construction/ledger.sqlite')
        engine=Engine(m,h,g,journal,folder/'construction',100000,300,K=1,candidate_cap=64,criterion=criterion,scope=scope)
        result=engine.run();final=result.pop('final_members');assert len(final)==1
        member=final[0]['member'];shots=final[0]['shots'];costs=journal.cost();journal.close();journal=None
        assert result['pilot_model_shots']+shots==100000 and shots>=50000
        state={m['hf_id']:1.+0j}
        for action in member['actions']:state=evolve(state,action,m['n_qubits'])
        norm=sum(abs(v)**2 for v in state.values());assert abs(norm-1)<1e-10
        prob={x:float(abs(a)**2/norm) for x,a in state.items()}
        dense=abs(Statevector.from_instruction(member['circuit']).data)**2;sparse=np.zeros_like(dense)
        for x,p in prob.items():sparse[x]=p
        parity=float(np.max(abs(dense-sparse)));assert parity<1e-10
        cache=Cache(m,h,g);readouts=[]
        for cap in (64,128,256):
            for exact,weights in ((False,member['observed']),(True,prob)):
                sol,info=cache.evaluate(weights,cap,exact);readouts.append({**strip(sol),**info})
        write(folder/'independent-final.json',dict(counts=member['observed'],shots=shots,probabilities=prob,
                actions=member['actions'],resources=member['metadata']['sampling_resources']))
        result.update(status='COMPLETED',config=config,run_id=rid,input_metadata=m,readouts=readouts,
                      primary=next(r for r in readouts if r['D_cap']==128 and not r['exact_probability']),
                      total_model_shots=100000,actual_QPU_shots=0,costs=costs,
                      circuit_probability_error=parity,final_shots=shots,total_CPU_seconds=time.process_time()-cpu,
                      total_wall_seconds=time.perf_counter()-start,final_evaluation_independent=True)
        write(folder/'result.json',result)
        print(json.dumps(dict(case=case,seed=seed,criterion=criterion,scope=scope,energy=result['primary']['energy_Ha'],
                              candidates=result['candidate_draws'],CPU=result['construction_CPU_seconds'],stop=result['construction_stop_reason'])),flush=True)
        return result
    except BaseException as exc:
        write(folder/'failure.json',dict(config=config,error=repr(exc),traceback=traceback.format_exc()));raise
    finally:
        if journal is not None:journal.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--case',required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--criterion',choices=CRITERIA,required=True);p.add_argument('--scope',choices=SCOPES,required=True)
    p.add_argument('--engineering',action='store_true');a=p.parse_args();run(a.case,a.seed,a.criterion,a.scope,a.engineering)
