"""Joint versus independent circuit construction under equal total budgets.

Both stages optimize the same frequency-packed spin-complete D64 space.
Candidate-limited runs retain and select a partially evaluated final depth;
they do not discard paid candidates merely because the quota was exhausted.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,json,time,traceback
from dataclasses import asdict
import numpy as np
from qualification import OUTPUT,physical,write,digest
import run_experiment # registers the isolated native output root
from spin_budget import Cache
from frontierloop.beam import BeamEngine,spin_strings
from frontierloop.journal import Journal,circuit_id
from raacsnext.policy import BoundaryStop,numeric_choice,resource_key,action_key
from raacsnext.sampler import balanced_counts
from paperstudy.sparse_raacs import evolve
from classical_controls import strip
from qiskit.quantum_info import Statevector


class Engine(BeamEngine):
    def __init__(self,*args,K=4,candidate_cap=None,**kwargs):
        super().__init__(*args,**kwargs);self.K=K;self.candidate_cap=candidate_cap;self.candidate_draws=0
        self.bundle_cache=Cache(self.meta,self.h1,self.eri,backend=self.backend)

    def energy(self,bank,r=8):
        self.boundary();order=sorted(bank,key=action_key)
        counts,_=balanced_counts([x['observed'] for x in order],int(digest(
            ['balanced-pilot',self.journal.run_id,[(m['id'],sorted(m['observed'].items())) for m in order]])[:16],16))
        before=len(self.bundle_cache.cache);sol,_=self.bundle_cache.evaluate(counts,64)
        if len(self.bundle_cache.cache)>before:self.ci_calls+=1
        else:self.ci_cache_hits+=1
        return sol['energy_Ha']

    def select_bank(self,candidates):
        remaining=list(candidates);selected=[]
        for _ in range(min(self.K,len(remaining))):
            self.boundary()
            winner=numeric_choice(remaining,lambda m:self.energy(selected+[m],64),
                lambda m:(resource_key(selected+[m]),tuple(x['id'] for x in selected+[m])))
            selected.append(winner);remaining=[m for m in remaining if m['id']!=winner['id']]
        return sorted(selected,key=action_key)

    def run(self):
        hf=self.record_measure([],32,'initial-HF');frontier=[hf];best_bank=[hf];best_energy=self.energy(best_bank,64)
        stop='DEPTH_CAP';seen={hf['id']};completed_depth=0
        for depth in range(1,9):
            record=dict(depth=depth,frontier_ids=[m['id'] for m in frontier],completed=False)
            try:
                self.boundary();proposals,scope=self.global_proposals(frontier);candidates=[];quota=False
                for parent in sorted(frontier,key=action_key):
                    if quota:break
                    for p in self.parent_proposals(parent,proposals):
                        if quota:break
                        for angle in (-np.pi/4,-np.pi/8,np.pi/8,np.pi/4):
                            actions=parent['actions']+[{**asdict(p['operator']),'theta':float(angle)}]
                            cid=circuit_id(self.meta,actions)
                            if cid in seen:continue
                            if self.candidate_cap is not None and self.candidate_draws>=self.candidate_cap:
                                quota=True;break
                            child=self.record_measure(actions,64,['beam-screen',depth,parent['id'],p['operator'].identity,float(angle)])
                            self.candidate_draws+=1;seen.add(cid)
                            candidates.append(dict(member=child,score=self.energy([child],16)))
                if not candidates:stop='CANDIDATE_CAP' if quota else 'NO_ACTIVE_NEW_PROPOSALS';break
                old_strings=set().union(*(spin_strings(m,self.meta['norb']) for m in frontier));pool=list(candidates);chosen=[]
                for _ in range(min(8,len(pool))):
                    winner=numeric_choice(pool,lambda x:x['score'],lambda x:(
                        -len(spin_strings(x['member'],self.meta['norb'])-old_strings),resource_key([x['member']]),x['member']['id']))
                    chosen.append(winner['member']);pool=[x for x in pool if x['member']['id']!=winner['member']['id']]
                frontier=self.select_bank(chosen);value=self.energy(frontier,64)
                if value<best_energy-1e-8 or (abs(value-best_energy)<=1e-8 and
                    (resource_key(frontier),tuple(m['id'] for m in frontier))<
                    (resource_key(best_bank),tuple(m['id'] for m in best_bank))):best_bank=list(frontier);best_energy=value
                completed_depth=depth;record.update(completed=True,candidates_measured=len(candidates),preselected=len(chosen),
                    proposal_scope=scope,frontier_energy_Ha=value,best_pilot_energy_Ha=best_energy,
                    best_bank_ids=[m['id'] for m in best_bank],pilot_used=self.pilot_used,
                    partial_depth_due_to_quota=quota,cumulative_candidate_draws=self.candidate_draws,
                    construction_CPU_seconds=time.process_time()-self.cpu)
                self.decisions.append(record);write(self.directory/'stages'/f'{depth}.json',record)
                if quota or (self.candidate_cap is not None and self.candidate_draws>=self.candidate_cap):stop='CANDIDATE_CAP';break
            except BoundaryStop as exc:
                stop=str(exc);record.update(boundary_stop=stop,pilot_used=self.pilot_used)
                self.decisions.append(record);write(self.directory/'stages'/f'{depth}.json',record);break
        construction_cpu=time.process_time()-self.cpu;remaining=self.budget-self.pilot_used
        if remaining<self.budget/2:raise RuntimeError('Independent final reserve violated')
        final=[];best_bank=sorted(best_bank,key=action_key)
        for i,m in enumerate(best_bank):
            shots=remaining//len(best_bank)+(i<remaining%len(best_bank))
            child=self.journal.measure(self.meta,m['actions'],shots,['independent-final',i,m['id']]);final.append(dict(member=child,shots=shots))
        return dict(final_members=final,pilot_model_shots=self.pilot_used,construction_stop_reason=stop,
            construction_CPU_seconds=construction_cpu,construction_CPU_cap=self.CPU_cap,completed_depth=completed_depth,
            bank_size=len(best_bank),candidate_draws=self.candidate_draws,candidate_cap=self.candidate_cap,
            best_pilot_bank_energy_Ha_selection_biased=best_energy,raw_observed_archive_unique=len(self.archive),
            proposal_calls=self.proposal_calls,ci_calls=self.ci_calls,ci_cache_hits=self.ci_cache_hits,
            named_H_requests=self.backend.matrix_entry_requests,reference_information_used=False,
            bundle_score_solves=len(self.bundle_cache.cache))


def run(case,seed,mode,K,quota,namespace='bank-budget'):
    if mode not in ('joint','independent') or K not in (1,2,4) or quota not in ('free','matched64','matched232'):
        raise ValueError('Unregistered condition')
    if mode=='independent' and K==1:raise ValueError('Duplicate K1 condition')
    config=dict(case=case,seed=seed,mode=mode,K=K,quota=quota,namespace=namespace,total_model_shots=100000,
        total_construction_CPU_cap=60,final_D_cap=64,objective='frequency-knapsack spin-complete bundles',max_QE_length=8)
    directory=OUTPUT/namespace/'runs'/quota/f'{mode}-K{K}'/case/str(seed)
    if (directory/'result.json').exists():
        old=json.loads((directory/'result.json').read_text())
        if old['config']!=config:raise RuntimeError('Configuration drift')
        return old
    if (directory/'started.json').exists():raise RuntimeError('Nonterminal outcome requires reconciliation')
    write(directory/'started.json',dict(config=config,pid=os.getpid(),started_unix=time.time()))
    tick=time.perf_counter();cpu=time.process_time();m,h,g=physical(case);children=[];members=[];states=[];finals=[]
    number=K if mode=='independent' else 1
    try:
        for index in range(number):
            child_dir=directory/'children'/str(index);run_id=digest(['spin-budget-bank-v1',config,index,m['problem_id']])
            journal=Journal(m,child_dir,run_id,100000//number,ledger_path=child_dir/'ledger.sqlite')
            try:
                engine=Engine(m,h,g,journal,child_dir,100000//number,60/number,
                    K=1 if mode=='independent' else K,candidate_cap=None if quota=='free' else int(quota.removeprefix('matched'))//number)
                child=engine.run();final=child.pop('final_members');child.update(costs=journal.cost(),run_id=run_id)
                if child['pilot_model_shots']+sum(x['shots'] for x in final)!=100000//number:raise RuntimeError('Child budget mismatch')
                for row in final:
                    member=row['member'];state={m['hf_id']:1.+0j}
                    for action in member['actions']:state=evolve(state,action,m['n_qubits'])
                    norm=sum(abs(v)**2 for v in state.values())
                    if abs(norm-1)>1e-10:raise RuntimeError('Norm mismatch')
                    prob={x:float(abs(v)**2/norm) for x,v in state.items()};vector=abs(Statevector.from_instruction(member['circuit']).data)**2
                    sparse=np.zeros_like(vector)
                    for x,p in prob.items():sparse[x]=p
                    parity=float(max(abs(vector-sparse)))
                    if parity>1e-10:raise RuntimeError('Independent circuit probability mismatch')
                    members.append(dict(id=member['id'],child=index,actions=member['actions'],final_shots=row['shots'],
                        resources=member['metadata']['sampling_resources'],probability_ids=list(prob),probability_values=list(prob.values()),
                        circuit_probability_error=parity))
                    states.append(prob);finals.append(member['observed'])
                children.append(child);write(child_dir/'result.json',child)
            finally:journal.close()
        counts,balancing=balanced_counts(finals,int(digest(['independent-final-balance',config])[:16],16))
        probabilities={}
        for prob in states:
            for x,p in prob.items():probabilities[x]=probabilities.get(x,0.)+p/len(states)
        cache=Cache(m,h,g);readouts=[]
        for cap in (16,32,64,128):
            for exact,weights in ((False,counts),(True,probabilities)):
                sol,info=cache.evaluate(weights,cap,exact);readouts.append({**strip(sol),**info})
        write(directory/'independent-final.json',dict(counts=counts,balancing=balancing))
        result=dict(status='COMPLETED',config=config,input_metadata=m,members=members,children=children,readouts=readouts,
            primary=next(r for r in readouts if r['D_cap']==64 and not r['exact_probability']),
            final_balance=balancing,total_model_shots=100000,actual_QPU_shots=0,
            pilot_model_shots=sum(c['pilot_model_shots'] for c in children),
            all_model_CNOT_applications=sum(c['costs']['all_model_CNOT_applications'] for c in children),
            total_candidate_draws=sum(c['candidate_draws'] for c in children),
            actual_circuits=len(members),distinct_final_circuits=len(set(x['id'] for x in members)),
            construction_CPU_seconds=sum(c['construction_CPU_seconds'] for c in children),
            total_CPU_seconds=time.process_time()-cpu,total_wall_seconds=time.perf_counter()-tick,
            final_evaluation_independent=True,reference_information_used=False,
            caveat='Equal total caps; independent children share no CI state or observations. Balanced final subsampling discards already-paid excess shots, not charged as new shots.')
        write(directory/'result.json',result)
        print(json.dumps(dict(config=config,energy=result['primary']['energy_Ha'],actual_d=result['primary']['actual_d'],
            candidate_draws=result['total_candidate_draws'],stop=[c['construction_stop_reason'] for c in children])),flush=True)
        return result
    except BaseException as exc:
        write(directory/'failure.json',dict(config=config,error=repr(exc),traceback=traceback.format_exc()));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--case',required=True);p.add_argument('--seed',required=True,type=int)
    p.add_argument('--mode',required=True);p.add_argument('--k',required=True,type=int);p.add_argument('--quota',required=True)
    p.add_argument('--namespace',default='bank-budget');a=p.parse_args();run(a.case,a.seed,a.mode,a.k,a.quota,a.namespace)
