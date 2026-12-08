"""Auditable, isolated RAACS experiments, with unchanged native baseline logic."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback
import numpy as np
from qualification import ROOT, OUTPUT, ORIGINAL, physical, write, digest
sys.path.insert(0,str(ROOT/'native'))
from pyscf import lib
import frontierloop.io as native_io
native_io.ROOT=OUTPUT
from frontierloop.spin_beam import SpinBeamEngine
from frontierloop.journal import Journal
from frontierloop.singlet import basis, diagonalize
from frontierloop.singlet_cache import SingletEnergyCache
from paperstudy.ci import common_strings, interleaved_to_blocked
from paperstudy.sparse_raacs import evolve
from raacsnext.sampler import merge_counts
from raacsnext.policy import numeric_choice, action_key, resource_key
from qiskit.quantum_info import Statevector
import ffsim


class ControlledEngine(SpinBeamEngine):
    def __init__(self,*args,screen_r=16,joint_r=64,bank_size=4,**kwargs):
        self.requested_screen_r=screen_r
        self.requested_joint_r=joint_r
        self.requested_bank_size=bank_size
        super().__init__(*args,**kwargs)

    def energy(self,bank,r=8):
        mapped={16:self.requested_screen_r,64:self.requested_joint_r}.get(r,r)
        return super().energy(bank,mapped)

    def select_bank(self,candidates):
        if self.requested_bank_size==4:
            return super().select_bank(candidates)
        remaining=list(candidates);selected=[]
        for _ in range(min(self.requested_bank_size,len(remaining))):
            self.boundary()
            winner=numeric_choice(remaining,lambda m:self.energy(selected+[m],64),
                lambda m:(resource_key(selected+[m]),tuple(x['id']for x in selected+[m])))
            selected.append(winner)
            remaining=[m for m in remaining if m['id']!=winner['id']]
        return sorted(selected,key=action_key)


def readout(meta,h,g,counts,r,cache):
    ids=np.array([interleaved_to_blocked(x,meta['norb']) for x in sorted(counts)],np.uint64)
    values=np.array([counts[x] for x in sorted(counts)],np.uint64)
    strings,info=common_strings(ids,values,meta['norb'],(meta['nalpha'],meta['nbeta']),r)
    energy=cache.energy(counts,r)
    data=cache.cache[tuple(map(int,strings))]
    return {'R':r,**info,**data,'energy_Ha':energy,'selected_spin_strings':strings.tolist()}


def exact_readout(meta,h,g,probabilities,r):
    frequency={}
    mask=(1<<meta['norb'])-1
    for x,p in probabilities.items():
        if p<=1e-24:continue
        y=interleaved_to_blocked(x,meta['norb']);a,b=y&mask,y>>meta['norb']
        frequency[a]=frequency.get(a,0.)+p
        frequency[b]=frequency.get(b,0.)+p
    hf=(1<<meta['nalpha'])-1
    rank=sorted((x for x in frequency if x!=hf),key=lambda x:(-round(frequency[x],14),x))
    strings=np.array(sorted([hf,*rank[:r-1]]),np.int64)
    transform,info=basis(strings,meta['norb'],(meta['nalpha'],meta['nbeta']))
    ham=ffsim.MolecularHamiltonian(h,g,constant=meta['core_energy'])
    result,_=diagonalize(ham,(meta['nalpha'],meta['nbeta']),strings,transform,
                {'per_CI_wall_cap_seconds':30,'eigenvector_residual_tolerance':1e-8})
    return {'R':r,'actual_d':len(strings)**2,'spin_basis':info,**result,
            'selected_spin_strings':strings.tolist(),'exact_probability_readout':True,
            'probability_tie_round_decimal_places':14,'probability_support_floor':1e-24}


def run(case,seed,variant,screen_r,joint_r,bank_size,rs,parity_seed=None):
    lib.num_threads(1)
    start=time.perf_counter();cpu=time.process_time()
    config=dict(case=case,seed=seed,variant=variant,screen_r=screen_r,joint_r=joint_r,
        bank_size=bank_size,final_R=rs,total_model_shots=100000,CPU_cap_seconds=60,
        source_commit='82b43d2d85cbd4bc250bfe2e15cd6566ce3c606e')
    directory=OUTPUT/'runs'/variant/case/str(seed)
    if (directory/'result.json').exists():
        previous=json.loads((directory/'result.json').read_text())
        if previous['config']!=config:raise ValueError('Existing run configuration differs')
        print(json.dumps({'cached':str(directory),'status':previous['status']}),flush=True)
        return previous
    if (directory/'started.json').exists():
        raise RuntimeError('Existing nonterminal attempt requires reconciliation, not blind restart')
    m,h,g=physical(case)
    original=None
    if parity_seed is not None:
        old=ORIGINAL/'outputs/b4-small-molecule-comparison-2026-10-28-v1/sources'/case/'B4'/str(parity_seed)
        run_id=json.loads((old/'started.json').read_text())['run_id']
        original=json.loads((old/'result.json').read_text())
    else:
        run_id=digest(['raacs-independent-validation-20261201-v1',config,m['problem_id']])
    write(directory/'started.json',dict(pid=os.getpid(),config=config,run_id=run_id,start_unix=time.time()))
    journal=Journal(m,directory,run_id,100000,ledger_path=directory/'ledger.sqlite')
    try:
        result=ControlledEngine(m,h,g,journal,directory,100000,60,
            screen_r=screen_r,joint_r=joint_r,bank_size=bank_size).run()
        final=result.pop('final_members')
        counts=merge_counts([x['member']['observed'] for x in final])
        if sum(counts.values())+result['pilot_model_shots']!=100000:
            raise RuntimeError('Total-shot accounting failure')
        probabilities={};members=[];parity_errors=[]
        for row in final:
            member=row['member'];state={m['hf_id']:1.+0j}
            for a in member['actions']:state=evolve(state,a,m['n_qubits'])
            norm=sum(abs(a)**2 for a in state.values())
            if abs(norm-1)>1e-10:raise RuntimeError('State normalization failed')
            prob={x:float(abs(a)**2/norm) for x,a in state.items()}
            full=abs(Statevector.from_instruction(member['circuit']).data)**2
            sparse=np.zeros_like(full)
            for x,p in prob.items():sparse[x]=p
            parity_errors.append(float(np.max(abs(full-sparse))))
            if parity_errors[-1]>1e-10:raise RuntimeError('Independent circuit probability mismatch')
            for x,p in prob.items():probabilities[x]=probabilities.get(x,0.)+p/len(final)
            members.append(dict(id=member['id'],actions=member['actions'],shots=row['shots'],
                resources=member['metadata']['sampling_resources'],
                support_size_above_1e24=sum(p>1e-24 for p in prob.values()),
                probability_ids=list(prob),probability_values=list(prob.values())))
        cache=SingletEnergyCache(m,h,g)
        readouts=[readout(m,h,g,counts,r,cache) for r in rs]
        exact=[exact_readout(m,h,g,probabilities,r) for r in rs]
        costs=journal.cost()
        parity=None
        if original is not None:
            same_actions=sorted(digest(x['actions']) for x in members)==sorted(digest(x['actions']) for x in original['members'])
            parity={'old_seed':parity_seed,'same_selected_actions':same_actions,
              'same_pilot_shots':result['pilot_model_shots']==original['pilot_model_shots'],
              'same_completed_depth':result['completed_depth']==original['completed_depth'],
              'same_stop_reason':result['construction_stop_reason']==original['construction_stop_reason']}
            parity['passed']=all(v for k,v in parity.items() if k!='old_seed')
        result.update(config=config,status='COMPLETED',run_id=run_id,input_metadata=m,
            members=members,readouts=readouts,exact_probability_readouts=exact,costs=costs,
            actual_QPU_shots=0,probability_parity_max_error=max(parity_errors),historical_parity=parity,
            total_wall_seconds=time.perf_counter()-start,total_CPU_seconds=time.process_time()-cpu)
        write(directory/'result.json',result)
        if parity is not None and not parity['passed']:
            raise RuntimeError('Historical trajectory differs; inspect qualification before production')
        print(json.dumps({'case':case,'variant':variant,'seed':seed,'pilot_shots':result['pilot_model_shots'],
            'energy_Ha':{x['R']:x['energy_Ha'] for x in readouts},'seconds':result['total_wall_seconds'],
            'historical_parity':parity}),flush=True)
        return result
    except BaseException as exc:
        write(directory/'failure.json',{'error':repr(exc),'traceback':traceback.format_exc(),'config':config})
        raise
    finally:
        journal.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--case',required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--variant',required=True);p.add_argument('--screen-r',type=int,default=16)
    p.add_argument('--joint-r',type=int,default=64);p.add_argument('--bank-size',type=int,default=4)
    p.add_argument('--final-r',type=int,nargs='+',default=[3,4,5]);p.add_argument('--parity-seed',type=int)
    a=p.parse_args();run(a.case,a.seed,a.variant,a.screen_r,a.joint_r,a.bank_size,a.final_r,a.parity_seed)
