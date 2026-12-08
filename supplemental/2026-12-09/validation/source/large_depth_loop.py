"""Native BeamEngine.run with max_depth supplied as its only new argument."""
from dataclasses import asdict
from time import process_time
import numpy as np
from frontierloop.beam import spin_strings,action_key,numeric_choice,resource_key,BoundaryStop,circuit_id,save

def run_depth(self,max_depth):
    hf=self.record_measure([],32,'initial-HF')
    frontier=[hf];best_bank=[hf];best_energy=self.energy(best_bank,64)
    stop='DEPTH_CAP';seen={hf['id']};completed_depth=0
    for depth in range(1,max_depth+1):
        record={'depth':depth,'frontier_ids':[m['id']for m in frontier],'completed':False}
        try:
            self.boundary();proposals,scope=self.global_proposals(frontier);candidates=[]
            for parent in sorted(frontier,key=action_key):
                for p in self.parent_proposals(parent,proposals):
                    for angle in(-np.pi/4,-np.pi/8,np.pi/8,np.pi/4):
                        actions=parent['actions']+[{**asdict(p['operator']),'theta':float(angle)}]
                        cid=circuit_id(self.meta,actions)
                        if cid in seen:continue
                        child=self.record_measure(actions,64,['beam-screen',depth,parent['id'],p['operator'].identity,float(angle)])
                        seen.add(cid)
                        score=self.energy([child],16)
                        candidates.append({'member':child,'score':score})
            if not candidates:stop='NO_ACTIVE_NEW_PROPOSALS';break
            # Bounded coarse-to-fine selection. All measurements, including
            # candidates not retained here, still enter the paid archive.
            old_strings=set().union(*(spin_strings(m,self.meta['norb'])for m in frontier))
            pool=list(candidates);chosen=[]
            for _ in range(min(8,len(pool))):
                winner=numeric_choice(pool,lambda x:x['score'],lambda x:(
                    -len(spin_strings(x['member'],self.meta['norb'])-old_strings),
                    resource_key([x['member']]),x['member']['id']))
                chosen.append(winner['member']);pool=[x for x in pool if x['member']['id']!=winner['member']['id']]
            frontier=self.select_bank(chosen)
            value=self.energy(frontier,64)
            # Search continues even if this stage is temporarily worse.
            if(value<best_energy-1e-8 or(abs(value-best_energy)<=1e-8 and
                (resource_key(frontier),tuple(m['id']for m in frontier))<
                (resource_key(best_bank),tuple(m['id']for m in best_bank)))):
                best_bank=list(frontier);best_energy=value
            completed_depth=depth
            record.update(completed=True,candidates_measured=len(candidates),preselected=len(chosen),
                proposal_scope=scope,frontier_energy_Ha=value,best_pilot_energy_Ha=best_energy,
                best_bank_ids=[m['id']for m in best_bank],pilot_used=self.pilot_used,
                construction_CPU_seconds=process_time()-self.cpu)
            self.decisions.append(record);save(self.directory/'stages'/(str(depth)+'.json'),record)
        except BoundaryStop as exc:
            stop=str(exc);record.update(boundary_stop=stop,pilot_used=self.pilot_used)
            self.decisions.append(record);save(self.directory/'stages'/(str(depth)+'.json'),record);break
    construction_cpu=process_time()-self.cpu;remaining=self.budget-self.pilot_used
    if remaining<self.budget/2:raise RuntimeError('Independent final reserve violated')
    final=[];best_bank=sorted(best_bank,key=action_key)
    for i,m in enumerate(best_bank):
        shots=remaining//len(best_bank)+(i<remaining%len(best_bank))
        child=self.journal.measure(self.meta,m['actions'],shots,['independent-final',i,m['id']])
        final.append({'member':child,'shots':shots})
    return {'final_members':final,'pilot_model_shots':self.pilot_used,'construction_stop_reason':stop,
        'construction_CPU_seconds':construction_cpu,'construction_CPU_cap':self.CPU_cap,
        'completed_depth':completed_depth,'decision_count':len(self.decisions),'bank_size':len(best_bank),
        'best_pilot_bank_energy_Ha_selection_biased':best_energy,
        'raw_observed_archive_unique':len(self.archive),'proposal_calls':self.proposal_calls,
        'ci_calls':self.ci_calls,'ci_matvecs':self.ci_matvecs,'ci_cache_hits':self.ci_cache_hits,
        'named_H_requests':self.backend.matrix_entry_requests,'reference_information_used':False,
        'molecule_label_used':False,'temporary_non_improving_paths_allowed':True}
