"""Fixed-data CI-budget diagnostics; no new circuit construction or sampling.

Use all 114 sources frozen in score-v2 checkpoint-v2, without selecting by
energy. Paired state evaluations are correlated within trajectories. Candidate
sets come from D128 construction; counterfactual choices are not D64 reruns.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,hashlib,json,lzma,sqlite3,time,csv
from io import BytesIO
from collections import defaultdict
import numpy as np
from qualification import OUTPUT,write,plain
from score_search_v2 import BASE as SBASE
from audit_score_v2 import Independent
from spin_budget import bundles,pack
from classical_controls import spin_complete

BASE=OUTPUT/'ci-space-counterfactual-v1'
TOL=1e-8

def protect_and_pack(groups,hfkey,mandatory,cap):
    mandatory=set(map(tuple,mandatory));assert hfkey in mandatory
    protected=dict(ids=sorted(x for k in mandatory for x in groups[k]['ids']),
                   score=sum(groups[k]['score'] for k in mandatory),
                   observed=[x for k in mandatory for x in groups[k]['observed']])
    merged={k:g for k,g in groups.items() if k not in mandatory};merged[hfkey]=protected
    return pack(merged,hfkey,cap)

def qualify_packing():
    rng=np.random.default_rng(120803);checked=0
    for _ in range(100):
        groups={};cursor=0
        for i in range(8):
            size=int(rng.integers(1,7));groups[(i,0)]=dict(ids=list(range(cursor,cursor+size)),score=int(rng.integers(0,30)),observed=[]);cursor+=size
        mandatory={(0,0),(int(rng.integers(1,8)),0)}
        base=sum(len(groups[k]['ids']) for k in mandatory);cap=base+int(rng.integers(0,15))
        ids,info=protect_and_pack(groups,(0,0),mandatory,cap);best=-1
        for mask in range(1<<8):
            keys={k for i,k in enumerate(groups) if mask>>i&1}
            if mandatory<=keys and sum(len(groups[k]['ids']) for k in keys)<=cap:
                best=max(best,sum(groups[k]['score'] for k in keys))
        assert best==info['selected_frequency_score'] and set(x for k in mandatory for x in groups[k]['ids'])<=set(ids)
        checked+=1
    return checked

class Evaluator:
    def __init__(self,case):
        self.independent=Independent(case);self.m=self.independent.m;self.cache={};self.selection_checks=0
    def evaluate(self,counts):
        key=tuple(sorted(counts.items()))
        if key not in self.cache:
            groups,hf=bundles(self.m,counts)
            ids64,i64=pack(groups,hf,64);ids128,i128=pack(groups,hf,128)
            nested,ni=protect_and_pack(groups,hf,i64['selected_bundle_keys'],128)
            assert set(ids64)<=set(nested) and len(nested)<=128
            for ids in (ids64,ids128,nested):assert spin_complete(ids,self.m['norb'])==ids
            e64,e128,en=[self.independent.independent_energy(ids) for ids in (ids64,ids128,nested)]
            assert en<=e64+TOL
            if set(ids64)<=set(ids128):assert e128<=e64+TOL
            self.cache[key]=dict(ids64=ids64,ids128=ids128,nested128_ids=nested,
                E64_Ha=e64,E128_Ha=e128,nested128_energy_Ha=en,
                D64_actual=len(ids64),D128_actual=len(ids128),nested128_actual=len(nested),
                D64_subset_D128=set(ids64)<=set(ids128),
                E128_minus_E64_mHa=1000*(e128-e64),nested_minus_standard128_mHa=1000*(en-e128),
                frequency64=i64['selected_frequency_score'],frequency128=i128['selected_frequency_score'],
                nested_frequency128=ni['selected_frequency_score'])
            assert i128['selected_frequency_score']>=ni['selected_frequency_score']
        return self.cache[key]

def resource_tuple(q,metadata):
    r=metadata['sampling_resources']
    return (r['cnot_depth'],r['cnot_count'],r.get('total_depth',r.get('total_unitary_depth')),len(q['actions']),q['circuit_id'])

def choose(rows,field):
    best=min(r[field] for r in rows)
    return min((r for r in rows if r[field]<=best+TOL),key=lambda r:r['resources'])

def run():
    BASE.mkdir(exist_ok=True);auditpath=SBASE/'checkpoint-v2/main-partial-audit.json'
    audit=json.loads(auditpath.read_text());assert audit['status']=='PASSED_COMPLETED_SUBSET' and audit['trials']==114
    protocol=dict(source_audit=str(auditpath.relative_to(OUTPUT)),source_audit_sha256=hashlib.sha256(auditpath.read_bytes()).hexdigest(),
        sources=audit['sources'],source_count=114,selection='All completed sources frozen at checkpoint-v2, independent of outcomes',
        design='D64 vs D128 frequency packing, conditional D128 retaining every D64 bundle',
        contexts=['initialHF','each paid candidate','independent final','archive before each candidate depth'],
        candidate_diagnostic='D64 winner reevaluated at D128 inside the same paid8candidate set; resources resolve energy ties within1e-8Ha',
        primary_claim='Mechanism only; not complete D64 construction, not score-rule performance comparison',
        new_constructions=0,new_model_shots=0,actual_QPU_shots=0,energy_tolerance_Ha=TOL)
    proto=BASE/'protocol.json'
    if proto.exists():assert json.loads(proto.read_text())==protocol
    else:write(proto,protocol)
    assert not (BASE/'result.json').exists(),'Completed diagnostics must not be overwritten'
    brute=qualify_packing();evaluators={};stage_rows=[];state_rows=[];source_rows=[];states_checked=0
    start=time.time();log=BASE/'states.jsonl.xz'
    with lzma.open(log,'wt') as output:
        for source in audit['sources']:
            case=source['case'];scope=source['scope'];criterion=source['criterion'];seed=source['seed']
            if case not in evaluators:evaluators[case]=Evaluator(case)
            ev=evaluators[case]
            folder=SBASE/'runs'/scope/criterion/case/str(seed);result=json.loads((folder/'result.json').read_text())
            assert hashlib.sha256((folder/'result.json').read_bytes()).hexdigest()==source['result_sha256']
            db=sqlite3.connect('file:'+str(folder/'construction/draws.sqlite')+'?mode=ro',uri=True)
            archive=defaultdict(int);depths=set();candidates=defaultdict(list);source_states=0;final_row=None
            for eid,request,payload,md in db.execute('SELECT id,request,counts,metadata FROM draws ORDER BY rowid'):
                q=json.loads(request);metadata=json.loads(md);role=q['role']
                with np.load(BytesIO(payload),allow_pickle=False) as z:counts={int(x):int(n) for x,n in zip(z['ids'],z['counts'])}
                assert sum(counts.values())==q['shots']
                common=dict(case=case,scope=scope,criterion=criterion,seed=seed)
                if isinstance(role,list) and role[0]=='beam-screen' and role[1] not in depths:
                    depth=role[1];depths.add(depth);v=ev.evaluate(archive)
                    row=dict(**common,event='archive-depth-'+str(depth),role='archive',depth=depth,**v)
                    output.write(json.dumps(row,default=plain)+'\n');state_rows.append({k:v for k,v in row.items() if not k.endswith('_ids') and k not in ('ids64','ids128')});states_checked+=1;source_states+=1
                kind=role[0] if isinstance(role,list) else role
                depth=role[1] if kind=='beam-screen' else -1
                v=ev.evaluate(counts);row=dict(**common,event=eid,role=kind,depth=depth,circuit_id=q['circuit_id'],**v)
                output.write(json.dumps(row,default=plain)+'\n');state_rows.append({k:v for k,v in row.items() if not k.endswith('_ids') and k not in ('ids64','ids128')});states_checked+=1;source_states+=1
                if kind=='beam-screen':
                    candidates[depth].append(dict(event=eid,circuit_id=q['circuit_id'],resources=resource_tuple(q,metadata),**v))
                elif kind=='independent-final':
                    assert abs(v['E128_Ha']-result['primary']['energy_Ha'])<TOL;final_row=row
                if kind!='independent-final':
                    for x,n in counts.items():archive[x]+=n
            db.close();assert len(candidates)==8 and all(len(v)==8 for v in candidates.values())
            for depth,rows in sorted(candidates.items()):
                winner64=choose(rows,'E64_Ha');winner128=choose(rows,'E128_Ha');winnernested=choose(rows,'nested128_energy_Ha')
                minimum128=min(r['E128_Ha'] for r in rows)
                stage=json.loads((folder/'construction/stages'/f'{depth}.json').read_text())
                assert abs(winner128['E128_Ha']-stage['frontier_energy_Ha'])<TOL
                if depth<8:
                    nextstage=json.loads((folder/'construction/stages'/f'{depth+1}.json').read_text())
                    assert nextstage['frontier_ids']==[winner128['circuit_id']]
                tie64=[r for r in rows if r['E64_Ha']<=min(x['E64_Ha'] for x in rows)+TOL]
                stage_rows.append(dict(case=case,scope=scope,criterion=criterion,seed=seed,depth=depth,
                    candidates=len(rows),D64_winner=winner64['circuit_id'],D128_winner=winner128['circuit_id'],
                    different_winner=winner64['circuit_id']!=winner128['circuit_id'],
                    D64_choice_loss_at_D128_mHa=max(0,1000*(winner64['E128_Ha']-minimum128)),
                    D64_tie_best_loss_mHa=max(0,1000*(min(r['E128_Ha'] for r in tie64)-minimum128)),
                    D64_tie_worst_loss_mHa=max(0,1000*(max(r['E128_Ha'] for r in tie64)-minimum128)),
                    D64_tie_size=len(tie64),nested_candidate_best_Ha=winnernested['nested128_energy_Ha']))
            source_rows.append(dict(**source,state_contexts=source_states,source_draws_sha256=hashlib.sha256((folder/'construction/draws.sqlite').read_bytes()).hexdigest()))
            write(BASE/'progress.json',dict(completed_sources=len(source_rows),planned=114,state_contexts=states_checked,wall_seconds=time.time()-start))
    assert len(stage_rows)==912 and states_checked==8436
    for name,rows in [('states.csv',state_rows),('candidate-stages.csv',stage_rows)]:
        # State contexts differ by circuit_id presence; use a stable union.
        fields=list(dict.fromkeys(k for r in rows for k in r))
        with (BASE/name).open('w') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    summary=[]
    for case in evaluators:
        for role in ('initial-HF','beam-screen','archive','independent-final'):
            rows=[r for r in state_rows if r['case']==case and r['role']==role]
            summary.append(dict(case=case,role=role,contexts=len(rows),
                nonnested=sum(not r['D64_subset_D128'] for r in rows),
                increasing_cap_worsened=sum(r['E128_minus_E64_mHa']>TOL*1000 for r in rows),
                max_E128_minus_E64_mHa=max(r['E128_minus_E64_mHa'] for r in rows),
                nested_better_than_standard=sum(r['nested_minus_standard128_mHa']<-TOL*1000 for r in rows),
                nested_worse_than_standard=sum(r['nested_minus_standard128_mHa']>TOL*1000 for r in rows),
                best_nested_gain_mHa=max(-r['nested_minus_standard128_mHa'] for r in rows)))
    stage_summary=[]
    for case in evaluators:
        rows=[r for r in stage_rows if r['case']==case]
        stage_summary.append(dict(case=case,contexts=len(rows),different_winner=sum(r['different_winner'] for r in rows),
            positive_D64_choice_loss=sum(r['D64_choice_loss_at_D128_mHa']>1000*TOL for r in rows),
            all_D64_tied_minimizers_inferior=sum(r['D64_tie_best_loss_mHa']>1000*TOL for r in rows),
            max_D64_choice_loss_mHa=max(r['D64_choice_loss_at_D128_mHa'] for r in rows)))
    examples=sorted((r for r in state_rows if r['E128_minus_E64_mHa']>1000*TOL),key=lambda r:-r['E128_minus_E64_mHa'])[:10]
    result=dict(status='COMPLETED_DIAGNOSTIC',source_constructions=114,new_constructions=0,new_model_shots=0,actual_QPU_shots=0,
        state_contexts=states_checked,correlated_candidate_stages=len(stage_rows),packing_bruteforce_checks=brute,
        summary=summary,stage_summary=stage_summary,largest_nonnested_regressions=examples,
        source_manifest=source_rows,wall_seconds=time.time()-start,full_goal_complete=False,
        limitations=['Frozen D128-generated candidate sets','Contexts correlated within114source trajectories',
                    'Incomplete main560batch; no score-method performance inference','Common D cap, actual dimensions can differ'])
    write(BASE/'result.json',result);print(json.dumps({k:v for k,v in result.items() if k not in ('source_manifest','largest_nonnested_regressions')}),flush=True)

if __name__=='__main__':run()
