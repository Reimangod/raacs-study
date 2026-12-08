"""Audit every registered score trial and evaluate the fixed contrasts."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,csv,hashlib,sqlite3
from collections import defaultdict,Counter
from io import BytesIO
import numpy as np
from qualification import OUTPUT,physical,write,digest
from spin_budget import Cache
from classical_controls import spin_complete
from raacsnext.sampler import balanced_counts
from score_search_experiment import CRITERIA

def csvwrite(path,rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def path_for(job):
    return OUTPUT/f"score-search-v1/cap{job['cap']}"/job['criterion']/f"runs/matched{job['cap']}/joint-K4"/job['case']/str(job['seed'])

def main():
    root=OUTPUT/'score-search-v1';out=root/'analysis';out.mkdir(exist_ok=True)
    p=json.loads((root/'protocol.json').read_text());t=json.loads((root/'terminal.json').read_text())
    assert len(p['jobs'])==t['total']==640 and t['failed']==0 and len(t['records'])==640
    assert sorted(map(lambda j:(j['case'],j['seed'],j['criterion'],j['cap']),p['jobs']))==sorted(map(lambda j:(j['case'],j['seed'],j['criterion'],j['cap']),t['records']))
    for source in p['software']:assert hashlib.sha256((OUTPUT/source['path']).read_bytes()).hexdigest()==source['sha256']
    refs={r['case']:r['reference_energy_Ha'] for r in json.loads((OUTPUT/'qualification/summary.json').read_text())['cases']}
    caches={};rows=[];reads=[];audits=[];parent_metrics=[];rank_checks=0;draw_checks=0
    for ji,job in enumerate(p['jobs']):
        case=job['case'];folder=path_for(job);r=json.loads((folder/'result.json').read_text());child=r['children'][0]
        spec=json.loads((folder/'score-protocol.json').read_text())
        assert spec['criterion']==job['criterion'] and spec['actual_candidate_cap']==job['cap'] and not spec['engineering']
        assert r['config']['case']==case and r['config']['seed']==job['seed'] and r['config']['quota']==f"matched{job['cap']}"
        assert r['status']=='COMPLETED' and child['candidate_cap']==job['cap'] and child['score_criterion']==job['criterion']
        if case not in caches:
            m,h,g=physical(case);caches[case]=Cache(m,h,g)
        cache=caches[case];cd=folder/'children/0'
        db=sqlite3.connect('file:'+str(cd/'draws.sqlite')+'?mode=ro',uri=True)
        ledger=sqlite3.connect('file:'+str(cd/'ledger.sqlite')+'?mode=ro',uri=True)
        assert ledger.execute('SELECT cap FROM budgets WHERE run=?',(child['run_id'],)).fetchone()==(100000,)
        ledger_events={e:(q,res,act,state,sha) for e,q,res,act,state,sha in ledger.execute('SELECT event,request,reserved,actual,state,artifact_digest FROM draws WHERE run=?',(child['run_id'],))}
        finals=[];shots=cost=candidates=0;events=set()
        for eid,request,payload,metadata in db.execute('SELECT id,request,counts,metadata FROM draws ORDER BY rowid'):
            q=json.loads(request);md=json.loads(metadata);shots+=q['shots'];cost+=q['shots']*md['sampling_resources']['cnot_count']
            with np.load(BytesIO(payload),allow_pickle=False) as a:hist={int(x):int(n) for x,n in zip(a['ids'],a['counts'])}
            assert sum(hist.values())==q['shots']
            lq,res,act,state,sha=ledger_events[eid]
            assert json.loads(lq)==q and res==act==q['shots'] and state=='COMPLETED' and sha==hashlib.sha256(payload).hexdigest()
            events.add(eid);draw_checks+=1
            if isinstance(q['role'],list):
                if q['role'][0]=='independent-final':finals.append(hist)
                elif q['role'][0]=='beam-screen':candidates+=1
        db.close();ledger.close()
        assert events==set(ledger_events) and shots==100000 and cost==r['all_model_CNOT_applications']
        assert candidates==r['total_candidate_draws']<=job['cap']
        assert r['pilot_model_shots']+sum(sum(x.values()) for x in finals)==100000
        expected,_=balanced_counts(finals,int(digest(['independent-final-balance',r['config']])[:16],16))
        saved={int(x):int(n) for x,n in json.loads((folder/'independent-final.json').read_text())['counts'].items()}
        assert expected==saved
        check=cache.evaluate(saved,64)[0]
        assert check['ids']==r['primary']['ids'] and abs(check['energy_Ha']-r['primary']['energy_Ha'])<1e-9
        assert max(x['circuit_probability_error'] for x in r['members'])<1e-10
        trajectory=json.loads((cd/'score-trajectories.json').read_text())
        fallback=0;inactive_selected=0;score_calls=0;all_gamma=[];all_cost=[];same_full_residual=0;contexts=0
        for record in trajectory['records']:
            original={tuple(x['operator']['source']+x['operator']['target']):x for x in record['operators']}
            for parent in record['parents']:
                score_calls+=1
                if parent['fallback']:fallback+=1;continue
                eligible=[d for d in parent['details'] if d['eligible']]
                key=lambda d:(tuple(d['operator']['source']),tuple(d['operator']['target']),d['operator']['n_qubits'])
                chosen=sorted(eligible,key=lambda d:(-d['score'],key(d)))[:2]
                assert [d['operator'] for d in chosen]==parent['selected'];rank_checks+=1
                inactive_selected+=sum(d['gamma']==0 for d in chosen)
                for d in eligible:
                    W=original[tuple(d['operator']['source']+d['operator']['target'])]['residual_priority'];criterion=job['criterion']
                    if criterion in ('full','full_no_positive_filter'):value=W*d['gamma']/d['cost']
                    elif criterion=='noactivation':value=W/d['cost']
                    elif criterion=='noresource':value=W*d['gamma']
                    elif criterion=='residual':value=W
                    else:continue
                    assert abs(value-d['score'])<1e-12
                if job['criterion']=='full':
                    ranked_W=sorted(eligible,key=lambda d:(-original[tuple(d['operator']['source']+d['operator']['target'])]['residual_priority'],key(d)))[:2]
                    same_full_residual+=set(key(d) for d in chosen)==set(key(d) for d in ranked_W);contexts+=1
                all_gamma.extend(d['gamma'] for d in eligible)
                all_cost.extend(d['cost'] for d in eligible if d['cost'] is not None)
        assert fallback==child['score_fallback_calls']
        primary=r['primary'];exact=next(x for x in r['readouts'] if x['D_cap']==64 and x['exact_probability'])
        row=dict(**job,error_mHa=1000*(primary['energy_Ha']-refs[case]),actual_d=primary['actual_d'],
            singlet_dimension=primary['singlet_dimension'],candidate_draws=candidates,stop=child['construction_stop_reason'],
            total_CNOT_applications=cost,construction_CPU_seconds=r['construction_CPU_seconds'],pilot_shots=r['pilot_model_shots'],
            final_used_shots=sum(saved.values()),final_paid_shots=sum(sum(x.values()) for x in finals),
            mean_final_CNOTs=float(np.mean([x['resources']['cnot_count'] for x in r['members']])),
            mean_final_QE_length=float(np.mean([len(x['actions']) for x in r['members']])),
            actual_circuits=r['actual_circuits'],fallback_calls=fallback,proposal_parent_calls=score_calls,
            inactive_selected=inactive_selected,finite_minus_exact_mHa=1000*(primary['energy_Ha']-exact['energy_Ha']))
        rows.append(row)
        parent_metrics.append(dict(**job,eligible_operator_evaluations=len(all_gamma),
            mean_gamma=float(np.mean(all_gamma)) if all_gamma else None,min_gamma=min(all_gamma,default=None),
            distinct_costs=sorted(set(all_cost)),full_vs_residual_same_top2=same_full_residual,full_contexts=contexts))
        for read in r['readouts']:
            assert read['actual_d']<=read['D_cap'] and read['energy_Ha']>=refs[case]-1e-8 and read['full_S2_vector_norm']<1e-8
            assert spin_complete(read['ids'],cache.meta['norb'])==read['ids']
            reads.append(dict(**job,D_cap=read['D_cap'],exact_probability=read['exact_probability'],actual_d=read['actual_d'],error_mHa=1000*(read['energy_Ha']-refs[case])))
        audits.append(dict(path=str(folder.relative_to(OUTPUT)),result_sha256=hashlib.sha256((folder/'result.json').read_bytes()).hexdigest(),trajectory_sha256=hashlib.sha256((cd/'score-trajectories.json').read_bytes()).hexdigest()))
        if (ji+1)%80==0:print(json.dumps(dict(audited=ji+1,total=640)),flush=True)
    groups=defaultdict(list)
    for row in rows:groups[(row['case'],row['cap'],row['criterion'])].append(row)
    summary=[]
    for (case,cap,criterion),g in sorted(groups.items()):
        assert len(g)==20
        errors=[x['error_mHa'] for x in g]
        summary.append(dict(case=case,cap=cap,criterion=criterion,n=20,mean_error_mHa=float(np.mean(errors)),
            sd_error_mHa=float(np.std(errors,ddof=1)),median_error_mHa=float(np.median(errors)),
            successes_1p6mHa=sum(x<=1.6 for x in errors),successes_10mHa=sum(x<=10 for x in errors),
            min_actual_d=min(x['actual_d'] for x in g),max_actual_d=max(x['actual_d'] for x in g),
            min_candidate_draws=min(x['candidate_draws'] for x in g),max_candidate_draws=max(x['candidate_draws'] for x in g),
            mean_CNOT_applications=float(np.mean([x['total_CNOT_applications'] for x in g])),
            mean_CPU_seconds=float(np.mean([x['construction_CPU_seconds'] for x in g])),
            mean_QE_length=float(np.mean([x['mean_final_QE_length'] for x in g])),
            inactive_selected=sum(x['inactive_selected'] for x in g),fallback_calls=sum(x['fallback_calls'] for x in g),
            max_abs_finite_minus_exact_mHa=max(abs(x['finite_minus_exact_mHa']) for x in g),
            stop_counts=json.dumps(dict(Counter(x['stop'] for x in g)),sort_keys=True)))
    rng=np.random.default_rng(202612061);contrasts=[]
    for case in ('BeH2_R2.5','H6_R2.2'):
        for cap in (64,232):
            full=np.array([x['error_mHa'] for x in groups[case,cap,'full']])
            for criterion in CRITERIA[1:]:
                alt=np.array([x['error_mHa'] for x in groups[case,cap,criterion]])
                delta=float(full.mean()-alt.mean());boot=rng.choice(full,(20000,20)).mean(1)-rng.choice(alt,(20000,20)).mean(1)
                lo,hi=np.quantile(boot,[.025,.975]);pooled=np.r_[full,alt];hits=0
                for _ in range(19999):
                    perm=rng.permutation(pooled);value=perm[:20].mean()-perm[20:].mean()
                    hits+=abs(value)>=abs(delta)-1e-12
                contrasts.append(dict(case=case,cap=cap,alternative=criterion,full_minus_alternative_mHa=delta,
                    bootstrap95_low_mHa=float(lo),bootstrap95_high_mHa=float(hi),permutation_p=(hits+1)/20000))
    order=sorted(range(len(contrasts)),key=lambda i:contrasts[i]['permutation_p']);previous=0.
    for rank,i in enumerate(order):
        previous=max(previous,min(1.,(len(order)-rank)*contrasts[i]['permutation_p']));contrasts[i]['Holm_p']=previous
    csvwrite(out/'trials.csv',rows);csvwrite(out/'readouts.csv',reads);csvwrite(out/'summary.csv',summary);csvwrite(out/'contrasts.csv',contrasts)
    write(out/'parent-contexts.json',dict(records=parent_metrics,scope='within-trajectory correlated contexts, not independent statistical trials'))
    write(out/'audit.json',dict(status='COMPLETED',registered_trials=640,readout_rows=len(reads),
        frozen_sources_verified=True,draws_and_ledger_events_verified=draw_checks,ranking_decisions_verified=rank_checks,
        sources=audits,primary_contrasts=len(contrasts),statistics=p['analysis'],full_goal_complete=False,
        limitation='Two previously studied molecules; shared generation rules rather than identical evolving pools. D64 cap, not necessarily same actual D.'))
    print(json.dumps(dict(status='COMPLETED',trials=640,draws=draw_checks,primary_contrasts=len(contrasts))),flush=True)

if __name__=='__main__':main()
