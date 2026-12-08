"""Audit registered budget controls and keep old-circuit readouts separate."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import csv,json,hashlib,sqlite3
from io import BytesIO
from collections import defaultdict,Counter
import numpy as np
from qualification import OUTPUT,physical,write,digest
from spin_budget import Cache
from classical_controls import strip,spin_complete
from raacsnext.sampler import balanced_counts


def save_csv(path,rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    root=OUTPUT/'bank-budget';out=root/'analysis';out.mkdir(exist_ok=True)
    protocol=json.loads((root/'protocol.json').read_text());terminal=json.loads((root/'terminal.json').read_text())
    if terminal['total']!=len(protocol['jobs']) or terminal['failed']:raise RuntimeError('Registered batch incomplete')
    for r in protocol['software']:
        if hashlib.sha256((OUTPUT/r['path']).read_bytes()).hexdigest()!=r['sha256']:raise RuntimeError('Frozen source drift')
    refs={r['case']:r['reference_energy_Ha'] for r in json.loads((OUTPUT/'qualification/summary.json').read_text())['cases']}
    rows=[];audits=[];caches={};individual_constructions=0
    for job in protocol['jobs']:
        case=job['case']
        if case not in caches:
            m,h,g=physical(case);caches[case]=Cache(m,h,g)
        cache=caches[case];meta=cache.meta
        if job['family']=='bank':
            folder=root/'runs'/job['quota']/f"{job['mode']}-K{job['K']}"/case/str(job['seed'])
            result=json.loads((folder/'result.json').read_text());config=result['config']
            for key in ('case','seed','mode','K','quota'):
                if config[key]!=job[key]:raise RuntimeError('Configuration identity mismatch')
            final_histograms=[];shots=cost=candidates=0;child_stops=[]
            for i,child in enumerate(result['children']):
                child_dir=folder/'children'/str(i);db=sqlite3.connect('file:'+str(child_dir/'draws.sqlite')+'?mode=ro',uri=True)
                for request,payload,metadata in db.execute('SELECT request,counts,metadata FROM draws ORDER BY rowid'):
                    q=json.loads(request);md=json.loads(metadata);shots+=q['shots'];cost+=q['shots']*md['sampling_resources']['cnot_count']
                    with np.load(BytesIO(payload),allow_pickle=False) as data:hist={int(x):int(v) for x,v in zip(data['ids'],data['counts'])}
                    if sum(hist.values())!=q['shots']:raise RuntimeError('Draw count mismatch')
                    if isinstance(q['role'],list) and q['role'][0]=='independent-final':final_histograms.append(hist)
                    elif isinstance(q['role'],list) and q['role'][0]=='beam-screen':candidates+=1
                db.close();child_stops.append(child['construction_stop_reason'])
            expected,_=balanced_counts(final_histograms,int(digest(['independent-final-balance',config])[:16],16))
            observed={int(x):int(v) for x,v in json.loads((folder/'independent-final.json').read_text())['counts'].items()}
            if expected!=observed or shots!=100000 or cost!=result['all_model_CNOT_applications']:raise RuntimeError('Ledger/final balance mismatch')
            if candidates!=result['total_candidate_draws'] or (job['quota']=='matched64' and candidates>64):raise RuntimeError('Candidate accounting mismatch')
            if result['pilot_model_shots']+sum(sum(h.values()) for h in final_histograms)!=100000:raise RuntimeError('Pilot/final reserve mismatch')
            if max(x['circuit_probability_error'] for x in result['members'])>1e-10:raise RuntimeError('Circuit parity failure')
            current=strip(cache.evaluate(observed,64)[0])
            if abs(current['energy_Ha']-result['primary']['energy_Ha'])>1e-9:raise RuntimeError('Independent primary reconstruction mismatch')
            method=f"{job['mode']}-K{job['K']}-{job['quota']}";reads=result['readouts'];individual_constructions+=len(result['children'])
            extra=dict(family='bank',quota=job['quota'],requested_K=job['K'],
                actual_circuits=result['actual_circuits'],distinct_circuits=result['distinct_final_circuits'],
                candidate_draws=candidates,pilot_shots=result['pilot_model_shots'],total_CNOT_applications=cost,
                final_used_shots=sum(observed.values()),final_paid_shots=sum(sum(h.values()) for h in final_histograms),
                construction_CPU_seconds=result['construction_CPU_seconds'],stops=';'.join(child_stops))
        else:
            folder=OUTPUT/'adapt-controls/runs/adapt-qsci-spin-bundle'/case/f"Ns1024-D64-{job['seed']}"
            result=json.loads((folder/'result.json').read_text());modified=json.loads((folder/'modified-method.json').read_text())
            if modified['is_original_paper_algorithm'] or result['config']['raw_CI_cap']!=64:raise RuntimeError('Method labelling mismatch')
            samples=[json.loads(p.read_text()) for p in (folder/'samples').glob('*.json')]
            if sum(x['shots'] for x in samples)!=100000:raise RuntimeError('ADAPT budget mismatch')
            cost=sum(x['shots']*x['resources']['cnot_count'] for x in samples)
            if cost!=result['total_CNOT_applications'] or abs(result['independent_circuit_infidelity'])>1e-8:raise RuntimeError('ADAPT cost/parity failure')
            counts={int(k):int(v) for k,v in json.loads((folder/'samples/independent-final.json').read_text())['counts'].items()}
            with np.load(folder/'final-state.npz',allow_pickle=False) as d:state=d['state'];probs={int(x):float(abs(state[x])**2) for x in np.flatnonzero(abs(state)**2>1e-24)}
            reads=[]
            for cap in (16,32,64,128):
                for exact,weights in ((False,counts),(True,probs)):
                    sol,info=cache.evaluate(weights,cap,exact);reads.append({**strip(sol),**info})
            primary=next(r for r in reads if r['D_cap']==64 and not r['exact_probability'])
            if abs(primary['energy_Ha']-result['raw_native_final']['energy_Ha'])>1e-9:raise RuntimeError('Modified ADAPT objective mismatch')
            for history in result['history']:
                if history['raw_CI']['full_S2_vector_norm']>1e-8 or history['raw_CI']['actual_d']>64:raise RuntimeError('ADAPT trajectory spin/cap failure')
            method='ADAPT-spin-bundle';individual_constructions+=1
            extra=dict(family='adapt-modified',quota='native',requested_K=1,actual_circuits=1,distinct_circuits=1,
                candidate_draws=len(result['history']),pilot_shots=result['pilot_model_shots'],total_CNOT_applications=cost,
                final_used_shots=sum(counts.values()),final_paid_shots=sum(counts.values()),
                construction_CPU_seconds=result['construction_CPU_seconds'],stops=result['stop'])
        for r in reads:
            if r['actual_d']>r['D_cap'] or r['energy_Ha']<refs[case]-1e-8 or r['full_S2_vector_norm']>1e-8:raise RuntimeError('Physical/budget invariant')
            if spin_complete(r['ids'],meta['norb'])!=r['ids']:raise RuntimeError('Selected space is not spin closed')
            exact=next(x for x in reads if x['D_cap']==r['D_cap'] and x['exact_probability'])
            rows.append(dict(case=case,method=method,seed=job['seed'],D_cap=r['D_cap'],exact_probability=r['exact_probability'],
                actual_d=r['actual_d'],singlet_dimension=r['singlet_dimension'],energy_Ha=r['energy_Ha'],
                error_mHa=1000*(r['energy_Ha']-refs[case]),finite_minus_exact_mHa=1000*(r['energy_Ha']-exact['energy_Ha']),
                **extra,source=str(folder.relative_to(OUTPUT))))
        audits.append(dict(path=str(folder.relative_to(OUTPUT)),sha256=hashlib.sha256((folder/'result.json').read_bytes()).hexdigest(),ledgers_checked=True))
    groups=defaultdict(list)
    for r in rows:
        if not r['exact_probability']:groups[(r['case'],r['method'],r['D_cap'])].append(r)
    summary=[]
    for (case,method,cap),group in sorted(groups.items()):
        if len(group)!=10:raise RuntimeError('Incomplete group')
        summary.append(dict(case=case,method=method,D_cap=cap,n=len(group),
            mean_error_mHa=float(np.mean([r['error_mHa'] for r in group])),sd_error_mHa=float(np.std([r['error_mHa'] for r in group],ddof=1)),
            min_actual_d=min(r['actual_d'] for r in group),max_actual_d=max(r['actual_d'] for r in group),
            exact_cap_fill_count=sum(r['actual_d']==cap for r in group),
            min_candidate_draws=min(r['candidate_draws'] for r in group),max_candidate_draws=max(r['candidate_draws'] for r in group),
            mean_total_CNOT_applications=float(np.mean([r['total_CNOT_applications'] for r in group])),
            mean_construction_CPU_seconds=float(np.mean([r['construction_CPU_seconds'] for r in group])),
            mean_actual_circuits=float(np.mean([r['actual_circuits'] for r in group])),
            mean_distinct_circuits=float(np.mean([r['distinct_circuits'] for r in group])),
            mean_final_unused_shots=float(np.mean([r['final_paid_shots']-r['final_used_shots'] for r in group])),
            max_abs_finite_minus_exact_mHa=max(abs(r['finite_minus_exact_mHa']) for r in group),
            stop_counts=json.dumps(dict(Counter(r['stops'] for r in group)),sort_keys=True)))
    contrasts=[];rng=np.random.default_rng(202612025)
    for case in refs:
        for quota in ('free','matched64'):
            for k in (2,4):
                methods=[f'independent-K{k}-{quota}',f'joint-K{k}-{quota}']
                samples=[np.array([r['error_mHa'] for r in rows if r['case']==case and r['method']==method and r['D_cap']==64 and not r['exact_probability']]) for method in methods]
                if any(len(s)!=10 for s in samples):continue
                boot=rng.choice(samples[1],(20000,10)).mean(axis=1)-rng.choice(samples[0],(20000,10)).mean(axis=1)
                lo,hi=np.quantile(boot,[.025,.975]);contrasts.append(dict(case=case,K=k,quota=quota,
                    joint_minus_independent_mean_mHa=float(samples[1].mean()-samples[0].mean()),bootstrap95_low_mHa=float(lo),bootstrap95_high_mHa=float(hi),
                    inference='unpaired exploratory percentile bootstrap; no multiplicity correction; no molecular generalization'))
    save_csv(out/'readouts.csv',rows);save_csv(out/'summary.csv',summary);save_csv(out/'joint-vs-independent.csv',contrasts)
    write(out/'audit.json',dict(status='COMPLETED',full_goal_complete=False,registered_trials=len(audits),
        bank_trials=200,modified_ADAPT_trials=20,individual_constructions=individual_constructions,readouts=len(rows),
        source_audit=audits,summary=summary,software_manifest_verified=True,ledgers_verified=True,
        caution='D is a total determinant budget after spin completion; actual dimensions can be smaller. Candidate counts refer to different operations for ADAPT and RAACS and are not compared across families.'))
    print(json.dumps(dict(status='COMPLETED',registered_trials=len(audits),individual_constructions=individual_constructions)),flush=True)


if __name__=='__main__':main()
