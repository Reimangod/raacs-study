"""Audit exactly registered phase3/adapt64 trials; no engineering pilots pooled."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,csv,hashlib,sqlite3,html
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
from qualification import OUTPUT,physical,write,digest
from classical_controls import Solver,strip
from alignment_experiment import select_raw
from readout_crosscheck import counts_from_journal


def csvsave(path,rows):
    if not rows:return
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    out=OUTPUT/'phase3-analysis';out.mkdir(exist_ok=True)
    refs={r['case']:r['reference_energy_Ha'] for r in json.loads((OUTPUT/'qualification/summary.json').read_text())['cases']}
    protocols={x:json.loads((OUTPUT/(x+'-protocol.json')).read_text()) for x in ('phase3','adapt64')}
    for label in protocols:
        terminal=json.loads((OUTPUT/(label+'-terminal.json')).read_text())
        if terminal['failed'] or terminal['total']!=len(protocols[label]['jobs']):raise RuntimeError('Incomplete registered batch')
    for row in protocols['phase3']['software']:
        if hashlib.sha256((OUTPUT/row['path']).read_bytes()).hexdigest()!=row['sha256']:
            raise RuntimeError('Frozen software drift')
    rows=[];audit=[];primaries=[]
    for job in protocols['phase3']['jobs']:
        variant=f"phase3-{job['space']}-D{job['D']}-{job['stage']}"
        folder=OUTPUT/'runs'/variant/job['case']/str(job['seed'])
        result=json.loads((folder/'result.json').read_text());evaluation=json.loads((folder/'evaluation.json').read_text())
        if evaluation['source_result_sha256']!=digest(result):raise RuntimeError('Derived readout source drift')
        c=result['config']
        if c['case']!=job['case'] or c['seed']!=job['seed'] or c['variant']!=variant:raise RuntimeError('Job identity mismatch')
        if result['alignment_D']!=job['D'] or result['alignment_space']!=job['space']:raise RuntimeError('Objective mismatch')
        if result['align_screen']!=(job['stage'] in ('screen','both')) or result['align_joint']!=(job['stage'] in ('joint','both')):
            raise RuntimeError('Stage mismatch')
        db=sqlite3.connect('file:'+str(folder/'draws.sqlite')+'?mode=ro',uri=True)
        draws=[(json.loads(q),json.loads(m)) for q,m in db.execute('SELECT request,metadata FROM draws')];db.close()
        if sum(q['shots'] for q,m in draws)!=100000:raise RuntimeError('Journal budget mismatch')
        total_cost=sum(q['shots']*m['sampling_resources']['cnot_count'] for q,m in draws)
        if total_cost!=result['costs']['all_model_CNOT_applications']:raise RuntimeError('Resource ledger mismatch')
        counts=counts_from_journal(folder)
        if sum(counts.values())+result['pilot_model_shots']!=100000:raise RuntimeError('Final shot accounting')
        if result['probability_parity_max_error']>1e-10:raise RuntimeError('State parity failure')
        if result['raw_score_max_spin_residual']>1e-8:raise RuntimeError('Raw spin score failure')
        for r in result['readouts']:
            if abs(r['spin_square'])>1e-8 or not r['CI_converged']:raise RuntimeError('Product spin/solver failure')
        primary_key=(job['space'],job['D'])
        for r in evaluation['readouts']:
            if r['energy_Ha']<refs[job['case']]-1e-8 or r['actual_d']>r['D_cap']:raise RuntimeError('Energy/dimension invariant')
            if r.get('full_S2_vector_norm',0)>1e-8 or r.get('reduced_residual_norm',0)>1e-8:raise RuntimeError('Raw CI qualification')
            exact=next(x for x in evaluation['readouts'] if x['space']==r['space'] and x['D_cap']==r['D_cap'] and x['exact_probability'])
            row=dict(family='RAACS',case=job['case'],method=variant,seed=job['seed'],
                search_space=job['space'],search_D=job['D'],stage=job['stage'],space=r['space'],D=r['D_cap'],
                exact_probability=r['exact_probability'],primary=(r['space'],r['D_cap'])==primary_key and not r['exact_probability'],
                energy_Ha=r['energy_Ha'],error_mHa=1000*(r['energy_Ha']-refs[job['case']]),
                actual_d=r['actual_d'],singlet_dimension=r['singlet_dimension'],
                finite_minus_exact_mHa=1000*(r['energy_Ha']-exact['energy_Ha']),
                pilot_shots=result['pilot_model_shots'],total_CNOT_applications=total_cost,
                construction_CPU_seconds=result['construction_CPU_seconds'],
                completed_depth=result['completed_depth'],stop=result['construction_stop_reason'],
                source=str(folder.relative_to(OUTPUT)))
            rows.append(row)
            if row['primary']:primaries.append(row)
        audit.append(dict(path=str(folder.relative_to(OUTPUT)),result_sha256=hashlib.sha256((folder/'result.json').read_bytes()).hexdigest(),
                          evaluation_sha256=hashlib.sha256((folder/'evaluation.json').read_bytes()).hexdigest(),journal_checked=True))
    # Original ADAPT trajectories are not reoptimized for common S0/product readout.
    solvers={};rawcache={}
    for job in protocols['adapt64']['jobs']:
        folder=OUTPUT/'adapt-controls/runs'/job['method']/job['case']/f"Ns{job['Ns']}-D64-{job['seed']}"
        result=json.loads((folder/'result.json').read_text());config=result['config'];case=job['case']
        if config['raw_CI_cap']!=64 or config['common_readout_R']!=8 or config['seed']!=job['seed']:raise RuntimeError('ADAPT config mismatch')
        samples=[json.loads(p.read_text()) for p in (folder/'samples').glob('*.json')]
        if sum(x['shots'] for x in samples)!=100000:raise RuntimeError('ADAPT sample budget mismatch')
        cost=sum(x['shots']*x['resources']['cnot_count'] for x in samples)
        if cost!=result['total_CNOT_applications']:raise RuntimeError('ADAPT gate accounting mismatch')
        if abs(result['independent_circuit_infidelity'])>1e-8:raise RuntimeError('ADAPT circuit mismatch')
        sample=json.loads((folder/'samples/independent-final.json').read_text())
        counts={int(k):int(v) for k,v in sample['counts'].items()}
        if case not in solvers:
            m,h,g=physical(case);solvers[case]=(m,Solver(m,h,g))
        m,solver=solvers[case]
        with np.load(folder/'final-state.npz',allow_pickle=False) as data:
            state=data['state'];probabilities={int(x):float(abs(state[x])**2) for x in np.flatnonzero(abs(state)**2>1e-24)}
        readouts=[]
        for exact,weights in ((False,counts),(True,probabilities)):
            ids=tuple(select_raw(m,weights,64,exact));key=(case,ids)
            if key not in rawcache:rawcache[key]=strip(solver.solve(ids))
            readouts.append(dict(space='raw',D_cap=64,exact_probability=exact,**rawcache[key]))
            p=result['exact_common_final'] if exact else result['common_final']
            if abs(p['spin_square'])>1e-8 or not p['CI_converged']:raise RuntimeError('ADAPT common spin/CI failure')
            readouts.append(dict(space='product',D_cap=64,exact_probability=exact,energy_Ha=p['energy_Ha'],
                actual_d=p['actual_d'],singlet_dimension=p['spin_basis']['singlet_dimension']))
        for r in readouts:
            if r['energy_Ha']<refs[case]-1e-8:raise RuntimeError('ADAPT variational bound')
            exact=next(x for x in readouts if x['space']==r['space'] and x['exact_probability'])
            rows.append(dict(family='ADAPT',case=case,method=job['method']+f"-Ns{job['Ns']}-D64",seed=job['seed'],
                search_space='raw_Sz_native',search_D=64,stage='native',space=r['space'],D=64,
                exact_probability=r['exact_probability'],primary=False,energy_Ha=r['energy_Ha'],
                error_mHa=1000*(r['energy_Ha']-refs[case]),actual_d=r['actual_d'],singlet_dimension=r['singlet_dimension'],
                finite_minus_exact_mHa=1000*(r['energy_Ha']-exact['energy_Ha']),
                pilot_shots=result['pilot_model_shots'],total_CNOT_applications=cost,
                construction_CPU_seconds=result['construction_CPU_seconds'],completed_depth=len(result['rotations']),
                stop=result['stop'],source=str(folder.relative_to(OUTPUT))))
        write(out/'adapt-native'/job['method']/case/f"Ns{job['Ns']}-{job['seed']}.json",
              dict(config=config,raw_native_final=result['raw_native_final'],common_S0_readouts=readouts))
        audit.append(dict(path=str(folder.relative_to(OUTPUT)),result_sha256=hashlib.sha256((folder/'result.json').read_bytes()).hexdigest(),
                          evaluation_sha256=None,journal_checked=True))
    groups=defaultdict(list)
    for row in rows:
        if not row['exact_probability'] and (row['primary'] or row['family']=='ADAPT'):
            groups[(row['case'],row['method'],row['space'],row['D'])].append(row)
    summary=[]
    for (case,method,space,d),group in sorted(groups.items()):
        if len(group)!=10:raise RuntimeError('Incomplete analysis group')
        err=np.array([r['error_mHa'] for r in group])
        summary.append(dict(case=case,method=method,space=space,D=d,n=len(group),
            mean_error_mHa=float(err.mean()),sd_error_mHa=float(err.std(ddof=1)),
            min_actual_d=min(r['actual_d'] for r in group),max_actual_d=max(r['actual_d'] for r in group),
            min_singlet_dimension=min(r['singlet_dimension'] for r in group),max_singlet_dimension=max(r['singlet_dimension'] for r in group),
            mean_total_CNOT_applications=float(np.mean([r['total_CNOT_applications'] for r in group])),
            mean_construction_CPU_seconds=float(np.mean([r['construction_CPU_seconds'] for r in group])),
            mean_finite_minus_exact_mHa=float(np.mean([r['finite_minus_exact_mHa'] for r in group])),
            max_absolute_finite_minus_exact_mHa=max(abs(r['finite_minus_exact_mHa']) for r in group),
            stop_counts=json.dumps(dict(Counter(r['stop'] for r in group)),sort_keys=True)))
    rng=np.random.default_rng(202612014);contrasts=[]
    for case in ('BeH2_R2.5','H6_R2.2'):
        for space in ('product','raw'):
            for d in (16,64):
                vals={s:np.array([r['error_mHa'] for r in primaries if r['case']==case and r['space']==space and r['D']==d and r['stage']==s])
                      for s in ('native','screen','joint','both')}
                draws={s:rng.choice(v,(20000,len(v))).mean(axis=1) for s,v in vals.items()}
                for label,coeff in [('screen-minus-native',dict(screen=1,native=-1)),('joint-minus-native',dict(joint=1,native=-1)),
                                    ('both-minus-native',dict(both=1,native=-1)),('stage-interaction',dict(both=1,screen=-1,joint=-1,native=1))]:
                    mean=sum(c*vals[s].mean() for s,c in coeff.items());boot=sum(c*draws[s] for s,c in coeff.items());lo,hi=np.quantile(boot,[.025,.975])
                    contrasts.append(dict(case=case,space=space,D=d,contrast=label,mean_difference_mHa=float(mean),
                        bootstrap95_low_mHa=float(lo),bootstrap95_high_mHa=float(hi),
                        scope='exploratory unpaired percentile bootstrap, n10/arm, no multiplicity adjustment'))
    csvsave(out/'all-readouts.csv',rows);csvsave(out/'primary-and-adapt-summary.csv',summary);csvsave(out/'stage-contrasts.csv',contrasts)
    result=dict(status='COMPLETED',full_goal_complete=False,RAACS_runs=320,ADAPT_extension_runs=80,
        checked_runs=len(audit),readout_rows=len(rows),source_audit=audit,summary=summary,
        frozen_software_manifest_verified=True,shot_and_gate_ledgers_verified=True,
        note='RAACS rows use their registered primary objectives; ADAPT rows are common postprocessing controls, not all methods retrained on a common S0 objective')
    write(out/'audit.json',result)
    keys=['case','method','space','D','n','mean_error_mHa','sd_error_mHa','min_actual_d','max_actual_d','mean_total_CNOT_applications','mean_finite_minus_exact_mHa']
    table='<table><tr>'+''.join('<th>'+k+'</th>' for k in keys)+'</tr>'
    for r in summary:
        table+='<tr>'+''.join('<td>'+html.escape(f'{r[k]:.5g}' if isinstance(r[k],float) else str(r[k]))+'</td>' for k in keys)+'</tr>'
    table+='</table>'
    (out/'report.html').write_text('<!doctype html><html lang="ja"><meta charset="utf-8"><title>CI空間と評価段階の追加実験</title>'
        '<style>body{font-family:system-ui;line-height:1.7;margin:32px}table{border-collapse:collapse;font-size:12px}td,th{border:1px solid #bbb;padding:6px}th{background:#eee}</style>'
        '<h1>CI空間と評価段階の追加実験</h1><p>RAACS 320試行、ADAPT系64行列式への拡張80試行。全試行10万回のモデル測定。'
        '探索と最終測定は独立。雑音なしの古典シミュレーションであり、実機測定は0回です。</p>'
        '<p>原論文の図の再現ではありません。RAACSの一次選別・組合せ選択を変更し、提案用CI状態・演算子候補・同点時の規則は固定しています。'
        'ADAPT系は本来の探索を維持した共通後処理の比較です。今回の結果だけで全手法の一般的優劣を確定しません。</p>'
        '<p><a href="findings.txt">結果の解釈</a> / <a href="primary-and-adapt-summary.csv">集計CSV</a> / <a href="stage-contrasts.csv">段階別の差</a> / <a href="audit.json">検証記録</a></p>'+table+'</html>')
    print(json.dumps(dict(status='COMPLETED',checked_runs=len(audit),readout_rows=len(rows))),flush=True)


if __name__=='__main__':main()
