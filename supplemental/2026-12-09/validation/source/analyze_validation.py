"""Read-only scientific audit and tables; no selection based on reference errors."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import csv,json,statistics,hashlib,platform,sys,html
from pathlib import Path
from collections import defaultdict,Counter
from importlib.metadata import version,PackageNotFoundError
import numpy as np
from qualification import OUTPUT,write


def save_csv(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not rows:return
    with path.open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def summarize(rows):
    groups=defaultdict(list)
    for r in rows:groups[(r['case'],r['method'],r['R'])].append(r)
    result=[]
    for (case,method,R),group in sorted(groups.items()):
        errors=[x['error_mHa'] for x in group]
        result.append(dict(case=case,method=method,R=R,n=len(group),mean_error_mHa=statistics.mean(errors),
            sd_error_mHa=statistics.stdev(errors) if len(errors)>1 else 0.,
            min_actual_d=min(x['actual_d'] for x in group),max_actual_d=max(x['actual_d'] for x in group),
            chemical_accuracy_fraction=sum(x<=1.6 for x in errors)/len(errors),
            mean_final_CNOT=statistics.mean(x['final_CNOT'] for x in group),
            mean_total_CNOT_applications=statistics.mean(x['total_CNOT_applications'] for x in group),
            mean_pilot_shots=statistics.mean(x['pilot_shots'] for x in group),
            CPU_cap_count=sum('CPU_CAP' in x['stop'] for x in group),
            stop_counts=json.dumps(dict(Counter(x['stop'] for x in group)),sort_keys=True)))
    return result


def main():
    out=OUTPUT/'analysis';refs={x['case']:x['reference_energy_Ha'] for x in json.loads((OUTPUT/'qualification/summary.json').read_text())['cases']}
    bounds={(r['case'],r['R']):r['best']['energy_Ha'] for r in json.loads((OUTPUT/'product-space-bound/summary.json').read_text())['results']}
    rows=[];failures=[];audit=[];snapshot={}
    for label,path in [('phase1','phase1-terminal.json'),('phase2','phase2-terminal.json'),('adapt','adapt-controls/terminal.json')]:
        f=OUTPUT/path
        if f.exists():
            d=json.loads(f.read_text());snapshot[label]=dict(terminal=True,total=d['total'],failed=d['failed'])
        else:
            status=OUTPUT/('adapt-controls/status.json' if label=='adapt' else label+'-status.json')
            d=json.loads(status.read_text());snapshot[label]=dict(terminal=False,total=d['total'],completed=d['terminal'],failed=d['failed'])
    for f in sorted((OUTPUT/'runs').glob('phase*/*/*/result.json')):
        d=json.loads(f.read_text());c=d['config'];case=c['case'];method=c['variant'];member=d['members'];weights=[x['shots'] for x in member]
        if not method.startswith(('phase1-','phase2-')):continue # phase3 has its own registered analysis
        mean_cnot=sum(x['resources']['cnot_count']*x['shots'] for x in member)/sum(weights)
        if d['status']!='COMPLETED':raise RuntimeError('Invalid terminal state')
        if d['pilot_model_shots']+sum(weights)!=100000:raise RuntimeError('RAACS shot accounting')
        if d['probability_parity_max_error']>1e-10:raise RuntimeError('RAACS circuit verification')
        for read in d['readouts']:
            R=read['R'];E=read['energy_Ha'];lower=bounds.get((case,R))
            if E<refs[case]-1e-8 or (lower is not None and E<lower-1e-8):raise RuntimeError('Variational bound violation')
            if abs(read['spin_square'])>1e-8 or not read['CI_converged']:raise RuntimeError('Invalid singlet CI')
            exact=next(x for x in d['exact_probability_readouts'] if x['R']==R)
            rows.append(dict(case=case,method=method,seed=c['seed'],R=R,actual_d=read['actual_d'],
                singlet_dimension=read['spin_basis']['singlet_dimension'],energy_Ha=E,error_mHa=1000*(E-refs[case]),
                gap_to_restricted_family_minimum_mHa=1000*(E-lower) if lower is not None else '',
                finite_minus_exact_probability_mHa=1000*(E-exact['energy_Ha']),
                final_CNOT=mean_cnot,total_CNOT_applications=d['costs']['all_model_CNOT_applications'],
                pilot_shots=d['pilot_model_shots'],stop=d['construction_stop_reason'],
                CPU_seconds=d['total_CPU_seconds'],source=str(f.relative_to(OUTPUT))))
        audit.append(dict(source=str(f.relative_to(OUTPUT)),sha256=hashlib.sha256(f.read_bytes()).hexdigest(),checked=True))
    for f in sorted((OUTPUT/'adapt-controls/runs').glob('*/*/*/result.json')):
        d=json.loads(f.read_text());c=d['config']
        if not 120310<=c['seed']<120320:continue # exact original registered batch; extensions analyzed separately
        case=c['case'];method=f"{c['method']}-Ns{c['shots_per_iteration']}";read=d['common_final'];R=c['common_readout_R'];E=read['energy_Ha'];lower=bounds[(case,R)]
        if d['pilot_model_shots']+d['final_model_shots']!=100000:raise RuntimeError('ADAPT shot accounting')
        if abs(d['independent_circuit_infidelity'])>1e-8:raise RuntimeError('ADAPT circuit verification')
        if E<refs[case]-1e-8 or E<lower-1e-8:raise RuntimeError('ADAPT variational bound violation')
        if not read['CI_converged'] or abs(read['spin_square'])>1e-8:raise RuntimeError('ADAPT common singlet CI')
        rows.append(dict(case=case,method=method,seed=c['seed'],R=R,actual_d=read['actual_d'],
            singlet_dimension=read['spin_basis']['singlet_dimension'],energy_Ha=E,error_mHa=1000*(E-refs[case]),
            gap_to_restricted_family_minimum_mHa=1000*(E-lower),finite_minus_exact_probability_mHa=1000*(E-d['exact_common_final']['energy_Ha']),
            final_CNOT=d['resources']['cnot_count'],total_CNOT_applications=d['total_CNOT_applications'],
            pilot_shots=d['pilot_model_shots'],stop=d['stop'],CPU_seconds=d['total_CPU_seconds'],source=str(f.relative_to(OUTPUT))))
        audit.append(dict(source=str(f.relative_to(OUTPUT)),sha256=hashlib.sha256(f.read_bytes()).hexdigest(),checked=True))
    for base in [OUTPUT/'runs',OUTPUT/'adapt-controls/runs']:
        for f in base.rglob('failure.json'):
            failures.append(dict(path=str(f.relative_to(OUTPUT)),error=json.loads(f.read_text()).get('error')))
    summaries=summarize(rows);save_csv(out/'all-readouts.csv',rows);save_csv(out/'group-summary.csv',summaries)
    rng=np.random.default_rng(202612012);contrasts=[]
    for case in refs:
        baseline='phase1-aligned-R4' if case.startswith('LiH') else 'phase2-aligned-R4'
        base=np.array([x['error_mHa'] for x in rows if x['case']==case and x['method']==baseline and x['R']==4])
        if len(base)!=10:continue
        for method in sorted({x['method'] for x in rows if x['case']==case and x['R']==4 and x['method']!=baseline}):
            values=np.array([x['error_mHa'] for x in rows if x['case']==case and x['method']==method and x['R']==4])
            if len(values)!=10:continue
            samples=rng.choice(values,(20000,len(values))).mean(axis=1)-rng.choice(base,(20000,len(base))).mean(axis=1)
            lo,hi=np.quantile(samples,[.025,.975])
            contrasts.append(dict(case=case,method=method,baseline=baseline,mean_error_difference_mHa=float(values.mean()-base.mean()),
                bootstrap_95_low_mHa=float(lo),bootstrap_95_high_mHa=float(hi),trials_per_arm=10,
                scope='unpaired exploratory percentile bootstrap; not corrected for multiple comparisons; no generalization beyond fixtures'))
    save_csv(out/'exploratory-contrasts.csv',contrasts)
    classical=json.loads((OUTPUT/'classical-controls/results.json').read_text())['results'];ctable=[]
    for r in classical:
        case=r['case'];E=r['final']['energy_Ha']
        if E<refs[case]-1e-8:raise RuntimeError('Classical variational bound violation')
        ctable.append(dict(case=case,method=r['method'],criterion=r.get('criterion',''),parent_cap=r.get('parent_cap',''),R=r.get('R',''),
            epsilon_Ha=r.get('epsilon_Ha',''),actual_d=r['final']['actual_d'],singlet_dimension=r['final']['singlet_dimension'],
            energy_Ha=E,error_mHa=1000*(E-refs[case]),CPU_seconds=r['CPU_seconds'],stop=r['stop']))
    save_csv(out/'classical-summary.csv',ctable)
    btable=[dict(case=c,R=R,error_floor_mHa=1000*(E-refs[c]),minimum_energy_Ha=E) for (c,R),E in sorted(bounds.items())]
    save_csv(out/'restricted-space-minima.csv',btable)
    env=dict(python=sys.version,platform=platform.platform(),architecture=platform.machine(),packages={})
    for package in ['numpy','scipy','pyscf','qiskit','openfermion','numba','ffsim','jax','matplotlib']:
        try:env['packages'][package]=version(package)
        except PackageNotFoundError:env['packages'][package]=None
    write(out/'environment.json',env)
    result=dict(status='COMPLETE_BATCHES' if all(x['terminal'] and x['failed']==0 for x in snapshot.values()) else 'PARTIAL_SNAPSHOT',
        full_goal_complete=False,batches=snapshot,checked_construction_runs=len(audit),readout_rows=len(rows),classical_runs=len(classical),
        discovered_failures=failures,audit=audit,summary=summaries,
        limitations=['exploratory molecular fixtures and seeds; no independent confirmation',
            'ADAPT and HF-separated numerical settings differ from paper figures',
            'HF-separated exact2 initializer differs from paper pool-only greedy initialization',
            'RAACS K ablations equalize total shots but not candidate counts',
            'classical small-system time excludes interpreter startup and is not an optimized HCI performance benchmark',
            'no noisy-device or quantum-hardware runs; large fixed-bank diagnostic is one archived construction seed'])
    write(out/'audit.json',result)
    def table(items,keys):
        return '<table><thead><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in keys)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(f'{r[k]:.6g}' if isinstance(r[k],float) else str(r[k]))+'</td>' for k in keys)+'</tr>' for r in items)+'</tbody></table>'
    body='''<!doctype html><html lang="ja"><meta charset="utf-8"><title>RAACS追加実験・検証記録</title><style>body{font-family:system-ui,sans-serif;max-width:1300px;margin:40px auto;padding:0 24px;line-height:1.7;color:#202830}table{border-collapse:collapse;width:100%;font-size:13px;margin:20px 0}th,td{border:1px solid #ccd3da;padding:7px;text-align:right}th:first-child,td:first-child{text-align:left}th{background:#eff3f7}p{max-width:1000px}.note{background:#fff6d9;padding:14px}a{color:#165dab}</style><h1>RAACS追加実験・検証記録</h1>'''
    body+='<p class="note">これは探索的な比較です。研究全体の検証完了を意味しません。実験条件・実装・生データを併記し、失敗やCI空間の不足を除外していません。御手洗氏本人の評価ではありません。</p>'
    body+='<p>集計状態: '+html.escape(result['status'])+'。RAACSとADAPT系は総測定回数10万回、最終測定は探索と独立です。すべて古典計算上の雑音なしシミュレーションです。</p>'
    body+='<p><a href="../novelty-assessment.txt">根拠・既存論文との比較を含む暫定評価</a> / <a href="../requirements-status.json">未完了項目と検証範囲</a></p>'
    body+='<p class="note">共通の後処理による比較だけでは優劣を確定できません。観測行列式を直接選ぶ後処理では、H₆伸長条件のRAACSとADAPT-QSCIの順位が逆転しました。以下の比較図と、後処理の感度を調べた図を併せて参照してください。</p>'
    body+='<p><a href="comparison-R4.png">共通後処理の比較図</a> / <a href="readout-sensitivity.png">後処理による順位の変化</a> / <a href="ablation-cost-error.png">選択項・回路数と資源の比較</a></p>'
    body+='<h2>実験の進捗</h2>'+table([dict(batch=k,**v) for k,v in snapshot.items()],['batch','terminal','total','failed'])
    body+='<h2>共通の後処理による比較</h2><p>Rは共通のスピン別占有列数の上限です。実際の行列式数は表のactual_d欄で確認できます。エネルギー誤差の単位はmHa。標準偏差は試行間のばらつきです。CPU時間上限による終了も集計に含めます。</p>'
    body+=table(summaries,['case','method','R','n','mean_error_mHa','sd_error_mHa','min_actual_d','max_actual_d','mean_final_CNOT','mean_total_CNOT_applications','CPU_cap_count'])
    body+='<h2>CI空間の制限による誤差の下限</h2><p>HF占有列を含む共通α・β占有列の直積空間を全列挙し、各空間の一重項最低エネルギーを求めました。この限られた空間族に対する下限であり、任意の同じ行列式数のCI空間に対する下限ではありません。</p>'+table(btable,['case','R','error_floor_mHa'])
    body+='<h2>比較の限界</h2><ul>'+''.join('<li>'+html.escape(x)+'</li>' for x in result['limitations'])+'</ul>'
    body+='<p>数値: <a href="group-summary.csv">群別集計CSV</a> / <a href="all-readouts.csv">全試行CSV</a> / <a href="classical-summary.csv">古典対照CSV</a> / <a href="audit.json">検証記録JSON</a></p></html>'
    (out/'report.html').write_text(body)
    print(json.dumps({k:v for k,v in result.items() if k not in ['audit','summary','limitations']}),flush=True)


if __name__=='__main__':main()
