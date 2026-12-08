"""Finite QRE sampling: independent-branch uncertainty, attempt costs, and scope."""
import os
os.environ['MPLCONFIGDIR']='/LOCAL_CHECKOUT/work/matplotlib-cache'
import csv
import html
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
from qualification import OUTPUT,write
from qre_finite_prepare import BASE,QBASE,CASE,BRANCHES,CHECKPOINTS


def main():
    audit=json.loads((BASE/'audit.json').read_text());assert audit['status']=='PASSED'
    assert audit['total_attempted_preparations']==40000000
    out=BASE/'analysis';out.mkdir(parents=True,exist_ok=True)
    prep=json.loads((BASE/'preparation.json').read_text())
    ref=json.loads((QBASE/'audit-only-FCI'/CASE/'result.json').read_text())['energy_Ha']
    controls=json.loads((OUTPUT/'h12-proposal-comparison-v1/analysis/summary.json').read_text())['controls']
    eclass=controls['30000']['energy_Ha'];erich=controls['308934']['energy_Ha']
    coverage={(x['branch'],x['seed'],x['attempted_shots']):x for x in audit['coverage_rows']}
    rows=[]
    for path in sorted((BASE/'runs').glob('*/*/*/result.json')):
        r=json.loads(path.read_text());r.update(coverage[(r['branch'],r['seed'],r['attempted_shots'])])
        r.update(error_mHa=1000*(r['energy_Ha']-ref),gain_over_classical30k_mHa=1000*(eclass-r['energy_Ha']),
                 gain_over_classical308934_mHa=1000*(erich-r['energy_Ha']))
        rows.append(r)
    assert len(rows)==120
    rng=np.random.default_rng(20261202);groups=[];contrasts=[]
    for branch in BRANCHES:
        for n in CHECKPOINTS:
            selected=[r for r in rows if r['branch']==branch and r['attempted_shots']==n];assert len(selected)==20
            values=np.array([r['error_mHa'] for r in selected]);boot=rng.choice(values,(20000,20)).mean(axis=1)
            g=dict(branch=branch,attempted_shots=n,n=20,mean_error_mHa=float(values.mean()),
                sd_error_mHa=float(values.std(ddof=1)),median_error_mHa=float(np.median(values)),
                min_error_mHa=float(values.min()),max_error_mHa=float(values.max()),
                mean_error_bootstrap95_mHa=np.quantile(boot,[.025,.975]).tolist(),
                mean_gain_over_classical30k_mHa=1000*(eclass-ref)-float(values.mean()),
                mean_gain_over_classical308934_mHa=1000*(erich-ref)-float(values.mean()))
            for key in ('accepted_shots','rejected_shots','baseline_reference_hits','external_draws','distinct_external_observed',
                'repeated_external_draws','quantum_pool_D','union_pool_D','selected_exclusive_D',
                'ideal_selected_exclusive_covered_before_pool_cap','ideal_selected_exclusive_covered_after_pool_cap'):
                g['mean_'+key]=float(np.mean([r[key] for r in selected]))
            groups.append(g)
    for n in CHECKPOINTS:
        a=np.array([r['error_mHa'] for r in rows if r['branch']=='projected' and r['attempted_shots']==n])
        b=np.array([r['error_mHa'] for r in rows if r['branch']=='unprojected' and r['attempted_shots']==n])
        # Branch seeds name independent RNG streams: no paired inference.
        boot=rng.choice(b,(20000,20)).mean(axis=1)-rng.choice(a,(20000,20)).mean(axis=1)
        contrasts.append(dict(attempted_shots=n,projection_gain_mHa=float(b.mean()-a.mean()),
            independent_bootstrap95_mHa=np.quantile(boot,[.025,.975]).tolist(),
            bonferroni_three_contrasts_bootstrap_interval_mHa=np.quantile(boot,[.05/6,1-.05/6]).tolist(),
            inference='Exploratory independent-branch bootstrap; checkpoints within each trajectory are correlated'))
    exact={r['branch']:dict(error_mHa=1000*(r['exact_energy_Ha']-ref),acceptance_probability=r['acceptance_probability'],
        conditional_external_probability=r['probability_outside_baseline_reference'],
        per_attempt_external_probability=r['acceptance_probability']*r['probability_outside_baseline_reference']) for r in prep['branches']}
    summary=dict(status='COMPLETED',groups=groups,projection_contrasts=contrasts,exact_probability_controls=exact,
        classical30k_error_mHa=controls['30000']['error_mHa'],classical308934_error_mHa=controls['308934']['error_mHa'],
        independent_sampling_trajectories=40,cumulative_checkpoints=120,total_unique_attempts=40000000,
        new_circuit_construction_trials=0,actual_QPU_shots=0,
        scope='One geometry, fixed ideal circuits, common finalD20k; not matched total runtime or hardware reproduction',
        uncertainty_scope='Sampling randomness only, not circuit-search variation, molecular generality or model discrepancy')
    write(out/'summary.json',summary)
    for name,data in [('readouts',rows),('summary',groups),('projection-contrasts',contrasts)]:
        with (out/f'{name}.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':170})
    fig,(a,b)=plt.subplots(1,2,figsize=(12,5.2));fig.subplots_adjust(left=.075,right=.98,bottom=.21,top=.86,wspace=.26)
    colors={'projected':'#2869aa','unprojected':'#c47230'}
    for branch,label in [('projected','Projection'),('unprojected','No projection')]:
        gs=[g for g in groups if g['branch']==branch];x=np.array([g['attempted_shots'] for g in gs]);y=np.array([g['mean_error_mHa'] for g in gs])
        ci=np.array([g['mean_error_bootstrap95_mHa'] for g in gs]);a.errorbar(x,y,yerr=[y-ci[:,0],ci[:,1]-y],fmt='o-',capsize=4,color=colors[branch],label=label)
        a.axhline(exact[branch]['error_mHa'],color=colors[branch],ls=':',lw=1)
        b.plot(x,[g['mean_external_draws']/g['attempted_shots'] for g in gs],'o-',color=colors[branch],label=label)
    a.axhline(controls['308934']['error_mHa'],color='#747a7c',ls='--',lw=1,label='Classical 309k pool (different cost)')
    a.set_ylabel('Variational error relative to FCI (mHa)');a.set_title('Same final 20,000 determinants');a.legend(fontsize=8,frameon=False)
    b.set_ylabel('External observations / attempted preparations');b.set_title('Baseline hits, repeats and rejection charged');b.set_ylim(0,.1);b.legend(frameon=False)
    for ax in (a,b):ax.set_xscale('log');ax.set_xticks(CHECKPOINTS,['10,000','100,000','1,000,000']);ax.xaxis.set_minor_formatter(NullFormatter());ax.set_xlabel('Attempted preparations per trajectory')
    fig.suptitle('H12 / STO-3G, 1.8 Angstrom: finite QRE sampling')
    fig.text(.035,.035,'20 independent sampling trajectories per branch. Bars: pointwise 95% mean intervals. Dotted lines: exact-probability ranking.',fontsize=9)
    for ext in ('png','pdf'):fig.savefig(out/f'finite-sampling.{ext}')
    plt.close(fig)
    text='''QREの有限測定と途中射影：H12・1.8 Å

実施範囲
同じCAS参照状態、同じ10生成子、同じ角度0.15を用い、5生成子の後の射影だけを変えた。最終20000行列式、古典候補30000、CEN2採用を共通とした。各枝20個の独立な標本抽出系列で、1万・10万・100万回の累積試行を評価した。合計4000万回のモデル上の状態準備であり、実機測定は0。120評価点は120独立試行ではなく、新しい回路探索でもない。

結果（平均FCI誤差±標準偏差、mHa）
試行回数    射影あり             射影なし             射影による平均改善と95%区間
'''
    for n,c in zip(CHECKPOINTS,contrasts):
        p=next(g for g in groups if g['branch']=='projected' and g['attempted_shots']==n);u=next(g for g in groups if g['branch']=='unprojected' and g['attempted_shots']==n)
        text+=f"{n:8d}  {p['mean_error_mHa']:.6f} ± {p['sd_error_mHa']:.6f}  {u['mean_error_mHa']:.6f} ± {u['sd_error_mHa']:.6f}  {c['projection_gain_mHa']:.6f} {c['independent_bootstrap95_mHa']}\n"
    text+=f'''
正確な確率による選択では、射影あり{exact['projected']['error_mHa']:.6f}、なし{exact['unprojected']['error_mHa']:.6f} mHa。射影の改善は{exact['unprojected']['error_mHa']-exact['projected']['error_mHa']:.6f} mHaだった。有限測定の差は試行数に依存し、常に射影が良いとは言えない。各95%区間は探索的な比較であり、3比較に対するBonferroni調整の区間もCSVへ保存した。同じ番号のseedでも枝間は独立した乱数列であり、対応のある比較として扱っていない。

費用と原因
射影ありの受理確率は{exact['projected']['acceptance_probability']:.9f}。受理後に基準空間の外を観測する確率は{exact['projected']['conditional_external_probability']:.9f}だが、試行1回当たりでは{exact['projected']['per_attempt_external_probability']:.9f}。射影なしは{exact['unprojected']['per_attempt_external_probability']:.9f}である。射影は受理後の分布を変えるが、棄却費用を含めると外部配置の観測数自体が増えるわけではない。どの配置が得られるかも重要である。
射影あり2000万試行の受理は{audit['totals']['projected']['accepted']}、棄却は{audit['totals']['projected']['rejected']}。初期状態準備は全試行で必要。早期終了を使わず、棄却試行にも10生成子分の適用を計上した。基準配置への測定と同じ外部配置の反復も費用に含む。
正確な確率で上位配置を選ぶ結果は、有限測定で得る最終エネルギーの下界ではない。頻度順位とCEN2による採用は異なり、標本変動で候補集合が変わるためである。

独立検算
全120点の累積測定記録を乱数から再現し、配置群の選択と測定予算を照合した。最終エネルギー・残差・S²は各計算で別のPySCFハミルトニアン作用と比較し、各枝の最初の系列の全3点はCEN2と最終採用も再計算した。参照状態と射影の回路は別にコンパイルして検算した。
今回の参照状態を準備する汎用的な正確合成の一例は65519 CX、射影の一実装は42 CXだった。前者は最適化された近似準備ではなく、必要最小限の費用でもない。これをQREの本質的な費用やRAACSの優位性の根拠にはしない。論文の939 ZZPhaseは別の近似準備・コンパイルを用いる全回路の値であり、本実験の費用へ転用しない。

新規性への含意
途中射影の効果を、同一参照状態・同一生成子・同一試行回数で分離した。これはQREの構成要素に関する診断であり、RAACSの新規性や優位性の証明ではない。有限測定と棄却を考慮せず正確な確率だけで既存法を比較すると、測定予算に依存する差を見落とす。
古典308934候補の誤差は{controls['308934']['error_mHa']:.6f} mHa。これとの比較は候補探索範囲の診断に限り、古典時間や参照状態準備を揃えた比較ではない。次に必要なのは、反復する古典配置選択との費用比較と、RAACSの選択規則の同条件比較である。

残る限定
H12の一構造、雑音なし、理想参照状態に限る。生成子の指数関数と、論文の実機での成分ごとのゲート積を同一視していない。元論文との理想エネルギー差も未解決。分子間の一般性、最適化された状態準備、実機での改善、量子優位性は未検証。
一次資料：Quantum Residual Exploration for Selected Configuration Interaction, https://arxiv.org/html/2611.12672v1
'''
    (out/'findings.txt').write_text(text)
    page='<!doctype html><html lang="ja"><meta charset="utf-8"><title>QRE有限測定の検算</title><style>body{max-width:1120px;margin:36px auto;padding:0 24px;font:16px/1.8 system-ui;color:#182533}img{width:100%}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:inherit;background:#f5f7fa;padding:24px}</style><h1>QREの射影効果は測定予算に依存する</h1><img src="finite-sampling.png" alt="試行回数とエネルギー誤差・外部配置観測率"><p><a href="readouts.csv">全120点</a> · <a href="projection-contrasts.csv">射影効果</a> · <a href="../audit.json">検算記録</a> · <a href="finite-sampling.pdf">図PDF</a></p><pre>'+html.escape(text)+'</pre></html>'
    (out/'report.html').write_text(page)
    print(json.dumps(dict(groups=groups,contrasts=contrasts),ensure_ascii=False))


if __name__=='__main__':main()
