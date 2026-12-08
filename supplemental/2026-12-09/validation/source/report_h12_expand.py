"""Source-shape controlled effects and explicitly retrospective CPU accounting."""
import os
os.environ['MPLCONFIGDIR']='/LOCAL_CHECKOUT/work/matplotlib-cache'
import csv,html,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from qualification import write
from h12_expand_compare import BASE,PBASE,QBASE,CASE,SEEDS,BRANCHES


def bootstrap(values,rng):
    x=np.array(values,float);means=rng.choice(x,(20000,len(x))).mean(axis=1)
    return dict(n=len(x),mean=float(x.mean()),sd=float(x.std(ddof=1)),median=float(np.median(x)),
        minimum=float(x.min()),maximum=float(x.max()),mean_bootstrap95=np.quantile(means,[.025,.975]).tolist(),
        mean_bootstrap97_5=np.quantile(means,[.0125,.9875]).tolist())


def main():
    assert json.loads((BASE/'audit.json').read_text())['status']=='PASSED'
    assert json.loads((BASE/'budget-extension/audit.json').read_text())['status']=='PASSED'
    coverage_audit=json.loads((BASE/'budget-coverage-repair-v1/audit.json').read_text());assert coverage_audit['status']=='PASSED'
    out=BASE/'analysis';out.mkdir(parents=True,exist_ok=True)
    ref=json.loads((QBASE/'audit-only-FCI'/CASE/'result.json').read_text())['energy_Ha']
    initial=json.loads((PBASE/'rounds/1/result.json').read_text())['energy_Ha'];rng=np.random.default_rng(20261203)
    prep=json.loads((BASE/'preparation.json').read_text());rows=[];parents={}
    for branch in BRANCHES:
        for seed in SEEDS:
            r=json.loads((BASE/'runs'/branch/str(seed)/'result.json').read_text());parents[branch,seed]=r
            for s in r['stages']:
                rows.append(dict(branch=branch,seed=seed,stage=s['stage'],D=s['D'],added_D=r['proposal']['added_D'],
                    energy_Ha=s['energy_Ha'],error_mHa=1000*(s['energy_Ha']-ref),algorithm_CPU_seconds=s['algorithm_CPU_seconds'],
                    gain_over_initial_mHa=1000*(initial-s['energy_Ha']),
                    best_final_D20000_error_mHa=1000*(s['best_final_D20000']['energy_Ha']-ref)))
    group_stats=[]
    for branch in BRANCHES:
        for stage in ('expanded','compressed','continued'):
            selected=[r for r in rows if r['branch']==branch and r['stage']==stage]
            group_stats.append(dict(branch=branch,stage=stage,error_mHa=bootstrap([r['error_mHa'] for r in selected],rng),
                best_D20000_error_mHa=bootstrap([r['best_final_D20000_error_mHa'] for r in selected],rng),
                mean_postprocessing_CPU_seconds=float(np.mean([r['algorithm_CPU_seconds'] for r in selected]))))
    contrasts=[]
    for other in ('classical','random'):
        deltas=[1000*(parents[other,s]['best_final_D20000']['energy_Ha']-parents['RAACS',s]['best_final_D20000']['energy_Ha']) for s in SEEDS]
        contrasts.append(dict(other=other,RAACS_gain_mHa=bootstrap(deltas,rng),
            improved=int(np.count_nonzero(np.array(deltas)>1e-6)),worsened=int(np.count_nonzero(np.array(deltas)<-1e-6)),
            scope='Paired by source-dependent bundle quota; exploratory two comparisons'))
    timing=[json.loads((BASE/'classical-timing'/str(k)/'result.json').read_text()) for k in range(3)]
    pure={};budgets=(30,60,100)
    for budget in budgets:
        values=[1000*(min([initial]+[r['energy_Ha'] for r in t['rows'] if r['algorithm_CPU_seconds']<=budget])-ref) for t in timing]
        pure[budget]=dict(errors_mHa=values,min_error_mHa=min(values),max_error_mHa=max(values),median_error_mHa=float(np.median(values)))
    budget_rows=[]
    for seed in SEEDS:
        p=parents['RAACS',seed];extension=json.loads((BASE/'budget-extension/runs'/str(seed)/'result.json').read_text())
        for scheme,source_key in [('full-source','historical_RAACS_total_CPU_seconds'),('construction-only','historical_RAACS_construction_CPU_seconds')]:
            fee=p['proposal'][source_key];events=[]
            for s in p['stages']:
                if s['stage']!='expanded':events.append((fee+s['algorithm_CPU_seconds'],s['energy_Ha'],s['stage']))
            for row in extension['rows']:
                events.append((fee+p['algorithm_CPU_seconds']+row['extension_algorithm_CPU_seconds'],row['energy_Ha'],f"extension-{row['step']}"))
            repair_path=BASE/'budget-coverage-repair-v1'/str(seed)/'result.json'
            if repair_path.exists():
                repair=json.loads(repair_path.read_text())
                for row in repair['rows']:
                    events.append((fee+p['algorithm_CPU_seconds']+extension['extension_algorithm_CPU_seconds']+row['repair_algorithm_CPU_seconds'],row['energy_Ha'],f"coverage-repair-{row['step']}"))
            for budget in budgets:
                eligible=[(0.,initial,'initial')]+[e for e in events if e[0]<=budget]
                chosen=min(eligible,key=lambda x:x[1]);error=1000*(chosen[1]-ref)
                budget_rows.append(dict(seed=seed,cost_scheme=scheme,budget_CPU_seconds=budget,
                    error_mHa=error,selected_stage=chosen[2],selected_completed_CPU_seconds=chosen[0],
                    historical_source_CPU_seconds=fee,improvement_over_pure_median_mHa=pure[budget]['median_error_mHa']-error,
                    improvement_over_pure_best_timing_mHa=pure[budget]['min_error_mHa']-error,
                    improvement_over_pure_worst_timing_mHa=pure[budget]['max_error_mHa']-error))
    budget_stats=[]
    for scheme in ('full-source','construction-only'):
        for budget in budgets:
            selected=[r for r in budget_rows if r['cost_scheme']==scheme and r['budget_CPU_seconds']==budget]
            budget_stats.append(dict(cost_scheme=scheme,budget_CPU_seconds=budget,
                error_mHa=bootstrap([r['error_mHa'] for r in selected],rng),
                improvement_over_pure_median_mHa=bootstrap([r['improvement_over_pure_median_mHa'] for r in selected],rng),
                beats_all_three_timing_repetitions=sum(r['improvement_over_pure_best_timing_mHa']>1e-6 for r in selected),
                initial_only=sum(r['selected_stage']=='initial' for r in selected)))
    summary=dict(status='COMPLETED',source_constructions_reused=20,new_constructions=0,proposal_conditions=60,
        initial_error_mHa=1000*(initial-ref),group_stats=group_stats,paired_contrasts=contrasts,budget_stats=budget_stats,
        pure_classical_budget_results=pure,new_model_shots=0,historical_source_model_shots=2000000,actual_QPU_shots=0,
        timing_repetitions_are_not_independent_scientific_trials=True,
        inference='One used geometry; retrospective source CPU plus new postprocessing; not contemporaneous end-to-end or QPU-time matched',
        common_initial_state='First classical-pilot D20000 CI, all branches identical; sourceRAACSconstructedHFbeforehand')
    summary.update(primary_cost_scheme='construction-only',full_source_cost_is_engineering_sensitivity_only=True,
        coverage_repair_sources=coverage_audit['repaired_sources'],coverage_repair_states=coverage_audit['states'])
    write(out/'summary.json',summary)
    for name,data in [('stages',rows),('budget-readouts',budget_rows)]:
        with (out/f'{name}.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':170})
    fig,(a,b)=plt.subplots(1,2,figsize=(12.6,5.3));fig.subplots_adjust(left=.065,right=.98,top=.84,bottom=.23,wspace=.27)
    colors={'RAACS':'#2869aa','classical':'#b66c2e','random':'#89939e'}
    for j,branch in enumerate(BRANCHES):
        vals=[1000*(parents[branch,s]['best_final_D20000']['energy_Ha']-ref) for s in SEEDS]
        a.scatter(j+np.linspace(-.12,.12,20),vals,s=17,color=colors[branch],alpha=.75)
        stat=next(x for x in group_stats if x['branch']==branch and x['stage']=='continued')['best_D20000_error_mHa'];lo,hi=stat['mean_bootstrap95'];mean=stat['mean']
        a.errorbar([j],[mean],yerr=[[mean-lo],[hi-mean]],fmt='_',color='black',capsize=4,ms=15)
    a.set_xticks(range(3),['RAACS','Classical','Random']);a.set_ylabel('Best final D=20,000 error (mHa)');a.set_title('Matched proposal-bundle counts and sizes')
    for scheme,color,label in [('construction-only','#2869aa','Construction CPU charged (primary)'),('full-source','#b66c2e','Full source CPU incl. audit (sensitivity)')]:
        gs=[s for s in budget_stats if s['cost_scheme']==scheme];x=[s['budget_CPU_seconds'] for s in gs];y=[s['error_mHa']['mean'] for s in gs]
        b.plot(x,y,'o-',color=color,label=label)
        b.fill_between(x,[s['error_mHa']['mean_bootstrap95'][0] for s in gs],[s['error_mHa']['mean_bootstrap95'][1] for s in gs],color=color,alpha=.13)
    b.plot(budgets,[pure[n]['median_error_mHa'] for n in budgets],'s--',color='#555',label='Pure classical continuation')
    b.fill_between(budgets,[pure[n]['min_error_mHa'] for n in budgets],[pure[n]['max_error_mHa'] for n in budgets],color='#555',alpha=.2)
    b.set_xticks(budgets);b.set_xlabel('Accounted incremental CPU budget (s)');b.set_ylabel('Best completed D=20,000 error (mHa)')
    b.set_title('RAACS branch also continues classical search');b.legend(fontsize=8,frameon=False)
    fig.suptitle('H12, 1.8 Angstrom: candidate-source and recorded-cost controls')
    fig.text(.035,.035,'20 reused measured sources; no new quantum shots. CPU accounting mixes historical source costs with current postprocessing.\nColored bands: 95% mean intervals across 20 source constructions. Gray: three timing repetitions of one classical trajectory.',fontsize=8.5)
    for ext in ('png','pdf'):fig.savefig(out/f'comparison.{ext}')
    plt.close(fig)
    text='''RAACS配置の追加・対角化と、反復古典探索の費用比較

比較の意味
H12/STO-3G・1.8 Åの同じ初期CI状態20000配置から始める。既存RAACS原実装20構成の独立最終測定から得た配置を追加し、拡大空間で対角化する。保護基準14463配置を残し、CI係数の二乗をスピンについて閉じた配置群ごとに合計して20000配置へ戻す。その後、同じASCI型の古典更新を1回行う。
古典対照は外部の一次摂動係数で順位付けし、無作為対照は一様抽出する。両対照は、RAACSが追加した配置群の大きさごとの個数を一致させた。これは提案の質を調べる対照であり、原法全体の比較ではない。60条件は20構成に対応する後処理で、60独立の回路構成ではない。新規測定は0、既存20構成の測定は合計200万回のモデル上の試行である。

一次の係数推定だけで候補を追加する対照の限界
全ての直接結合候補を列挙した後で、その外へ配置を追加しても、現在のCI状態からの一次の係数推定はゼロになる。今回の選択規則はゼロ得点の配置群を採用しない。9状態×41提案集合の369組で、この構造と独立ハミルトニアン作用の整合を確認した。これは全直接結合候補・一次の得点・ゼロ得点排除という条件下の性質で、量子提案一般の無効性ではない。このため、追加した配置を含む空間で対角化する対照を用いた。

配置数を揃えた比較（最後の共通更新までの最良D20000誤差）
'''
    for branch in BRANCHES:
        s=next(x for x in group_stats if x['branch']==branch and x['stage']=='continued')['best_D20000_error_mHa']
        text+=f"{branch}: 平均{s['mean']:.6f}mHa、標準偏差{s['sd']:.6f}、平均95%区間{s['mean_bootstrap95']}。\n"
    for c in contrasts:
        s=c['RAACS_gain_mHa'];text+=f"RAACSの{c['other']}に対する平均改善{s['mean']:.6f}mHa、対応付き95%区間{s['mean_bootstrap95']}。改善{c['improved']}/20、悪化{c['worsened']}/20。\n"
    text+='''
費用を算入した比較
RAACS側だけを1回の更新で止めず、その後も古典更新を継続した。30・60・100CPU秒以内に完了した20000配置の状態だけから最良値を選び、予算超過後の結果を遡って使わない。共通初期CIと保護基準の準備は両側で共通として別計上する。途中の拡大空間の低いエネルギーは、最終次元を揃えた結果には使わない。
RAACSの過去の構成CPUのみを加える条件と、過去の全プロセスCPUを加える条件を示す。後者は当時の独立検算等も含み、前者は構成後の処理を省く。どちらも物理的なQPU実行時間ではない。古典側は同じ初期状態から現在の環境で3回時間を測り直した。3回は計時反復であり、独立した科学的試行ではない。CPU時間には実行時の並列負荷や機械状態の影響が残る。
一次評価はRAACSに有利な「構成CPUのみ」の算入とする。検算を含む全プロセスCPUは工程上の感度分析に限り、アルゴリズム固有の費用と解釈しない。
最初の費用集計で、全プロセスCPUを基準にした停止が、構成CPUのみでは100秒に達しない2系列を見つけた。該当系列7004・7012を保存状態から継続し、安い算入条件でも100秒までの結果を取得した。不足のあった初回報告はanalysis-incomplete-cost-coverageへ未確定として保存した。修正対象は時間不足だけで選び、エネルギーで選別していない。
'''
    for budget in budgets:
        text+=f"\n予算{budget}CPU秒：古典のみの誤差範囲{pure[budget]['min_error_mHa']:.6f}〜{pure[budget]['max_error_mHa']:.6f}mHa。\n"
        for scheme in ('full-source','construction-only'):
            s=next(x for x in budget_stats if x['cost_scheme']==scheme and x['budget_CPU_seconds']==budget)
            text+=f"  {scheme}: RAACS併用平均誤差{s['error_mHa']['mean']:.6f}mHa、古典計時中央値に対する平均改善{s['improvement_over_pure_median_mHa']['mean']:.6f}mHa、古典3計時全てを上回る構成{s['beats_all_three_timing_repetitions']}/20。\n"
    text+='''
新規性について判断できる範囲
配置提案の質、追加配置の採用規則、提案に要した費用を分けた。残差に基づく回路構成に新しい式が含まれることと、この条件で計算資源に見合う改善が得られることは別の主張である。最初の候補追加で差が出ても、古典法を同じ時間だけ反復した比較で残るかを確認する必要がある。
今回の費用比較は保存済み構成の時間を用いた事後的な集計であり、新しく全手順を同時条件で実行した厳密な時間比較ではない。新しい未使用分子、最適化された古典手法、共通初期状態からのRAACS再構成、実機雑音の確認が残る。量子優位性や全QSCI/SQD手法への一般的な優劣は主張しない。

検算
全提案集合を観測記録から再生成し、配置群の個数・大きさ、無作為乱数、古典順位を確認した。拡大・圧縮・共通更新の全180状態のエネルギーを別のPySCFハミルトニアン作用で照合し、全圧縮の選択規則を再計算した。さらにRAACS側の継続状態と費用台帳を検算した。数値と原記録はCSVとaudit.jsonに保存した。
一次資料ASCI: https://arxiv.org/abs/1603.02686
QRE: https://arxiv.org/html/2611.12672v1
'''
    comparison=next(c for c in contrasts if c['other']=='classical')['RAACS_gain_mHa']
    primary=next(s for s in budget_stats if s['cost_scheme']=='construction-only' and s['budget_CPU_seconds']==100)
    text+=f"\n今回の結論：配置群を揃えた古典提案に対するRAACSの平均改善は{comparison['mean']:.6f}mHa、95%区間は{comparison['mean_bootstrap95']}。この区間はゼロを含み、追加配置の質について古典提案を上回る効果は確認できなかった。構成CPUのみを算入した100秒ではRAACS併用平均誤差{primary['error_mHa']['mean']:.6f}mHa、古典のみの計時範囲{pure[100]['min_error_mHa']:.6f}〜{pure[100]['max_error_mHa']:.6f}mHaであった。この一構造・事後費用集計では、反復古典法に対する改善も支持されない。一般の分子・新規構成での優劣は未確定。\n"
    (out/'findings.txt').write_text(text)
    (out/'report.html').write_text('<!doctype html><html lang="ja"><meta charset="utf-8"><title>配置追加と反復費用比較</title><style>body{max-width:1120px;margin:36px auto;padding:0 24px;font:16px/1.8 system-ui;color:#182533}img{width:100%}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:inherit}</style><h1>RAACSの配置追加と古典探索の比較</h1><img src="comparison.png" alt="配置提案の比較とCPU予算別の誤差"><p><a href="stages.csv">全段階CSV</a> · <a href="budget-readouts.csv">費用別CSV</a> · <a href="../audit.json">検算</a> · <a href="comparison.pdf">図PDF</a></p><pre>'+html.escape(text)+'</pre></html>')
    print(json.dumps(dict(contrasts=contrasts,budget_stats=budget_stats,pure=pure),ensure_ascii=False))


if __name__=='__main__':main()
