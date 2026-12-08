"""Report direct proposal comparisons without converting them to full-method superiority."""
import os
os.environ['MPLCONFIGDIR']='/LOCAL_CHECKOUT/work/matplotlib-cache'
import csv
import html
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
from qualification import OUTPUT,write
from h12_proposal_comparison import BASE
from h12_raacs_proposals import BASE as RBASE
from qre_classical_pool_controls import BASE as CBASE,QBASE,CASE
from h12_rich_classical import BASE as XBASE


def main():
    audit=json.loads((BASE/'audit.json').read_text());assert audit['status']=='PASSED'
    out=BASE/'analysis';out.mkdir(parents=True,exist_ok=True)
    eref=json.loads((QBASE/'audit-only-FCI'/CASE/'result.json').read_text())['energy_Ha']
    controls={}
    for label,rel in [('30000','common-backend-controls/classical30000'),('49154','runs/pool-49154'),
        ('100000','runs/pool-100000'),('308934','runs/pool-all-direct'),('839313','common-backend-controls/all-sector-external'),
        ('QRE','common-backend-controls/QREunion49154')]:
        d=json.loads((CBASE/rel/'result.json').read_text());r=next(r for r in d['results'] if r['rule']=='CEN2')
        controls[label]=dict(candidate_D=d['candidate_D'],energy_Ha=r['energy_Ha'],error_mHa=1000*(r['energy_Ha']-eref))
    e0=controls['30000']['energy_Ha'];rows=[];rich=[]
    for p in sorted((BASE/'runs').glob('*/*/result.json')):
        d=json.loads(p.read_text());prop=d['proposal'];label=prop['mode']+('-random' if prop['random_control'] else '')
        for r in d['results']:
            rows.append(dict(label=label,seed=prop['seed'],rule=r['rule'],candidate_D=prop['candidate_D'],
                exclusive_D=prop['exclusive_to_classical_pool_D'],selected_exclusive_D=r['selected_exclusive_D'],
                energy_Ha=r['energy_Ha'],error_mHa=1000*(r['energy_Ha']-eref),
                improvement_mHa=1000*(e0-r['energy_Ha']),D=r['D'],singlet_dimension=r['singlet_dimension'],
                construction_CPU_seconds=prop['construction_CPU_seconds']))
    xterminal=json.loads((XBASE/'terminal.json').read_text());assert xterminal['completed']==40
    rich=xterminal['results'];summaries={};rng=np.random.default_rng(20261204)
    for label in ('native-B4','modified-D64','native-B4-random'):
        selected=[r for r in rows if r['label']==label and r['rule']=='CEN2'];assert len(selected)==20
        values=np.array([r['improvement_mHa'] for r in selected]);means=np.mean(rng.choice(values,(10000,20),replace=True),axis=1)
        summaries[label]=dict(n=20,mean_improvement_mHa=float(values.mean()),std_improvement_mHa=float(values.std(ddof=1)),
            mean_error_mHa=float(np.mean([r['error_mHa'] for r in selected])),bootstrap_mean_95_interval_mHa=np.quantile(means,[.025,.975]).tolist(),
            minimum_improvement_mHa=float(values.min()),maximum_improvement_mHa=float(values.max()),
            improved_trials=int(np.count_nonzero(values>1e-6)),
            mean_construction_CPU_seconds=float(np.mean([r['construction_CPU_seconds'] for r in selected])))
    rich_summary={}
    for mode in ('native-B4','modified-D64'):
        selected=[r for r in rich if r['mode']==mode];values=np.array([r['improvement_over_rich_classical_mHa'] for r in selected])
        boot=np.mean(rng.choice(values,(10000,len(values)),replace=True),axis=1)
        rich_summary[mode]=dict(n=len(selected),mean_improvement_mHa=float(values.mean()),minimum_mHa=float(values.min()),
            maximum_mHa=float(values.max()),identical_pool_trials=sum(r['exact_identical_pool_reuse'] for r in selected),
            selected_exclusive_total=sum(r['selected_exclusive_D'] for r in selected),
            bootstrap_mean_95_interval_mHa=np.quantile(boot,[.025,.975]).tolist(),
            improved_trials=int(np.count_nonzero(values>1e-6)),worsened_trials=int(np.count_nonzero(values < -1e-6)))
    with (out/'proposal-results.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    with (out/'rich-classical-results.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rich[0]));writer.writeheader();writer.writerows(rich)
    summary=dict(status='COMPLETED',controls=controls,proposal_summaries=summaries,rich_classical_summaries=rich_summary,
        successful_construction_trials=40,main_postprocessing_conditions=60,rich_postprocessing_conditions=40,
        independence_note='100postprocessingconditions share40constructiontrajectories; do not count as100independentconstructions',
        scope='One geometry; fixed-final-D proposal comparison; different initial states and nonmatched total resources')
    write(out/'summary.json',summary)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':160})
    fig,(a,b)=plt.subplots(1,2,figsize=(13,5.4));fig.subplots_adjust(left=.065,right=.985,bottom=.21,top=.86,wspace=.24)
    labels=('native-B4-random','modified-D64','native-B4');colors=['#929ca7','#5591c9','#2464a4']
    for i,(label,color) in enumerate(zip(labels,colors)):
        values=[r['improvement_mHa'] for r in rows if r['label']==label and r['rule']=='CEN2']
        a.scatter(i+np.linspace(-.12,.12,len(values)),values,color=color,s=18,alpha=.75)
        mean=summaries[label]['mean_improvement_mHa'];lo,hi=summaries[label]['bootstrap_mean_95_interval_mHa']
        a.errorbar([i],[mean],yerr=[[mean-lo],[hi-mean]],color='black',fmt='_',capsize=5,ms=17)
    qgain=controls['30000']['error_mHa']-controls['QRE']['error_mHa'];a.scatter([3],[qgain],marker='*',s=160,color='#bd6d35')
    a.axhline(0,color='#999',lw=.8);a.set_xticks(range(4),['Random\nbundles','RAACS\nD64 variant','RAACS\nnative B4','QRE\nideal'])
    a.set_ylabel('Energy improvement over classical 30k pool (mHa)');a.set_title('Same final 20,000 determinants')
    keys=['30000','49154','100000','308934','839313'];xs=[controls[k]['candidate_D'] for k in keys];ys=[controls[k]['error_mHa'] for k in keys]
    b.plot(xs,ys,'o-',color='#2464a4',label='Classical CEN2')
    b.scatter([49154],[controls['QRE']['error_mHa']],marker='*',s=160,color='#bd6d35',label='Classical + ideal QRE')
    for x,y in zip(xs,ys):b.annotate(f'{y:.2f}',(x,y),xytext=(0,7),textcoords='offset points',ha='center',fontsize=9)
    b.set_xscale('log');b.set_xticks([30000,100000,308934,839313],['30k','100k','309k','839k']);b.xaxis.set_minor_formatter(NullFormatter())
    b.set_xlabel('Candidate determinants before final selection');b.set_ylabel('Variational error relative to FCI (mHa)')
    b.set_title('Classical search range changes the comparison');b.legend(frameon=False,fontsize=9)
    fig.suptitle('H12 / STO-3G, 1.8 Angstrom: proposal-source controls')
    fig.text(.03,.025,'RAACS: 20 constructions per mode, 100,000 model shots each. QRE: exact probabilities, correlated reference. Total resources differ.',fontsize=9)
    for ext in ('png','pdf'):fig.savefig(out/f'comparison.{ext}')
    plt.close(fig)
    s=summaries['native-B4'];d=summaries['modified-D64'];random=summaries['native-B4-random']
    text=f'''H12でのRAACS配置提案の追加効果と古典候補数の対照

これは御手洗光祐氏本人の見解ではない。対象はH12/STO-3G、1.8 Åの一構造。

今回完了したこと
RAACS原実装B4と、以前に検証したスピン補完後D64上限の改変版を各20回、新しく構成した。全40試行で総測定予算10万回、HF初期状態、最大8演算子・4回路、構成CPU上限60秒を用いた。実機測定は0であり、全てCPUシミュレーション。
回路構成にHCI基準の係数、CAS参照係数、FCI係数は渡していない。積分とHF配置、実際に標本抽出した配置から更新するCIを使った。
独立した最終測定の配置をスピン補完し、既存の古典候補へ追加した。共通のHCI基準14463配置を保護し、EN/CEN2で最終空間をちょうど20000行列式にした。原法の最終出力そのものではなく、配置提案の追加効果を測る共通後処理である。

古典候補30000への追加効果（CEN2共通、単位mHa）
RAACS原実装B4: 平均改善{s['mean_improvement_mHa']:.6f}、標準偏差{s['std_improvement_mHa']:.6f}、範囲{s['minimum_improvement_mHa']:.6f}〜{s['maximum_improvement_mHa']:.6f}。
平均のブートストラップ95%区間は{s['bootstrap_mean_95_interval_mHa'][0]:.6f}〜{s['bootstrap_mean_95_interval_mHa'][1]:.6f}。同一分子条件内の構成乱数の不確かさであり、分子間の一般性を表す区間ではない。
D64改変版: 平均改善{d['mean_improvement_mHa']:.6f}、標準偏差{d['std_improvement_mHa']:.6f}。
無作為対照: 平均改善{random['mean_improvement_mHa']:.6f}。原実装の各試行で追加された配置群と、各群の行列式数と群数を揃え、基準・古典候補の外から一様に選んだ20条件である。
QREの理想的な候補分布を使うと改善{qgain:.6f}。ただしQREは相関したCAS参照から始まり、こちらはHFからの有限測定である。総費用も一致していないため、この差を演算子選択則だけの優劣と解釈しない。

古典候補の範囲を変えた結果
候補数     FCIからの誤差(mHa)    QRE併用との誤差差(mHa)
'''
    for key in keys:
        r=controls[key];text+=f"{r['candidate_D']:7d}    {r['error_mHa']:12.6f}    {r['error_mHa']-controls['QRE']['error_mHa']:12.6f}\n"
    text+=f'''QRE併用の候補数は49154、誤差{controls['QRE']['error_mHa']:.6f} mHa。
候補数を49154まで増やすだけでは差はほとんど消えない。一方、直接結合する古典候補をスピン補完した308934配置まで広げると、差は{controls['308934']['error_mHa']-controls['QRE']['error_mHa']:.6f} mHaになる。全外部配置839313を使うCEN2でも、QREとの差は{controls['839313']['error_mHa']-controls['QRE']['error_mHa']:.6f} mHa残った。
ここでいう直接結合は保存されたHCI探索の結合要素しきい値10^-12 Haに基づく。全外部配置の列挙はこの24スピン軌道の検算用対照であり、大きな系でも同じ費用で可能だとは主張しない。
候補集合が違うとCEN2の内部の伝播も変わる。全外部配置を使う方が必ず低いエネルギーになるという変分原理はなく、変分原理が保証するのは固定された最終空間内のエネルギーである。

広い古典候補へRAACSを追加した結果
'''
    for mode,r in rich_summary.items():
        text+=f"{mode}: 平均改善{r['mean_improvement_mHa']:.6f} mHa、範囲{r['minimum_mHa']:.6f}〜{r['maximum_mHa']:.6f}。平均の95%区間{r['bootstrap_mean_95_interval_mHa'][0]:.6f}〜{r['bootstrap_mean_95_interval_mHa'][1]:.6f}。改善{r['improved_trials']}件、悪化{r['worsened_trials']}件。候補集合が全く変わらなかった試行{r['identical_pool_trials']}/20、最終採用された固有配置の総数{r['selected_exclusive_total']}。\n"
    text+='''
新規性に対する評価
良い点：少なくともこの一構造では、RAACS原実装の配置提案は無作為な追加と区別できる追加効果を持った。独立した最終測定から得た配置を使っており、探索中に見た最良値の報告だけではない。
限定が必要な点：改善の大きさは古典候補の探索範囲に依存する。古典側を30000候補に制限した差を、そのまま十分に探索した古典法に対する優位性へ拡張できない。
新規性そのもの：残差を用いた回路提案とCIへの追加はQREとの共通部分である。今回の結果だけでは、RAACSのW・占有条件の重み・資源項・共同選択のうち、何が必要だったかは特定できない。数式対応と各項を除く比較、初期状態と資源を揃えた直接比較が引き続き必要。
初期状態の差を揃えるためにRAACSへCAS状態を与える場合は改変版であり、原実装の性能として報告しない。QREの参照状態準備・途中射影の棄却、RAACSの全探索測定を含める必要がある。
QRE原論文とのエネルギー差約0.410 mHaは未解決のままであり、今回も完全再現とは扱わない。RAACSの当時の公開時点の判断も未確定である。

検算と再現性
40試行の全測定記録を予算と照合し、各選択回路を実際のコンパイル済みゲートのQiskit計算と比較した。全ての新しい最終CIで、別のPySCFハミルトニアン作用によるエネルギー・残差・S²を検算した。
拡張した古典候補のCEN2は、6種類の候補集合それぞれ32行について、Slater–Condonの結合配置列挙と独立照合した。古典30000とQRE49154は共通の計算実装でも前回の最終エネルギーと一致した。
最初の40件は空き容量の検査で開始直後に停止した。再実行中にも3件が容量不足で停止した。記録は保持し、既存の完了済み成果物を内容不変のファイルシステム圧縮で保存した後、残りを順次実行した。失敗試行を削除したり、成功した独立構成の件数へ加えたりしていない。失敗試行の測定費用はrecovery-records.jsonに別記した。
60条件の主比較と40条件の広い古典候補への後処理は、同じ40構成を再利用している。100回の独立した回路構成ではない。

未完了の要件
有限測定と初期状態準備を含むQREとの総費用比較、古典実時間を揃えた探索、未使用分子、N2・Fe2S2の独立参照と新しい構成試行、実機の結合制約・雑音の検証は未完了。研究目標全体を完了とはしていない。

比較対象の一次資料
Quantum Residual Exploration for Selected Configuration Interaction, v1:
https://arxiv.org/html/2611.12672v1
ADAPT-QSCI:
https://arxiv.org/abs/2311.01105
RAACS固定版:
https://github.com/Reimangod/raacs-study/tree/82b43d2d85cbd4bc250bfe2e15cd6566ce3c606e
'''
    (out/'findings.txt').write_text(text)
    page='''<!doctype html><html lang="ja"><meta charset="utf-8"><title>H12配置提案の直接比較</title><style>body{max-width:1160px;margin:40px auto;padding:0 24px;font:16px/1.8 system-ui;color:#182533}img{width:100%}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:inherit;background:#f5f7fa;padding:24px}a{color:#24598c}</style><h1>RAACSの追加効果は古典探索の範囲に依存する</h1><p>H₁₂・1.8 Å、40構成試行。最終20,000配置での比較。</p><img src="comparison.png" alt="RAACS配置追加と古典候補数の比較"><p><a href="proposal-results.csv">主比較CSV</a> · <a href="rich-classical-results.csv">広い古典候補への追加CSV</a> · <a href="../audit.json">検算記録</a> · <a href="comparison.pdf">図のPDF</a></p><pre>'''+html.escape(text)+'</pre></html>'
    (out/'report.html').write_text(page)
    print(json.dumps(summary,ensure_ascii=False))


if __name__=='__main__':main()
