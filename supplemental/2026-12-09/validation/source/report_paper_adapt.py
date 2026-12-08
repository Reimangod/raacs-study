"""Human-readable reproduction report, with all trials and explicit limits."""
import csv,html,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from qualification import OUTPUT

BASE=OUTPUT/'adapt-paper-reproduction';ANA=BASE/'analysis'
NAMES={'H4_R1.0':'H4 1.0 A','H6_R1.0':'H6 1.0 A',**{f'N2_R{x:.1f}_symmetry':f'N2 {x:.1f} A' for x in (1.1,1.3,1.5,1.7,2.)}}

def main():
    summary=json.loads((ANA/'summary.json').read_text());stops=json.loads((BASE/'stop-diagnostic/analysis/summary.json').read_text())
    audit=json.loads((ANA/'audit.json').read_text());saudit=json.loads((BASE/'stop-diagnostic/analysis/audit.json').read_text())
    orbital=json.loads((BASE/'inputs/orbital-rotation-diagnostic.json').read_text());history=json.loads((ANA/'plot-data.json').read_text())
    assert audit['status']==saudit['status']==orbital['status']=='PASSED'
    rows=list(csv.DictReader((ANA/'trials.csv').open()));srows=list(csv.DictReader((BASE/'stop-diagnostic/analysis/trials.csv').open()))
    spinrows=list(csv.DictReader((BASE/'stop-diagnostic/analysis/spin-diagnostic.csv').open()))
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':160})
    fig,axes=plt.subplots(1,3,figsize=(15,4.8),layout='constrained')
    for ax,case in zip(axes[:2],('H4_R1.0','H6_R1.0')):
        first=True
        for key,item in history.items():
            if not key.startswith(case+'/'):continue
            rr=item['history'];ref=item['reference_Ha'];x=[r['paper_CNOT'] for r in rr]
            y=[1000*(r['CI']['energy_Ha']-ref) for r in rr];z=[1000*(r['input_energy_Ha']-ref) for r in rr]
            ax.plot(x,z,color='#9ca3af',alpha=.5,lw=.8,label='Input-state energy' if first else None)
            ax.plot(x,y,color='#2768ab',alpha=.45,lw=1,label='QSCI energy' if first else None)
            ax.scatter(x[-1],y[-1],color='#b54039',s=23,zorder=5,label='Paper stopping rule' if first else None);first=False
        ax.axhline(1,color='#444',ls=':',lw=1);ax.set_yscale('log');ax.set_title(NAMES[case]);ax.set_xlabel('Standard-decomposition CNOT count');ax.set_ylabel('Energy error (mHa)');ax.legend(fontsize=8)
    ax=axes[2]
    for R in (1.1,1.3,1.5,1.7,2.):
        case=f'N2_R{R:.1f}_symmetry';rr=[r for r in rows if r['case']==case];y=np.array([float(r['error_mHa']) for r in rr])
        ax.scatter(R+np.linspace(-.022,.022,len(y)),y,s=25,color='#2768ab',alpha=.7)
        ax.plot([R-.035,R+.035],[y.mean(),y.mean()],color='#b54039',lw=2)
    ax.axhline(1,color='#444',ls=':',lw=1);ax.set_yscale('log');ax.set_title('N2: all 50 trials');ax.set_xlabel('Bond length (Angstrom)');ax.set_ylabel('Stopped QSCI error (mHa)')
    ax.text(.02,.02,'Blue: individual trials | Red: mean',transform=ax.transAxes,fontsize=8)
    fig.suptitle('ADAPT-QSCI paper settings: independent noiseless simulation (10 trials per case)',fontsize=13)
    for ext in ('png','pdf'):fig.savefig(ANA/f'paper-reproduction.{ext}')
    plt.close(fig)
    cases=list(NAMES);fig,axes=plt.subplots(1,2,figsize=(15,5.8),layout='constrained')
    for i,case in enumerate(cases):
        rr=[r for r in spinrows if r['case']==case];jitter=np.linspace(-.09,.09,len(rr))
        axes[0].scatter(i-.16+jitter,[float(r['raw_error_mHa']) for r in rr],s=20,alpha=.7,color='#2768ab',label='Original observed-space CI' if i==0 else None)
        axes[0].scatter(i+.16+jitter,[float(r['strict_singlet_error_mHa']) for r in rr],s=20,alpha=.7,color='#b54039',marker='^',label='Strict singlet, same support' if i==0 else None)
        ss=[r for r in srows if r['case']==case];delta=np.array([float(r['continued_minus_fixed_mHa']) for r in ss])
        axes[1].scatter(i+jitter,delta,s=28,color='#2768ab',alpha=.75)
        axes[1].plot([i-.18,i+.18],[delta.mean(),delta.mean()],lw=2,color='#b54039')
    for ax in axes:ax.set_xticks(range(len(cases)),[NAMES[c] for c in cases],rotation=40,ha='right')
    axes[0].set_yscale('log');axes[0].set_ylabel('Energy error (mHa)');axes[0].set_title('Effect of enforcing S = 0');axes[0].legend(fontsize=8)
    axes[1].axhline(0,color='#444',lw=1);axes[1].set_ylabel('Continued minus frozen-control energy (mHa)');axes[1].set_title('Exactly 10 additional updates; all 70 trajectories')
    axes[1].text(.02,.03,'Negative: continuation improves energy\nBlue: paired trials | Red: mean',transform=axes[1].transAxes,fontsize=9)
    fig.suptitle('Diagnostics only: changed spin constraint or additional compute; not original paper outputs',fontsize=12)
    for ext in ('png','pdf'):fig.savefig(ANA/f'paper-diagnostics.{ext}')
    plt.close(fig)
    table='\n'.join(f"{NAMES[r['case']]:12s} {r['error_mHa']['mean']:9.3f} ± {r['error_mHa']['sd']:8.3f}  {r['error_mHa']['max']:9.3f}  {r['shots']['mean']:12.0f}  {r['CNOT']['mean']:8.1f}  {r['below_1mHa']}/10" for r in summary)
    stop_table='\n'.join(f"{NAMES[r['case']]:12s} {r['original_error_mHa']['mean']:9.3f} {r['fixed_error_mHa']['mean']:9.3f} {r['continued_error_mHa']['mean']:9.3f}  {r['continuation_improves_over_fixed']:2d}/10  {r['continuation_worsens_over_fixed']:2d}/10" for r in stops)
    spin_table='\n'.join(f"{NAMES[r['case']]:12s} {r['original_error_mHa']['mean']:9.3f} {r['strict_singlet_mean_error_mHa']:9.3f} {r['spin_completion_exceeds_cap_trials']:2d}/10" for r in stops)
    text=f'''ADAPT-QSCI原論文設定の独立実行とRAACS比較への含意
2026年12月1日。御手洗光祐氏本人の見解ではない。

実施範囲
H4・H6の1.0 ÅとN2の1.1/1.3/1.5/1.7/2.0 Å、各10試行、計70構成試行を完了した。予備3試行は集計に含めない。原論文の雑音なしADAPT-QSCIの条件であり、ADAPT-VQEや雑音を含む図の再現ではない。
原論文: https://arxiv.org/html/2311.01105v2 §3、§4.1–4.2、S1–S3。
原論文のR、反復ごとの測定回数、演算子集合、解析的な角度更新、連続する二つのCIエネルギーの差が1e-5 Ha未満という停止条件を用いた。Rは原論文がFCIから設定した値であり、再現実験だけに使用する。アルゴリズムはFCI係数を読まない。
全試行が原論文のエネルギー変化条件で終了し、256反復・600 CPU秒の安全上限には達しなかった。全てローカルCPU上のシミュレーションであり、A100使用・実機測定はともに0。70試行の実行時間は約41秒だが、環境起動、検算、入力作成を含む研究全体の費用ではない。

原論文設定で得た結果
単位はmHa。平均±標準偏差、最大誤差、平均総測定モデル回数、最終回路の平均CNOT数、1 mHa未満の試行数。
系             平均誤差 ± 標準偏差    最大誤差      平均測定回数       CNOT  <1mHa
{table}

H4の平均測定回数は128万回で原論文の126万回に近く、H6は2億3550万回で原論文の2億2500万回に近い。ただし測定回数の近さは再現の完全な証明ではない。H6では10試行中3試行が1 mHaを超え、最大8.244 mHaだった。N2の1.7 Åでは最大18.144 mHaとなった。
原著者の乱数・同順位の扱い・軌道ファイル・数値生データは本検証では取得していない。原図との厳密な数値一致を確認したとは扱わず、「原論文設定に基づく独立実行と実装の検証」と表記する。
原論文の主要結果に対応する値は停止時の探索CIエネルギーである。追加の独立した最終測定もNs回ずつ実施し、値と費用は別に保存した。報告値を良い方へ差し替えていない。

停止条件の診断
70試行全てについて、停止時の回路から同じ演算子選択と角度更新をあと10回実施した。毎回Ns回を測定し、停止判定は適用しない。対照では回路を固定して同じNs回の測定を10回行う。主要な診断値は10回目同士の差であり、途中の最良値ではない。各群の追加測定数はH4で100万回、H6・N2で5000万回。CNOT総適用回数は同じではなく、別に計上する。
これは結果を見た後に設計した探索的診断であり、新しい独立構成70試行でも原論文アルゴリズムの出力でもない。700回の追加更新、700件の固定回路再測定として記録する。
系               原停止    固定再測定    10回更新    改善数  悪化数
{stop_table}
H6では固定再測定より9/10試行で改善した。一方H4では6/10試行が悪化した。N2の1.7 Åは平均では改善するが、個別には悪化した試行が6件ある。平均値だけから一般的な改善を結論しない。
停止時にCIエネルギーがほとんど変わらなくても、最良演算子の勾配はゼロではなかった。さらに回路を成長させると改善する例と悪化する例が両方ある。現在のCI状態について最適な回転を、異なる量子入力状態へ適用する手順であり、次の測定CIエネルギーの単調減少を保証しない。RAACSとの公平比較では、原法の停止結果に加え、総測定回数を固定した費用対精度も示す必要がある。

スピンの診断
原論文設定は電子数とSzによる選別であり、厳密な一重項制約とは異なる。保存された同じ観測配置の中だけでS=0を課した場合を計算した。配置を追加せず、全70試行で一重項部分空間が存在することを確認した。
系              原出力平均  同じ配置のS0平均  スピン補完が原D上限を超える件数
{spin_table}
N2 2.0 Åでは平均誤差2.095 mHaが同じ配置内の一重項で13.814 mHaとなる。原出力のS²は最大約1.704である。原法の低いエネルギーをそのまま厳密な一重項RAACSと比較すると、異なる条件の比較になる。一方、一重項に制約した結果を原ADAPT-QSCIの性能と呼ぶこともできない。
スピン補完後に上限を超える場合、その追加配置を無料で与えない。原法と、共通のスピン補完・CI上限を課した改変版を分けるという従来の比較方針を維持する。

軌道による違い
N2の対称性指定なしと指定ありのRHF軌道では、同じ活性空間と積分が軌道回転で対応することを独立に検算した。FCIエネルギーは一致するが、行列式で打ち切った空間の精度は一致しない。
2.0 ÅでFCI確率重みの累積が1-1e-4を超える配置数は94から52へ変わる。FCI重み上位52配置での誤差は14.127 mHaから0.02289 mHaへ変わる。この数値は参照状態を使った入力診断であり、配置選択アルゴリズムの成績ではない。再現用には対称性指定ありの軌道を採用し、元の入力も保存した。これが原著者と完全に同じ軌道であるとは断定しない。
従って、基底関数名と活性空間の大きさだけで比較条件が一致したと判断せず、軌道係数または同一の積分を共有する必要がある。軌道混合を厳密に縮退軌道だけと断言せず、非縮退軌道間の微小な混合量も診断記録に残した。

検算
70試行・1611段階について、測定乱数の再現、選択配置、独立した積分実装によるCIエネルギー、S²、全演算子勾配、角度の最小値、停止条件、測定回数、CNOT費用を確認した。勾配は1,513,502個照合した。独立CIエネルギーの最大差は約9.95e-14 Ha。
追加10回の診断も全700更新、646,400勾配と1400回の測定を検算した。独立CIエネルギーの最大差は約1.42e-13 Ha。Qiskitの独立した回路展開との一致も元の全70回路で確認済み。

新規性への結論
この再現実験は、ADAPT-QSCI対照の数学的実装と費用計上を補強する。RAACSの優位性を示す実験ではない。既存法より有効かを評価するには、同じ軌道・スピン・最終CI次元・総測定予算での比較を続ける必要がある。特に停止条件や軌道の違いをRAACSの選択式の効果と混同しない。
残る主要項目はQRE全体との直接比較、古典計算予算を揃えた新しい回路提案の追加効果、未使用条件、大きな系での検証である。研究目標全体は未完了。

データ
protocol.json / terminal.json / implementation-qualification.json
analysis/audit.json / summary.json / trials.csv
stop-diagnostic/protocol.json / analysis/audit.json / analysis/trials.csv / analysis/spin-diagnostic.csv
inputs/orbital-rotation-diagnostic.json
'''
    (ANA/'findings.txt').write_text(text)
    page='''<!doctype html><html lang="ja"><meta charset="utf-8"><title>ADAPT-QSCI 再現検証</title>
<style>body{max-width:1120px;margin:40px auto;padding:0 24px;color:#172333;font:16px/1.8 system-ui}h1{line-height:1.4}img{width:100%;height:auto}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:inherit;background:#f6f8fa;padding:24px;border-radius:10px}a{color:#215b9b}</style>
<h1>ADAPT-QSCI 原論文設定の検証</h1><p>70構成試行／全試行の停止後10回更新／軌道・スピンの診断。全てCPUシミュレーション。</p>
<img src="paper-reproduction.png" alt="原論文設定での70試行"><img src="paper-diagnostics.png" alt="一重項制約と停止後の追加更新の影響">
<p><a href="trials.csv">70試行のCSV</a> · <a href="audit.json">検算</a> · <a href="../stop-diagnostic/analysis/trials.csv">追加更新のCSV</a> · <a href="paper-reproduction.pdf">図のPDF</a></p><pre>'''+html.escape(text)+'</pre></html>'
    (ANA/'report.html').write_text(page);print(ANA/'report.html')

if __name__=='__main__':main()
