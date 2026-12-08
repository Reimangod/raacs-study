"""Report one original-size QRE workflow, distinguishing agreement and mismatch."""
import csv,html,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from qualification import OUTPUT
from qre_inputs import BASE

def main():
    case='H12_R1.8';out=BASE/'analysis';out.mkdir(exist_ok=True)
    audit=json.loads((BASE/'audit'/case/'result.json').read_text());assert audit['status']=='PASSED_IMPLEMENTATION_AUDIT'
    b=json.loads((BASE/'baseline'/case/'result.json').read_text());t=json.loads((BASE/'tabulated-transport'/case/'result.json').read_text())
    ranking=json.loads((BASE/'generator-ranking'/case/'result.json').read_text());rows=audit['rows'];ref=audit['reference']['energy_Ha']
    baseline_error=1000*(b['energy_Ha']-ref);comparison=audit['published_comparison']
    names=['Baseline\nD=14,463','HCI\nD=20,000','HCI + EN\nD=20,000','HCI + CEN2\nD=20,000','HCI + QRE\nEN, D=20,000','HCI + QRE\nCEN2, D=20,000']
    values=[baseline_error]+[r['error_mHa'] for r in rows]
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':160})
    fig,ax=plt.subplots(figsize=(11,6));bars=ax.bar(np.arange(6),values,color=['#8a929d','#697d95','#2768ab','#2768ab','#bd6d35','#bd6d35'])
    for bar,value in zip(bars,values):ax.text(bar.get_x()+bar.get_width()/2,value+1.5,f'{value:.3f}',ha='center',fontsize=10)
    ax.set_xticks(range(6),names);ax.set_ylabel('Variational error relative to FCI (mHa)');ax.set_ylim(0,140)
    ax.set_title('H12 / STO-3G, 1.8 Angstrom: independently implemented QRE workflow')
    fig.text(.02,.015,'Exact proposal probabilities; singlet CI. Original paper energy values are not substituted.',fontsize=9)
    fig.subplots_adjust(left=.075,right=.99,top=.92,bottom=.19)
    for ext in ('png','pdf'):fig.savefig(out/f'qre-energy-comparison.{ext}')
    plt.close(fig)
    with (out/'results.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    ranklines='\n'.join(f"{x['published_order']:2d}  {x['source']} -> {x['target']}  {x['our_score_Ha']*1e6:12.6f}  {x['published_score_Ha']*1e6:9.3f}" for x in ranking['comparison_to_table'])
    table='\n'.join(f"{r['branch']:10s} {r['rule']:5s} {r['D']:6d} {r['singlet_dimension']:6d} {r['error_mHa']:10.3f} {r['selected_QRE_exclusive']:5d} {r['selected_QRE_exclusive_zero_direct_residual']:5d}" for r in rows)
    text=f'''QREの原論文規模での独立実装とRAACS評価への含意
2026年12月1日。御手洗光祐氏本人の見解ではない。

H12/STO-3G、原子間距離1.8 Å、24スピン軌道について、QREの縮小活性空間の参照状態、HCI基準、演算子の順位付け、10個の回転と途中の射影、配置候補の構成、EN/CEN2による採用、最終一重項CIまでを実行した。これまでの「同じQE集合上のQRE型重要度」だけの比較より広い範囲を検証した。
対象は原論文の理想的な状態ベクトル計算の一構造である。実機の参照状態準備回路や雑音を再現したものではなく、RAACSとの直接比較もまだ行っていない。
一次資料: https://arxiv.org/html/2611.12672v1 本文式(1)–(4)、補足資料S1.A–S1.F、表S1–S2。

原論文と一致した部分
・縮小CAS(8,8)の確率重み99%以上を保持し、スピン補完した参照は798配置になった。
・HCIのしきい値0.0023 Haで798→11637→14101→14463配置へ拡張した。最終基準の14463配置は原論文と一致する。
・1495個の適格な生成子から重要度を再計算し、上位10個の種類と順序が原論文の表S1と一致した。10個の重要度は、表の丸め幅0.5×10^-9 Ha以内で一致した。
・5個目の回転後の射影受理確率は{t['projection_acceptance']:.9f}で、表S2の0.34と丸め精度内で一致した。
・最終CEN2選択では、古典候補に含まれず、基準状態からの直接残差がゼロの配置を360個採用した。原論文の報告値と一致した。ただし、この個数だけからその配置群のエネルギー寄与を分離したとはいえない。

上位10生成子の重要度（単位10^-6 Ha）
順位  空間軌道の励起              独立計算       論文
{ranklines}

最終エネルギー
全て物理ハミルトニアンの変分エネルギーであり、摂動補正は加えていない。固定した基準14463配置を保護し、最終空間は全条件でちょうど20000配置、一重項に制限した。行列式数が同じでも一重項部分空間の次元は選択内容によって異なるため、併記する。
FCI参照値は{ref:.12f} Ha、計算した固有方程式の残差は{audit['reference']['residual']:.3g} Ha。FCIは評価専用の別ディレクトリに保存し、QREの選択処理には読み込ませていない。
基準HCIの誤差は{baseline_error:.3f} mHa。
候補源     採用則    D    一重項次元  誤差(mHa)  QRE固有  うち直接残差0
{table}
同じCEN2採用則で古典候補にQRE候補を加えると、誤差は93.343から53.243 mHaへ下がった。改善は40.100 mHaである。ENだけでも93.372から63.412 mHaへ下がるため、今回の改善の全てをCEN2の効果に帰すことはできない。
一方、QRE候補を使った条件でENからCEN2へ変更すると、誤差はさらに約10.169 mHa下がった。配置の提案と採用基準を分けて比較する必要がある。

一致していない部分と、その扱い
原論文のCEN2誤差は古典のみ93.45 mHa、QREを加えた場合52.95 mHaで、改善40.51 mHaと報告されている。本計算の改善は40.099924 mHaで、差は−0.410076 mHaだった。原論文の完全な数値再現と表記しない。
HCI重要度のみで最終配置を選ぶ条件にも差がある。基準からの改善は原論文の16.46 mHaに対して、本計算では18.842 mHaである。したがって、未解決の相違をQREを含む条件だけの問題として扱わない。
最初に順位順の単純な貪欲選択を実装すると、HCI採用則の最終空間が19997配置になり、寸法確認で停止した。この試行の記録はselection/H12_R1.8に保存した。
次の実装では、重要度順を維持しつつ「このまとまりを採用した後、残りのまとまりで必要数をちょうど満たせるか」を調べて採否を決めた。スピンのまとまりは分割しない。この詳細は原論文から一意には確定できないため、selection-v2のprotocol.jsonに明記した。これは重要度の総和を最大化する最適化ではない。
この選択処理を、小さい100例について全組合せの列挙と照合した。原著者と同じ処理を再現したとする根拠にはならない。原著者の配置リスト、同順位の扱い、厳密な配置数の調整方法が取得できておらず、残るエネルギー差の原因は確定していない。数値が合うように選択則を調整していない。

独立検算
局所の生成子をOpenFermionと比較し、フェルミオンの符号、反エルミート性、逆向きの励起、S²との可換性、時間発展を確認した。同じ空間軌道番号を含む対励起では、式S1のスピン成分の和から生じる係数2を保持し、生成子を単位ノルムへ再規格化していない。
大きな系の最終検算では、選択空間のSlater–Condon行列とは別に、PySCFの全853776配置上のハミルトニアン作用を使った。基準残差、EN/CEN2重要度、最終5条件のエネルギーと一重項を照合した。最終エネルギー差の最大値は約7.11×10^-15 Ha、CEN2重要度の最大差は約2.28×10^-18 Haだった。
参照CAS計算は最初のエネルギー収束だけでは残差検査に通らず、収束条件と線形従属のしきい値を調整して残差8.62×10^-10 Haを確認した。初回の検査記録も保存した。

費用と適用範囲
全てローカルCPUによる計算であり、A100と実機測定の使用は0。論文の状態ベクトル比較と同じく、参照状態を係数から直接初期化し、正確な確率から候補を選んだ。この結果に測定回数の優位や実機ゲート数の優位を割り当てない。
今回の条件では、基準HCI構成に約21秒、10生成子の状態計算と射影に約1.6秒、候補構成・5条件の対角化に約82秒を要した。これらは実装・環境に依存する内訳であり、最適化された古典法との実行時間比較ではない。量子提案分布をCPUで計算できたことと、量子実機が必要な規模での有効性は別である。
有限測定の比較では、受理された測定だけを数えてはいけない。この回路の理想的な受理率は約0.339であり、棄却された準備を含む試行数と、参照状態準備の費用を計上する必要がある。

RAACSの新規性に対する判断
残差に基づいて励起演算子を選び、得られた配置を古典CIへ追加する構成は、比較対象のQREで具体的に成立している。本計算では、固定した最終行列式数で追加効果を確認できた。したがってRAACSを評価する際に、この構成だけを独自の原理として説明することはできない。
RAACSとの相違は、測定から更新するCI状態、EN重要度を励起経路に配分するW、占有条件の重みと資源項、候補回路を共同で選ぶ手順にある。QREは固定したHCI基準と縮小CAS参照を区別し、到達振幅で演算子を順位付けする。この相違が有用かは、同じ積分、初期の古典CI、最終配置数、測定と古典計算予算で直接検証しなければならない。
今回のQRE結果をRAACSの保存済み小系の数値と並べて優劣を判断しない。QREの原論文の比較も最終配置数を揃えており、総計算費用を揃えた比較ではない。RAACSとの費用を揃えた比較は次の実験である。
QRE v1は2026年11月9日。RAACSのコミット日時・リリース日時と当時の公開時点は区別する。既存の公開履歴監査では、RAACSがその前に公開されていたかは未確定であり、先取性の結論は更新しない。

残る作業
RAACSとの直接比較、有限測定における棄却と初期準備の費用計上、古典探索の時間を揃えた対照、他の構造と分子での確認が必要である。原論文の7構造の全数値再現、実機の進化的参照状態準備、雑音実験は今回の完了範囲ではない。研究目標全体は未完了。

主な記録
inputs/H12_R1.8/qualification.json
baseline/H12_R1.8/result.json
generator-ranking/H12_R1.8/result.json
tabulated-transport/H12_R1.8/result.json
selection-v2/H12_R1.8/protocol.json / result.json
audit/H12_R1.8/result.json
packing-qualification.json / math-qualification.json / sparse-ci-qualification.json
'''
    (out/'findings.txt').write_text(text)
    page='''<!doctype html><html lang="ja"><meta charset="utf-8"><title>QRE独立実装の検証</title><style>body{max-width:1100px;margin:40px auto;padding:0 24px;font:16px/1.8 system-ui;color:#182533}img{width:100%}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:inherit;background:#f5f7fa;padding:24px}a{color:#24598c}</style><h1>QREの原論文規模での検証</h1><p>H₁₂・1.8 Å、最終20,000配置。原論文との一致点と未解決の数値差を分けて記録。</p><img src="qre-energy-comparison.png" alt="QRE候補とEN/CEN2の比較"><p><a href="results.csv">全5条件のCSV</a> · <a href="../audit/H12_R1.8/result.json">独立検算</a> · <a href="qre-energy-comparison.pdf">図のPDF</a></p><pre>'''+html.escape(text)+'</pre></html>'
    (out/'report.html').write_text(page);print(out/'report.html')

if __name__=='__main__':main()
