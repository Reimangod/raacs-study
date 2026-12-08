"""Produce the Japanese scientific assessment from the audited result files."""
from pathlib import Path
import json
b=Path(__file__).resolve().parents[2]/'outputs/raacs-validation-2026-12-01'
def read(path):return json.loads((b/path).read_text())
def main():
    bank=b/'bank-d128-v1/analysis.json';h12=b/'h12-paired-cpu-v1/analysis.json'
    lines=['# RAACSの新規性と追加実験による評価','',
      '**RAACSの研究上の貢献は、どの励起演算子を次に加え、どの回路を組み合わせるかを決める具体的な手順にある。** QREの初稿より前にこの手順を公開していたことは確認できた。小さいCI空間でも既存法や古典計算より高精度になる、あるいは量子回路を用いること自体に利点があるという一般的な結論は、現在の比較では支持されない。','',
      'この評価は公開実装、原論文および数値実験に基づく。御手洗光祐氏本人の見解とは別のものである。CIは配置間相互作用を表す。[日本語の用例](https://www.jstage.jst.go.jp/article/molsci/18/1/18_A0133/_pdf)','',
      '## 既存研究と何が違うか','',
      '| 研究 | 論文または実装で選ぶもの | RAACSの新規性についての判断 |','|---|---|---|',
      '| [Kanno・御手洗らのQSCI](https://arxiv.org/abs/2302.11320) | 量子測定で得た配置から古典対角化の空間を選ぶ | 測定と部分空間対角化の組合せは既出。 |',
      '| [ADAPT-QSCI](https://arxiv.org/html/2311.01105v2) | 現在のCI状態のエネルギー勾配から次の演算子を選ぶ | 回路を逐次構成する点は共通。RAACSは、CI残差から演算子に配分した重み、親回路の占有条件、追加するCNOTを順位に使う。 |',
      '| [KemmokuらのGQE-QSCI](https://arxiv.org/html/2604.09756v1) | CIエネルギーで回路生成モデルを学習し、複数回路のCI波動関数を一般化固有値問題で合成する（II.3節） | CIエネルギーに基づく回路設計、複数回路の情報を統合して重複を減らす発想も先行する。RAACSは候補の測定記録を合わせた後のCIエネルギーで、次に残す回路を選ぶ。 |',
      '| [FujimotoらのHF配置分離法](https://arxiv.org/html/2610.03114v1) | Hartree–Fock配置を先に部分空間に含め、2次の一般化固有値問題から演算子選択の勾配を求める | 回路の構成と、最後に解く固有値問題を対応させる研究も先行する。RAACSの外部残差を使う順位付けとは異なる。 |',
      '| [Weavingら](https://arxiv.org/html/2509.02525v3) | 軌道別占有確率と行列要素を使い、CIに追加する配置を選ぶ | 占有情報の利用には先例がある。RAACSは占有条件が同時に成立する確率を回路の励起演算子選択に使う。 |',
      '| [DF-SQD](https://arxiv.org/html/2609.01264v1) | 複数回路の測定を統合し、重要度をスピン別の占有列に集計する | 複数回路の利用だけなら既出。RAACSでは、候補を追加した後のCIエネルギーを比較して回路群を逐次選ぶ。 |',
      '| [QRE](https://arxiv.org/html/2611.12672v1) | 外部配置の残差による重要度を、到達振幅で重み付けして励起演算子を選ぶ | 残差を使う点は共通。複数配置からの寄与の配分は異なる。公開記録上、RAACSの該当実装がQREのarXiv初稿に先行する。 |','',
      '2026年10月31日13時05分19秒（UTC）の公開PushEventと当時のコードを照合した。QREの初稿投稿は11月9日。この時系列は、発想の起源や全研究に対する先取性を確定するものではない。van Rossumらの非直交配置の統合、Okunoの外部残差からの測定基底選択も比較した。[公開記録・コード・論文の照合](public-priority-v2/公開記録と新規性.md)','',
      '## 指定された8項目','',
      '| 項目 | 現在の結果 |','|---|---|',
      '| 1　参照値とスピン | N₂の10電子16軌道・2構造の完全CIを再計算した。鉄硫黄クラスターでは公開SQDの2種の軌道基底と分子積分を照合し、公開DMRG値を参照に使った。[参照値と検算](large-reference-v1/参照値と古典対照.md) |',
      '| 2　CI空間の整合 | 320構成で順位付け・候補評価の上限を独立に変更した。H₆のWγ/Cでは順位付けに使う上限を64から128に変えると平均29.12 mHa悪化。同じ乱数を使う20組の再計算でも平均28.79 mHa悪化した。[段階別の解析](ci-factorial-v1/結果.md) |']
    if bank.exists():
        c=read('bank-d128-v1/analysis.json')['primary_joint_minus_independent']
        parts=['{}の{}本で{:+.2f}'.format('H₆' if r['case'].startswith('H') else 'BeH₂',r['K'],r['mean_difference_mHa']) for r in c]
        lines.append('| 3　1・2・4回路 | 160新規構成と40再利用構成で総候補評価64回・総測定10万回を揃えた。共同選択から独立構成を引いた平均差（mHa）は、'+'、'.join(parts)+'。[回路数の比較](bank-d128-v1/回路数の比較.md) |')
    else:
        lines.append('| 3　1・2・4回路 | D64で完了。D128で当初の独立構成80試行に候補評価数の超過を検出。該当試行を除外し、各回路に割り当てる評価回数を修正して再計算中。[D64の結果](bank-budget/analysis/findings.txt) |')
    lines+=['| 4　演算子の選択 | H₆で同時確率は軌道別確率の積より32.25 mHa良好だった。一方、占有確率で重み付けせず残差だけで選ぶWは、Wγ/Cより76.36 mHa良好。対照により結論が異なる。[同時確率の比較](marginal-rollout-v1/最終エネルギー.md) ／ [全560構成](score-search-v2/analysis/interpretation-ja.md) |',
      '| 5　古典対照 | H₆とN₂の6電子6軌道では、測定を使わず、外部残差を使って8～56個の候補空間を対角化した古典法が8条件すべてでRAACSの平均誤差を下回った。古典時間は一致させていない。大系では同じ8軌道CASCIによる配置選択に対し、伸長N₂は古典法が15/15、鉄硫黄クラスターはRAACSが15/15で低い。[小さい系](paper-inputs-classical-spin-groups-v1/古典計算との直接比較.md) ／ [大きい系](large-depth-v1/回路長と古典対照.md) |',
      '| 6　ADAPT-QSCIとの比較 | 原論文入力の2系で40構成。総CNOT200万回以内、32行列式・一重項次元16ではH₆でADAPTが33.40 mHa低い。128行列式・一重項次元64ではRAACSが11.51 mHa低い。N₂では64行列式以上でRAACSが低い。共通条件に合わせた両手法の比較である。[直接比較と区間](paper-inputs-common-resources-v1/共通資源での比較.md) |',
      '| 7　測定回数と回路の制限 | 大系2種・各5回路群で1,200回の条件付き再測定。10万回から100万回に増やしても全試行が理想頻度の結果と一致した。回路が与え得る全占有列を使ってもN₂で168～184 mHa、鉄硫黄クラスターで341～368 mHa残った。[測定数の比較](large-readout-replicates-v1/測定数と残る誤差.md) |',
      '| 8　結合制約と雑音 | H₆の固定候補2本では、全結合・線形結合、CNOT後の脱分極3強度の全6条件で、CNOTが少ない候補の平均エネルギーが高かった。この比較は実機校正や雑音下での探索全体を含まない。[雑音モデルと検算](fixed-gate-noise-v1/findings.md) |','',
      '## 論文で扱うべき範囲','',
      '精度の主張には分子、軌道、回路の長さ、最終行列式数、一重項次元を併記する。特に、行列式数の上限を等しくしても、実際に対角化した次元に差があると、手法間の順位まで変わる。量子回路による改善を論じるには、同じ条件で構成した古典対照との差が必要である。']
    lines+=['','現行のHartree–Fock配置から始める回路では、励起回転1個につき、各行列式から非零振幅を持つ行列式は最大2個しか生じない。回転数L、回路数Kなら、測定直前の波動関数で非零となる行列式は全回路を合わせても最大 K × 2ᴸ 個である。L ≤ 8、K ≤ 4 の上限は1,024個で、量子ビット数には依存しない。この条件では各回路の分布を古典計算で直接求められる。スピン補完や占有列の直積で後から加えた行列式は、この数には含めない。[非零成分の検算](sparse-support-audit/results.json)']
    control=b/'published-controls-audit-v1/比較表の再現と一重項の再計算.md'
    if control.exists():
        lines+=['','添付資料の表26～33を公開記録から再現した。表32・33の各回の1,024行列式を固定し、スピンを厳密に一重項にすると、N₂（1.2 Å）ではRAACSが最良の対照LUCJ 2層より14.07 mHa低く、ナフタレンではSqDRIFT20より15.24 mHa高かった。いずれも3反復平均である。[元の表と一重項での再計算](published-controls-audit-v1/比較表の再現と一重項の再計算.md)']
    for name,title in [('同じ一重項次元での比較.md','一重項次元を固定した対照実験'),('複数回路のCI波動関数の比較.md','同じ測定記録によるKemmokuらの波動関数合成との比較'),('古典計算と同じ一重項次元での比較.md','同じ一重項次元でHartree–Fock配置から直接選んだ古典対照との比較')]:
        if (control.parent/name).exists(): lines+=['',f'[{title}](published-controls-audit-v1/{name})']
    if (control.parent/'classical-sources.json').exists():
        lines+=['','N₂（1.2 Å）について、同じ1,024行列式・一重項次元120での平均誤差はRAACS 109.583 mHa、LUCJ 1層135.581 mHaだった。Hartree–Fock配置との結合の絶対値だけで占有列を選んだ古典対照は89.631 mHaだった。一重項次元32ではRAACSの平均が古典2手法のどちらよりも低かった。']
    if (control.parent/'kemmoku-matched-spin.json').exists():
        lines+=['','Kemmokuらの式15～20を同じRAACS回路の測定記録に適用した。BeH₂（2.5 Å、上限2回路・16行列式）では、CI係数を使った選択が頻度順より一重項次元9でも平均80.815 mHa低かった。H₆（2.2 Å、上限4回路・16行列式）の差は一重項次元をそろえる前の129.412 mHaから3.155 mHaに縮まった。先行研究の古典的な処理だけで変わる精度を、回路構築法の改善と区別する必要がある。']
    if h12.exists():
        a=read('h12-paired-cpu-v1/analysis.json');r=next(x for x in a['effects'] if x['CPU_budget']==100)
        lines+=['','H₁₂の事前指定した100 CPU秒で、RAACS併用から古典探索を引いた平均エネルギー差は{:+.3f} mHa、対応のある95%区間は{:+.3f}～{:+.3f} mHaだった。[時間を揃えた比較](h12-paired-cpu-v1/analysis.json)'.format(r['mean_difference_mHa'],*r['bootstrap95_mHa'])]
    else:
        lines+=['','H₁₂の2万行列式について、同じCPU時間で古典探索とRAACS併用を比較する正式20組の結論は未確定である。予備1組を独立な20組の結果に含めない。[計時条件](h12-paired-cpu-v1/protocol.json)']
    (b/'追加実験と新規性.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
