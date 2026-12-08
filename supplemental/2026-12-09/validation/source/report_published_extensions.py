"""Summarize fixed-spin-dimension and Kemmoku local-refinement experiments."""
from audit_published_comparisons import OUT,CASES
import json,statistics
from collections import defaultdict
from pathlib import Path

def fixed():
    groups=defaultdict(list)
    raw=json.loads((OUT/'fixed-spin-dimensions.json').read_text())['rows']
    cat=json.loads((OUT/'audit.json').read_text())['rows']
    ref={r['case']:statistics.mean(r['final_energy_Ha'])-r['error_mHa']/1000 for r in cat if r['method']=='B4' and r['case'] in CASES[-2:]}
    for r in raw:groups[(r['case'],r['rule'],r['dim'],r['method'])].append(1000*(r['energy_Ha']-ref[r['case']]))
    assert all(len(e)==3 for e in groups.values())
    lines=['# 行列式数と一重項の次元をそろえた場合の比較','',
       '表32・33で1,024行列式が得られた全36試行を使った。同じ1,024行列式でも、厳密な一重項の基底数は選ばれた配置に依存する。各分子について全試行で同じ基底数を使い、元の順位が保たれるかを調べた。','',
       '各スピン軌道の占有から、空間軌道ごとの電子数が同一の配置をまとめ、その中の一重項について物理ハミルトニアンを対角化した。Hartree–Fock配置を含め、残りは各組の固有値が低いものから採用した（規則A）。規則BではHartree–Fock配置からの励起次数を先に用い、同じ次数の中で固有値を使った。いずれも最後に採用した基底全体で対角化した。元の論文の計算条件を変更した感度分析である。原子核配置、分子積分、元の測定列は固定した。','',
       '| 系 | 選択規則 | 一重項次元 | RAACS平均誤差（mHa） | 最良の対照と平均誤差（mHa） | RAACS − 最良の対照（mHa） |',
       '|---|---|---:|---:|---|---:|']
    summary=[]
    for case in CASES[-2:]:
        for rule in ['block_energy','excitation_rank']:
            for dim in sorted({r['dim'] for r in raw if r['case']==case}):
                er={m:statistics.mean(v) for (c,r,d,m),v in groups.items() if c==case and r==rule and d==dim}
                best=min((m for m in er if m!='B4'),key=er.get)
                diff=er['B4']-er[best]
                summary.append(dict(case=case,rule=rule,dim=dim,means=er,contrast=diff,best_control=best))
                label='ナフタレン' if case==CASES[-2] else 'N₂ 1.2 Å'
                lines.append(f"| {label} | {'A' if rule=='block_energy' else 'B'} | {dim} | {er['B4']:.3f} | {best}　{er[best]:.3f} | {diff:+.3f} |")
    lines+=['','誤差は各手法3反復の平均で、対照は各行で最小の平均誤差を与えたもの。各分子で採れる最大共通次元はナフタレン186、N₂ 120だった。全一重項を残したときに、別の実装で縮約密度行列から計算した物理エネルギーと全試行で 10⁻⁸ Ha 以内に一致することを確認した。2通りの選択規則は古典的な加工であり、有意差検定や計算時間を揃えた比較ではない。','','[計算前に固定した手順](fixed-spin-protocol.json) ／ [試行別エネルギー](fixed-spin-dimensions.json) ／ [全手法の平均誤差](fixed-spin-summary.json)']
    (OUT/'fixed-spin-summary.json').write_text(json.dumps(summary,indent=2))
    (OUT/'同じ一重項次元での比較.md').write_text('\n'.join(lines)+'\n')

def refinement():
    data=json.loads((OUT/'kemmoku-local-refinement.json').read_text());lines=['# 同じ測定記録から複数のCI波動関数を合成した場合の比較','',
    'Kemmokuらは、複数回路から求めたCI波動関数を非直交基底とし、一般化固有値問題を解いて合成する。行列式を合成後の係数の絶対値の二乗で順位付けし、上位の行列式からなる空間で再び対角化する。この局所的な合成（式15～20）をRAACSの回路で試した。[Kemmokuら、II.3節](https://arxiv.org/html/2604.09756v1#S2.SS3)','',
    'BeH₂（2.5 Å）とH₆（2.2 Å）の各々で、上限2回路と4回路を共同選択した各20試行、計80試行を再利用した。各回路の最終測定から行列式数の上限128で一重項のCI波動関数を作った。対照では、全く同じ行列式の候補から、各回路の寄与を均等にした測定頻度で行列式を選んだ。両者の最終行列式数をそろえ、最後に厳密な一重項で対角化した。追加の回路構築・測定はない。GQEの学習、過去の反復をまたぐ合成は今回の比較の範囲外である。','',
    '| 系 | 回路数上限 | 行列式数上限 | 合成 − 頻度（mHa、95%区間） | 改善／同等／悪化（20回） | 実際に切り詰めた回数 | 合成 − 従来のRAACSの読み出し（mHa） |',
    '|---|---:|---:|---|---|---:|---:|']
    for g in data['summary']:
        lo,hi=g['interval']
        lines.append(f"| {g['case']} | {g['K']} | {g['cap']} | {g['mean_mix_minus_freq_mHa']:+.3f} ［{lo:+.3f}, {hi:+.3f}］ | {g['improved']}/{g['tied']}/{g['worse']} | {g['truncated']} | {g['mean_mix_minus_native_mHa']:+.3f} |")
    lines+=['','負の差は、波動関数を合成した場合の誤差が小さいことを示す。区間は測定済みの回路群を単位とする対応のあるブートストラップで求めた。12条件を扱う探索的比較で、多重性の補正はしていない。同等の判定幅は 10⁻⁵ mHa。右端の従来のRAACSはスピンの組を単位として行列式を選ぶため、実際の行列式数が異なる場合がある。','','最終測定の頻度とCI波動関数の係数を使う方法の差を調べた実験である。回路群はRAACSであらかじめ生成した。GQEとRAACSの回路生成性能の直接比較には、両者の学習・構築・最終測定の費用をそろえた別の試験が要る。','','[事前に定めた手順](kemmoku-protocol.json) ／ [全240件と入力のハッシュ](kemmoku-local-refinement.json)']
    (OUT/'複数回路のCI波動関数の比較.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':
    if (OUT/'fixed-spin-dimensions.json').is_file():fixed()
    if (OUT/'kemmoku-local-refinement.json').is_file():refinement()
