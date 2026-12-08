from audit_published_comparisons import OUT,CASES
import json,statistics
def main():
    table=json.loads((OUT/'audit.json').read_text())['rows']
    ref={r['case']:statistics.mean(r['final_energy_Ha'])-r['error_mHa']/1000 for r in table if r['method']=='B4' and r['case'] in CASES[-2:]}
    quantum=json.loads((OUT/'fixed-spin-summary.json').read_text())
    classical=json.loads((OUT/'classical-sources.json').read_text())['controls']
    lines=['# ナフタレンとN₂における古典計算との比較','',
    '分子積分とHartree–Fock配置だけから1回の選択でスピン別の占有列を32個選んだ。α・βそれぞれに同じ32個を許し、その直積1,024行列式で計算した。二つの選択規則はN₂で行った既存の古典対照と同じで、ナフタレンでもパラメータを変更していない。','',
    '一重・二重励起でHartree–Fock配置につながる各行列式について、結合の絶対値を求めた。ENでは、結合の二乗を対角エネルギー差の絶対値（下限10⁻⁴ Ha）で割った寄与を占有列ごとに加算する。もう一つの規則では、その占有列に対する結合の絶対値の最大値を用いる。いずれもHartree–Fockの占有列を保持する。最終エネルギーには摂動補正を加えていない。','',
    '| 系 | 一重項次元（規則A） | RAACS平均 | 最良の量子回路対照 | 古典 EN | 古典 結合の最大値 |','|---|---:|---:|---:|---:|---:|']
    summary=[]
    for q in quantum:
        if q['rule']!='block_energy':continue
        case=q['case'];dim=q['dim'];values={}
        for a in (r for r in classical if r['case']==case):
            rr=[x for x in a['values'] if x['dim']==dim and x['rule']==q['rule']]
            values[a['source']]=1000*(rr[0]['energy_Ha']-ref[case]) if rr else None
        num=lambda x:'—' if x is None else f'{x:.3f}'
        lines.append(f"| {'ナフタレン' if case==CASES[-2] else 'N₂ 1.2 Å'} | {dim} | {num(q['means']['B4'])} | {q['best_control']}　{num(q['means'][q['best_control']])} | {num(values['EN_sum'])} | {num(values['coupling_max'])} |")
        summary.append(dict(case=case,dim=dim,quantum=q['means'],classical=values))
    lines+=['','数値は参照エネルギーとの差（mHa）。各量子回路手法は3反復平均、古典の2手法は決定論的である。評価に用いた規則Aは各空間軌道占有の中で一重項を作り、組内のエネルギーが低い順に共通の次元まで選ぶ。各手法が得た配置と費用のすべてを同一にする比較ではない。','','[手順](classical-sources-protocol.json) ／ [両規則の古典対照と全一重項のエネルギー](classical-sources.json) ／ [量子回路の固定次元比較](同じ一重項次元での比較.md)']
    lines+=['','ナフタレンでは875個の一重・二重励起の結合を調べた。両規則は同じ32個の占有列を選んだため、表中の同じ値は独立した二例を意味しない。N₂では4,235個を調べ、両規則に共通する占有列は32個中25個だった。N₂で一重項次元120とすると、最も結合の大きい占有列を選ぶ古典計算の誤差は89.631 mHaで、RAACSの平均109.583 mHaより19.952 mHa低い。次元32ではRAACSの平均が古典2手法の両方より低い。']
    lines+=['','![一重項の基底数と各手法のエネルギー誤差](同一次元のエネルギー誤差.png)','',
        '実線は各回路手法の3反復平均、RAACSの帯は3回の最小値から最大値、破線は古典計算の結果。ナフタレンの2本の破線は重なる。表には全対照のうちその次元で最も低い誤差を、図には代表的な4種の回路対照を示した。']
    if (OUT/'naphthalene-fci.json').is_file():
        f=json.loads((OUT/'naphthalene-fci.json').read_text());e=f['roots'][0]['energy_Ha'];hi=max(r['residual_Ha'] for r in f['roots'])
        lines+=['','ナフタレンの参照値も再計算した。10電子10軌道、磁気量子数0の63,504行列式で、Hartree–Fock状態と乱数から始めた完全CIの両方が同じ一重項に収束した。'+f'エネルギーは {e:.10f} Ha、残差は最大 {hi:.2g} Haだった。掲載値との差は {abs(f["difference_from_table_Ha"]):.2g} Haだった。先に試したDavidson法の計算は所定の収束判定を満たさず、掲載値との照合には独立な2初期値で収束したLanczos法の結果を用いた。[ナフタレンの完全CIの検算](naphthalene-fci.json)']
    (OUT/'古典計算と同じ一重項次元での比較.md').write_text('\n'.join(lines)+'\n')
    (OUT/'classical-sources-summary.json').write_text(json.dumps(summary,indent=2))
    if (OUT/'kemmoku-matched-spin.json').exists():
        r=json.loads((OUT/'kemmoku-matched-spin.json').read_text())['rows']
        doc=OUT/'複数回路のCI波動関数の比較.md';text=doc.read_text().split('\n## 一重項の基底数をそろえた検算')[0]
        text+='\n## 一重項の基底数をそろえた検算\n\n上限16行列式の各試行で、係数と頻度の両方が保持できる一重項の基底数まで縮め、もう一度エネルギーを計算した。以下は合成から頻度を引いた平均差である。\n\n| 系 | 回路数上限 | 共通の一重項次元の範囲 | 平均差（mHa） | 改善／同等／悪化 |\n|---|---:|---:|---:|---|\n'
        for case in ['BeH2_R2.5','H6_R2.2']:
            for k in (2,4):
                g=[q for q in r if q['case']==case and q['K']==k];ds=[q['singlets_common'] for q in g];v=[q['matched_difference_mHa'] for q in g]
                text+=f'| {case} | {k} | {min(ds)}～{max(ds)} | {statistics.mean(v):+.3f} | {sum(x<-1e-5 for x in v)}/{sum(abs(x)<=1e-5 for x in v)}/{sum(x>1e-5 for x in v)} |\n'
        text+='\nH₆の4回路・16行列式では、切り詰め前に係数順で一重項6個、頻度順で2～3個を保持した。元の差には、この次元差が含まれる。また、この20試行は異なる乱数を用いても元の両エネルギーの組が数値精度で同一だった。この条件の分子・回路間の不確実性をブートストラップの区間幅から推定することはできない。[共通次元での全80試行](kemmoku-matched-spin.json)\n'
        doc.write_text(text)
if __name__=='__main__':main()
