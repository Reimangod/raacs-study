"""Generate the control-by-control comparison using full-precision stored results."""
import json, statistics
from audit_published_comparisons import OUT,CASES,COMMIT,pinned,LARGE

def main():
    table=json.loads((OUT/'audit.json').read_text())
    rows=table['rows']
    strict=json.loads((OUT/'strict-singlet.json').read_text())['rows']
    lines=['# 添付資料の比較表を再集計し、同じ行列式で一重項のエネルギーを求めた結果','',
    '添付資料48～55ページの表26～33について、実装が出力した測定記録と比較した。小分子は最終32,768ショット、ナフタレンは753,120ショット、N₂（1.2 Å）は85,120ショット。以下の実験では既存の測定結果を使い、分子積分、軌道、行列式を固定した。新たな量子測定は行っていない。','',
    '## 表の再現','',
    '61行のうち、誤差、相関エネルギー回収率、CNOT数、CNOT深さ、全深さの数値283個は表示桁まで一致し、欠測・未到達を示す22個の空欄も一致した。40行は目標行列式数に3回とも到達、6行は1～2回到達、11行は0回到達、4行は回路の準備段階で欠測だった。小分子には目標未到達でも実際に得た次元で計算したエネルギーがある。N₂のSqDRIFT5は目標の1,024行列式に達した試行が0/3で、表33にはエネルギーがない。','',
    '| 小分子 | RAACSの平均誤差（mHa） | 3回とも16行列式に到達した対照のうち最小の平均誤差（mHa） | 該当する対照数 |',
    '|---|---:|---|---:|']
    for case in CASES[:6]:
        g=[r for r in rows if r['case']==case]; b=g[0]; c=[r for r in g[1:] if r['achieved']==3]
        best=min(c,key=lambda r:r['error_mHa'])
        ties=[r['method'] for r in c if abs(r['error_mHa']-best['error_mHa'])<.0005]
        lines.append(f"| {case} | {b['error_mHa']:.3f} | {best['error_mHa']:.3f}（{'、'.join(ties)}） | {len(c)} |")
    lines+=['','## 大きな活性空間でスピン条件をそろえた比較','',
     '表32・33の元の評価は、選んだ1,024個の行列式上で H + 0.1 S² の最低固有状態を求め、物理ハミルトニアン H の期待値を報告する。再計算では、同じ空間に含まれる厳密な一重項の基底を作り、そこで H の最低固有値を求めた。したがって誤差の増分は、測定の揺らぎを加えずにスピンの扱いを変えた影響を表す。表は3反復平均で、右端は各反復で得た一重項の次元である。','',
     '| 系 | 手法 | 元の誤差（mHa） | 一重項の誤差（mHa） | 増分（mHa） | 一重項次元（3反復） |',
     '|---|---|---:|---:|---:|---|']
    summary=[]
    for case in CASES[-2:]:
        for pub in [r for r in rows if r['case']==case and r['achieved']==3]:
            g=[r for r in strict if r['case']==case and r['method']==pub['method']]
            assert len(g)==3
            shift=statistics.mean(r['shift_mHa'] for r in g)
            avg=pub['error_mHa']+shift
            ref=statistics.mean(pub['final_energy_Ha'])-pub['error_mHa']/1000
            energies=[1000*(r['energy_Ha']-ref) for r in g]
            assert abs(statistics.mean(energies)-avg)<1e-8
            summary.append(dict(case=case,method=pub['method'],new_mean_mHa=avg,strict_errors_mHa=energies,shift_mHa=shift))
            dims='/'.join(str(r['singlet_dimension']) for r in g)
            lines.append(f"| {case} | {pub['method']} | {pub['error_mHa']:.3f} | {avg:.3f} | {shift:.3f} | {dims} |")
    lines+=['',f"36件すべてで再計算した状態の |⟨S²⟩| は {max(abs(r['spin_square']) for r in strict):.2g} 以下、対角化の残差ノルムは {max(r['residual_norm'] for r in strict):.2g} Ha 以下だった。二電子縮約密度行列を使って計算した物理エネルギーと固有値の一致も確認した。",'',
        '## 読み方','']
    for case in CASES[-2:]:
        g=[r for r in summary if r['case']==case]
        b=next(r for r in g if r['method']=='B4')
        best=min((r for r in g if r!=b),key=lambda r:r['new_mean_mHa'])
        diff=b['new_mean_mHa']-best['new_mean_mHa']
        lines.append(f"- {case}では、RAACSの平均誤差は最も低い対照（{best['method']}）より {abs(diff):.3f} mHa {'高い' if diff>0 else '低い'}。")
    lines+=['','各条件は3反復で、A回路とB回路を一対ずつ同じ乱数で構築した試験ではない。手法間で一重項次元と回路構築費用が異なる。この比較から評価できるのは、各手法が実際に生成した行列式と明記した最終測定数での結果である。','','## 原資料','',
        f'[固定版の測定記録](https://github.com/Reimangod/raacs-study/blob/{COMMIT}/data/catalog.csv) ／ [掲載表との照合記録](audit.json) ／ [一重項の計算結果・原記録のハッシュ](strict-singlet.json) ／ [試行ごとの誤差](summary.json)','',
        'SqDRIFTの原論文は確率的に構成した時間発展から得た配置を使い、収束条件を示した。本表のSqDRIFT5/20/50は特定の設定である。今回の順位は、その収束条件や漸近的な計算量を検証するものではない。[SqDRIFT原論文](https://arxiv.org/abs/2508.02578)','',
        'GravesらはN₂とナフタレンについて、配置間相互作用行列を直接符号化したQSCIと古典的なheat-bath CIを比較した。古典対照に対する優位性を量子回路の削減だけから導けない点は共通する。符号化と前処理が異なるため、両研究のゲート数を直接比較していない。[Gravesら](https://arxiv.org/abs/2603.13160)']
    archive=pinned('data/catalog.csv')
    lines+=['','## N₂の別の結合長と鉄硫黄クラスターでの到達率','',
        '公開記録のうち同じ最終85,120ショットの試行で、所定の行列式数に到達した回数を数えた。各セルの分母は3回。該当する目標をもつ全試行を含めた。','',
        '| 系 | 目標行列式数 | RAACS | LUCJ 1層 | LUCJ 2層 | LUCJ 4層 | SqDRIFT5 | SqDRIFT20 |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for molecule,label in [('N2-32-R1p2-P2','N₂ 1.2 Å'),('N2-32-R2p4-P2','N₂ 2.4 Å'),('FE2S2-40-P2','Fe₂S₂')]:
        for dim in (64,256,1024,4096,16384):
            counts=[]
            for method in LARGE:
                sample=[r for r in archive if r['case']==molecule and r['historical_method_id']==method and r['cohort']=='large-85120' and int(r['D_target'])==dim]
                assert len(sample)==3
                counts.append(str(sum(r['D_actual']==str(dim) and r['readout_status']=='COMPLETED' for r in sample))+'/3')
            lines.append('| '+' | '.join([label,str(dim),*counts])+' |')
    lines+=['','1,024行列式に達したRAACSの試行は、N₂ 1.2 Åでは3/3、2.4 Åでは1/3、Fe₂S₂では0/3だった。同じ条件で、3種のLUCJは全系で3/3である。到達した試行だけを集計すると、配置の種類が限られるというRAACSの弱点が集計から消える。到達率と到達時のエネルギーを併記するのが妥当である。']
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
    (OUT/'比較表の再現と一重項の再計算.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__': main()
