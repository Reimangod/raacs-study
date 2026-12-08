"""Summarize audited construction changes and the small-CAS comparison for 30 fresh banks."""
import json
from itertools import combinations
from pathlib import Path
import numpy as np
from qualification import OUTPUT,write
def read(path):return json.loads(path.read_text())
def main():
    p=OUTPUT/'large-depth-v1';q=OUTPUT/'large-cas-budget-curve-v1'
    a=read(p/'analysis.json');c=read(q/'analysis.json')
    assert len(a['rows'])==len(c['rows'])==30 and c['complete']
    cases=['N2-32-R2p4-P2','FE2S2-40-P2']
    groups={(g['case'],g['max_depth'],g['CPU_cap']):g for g in a['groups']}
    cas={(g['case'],g['depth_cap'],g['cpu_cap']):g for g in c['complete_groups']}
    parts=[];rng=np.random.default_rng(122251)
    text=['# 30組の回路群で回路長、計算時間、古典対照を比較した結果','',
        'N₂（2.4 Å、10電子16軌道）と[2Fe–2S]（30電子20軌道）で、最大4回路を同時に選ぶRAACSを各条件5回構成した。1試行につき探索を含め10万回測定し、最終評価には独立な測定を使った。一重項エネルギーは最大32本の占有列の直積で計算した。全30試行の300万回の測定を乱数から再生成して照合した。','',
        '| 系 | 演算子数上限／CPU秒上限 | 実際に完了した探索段階 | RAACSの平均誤差（mHa） | 古典CASCI対照 − RAACS（mHa） |','|---|---:|---:|---:|---:|']
    for case in cases:
        ref=(-116.6056091 if case.startswith('FE') else read(OUTPUT/'large-reference-v1/recalculation'/case/'0-16/result.json')['energy_Ha'])
        for l,t in [(8,60),(8,300),(16,300)]:
            g=groups[case,l,t];cc=cas[case,l,t]
            text.append('| {} | {}／{} | {}～{} | {:.3f} | {:+.3f} |'.format('N₂' if case==cases[0] else '[2Fe–2S]',l,t,min(g['depths']),max(g['depths']),1000*(g['mean_energy_Ha']-ref),cc['dual_difference_mHa']))
        for small,big in [((8,60),(8,300)),((8,300),(16,300))]:
            x=np.array(groups[(case,*small)]['energies_Ha'])*1000;y=np.array(groups[(case,*big)]['energies_Ha'])*1000
            observed=y.mean()-x.mean();v=np.r_[x,y];null=[]
            for indices in combinations(range(10),5):
                idx=list(indices);null.append(abs(v[idx].mean()-v[[i for i in range(10) if i not in idx]].mean()))
            bs=rng.choice(y,(50000,5)).mean(axis=1)-rng.choice(x,(50000,5)).mean(axis=1)
            parts.append(dict(case=case,from_setting=small,to_setting=big,mean_mHa=observed,
                exact_permutation_p=float(np.mean(np.array(null)>=abs(observed)-1e-9)),
                Bonferroni_bootstrap95_mHa=np.quantile(bs,[.025/4,1-.025/4])))
    prev=0
    for i,r in enumerate(sorted(parts,key=lambda r:r['exact_permutation_p'])):
        prev=max(prev,min(1.,(4-i)*r['exact_permutation_p']));r['Holm_p']=prev
    write(p/'resource-contrasts.json',dict(comparisons=parts,randomization_partitions=252))
    text+=['','古典対照では8軌道のCASCIで求めた波動関数から占有列に順位を付けた。回路ごとに実際に使った行列式数と一重項次元の両方を超えない最大数の占有列を採った。同じ一つの規則を両系に適用した結果、N₂では全15試行で古典対照の方が低く、[2Fe–2S]では全15試行でRAACSの方が低かった。この古典対照は8軌道に制限されており、中間の古典計算費用を揃えた比較ではない。鉄硫黄クラスターでは別の古典選択法が過去の固定回路群を上回った例もある。','',
        '[2Fe–2S]では演算子数の上限を16に上げても全5試行が5段階以内で終了した。ここで測れたのは時間制限下で許容した長さの効果であり、16個の演算子を使い切った効果は測れていない。一方、N₂では8または16の上限まで全試行が到達した。','',
        '| 系 | 条件変更 | 平均エネルギーの差（mHa） | 4比較のHolm補正p |','|---|---|---:|---:|']
    for r in parts:
        text.append('| {} | {} | {:+.3f} | {:.4f} |'.format('N₂' if r['case']==cases[0] else '[2Fe–2S]', 'CPU 60→300秒' if r['to_setting'][0]==8 else '上限8→16演算子',r['mean_mHa'],r['Holm_p']))
    text+=['','条件間で回路は独立に構成した。各群5試行なので、分子内の比較は全252通りのラベル割り当てを用いる両側の置換検定で確認した。構成の途中で時間上限を確認するため、実際のCPU時間は指定値を超える場合がある。','',
            '[全30試行](analysis.json) ／ [時間・段階数の比較](resource-contrasts.json) ／ [各回路と古典CASCIの比較](../large-cas-budget-curve-v1/analysis.json) ／ [最終測定回数の効果](../large-readout-replicates-v1/測定数と残る誤差.md)']
    (p/'回路長と古典対照.md').write_text('\n'.join(text)+'\n')
if __name__=='__main__':main()
