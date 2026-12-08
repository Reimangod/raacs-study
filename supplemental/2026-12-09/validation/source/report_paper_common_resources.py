"""Report the difference between the two policies under joint cost ceilings."""
import json
from pathlib import Path
import shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
B=ROOT/'outputs/raacs-validation-2026-12-01'
P=B/'paper-inputs-common-resources-v1'
def read(p):return json.loads(p.read_text())
grid=read(P/'fixed-limits/analysis.json')
pairs=read(P/'analysis.json')
assert grid['mixed_integer_optimizer_checks']==200 and pairs['fresh_conditional_readouts']==1600
fig,ax=plt.subplots(figsize=(7.2,4.4),layout='constrained')
body=['# CI空間とCNOT総数の制約でADAPT-QSCIとRAACSの順位が変わる','',
    '同じ40本の回路で、最終評価に使えるCI空間と、探索を含むCNOTの総適用回数を制限した。数値はRAACSからADAPTを引いた平均一重項エネルギーの差である。正ならADAPT、負ならRAACSが低い。どちらの手法にも同じ上限を与えた。実際に選ばれる行列式とその数は測定結果に依存する。','',
    '## 各試行の結果に依存しない上限','',
    '全結合の論理回路で各構成のCNOT総数を200万回以内、総測定を10万回以内とした。探索が消費したCNOTを先に差し引き、残りで同じ最終回路を測定した。独立な回路は各分子・各手法10本。各回路を20回再測定し、その平均を回路1本の結果として扱った。初期比較後に設計した感度分析である。','',
    '| 最終行列式数／一重項次元の上限 | H₆ 1.0 Å（mHa） | N₂ 1.7 Å（mHa） |','|---|---:|---:|']
for key in (16,32,64,128):
    group=[r for r in grid['groups'] if r['D_cap']==key]
    def txt(r):
        l,u=r['simultaneous95_mHa'];return f"{r['mean_mHa']:+.2f} [{l:+.2f}, {u:+.2f}]"
    body.append(f"| {key}／{group[0]['singlet_cap']} | {txt(group[0])} | {txt(group[1])} |")
for case,legend,color,marker,dx in [('H6_R1.0',r'$\mathrm{H}_6$, 1.0 Å','#aa4932','o',-.04),('N2_R1.7',r'$\mathrm{N}_2$, 1.7 Å','#126074','s',.04)]:
    grp=[r for r in grid['groups'] if r['case']==case]
    y=np.array([r['mean_mHa'] for r in grp]);lo,hi=np.array([r['simultaneous95_mHa'] for r in grp]).T
    ax.errorbar(np.arange(4)+dx,y,yerr=[y-lo,hi-y],color=color,marker=marker,ms=6,lw=1.4,capsize=4,label=legend)
ax.axhline(0,color='#353535',lw=.9);ax.set_xticks(range(4),['16 / 8','32 / 16','64 / 32','128 / 64'])
ax.set_xlabel('Maximum number of determinants / singlet dimension')
ax.set_ylabel('RAACS − ADAPT energy (mHa)');ax.grid(axis='y',alpha=.17)
ax.spines[['top','right']].set_visible(False);ax.legend(frameon=False)
fig.savefig(P/'energy-at-common-limits.pdf');fig.savefig(P/'energy-at-common-limits.png',dpi=190);plt.close(fig)
body+=['','角括弧は独立な10組を再抽出したブートストラップ区間。分子2種・上限4組の8比較をBonferroni法で調整した。各組は二つの手法で独立に構成した回路を既存の乱数番号で対応させたものである。20回の再測定を独立な回路に数えていない。','',
    '**H₆では順位が逆転した。** 32行列式・一重項次元16ではADAPTが平均33.40 mHa低く、128行列式・一重項次元64ではRAACSが11.51 mHa低い。64行列式での差の区間はゼロを含む。N₂では64行列式以上でRAACSが低く、16・32行列式では差の向きが確定しない。N₂はこの比較では6電子6軌道であり、別に調べた伸長N₂の10電子16軌道とは異なる。','',
    '[比較図（PDF）](energy-at-common-limits.pdf) ／ [全8条件の数値](fixed-limits/analysis.json)','',
    '## 元の両回路が実際に使った空間を上限とした場合','',
    '同じ分子・乱数番号の元の2試行から、行列式数と一重項次元のそれぞれ小さい方を取り、両方の回路に共通の上限とした。測定頻度の合計が最大になるようにスピン補完した配置の組を選び、Hartree–Fock配置を含めた。上記の固定上限の検証では、独立な混合整数最適化で200条件の配置選択の目的値も照合した。','',
    '| CNOTの総適用回数の上限 | H₆ 1.0 Å（mHa） | N₂ 1.7 Å（mHa） |','|---|---:|---:|']
for cap in [None,2000000,4000000]:
    g=[r for r in pairs['groups'] if r['CNOT_cap']==cap]
    txt=lambda r:f"{r['mean_mHa']:+.2f} [{r['simultaneous95_mHa'][0]:+.2f}, {r['simultaneous95_mHa'][1]:+.2f}]"
    label='元の全測定' if cap is None else f'{cap//10000}万回'
    body.append(f'| {label} | {txt(g[0])} | {txt(g[1])} |')
body+=['','この表の区間は全6比較を調整した。同じCNOT上限を課しても、回路ごとの測定数と実際に使った次元には差がある。二つの手法は異なる演算子集合と角度選択を用い、いずれも一重項制約・資源上限を合わせた比較用実装である。両手法をこの費用制約で最初から最適化した場合や、古典計算時間と実機雑音を含む場合の優劣は、この比較からは定まらない。','',
    '[最初の40構成と独立検算](../adapt-raacs-paper-inputs-v1/直接比較.md) ／ [回路別の費用と条件付き再測定](analysis.json) ／ [ADAPT-QSCI原論文](https://arxiv.org/html/2311.01105v2)']
(P/'共通資源での比較.md').write_text('\n'.join(body)+'\n')
