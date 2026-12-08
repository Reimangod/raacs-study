"""Independent full-sector verification and report of the classical pilot."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
os.environ['MPLCONFIGDIR']='/LOCAL_CHECKOUT/work/matplotlib-cache'
import csv
import hashlib
import html
import json
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pyscf import fci
from qualification import ROOT,OUTPUT,write
from h12_iterative_classical_pilot import BASE,QBASE,CASE,sha
from qre_inputs import load
from qre_sparse_ci import occupation_groups
from audit_qre_workflow import FullSectorAction


def independent_packing(pool,predicted,capacity):
    groups=occupation_groups(pool,12);values=dict(zip(map(int,pool),map(float,predicted**2)))
    ordered=sorted(groups.items(),key=lambda item:(-sum(values[x] for x in item[1]),item[0]))
    ordered=[(k,v) for k,v in ordered if sum(values[x] for x in v)>0]
    # Verify the disclosed priority/feasibility policy without importing pack().
    attainable=[1]*(len(ordered)+1);mask=(1<<(capacity+1))-1
    for j in reversed(range(len(ordered))):
        attainable[j]=(attainable[j+1]|(attainable[j+1]<<len(ordered[j][1])))&mask
    selected=[];left=capacity
    for j,(_,members) in enumerate(ordered):
        k=left-len(members)
        if k>=0 and (attainable[j+1]>>k)&1:selected+=members;left=k
    assert left==0
    return np.array(sorted(selected),np.int64)


def main():
    result=json.loads((BASE/'result.json').read_text());assert result['status']=='COMPLETED_PILOT'
    protocol=json.loads((BASE/'protocol.json').read_text())
    assert protocol['source_sha256']==sha(ROOT/'h12_iterative_classical_pilot.py')
    assert protocol['baseline_sha256']==sha(QBASE/'baseline'/CASE/'baseline.npz')
    m,h,g,_,_=load(CASE);action=FullSectorAction(m,h,g)
    with np.load(QBASE/'baseline'/CASE/'baseline.npz') as z:B=z['ids'];oldids=B;oldc=z['coefficients'];sector=z['sector_ids'];initial_r=z['residual']
    oldE=json.loads((QBASE/'baseline'/CASE/'result.json').read_text())['energy_Ha']
    auditrows=[];best=None;old_cpu=0.
    for r in result['rounds']:
        out=BASE/'rounds'/str(r['step']);assert sha(out/'state.npz')==r['state_sha256'] and sha(out/'ranking.npz')==r['ranking_sha256']
        with np.load(out/'state.npz') as z:ids=z['ids'];c=z['coefficients']
        with np.load(out/'ranking.npz') as z:pool=z['ids'];predicted=z['predicted_coefficients']
        assert len(ids)==20000 and np.all(np.isin(B,ids)) and not np.intersect1d(pool,B).size
        full=action.action(oldids,oldc,sector)
        den=oldE-action.diagonal(pool);den=np.where(den>0,1.,-1.)*np.maximum(abs(den),1e-12)
        expected=full[np.searchsorted(sector,pool)]/den
        keep=~np.isin(oldids,B);expected[np.searchsorted(pool,oldids[keep])]=oldc[keep]
        score_error=float(np.max(abs(expected-predicted)));assert score_error<1e-10
        missing=~np.isin(sector,np.union1d(oldids,pool));omitted=max(abs(full[missing]),default=0.)
        assert omitted<1e-10
        for (union,double),members in occupation_groups(pool,12).items():
            singles=(union^double).bit_count();assert len(members)==math.comb(singles,singles//2)
        assert np.array_equal(ids,np.union1d(B,independent_packing(pool,predicted,20000-len(B))))
        hc=action.action(ids,c,ids);energy=float(c@hc);residual=float(np.linalg.norm(hc-energy*c))
        s2=float(fci.spin_op.spin_square(action.vector(ids,c),12,(6,6))[0])
        assert abs(energy-r['energy_Ha'])<1e-9 and residual<1e-7 and abs(s2)<1e-8 and abs(np.linalg.norm(c)-1)<1e-10
        assert r['algorithm_CPU_seconds']>old_cpu
        assert r['added_vs_previous_D']==len(np.setdiff1d(ids,oldids))
        assert r['removed_vs_previous_D']==len(np.setdiff1d(oldids,ids))
        if best is None or r['energy_Ha']<best['energy_Ha']:best=r
        assert r['best_so_far']['step']==best['step']
        auditrows.append(dict(step=r['step'],coefficient_prediction_max_error=score_error,
            omitted_external_residual_max=omitted,energy_error_Ha=abs(energy-r['energy_Ha']),residual_Ha=residual,spin_square=s2))
        oldids,oldc,oldE,old_cpu=ids,c,r['energy_Ha'],r['algorithm_CPU_seconds']
    assert result['best']['step']==best['step']
    audit=dict(status='PASSED',rounds=len(auditrows),checks=auditrows,
        scope='Full-sector independent amplitudes, energies, spin; separate priority-feasibility packing replay; not optimizedASCIqualification')
    write(BASE/'audit.json',audit)
    eref=json.loads((QBASE/'audit-only-FCI'/CASE/'result.json').read_text())['energy_Ha']
    old=json.loads((OUTPUT/'h12-proposal-comparison-v1/analysis/summary.json').read_text())['controls']
    rows=[dict(step=r['step'],energy_Ha=r['energy_Ha'],error_mHa=1000*(r['energy_Ha']-eref),
        algorithm_CPU_seconds=r['algorithm_CPU_seconds'],candidate_D=r['candidate_D'],D=r['D'],
        added_vs_previous_D=r['added_vs_previous_D'],removed_vs_previous_D=r['removed_vs_previous_D']) for r in result['rounds']]
    # Post-hoc mechanism only: none of these QRE supports enters the search.
    with np.load(QBASE/'selection-v2'/CASE/'pools.npz') as z:original_classical=z['classical']
    with np.load(QBASE/'selection-v2'/CASE/'union-CEN2.npz') as z:qre_chosen=z['ids']
    qre_exclusive=np.setdiff1d(qre_chosen,np.union1d(B,original_classical))
    qre_zero=qre_exclusive[initial_r[np.searchsorted(sector,qre_exclusive)]==0]
    with np.load(BASE/'rounds/1/ranking.npz') as z:first_pool=z['ids']
    for row in rows:
        with np.load(BASE/'rounds'/str(row['step'])/'state.npz') as z:chosen=z['ids']
        extras=np.setdiff1d(chosen,B)
        row.update(selected_initial_zero_residual_D=int(np.count_nonzero(initial_r[np.searchsorted(sector,extras)]==0)),
            selected_beyond_initial_direct_pool_D=len(np.setdiff1d(extras,first_pool)),
            QRE_selected_zero_residual_exclusive_recovered_D=len(np.intersect1d(chosen,qre_zero)))
    best_error=1000*(best['energy_Ha']-eref)
    summary=dict(status='COMPLETED_PILOT',rows=rows,best_step=best['step'],best_error_mHa=best_error,
        best_incremental_algorithm_CPU_seconds=best['algorithm_CPU_seconds'],
        improvement_over_one_pass_classical308934_mHa=old['308934']['error_mHa']-best_error,
        improvement_over_ideal_QRE_mHa=old['QRE']['error_mHa']-best_error,
        common_protected_D=14463,final_D=20000,independent_trajectories=1,actual_QPU_shots=0,
        posthoc_QRE_initial_zero_residual_exclusive_D=len(qre_zero),
        scope='Deterministic iterative classical control; no common total-resource claim; not optimized ASCI reproduction')
    out=BASE/'analysis';out.mkdir(parents=True,exist_ok=True);write(out/'summary.json',summary)
    with (out/'rounds.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':170})
    fig,ax=plt.subplots(figsize=(9,5.1));fig.subplots_adjust(bottom=.23,top=.86,left=.11,right=.96)
    ax.plot([r['algorithm_CPU_seconds'] for r in rows],[r['error_mHa'] for r in rows],'o-',label='Iterative classical pilot',color='#2464a4')
    ax.axhline(old['308934']['error_mHa'],color='#777',ls='--',label='Single classical selection (309k pool)')
    ax.axhline(old['QRE']['error_mHa'],color='#bc7136',ls=':',label='Classical + ideal QRE, single selection')
    ax.set_xlabel('Incremental search + CI CPU time (s)');ax.set_ylabel('Variational error relative to FCI (mHa)')
    ax.set_title('H12, 1.8 Angstrom: same protected baseline and final D=20,000');ax.legend(frameon=False,fontsize=9)
    fig.text(.03,.04,'One deterministic trajectory; shared baseline preparation and audit excluded from x-axis.\nReference lines are energy comparisons, not matched-time results.',fontsize=9)
    for ext in ('png','pdf'):fig.savefig(out/f'iteration.{ext}')
    plt.close(fig)
    text=f'''反復する古典配置選択の予備実験：H12・1.8 Å

方法
ASCIの係数推定を基に、外部配置に sum_j H_ij c_j/(E-H_ii)、現在の配置には現在のCI係数を与え、二乗和をスピンについて閉じた配置群ごとに集計した。共通のHCI基準14463配置を保持し、残り5537配置を選び直して毎回20000配置で対角化する。全ての現在配置を探索元に使い、ハミルトニアンの直接結合を列挙した。量子測定、量子提案、目標FCI係数は使用していない。
これはASCI原法の最適化済み実装ではない。基準配置の保護、配置群ごとの二乗和、ちょうど20000配置にする選択規則を追加した明示的な改変版である。

結果
'''
    for r in rows:text+=f"反復{r['step']}: 誤差{r['error_mHa']:.6f}mHa、累積探索・CI CPU{r['algorithm_CPU_seconds']:.3f}秒、候補{r['candidate_D']}、置換{r['removed_vs_previous_D']}配置、QREの初期直接残差ゼロ配置の回収{r['QRE_selected_zero_residual_exclusive_recovered_D']}/{len(qre_zero)}。\n"
    text+=f'''
最良は反復{best['step']}、誤差{best_error:.6f}mHa。直接結合候補308934を使う一回のCEN2選択の{old['308934']['error_mHa']:.6f}mHaから{summary['improvement_over_one_pass_classical308934_mHa']:.6f}mHa改善した。正確な確率を使う既存QRE併用・一回選択の{old['QRE']['error_mHa']:.6f}mHaより{summary['improvement_over_ideal_QRE_mHa']:.6f}mHa低かった。同じ分子・軌道・保護空間・最終次元であるが、選択規則、反復回数、総費用を揃えた比較ではない。
事後診断では、QREの最終選択に含まれ、元の古典30000候補になく、初期の直接残差が計算上ゼロだった{len(qre_zero)}配置のうち、最良の古典状態は{rows[best['step']-1]['QRE_selected_zero_residual_exclusive_recovered_D']}配置を含んだ。古典側にはこの配置集合を渡していない。「残差ゼロ」は保存した結合要素しきい値下での診断であり、各ハミルトニアン要素が厳密にゼロであることとは区別する。最良状態には最初の古典候補308934に含まれなかった{rows[best['step']-1]['selected_beyond_initial_direct_pool_D']}配置も採用された。
停止理由は{result['stop']}。決定論的な一つの探索系列であり、反復点を独立試行とは数えない。最良値を出力として保持する一方、探索自体は提案された次のCI状態から続ける。空間が入れ子ではないため、各反復で必ずエネルギーが低下するとは保証しない。

費用と検算
最良値までの追加探索・CI CPUは{best['algorithm_CPU_seconds']:.3f}秒。共通基準の既存構築CPUは{result['common_baseline_preparation_CPU_seconds']:.3f}秒。全プロセスCPUは{result['total_process_CPU_seconds']:.3f}秒で、独立検算はそのうち{result['validation_CPU_seconds']:.3f}秒。ソフトウェアの読込みや記録、検算を含む全実時間と、探索・対角化の時間を分けて保存した。量子側の状態準備・探索・測定を含む総費用比較は未実施。
全反復の外部係数推定とエネルギーを、別のPySCF全固定電子数空間でのハミルトニアン作用に照合した。スピン、最終次元、基準空間の保持、選択規則、保存された最良状態を検算した。

新規性の評価への含意
候補を一度だけ広げる古典対照では、反復による配置発見を十分に評価できない。この一例では古典法の反復がQRE併用の一回選択を超えたため、RAACSの新規性を示す比較には反復古典法を含める必要がある。RAACSやQREを同じだけ反復した結果、最適化されたASCI/HCIへの優劣、一般の分子での性能はこの予備実験からは分からない。
次は、この反復対照とRAACS追加を同じ計算時間・初期CI状態で比較し、提案から最終選択までの費用を測る。未使用分子の確認も残る。

一次資料：Tubman et al., A deterministic alternative to the full configuration interaction quantum Monte Carlo method, https://arxiv.org/abs/1603.02686
比較したQRE： https://arxiv.org/html/2611.12672v1
'''
    (out/'findings.txt').write_text(text)
    (out/'report.html').write_text('<!doctype html><html lang="ja"><meta charset="utf-8"><title>反復古典配置選択</title><style>body{max-width:1040px;margin:36px auto;padding:0 24px;font:16px/1.8 system-ui}img{width:100%}pre{white-space:pre-wrap;font:inherit;overflow-wrap:anywhere}</style><h1>一回の配置選択から反復古典対照へ</h1><img src="iteration.png" alt="反復古典配置選択の誤差とCPU時間"><p><a href="rounds.csv">全反復CSV</a> · <a href="../audit.json">検算</a></p><pre>'+html.escape(text)+'</pre></html>')
    print(json.dumps(summary,ensure_ascii=False))


if __name__=='__main__':main()
