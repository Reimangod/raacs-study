"""Replay readout counts and resolve energy contributions against matched references."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
from collections import Counter
import json
from pathlib import Path
import numpy as np
from qualification import OUTPUT,write
from large_readout_replicates import BASE, SHOTS
from large_fixed_bank_energy import PHYSICAL
from classical_controls import populations
def get(p):return json.loads(p.read_text())
def main():
    desc=get(BASE/'analysis.json')
    assert desc['independent_banks']==10
    table=[];rows=[];parts=[]
    for case_path in sorted((BASE/'runs').iterdir()):
        case=case_path.name
        m=get(PHYSICAL/case/'problem.json'); hf=(1<<m['nalpha'])-1
        ref=(-116.6056091 if case.startswith('FE') else get(OUTPUT/'large-reference-v1/recalculation'/case/'0-16/result.json')['energy_Ha'])
        group=[]
        for path in sorted(case_path.glob('*/result.json')):
            record=get(path);p=np.array(record['probability_by_member']);bank=len(p)
            assert np.max(abs(p.sum(axis=1)-1))<1e-10
            energies={tuple(sol['strings']):sol['singlet_energy_Ha'] for sol in record['solutions']}
            err=Counter()
            for q in record['rows']:
                rng=np.random.default_rng(int(q['rng_seed']));n=q['shots']
                divided,extra=divmod(n,bank)
                counts=np.sum([rng.multinomial(divided+(i<extra),w/w.sum()) for i,w in enumerate(p)],axis=0)
                assert np.array_equal(counts,q['counts']) and counts.sum()==n
                totals=Counter()
                for x,v in zip(record['raw_support'],counts):
                    if v:
                        a,b=populations(x,m['norb']);totals[a]+=int(v);totals[b]+=int(v)
                ranked=sorted(set(totals)-{hf},key=lambda x:(-totals[x],x))
                chosen=tuple(sorted([hf]+ranked[:31]))
                assert chosen==tuple(q['strings']) and abs(energies[chosen]-q['energy_Ha'])<1e-9
                if abs(q['error_vs_ideal_mHa'])>1e-6:err[n]+=1
            gap=(record['full_product_E']-ref)*1000
            trunc=(record['ideal_E']-record['full_product_E'])*1000
            row=dict(case=case,seed=record['source_seed'],raw_D=len(record['raw_support']),all_strings=len(record['all_strings']),
                complete_product_error_mHa=gap,ideal_truncation_mHa=trunc,readout_changes_by_shots=err)
            rows.append(row);group.append(row)
        assert len(group)==5
        rngfmt=lambda key:f"{min(x[key] for x in group):.3f}～{max(x[key] for x in group):.3f}"
        small=lambda key:f"{min(x[key] for x in group)}～{max(x[key] for x in group)}"
        table.append('| {} | {} | {} | {} | {} |'.format('[2Fe–2S]' if case.startswith('FE') else 'N₂、2.4 Å',small('raw_D'),small('all_strings'),rngfmt('complete_product_error_mHa'),rngfmt('ideal_truncation_mHa')))
    write(BASE/'support-audit.json',dict(rows=rows,verified_histograms=1200,model_shots=desc['modeled_shots'],actual_QPU_shots=0))
    body=['# 測定回数を増やすと大きな系の誤差はどこまで下がるか','',
        '伸長N₂と[2Fe–2S]で、各5組の回路群を独立に構成した。各組は最大4回路、構成上限8演算子・60 CPU秒である。各回路の出力分布を再計算し、測定回数を1,000、1万、10万、100万回に変えて各30回再測定した。全1,200ヒストグラムを乱数から再生成し、選ばれた占有列と一重項エネルギーを照合した。独立な回路構成は各系5組、測定はすべて数値シミュレーションである。','',
        '| 系 | 確率が正の行列式数 | α・βを合わせた占有列の種類 | 全占有列の直積を用いた参照値からの誤差（mHa） | 理想頻度で上位32列に制限したときの増分（mHa） |',
        '|---|---:|---:|---:|---:|',*table,'',
        '回路の状態展開では各配置の確率について10⁻²⁴の数値しきい値を用いた。表の範囲は5組の最小値と最大値。全占有列の直積では、直接測定されないα・βの組合せもCI空間に含めた。参照は同じ積分を用いたN₂の完全CIと、軌道変換で同一性を確認した[2Fe–2S]の公開DMRGエネルギーである。','',
        'N₂では1,000回測定の150回中27回で、理想頻度で上位32列を選んだ場合とエネルギーが異なった。最大差は1.575 mHa、平均差は0.039 mHaだった。1万回では150回中1回、差は0.010 mHa未満。10万回・100万回では計300回すべてが理想頻度と一致した。[2Fe–2S]では最小の1,000回から全600回で一致した。一致の判定は10⁻⁶ mHa以内とした。','',
        'これらの短い回路を固定した条件では、測定を無限に増やして有り得る占有列をすべて採用しても、N₂で少なくとも168 mHa、[2Fe–2S]で340 mHa以上の誤差が残る。主な誤差は最終測定の有限回数では説明できない。回路の構成にも有限測定を使っているため、構成時に別の候補が選ばれる可能性は残る。長い回路、異なる初期状態や軌道基底への外挿はできない。','',
        '[測定数別の結果](analysis.json) ／ [回路群別の誤差と再検算](support-audit.json) ／ [分子積分と参照エネルギー](../large-reference-v1/参照値と古典対照.md)']
    (BASE/'測定数と残る誤差.md').write_text('\n'.join(body)+'\n')
if __name__=='__main__':main()
