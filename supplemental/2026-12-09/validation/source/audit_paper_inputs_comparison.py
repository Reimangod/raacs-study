"""Replay ADAPT search draws and charge logical CNOTs for both policies."""
import json
import sqlite3
import time
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import sys
from paired_methods_paper_inputs import (
    BASE, CASES, METHODS, SEEDS, BUDGET, load, Cache, sample, update_state, write,
    QuantumCircuit, PauliEvolutionGate, SparsePauliOp, Statevector, np, hashlib
)
from adapt_math import Pauli
from benchmark.ansatz import measurement_equivalent_circuit

@lru_cache(None)
def resource(n,hf,rotations):
    qc = QuantumCircuit(n)
    for i in range(n):
        if hf>>i & 1:
            qc.x(i)
    for label, theta in rotations:
        qc.append(PauliEvolutionGate(SparsePauliOp(label),time=-theta),range(n))
    return int(measurement_equivalent_circuit(qc)[0].count_ops().get('cx',0))

def adapt(row, trace, m, H, cache):
    state = np.zeros(1<<m['n_qubits'],complex)
    state[m['hf_id']]=1
    rotations=[]
    applications=0
    grad_error=0.
    costs=lambda:resource(m['n_qubits'],m['hf_id'],tuple(rotations))
    for step in trace['rows']:
        raw={int(k):v for k,v in step['counts'].items()}
        assert raw==sample(state,int(step['seed']),516)
        applications+=516*costs()
        sol,_=cache.evaluate(raw,128)
        assert abs(sol['energy_Ha']-step['energy_Ha'])<1e-9
        if 'chosen' in step:
            ci=np.zeros_like(state)
            ci[sol['ids']]=sol['coefficients']
            P=SparsePauliOp(step['chosen']).to_matrix(sparse=True)
            pc=P@ci
            comm=-2*np.vdot(H@ci,pc).imag
            grad_error=max(grad_error,abs(step['grad']-comm))
            assert grad_error<1e-8
            rotated=np.cos(step['theta'])*ci+1j*np.sin(step['theta'])*pc
            estimate=np.vdot(rotated,H@rotated).real
            block=np.array([[sol['energy_Ha'],comm/2],[comm/2,np.vdot(pc,H@pc).real]])
            assert abs(estimate-np.linalg.eigvalsh(block)[0])<1e-9
            state=update_state(state,Pauli(step['chosen']),step['theta'])
            rotations.append((step['chosen'],step['theta']))
    raw=sample(state,int(trace['final_seed']),row['final_shots'])
    assert raw=={int(k):v for k,v in row['counts'].items()}
    return applications+row['final_shots']*costs(),costs(),grad_error

def raacs(folder,trace):
    total=0
    final=None
    with sqlite3.connect(f'file:{folder}/construction/draws.sqlite?mode=ro',uri=True) as db:
        for request,meta in db.execute('SELECT request, metadata FROM draws'):
            q=json.loads(request); gates=json.loads(meta)['sampling_resources']['cnot_count']
            total+=q['shots']*gates
            if q['role'][0]=='independent-final':
                final=gates
    assert total==trace['costs']['all_model_CNOT_applications'] and final is not None
    return total,final,None

def main():
    while not (BASE/'analysis.json').exists():
        time.sleep(8)
    rows=[]
    for case in CASES:
        m,h,g,H=load(case);cache=Cache(m,h,g)
        for method in METHODS:
            for seed in SEEDS:
                folder=BASE/'runs'/case/str(seed)/method
                row=json.loads((folder/'result.json').read_text())
                trace=json.loads((folder/'trace.json').read_text())
                if method=='ADAPT':
                    app,cx,delta=adapt(row,trace,m,H,cache)
                else:
                    app,cx,delta=raacs(folder,trace)
                rows.append(dict(case=case,method=method,seed=seed,all_CNOT_applications=app,final_CNOT=cx,
                        depth=row['depth'],pilot_shots=row['pilot_shots'],actual_dimension=len(row['ids']),
                        singlet_dimension=row['singlet_dimension'],gradient_crosscheck_Ha=delta))
    write(BASE/'resource-audit.json',dict(rows=rows,actual_QPU_shots=0))
    analysis=json.loads((BASE/'analysis.json').read_text())
    table=[]
    for group in analysis['comparisons']:
        for method in METHODS:
            sub=[r for r in rows if r['case']==group['case'] and r['method']==method]
            table.append('| {} | {} | {:.3f} | {:.1f} | {:.1f} | {:,.0f} | {:.1f} |'.format(group['case'],method,
                group['mean_errors_mHa'][method],np.mean([x['actual_dimension'] for x in sub]),
                np.mean([x['singlet_dimension'] for x in sub]),np.mean([x['all_CNOT_applications'] for x in sub]),
                np.mean([x['final_CNOT'] for x in sub])))
    lines=['# ADAPT-QSCI原論文の分子入力における直接比較','',
        '直鎖H₆（1.0 Å）とN₂（1.7 Å）で、同じ分子積分、Hartree–Fock初期状態、10万回の総測定、最大8演算子、最終一重項の条件を揃えた。両分子とも6電子6軌道である。各系・各手法10回、計40回の独立した回路構成を実施した。表は試行平均。誤差は同じハミルトニアンの完全CIに対する値で、全て雑音なしのシミュレーションである。','',
        '| 系 | 回路の構成法 | 誤差（mHa） | 最終行列式数 | 一重項次元 | 総CNOT適用回数 | 最終回路のCNOT数 |',
        '|---|---|---:|---:|---:|---:|---:|',*table,'']
    for g in analysis['comparisons']:
        lines.append('{}のRAACSからADAPTを引いた平均エネルギー差は {:+.3f} mHa（個別95%ブートストラップ区間 {:+.3f}～{:+.3f}、2比較のHolm補正p={:.4g}）。'.format(g['case'],g['mean_difference_mHa'],g['bootstrap95_low_mHa'],g['bootstrap95_high_mHa'],g['Holm_p']))
        lines.append('')
    lines.extend(['ADAPT側は原論文のPauli演算子集合、交換子による順位付け、解析的な角度、エネルギー変化による停止を使用した。両手法の探索と最終評価を、占有配置をスピン補完した最大128行列式に揃えた。RAACSは1回路のWγ/C。ADAPTは1段階516回、RAACSは最大8候補に各64回と初期32回を配分した。いずれも探索上限4,128回で、未使用分を独立な最終測定に回した。実際のCI空間次元、回路深さ、実行時間、CNOT総数は手法ごとに変わる。','',
        '測定の再生成と、保存したハミルトニアンとスピン演算子による全40最終エネルギーの独立計算を行った。ADAPTの採用演算子について交換子と最適角を別の行列表現から検算した。CNOTは全結合の論理コンパイル後の値である。この比較で評価したのは共通条件に合わせた両手法であり、原論文の到達精度、実機での優劣、同じCNOT予算での優劣は別途評価を要する。','',
        '[ADAPT-QSCI原論文](https://arxiv.org/html/2311.01105v2) ／ [実験条件](protocol.json) ／ [精度と検定](analysis.json) ／ [ゲート数と検算](resource-audit.json)'])
    (BASE/'直接比較.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':
    main()
