"""Preserve finite-sampling evidence; retain the full, unfinished research scope."""
import hashlib
import json
from qualification import ROOT,OUTPUT,write
from qre_finite_prepare import BASE,QBASE,CASE


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    audit=json.loads((BASE/'audit.json').read_text());summary=json.loads((BASE/'analysis/summary.json').read_text())
    assert audit['status']=='PASSED' and audit['total_attempted_preparations']==40000000
    for component,source in [('reference-circuit','qre_reference_circuit.py'),('projector-circuit','qre_projector_circuit.py')]:
        record=json.loads((BASE/component/'result.json').read_text());assert record['source_sha256']==sha(ROOT/source)
    assert summary['new_circuit_construction_trials']==0
    status=json.loads((OUTPUT/'requirements-status.json').read_text())
    status['additional_diagnostics'].update(QRE_finite_sampling_trajectories=40,QRE_finite_cumulative_readouts=120,
        QRE_finite_unique_model_attempts=40000000,QRE_finite_new_constructions=0,QRE_verified_circuit_components=2)
    for req in status['requirements']:
        if req['id'] in (5,6,7):
            for name in ('qre-finite-sampling-v1/audit.json','qre-finite-sampling-v1/analysis/findings.txt'):
                if name not in req['evidence']:req['evidence'].append(name)
        if req['id']==6:
            note='QRE有限測定と射影有無は40標本系列・120累積評価点で検算済み。理想参照状態の固定回路であり、RAACSとの共通初期状態・総費用比較、最適化した近似準備と実機回路の再現は未完了。'
            if note not in req['remaining']:req['remaining'].insert(0,note)
    status['next_priority']=[
        '反復する古典配置選択を実装・独立検算し、RAACS追加と同じ初期CI・最終次元で費用対精度を比較する',
        'W・占有条件の重み・資源項をD128/K1/全候補で確認し、初期状態を揃えた既存法比較へ進む',
        '未使用分子、N2・Fe2S2の独立参照と新しい回路構成を検証する',
        '実機主張に必要な近似状態準備、結合制約、雑音を検証する']
    note='QRE有限測定40系列・120点・4000万モデル試行を検算。射影の平均改善は1万回1.039mHa、10万回−0.257mHa（95%区間は0を含む）、100万回1.587mHa。固定回路の測定診断であり、RAACSの新規性や総費用優位の証明ではない。'
    if note not in status['scope_notes']:status['scope_notes'].append(note)
    status['goal_complete']=False;write(OUTPUT/'requirements-status.json',status)
    p=OUTPUT/'novelty-assessment.txt';text=p.read_text();marker='15. QREの有限測定では途中射影の効果が測定予算に依存する'
    if marker not in text:
        text+='\n'+marker+'\n'+note+'\n'
        text+='受理率約0.339の棄却、基準配置への測定、重複を全て費用へ含めた。100万回の射影あり平均誤差54.149mHaは、広い古典候補308934の54.160mHaに近いが、総費用や初期準備を揃えた比較ではない。汎用的な正確参照準備65519CXと射影42CXを検算したが、最小費用や論文の近似実機回路を表す値ではない。今回の結果はQREの構成要素に関する診断であり、RAACS固有の寄与は別途検証する。詳細はqre-finite-sampling-v1/analysis/findings.txt。\n'
        p.write_text(text)
    p=OUTPUT/'remaining-experiments-detailed.txt';text=p.read_text()
    note='最新追記（QRE有限測定）：40標本系列・120点の監査と集計が完了。棄却込み4000万試行、実機0。次は反復古典探索との費用比較と、共通初期状態での比較。有限測定の再実行は不要。詳細はqre-finite-sampling-v1/analysis/findings.txt。\n\n'
    if not text.startswith('最新追記（QRE有限測定）'):p.write_text(note+text)
    snapshot=OUTPUT/'software-qre-finite-v1';sources=[]
    for src in [*ROOT.glob('*.py'),*ROOT.joinpath('native').rglob('*.py'),*ROOT.joinpath('native').rglob('LICENSE*')]:
        if not src.is_file():continue
        dst=snapshot/src.relative_to(ROOT);dst.parent.mkdir(parents=True,exist_ok=True)
        if dst.exists():assert dst.read_bytes()==src.read_bytes(),'Frozen source drift'
        else:dst.write_bytes(src.read_bytes())
        sources.append(dict(path=str(dst.relative_to(OUTPUT)),sha256=sha(dst)))
    evidence=[]
    for p in sorted(BASE.rglob('*')):
        if not p.is_file() or p.name=='completion.json' or '__pycache__' in p.parts:continue
        evidence.append(dict(path=str(p.relative_to(OUTPUT)),sha256=sha(p)))
    upstream=[]
    for p in (QBASE/'completion.json',QBASE/'inputs'/CASE/'physical.json',QBASE/'baseline'/CASE/'baseline.npz',
              QBASE/'selection-v2'/CASE/'pools.npz',QBASE/'audit-only-FCI'/CASE/'result.json'):
        upstream.append(dict(path=str(p.relative_to(OUTPUT)),sha256=sha(p)))
    result=dict(status='COMPLETED_SCOPE',full_goal_complete=False,scope='Ideal finiteQRE projection ablation and component circuit verification',
        independent_sampling_trajectories=40,cumulative_readouts=120,new_constructions=0,total_unique_model_attempts=40000000,
        actual_QPU_shots=0,source_manifest=sources,evidence_manifest=evidence,upstream_manifest=upstream,
        visual_inspection='Two-panel exported figure inspected; axis labels, uncertainty bars and footnote legible',
        previous_goal_turn='User-requested experimental plan; no new experiment executed in that turn',
        this_turn_progress='Independent audit, statistics, source/evidence preservation and revised research assessment')
    write(BASE/'completion.json',result)
    for row in sources+evidence+upstream:assert sha(OUTPUT/row['path'])==row['sha256']
    print(json.dumps(dict(status=result['status'],sources=len(sources),evidence=len(evidence),upstream=len(upstream),full_goal_complete=False)))


if __name__=='__main__':main()
