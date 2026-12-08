"""Freeze the classical pilot and update, without completing the research goal."""
import hashlib
import json
import numpy as np
from qualification import ROOT,OUTPUT,write
from h12_iterative_classical_pilot import BASE,QBASE,CASE,sha


def main():
    audit=json.loads((BASE/'audit.json').read_text());assert audit['status']=='PASSED'
    result=json.loads((BASE/'result.json').read_text());summary=json.loads((BASE/'analysis/summary.json').read_text())
    assert len(result['rounds'])==audit['rounds']==9
    seen={}
    for r in result['rounds']:
        with np.load(BASE/'rounds'/str(r['step'])/'state.npz') as z:
            seen[hashlib.sha256(z['ids'].tobytes()).hexdigest()]=r['step']
    cycle=json.loads((BASE/'rounds/10/cycle.json').read_text());assert cycle['selected_sha256'] in seen
    assert cycle['algorithm_CPU_seconds']==result['algorithm_CPU_seconds']
    write(BASE/'stop-audit.json',dict(status='PASSED',stop=result['stop'],repeated_selected_round=seen[cycle['selected_sha256']],
        next_proposal_round=10,global_convergence_claim=False))
    status=json.loads((OUTPUT/'requirements-status.json').read_text())
    status['additional_diagnostics'].update(H12_iterative_classical_pilot_trajectories=1,
        H12_iterative_classical_completed_CI_rounds=9,H12_iterative_classical_cycle_detection_proposals=1)
    for req in status['requirements']:
        if req['id'] in (5,6):
            for name in ('h12-iterative-classical-pilot-v1/audit.json','h12-iterative-classical-pilot-v1/analysis/findings.txt'):
                if name not in req['evidence']:req['evidence'].append(name)
        if req['id']==5:
            note='保護空間14463・最終20000でASCI型の反復古典対照を1系列検算済み。古典のみで誤差48.438mHa。最適化済み古典法とRAACS併用の共通時間予算比較は未完了。'
            if note not in req['remaining']:req['remaining'].insert(0,note)
    status['next_priority'][0]='検算済み反復古典対照とRAACS併用を、同じ初期CI・最終次元・古典CPU予算で比較する。まず探索元配置の上限と候補評価費用を調べ、量子側の全構成・測定費用も記録する。'
    note='反復古典対照の予備実験1系列・9CI更新を完了。最終20000配置の誤差48.438mHa、理想QRE併用の一回選択53.243mHaを下回った。QREが選んだ初期直接残差ゼロの固有360配置を、古典反復2回目で全て回収した。総費用を揃えた優劣や原法ASCIの性能を意味しない。'
    if note not in status['scope_notes']:status['scope_notes'].append(note)
    status['goal_complete']=False;write(OUTPUT/'requirements-status.json',status)
    p=OUTPUT/'novelty-assessment.txt';text=p.read_text();marker='16. 反復古典対照は、QREの一回選択を超える配置を見つけた'
    if marker not in text:
        text+='\n'+marker+'\n'+note+'\n'
        text+='同じH12・軌道・保護空間を使い、既存係数と外部の一次摂動係数を比較するASCI型の配置選択を反復した。最良値までの追加探索・CI CPUは97.648秒であり、共通基準準備・独立検算は別計上。第一回の66.452mHaから改善し、候補308934の一回CEN2選択54.160mHaも下回った。古典側に量子提案やFCI係数を渡していない。QREの360配置を全て回収した事実は、この系で初期残差がゼロであることだけでは古典反復による発見の困難さを示せないことを意味する。基準保護・配置群の二乗和という改変、単一構造、非最適化実装、異なる反復・総費用という制限があり、一般的な古典優位や量子法の無価値は結論しない。RAACSに要求する比較基準を、一回の古典候補選択から反復する対照へ更新する。一次資料ASCI: https://arxiv.org/abs/1603.02686 。詳細はh12-iterative-classical-pilot-v1/analysis/findings.txt。\n'
        p.write_text(text)
    p=OUTPUT/'remaining-experiments-detailed.txt';text=p.read_text()
    note='最新追記（反復古典対照）：ASCI型の保護空間付き反復選択をH12で1系列・9回検算。誤差48.438mHa、QREの初期残差ゼロ360配置を2回目で全て回収。次はRAACS併用との同じ古典時間予算での比較。詳細はh12-iterative-classical-pilot-v1/analysis/findings.txt。\n\n'
    if not text.startswith('最新追記（反復古典対照）'):p.write_text(note+text)
    snapshot=OUTPUT/'software-h12-iterative-pilot-v1';sources=[]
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
    for p in (QBASE/'baseline'/CASE/'baseline.npz',QBASE/'inputs'/CASE/'physical.json',QBASE/'audit-only-FCI'/CASE/'result.json',
              QBASE/'selection-v2'/CASE/'union-CEN2.npz',QBASE/'selection-v2'/CASE/'pools.npz'):
        upstream.append(dict(path=str(p.relative_to(OUTPUT)),sha256=sha(p)))
    manifest=dict(status='COMPLETED_PILOT_SCOPE',full_goal_complete=False,independent_trajectories=1,completed_CI_rounds=9,
        source_manifest=sources,evidence_manifest=evidence,upstream_manifest=upstream,actual_QPU_shots=0,
        visual_inspection='Iteration figure viewed; labels and cost exclusions legible',
        limit='Not common total-time comparison or optimizedASCI implementation; singleH12geometry')
    write(BASE/'completion.json',manifest)
    for row in sources+evidence+upstream:assert sha(OUTPUT/row['path'])==row['sha256']
    print(json.dumps(dict(status=manifest['status'],sources=len(sources),evidence=len(evidence),repeated_round=seen[cycle['selected_sha256']],full_goal_complete=False)))


if __name__=='__main__':main()
