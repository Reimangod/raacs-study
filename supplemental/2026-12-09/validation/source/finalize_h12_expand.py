"""Preserve controlled proposal and budget evidence without expanding claims."""
import json
from qualification import ROOT,OUTPUT,write
from h12_expand_compare import BASE,PBASE,RBASE,sha


def main():
    audit=json.loads((BASE/'audit.json').read_text());budget=json.loads((BASE/'budget-extension/audit.json').read_text())
    summary=json.loads((BASE/'analysis/summary.json').read_text())
    repair=json.loads((BASE/'budget-coverage-repair-v1/audit.json').read_text());assert repair['status']=='PASSED'
    assert audit['status']==budget['status']=='PASSED'
    assert audit['proposal_conditions']==60 and audit['independently_rechecked_energies']==180
    assert json.loads((BASE/'asci-redundancy.json').read_text())['context_source_checks']==369
    status=json.loads((OUTPUT/'requirements-status.json').read_text())
    status['additional_diagnostics'].update(H12_expand_reused_source_constructions=20,H12_expand_proposal_conditions=60,
        H12_expand_intermediate_and_final_CI_states=180,H12_expand_budget_continuation_states=budget['independently_rechecked_states'],
        H12_expand_classical_timing_repetitions=3,H12_expand_ASCI_redundancy_checks=369,H12_expand_new_model_shots=0)
    status['additional_diagnostics'].update(H12_expand_budget_coverage_repaired_sources=len(repair['repaired_sources']),H12_expand_budget_coverage_repair_states=repair['states'])
    for req in status['requirements']:
        if req['id'] in (2,5,6):
            for name in ('h12-expand-compare-v1/audit.json','h12-expand-compare-v1/budget-extension/audit.json','h12-expand-compare-v1/budget-coverage-repair-v1/audit.json','h12-expand-compare-v1/analysis/findings.txt'):
                if name not in req['evidence']:req['evidence'].append(name)
        if req['id']==5:
            note='既存20RAACS構成の提案を、配置群の数・大きさを揃えた古典／無作為対照と追加・対角化・圧縮で比較し、併用側も反復継続した。過去の構成CPUを算入した30/60/100秒評価を完了。新規全手順を同じ実行条件で測る比較、最適化古典実装、他分子への一般化は未完了。'
            if note not in req['remaining']:req['remaining'].insert(0,note)
    cost100=[r for r in summary['budget_stats'] if r['budget_CPU_seconds']==100]
    contrast=next(r for r in summary['paired_contrasts'] if r['other']=='classical')['RAACS_gain_mHa']
    note=f"配置群を揃えた追加・対角化比較では、RAACSの古典提案に対する平均改善{contrast['mean']:.6f}mHa、95%区間{contrast['mean_bootstrap95']}。"
    for r in cost100:note+=f"100CPU秒・{r['cost_scheme']}の古典計時中央値に対する平均改善{r['improvement_over_pure_median_mHa']['mean']:.6f}mHa。"
    note+='一次評価は構成CPUのみを算入し、検算を含む全プロセスCPUは工程上の感度分析とした。安い費用算入で100秒まで計算していなかった2系列を追加継続し、修正前の集計も未確定資料として保存した。保存済み構成費用を使う事後集計であり、同時条件の全手順再実行やQPU費用比較ではない。'
    if note not in status['scope_notes']:status['scope_notes'].append(note)
    status['next_priority']=[
        'D128・K1・全演算子候補で選択基準の効果を確認し、RAACS固有の式と共同選択の寄与を分離する',
        '保存済み構成費用の集計を、共通初期状態からの新規構成と単一の実行条件での計時に広げる。最適化古典法も検討する',
        '未使用分子、N2・Fe2S2の独立参照と新しい回路構成を検証する',
        '必要な実機主張に限り、近似状態準備・結合制約・雑音を確認する']
    status['goal_complete']=False;write(OUTPUT/'requirements-status.json',status)
    p=OUTPUT/'novelty-assessment.txt';text=p.read_text();marker='17. 配置追加の採用規則と、構成費用を含む反復比較'
    if marker not in text:
        text+='\n'+marker+'\n'+note+'\n'
        text+='全直接結合候補に一次の係数推定を使い、ゼロ得点を除外する条件では、追加した候補が候補外であるほど選択に寄与しない。9状態×41提案集合で独立作用と整合することを確認し、量子提案一般の無効性とは区別した。配置追加を含む空間の対角化、保護基準を残す20000配置への圧縮、共通の古典更新を実施した。古典・無作為対照は配置群の大きさごとの個数を一致させた。RAACS併用側にも100秒までの古典更新を許し、予算超過の完了結果を遡って使わない。古典計時3回は独立3実験ではない。初期状態・提案規則・総費用をすべて揃えた原法比較、未使用条件での性能、量子優位性は引き続き未確定。詳細はh12-expand-compare-v1/analysis/findings.txt。\n'
        p.write_text(text)
    p=OUTPUT/'remaining-experiments-detailed.txt';text=p.read_text()
    note='最新追記（配置追加と反復費用）：既存RAACS20構成を用いた60追加条件、共通更新、RAACS側の反復継続、古典計時3回を検算した。30/60/100CPU秒は過去の構成時間を含む事後集計であり、新規全手順の厳密な同時条件比較とは区別する。次はD128/K1/全候補の選択規則と未使用条件を優先。詳細はh12-expand-compare-v1/analysis/findings.txt。\n\n'
    if not text.startswith('最新追記（配置追加と反復費用）'):p.write_text(note+text)
    snapshot=OUTPUT/'software-h12-expand-v1';sources=[]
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
    upstream=[dict(path=str(p.relative_to(OUTPUT)),sha256=sha(p)) for p in (PBASE/'completion.json',RBASE/'terminal.json',PBASE/'rounds/1/state.npz')]
    result=dict(status='COMPLETED_SCOPE',full_goal_complete=False,reused_sources=20,new_constructions=0,
        proposal_conditions=60,CI_stage_states=180,budget_continuation_states=budget['independently_rechecked_states'],
        coverage_repair_states=repair['states'],coverage_repair_sources=repair['repaired_sources'],
        new_model_shots=0,actual_QPU_shots=0,source_manifest=sources,evidence_manifest=evidence,upstream_manifest=upstream,
        visual_inspection='Both panels and cost caveats viewed; final-D error and timing ranges legible',
        previous_goal_turn='Progress: finite QRE audit and iterative classical pilot completed',
        this_turn='Proposal-source controls and continued-search CPU-accounting comparison; full research goal remains active')
    write(BASE/'completion.json',result)
    for row in sources+evidence+upstream:assert sha(OUTPUT/row['path'])==row['sha256']
    print(json.dumps(dict(status=result['status'],sources=len(sources),evidence=len(evidence),full_goal_complete=False)))


if __name__=='__main__':main()
