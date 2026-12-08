"""Freeze this experimental scope while retaining all eight research requirements."""
import hashlib
import json
import shutil
from qualification import ROOT,OUTPUT,write
from h12_proposal_comparison import BASE
from h12_raacs_proposals import BASE as RBASE
from qre_classical_pool_controls import BASE as CBASE
from h12_rich_classical import BASE as XBASE


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    audit=json.loads((BASE/'audit.json').read_text());assert audit['status']=='PASSED'
    assert audit['new_constructions']==40 and audit['rich_classical_postprocessing_conditions']==40
    assert json.loads((BASE/'terminal.json').read_text())['completed']==60
    summary=json.loads((BASE/'analysis/summary.json').read_text())
    assert summary['successful_construction_trials']==40
    # The filesystem compression was lossless, including all archived evidence.
    storage=[]
    for name in ('storage-compression.json','storage-compression-phases.json','storage-compression-other.json'):
        record=json.loads((OUTPUT/name).read_text())
        for row in record['records']:assert sha(OUTPUT/row['path'])==row['sha256']
        storage.append(dict(report=name,verified_unchanged_files=len(record['records']),
            reclaimed_allocated_bytes=record['reclaimed_allocated_bytes']))
    write(BASE/'storage-preservation-audit.json',dict(status='PASSED',reports=storage))
    status=json.loads((OUTPUT/'requirements-status.json').read_text())
    status['completed_batches']['H12_native_RAACS_new_constructions']=20
    status['completed_batches']['H12_modified_D64_new_constructions']=20
    status['additional_diagnostics'].update(H12_common_proposal_conditions=60,
        H12_rich_classical_conditions=40,H12_classical_pool_final_CI_conditions=12,
        H12_successful_construction_model_shots=4000000,H12_infrastructure_failed_model_shots=audit['failed_infrastructure_model_shots'])
    for req in status['requirements']:
        if req['id'] in (1,2,5,6):
            for item in ('h12-proposal-comparison-v1/audit.json','h12-proposal-comparison-v1/analysis/findings.txt'):
                if item not in req['evidence']:req['evidence'].append(item)
        if req['id']==5:
            req['remaining']=[x for x in req['remaining'] if not x.startswith('固定基準への増分効果は保存済み20回路')]
            note='H12では新規40構成と共通基準への追加、無作為対照、古典候補拡張を検証済み。総実時間・初期状態準備を揃えた対照、他の分子・大系での確認は未実施。'
            if note not in req['remaining']:req['remaining'].insert(0,note)
        if req['id']==6:
            req['remaining']=[x for x in req['remaining'] if not x.startswith('QREはH12・1.8 Å・最終20000配置')]
            note='H12の同じ基準・最終20000配置でRAACSと理想QREの配置提案を比較済み。HF対CAS参照、有限測定対正確な確率という差があり、初期状態・全手順・総費用を揃えた比較は未完了。QRE原論文との数値差も未解決。'
            if note not in req['remaining']:req['remaining'].insert(0,note)
    status['next_priority']=[
        'QREを有限測定にし、途中射影の棄却と初期準備を含めた測定費用を記録する',
        '固定した古典CIに対するRAACSの追加効果を、初期状態と古典探索予算を揃えて確認する',
        'W・占有条件の重み・資源項・共同選択の相違をD128/K1/全候補と未使用条件で検証する',
        'N2・Fe2S2の独立参照値と新しい回路構成、必要な実機・雑音条件を検証する']
    note='H12の新規40構成を完了。60条件の主比較と40条件の広い古典候補への追加は同じ40軌跡の後処理。原実装の改善は古典候補30000では平均5.872mHa、直接結合候補308934では平均0.025mHa（平均95%区間は0を含む）。原法全体の優位性・量子優位性を主張しない。'
    if note not in status['scope_notes']:status['scope_notes'].append(note)
    status['storage_state']=dict(free_bytes=shutil.disk_usage(OUTPUT).free,
        note='Own completed evidence compressed losslessly; native3GiBfloor unchanged. Parallel memory pressure coincided with renewed shortage; final source recovery was sequential.')
    status['goal_complete']=False;write(OUTPUT/'requirements-status.json',status)
    path=OUTPUT/'novelty-assessment.txt';content=path.read_text()
    marker='14. H12の40構成と、古典探索範囲に依存する追加効果'
    if marker not in content:
        s=summary['proposal_summaries'];r=summary['rich_classical_summaries']
        content+='\n'+marker+'\n'
        content+=(f"同一H12・最終20000配置で、新規HF初期RAACS原実装20試行とD64改変版20試行を比較した。"
            f"古典30000候補へのCEN2共通追加は原実装平均{s['native-B4']['mean_improvement_mHa']:.6f}mHa、"
            f"D64版{s['modified-D64']['mean_improvement_mHa']:.6f}mHa。配置群の大きさと数を揃えた無作為対照は0。"
            f"直接結合する全古典候補308934へ追加すると、原実装の平均改善は{r['native-B4']['mean_improvement_mHa']:.6f}mHa、"
            f"95%区間{r['native-B4']['bootstrap_mean_95_interval_mHa']}で0を含み、D64版は全20試行で同じ候補集合になった。"
            "QREとの40.100mHaの差も、古典候補を広げると0.917mHaへ縮小した。"
            "これは同じ最終配置数での候補探索範囲の影響であり、同じ総費用の比較ではない。"
            "RAACSの提案には限定された古典候補への追加効果がある一方、十分な古典探索に対する頑健な優位性は未実証。"
            "HF対CAS初期状態の差、有限測定対正確な確率の差を残すため、QREとの差を選択式だけの効果に帰さない。"
            "数式上の相違、公開時点、未使用分子での検証は引き続き必要。詳細はh12-proposal-comparison-v1/analysis/findings.txt。\n")
        path.write_text(content)
    plan=OUTPUT/'remaining-experiments-detailed.txt';content=plan.read_text()
    note='最新追記（H12直接提案比較）：原実装20・D64版20の新規構成、無作為対照、古典候補の拡張と再追加を完了。RAACSの追加効果は古典探索の範囲に強く依存した。次は初期状態と総費用、有限QRE測定を揃える。詳細はh12-proposal-comparison-v1/analysis/findings.txt。\n\n'
    if not content.startswith('最新追記（H12直接提案比較）'):plan.write_text(note+content)
    snapshot=OUTPUT/'software-h12-comparison-v1';sources=[]
    for src in [*ROOT.glob('*.py'),*ROOT.joinpath('native').rglob('*.py'),*ROOT.joinpath('native').rglob('LICENSE*')]:
        if not src.is_file():continue
        dst=snapshot/src.relative_to(ROOT);dst.parent.mkdir(parents=True,exist_ok=True);data=src.read_bytes()
        if dst.exists():assert dst.read_bytes()==data,'Frozen source drift'
        else:dst.write_bytes(data)
        sources.append(dict(path=str(dst.relative_to(OUTPUT)),sha256=sha(dst)))
    evidence=[]
    for folder in (BASE,RBASE,CBASE,XBASE,OUTPUT/'h12-raacs-proposals-v1'):
        for p in sorted(folder.rglob('*')):
            if not p.is_file() or p.name in ('completion.json','controller.lock') or '__pycache__' in p.parts:continue
            evidence.append(dict(path=str(p.relative_to(OUTPUT)),sha256=sha(p)))
    report=dict(status='COMPLETED_SCOPE',full_goal_complete=False,
        scope='40newH12constructions,100reused-sourceproposalconditions,classicalpoolcontrols,independentaudits',
        primary_counts=dict(new_constructions=40,reused_source_postprocessing=100),
        source_manifest=sources,evidence_manifest=evidence,
        actual_QPU_shots=0,failed_infrastructure_model_shots=audit['failed_infrastructure_model_shots'],
        claim_limit='No common-reference or total-resource-matched quantum advantage demonstrated',
        visual_inspection='Two-panel plot inspected after explicit log tick labels; all labels legible')
    write(BASE/'completion.json',report)
    for row in sources+evidence:assert sha(OUTPUT/row['path'])==row['sha256']
    print(json.dumps(dict(status='COMPLETED_SCOPE',sources=len(sources),evidence=len(evidence),full_goal_complete=False)))


if __name__=='__main__':main()
