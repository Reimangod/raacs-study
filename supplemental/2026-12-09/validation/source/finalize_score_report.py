"""Save the new evidence, preserve previous scope, and keep unresolved work open."""
from pathlib import Path
import json,hashlib,shutil,html,csv

BASE=Path('/LOCAL_CHECKOUT')
OUT=BASE/'outputs/raacs-validation-2026-12-01';WORK=BASE/'work/raacs-validation-20261201'

def main():
    score=OUT/'score-search-v1/analysis';inc=OUT/'incremental-proposals-v1'
    assert json.loads((score/'audit.json').read_text())['registered_trials']==640
    assert json.loads((inc/'audit.json').read_text())['status']=='COMPLETED'
    frozen=OUT/'software-score-search-analysis'
    if frozen.exists():raise RuntimeError('Already frozen')
    manifest=[]
    for src in sorted(WORK.rglob('*')):
        if not src.is_file() or not (src.suffix=='.py' or src.name.startswith('LICENSE')):continue
        dst=frozen/src.relative_to(WORK);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
        manifest.append(dict(path=str(dst.relative_to(frozen)),sha256=hashlib.sha256(dst.read_bytes()).hexdigest()))
    (frozen/'manifest.json').write_text(json.dumps(dict(files=manifest),indent=2)+'\n')
    statusfile=OUT/'requirements-status.json';shutil.copy2(statusfile,OUT/'requirements-status-before-score-search.json')
    s=json.loads(statusfile.read_text());s['completed_batches']['score_search_v1_RAACS']=640
    s['additional_diagnostics'].update(incremental_proposal_sources=20,incremental_proposal_readouts=1440,
        incremental_independent_CI_checks=150,score_target_scope_correlated_contexts=58)
    for r in s['requirements']:
        if r['id']==4:
            r['evidence'].extend(['score-search-v1/analysis/audit.json','score-search-v1-qualification.json','score-search-v1/target-scope-diagnostic.json'])
            r['remaining']=['D64・K4・2系の全探索比較は640試行で完了。D128以上・K1・未使用条件での確認は未実施','HCI型の事前選別を外した全演算子候補での対照','gamma=0の演算子採用が実際に生じる条件での正値制限の効果（今回の制限除去群では0件）']
        if r['id']==5:
            r['evidence'].extend(['incremental-proposals-v1/audit.json','incremental-proposals-v1/summary.csv'])
            r['remaining'].append('固定基準への増分効果は保存済み20回路で診断済み。基準からの新しい回路構成・大系・同じ古典実時間予算での確認が必要')
        if r['id']==6:
            r['evidence'].extend(['score-search-v1/method-comparison.txt','public-priority-audit.json'])
            r['remaining'].append('2026年10月31日のリリース記録は確認したが、本文は非公開準備と説明しており、当時の公開時点を確定できていない')
    s['scope_notes'].append('score-search-v1は新規640構成試行を完了。97,920件の測定記録を予算台帳と照合。incremental-proposals-v1の1440後処理件数は新規構成試行ではない。全てCPUシミュレーション。')
    s['next_priority']=['既存法の原設定再現とQRE全体との直接比較','未使用の分子条件での確認','大系の独立参照値と新しい構成試行','大系で同じ古典計算予算を課した増分効果','D128・K1・全候補での選択基準の確認']
    s['goal_complete']=False;statusfile.write_text(json.dumps(s,ensure_ascii=False,indent=2)+'\n')
    plan=OUT/'remaining-experiments-detailed.txt';shutil.copy2(plan,OUT/'remaining-experiments-before-score-search.txt')
    note='最新の進捗追記：優先1のD64・K4・既存2系は640構成試行で終了。優先2の固定基準への増分効果は保存済み20回路・1440後処理で診断済み。D128/K1/全候補、既存法全体、未使用条件、大系での検証は未完了。以下は元の設計を保存したもので、全項目が未着手という意味ではない。結果はscore-search-v1/analysis/findings.txtとincremental-proposals-v1/findings.txtを参照。\n\n'
    plan.write_text(note+plan.read_text())
    with (OUT/'novelty-assessment.txt').open('a') as f:
        f.write('\n11. 選択基準640試行と古典候補への増分効果\n全項を含む式はBeH2の一条件では残差のみ・CI勾配を改善したが、H6の候補評価64回では残差のみより平均54.734 mHa悪化した。Holm補正後にも差が残る。資源項には総CNOT適用回数を減らす傾向があり、精度と分けて評価する。固定基準への測定配置の追加効果は、古典候補を128個に制限したH6では現れたが、全178個を列挙すると消えた。詳細はscore-search-v1/analysis/findings.txt、incremental-proposals-v1/findings.txt。公開履歴はpublic-priority-audit.json：リリース日時は確認したが、その本文が非公開準備と説明するため、QREより前の公開は未確定。研究全体は未完了。\n')
    header='<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RAACS追加実験：選択基準と古典対照</title><style>body{max-width:1150px;margin:40px auto;padding:0 24px;font:17px/1.8 sans-serif;color:#17212b}img{width:100%;height:auto}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:inherit}a{color:#134eac}</style>'
    page=header+'<h1>RAACS追加実験：選択基準と古典対照</h1><p>640件の新しい構成試行と、20件の既存回路による1440件の後処理診断。全体の研究目標は未完了。</p><p><a href="summary.csv">全32条件の集計</a> · <a href="contrasts.csv">事前指定の28比較</a> · <a href="audit.json">監査記録</a> · <a href="../../incremental-proposals-v1/summary.csv">古典候補への追加効果</a> · <a href="../../remaining-experiments-detailed.txt">残る実験計画</a></p>'
    page+='<img src="score-ablation.png" alt="選択基準8種類の全640試行"><pre>'+html.escape((score/'findings.txt').read_text())+'</pre>'
    page+='<img src="../../incremental-proposals-v1/incremental-H6-D64.png" alt="古典候補の数を変えた追加効果"><pre>'+html.escape((inc/'findings.txt').read_text())+'</pre></html>'
    (score/'report.html').write_text(page)
    for file in manifest:assert hashlib.sha256((frozen/file['path']).read_bytes()).hexdigest()==file['sha256']
    assert len(s['requirements'])==8 and not s['goal_complete']
    print(json.dumps(dict(status='RECORDED',new_trials=640,posthoc_readouts=1440,frozen_files=len(manifest),goal_complete=False)))

if __name__=='__main__':main()
