"""Record completed evidence without marking the full research goal complete."""
from pathlib import Path
import json,hashlib,shutil,html

BASE=Path('/LOCAL_CHECKOUT')
OUT=BASE/'outputs/raacs-validation-2026-12-01'
WORK=BASE/'work/raacs-validation-20261201'
snapshot=OUT/'software-bank-budget-analysis'
if snapshot.exists(): raise RuntimeError('Analysis snapshot already exists')
snapshot.mkdir()
manifest=[]
for src in sorted(WORK.rglob('*')):
    if not src.is_file() or not (src.suffix=='.py' or src.name.startswith('LICENSE')): continue
    rel=src.relative_to(WORK);dst=snapshot/rel;dst.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(src,dst);manifest.append(dict(path=str(rel),sha256=hashlib.sha256(dst.read_bytes()).hexdigest()))
(snapshot/'manifest.json').write_text(json.dumps(dict(files=manifest),indent=2)+'\n')
status_path=OUT/'requirements-status.json'
shutil.copy2(status_path,OUT/'requirements-status-before-bank-budget.json')
status=json.loads(status_path.read_text())
status['completed_batches'].update(bank_budget_RAACS_trial_groups=200,modified_ADAPT_spin_budget=20,classical_spin_budget_conditions=32)
status['additional_diagnostics'].update(bank_budget_individual_constructions=380,common_spin_budget_existing_sources=80,common_spin_budget_existing_readouts=640,independent_classical_D64_checks=8)
status['next_priority']=['広いCI空間での選択基準の各項の探索全体での比較','古典候補への回路由来配置の増分効果','既存法の原設定再現とQRE全体との直接比較','候補予算を変えた回路数比較','未使用の分子条件での確認','大系の参照値と新しい構成試行']
for req in status['requirements']:
    if req['id'] in (1,2,3,5,6): req['evidence'].append('bank-budget/analysis/audit.json')
    if req['id']==1: req['evidence'].append('classical-spin-budget/independent-check.json')
    if req['id']==2:
        req['remaining']=['共通のスピン補完・D64上限は2系で実施済み。実際の次元と一重項次元を含む費用対精度の比較','大きな系・未使用条件への一般化']
        req['evidence'].append('spin-budget-crossreadout/audit.json')
    if req['id']==3:
        req['remaining']=['総候補評価数64/128/256/512の費用対精度の比較','D128以上と未使用条件での確認','共同選択と独立構成の差の一般化']
    if req['id']==5: req['evidence'].extend(['classical-spin-budget/results.json','classical-spin-budget/independent-check.json'])
    if req['id']==6:
        req['evidence'].append('spin-cmp-literature-update.txt')
        req['remaining']=[r for r in req['remaining'] if not r.startswith('DF-SQDの関連本文')]+['DF-SQD、spin-adapted SqDRIFT、QSCI-CMPの対象本文は確認済み。残る関連研究と必要な全手法比較は未完了']
status['scope_notes'].append('bank-budgetは新規220試行群（内部380構成）を完了。共通のスピン補完後D64上限であり、全試行が同じ実次元ではない。既存回路の後処理80件と古典32条件を独立な構成反復として数えない。')
status['goal_complete']=False
status_path.write_text(json.dumps(status,ensure_ascii=False,indent=2)+'\n')
nov=OUT/'novelty-assessment.txt'
with nov.open('a') as f:
    f.write('\n10. スピン補完後のD64上限、共同選択と独立構成（追加結果）\n新規220試行群、古典32条件、既存80回路の共通後処理を完了。BeH2では共同K4の条件付き改善があるが、H6では確認できず、候補評価数64ではK4がK1より悪化。古典EN対照はBeH2で37行列式・参照値一致、H6で64行列式・5.94 mHa。既存ADAPT回路は同じ最終D64上限でH6約6.05 mHa。詳細と限定条件はbank-budget/analysis/findings.txt。第8節の抄録のみという記載は当時の読了範囲であり、DF-SQDとspin-adapted SqDRIFTはその後対象本文まで確認した。未実施計画はremaining-experiments-detailed.txt。全体は未完了。\n')
findings=(OUT/'bank-budget/analysis/findings.txt').read_text()
page='''<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RAACS追加実験：回路選択と共通CI予算</title><style>body{max-width:1100px;margin:40px auto;padding:0 24px;font:17px/1.8 sans-serif;color:#17212b}img{width:100%;height:auto}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:inherit}a{color:#134eac}</style><h1>RAACS追加実験：回路選択と共通CI予算</h1><p>小さい2系での探索的な比較。研究目標全体は未完了。</p><p><a href="../../remaining-experiments-detailed.txt">残る追加実験の詳細計画</a> · <a href="summary.csv">全条件CSV</a> · <a href="audit.json">監査記録</a> · <a href="../../classical-spin-budget/independent-check.json">古典計算の独立検算</a></p><img src="joint-independent-D64.png" alt="共同選択と独立構成の比較"><img src="common-spin-budget-methods.png" alt="共通のスピン補完後64行列式上限での比較"><pre>'''+html.escape(findings)+'</pre></html>'
(OUT/'bank-budget/analysis/report.html').write_text(page)
assert len(json.loads((OUT/'bank-budget/terminal.json').read_text())['records'])==220
assert json.loads((OUT/'classical-spin-budget/independent-check.json').read_text())['status']=='PASSED'
assert len(status['requirements'])==8 and not status['goal_complete']
for r in manifest: assert hashlib.sha256((snapshot/r['path']).read_bytes()).hexdigest()==r['sha256']
print(json.dumps(dict(status='RECORDED',snapshot_files=len(manifest),requirements=8,goal_complete=False),ensure_ascii=False))
