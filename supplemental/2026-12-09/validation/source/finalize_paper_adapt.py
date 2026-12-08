"""Record completed evidence without closing remaining research requirements."""
import hashlib,json
from qualification import ROOT,OUTPUT,write

def main():
    base=OUTPUT/'adapt-paper-reproduction'
    for rel in ('analysis/audit.json','stop-diagnostic/analysis/audit.json','inputs/orbital-rotation-diagnostic.json'):
        assert json.loads((base/rel).read_text())['status']=='PASSED'
    assert json.loads((base/'terminal.json').read_text())['failed']==0
    status=json.loads((OUTPUT/'requirements-status.json').read_text())
    status['completed_batches']['ADAPT_paper_settings_noiseless']=70
    status['additional_diagnostics'].update(ADAPT_paper_engineering_pilots=3,ADAPT_paper_continuation_sources=70,
        ADAPT_paper_extra_updates=700,ADAPT_paper_fixed_state_readouts=700,ADAPT_paper_fixed_support_singlet_readouts=70)
    for r in status['requirements']:
        new=[]
        if r['id']==1:new=['adapt-paper-reproduction/inputs/orbital-rotation-diagnostic.json','adapt-paper-reproduction/stop-diagnostic/analysis/spin-diagnostic.csv']
        if r['id']==2:new=['adapt-paper-reproduction/stop-diagnostic/analysis/audit.json']
        if r['id']==6:
            new=['adapt-paper-reproduction/analysis/audit.json','adapt-paper-reproduction/analysis/findings.txt','adapt-paper-reproduction/stop-diagnostic/analysis/audit.json']
            r['remaining']=[x for x in r['remaining'] if x!='ADAPT-QSCIの原論文の数値例の再現確認']
            note='ADAPT-QSCI原論文設定の雑音なし70試行と実装検証は完了。原図の厳密な数値一致・著者の軌道/乱数は未確認。RAACSとの共通スピン・軌道・総測定予算比較へ接続する。'
            if note not in r['remaining']:r['remaining'].insert(0,note)
        for e in new:
            if e not in r['evidence']:r['evidence'].append(e)
    status['next_priority']=['QRE全体との直接比較と、同じ古典計算予算での回路提案の追加効果',
        '既存法と軌道・スピン・総測定予算を揃えた比較の拡張','未使用の分子条件での確認',
        '大系の独立参照値と新しい構成試行','D128・K1・全候補での選択基準の確認']
    note='ADAPT原論文設定の70試行を完了。追加10回の継続700更新と固定回路700再測定は同じ70軌跡の診断であり、新しい独立構成試行とは数えない。原法はS=0を強制しないため、原出力と共通スピン条件の改変版を区別する。'
    if note not in status['scope_notes']:status['scope_notes'].append(note)
    status['goal_complete']=False;write(OUTPUT/'requirements-status.json',status)
    path=OUTPUT/'novelty-assessment.txt';text=path.read_text()
    marker='12. ADAPT-QSCI原論文設定の70試行と停止・軌道・スピンの診断'
    if marker not in text:
        text+='\n'+marker+'\n'
        text+='原論文の雑音なし条件でH4/H6とN2の5構造を各10試行実行し、1611段階・約151万個の全演算子勾配・測定記録・エネルギー・費用を検算した。原著者の軌道・乱数は未取得であり、原図の完全な再現とは呼ばない。H4平均0.142 mHa、H6平均1.591 mHa。全70軌跡をあと10回更新する診断ではH6の9/10試行が固定回路の再測定より改善する一方、H4は6/10で悪化した。停止規則だけで精度収束を保証しない。N2 2.0 Åの原出力平均2.095 mHaは、同じ観測配置内でS=0を課すと13.814 mHaになる。また同じ活性空間でも軌道回転によって配置切捨て誤差が大きく変わることを積分の変換まで検証した。これらは既存法との比較条件を揃える必要性を補強し、RAACSの優位性や新規性を新たに示した結果ではない。詳細はadapt-paper-reproduction/analysis/findings.txt。研究目標全体は未完了。\n'
        path.write_text(text)
    plan=OUTPUT/'remaining-experiments-detailed.txt';text=plan.read_text()
    note='最新追記（ADAPT原論文設定）：雑音なし70試行と全段階の実装検証を完了。停止後10回の追加更新・固定回路対照・スピン診断も完了。原図の厳密一致とは区別し、次はQRE全体および共通資源での比較へ進む。詳細はadapt-paper-reproduction/analysis/findings.txt。\n\n'
    if not text.startswith('最新追記（ADAPT原論文設定）'):plan.write_text(note+text)
    snapshot=OUTPUT/'software-adapt-paper-analysis';manifest=[]
    for src in [*ROOT.glob('*.py'),*ROOT.joinpath('native').rglob('*.py'),*ROOT.joinpath('native').rglob('LICENSE*')]:
        if not src.is_file():continue
        dst=snapshot/src.relative_to(ROOT);dst.parent.mkdir(parents=True,exist_ok=True);data=src.read_bytes()
        if dst.exists() and dst.read_bytes()!=data:raise RuntimeError('Frozen analysis source drift')
        dst.write_bytes(data);manifest.append(dict(path=str(dst.relative_to(OUTPUT)),sha256=hashlib.sha256(data).hexdigest()))
    evidence=[]
    for p in sorted(base.rglob('*')):
        if not p.is_file() or p.name in ('completion.json','controller.lock') or '__pycache__' in p.parts:continue
        evidence.append(dict(path=str(p.relative_to(OUTPUT)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    result=dict(status='COMPLETED_SCOPE',scope='Noiseless original-setting ADAPT-QSCI independent execution, continuation and spin/orbital diagnostics',
        full_goal_complete=False,source_manifest=manifest,evidence_manifest=evidence,
        visual_inspection='Both PNG figures inspected: labels legible, no clipped panels; all trials visible',
        claim_limit='Does not establish exact author-data reproduction or RAACS superiority')
    write(base/'completion.json',result)
    for x in manifest+evidence:assert hashlib.sha256((OUTPUT/x['path']).read_bytes()).hexdigest()==x['sha256']
    print(json.dumps(dict(status=result['status'],source_files=len(manifest),evidence_files=len(evidence),full_goal_complete=False)))

if __name__=='__main__':main()
