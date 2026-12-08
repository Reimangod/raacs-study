"""Preserve audited QRE evidence; do not close the larger RAACS research goal."""
import hashlib
import json
from qualification import ROOT, OUTPUT, write


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    base = OUTPUT / 'qre-full-workflow-v1'
    case = 'H12_R1.8'
    read = lambda rel: json.loads((base / rel).read_text())
    audit = read(f'audit/{case}/result.json')
    assert audit['status'] == 'PASSED_IMPLEMENTATION_AUDIT'
    assert audit['exact_published_energy_reproduction'] is False
    assert len(audit['rows']) == 5 and all(r['D'] == 20000 for r in audit['rows'])
    checks = []

    def check(path, expected):
        assert digest(path) == expected, str(path)
        checks.append(str(path.relative_to(OUTPUT if path.is_relative_to(OUTPUT) else ROOT)))

    for name, expected in read('math-qualification.json')['software'].items():
        check(ROOT / name, expected)
    check(ROOT / 'qre_candidate_selection.py', read('packing-qualification.json')['source_sha256'])
    physical = read(f'inputs/{case}/physical.json')
    for name, expected in physical['artifact_hashes'].items():
        check(base / 'inputs' / case / name, expected)
    for folder, source in [('baseline', 'qre_baseline.py'),
                           ('tabulated-transport', 'qre_tabulated_transport.py'),
                           ('generator-ranking', 'qre_rank_generators.py')]:
        record = read(f'{folder}/{case}/result.json')
        check(ROOT / source, record['source_sha256'])
        if 'physical_sha256' in record:
            check(base / 'inputs' / case / 'physical.json', record['physical_sha256'])
        if 'baseline_sha256' in record:
            check(base / 'baseline' / case / 'baseline.npz', record['baseline_sha256'])
        if 'state_sha256' in record:
            check(base / 'tabulated-transport' / case / 'state.npz', record['state_sha256'])
    protocol = read(f'selection-v2/{case}/protocol.json')
    check(ROOT / 'qre_candidate_selection.py', protocol['source_sha256'])
    check(base / 'baseline' / case / 'baseline.npz', protocol['baseline_source_sha256'])
    check(base / 'tabulated-transport' / case / 'state.npz', protocol['state_source_sha256'])
    failed = read(f'selection/{case}/protocol.json')
    check(base / 'selection' / case / 'attempt-v1-source.py', failed['source_sha256'])
    assert read(f'selection/{case}/failure.json')['status'].startswith('FAILED')
    write(base / 'provenance-check.json', dict(status='PASSED', checked=checks,
        scope='Stored input, reference, baseline, transport, selection, and qualification hashes; initial failed selection source preserved'))

    status = json.loads((OUTPUT / 'requirements-status.json').read_text())
    status['completed_batches']['QRE_original_size_ideal_geometries'] = 1
    status['additional_diagnostics'].update(QRE_final_CI_conditions=5,
        QRE_final_conditions_are_independent_trials=False,
        QRE_ranked_generators=1495, QRE_independent_full_sector_audits=1)
    for req in status['requirements']:
        additions = []
        if req['id'] == 1:
            additions = ['qre-full-workflow-v1/inputs/H12_R1.8/qualification.json',
                         'qre-full-workflow-v1/audit/H12_R1.8/result.json']
        if req['id'] in (5, 6):
            additions = ['qre-full-workflow-v1/analysis/findings.txt',
                         'qre-full-workflow-v1/audit/H12_R1.8/result.json']
        if req['id'] == 6:
            req['remaining'] = [x for x in req['remaining'] if x != 'QREとの直接数値比較']
            note = 'QREはH12・1.8 Å・最終20000配置の理想計算を独立実装・検算済み。原論文とのエネルギー差は未解決。RAACSとの同条件の直接比較、有限測定・初期準備・古典計算費用の比較は未実施。'
            if note not in req['remaining']:
                req['remaining'].insert(0, note)
        for item in additions:
            if item not in req['evidence']:
                req['evidence'].append(item)
    status['next_priority'] = [
        'H12共通基準CIでRAACS・QRE・古典探索の配置提案を直接比較し、原法比較と改変版比較を分ける',
        '有限測定でQREの棄却試行と初期状態準備を含めた費用を計上する',
        'D128・K1・全候補でRAACS選択基準を確認し、共同選択と独立構成を同じ探索予算で比較する',
        '未使用分子条件での確認と、大系の独立参照・新しい回路構成',
        'QRE原論文の配置選択詳細とエネルギー差を確認する（数値合わせの調整は行わない）']
    note = 'QREのH12一構造で5通りの最終CIを計算した。独立した5構成試行ではない。正確な確率・理想参照準備・CPU計算であり、実機測定は0。最終Dを揃えた改善40.100 mHaはQREの結果で、RAACSの優位性ではない。'
    if note not in status['scope_notes']:
        status['scope_notes'].append(note)
    status['goal_complete'] = False
    write(OUTPUT / 'requirements-status.json', status)

    path = OUTPUT / 'novelty-assessment.txt'
    content = path.read_text()
    marker = '13. 原論文規模のQRE独立実装と直接比較の準備'
    if marker not in content:
        content += '\n' + marker + '\n'
        content += ('H12/STO-3G・1.8 Åで参照CAS、HCI基準、1495生成子の順位付け、10回転と射影、'
                    '候補構成、EN/CEN2選択、最終20000行列式の一重項CIを実行した。'
                    '基準14463配置・上位10生成子・表の丸め精度内の重要度と受理率が一致した。'
                    '古典CEN2誤差93.343 mHaに対しQRE併用53.243 mHaで改善40.100 mHa。'
                    '原論文の40.51 mHaとは0.410 mHaの差が残り、HCI単独条件にも差がある。'
                    '原著の配置選択の詳細は未確認で、完全再現と呼ばない。'
                    'PySCF全空間作用による独立検算は通過した。'
                    '残差に基づく回路提案と古典CIへの追加だけをRAACS固有とみなせない。'
                    'W・占有条件の重み・資源項・共同選択の効果を同条件で比較する必要がある。'
                    'RAACSとの直接比較、総費用の比較、量子優位性は未実証。公開時点の判断は未確定のまま。'
                    '詳細はqre-full-workflow-v1/analysis/findings.txt。\n')
        path.write_text(content)
    plan = OUTPUT / 'remaining-experiments-detailed.txt'
    content = plan.read_text()
    note = ('最新追記（QRE原論文規模）：H12・1.8 Å・最終20000配置で理想的なQRE全手順と独立検算を完了。'
            '原論文とエネルギー差が残る。次の優先はRAACSとの同条件の直接比較、有限測定と初期準備を含む費用比較。'
            '5最終CI条件は独立5試行ではない。詳細はqre-full-workflow-v1/analysis/findings.txt。\n\n')
    if not content.startswith('最新追記（QRE原論文規模）'):
        plan.write_text(note + content)

    snapshot = OUTPUT / 'software-qre-workflow-v1'
    manifest = []
    for src in [*ROOT.glob('*.py'), *ROOT.joinpath('native').rglob('*.py'),
                *ROOT.joinpath('native').rglob('LICENSE*')]:
        if not src.is_file():
            continue
        dst = snapshot / src.relative_to(ROOT)
        dst.parent.mkdir(parents=True, exist_ok=True)
        data = src.read_bytes()
        if dst.exists() and dst.read_bytes() != data:
            raise RuntimeError('Frozen QRE source drift: ' + str(dst))
        dst.write_bytes(data)
        manifest.append(dict(path=str(dst.relative_to(OUTPUT)), sha256=digest(dst)))
    evidence = []
    for p in sorted(base.rglob('*')):
        if not p.is_file() or p.name in ('completion.json', 'controller.lock') or '__pycache__' in p.parts:
            continue
        evidence.append(dict(path=str(p.relative_to(OUTPUT)), sha256=digest(p)))
    result = dict(status='COMPLETED_SCOPE', full_goal_complete=False,
        scope='One H12 geometry, independently qualified ideal QRE workflow, five final CI selections',
        exact_published_energy_reproduction=False, RAACS_direct_comparison=False,
        actual_QPU_shots=0, source_manifest=manifest, evidence_manifest=evidence,
        initial_selection_status='FAILED_DIMENSION_GUARD; superseded by disclosed selection-v2',
        claim_limit='No RAACS advantage, hardware advantage, or total-resource advantage demonstrated',
        visual_inspection='Final PNG inspected after bottom-margin correction')
    write(base / 'completion.json', result)
    for item in manifest + evidence:
        assert digest(OUTPUT / item['path']) == item['sha256']
    print(json.dumps(dict(status=result['status'], source_files=len(manifest),
                         evidence_files=len(evidence), provenance_checks=len(checks), full_goal_complete=False)))


if __name__ == '__main__':
    main()
