"""Record the fully audited fixed-budget K=1,2,4 comparison in readable form."""
from pathlib import Path
import json,time,statistics
BASE=Path(__file__).resolve().parents[2]/'outputs/raacs-validation-2026-12-01'
P=BASE/'bank-d128-v1'
def main():
    while not (P/'analysis.json').exists():time.sleep(8)
    data=json.loads((P/'analysis.json').read_text());assert data['verified']==160
    text=['# 同じ総測定数・候補評価数で回路を増やすとどうなるか','',
        'BeH₂（2.5 Å）とH₆（2.2 Å）で、1本の回路から始める条件、2本・4本を一緒に選ぶ条件、2本・4本を独立に構成する条件を比較した。回路数は指定した上限である。各手法で最大64回の候補評価、最大300 CPU秒、総測定10万回、CI空間の上限128行列式を共通にした。独立構成では探索と測定の資源を回路間で均等に配分した。各条件20構成。2本・4本の160構成を新たに実施し、検算済みの1本の40構成を再利用した。全て雑音なしのシミュレーションである。','',
        '| 系 | 回路数の上限 | 同時に選択 − 独立に構成（mHa） | 個別95%区間 | Holm補正p |','|---|---:|---:|---:|---:|']
    for r in data['primary_joint_minus_independent']:
        text.append('| {} | {} | {:+.3f} | [{:+.3f}, {:+.3f}] | {:.4g} |'.format(r['case'],r['K'],r['mean_difference_mHa'],r['bootstrap95_low_mHa'],r['bootstrap95_high_mHa'],r['Holm_p']))
    if data.get('excluded_original_independent'):
        text+=['','当初の独立構成80試行では、各回路に候補評価64回が割り当てられ、総数が128回または256回になっていた。測定記録の検算で検出し、この80試行を除外した。独立2本では各32回、独立4本では各16回に直して80試行を再構成した。表は全測定と候補評価数を検算した同時選択80試行と再計算80試行である。[誤りの範囲と再計算条件](independent-cap-repair/protocol.json)']
    text+=['','負値は同時に選んだ方が低いことを表す。比較は4通り、補正はHolm法。回路数を増やすと1本当たりに使える候補評価の回数と測定数も変わる。従って、同じ総費用の配り方による差として解釈する。','',
           '| 系 | 指定本数 | 選び方 | 最終エネルギー − 1本の場合（mHa） | 実際の平均回路数 |','|---|---:|---|---:|---:|']
    for r in data['secondary']:
        arm=[x for x in data['rows'] if all(x[k]==r[k] for k in ('case','K','mode'))]
        text.append('| {} | {} | {} | {:+.3f} | {:.2f} |'.format(r['case'],r['K'],'同時' if r['mode']=='joint' else '独立',r['mean_minus_K1_mHa'],statistics.mean(t['actual_members'] for t in arm)))
    text+=['','1本との差は副次的な平均差。この実験だけから、候補評価数・分子・回路長を変えても同じ本数が最適だとは結論できない。','',
           '[事前に定めた比較条件](protocol.json) ／ [全試行と効果量](analysis.json)']
    (P/'回路数の比較.md').write_text('\n'.join(text)+'\n')
if __name__=='__main__':main()
