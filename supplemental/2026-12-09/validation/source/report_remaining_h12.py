"""Write out the registered matched-CPU outcome once all H12 pairs pass verification."""
import json
from pathlib import Path
from statistics import mean,median
import time
import subprocess
import sys
b=Path(__file__).resolve().parents[2]/'outputs/raacs-validation-2026-12-01'
p=b/'h12-paired-cpu-v1'
while not (p/'analysis.json').exists():time.sleep(30)
d=json.loads((p/'analysis.json').read_text())
assert d['paired_blocks']==20 and d['status']=='PASSED'
lines=['# H₁₂で古典探索とRAACS併用に同じCPU時間を与えた結果','',
       'H₁₂（1.8 Å）で同じ2万行列式の一重項CI状態から出発し、古典的な配置選択を反復する場合と、RAACSの測定から得た配置を一度追加して圧縮した後、同じ古典更新を続ける場合を比較した。元の2万行列式の状態を準備する費用は両方で除き、その読み込みとソルバーの準備、RAACS併用側の新規回路構成と測定は計時に含めた。各手法20回を同一マシンの単一CPUスレッドで交互に実行した。回路の測定はシミュレーションで各構成10万回。実機での経過時間との対応はない。','',
       '| 共通CPU時間（秒） | 古典のみの平均誤差（mHa） | RAACS併用の平均誤差（mHa） | 併用 − 古典（mHa） | 対応のある95%区間 |','|---:|---:|---:|---:|---:|']
for e in d['effects']:
    q=e['CPU_budget'];a=[r for r in d['rows'] if r['CPU_budget']==q]
    assert len(a)==20
    lines.append('| {} | {:.3f} | {:.3f} | {:+.3f} | [{:+.3f}, {:+.3f}] |'.format(q,mean(r['classical']['error_mHa'] for r in a),mean(r['RAACS']['error_mHa'] for r in a),e['mean_difference_mHa'],*e['bootstrap95_mHa']))
lines+=['','主要な比較時点は事前に定めた100 CPU秒。他の3時点は副次的な評価で、それぞれの区間は多重性の調整をしていない。各制限時刻までに計算が完了した2万行列式のうち、一重項エネルギーが最も低いものを採用した。誤差は同一ハミルトニアンの完全CIに対する値である。','',
        '[実験条件・試行順序](protocol.json) ／ [全40計算と検算](analysis.json)']
(p/'同一CPU時間での比較.md').write_text('\n'.join(lines)+'\n')
subprocess.run(['rtk','proxy',sys.executable,str(Path(__file__).with_name('update_continuation_status.py'))],check=True)

subprocess.run(['rtk','proxy',sys.executable,str(Path(__file__).with_name('report_review_snapshot.py'))],check=True)
