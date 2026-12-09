# H₁₂の追加実験　RAACS・QRE・古典候補選択

等間隔直鎖H₁₂（STO-3G、α・β電子各6個）を対象に、候補の出所が最終2万行列式の一重項CIエネルギーと採用配置に及ぼす影響を比較した。1.2 Åと1.8 Åではそれぞれ同じ積分・HCI基準・古典候補3万を使用した。数値はCPUによる模擬測定と変分エネルギーである。

| 実験 | 公開結果 |
|---|---|
| HF入力のRAACS、1.2 Åと1.8 Å、各3組。HCI検査済み配置・保持候補・未検査配置の区別 | [試行別CSV](outputs/h12-aic-20261209/CPU検算_試行別.csv) |
| HF・CAS入力のQRE。厳密確率と有限ショット、ENとCEN2、HF入力のRAACSとの比較 | [集計と定義](outputs/h12-qre-raacs-comparison/条件.md)・[結果](outputs/h12-qre-raacs-comparison/summary.csv) |
| CAS(8,8)から構築したRAACS、両結合長で3組ずつ。8段階探索と60 CPU秒時点の解析 | [実験条件](outputs/h12-cas-raacs/実験条件.md)・[全体集計](outputs/h12-cas-raacs/summary.csv)・[60秒時点](outputs/h12-cas-raacs/cpu60) |
| 1.8 Åで3組を固定し、1万ショットの最終測定を各10回繰り返した実験 | [30回の結果](outputs/h12-fixed-readouts/results.csv)・[分散](outputs/h12-fixed-readouts/summary.json) |
| 1.8 Åで独立に20組を構築した実験と未検査配置を除く対照 | [20組の結果](outputs/h12-cas-raacs-new20/results.csv)・[分布図](outputs/h12-cas-raacs-new20/distribution.png) |
| RAACS、QRE、HCI次点、無作為抽出の追加行列式数を揃えた比較 | [全320行](outputs/h12-matched-classical-qre/results.csv)・[集計](outputs/h12-matched-classical-qre/summary.json)・[分布図](outputs/h12-matched-classical-qre/same-K.png) |

## 1.8 Åで得られた結果

RAACSの20組で、直接観測したHCI未検査配置が1個以上採用されたのは8組、4個以上採用されたのは0組だった。追加数を同じ533〜2,621個（平均1,501個）に揃えた比較では、元のHCI＋CEN2からの平均エネルギー低下はHCI次点0.034、無作為抽出0.129、RAACS 12.129、QRE 15.415 mHaだった。QREのエネルギーがRAACSより低かったのは20組中16組だった。

RAACSは20種類の回路組を構築し、各組で探索に14,880ショット、最終測定に1万ショットを使った。QREは固定回路で投影による棄却を含む1万試行を20回行った。直接比較ではQREの候補を観測回数順に絞り、試行ごとにスピン補完後の追加行列式数をRAACSと揃えた。無作為対照は各試行5回の平均である。320行には既存の試行や候補が同一の条件も含まれる。

## データの取得と検算

コード、CSV、図と集計JSONはGitに収録した。入力積分、参照状態、HCI基準、回路、測定記録、候補と最終行列式のID、固有ベクトルなどの数値ファイルは [GitHub Release](https://github.com/Reimangod/raacs-study/releases/tag/h12-candidate-selection-v1) に収録した。個々のファイルのパスとSHA-256を [データ一覧](data-files.sha256) に記録した。配布物は同じタグのソースと組み合わせて使う。

リポジトリのルートで次を実行する。実験時の環境はPython 3.11.14、NumPy 2.4.6、SciPy 1.17.1、PySCF 2.14.0、Qiskit 2.6.0、Numba 0.68.0、Matplotlib 3.11.2だった。各コードは本リポジトリの reference/ のRAACS実装を使う。

```bash
git checkout h12-candidate-selection-v1
python -m venv .venv-h12
. .venv-h12/bin/activate
python -m pip install '.[historical-policy]' numba==0.68.0 matplotlib==3.11.2
cd experiments/h12-candidate-selection
gh release download h12-candidate-selection-v1 -R Reimangod/raacs-study -p h12-numerical-data.tar.gz
shasum -a 256 -c archive.sha256
tar -xzf h12-numerical-data.tar.gz
shasum -a 256 -c data-files.sha256
python outputs/h12-cas-raacs/audit.py
python outputs/h12-cas-raacs-new20/audit.py
python outputs/h12-matched-classical-qre/verify.py
```

最後の検算は、320条件の候補数・最終行列式数、元のRAACS・QREの40試行との一致、および代表4条件の独立な再選択を確認する。

## 再計算

以下はこのガイドのディレクトリを作業場所とする。結果を書き出すので、配布データの検算を先に済ませ、再計算には別の作業コピーを使う。

```bash
# 保存したHF回路とハミルトニアンから両結合長の結果を再計算
python outputs/h12-aic-20261209/bundle/compare.py --device cpu --distance 1.2 --out hf-1.2.json
python outputs/h12-aic-20261209/bundle/compare.py --device cpu --distance 1.8 --out hf-1.8.json
# 既存の3組から、新しい測定30回・最終CI・分散を再計算
python outputs/h12-fixed-readouts/run.py
# 候補を構築し直して320条件を再計算
python outputs/h12-matched-classical-qre/prepare.py
python outputs/h12-matched-classical-qre/calculate.py
python outputs/h12-matched-classical-qre/report.py
python outputs/h12-matched-classical-qre/verify.py
```

20組を一から構築する場合は、作業コピーで outputs/h12-cas-raacs-new20/trials と ci を別名に退避してから、同ディレクトリの construct.py、evaluate.py、report.py、audit.py を順に実行する。保存済み回路を再利用する通常の動作と区別できる。3組の構築とQREの結合長別比較の入口は、それぞれ [build.py](outputs/h12-cas-raacs/build.py) と [compare_sources.py](outputs/h12-qre-raacs-comparison/compare_sources.py) である。
