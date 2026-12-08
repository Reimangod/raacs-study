# HCI and RAACS at fixed CI dimension for H12

The CPU calculation compares HCI + CEN2 with HCI plus simulated RAACS
observations + CEN2 at adjacent atom spacings of 1.2 and 1.8 Å. The final CI
uses 20,000 determinants in every case. There are three seeds per spacing and
10,000 final samples plus 14,880 construction samples per seed.

| Spacing | Mean energy gain (mHa) | Never-probed configurations adopted across the three seeds |
|---|---:|---:|
| 1.2 Å | 0.301 | 0 |
| 1.8 Å | 6.745 | 3 |

At 1.8 Å, seed 7002 adopted all three recorded never-probed configurations.
With those observations removed before selection, the energy rose by 0.119 mHa
in that seed. These trials ran on CPU. The bundle supports an A100 comparison
when the user supplies CuPy and a compatible A100, and this archive has no A100
timing or experimental result.

- [Per-trial CPU table](CPU検算_試行別.csv) and reference results at [1.2 Å](cpu-1.2.json) and [1.8 Å](cpu-1.8.json)
- [Replay code, determinant spaces, sparse operators, and circuit inputs](bundle/)

To recompute the CPU result with NumPy and SciPy installed, run from this
directory and choose an output file outside the repository.

```sh
python bundle/compare.py --device cpu --distance 1.8 --out /tmp/raacs-h12-1.8.json
```
