# H12 hardware benchmark at 1.8 Å

The active space comprises 12 electrons in 12 spatial orbitals in STO-3G,
mapped to 24 data qubits. A baseline heat-bath CI (HCI) expansion of 14,463
determinants and 30,000 retained HCI candidates are common to every arm.
CEN2 supplies the ranking for a final CI calculation with exactly 20,000
determinants. Each of six blocks has 16,384 raw shots per arm. The run on
`ibm_marrakesh` used 393,216 shots and 114 seconds of IBM-reported QPU time.
The preflight estimate was 225.920 seconds.

| Circuit | Mean energy gain over HCI + CEN2 (mHa) | Maximum native CZ count | Maximum CZ depth | Never-probed configurations adopted across blocks |
|---|---:|---:|---:|---:|
| RAACS | 2.432 | 412 | 173 | 0 |
| ADAPT-QSCI | 0.015 | 390 | 173 | 0 |
| HF | 0.000 | 0 | 0 | 0 |
| RAACS with CZ folding | 0.637 | 824 | 306 | 0 |

RAACS and ADAPT-QSCI share upper limits of 412 native CZ gates and CZ depth
173 per final circuit. ADAPT-QSCI uses the longest tested prefix within both
limits. Actual gate resources vary across circuits. The folded arm inserts
pairs of self-inverse CZ gates and serves as a separate noise control. The
shots used to construct the RAACS and ADAPT-QSCI circuits were simulated; the
hardware job measured the resulting fixed circuits.

A configuration is counted as never probed by HCI when it is directly
observed, outside the baseline and retained candidates, and absent from both
the baseline expansion's single/double excitation candidates and its
spin-completion candidates. RAACS had a mean of 7.83 such directly observed
configurations per block. Removing them from the candidate inputs and
rerunning the same-size final selection gave a 0.000 mHa energy difference in
all six blocks. Dropping their full spin-completion groups also gave 0.000
mHa in every block.

- [Measured histograms](live/counts.json.gz), [transpiled circuits](live/circuits.qpy), and [preflight with layouts and shots](live/preflight.json)
- [Per-block CI results](live/energies.csv), [method means](live/means.csv), and [paired differences](live/paired-differences.csv)
- [Ideal readout of the hardware circuits](ideal-live/energies.csv) and [offline routing control](offline/preflight.json)
- [Circuit preparation](prepare.py), [ADAPT construction](build_adapt.py), and [analysis](analyze.py)
- [ADAPT-QSCI preprint](https://arxiv.org/abs/2311.01105) and [QRE preprint](https://arxiv.org/abs/2611.12672)
