# N2 hardware benchmark at 1.2 Å

The molecule uses cc-pVDZ and an active space of 10 electrons in 26 spatial
orbitals, mapped to 52 data qubits. One job on `ibm_marrakesh` measured RAACS,
one-layer LUCJ, and HF in four blocks of 32,768 raw shots per method and block.
The device was used for 112 seconds according to IBM's QPU usage metric.
The preflight estimate was 152.109 seconds. Routing can use additional physical
qubits, and the transpiled circuits differ in native gate count and depth.

| Circuit | Mean common-CEN2 gain (mHa) | Mean direct-QSCI error to SHCI (mHa) | Mean recovery-SQD error to SHCI (mHa) |
|---|---:|---:|---:|
| RAACS | 1.554 | 270.864 | 206.295 |
| LUCJ | 0.000 | 350.686 | 221.073 |
| HF | 1.264 | 345.661 | 295.277 |

- **Common CEN2** starts with 128 protected HCI determinants and 4,096 common
  HCI candidates. Direct observations with the correct electron counts are
  added, spin-completed, and scored before singlet CI. The table shows an
  exact final dimension of 1,024. Results at 256 and 512 are also saved.
- **Direct QSCI** uses eligible measurement outcomes and HF, with
  frequency-based ordering and spin completion. The ceiling is 1,024
  determinants. Mean attained dimensions were 1,024 for RAACS, 1,018 for LUCJ,
  and 781.5 for HF.
- **Recovery SQD** uses the same raw counts, HF starting occupancies,
  configuration recovery, and 32 alpha and 32 beta strings. The recorded
  energies are the best batch energies from the standard SQD solver at 1,024
  determinants. The reference energy is the published SHCI value of
  `-109.26475398849067 Ha`. The three analyses use different selection and
  diagonalization procedures, so compare methods within each column.

The RAACS common-CEN2 readout contained a mean of 659.25 directly observed
configurations per block that were never probed by HCI. None were directly
adopted. Excluding entire spin-completion groups associated with those
observations gave a mean change of -0.687 mHa (energy after exclusion minus
energy before exclusion). Restricting observations to configurations in the
ideal RAACS circuit support gave a mean CEN2 gain of -0.076 mHa. These
diagnostics do not establish an energy gain from direct adoption of
configurations beyond the classical search.

The LUCJ circuit was rebuilt with ffsim from the published CCSD amplitudes.
Its staged compression started from nine terms and differs from the
published workflow. Raw bitstrings from the published experiment were not
used. The SHA-256 of the [pinned molecular input](https://raw.githubusercontent.com/kevinsung/lucj/b52bca05650e60d890b06ac0a3b6d167303d0a90/molecules-catalog/data/molecular_data/n2_cc-pvdz_10e26o_d-1.20000.json.xz)
is `1f071ca765ceae7b1c0cb5ff5333c0ebc10aa71b020d2a32987c926e31059c0e`.
For a local replay, place the verified input at `workspace/molecule.json.xz`.

- [Measured histograms](live/counts.json.gz), [transpiled circuits](live/circuits.qpy), and [preflight with hardware metrics](live/preflight.json)
- [CEN2 and direct-QSCI block results](live/energies.csv) and [means](live/cen2-means.csv)
- [Recovery SQD block results](live/sqd-all.csv) and [means](live/sqd-means.csv)
- [Ideal-support check](live/raacs-ideal-support.csv), [RAACS and LUCJ inputs](workspace/), [analysis](analyze.py), and [SQD script](sqd.py)
- [Lin et al. comparison](https://arxiv.org/html/2511.22476v2#S4.SS4) and [SQD fermion API](https://quantum.cloud.ibm.com/docs/en/api/qiskit-addon-sqd/fermion)
