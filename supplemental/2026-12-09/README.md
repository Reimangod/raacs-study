# December 2026 supplemental experiments

This supplement records two runs on the 156-qubit IBM Quantum device
`ibm_marrakesh` and the associated simulations and classical controls. The two
hardware runs account for 786,432 measured shots and 226 seconds of
IBM-reported QPU usage. Circuit construction and configuration interaction (CI)
were performed classically. The hardware measurements are final readouts from
the constructed circuits.

| Experiment | Inputs and outputs |
|---|---|
| Linear H12, 1.8 Å, 24 data qubits | [Hardware protocol, counts, circuits, and matched-cap comparison](h12-ibm-gate-matched/README.md) |
| N2, 1.2 Å, 52 data qubits | [Hardware protocol, counts, circuits, CEN2, QSCI, and SQD](n2-52-ibm/README.md) |
| Linear H12, 1.2 and 1.8 Å, HCI plus RAACS | [CPU reference check and prepared GPU case](h12-aic-20261209/README.md) |
| Linear H12, RAACS and QRE | [EN and CEN2 comparison](h12-qre-raacs-comparison/summary.csv) and [conditions](h12-qre-raacs-comparison/) |
| Linear H12, CAS reference and sampling controls | [CAS reference comparison](h12-cas-raacs/summary.csv), [new 20-run series](h12-cas-raacs-new20/results.csv), [fixed readouts](h12-fixed-readouts/results.csv), and [matched classical/QRE controls](h12-matched-classical-qre/results.csv) |
| IBM preflight and limited-shot simulations | [Routing, resampling, and low-shot energy estimates](ibm-10min-benchmark-20261208/) |
| Additional method checks and simulations | [Validation archive](validation/README.md) |

## Hardware results

| Condition | Mean CEN2 gain from RAACS over HCI + CEN2 (mHa) | Mean gain of the main hardware comparison arm (mHa) | Never-probed configurations directly observed and accepted with RAACS |
|---|---:|---:|---:|
| H12, 20,000 determinants | 2.432 | 0.015 (ADAPT-QSCI) | 0 |
| N2, 1,024 determinants | 1.554 | 0.000 (LUCJ) | 0 |

For H12, the mean paired RAACS improvement over ADAPT-QSCI was 2.417 mHa
under common upper limits on two-qubit gate count and two-qubit depth. For N2,
the corresponding control using a Hartree–Fock (HF) circuit gained 1.264 mHa
under CEN2. In the separate N2 configuration-recovery SQD analysis, RAACS had a
14.778 mHa lower mean error than the tested LUCJ implementation at 1,024
determinants. N2 circuit gate counts and depths differed across methods. The
hardware runs demonstrate differences for these circuits and classical
processing. They do not demonstrate a quantum computational advantage.

## Inspect the data offline

Run the following from the repository root with Python 3.11 or newer.

```sh
python supplemental/2026-12-09/verify_hardware.py
```

The check reads the measured histograms, validates per-circuit and per-block
shot totals and recorded resource caps, and recomputes the tabulated mean
energy differences from saved per-block CI results. It requires no IBM account
or scientific Python packages. It does not rerun the eigensolvers.

The code beside each experiment and in `validation/source/` records the
original numerical procedures. Historical scripts can require external
packages, additional research inputs, or path configuration. Some archived
reports retain the original Japanese. Private job identifiers, HPC access
scripts, credentials, process files, and installation paths are absent or
redacted. Externally sourced datasets should be obtained from their original
distributors.

Use the repository commit together with this supplement date when citing the
data. [Code license](../../LICENSE) and [data license](../../LICENSE-DATA.md).
