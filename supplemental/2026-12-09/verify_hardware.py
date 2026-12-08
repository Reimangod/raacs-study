"""Verify archived hardware shot accounting and summarize the saved CI results."""

from __future__ import annotations

from collections import Counter
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_histograms(live, block_field, blocks, methods, shots, width):
    with gzip.open(live / "counts.json.gz", "rt", encoding="utf-8") as file:
        measured = json.load(file)
    preflight = json.loads((live / "preflight.json").read_text(encoding="utf-8"))
    require(measured["backend"] == preflight["backend"], "Backend mismatch")
    expected_circuits = preflight["entries"]
    require(len(measured["rows"]) == len(expected_circuits), "Wrong circuit count")
    block_shots = Counter()
    for observed, expected in zip(measured["rows"], expected_circuits):
        require(
            {key: observed[key] for key in expected} == expected,
            f"Preflight mismatch for {observed[block_field]}, {observed['method']}",
        )
        histogram = observed["counts"]
        require(
            all(0 <= int(bitstring) < 2**width and isinstance(count, int) and count > 0
                for bitstring, count in histogram.items()),
            "Invalid measurement outcome or multiplicity",
        )
        require(sum(histogram.values()) == observed["shots"], "Circuit shot mismatch")
        block_shots[observed[block_field], observed["method"]] += observed["shots"]
    require(
        block_shots == Counter({(block, method): shots for block in blocks for method in methods}),
        "Block shot mismatch",
    )
    n_shots = sum(block_shots.values())
    require(n_shots == preflight["shots"], "Preflight total shot mismatch")
    if "qpy_sha256" in preflight:
        digest = hashlib.sha256((live / "circuits.qpy").read_bytes()).hexdigest()
        require(digest == preflight["qpy_sha256"], "QPY checksum mismatch")
    return measured, preflight, n_shots


def h12():
    live = ROOT / "h12-ibm-gate-matched" / "live"
    methods = ("raacs", "adapt", "hf", "fold")
    measured, preflight, shots = check_histograms(
        live, "seed", range(7000, 7006), methods, 16_384, 24
    )
    max_count, max_depth = preflight["caps"]
    limited = (row for row in measured["rows"] if row["method"] in {"raacs", "adapt"})
    require(
        all(row["gate_count"] <= max_count and row["depth"] <= max_depth for row in limited),
        "A capped circuit exceeded the resource limit",
    )
    values = read_csv(live / "energies.csv")
    require(all(int(row["final_determinants"]) == 20_000 for row in values), "Wrong H12 CI dimension")
    saved_means = {row["method"]: row for row in read_csv(live / "means.csv")}
    outputs = {}
    for method in methods:
        rows = [row for row in values if row["method"] == method]
        require({int(row["seed"]) for row in rows} == set(range(7000, 7006)) and len(rows) == 6,
                f"Incomplete H12 CI data for {method}")
        gain = mean(float(row["gain_mHa"]) for row in rows)
        require(math.isclose(gain, float(saved_means[method]["mean_gain_mHa"]), abs_tol=1e-10),
                f"H12 mean mismatch for {method}")
        outputs[method] = {
            "gain_mHa": gain,
            "HCI_unseen_admitted": sum(int(row["HCI_unseen_admitted"]) for row in rows),
            "mean_drop_cost_mHa": mean(float(row["drop_cost_mHa"]) for row in rows),
        }
    return {"shots": shots, "qpu_seconds": measured["qpu_seconds"], "methods": outputs}


def n2():
    live = ROOT / "n2-52-ibm" / "live"
    methods = ("raacs", "lucj", "hf")
    measured, _, shots = check_histograms(live, "block", range(5201, 5205), methods, 32_768, 52)
    values = read_csv(live / "energies.csv")
    sqd = read_csv(live / "sqd-all.csv")
    summary = {row["method"]: row for row in read_csv(live / "cen2-means.csv") if int(row["final_D"]) == 1024}
    sqd_summary = {row["method"]: row for row in read_csv(live / "sqd-means.csv")}
    outputs = {}
    for method in methods:
        rows = [row for row in values if row["method"] == method and int(row["D"]) == 1024]
        sqd_rows = [row for row in sqd if row["method"] == method and int(row["D"]) == 1024]
        for group in (rows, sqd_rows):
            require({int(row["block"]) for row in group} == set(range(5201, 5205)) and len(group) == 4,
                    f"Incomplete N2 CI data for {method}")
        gain = mean(float(row["delta_mHa"]) for row in rows)
        sqd_error = mean(float(row["error_to_published_SHCI_mHa"]) for row in sqd_rows)
        require(math.isclose(gain, float(summary[method]["mean_gain_mHa"]), abs_tol=1e-10),
                f"N2 CEN2 mean mismatch for {method}")
        require(math.isclose(sqd_error, float(sqd_summary[method]["mean_error_mHa"]), abs_tol=1e-10),
                f"N2 SQD mean mismatch for {method}")
        outputs[method] = {
            "CEN2_gain_mHa": gain,
            "SQD_error_mHa": sqd_error,
            "HCI_unseen_admitted": sum(int(row["adopted_HCI_unseen"]) for row in rows),
            "mean_drop_unseen_groups_mHa": mean(float(row["drop_HCI_unseen_groups_mHa"]) for row in rows),
        }
    return {"shots": shots, "qpu_seconds": measured["qpu_seconds"], "methods": outputs}


if __name__ == "__main__":
    hardware = {"H12": h12(), "N2": n2()}
    print(json.dumps(hardware, indent=2))
