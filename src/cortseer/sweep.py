"""Minimum cluster-volume sweep and the effect of the 0.10 mL filter.

The sweep recomputes patient sensitivity, lesion sensitivity, cluster positive predictive value and
control specificity across minimum predicted-cluster volumes, starting from an unfiltered evaluation
(``cortseer.detection`` and ``cortseer.controls`` without a minimum size), and plots the trade-off.
The swept parameter is a post-processing size filter, not a decision threshold on a continuous
score, so the curve is not a receiver operating characteristic and no area under it is reported.
Patients are restricted to the common cohort (the patients in the T1 per-case file). Intervals in
the sweep are Wilson score intervals.

With ``--primary-results`` and ``--primary-controls``, the unfiltered and filtered runs are also
compared patient by patient and control by control with exact McNemar tests (all patients scored by
each configuration).

Usage
-----
    python -m cortseer.sweep --self-test
    python -m cortseer.sweep --results UNFILTERED --controls UNFILTERED_CONTROLS \\
        --primary-results PRIMARY --primary-controls PRIMARY_CONTROLS --out OUT
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from cortseer.stats import format_p, mcnemar_exact, wilson_interval

MODELS = {"T2-FLAIR": "FLAIR-only", "T1": "T1-only", "T1+T2-FLAIR": "T1_FLAIR", "Union": "Union"}
THRESHOLDS = [0.0, 0.025, 0.05, 0.10, 0.15, 0.25, 0.50, 0.75, 1.00, 1.50, 2.00]
REFERENCE_THRESHOLD = 0.10


def expand_detected_lesions(clusters: pd.DataFrame) -> set:
    """Set of (case, lesion_id) pairs detected by at least one cluster."""
    detected = set()
    hits = clusters[clusters["detects_lesion_overlap"] == 1]
    for case, overlapped in zip(hits["case"], hits["lesions_overlapped"].astype(str)):
        for token in overlapped.split("|"):
            token = token.strip()
            if token.endswith(".0"):
                token = token[:-2]
            if token and token.lower() != "nan":
                detected.add((case, token))
    return detected


def surviving(clusters: pd.DataFrame, threshold: float) -> pd.DataFrame:
    return clusters[clusters["volume_cm3"] >= threshold] if threshold > 0 else clusters


def sweep_patients(clusters: pd.DataFrame, cases: int, total_lesions: int, thresholds) -> pd.DataFrame:
    rows = []
    for threshold in thresholds:
        kept = surviving(clusters, threshold)
        hits = kept[kept["detects_lesion_overlap"] == 1]
        patients = len(set(hits["case"]))
        lesions = len(expand_detected_lesions(kept))
        low, high = wilson_interval(patients, cases)
        rows.append({
            "threshold_ml": threshold, "patients": cases, "patients_detected": patients,
            "sensitivity_patient": patients / cases,
            "sensitivity_patient_ci_low": low, "sensitivity_patient_ci_high": high,
            "lesions": total_lesions, "lesions_detected": lesions,
            "sensitivity_lesion": lesions / total_lesions,
            "predicted_clusters": len(kept), "true_positive_clusters": len(hits),
            "ppv_cluster": len(hits) / len(kept) if len(kept) else float("nan"),
            "false_positive_clusters": len(kept) - len(hits),
        })
    return pd.DataFrame(rows)


def sweep_controls(clusters: pd.DataFrame, n_controls: int, thresholds) -> pd.DataFrame:
    rows = []
    for threshold in thresholds:
        kept = surviving(clusters, threshold)
        clean = n_controls - len(set(kept["case"]))
        low, high = wilson_interval(clean, n_controls)
        rows.append({"threshold_ml": threshold, "controls": n_controls, "controls_without_cluster": clean,
                     "specificity": clean / n_controls, "specificity_ci_low": low,
                     "specificity_ci_high": high, "false_positive_clusters": len(kept)})
    return pd.DataFrame(rows)


def read_control_clusters(path: Path) -> pd.DataFrame:
    clusters = pd.read_csv(path)
    return clusters.rename(columns={"volume_ml": "volume_cm3"})


def run_sweep(results: Path, controls: Optional[Path]) -> pd.DataFrame:
    common = set(pd.read_csv(results / "per_case_T1-only.csv")["case"])
    tables = []
    for model, stem in MODELS.items():
        per_case = pd.read_csv(results / ("per_case_%s.csv" % stem))
        per_case = per_case[per_case["case"].isin(common)]
        clusters = pd.read_csv(results / ("per_cluster_%s.csv" % stem))
        clusters = clusters[clusters["case"].isin(common)]
        table = sweep_patients(clusters, len(per_case), int(per_case["n_lesions"].sum()), THRESHOLDS)
        table.insert(0, "model", model)
        if controls is not None:
            n_controls = len(pd.read_csv(controls / ("per_control_%s.csv" % stem)))
            control_table = sweep_controls(read_control_clusters(controls / ("per_control_cluster_%s.csv" % stem)),
                                           n_controls, THRESHOLDS)
            for column in ["specificity", "specificity_ci_low", "specificity_ci_high", "controls_without_cluster"]:
                table[column] = control_table[column].to_numpy(float)
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def threshold_effect(results: Path, primary: Path, controls: Path, primary_controls: Path) -> pd.DataFrame:
    rows = []
    for model, stem in MODELS.items():
        before = pd.read_csv(results / ("per_case_%s.csv" % stem)).set_index("case").detected_overlap
        after = pd.read_csv(primary / ("per_case_%s.csv" % stem)).set_index("case").detected_overlap
        if set(before.index) != set(after.index):
            raise ValueError("%s: the two runs scored different patients" % model)
        after = after.reindex(before.index)
        p_detection, lost, gained = mcnemar_exact(before.astype(bool), after.astype(bool))
        clean_before = pd.read_csv(controls / ("per_control_%s.csv" % stem)).set_index("case").clean
        clean_after = pd.read_csv(primary_controls / ("per_control_%s.csv" % stem)).set_index("case").clean
        clean_after = clean_after.reindex(clean_before.index)
        p_specificity, worse, cleaned = mcnemar_exact(clean_before.astype(bool), clean_after.astype(bool))
        rows.append({"model": model, "n": len(before), "detected_nofilter": int(before.sum()),
                     "detected_0p10": int(after.sum()), "lost": lost, "gained": gained,
                     "p_detection": format_p(p_detection),
                     "clean_nofilter": int(clean_before.sum()), "clean_0p10": int(clean_after.sum()),
                     "controls_cleaned": cleaned, "controls_worse": worse,
                     "p_specificity": format_p(p_specificity)})
    return pd.DataFrame(rows)


def plot_sweep(table: pd.DataFrame, output_path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 8, "axes.labelsize": 9,
                         "axes.titlesize": 9, "legend.fontsize": 8, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False})
    colours = {"T2-FLAIR": "#1b4965", "T1": "#bc4749", "T1+T2-FLAIR": "#2a9d8f", "Union": "#e09f3e"}
    markers = {"T2-FLAIR": "o", "T1": "s", "T1+T2-FLAIR": "^", "Union": "D"}
    figure, (trade_off, sensitivity_axis, specificity_axis) = plt.subplots(1, 3, figsize=(7.0, 2.6))
    has_specificity = "specificity" in table and table["specificity"].notna().any()
    for model in dict.fromkeys(table["model"]):
        block = table[table["model"] == model].sort_values("threshold_ml")
        style = dict(marker=markers.get(model, "o"), markersize=3, linewidth=1.0, color=colours.get(model, "#444444"))
        sensitivity_axis.plot(block["threshold_ml"], 100 * block["sensitivity_patient"], label=model, **style)
        if has_specificity:
            trade_off.plot(100 * (1 - block["specificity"]), 100 * block["sensitivity_patient"], **style)
            reference = block[np.isclose(block["threshold_ml"], REFERENCE_THRESHOLD)]
            trade_off.plot(100 * (1 - reference["specificity"]), 100 * reference["sensitivity_patient"],
                           marker=style["marker"], markersize=7, markerfacecolor="none", markeredgewidth=1.4,
                           color=style["color"], linestyle="none")
            specificity_axis.plot(block["threshold_ml"], 100 * block["specificity"], **style)
    trade_off.set_xlabel("100 - specificity (%)")
    trade_off.set_ylabel("Patient sensitivity (%)")
    trade_off.set_title("A  Trade-off", loc="left", fontweight="bold")
    sensitivity_axis.set_xlabel("Minimum cluster volume (mL)")
    sensitivity_axis.set_ylabel("Patient sensitivity (%)")
    sensitivity_axis.set_title("B  Sensitivity", loc="left", fontweight="bold")
    specificity_axis.set_xlabel("Minimum cluster volume (mL)")
    specificity_axis.set_ylabel("Specificity (%)")
    specificity_axis.set_title("C  Specificity", loc="left", fontweight="bold")
    for axis in (sensitivity_axis, specificity_axis):
        axis.axvline(REFERENCE_THRESHOLD, color="#999999", linewidth=0.8, linestyle=(0, (4, 3)), zorder=0)
    handles, labels = sensitivity_axis.get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.04))
    figure.tight_layout(rect=(0, 0.06, 1, 1))
    written = []
    for suffix in (".pdf", ".svg", ".png"):
        path = output_path.with_suffix(suffix)
        figure.savefig(path, dpi=600, bbox_inches="tight")
        written.append(path)
    plt.close(figure)
    return written


def self_test() -> int:
    failures = 0

    def check(condition, label):
        nonlocal failures
        failures += not condition
        print("  [%s] %s" % ("PASS" if condition else "FAIL", label))

    clusters = pd.DataFrame({"case": ["a", "a", "b", "c", "d"], "volume_cm3": [0.002, 3.0, 0.05, 1.5, 0.3],
                             "detects_lesion_overlap": [1, 0, 1, 1, 0],
                             "lesions_overlapped": ["1", "", "1", "1|2", ""]})
    table = sweep_patients(clusters, cases=4, total_lesions=5, thresholds=[0.0, 0.10, 1.0])
    check((table.patients_detected.tolist(), table.lesions_detected.tolist()) == ([3, 1, 1], [4, 2, 2]),
          "a 0.10 mL filter removes the 0.002 mL and 0.05 mL detections; a spanning cluster keeps both lesions")
    check(table.predicted_clusters.tolist() == [5, 3, 2] and abs(table.ppv_cluster[2] - 0.5) < 1e-12,
          "cluster totals and PPV follow the surviving clusters")
    controls = pd.DataFrame({"case": ["x", "x", "y", "z"], "volume_cm3": [0.01, 0.2, 0.05, 3.0]})
    check(sweep_controls(controls, 10, [0.0, 0.10, 1.0]).controls_without_cluster.tolist() == [7, 8, 9],
          "controls are cleaned once all their clusters fall below the threshold")
    check(expand_detected_lesions(pd.DataFrame({"case": ["a"], "detects_lesion_overlap": [1],
                                                "lesions_overlapped": ["1|2|3"]})) == {("a", "1"), ("a", "2"), ("a", "3")},
          "a cluster spanning three lesions expands to three pairs")
    check(expand_detected_lesions(pd.DataFrame({"case": ["a"], "detects_lesion_overlap": [1],
                                                "lesions_overlapped": [1.0]})) == {("a", "1")},
          "lesion identifiers read as floats are normalised")
    print("\nSelf-test complete: %d check(s) failed." % failures)
    return failures


def parse_arguments(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m cortseer.sweep", description=__doc__.splitlines()[0])
    parser.add_argument("--results", help="unfiltered output folder of cortseer.detection")
    parser.add_argument("--controls", help="unfiltered output folder of cortseer.controls")
    parser.add_argument("--primary-results", help="filtered output folder of cortseer.detection")
    parser.add_argument("--primary-controls", help="filtered output folder of cortseer.controls")
    parser.add_argument("--out", default=None)
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    arguments = parse_arguments(argv)
    if self_test():
        return 1
    if arguments.self_test:
        return 0
    if not (arguments.results and arguments.out):
        raise SystemExit("--results and --out are required")
    out = Path(arguments.out)
    out.mkdir(parents=True, exist_ok=True)
    controls = Path(arguments.controls) if arguments.controls else None
    table = run_sweep(Path(arguments.results), controls)
    table.to_csv(out / "cluster_size_sweep.csv", index=False)
    for path in plot_sweep(table, out / "cluster_size_sweep"):
        print("wrote %s" % path.name)
    for model in MODELS:
        block = table[table.model == model]
        print(model)
        for _, row in block.iterrows():
            specificity = "%5.1f%%" % (100 * row["specificity"]) if "specificity" in row and pd.notna(row["specificity"]) else "    ."
            print("  %5.3f mL  sensitivity %5.1f%% (%3d/%3d)  PPV %5.1f%% (%3d/%4d)  specificity %s" % (
                row.threshold_ml, 100 * row.sensitivity_patient, row.patients_detected, row.patients,
                100 * row.ppv_cluster, row.true_positive_clusters, row.predicted_clusters, specificity))
    if arguments.primary_results and arguments.primary_controls and controls is not None:
        effect = threshold_effect(Path(arguments.results), Path(arguments.primary_results), controls,
                                  Path(arguments.primary_controls))
        effect.to_csv(out / "threshold_effect_mcnemar.csv", index=False)
        print(effect.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
