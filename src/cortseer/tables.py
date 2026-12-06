"""Main detection tables from one evaluation run (Tables 2 and 3 of the article).

Columns: T2-FLAIR in every patient, then T2-FLAIR, T1, T1+T2-FLAIR and the union in the common
cohort with a 3D T1-weighted acquisition (the patients scored by the T1 configuration). Rows:
patient sensitivity, lesion sensitivity and pooled cluster positive predictive value with
patient-level bootstrap intervals, the distribution of false-positive clusters per patient, and
Dice of detected patients. Paired exact McNemar tests compare configurations in the common cohort.

Without a ``summary.csv`` next to the per-case files (for example the released open-dataset subset),
every column is recomputed from the per-case files with the seeds of the first model.

With ``--lesions`` (a per-lesion table with ``case``, ``lesion_id`` and ``lesion_group``), lesion
sensitivity is also tabulated by etiology, volume tertile and lobe in the common cohort.

Usage
-----
    python -m cortseer.tables --label internal --results RESULTS --lesions data/lesions.csv --out OUT
    python -m cortseer.tables --label external --results RESULTS --out OUT
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from cortseer.compare import load_per_case, paired
from cortseer.detection import bootstrap_ratio_interval

MODELS = {"FLAIR-only": "T2-FLAIR", "T1-only": "T1", "T1_FLAIR": "T1+T2-FLAIR", "Union": "Union"}
PER_LESION_COLUMNS = {"FLAIR-only": "T2-FLAIR", "T1-only": "T1", "T1+FLAIR": "T1+T2-FLAIR", "Union": "Union"}
MAIN_LOBES = ["frontal", "temporal", "parietal", "occipital"]
RARE_GROUPS = ["Gliosis", "Encephalocele", "Meningioangiomatosis"]
ITERATIONS = 10000


def percent(k: float, n: float) -> str:
    return "%.1f (%d/%d)" % (100 * k / n, k, n)


def interval(low: float, high: float) -> str:
    return "[%.1f, %.1f]" % (100 * low, 100 * high)


def rows_from_summary(s: pd.Series) -> dict:
    return {"n": int(s.cases), "lesions": int(s.lesions),
            "sens_patient": percent(s.patients_detected, s.cases) + " " + interval(
                s.sensitivity_patient_ci_low, s.sensitivity_patient_ci_high),
            "sens_lesion": percent(s.lesions_detected, s.lesions) + " " + interval(
                s.sensitivity_lesion_ci_low, s.sensitivity_lesion_ci_high),
            "ppv": percent(s.true_positive_clusters, s.predicted_clusters) + " " + interval(
                s.ppv_cluster_ci_low, s.ppv_cluster_ci_high)}


def rows_from_cases(table: pd.DataFrame) -> dict:
    """Same rows as the evaluation summary, recomputed on a subset with the first-model seeds."""
    detected = table.detected_overlap.to_numpy(float)
    lesions_found = table.lesions_detected_overlap.to_numpy(float)
    lesions = table.n_lesions.to_numpy(float)
    true_positives = table.true_positive_clusters_overlap.to_numpy(float)
    clusters = table.n_clusters.to_numpy(float)
    a = bootstrap_ratio_interval(detected, np.ones_like(detected), ITERATIONS, 0)
    b = bootstrap_ratio_interval(lesions_found, lesions, ITERATIONS, 1)
    c = bootstrap_ratio_interval(true_positives, clusters, ITERATIONS, 2)
    return {"n": len(table), "lesions": int(lesions.sum()),
            "sens_patient": percent(detected.sum(), len(detected)) + " " + interval(*a),
            "sens_lesion": percent(lesions_found.sum(), lesions.sum()) + " " + interval(*b),
            "ppv": percent(true_positives.sum(), clusters.sum()) + " " + interval(*c)}


def false_positive_rows(table: pd.DataFrame) -> dict:
    fp = table.false_positive_clusters_overlap
    dice = table.dice[table.detected_overlap == 1]
    return {"fp_none": "%d (%.1f)" % ((fp == 0).sum(), 100 * (fp == 0).mean()),
            "fp_one": "%d (%.1f)" % ((fp == 1).sum(), 100 * (fp == 1).mean()),
            "fp_two": "%d (%.1f)" % ((fp == 2).sum(), 100 * (fp == 2).mean()),
            "fp_three_plus": "%d (%.1f)" % ((fp >= 3).sum(), 100 * (fp >= 3).mean()),
            "fp_total": int(fp.sum()), "fp_mean": "%.2f" % fp.mean(),
            "dice": "%.2f (%.2f–%.2f)" % (dice.median(), dice.quantile(.25), dice.quantile(.75))}


def main_table(per_case: Dict[str, pd.DataFrame], summary: Optional[pd.DataFrame], cohort: Sequence[str]):
    """Without an evaluation summary (a subset of per-case files), every column is recomputed."""
    columns = {"T2-FLAIR full": ("FLAIR-only", None)}
    for model, label in MODELS.items():
        columns[label + (" common" if model == "FLAIR-only" else "")] = (model, list(cohort))
    table, no_fp = {}, {}
    for column, (model, cases) in columns.items():
        if summary is None:
            subset = per_case[model] if cases is None else per_case[model].reindex(cases)
            rows = rows_from_cases(subset)
        elif cases is None:
            rows = rows_from_summary(summary.loc[model])
            subset = per_case[model]
        elif model == "FLAIR-only":
            subset = per_case[model].reindex(cases)
            rows = rows_from_cases(subset)
        else:
            rows = rows_from_summary(summary.loc[model])
            if rows["n"] != len(cases):
                raise ValueError("%s: summary has %d cases, common cohort %d" % (model, rows["n"], len(cases)))
            subset = per_case[model].reindex(cases)
        rows.update(false_positive_rows(subset))
        table[column] = rows
        clean = (subset.false_positive_clusters_overlap == 0).to_numpy(float)
        no_fp[column] = interval(*bootstrap_ratio_interval(clean, np.ones_like(clean), ITERATIONS, 0))
    return pd.DataFrame(table), pd.Series(no_fp)


def paired_tests(per_case: Dict[str, pd.DataFrame], cohort: Sequence[str]) -> pd.DataFrame:
    pairs = [("FLAIR-only", "T1_FLAIR"), ("FLAIR-only", "T1-only"), ("T1_FLAIR", "T1-only"),
             ("Union", "FLAIR-only")]
    return pd.DataFrame([paired(per_case[a], per_case[b], cohort, MODELS[a], MODELS[b]) for a, b in pairs])


def lesion_subgroups(per_lesion: pd.DataFrame, lesions: pd.DataFrame, cohort: Sequence[str]):
    joined = per_lesion.merge(lesions[["case", "lesion_id", "lesion_group"]], on=["case", "lesion_id"],
                              how="left", validate="one_to_one")
    if joined.lesion_group.isna().any():
        missing = joined.loc[joined.lesion_group.isna(), ["case", "lesion_id"]].head(3).values.tolist()
        raise ValueError("lesions without an etiology group, e.g. %s" % missing)
    common = joined[joined.case.isin(set(cohort))].copy()
    cut = np.quantile(common.lesion_volume_cm3, [1 / 3, 2 / 3])
    common["volume_third"] = np.where(
        common.lesion_volume_cm3 < cut[0], "Lower third (< %.2f mL)" % cut[0],
        np.where(common.lesion_volume_cm3 <= cut[1], "Middle third (%.2f–%.2f mL)" % (cut[0], cut[1]),
                 "Upper third (> %.2f mL)" % cut[1]))
    common["lobe_group"] = common.lobe.where(common.lobe.isin(MAIN_LOBES), "other").str.capitalize()
    rows = []
    for factor, title in [("lesion_group", "Etiology"), ("volume_third", "Lesion volume"), ("lobe_group", "Lobe")]:
        for level, group in common.groupby(factor):
            row = {"factor": title, "subgroup": level, "lesions": len(group)}
            for model, label in PER_LESION_COLUMNS.items():
                k = int(group["%s_detected_overlap" % model].sum())
                row[label] = "%.1f (%d)" % (100 * k / len(group), k)
            rows.append(row)
    rare = common[common.lesion_group.isin(RARE_GROUPS)]
    rare_rows = [{"group": name, "union_detected": int(g.Union_detected_overlap.sum()), "lesions_common": len(g),
                  "flair_detected": int(g["FLAIR-only_detected_overlap"].sum())}
                 for name, g in rare.groupby("lesion_group")]
    return joined, pd.DataFrame(rows), pd.DataFrame(rare_rows), len(common)


def parse_arguments(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m cortseer.tables", description=__doc__.splitlines()[0])
    parser.add_argument("--label", required=True, help="prefix of the output files, e.g. internal or external")
    parser.add_argument("--results", required=True, help="output folder of cortseer.detection")
    parser.add_argument("--lesions", default=None, help="per-lesion table with lesion_group")
    parser.add_argument("--out", required=True)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    arguments = parse_arguments(argv)
    os.makedirs(arguments.out, exist_ok=True)
    per_case = {m: load_per_case(os.path.join(arguments.results, "per_case_%s.csv" % m)) for m in MODELS}
    summary_path = os.path.join(arguments.results, "summary.csv")
    summary = None
    if os.path.exists(summary_path):
        summary = pd.read_csv(summary_path).set_index("model").rename(index={"T1+FLAIR": "T1_FLAIR"})
    else:
        print("No summary.csv in %s: all columns recomputed from the per-case files." % arguments.results)
    cohort = sorted(per_case["T1-only"].index)
    if not set(cohort) <= set(per_case["FLAIR-only"].index):
        raise ValueError("common cohort contains cases without a T2-FLAIR prediction")
    prefix = os.path.join(arguments.out, arguments.label)

    table, no_fp = main_table(per_case, summary, cohort)
    table.to_csv(prefix + "_main_table.csv", index_label="row")
    no_fp.rename("no_false_positive_ci").to_csv(prefix + "_noFP_ci.csv", index_label="column")
    print(table.to_string())
    print("\n95% CI, patients without a false-positive cluster:", no_fp.to_dict())

    tests = paired_tests(per_case, cohort)
    tests.to_csv(prefix + "_paired_tests.csv", index=False)
    print()
    print(tests[["comparison", "n", "detected_a", "detected_b", "a_only", "b_only", "p_text"]].to_string(index=False))

    if arguments.lesions:
        per_lesion = pd.read_csv(os.path.join(arguments.results, "per_lesion.csv"))
        lesions = pd.read_csv(arguments.lesions)
        joined, subgroups, rare, n_common = lesion_subgroups(per_lesion, lesions, cohort)
        joined.to_csv(prefix + "_per_lesion_with_diagnosis.csv", index=False)
        subgroups.to_csv(prefix + "_lesion_subgroups.csv", index=False)
        rare.to_csv(prefix + "_rare_lesions.csv", index=False)
        print("\nLesion subgroups, %d lesions in the common cohort" % n_common)
        print(subgroups.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
