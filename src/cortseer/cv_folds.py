"""Detection in each cross-validation fold (variability between the five fold models).

Each development patient was predicted by the model of the fold in which it was held out, and the
pooled out-of-fold predictions give the development results. The fold of each patient is read from
the per-patient table (``cv_fold_t2flair``, ``cv_fold_t1``, ``cv_fold_t1flair``, numbered 0 to 4 and
reported as folds 1 to 5). With ``--nnunet-results MODEL=RESULTS_FOLDER`` the fold lists are checked
against the file names in ``fold_k/validation`` and nnU-Net's own validation Dice
(``validation/summary.json``, mean foreground Dice over the validation patients, computed on the raw
prediction without the minimum cluster volume) is added. Every scored patient must have exactly one
fold. The union is reported per fold only when every patient is in the same fold for all three
models.

Per fold and configuration: patients, lesions, patient sensitivity with its bootstrap interval (seed
of the evaluation run), lesion sensitivity, pooled positive predictive value, false-positive clusters
per patient and median Dice of detected patients, then the range over folds and a test of
heterogeneity of patient sensitivity between folds (chi-square statistic of the 5 x 2 table,
P value from ``--permutations`` random permutations of the fold labels, seed 7; exploratory). Fold
models share three quarters of their training data, so folds are not independent replicates.

Files written to ``--out``: ``cv_fold_performance.csv`` and ``cv_fold_datasets.csv`` (patients per
source dataset in each fold of the T2-FLAIR model).

Usage
-----
    python -m cortseer.cv_folds --results RESULTS --patients data/patients.csv --out OUT \\
        [--nnunet-results FLAIR-only=RESULTS_FOLDER ...]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from cortseer.compare import CONFIGURATIONS, configuration_seed, group_metrics, load_run
from cortseer.detection import parse_model_dirs
from cortseer.stats import format_count, short_p

FOLD_COLUMNS = {"FLAIR-only": "cv_fold_t2flair", "T1-only": "cv_fold_t1", "T1_FLAIR": "cv_fold_t1flair"}
MODEL_KEYS = {"FLAIR-only": "FLAIR-only", "T1-only": "T1-only", "T1+FLAIR": "T1_FLAIR", "T1_FLAIR": "T1_FLAIR"}
DATASET_ORDER = ["Bonn", "IDEAS", "MR-RATE", "UCSF-PDGM", "Institutional"]


def fold_assignment(patients: pd.DataFrame, per_case: Dict[str, pd.DataFrame]) -> Dict[str, pd.Series]:
    """Fold of every scored patient, per model; raises when a scored patient has no fold."""
    table = patients.set_index("case")
    folds = {}
    for model, column in FOLD_COLUMNS.items():
        fold = table[column].reindex(per_case[model].index)
        if fold.isna().any():
            raise ValueError("%s: scored patients without a fold, e.g. %s" % (model, fold.index[fold.isna()][:3].tolist()))
        extra = table.index[table[column].notna()].difference(per_case[model].index)
        if len(extra):
            raise ValueError("%s: patients with a fold but no result, e.g. %s" % (model, extra[:3].tolist()))
        folds[model] = fold.astype(int)
    common = folds["T1-only"].index
    if (folds["T1-only"] == folds["T1_FLAIR"].reindex(common)).all() and \
            (folds["FLAIR-only"].reindex(common) == folds["T1-only"]).all():
        folds["Union"] = folds["T1-only"]
    return folds


def validation_cases(results_folder: str) -> Dict[int, list]:
    out = {}
    for name in sorted(os.listdir(results_folder)):
        if name.startswith("fold_") and os.path.isdir(os.path.join(results_folder, name, "validation")):
            files = os.listdir(os.path.join(results_folder, name, "validation"))
            out[int(name[5:])] = sorted(f[:-7] for f in files if f.endswith(".nii.gz"))
    return out


def nnunet_dice(results_folder: str, fold: int, cases: Sequence[str]) -> float:
    with open(os.path.join(results_folder, "fold_%d" % fold, "validation", "summary.json")) as handle:
        summary = json.load(handle)
    if len(summary["metric_per_case"]) != len(cases):
        raise ValueError("%s fold %d: summary.json has %d cases, fold %d" % (
            results_folder, fold, len(summary["metric_per_case"]), len(cases)))
    return float(summary["foreground_mean"]["Dice"])


def heterogeneity(detected: Sequence[float], fold: Sequence[int], permutations: int = 10000, seed: int = 7):
    """Chi-square statistic of detection by fold and its permutation P value."""
    detected = np.asarray(detected, float)
    fold = np.asarray(fold)
    levels = np.unique(fold)

    def statistic(labels):
        hits = np.array([detected[labels == k].sum() for k in levels])
        sizes = np.array([(labels == k).sum() for k in levels])
        rate = detected.sum() / len(detected)
        expected_hit, expected_miss = sizes * rate, sizes * (1 - rate)
        with np.errstate(divide="ignore", invalid="ignore"):
            return float(np.nansum((hits - expected_hit) ** 2 / expected_hit)
                         + np.nansum(((sizes - hits) - expected_miss) ** 2 / expected_miss))

    observed = statistic(fold)
    generator = np.random.default_rng(seed)
    count = sum(statistic(generator.permutation(fold)) >= observed - 1e-12 for _ in range(permutations))
    return observed, (count + 1) / (permutations + 1)


def fold_table(per_case: Dict[str, pd.DataFrame], folds: Dict[str, pd.Series], dice: Dict[tuple, float],
               iterations: int, permutations: int) -> pd.DataFrame:
    rows = []
    for model in [m for m in CONFIGURATIONS if m in folds]:
        label = CONFIGURATIONS[model]
        fold = folds[model]
        results = []
        for k in sorted(fold.unique()):
            r = group_metrics(per_case[model], fold.index[fold == k], configuration_seed(model, 0), iterations)
            r["fold"], r["nnunet"] = k, dice.get((model, k), float("nan"))
            results.append(r)
            rows.append({"Configuration": label, "Fold": str(k + 1), "Patients": r["patients"],
                         "Lesions": r["lesions"],
                         "Sensitivity, patient": format_count(r["detected"], r["patients"], r["sens_ci"]),
                         "Sensitivity, lesion": format_count(r["lesions_detected"], r["lesions"]),
                         "Positive predictive value, cluster": format_count(r["tp_clusters"], r["clusters"]),
                         "False-positive clusters per patient, mean": "%.2f" % r["fp_mean"],
                         "Dice, detected patients, median": "%.2f" % r["dice"][0],
                         "nnU-Net validation Dice, mean": "N/A" if np.isnan(r["nnunet"]) else "%.2f" % r["nnunet"]})
        patient = [100 * r["detected"] / r["patients"] for r in results]
        lesion = [100 * r["lesions_detected"] / r["lesions"] for r in results]
        ppv = [100 * r["tp_clusters"] / r["clusters"] for r in results]
        fp = [r["fp_mean"] for r in results]
        median_dice = [r["dice"][0] for r in results]
        nnunet = [r["nnunet"] for r in results]
        rows.append({"Configuration": label, "Fold": "Range", "Patients": "", "Lesions": "",
                     "Sensitivity, patient": "%.1f–%.1f" % (min(patient), max(patient)),
                     "Sensitivity, lesion": "%.1f–%.1f" % (min(lesion), max(lesion)),
                     "Positive predictive value, cluster": "%.1f–%.1f" % (min(ppv), max(ppv)),
                     "False-positive clusters per patient, mean": "%.2f–%.2f" % (min(fp), max(fp)),
                     "Dice, detected patients, median": "%.2f–%.2f" % (min(median_dice), max(median_dice)),
                     "nnU-Net validation Dice, mean": ("N/A" if np.isnan(nnunet).any()
                                                       else "%.2f–%.2f" % (min(nnunet), max(nnunet)))})
        cases = per_case[model].index
        _, p = heterogeneity(per_case[model].detected_overlap.to_numpy(), fold.reindex(cases).to_numpy(),
                             permutations)
        rows.append({"Configuration": label, "Fold": "P value, heterogeneity", "Patients": "", "Lesions": "",
                     "Sensitivity, patient": short_p(p), "Sensitivity, lesion": "",
                     "Positive predictive value, cluster": "", "False-positive clusters per patient, mean": "",
                     "Dice, detected patients, median": "", "nnU-Net validation Dice, mean": ""})
    return pd.DataFrame(rows)


def dataset_table(patients: pd.DataFrame, fold: pd.Series) -> pd.DataFrame:
    datasets = patients.set_index("case").dataset.reindex(fold.index)
    names = [d for d in DATASET_ORDER if d in set(datasets)] + sorted(set(datasets) - set(DATASET_ORDER))
    rows = []
    for k in sorted(fold.unique()):
        counts = datasets[fold == k].value_counts()
        rows.append({"Fold": k + 1, **{d: int(counts.get(d, 0)) for d in names}})
    return pd.DataFrame(rows)


def parse_arguments(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m cortseer.cv_folds", description=__doc__.splitlines()[0])
    parser.add_argument("--results", required=True, help="output folder of cortseer.detection (development cohort)")
    parser.add_argument("--patients", required=True,
                        help="per-patient table with case, dataset, cv_fold_t2flair, cv_fold_t1 and cv_fold_t1flair")
    parser.add_argument("--nnunet-results", action="append", default=None,
                        help="MODEL=RESULTS_FOLDER with fold_*/validation (FLAIR-only, T1-only, T1+FLAIR)")
    parser.add_argument("--iterations", type=int, default=10000)
    parser.add_argument("--permutations", type=int, default=10000)
    parser.add_argument("--out", required=True)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    arguments = parse_arguments(argv)
    per_case = load_run(arguments.results)
    patients = pd.read_csv(arguments.patients)
    folds = fold_assignment(patients, per_case)
    dice = {}
    for key, folder in parse_model_dirs(arguments.nnunet_results, "--nnunet-results").items():
        model = MODEL_KEYS[key]
        listed = validation_cases(folder)
        for k, cases in listed.items():
            expected = sorted(folds[model].index[folds[model] == k])
            if cases != expected:
                raise ValueError("%s fold %d: validation folder and per-patient table differ" % (key, k))
            dice[(model, k)] = nnunet_dice(folder, k, cases)
    os.makedirs(arguments.out, exist_ok=True)
    table = fold_table(per_case, folds, dice, arguments.iterations, arguments.permutations)
    table.to_csv(os.path.join(arguments.out, "cv_fold_performance.csv"), index=False)
    datasets = dataset_table(patients, folds["FLAIR-only"])
    datasets.to_csv(os.path.join(arguments.out, "cv_fold_datasets.csv"), index=False)
    print(table.to_string(index=False))
    if "Union" not in folds:
        moved = int((folds["FLAIR-only"].reindex(folds["T1-only"].index) != folds["T1-only"]).sum())
        print("\nUnion not reported per fold: %d patients are in a different fold for the T2-FLAIR model." % moved)
    print()
    print(datasets.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
