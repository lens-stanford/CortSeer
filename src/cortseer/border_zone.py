"""Detection under the 20 mm border-zone criterion of MELD Graph compared with the overlap criterion.

Under the primary criterion a cluster detects a lesion when the two share at least one voxel; under
the border-zone criterion, when the shortest distance between them is 20 mm or less. Both are
written by ``cortseer.detection`` (``*_overlap`` and ``*_border`` columns), so this module only reads
the per-case files. CortSeer clusters smaller than the minimum cluster volume were discarded in the
evaluation; MELD Graph clusters were not size-filtered.

For each cohort: CortSeer in all patients (intervals with the seeds of the evaluation run), and
CortSeer and MELD Graph in the FCD comparison set of ``cortseer.fcd_comparison`` (seeds 0, 1 and 2
for every method, as in ``cortseer.compare.metrics``), with patient sensitivity under both criteria,
lesion sensitivity and positive predictive value under the border-zone criterion. A second table
compares CortSeer and MELD Graph with the same input (T1, T1+T2-FLAIR) under both criteria with the
exact McNemar test. The border-zone comparisons were not prespecified.

Files written to ``--out``: ``border_zone.csv`` and ``border_zone_paired_tests.csv``.

Usage
-----
    python -m cortseer.border_zone --results internal=RESULTS --meld internal=MELD_RESULTS \\
        --fcd-cases internal=OUT/internal_fcd_cases.csv --out OUT
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from cortseer.compare import CONFIGURATIONS, configuration_seed, load_per_case, load_run, parse_cohorts, subset
from cortseer.detection import bootstrap_ratio_interval
from cortseer.stats import format_count, mcnemar_exact, short_p

MELD = {"MELD_T1": "MELD Graph T1", "MELD_T1FLAIR": "MELD Graph T1+T2-FLAIR"}
SAME_INPUT = [("T1", "T1-only", "MELD_T1"), ("T1+T2-FLAIR", "T1_FLAIR", "MELD_T1FLAIR")]


def criterion_metrics(table: pd.DataFrame, criterion: str, seed: int, iterations: int) -> dict:
    detected = table["detected_%s" % criterion].to_numpy(float)
    found = table["lesions_detected_%s" % criterion].to_numpy(float)
    lesions = table.n_lesions.to_numpy(float)
    true_positives = table["true_positive_clusters_%s" % criterion].to_numpy(float)
    clusters = table.n_clusters.to_numpy(float)
    return {"k": int(detected.sum()), "n": len(detected),
            "ci": bootstrap_ratio_interval(detected, np.ones_like(detected), iterations, seed),
            "lk": int(found.sum()), "ln": int(lesions.sum()),
            "lci": bootstrap_ratio_interval(found, lesions, iterations, seed + 1),
            "tp": int(true_positives.sum()), "nc": int(clusters.sum()),
            "pci": bootstrap_ratio_interval(true_positives, clusters, iterations, seed + 2)}


def method_name(model: str) -> str:
    return MELD[model] if model in MELD else "CortSeer " + CONFIGURATIONS[model].replace("Union", "union")


def row(set_label: str, model: str, table: pd.DataFrame, seed: int, iterations: int) -> dict:
    overlap = criterion_metrics(table, "overlap", seed, iterations)
    border = criterion_metrics(table, "border", seed, iterations)
    return {"Set": set_label, "Method": method_name(model), "Patients": overlap["n"],
            "Sensitivity, patient, overlap": format_count(overlap["k"], overlap["n"], overlap["ci"]),
            "Sensitivity, patient, border zone": format_count(border["k"], border["n"], border["ci"]),
            "Patients gained": border["k"] - overlap["k"],
            "Sensitivity, lesion, border zone": format_count(border["lk"], border["ln"], border["lci"]),
            "Positive predictive value, border zone": format_count(border["tp"], border["nc"], border["pci"])}


def parse_arguments(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m cortseer.border_zone", description=__doc__.splitlines()[0])
    parser.add_argument("--results", action="append", required=True,
                        help="COHORT=FOLDER, CortSeer output folder of cortseer.detection")
    parser.add_argument("--meld", action="append", default=None, help="COHORT=FOLDER, MELD Graph output folder")
    parser.add_argument("--fcd-cases", action="append", default=None,
                        help="COHORT=FILE, eligible FCD patients written by cortseer.fcd_comparison")
    parser.add_argument("--iterations", type=int, default=10000)
    parser.add_argument("--out", required=True)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    arguments = parse_arguments(argv)
    results = parse_cohorts(arguments.results, "--results")
    meld_dirs = parse_cohorts(arguments.meld, "--meld")
    fcd = parse_cohorts(arguments.fcd_cases, "--fcd-cases")
    rows, tests = [], []
    for name, folder in results.items():
        title = name.capitalize()
        per_case = load_run(folder)
        for model in CONFIGURATIONS:
            rows.append(row("%s, all patients" % title, model, per_case[model], configuration_seed(model, 0),
                            arguments.iterations))
        if name not in meld_dirs:
            continue
        if name not in fcd:
            raise ValueError("cohort %s: --meld needs --fcd-cases" % name)
        cases = pd.read_csv(fcd[name]).case.tolist()
        per_case.update({m: load_per_case(os.path.join(meld_dirs[name], "per_case_%s.csv" % m)) for m in MELD})
        for model in list(CONFIGURATIONS) + list(MELD):
            rows.append(row("%s, FCD only" % title, model, subset(per_case[model], cases, method_name(model)), 0,
                            arguments.iterations))
        for inputs, model, arm in SAME_INPUT:
            a = subset(per_case[model], cases, method_name(model))
            b = subset(per_case[arm], cases, method_name(arm))
            test = {"Cohort": "%s, FCD only" % title, "Input (both methods)": inputs, "Patients": len(cases)}
            for criterion, label in [("overlap", "overlap"), ("border", "border zone")]:
                p, a_only, b_only = mcnemar_exact(a["detected_%s" % criterion].to_numpy(),
                                                  b["detected_%s" % criterion].to_numpy())
                test.update({"CortSeer, %s" % label: format_count(int(a["detected_%s" % criterion].sum()), len(cases)),
                             "MELD Graph, %s" % label: format_count(int(b["detected_%s" % criterion].sum()), len(cases)),
                             "Discordant, %s (CortSeer only/MELD Graph only)" % label: "%d/%d" % (a_only, b_only),
                             "P value, %s" % label: short_p(p, space=True)})
            tests.append(test)
    os.makedirs(arguments.out, exist_ok=True)
    table, paired = pd.DataFrame(rows), pd.DataFrame(tests)
    table.to_csv(os.path.join(arguments.out, "border_zone.csv"), index=False)
    paired.to_csv(os.path.join(arguments.out, "border_zone_paired_tests.csv"), index=False)
    print(table.to_string(index=False))
    if len(paired):
        print()
        print(paired.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
