"""Dice similarity coefficient among detected patients by CortSeer configuration (Section S11, Figure S3).

Dice is computed by ``cortseer.detection`` on whole binarized masks. The three single configurations
are compared pairwise with the Wilcoxon signed-rank test in patients detected by both
configurations, with Holm correction within each cohort. The union is shown for reference and is
not tested.

Usage
-----
    python -m cortseer.dice --results internal=RESULTS_INTERNAL --results external=RESULTS_EXTERNAL --out OUT
"""

from __future__ import annotations

import argparse
import os
import sys
from itertools import combinations
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from cortseer.stats import short_p

KEYS = {"T2-FLAIR": "FLAIR-only", "T1+T2-FLAIR": "T1_FLAIR", "T1": "T1-only", "Union": "Union"}
TESTED = ["T2-FLAIR", "T1+T2-FLAIR", "T1"]
COLOURS = {"T2-FLAIR": "#1f4e9c", "T1+T2-FLAIR": "#009e73", "T1": "#e69f00", "Union": "#cc79a7"}


def holm(p_values: Sequence[float]) -> np.ndarray:
    p = np.asarray(p_values, float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def analyse(per_case: Dict[str, pd.DataFrame], cohort: str):
    summary, tests = [], []
    for name in KEYS:
        detected = per_case[name][per_case[name].detected_overlap == 1].dice
        summary.append({"cohort": cohort, "configuration": name, "detected_patients": len(detected),
                        "dice_median": float(detected.median()), "dice_q1": float(detected.quantile(0.25)),
                        "dice_q3": float(detected.quantile(0.75)),
                        "dice_median_iqr": "%.2f (%.2f–%.2f)" % (detected.median(), detected.quantile(0.25),
                                                                detected.quantile(0.75))})
    raw = []
    for a, b in combinations(TESTED, 2):
        common = per_case[a].index.intersection(per_case[b].index)
        both = (per_case[a].loc[common].detected_overlap == 1) & (per_case[b].loc[common].detected_overlap == 1)
        x = per_case[a].loc[common][both].dice
        y = per_case[b].loc[common][both].dice
        p = float(wilcoxon(x, y).pvalue)
        raw.append(p)
        tests.append({"cohort": cohort, "comparison": "%s vs %s" % (a, b), "patients_detected_by_both": int(both.sum()),
                      "median_difference": float(np.median(x.values - y.values)), "p_wilcoxon": p})
    for test, adjusted in zip(tests, holm(raw)):
        test["p_holm"] = float(adjusted)
        test["p_holm_text"] = short_p(float(adjusted))
    return pd.DataFrame(summary), pd.DataFrame(tests)


def plot(per_case_by_cohort: Dict[str, Dict[str, pd.DataFrame]], tests: pd.DataFrame, out: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.spines.top": False,
                                "axes.spines.right": False, "savefig.dpi": 300})
    import matplotlib.pyplot as plt
    names = list(KEYS)
    figure, axes = plt.subplots(1, len(per_case_by_cohort), figsize=(7.2, 3.4), sharey=True)
    axes = np.atleast_1d(axes)
    for axis, (cohort, per_case), letter in zip(axes, per_case_by_cohort.items(), "AB"):
        for j, name in enumerate(names):
            detected = per_case[name][per_case[name].detected_overlap == 1].dice
            violin = axis.violinplot(detected, positions=[j], widths=0.8, showextrema=False)
            for body in violin["bodies"]:
                body.set_facecolor(COLOURS[name])
                body.set_alpha(0.45)
            axis.boxplot(detected, positions=[j], widths=0.18, showfliers=False, medianprops={"color": "k"})
            axis.text(j, -0.07, "n = %d" % len(detected), ha="center", fontsize=7)
        top = 1.02
        for _, test in tests[tests.cohort == cohort].iterrows():
            a, b = test.comparison.split(" vs ")
            i, k = names.index(a), names.index(b)
            axis.plot([i, i, k, k], [top, top + 0.015, top + 0.015, top], color="k", lw=0.7)
            label = "P < .001" if test.p_holm < 0.001 else "P = " + short_p(float(test.p_holm))
            axis.text((i + k) / 2, top + 0.02, label, ha="center", fontsize=6.5)
            top += 0.075
        axis.set_xticks(range(len(names)))
        axis.set_xticklabels(names, fontsize=8)
        axis.set_ylim(-0.1, 1.27)
        axis.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        axis.set_title("%s  %s testing" % (letter, cohort.capitalize()), loc="left", fontweight="bold")
    axes[0].set_ylabel("Dice similarity coefficient\n(detected patients)")
    figure.tight_layout()
    for extension in ("png", "tiff", "pdf"):
        figure.savefig("%s.%s" % (out, extension), dpi=300, bbox_inches="tight")
    print("wrote %s.png, .tiff, .pdf" % out)


def self_test() -> None:
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    generator = np.random.default_rng(0)
    cases = ["c%d" % i for i in range(60)]
    base = generator.uniform(0.5, 0.9, 60)
    per_case = {name: pd.DataFrame({"detected_overlap": 1, "dice": base - (0.2 if name == "T1" else 0.0)
                                    + generator.normal(0, 0.01, 60)}, index=cases) for name in KEYS}
    _, tests = analyse(per_case, "test")
    p = tests.set_index("comparison").p_holm
    assert p["T2-FLAIR vs T1"] < 0.001 and p["T2-FLAIR vs T1+T2-FLAIR"] > 0.01, p
    print("Self-test complete: 0 check(s) failed.")


def parse_arguments(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m cortseer.dice", description=__doc__.splitlines()[0])
    parser.add_argument("--results", action="append", default=[], help="COHORT=FOLDER, output folder of cortseer.detection")
    parser.add_argument("--out")
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    arguments = parse_arguments(argv)
    self_test()
    if arguments.self_test:
        return 0
    if not arguments.results or not arguments.out:
        raise SystemExit("--results and --out are required")
    os.makedirs(arguments.out, exist_ok=True)
    cohorts, summaries, all_tests = {}, [], []
    for item in arguments.results:
        cohort, folder = item.split("=", 1)
        per_case = {name: pd.read_csv(os.path.join(folder, "per_case_%s.csv" % key)).set_index("case")
                    for name, key in KEYS.items()}
        summary, tests = analyse(per_case, cohort)
        cohorts[cohort] = per_case
        summaries.append(summary)
        all_tests.append(tests)
    summary = pd.concat(summaries, ignore_index=True)
    tests = pd.concat(all_tests, ignore_index=True)
    summary.to_csv(os.path.join(arguments.out, "dice_by_configuration.csv"), index=False)
    tests.to_csv(os.path.join(arguments.out, "dice_paired_tests.csv"), index=False)
    plot(cohorts, tests, os.path.join(arguments.out, "Figure_dice"))
    print(summary[["cohort", "configuration", "detected_patients", "dice_median_iqr"]].to_string(index=False))
    print(tests[["cohort", "comparison", "patients_detected_by_both", "p_holm_text"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
