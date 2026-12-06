"""Per-lesion sensitivity, cluster positive predictive value and Dice of CortSeer and MELD Graph in the
patients of the FCD comparison (Table 4, columns other than patient-level sensitivity).

These comparisons were added after the primary analysis (post hoc) and are not corrected for multiple
comparisons. Each CortSeer configuration is compared with the MELD Graph input that uses the same
images; CortSeer T2-FLAIR is compared with MELD Graph T1+T2-FLAIR.

- Per-lesion sensitivity: exact McNemar test on paired lesions; 95% CI by bootstrap of patients.
- Cluster positive predictive value: the two methods predict different clusters, so the difference is
  tested with a paired bootstrap of patients (10,000 resamples): percentile CI of the difference and a
  two-sided bootstrap P value.
- Dice: Wilcoxon signed-rank test in patients detected by both methods (whole binarized masks).

Usage
-----
    python -m cortseer.meld_secondary --label internal --cortseer RESULTS --meld MELD_RESULTS \\
        --fcd-cases TABLES/internal_fcd_cases.csv --out OUT
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from cortseer.stats import mcnemar_exact, short_p

ITERATIONS = 10000
# (CortSeer label, per-case key, per-lesion key, MELD Graph label, MELD Graph key)
PAIRS = [("CortSeer T2-FLAIR", "FLAIR-only", "FLAIR-only", "MELD Graph T1+T2-FLAIR", "MELD_T1FLAIR"),
         ("CortSeer T1+T2-FLAIR", "T1_FLAIR", "T1+FLAIR", "MELD Graph T1+T2-FLAIR", "MELD_T1FLAIR"),
         ("CortSeer T1", "T1-only", "T1-only", "MELD Graph T1", "MELD_T1")]


def resample_index(n: int, seed: int, iterations: int = ITERATIONS) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, (iterations, n))


def ratio_interval(numerators, denominators, index: np.ndarray) -> Tuple[Tuple[float, float], np.ndarray]:
    numerators = np.asarray(numerators, float)
    denominators = np.asarray(denominators, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        estimates = numerators[index].sum(1) / denominators[index].sum(1)
    low, high = np.nanpercentile(estimates, [2.5, 97.5])
    return (float(low), float(high)), estimates


def paired_ratio_difference(num_a, den_a, num_b, den_b, seed: int = 3) -> Tuple[float, Tuple[float, float], float]:
    """Observed difference of two pooled ratios, percentile CI and two-sided P from a paired bootstrap."""
    index = resample_index(len(num_a), seed)
    _, a = ratio_interval(num_a, den_a, index)
    _, b = ratio_interval(num_b, den_b, index)
    difference = a - b
    difference = difference[np.isfinite(difference)]
    observed = np.sum(num_a) / np.sum(den_a) - np.sum(num_b) / np.sum(den_b)
    p = min(1.0, 2 * min((difference <= 0).mean(), (difference >= 0).mean()))
    low, high = np.percentile(difference, [2.5, 97.5])
    return float(observed), (float(low), float(high)), float(p)


def text(k: int, n: int, ci: Tuple[float, float]) -> str:
    return "%.1f (%d/%d) [%.1f, %.1f]" % (100.0 * k / n, k, n, 100 * ci[0], 100 * ci[1])


def iqr_text(values: np.ndarray) -> str:
    return "%.2f (%.2f–%.2f)" % (np.median(values), *np.percentile(values, [25, 75]))


def compare(per_case: Dict[str, pd.DataFrame], per_lesion: Dict[str, pd.Series], cases: Sequence[str]) -> pd.DataFrame:
    """per_case[key]: per-case table indexed by case; per_lesion[key]: lesion detection indexed by (case, lesion_id)."""
    rows = []
    for label_a, key_a, lesion_key_a, label_b, key_b in PAIRS:
        a = per_case[key_a].reindex(cases)
        b = per_case[key_b].reindex(cases)
        if a.detected_overlap.isna().any() or b.detected_overlap.isna().any():
            raise ValueError("cases missing from the per-case tables of %s or %s" % (key_a, key_b))
        lesions_a, lesions_b = per_lesion[lesion_key_a], per_lesion[key_b]
        wanted = set(cases)
        keys = [k for k in lesions_a.index if k[0] in wanted]
        detected_a = lesions_a.loc[keys].astype(bool).values
        detected_b = lesions_b.loc[keys].astype(bool).values
        if int(detected_a.sum()) != int(a.lesions_detected_overlap.sum()) or \
                int(detected_b.sum()) != int(b.lesions_detected_overlap.sum()):
            raise ValueError("per-lesion and per-case lesion counts disagree for %s or %s" % (key_a, key_b))
        p_lesion, only_a, only_b = mcnemar_exact(detected_a, detected_b)
        n_lesions = a.n_lesions.values.astype(float)
        ci_a, _ = ratio_interval(a.lesions_detected_overlap.values, n_lesions, resample_index(len(cases), 0))
        ci_b, _ = ratio_interval(b.lesions_detected_overlap.values, n_lesions, resample_index(len(cases), 0))
        tp_a, clusters_a = a.true_positive_clusters_overlap.values, a.n_clusters.values
        tp_b, clusters_b = b.true_positive_clusters_overlap.values, b.n_clusters.values
        ppv_ci_a, _ = ratio_interval(tp_a, clusters_a, resample_index(len(cases), 2))
        ppv_ci_b, _ = ratio_interval(tp_b, clusters_b, resample_index(len(cases), 2))
        difference, difference_ci, p_ppv = paired_ratio_difference(tp_a, clusters_a, tp_b, clusters_b)
        both = (a.detected_overlap == 1).values & (b.detected_overlap == 1).values
        dice_a = a.dice.values[both].astype(float)
        dice_b = b.dice.values[both].astype(float)
        p_dice = float(wilcoxon(dice_a, dice_b).pvalue) if both.sum() >= 2 and np.any(dice_a != dice_b) else float("nan")
        rows.append({
            "comparison": "%s vs %s" % (label_a, label_b), "patients": len(cases), "lesions": len(keys),
            "lesion_sensitivity_a": text(int(detected_a.sum()), len(keys), ci_a),
            "lesion_sensitivity_b": text(int(detected_b.sum()), len(keys), ci_b),
            "lesions_a_only": only_a, "lesions_b_only": only_b,
            "lesion_p": p_lesion, "lesion_p_text": short_p(p_lesion),
            "ppv_a": text(int(tp_a.sum()), int(clusters_a.sum()), ppv_ci_a),
            "ppv_b": text(int(tp_b.sum()), int(clusters_b.sum()), ppv_ci_b),
            "ppv_difference": "%.1f [%.1f, %.1f]" % (100 * difference, 100 * difference_ci[0], 100 * difference_ci[1]),
            "ppv_p": p_ppv, "ppv_p_text": short_p(p_ppv),
            "dice_patients_detected_by_both": int(both.sum()),
            "dice_a": iqr_text(dice_a) if both.any() else "not estimable",
            "dice_b": iqr_text(dice_b) if both.any() else "not estimable",
            "dice_p": p_dice, "dice_p_text": short_p(p_dice) if p_dice == p_dice else "not estimable",
        })
    return pd.DataFrame(rows)


def load(cortseer: str, meld: str):
    per_case = {m: pd.read_csv(os.path.join(cortseer, "per_case_%s.csv" % m)).set_index("case")
                for m in ["FLAIR-only", "T1_FLAIR", "T1-only"]}
    per_case.update({m: pd.read_csv(os.path.join(meld, "per_case_%s.csv" % m)).set_index("case")
                     for m in ["MELD_T1FLAIR", "MELD_T1"]})
    lesions_cortseer = pd.read_csv(os.path.join(cortseer, "per_lesion.csv")).set_index(["case", "lesion_id"])
    lesions_meld = pd.read_csv(os.path.join(meld, "per_lesion.csv")).set_index(["case", "lesion_id"])
    per_lesion = {m: lesions_cortseer["%s_detected_overlap" % m] for m in ["FLAIR-only", "T1+FLAIR", "T1-only"]}
    per_lesion.update({m: lesions_meld["%s_detected_overlap" % m] for m in ["MELD_T1FLAIR", "MELD_T1"]})
    return per_case, per_lesion


def self_test() -> None:
    generator = np.random.default_rng(1)
    cases = ["c%d" % i for i in range(120)]

    def table(rate: float, false_positives: float, dice: float) -> pd.DataFrame:
        detected = generator.random(120) < rate
        extra = generator.poisson(false_positives, 120)
        return pd.DataFrame({"n_lesions": 1, "detected_overlap": detected.astype(int),
                             "lesions_detected_overlap": detected.astype(int),
                             "true_positive_clusters_overlap": detected.astype(int),
                             "n_clusters": detected.astype(int) + extra,
                             "dice": np.where(detected, np.clip(generator.normal(dice, 0.1, 120), 0, 1), 0)}, index=cases)

    good, poor = table(0.9, 0.1, 0.75), table(0.5, 1.0, 0.45)
    index = pd.MultiIndex.from_tuples([(c, 1) for c in cases])
    per_case = {"FLAIR-only": good, "T1_FLAIR": good, "T1-only": good, "MELD_T1FLAIR": poor, "MELD_T1": poor}
    per_lesion = {k: pd.Series(v.detected_overlap.values, index=index) for k, v in
                  {"FLAIR-only": good, "T1+FLAIR": good, "T1-only": good, "MELD_T1FLAIR": poor, "MELD_T1": poor}.items()}
    row = compare(per_case, per_lesion, cases).iloc[0]
    assert row.lesion_p < 1e-4 and row.ppv_p < 0.01 and row.dice_p < 0.01, row
    same = compare({k: good for k in per_case}, {k: per_lesion["FLAIR-only"] for k in per_lesion}, cases).iloc[0]
    assert same.lesion_p == 1.0 and same.ppv_p == 1.0, same
    print("Self-test complete: 0 check(s) failed.")


def parse_arguments(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m cortseer.meld_secondary", description=__doc__.splitlines()[0])
    parser.add_argument("--label", help="prefix of the output file, e.g. internal or external")
    parser.add_argument("--cortseer", help="CortSeer output folder of cortseer.detection")
    parser.add_argument("--meld", help="MELD Graph output folder of cortseer.detection")
    parser.add_argument("--fcd-cases", help="eligible FCD patients written by cortseer.fcd_comparison")
    parser.add_argument("--out")
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    arguments = parse_arguments(argv)
    self_test()
    if arguments.self_test:
        return 0
    for name in ["label", "cortseer", "meld", "fcd_cases", "out"]:
        if getattr(arguments, name) is None:
            raise SystemExit("--%s is required" % name.replace("_", "-"))
    os.makedirs(arguments.out, exist_ok=True)
    cases = pd.read_csv(arguments.fcd_cases).case.astype(str).tolist()
    per_case, per_lesion = load(arguments.cortseer, arguments.meld)
    result = compare(per_case, per_lesion, cases)
    result.insert(0, "cohort", arguments.label)
    result.to_csv(os.path.join(arguments.out, "%s_meld_lesion_ppv_dice.csv" % arguments.label), index=False)
    show = ["comparison", "lesion_sensitivity_a", "lesion_sensitivity_b", "lesion_p_text", "ppv_a", "ppv_b",
            "ppv_p_text", "dice_a", "dice_b", "dice_p_text"]
    print(result[show].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
