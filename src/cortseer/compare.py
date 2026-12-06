"""Patient-subset metrics and paired comparisons computed from per-case evaluation files.

Every method, CortSeer or comparator, is scored by ``cortseer.detection`` on the same instance maps,
so a subset analysis only needs the per-case files and a list of cases. Confidence intervals are
patient-level percentile bootstrap intervals (10,000 iterations; seed 0 for sensitivity, seed 2 for
positive predictive value, as for the first model of an evaluation run). The subgroup helpers at the
end keep the seed of each CortSeer configuration in the run instead.
"""

from __future__ import annotations

import os
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from cortseer.detection import bootstrap_ratio_interval
from cortseer.stats import format_p, mcnemar_exact


def load_per_case(path: str) -> pd.DataFrame:
    return pd.read_csv(path).set_index("case")


def subset(per_case: pd.DataFrame, cases: Sequence[str], label: str) -> pd.DataFrame:
    table = per_case.reindex(list(cases))
    missing = table.index[table.detected_overlap.isna()].tolist()
    if missing:
        raise ValueError("%s: %d cases missing, e.g. %s" % (label, len(missing), missing[:3]))
    return table


def metrics(per_case: pd.DataFrame, cases: Sequence[str], label: str, iterations: int = 10000) -> dict:
    """Patient sensitivity, pooled cluster PPV and Dice of detected patients for a set of cases."""
    table = subset(per_case, cases, label)
    detected = table.detected_overlap.astype(float).to_numpy()
    true_positives = table.true_positive_clusters_overlap.astype(float).to_numpy()
    clusters = table.n_clusters.astype(float).to_numpy()
    sensitivity_ci = bootstrap_ratio_interval(detected, np.ones_like(detected), iterations, 0)
    ppv_ci = bootstrap_ratio_interval(true_positives, clusters, iterations, 2)
    dice = table.dice[table.detected_overlap == 1].astype(float)
    k, n = int(detected.sum()), len(detected)
    tp, nc = int(true_positives.sum()), int(clusters.sum())
    return {
        "method": label, "patients": n, "detected": k, "sens": 100 * k / n,
        "sens_ci_low": 100 * sensitivity_ci[0], "sens_ci_high": 100 * sensitivity_ci[1],
        "tp_clusters": tp, "pred_clusters": nc,
        "ppv": 100 * tp / nc if nc else float("nan"),
        "ppv_ci_low": 100 * ppv_ci[0], "ppv_ci_high": 100 * ppv_ci[1],
        "dice_median": float(dice.median()) if len(dice) else float("nan"),
        "dice_q1": float(dice.quantile(.25)) if len(dice) else float("nan"),
        "dice_q3": float(dice.quantile(.75)) if len(dice) else float("nan"),
        "no_predicted_cluster": int((table.n_clusters == 0).sum()),
        "sens_text": "%.1f (%d/%d) [%.1f, %.1f]" % (100 * k / n, k, n, 100 * sensitivity_ci[0],
                                                    100 * sensitivity_ci[1]),
        "ppv_text": ("%.1f (%d/%d) [%.1f, %.1f]" % (100 * tp / nc, tp, nc, 100 * ppv_ci[0], 100 * ppv_ci[1])
                     if nc else "not estimable"),
        "dice_text": ("%.2f (%.2f–%.2f)" % (dice.median(), dice.quantile(.25), dice.quantile(.75))
                      if len(dice) else "not estimable"),
    }


def paired(per_case_a: pd.DataFrame, per_case_b: pd.DataFrame, cases: Sequence[str],
           label_a: str, label_b: str) -> dict:
    """Exact McNemar test of patient-level detection between two methods on the same patients."""
    a = subset(per_case_a, cases, label_a).detected_overlap.astype(bool).to_numpy()
    b = subset(per_case_b, cases, label_b).detected_overlap.astype(bool).to_numpy()
    p, a_only, b_only = mcnemar_exact(a, b)
    return {"comparison": "%s vs %s" % (label_a, label_b), "n": len(cases),
            "detected_a": int(a.sum()), "detected_b": int(b.sum()),
            "a_only": a_only, "b_only": b_only, "p_exact_mcnemar": p, "p_text": format_p(p)}


# Subgroups of one evaluation run.
#
# The subgroup tables recompute intervals for subsets of the cases of an evaluation run. Each
# CortSeer configuration keeps the seed it has in the run (100 x its position, plus 0 for patient
# sensitivity, 1 for lesion sensitivity and 2 for positive predictive value), and a subset is
# resampled in the row order of the per-case file, so that a subset equal to the whole run
# reproduces the interval of the run.

CONFIGURATIONS = {"FLAIR-only": "T2-FLAIR", "T1-only": "T1", "T1_FLAIR": "T1+T2-FLAIR", "Union": "Union"}
PER_LESION_KEYS = {"FLAIR-only": "FLAIR-only", "T1-only": "T1-only", "T1_FLAIR": "T1+FLAIR", "Union": "Union"}
SEED_STEP = 100


def configuration_seed(model: str, kind: int) -> int:
    """Seed of a CortSeer configuration in the evaluation run; kind 0, 1, 2 as above."""
    return SEED_STEP * list(CONFIGURATIONS).index(model) + kind


def group_metrics(per_case: pd.DataFrame, cases: Sequence[str], seed: int = 0,
                  iterations: int = 10000) -> dict:
    """Counts and bootstrap intervals of the cases of ``per_case`` that are in ``cases``.

    Cases without a row (for example patients without 3D T1 in a T1 configuration) drop out.
    Seeds are ``seed``, ``seed + 1`` and ``seed + 2`` for patient sensitivity, lesion sensitivity
    and positive predictive value.
    """
    table = per_case[per_case.index.isin(set(cases))]
    out = {"patients": len(table)}
    if not len(table):
        return out
    detected = table.detected_overlap.to_numpy(float)
    found = table.lesions_detected_overlap.to_numpy(float)
    lesions = table.n_lesions.to_numpy(float)
    true_positives = table.true_positive_clusters_overlap.to_numpy(float)
    clusters = table.n_clusters.to_numpy(float)
    dice = table.dice[table.detected_overlap == 1].astype(float)
    out.update({
        "detected": int(detected.sum()),
        "sens_ci": bootstrap_ratio_interval(detected, np.ones_like(detected), iterations, seed),
        "lesions_detected": int(found.sum()), "lesions": int(lesions.sum()),
        "lesion_ci": bootstrap_ratio_interval(found, lesions, iterations, seed + 1),
        "tp_clusters": int(true_positives.sum()), "clusters": int(clusters.sum()),
        "ppv_ci": bootstrap_ratio_interval(true_positives, clusters, iterations, seed + 2),
        "fp_mean": float(table.false_positive_clusters_overlap.mean()),
        "dice": (float(dice.median()), float(dice.quantile(.25)), float(dice.quantile(.75))) if len(dice) else None,
    })
    return out


def lesion_sensitivity(lesions: pd.DataFrame, column: str, seed: int,
                       iterations: int = 10000) -> Tuple[int, int, Tuple[float, float], int]:
    """Lesion sensitivity of a set of lesions (rows with ``case`` and a 0/1 ``column``).

    Lesions without a result (NaN) drop out. The bootstrap resamples the patients that contribute
    lesions, in sorted case order. Returns detected, lesions, interval and patients.
    """
    scored = lesions[lesions[column].notna()]
    if not len(scored):
        return 0, 0, (float("nan"), float("nan")), 0
    per_patient = scored.groupby("case")[column].agg(["sum", "count"])
    interval = bootstrap_ratio_interval(per_patient["sum"].to_numpy(float), per_patient["count"].to_numpy(float),
                                        iterations, seed)
    return int(per_patient["sum"].sum()), int(per_patient["count"].sum()), interval, len(per_patient)


def parse_cohorts(items: Optional[Sequence[str]], option: str) -> Dict[str, str]:
    """``COHORT=PATH`` arguments in the order given."""
    out: Dict[str, str] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError("%s expects COHORT=PATH, received %r" % (option, item))
        name, path = item.split("=", 1)
        if name in out:
            raise ValueError("%s: cohort %r given twice" % (option, name))
        out[name] = path
    return out


def load_run(folder: str, models: Sequence[str] = tuple(CONFIGURATIONS)) -> Dict[str, pd.DataFrame]:
    return {m: load_per_case(os.path.join(folder, "per_case_%s.csv" % m)) for m in models}


def lesion_table(results: str, lesions: pd.DataFrame, patients: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Per-lesion detection of a run (``det_<model>`` columns) joined to the per-lesion table.

    Volume is taken from the instance map (``lesion_volume_cm3`` of ``per_lesion.csv``). With
    ``patients``, the patient columns dataset, field strength, vendor and sex are added.
    """
    per_lesion = pd.read_csv(os.path.join(results, "per_lesion.csv"))
    keep = [c for c in ["case", "lesion_id", "lesion_group", "diagnosis_basis", "hemisphere", "lobe"]
            if c in lesions.columns]
    joined = per_lesion.drop(columns=[c for c in ("hemisphere", "lobe") if c in per_lesion.columns]).merge(
        lesions[keep], on=["case", "lesion_id"], how="left", validate="one_to_one")
    if joined.lesion_group.isna().any():
        missing = joined.loc[joined.lesion_group.isna(), ["case", "lesion_id"]].head(3).values.tolist()
        raise ValueError("lesions missing from the per-lesion table, e.g. %s" % missing)
    for model, key in PER_LESION_KEYS.items():
        joined["det_" + model] = joined["%s_detected_overlap" % key]
        joined["border_" + model] = joined["%s_detected_border" % key]
    if patients is not None:
        table = patients.set_index("case")
        for column in ["dataset", "field_strength_t", "vendor", "sex"]:
            if column in table:
                joined[column] = joined.case.map(table[column])
    return joined
