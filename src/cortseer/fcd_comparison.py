"""Comparison with MELD Graph in patients whose lesions are all focal cortical dysplasia (Table 4).

MELD Graph predictions are scored with ``cortseer.detection`` on the same instance maps as CortSeer
(no minimum cluster size, so MELD Graph keeps its own thresholds), giving per-case files
``per_case_MELD_T1.csv`` and ``per_case_MELD_T1FLAIR.csv``. CortSeer is taken from the primary
evaluation (0.10 mL minimum cluster volume).

Eligibility follows the intended use of MELD Graph: every lesion of the patient is FCD, a 3D
T1-weighted acquisition is available (the patient is in the CortSeer T1 per-case file), and the
patient was at least ``--min-age`` years old at the scan. Ages reported as bins are eligible only
when the whole bin is at or above the limit; bins that straddle the limit are excluded and listed.

Bootstrap intervals resample patients in a fixed order. By default the eligible patients are sorted
by case name; ``--case-order`` gives another order (a CSV with a ``case`` column that lists every
eligible patient). The external test set of the article uses the order of the contributing
institution's pseudonym keys.

Usage
-----
    python -m cortseer.fcd_comparison --label internal --cortseer RESULTS --meld MELD_RESULTS \\
        --patients data/patients.csv --lesions data/lesions.csv --out OUT
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import List, Optional, Sequence, Tuple

import pandas as pd

from cortseer.compare import load_per_case, metrics, paired

CORTSEER = {"FLAIR-only": "CortSeer T2-FLAIR", "T1-only": "CortSeer T1",
            "T1_FLAIR": "CortSeer T1+T2-FLAIR", "Union": "CortSeer union"}
MELD = {"MELD_T1": "MELD Graph, T1", "MELD_T1FLAIR": "MELD Graph, T1+T2-FLAIR"}
PAIRS = [("FLAIR-only", "MELD_T1FLAIR"), ("FLAIR-only", "MELD_T1"), ("T1_FLAIR", "MELD_T1FLAIR"),
         ("T1-only", "MELD_T1"), ("Union", "MELD_T1FLAIR")]


def age_class(low, high, minimum: float) -> str:
    if pd.isna(low) or pd.isna(high):
        return "unknown"
    if high < minimum:
        return "under"
    if low < minimum:
        return "ambiguous"
    return "eligible"


def eligibility(patients: pd.DataFrame, lesions: pd.DataFrame, common: Sequence[str],
                minimum_age: float, order: Optional[Sequence[str]] = None) -> Tuple[List[str], List[Tuple[str, object]]]:
    fcd = lesions.groupby("case").lesion_group.apply(lambda g: bool((g == "FCD").all()))
    all_fcd = sorted(fcd.index[fcd])
    with_t1 = [c for c in all_fcd if c in set(common)]
    ages = patients.set_index("case")
    classes = {c: age_class(ages.at[c, "age_low"], ages.at[c, "age_high"], minimum_age) for c in all_fcd}
    under = [c for c in all_fcd if classes[c] == "under"]
    no_t1 = [c for c in all_fcd if classes[c] != "under" and c not in set(common)]
    unclear = [c for c in with_t1 if classes[c] in ("ambiguous", "unknown")]
    eligible = [c for c in with_t1 if classes[c] == "eligible"]
    if order is not None:
        position = {c: k for k, c in enumerate(order)}
        unlisted = [c for c in eligible if c not in position]
        if unlisted:
            raise ValueError("eligible patients missing from the case order: %s" % unlisted)
        eligible = sorted(eligible, key=position.get)
    # Exclusions are counted in the order of Table S6: age first, then the 3D T1-weighted acquisition.
    flow = [("patients with every lesion FCD", len(all_fcd)),
            ("excluded, age < %g y" % minimum_age, len(under)),
            ("excluded, no 3D T1-weighted acquisition", len(no_t1)),
            ("excluded, age bin straddles %g y or unknown: %s" % (
                minimum_age, ", ".join("%s [%s]" % (c, ages.at[c, "age_at_scan"]) for c in unclear) or "none"),
             len(unclear)),
            ("eligible", len(eligible))]
    return eligible, flow


def parse_arguments(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m cortseer.fcd_comparison", description=__doc__.splitlines()[0])
    parser.add_argument("--label", required=True)
    parser.add_argument("--cortseer", required=True, help="CortSeer output folder of cortseer.detection")
    parser.add_argument("--meld", required=True, help="MELD Graph output folder of cortseer.detection")
    parser.add_argument("--patients", required=True, help="per-patient table with case, age_low, age_high")
    parser.add_argument("--lesions", required=True, help="per-lesion table with case, lesion_group")
    parser.add_argument("--min-age", type=float, default=4.0)
    parser.add_argument("--case-order", default=None, help="CSV with a case column: order used for resampling")
    parser.add_argument("--out", required=True)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    arguments = parse_arguments(argv)
    os.makedirs(arguments.out, exist_ok=True)
    per_case = {m: load_per_case(os.path.join(arguments.cortseer, "per_case_%s.csv" % m)) for m in CORTSEER}
    per_case.update({m: load_per_case(os.path.join(arguments.meld, "per_case_%s.csv" % m)) for m in MELD})
    labels = {**CORTSEER, **MELD}
    patients = pd.read_csv(arguments.patients)
    lesions = pd.read_csv(arguments.lesions)
    order = pd.read_csv(arguments.case_order).case.astype(str).tolist() if arguments.case_order else None
    cases, flow = eligibility(patients, lesions, per_case["T1-only"].index, arguments.min_age, order)
    missing = {m: [c for c in cases if c not in per_case[m].index] for m in MELD}
    flow.append(("eligible without MELD Graph T1 / T1+T2-FLAIR output", "%d / %d" % (
        len(missing["MELD_T1"]), len(missing["MELD_T1FLAIR"]))))
    if any(missing.values()):
        raise ValueError("eligible patients without a MELD Graph result: %s" % missing)

    rows = pd.DataFrame([metrics(per_case[m], cases, labels[m]) for m in labels])
    tests = pd.DataFrame([paired(per_case[a], per_case[b], cases, labels[a], labels[b].replace(",", ""))
                          for a, b in PAIRS])
    prefix = os.path.join(arguments.out, arguments.label)
    rows.to_csv(prefix + "_fcd_comparator.csv", index=False)
    tests.to_csv(prefix + "_fcd_paired_tests.csv", index=False)
    pd.DataFrame(flow, columns=["step", "n"]).to_csv(prefix + "_fcd_eligibility.csv", index=False)
    pd.DataFrame({"case": cases}).to_csv(prefix + "_fcd_cases.csv", index=False)
    for step, n in flow:
        print("  %s  %s" % (n, step))
    print(rows[["method", "sens_text", "ppv_text", "dice_text", "no_predicted_cluster"]].to_string(index=False))
    print(tests[["comparison", "n", "a_only", "b_only", "p_text"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
