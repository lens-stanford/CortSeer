"""Detection in pediatric and adult patients (Results, pediatric performance).

Pediatric means 21 years or younger at the scan. Groups are read from the per-patient table:
definitely pediatric (``pediatric_definite`` = 1), possibly pediatric (``pediatric_possible`` = 1,
which includes the definitely pediatric patients) and adult (``pediatric_possible`` = 0). The two
pediatric groups differ only when ages are 5-year bins that span 21 years; when they are the same
(exact ages, as in the external test set), only "Pediatric" and "Adult" are reported.

Three tables are written:

* patient detection by CortSeer configuration in each group, as detected/assessed (%); the T1,
  T1+T2-FLAIR and union configurations are assessed in the patients with a 3D T1-weighted
  acquisition (the patients in their per-case files);
* the comparison with MELD Graph in the FCD cohort of ``cortseer.fcd_comparison`` (``--fcd-cases``):
  CortSeer T1 against MELD Graph T1 and CortSeer T1+T2-FLAIR against MELD Graph T1+T2-FLAIR, with
  paired exact McNemar tests; CortSeer T2-FLAIR has no MELD Graph counterpart and is given alone;
* detection by CortSeer T2-FLAIR and the union in patients younger than 4 years (upper bound of the
  age bin below 4, or the exact age when no bin is given).

Usage
-----
    python -m cortseer.age_groups --label internal --cortseer RESULTS --meld MELD_RESULTS \\
        --patients data/patients.csv --fcd-cases OUT/internal_fcd_cases.csv --out OUT
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, Optional, Sequence

import pandas as pd

from cortseer.compare import load_per_case, paired, subset

CORTSEER = {"FLAIR-only": "T2-FLAIR", "T1-only": "T1", "T1_FLAIR": "T1+T2-FLAIR", "Union": "Union"}
MELD = ["MELD_T1", "MELD_T1FLAIR"]
SAME_INPUT = [("T1-only", "MELD_T1", "T1"), ("T1_FLAIR", "MELD_T1FLAIR", "T1+T2-FLAIR")]
YOUNGEST = 4.0


def age_groups(patients: pd.DataFrame) -> Dict[str, list]:
    table = patients.set_index("case")
    definite = table.pediatric_definite == 1
    possible = table.pediatric_possible == 1
    if (definite & ~possible).any():
        raise ValueError("definitely pediatric patients must also be possibly pediatric: %s"
                         % table.index[definite & ~possible].tolist()[:3])
    adult = table.index[table.pediatric_possible == 0].tolist()
    if (definite == possible).all():
        return {"Pediatric": table.index[definite].tolist(), "Adult": adult}
    return {"Definitely pediatric": table.index[definite].tolist(),
            "Possibly pediatric": table.index[possible].tolist(), "Adult": adult}


def assessed(per_case: pd.DataFrame, cases: Sequence[str]) -> pd.Series:
    """Detection of the cases scored by a configuration (patients without 3D T1 drop out)."""
    return per_case.detected_overlap.reindex(list(cases)).dropna().astype(int)


def fraction(outcomes: pd.Series) -> str:
    if not len(outcomes):
        return "0/0"
    return "%d/%d (%.1f)" % (outcomes.sum(), len(outcomes), 100 * outcomes.mean())


def detection_table(per_case: Dict[str, pd.DataFrame], groups: Dict[str, list]) -> pd.DataFrame:
    rows = []
    for group, cases in groups.items():
        subset(per_case["FLAIR-only"], cases, "CortSeer T2-FLAIR")
        rows.append({"group": group, "patients": len(cases),
                     **{name: fraction(assessed(per_case[model], cases)) for model, name in CORTSEER.items()}})
    return pd.DataFrame(rows)


def fcd_table(per_case: Dict[str, pd.DataFrame], groups: Dict[str, list], fcd_cases: Sequence[str]) -> pd.DataFrame:
    fcd = set(fcd_cases)
    rows = []
    for group, members in groups.items():
        cases = [c for c in members if c in fcd]
        row = {"group": group, "patients": len(cases),
               "CortSeer T2-FLAIR (CortSeer only)": int(subset(per_case["FLAIR-only"], cases,
                                                               "CortSeer T2-FLAIR").detected_overlap.sum())}
        for model, meld, name in SAME_INPUT:
            test = paired(per_case[model], per_case[meld], cases, "CortSeer " + name, "MELD Graph " + name)
            row.update({"CortSeer " + name: test["detected_a"], "MELD Graph " + name: test["detected_b"],
                        "P, " + name: test["p_text"]})
        rows.append(row)
    return pd.DataFrame(rows)


def under_age_table(per_case: Dict[str, pd.DataFrame], patients: pd.DataFrame, years: float) -> pd.DataFrame:
    table = patients.set_index("case")
    age = table.age_high.fillna(pd.to_numeric(table.age_at_scan, errors="coerce"))
    cases = table.index[age < years].tolist()
    flair = subset(per_case["FLAIR-only"], cases, "CortSeer T2-FLAIR").detected_overlap.astype(int)
    union = assessed(per_case["Union"], cases)
    return pd.DataFrame([{"group": "Younger than %g years" % years, "patients": len(cases),
                          "T2-FLAIR detected": int(flair.sum()), "T2-FLAIR assessed": len(flair),
                          "Union detected": int(union.sum()), "Union assessed": len(union),
                          "T2-FLAIR": fraction(flair), "Union": fraction(union)}])


def parse_arguments(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m cortseer.age_groups", description=__doc__.splitlines()[0])
    parser.add_argument("--label", required=True)
    parser.add_argument("--cortseer", required=True, help="CortSeer output folder of cortseer.detection")
    parser.add_argument("--meld", required=True, help="MELD Graph output folder of cortseer.detection")
    parser.add_argument("--patients", required=True,
                        help="per-patient table with case, pediatric_definite, pediatric_possible, age_high and "
                             "age_at_scan")
    parser.add_argument("--fcd-cases", required=True, help="eligible FCD patients written by cortseer.fcd_comparison")
    parser.add_argument("--under-age", type=float, default=YOUNGEST)
    parser.add_argument("--out", required=True)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    arguments = parse_arguments(argv)
    per_case = {m: load_per_case(os.path.join(arguments.cortseer, "per_case_%s.csv" % m)) for m in CORTSEER}
    per_case.update({m: load_per_case(os.path.join(arguments.meld, "per_case_%s.csv" % m)) for m in MELD})
    patients = pd.read_csv(arguments.patients)
    fcd_cases = pd.read_csv(arguments.fcd_cases).case.tolist()
    unknown = sorted(set(fcd_cases) - set(patients.case))
    if unknown:
        raise ValueError("FCD patients missing from the per-patient table: %s" % unknown[:3])
    groups = age_groups(patients)
    detection = detection_table(per_case, groups)
    fcd = fcd_table(per_case, groups, fcd_cases)
    young = under_age_table(per_case, patients, arguments.under_age)
    os.makedirs(arguments.out, exist_ok=True)
    prefix = os.path.join(arguments.out, arguments.label)
    detection.to_csv(prefix + "_age_groups_detection.csv", index=False)
    fcd.to_csv(prefix + "_age_groups_fcd.csv", index=False)
    young.to_csv(prefix + "_under_%g_years.csv" % arguments.under_age, index=False)
    print(detection.to_string(index=False))
    print("\nFCD cohort, CortSeer and MELD Graph with the same input")
    print(fcd.to_string(index=False))
    print()
    print(young[["group", "patients", "T2-FLAIR", "Union"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
