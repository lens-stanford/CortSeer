"""Failure analysis: characteristics of the lesions CortSeer missed (aggregate tables only).

A lesion is missed when no retained cluster shares a voxel with it (primary criterion). Missed
lesions are tabulated with T2-FLAIR input by etiology, diagnostic basis, volume bin, lobe,
hemisphere, source dataset, field strength and vendor, as missed over all lesions of the category,
in all lesions and in lesions with a histopathologic basis. Each missed lesion is given one failure
pattern, in this order:

* A, predicted voxels inside the lesion, but the merged cluster was smaller than the minimum
  cluster volume and was discarded (the lesion is detected in the run without a size filter,
  ``--unfiltered``);
* B, no overlap, but a retained cluster within 20 mm (detected under the border-zone criterion);
* C, no retained cluster within 20 mm, but retained clusters elsewhere in the patient;
* D, no retained cluster in the patient.

The table also gives the median volume of missed and detected lesions, how many missed lesions
another configuration (and, with ``--meld`` and ``--fcd-cases``, MELD Graph in the FCD comparison
set) detected, and patient-level counts. A second table gives the missed lesions and patterns of
every configuration in the patients with a 3D T1-weighted acquisition. The pattern hierarchy and the
volume bins were defined after the results were known; nothing is tested.

Files written to ``--out``: ``missed_lesions_t2flair.csv``, ``missed_lesions_t2flair_compact.csv``
(without lobe, hemisphere, dataset, field strength and vendor) and
``missed_lesions_by_configuration.csv``. No per-lesion file is written.

Usage
-----
    python -m cortseer.missed_lesions --results internal=RESULTS --unfiltered internal=UNFILTERED_RESULTS \\
        --patients internal=data/patients.csv --lesions internal=data/lesions.csv --out OUT
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from cortseer.compare import CONFIGURATIONS, PER_LESION_KEYS, lesion_table, load_run, parse_cohorts

VOLUME_BINS = [0, 1, 2.5, 5, 10, np.inf]
VOLUME_LABELS = ["<1 mL", "1 to <2.5 mL", "2.5 to <5 mL", "5 to <10 mL", "≥10 mL"]
PATTERNS = {"A": "Overlapping prediction discarded by the 0.10 mL filter",
            "B": "Retained cluster within 20 mm, no overlap",
            "C": "Retained clusters only more than 20 mm away",
            "D": "No retained cluster in the patient"}
LESION_TYPES = ["FCD", "Tumor", "Indeterminate", "Gliosis", "Encephalocele", "Other MCD", "MOGHE",
                "Meningioangiomatosis"]
LOBES = ["Frontal", "Temporal", "Parietal", "Occipital", "Insula", "Cingulate"]
DATASET_ORDER = ["Bonn", "IDEAS", "MR-RATE", "UCSF-PDGM", "Institutional"]
VENDORS = {"Siemens": "Siemens", "Philips": "Philips", "GE": "GE HealthCare"}
DETAIL = {"Lobe", "Hemisphere", "Source dataset", "Field strength", "Vendor"}
HISTOPATHOLOGY = "Histopathology"


def failure_pattern(unfiltered_detected, border_detected, clusters_in_patient) -> str:
    if unfiltered_detected == 1:
        return "A"
    if border_detected == 1:
        return "B"
    if clusters_in_patient > 0:
        return "C"
    return "D"


def lesion_frame(results: str, unfiltered: str, patients: pd.DataFrame, lesions: pd.DataFrame,
                 per_case: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    frame = lesion_table(results, lesions, patients)
    raw = pd.read_csv(os.path.join(unfiltered, "per_lesion.csv"))
    for model, key in PER_LESION_KEYS.items():
        column = "%s_detected_overlap" % key
        frame = frame.merge(raw[["case", "lesion_id", column]].rename(columns={column: "unfiltered_" + model}),
                            on=["case", "lesion_id"], how="left", validate="one_to_one")
        frame["clusters_" + model] = frame.case.map(per_case[model].n_clusters)
        missed = frame["det_" + model] == 0
        frame["pattern_" + model] = ""
        frame.loc[missed, "pattern_" + model] = [
            failure_pattern(a, b, c) for a, b, c in zip(frame.loc[missed, "unfiltered_" + model],
                                                       frame.loc[missed, "border_" + model],
                                                       frame.loc[missed, "clusters_" + model])]
    frame["volume_bin"] = pd.cut(frame.lesion_volume_cm3, VOLUME_BINS, right=False, labels=VOLUME_LABELS).astype(str)
    frame["basis"] = np.where(frame.diagnosis_basis == HISTOPATHOLOGY, "Histopathologic", "Radiologic only")
    frame["lobe_name"] = frame.lobe.str.capitalize()
    frame["side"] = frame.hemisphere.map({"L": "Left", "R": "Right", "Left": "Left", "Right": "Right"})
    frame["field"] = frame.field_strength_t.map(lambda t: "%g T" % t if pd.notna(t) else "")
    frame["vendor_name"] = frame.vendor.map(VENDORS)
    return frame


def missed_text(lesions: pd.DataFrame, column: str) -> str:
    scored = lesions[lesions[column].notna()]
    k, n = int((scored[column] == 0).sum()), len(scored)
    return "%d/%d (%.1f)" % (k, n, 100 * k / n) if n else "NA"


def characteristics(frames: Dict[str, pd.DataFrame], model: str = "FLAIR-only") -> List[tuple]:
    """(factor, level) pairs in table order, over all cohorts."""
    datasets = DATASET_ORDER + sorted({d for f in frames.values() if f.dataset.nunique() > 1
                                       for d in f.dataset.unique()} - set(DATASET_ORDER))
    factors = [("Etiology", "lesion_group", LESION_TYPES), ("Diagnostic basis", "basis", ["Histopathologic", "Radiologic only"]),
               ("Lesion volume", "volume_bin", VOLUME_LABELS), ("Lobe", "lobe_name", LOBES),
               ("Hemisphere", "side", ["Left", "Right"]), ("Source dataset", "dataset", datasets),
               ("Field strength", "field", ["3 T", "1.5 T"]), ("Vendor", "vendor_name", list(VENDORS.values()))]
    keys = [("All lesions", "All lesions", None)]
    for factor, column, levels in factors:
        for level in levels:
            if any(((f["det_" + model].notna()) & (f[column] == level)).any() for f in frames.values()):
                keys.append((factor, level, column))
    return keys


def blank(names: Sequence[str], label: str) -> dict:
    row = {"Characteristic": label}
    for name in names:
        row["%s, all lesions" % name.capitalize()] = ""
        row["%s, histopathologic basis" % name.capitalize()] = ""
    return row


def t2flair_table(frames: Dict[str, pd.DataFrame], per_case: Dict[str, Dict[str, pd.DataFrame]],
                  meld: Dict[str, dict]) -> pd.DataFrame:
    names = list(frames)
    det = "det_FLAIR-only"
    rows, last = [], None
    for factor, level, column in characteristics(frames):
        if factor != last and factor != "All lesions":
            rows.append(blank(names, factor))
        last = factor
        row = {"Characteristic": "All lesions" if factor == "All lesions" else "    " + level}
        for name, frame in frames.items():
            scored = frame[frame[det].notna()]
            part = scored if column is None else scored[scored[column] == level]
            histo = part[part.diagnosis_basis == HISTOPATHOLOGY]
            row["%s, all lesions" % name.capitalize()] = missed_text(part, det) if len(part) else "NA"
            row["%s, histopathologic basis" % name.capitalize()] = missed_text(histo, det) if len(histo) else "NA"
        rows.append(row)

    rows.append(blank(names, "Volume, median (IQR), mL"))
    for label, value in [("    Missed lesions", 0), ("    Detected lesions", 1)]:
        row = blank(names, label)
        for name, frame in frames.items():
            v = frame[frame[det] == value].lesion_volume_cm3
            row["%s, all lesions" % name.capitalize()] = "%.1f (%.1f–%.1f)" % (v.median(), v.quantile(.25),
                                                                              v.quantile(.75))
        rows.append(row)

    rows.append(blank(names, "Failure pattern (missed lesions)"))
    for pattern, label in PATTERNS.items():
        row = blank(names, "    " + label)
        for name, frame in frames.items():
            missed = frame[frame[det] == 0]
            histo = missed[missed.diagnosis_basis == HISTOPATHOLOGY]
            k = int((missed["pattern_FLAIR-only"] == pattern).sum())
            row["%s, all lesions" % name.capitalize()] = "%d/%d (%.1f)" % (k, len(missed), 100 * k / len(missed))
            row["%s, histopathologic basis" % name.capitalize()] = "%d/%d" % (
                (histo["pattern_FLAIR-only"] == pattern).sum(), len(histo))
        rows.append(row)

    rows.append(blank(names, "Missed lesion detected by another method"))
    others = [("    CortSeer T1", "det_T1-only", "t1"), ("    CortSeer T1+T2-FLAIR", "det_T1_FLAIR", "t1"),
              ("    CortSeer union", "det_Union", "t1")]
    if meld:
        others += [("    MELD Graph T1 (FCD comparison set)", "det_MELD_T1", "meld"),
                   ("    MELD Graph T1+T2-FLAIR (FCD comparison set)", "det_MELD_T1FLAIR", "meld")]
    for label, column, denominator in others:
        row = blank(names, label)
        for name, frame in frames.items():
            missed = frame[frame[det] == 0]
            if denominator == "t1":
                part = missed[missed["det_T1-only"].notna()]
            elif name in meld:
                part = missed[missed.case.isin(set(meld[name]["cases"]))]
            else:
                row["%s, all lesions" % name.capitalize()] = "NA"
                continue
            row["%s, all lesions" % name.capitalize()] = "%d/%d" % (part[column].sum(), len(part))
        rows.append(row)

    rows.append(blank(names, "Patients"))
    counts = {}
    for name in names:
        table = per_case[name]["FLAIR-only"]
        missed = table[table.detected_overlap == 0]
        counts[name] = {"missed": (len(missed), len(table)),
                        "fp": (int((missed.false_positive_clusters_overlap > 0).sum()), len(missed)),
                        "none": (int((missed.n_clusters == 0).sum()), len(missed)),
                        "partial": (int(((table.detected_overlap == 1)
                                         & (table.lesions_detected_overlap < table.n_lesions)).sum()),
                                    int((table.n_lesions > 1).sum()))}
    for label, key in [("    No lesion detected", "missed"),
                       ("    No lesion detected, false-positive cluster elsewhere", "fp"),
                       ("    No lesion detected, no retained cluster", "none"),
                       ("    Some but not all lesions detected", "partial")]:
        row = blank(names, label)
        for name in names:
            k, n = counts[name][key]
            row["%s, all lesions" % name.capitalize()] = ("%d/%d (%.1f)" % (k, n, 100 * k / n) if key == "missed"
                                                          else "%d/%d" % (k, n))
        rows.append(row)
    return pd.DataFrame(rows)


def compact(table: pd.DataFrame) -> pd.DataFrame:
    keep, factor = [], None
    for text in table.Characteristic:
        if not text.startswith("    "):
            factor = text
        keep.append(factor not in DETAIL)
    return table[keep].reset_index(drop=True)


def configuration_table(frames: Dict[str, pd.DataFrame], per_case: Dict[str, Dict[str, pd.DataFrame]]) -> pd.DataFrame:
    rows = []
    singles = [m for m in CONFIGURATIONS if m != "Union"]
    for name, frame in frames.items():
        lesions = frame[frame["det_T1-only"].notna()]
        cases = per_case[name]["T1-only"].index
        label = "%s (n = %d)" % (name.capitalize(), len(cases))
        for model, title in CONFIGURATIONS.items():
            patients = per_case[name][model].loc[cases]
            missed = lesions[lesions["det_" + model] == 0]
            counts = {p: int((missed["pattern_" + model] == p).sum()) for p in PATTERNS}
            if model == "Union":
                other = "NA"
            else:
                columns = ["det_" + o for o in singles if o != model]
                other = "%d/%d" % (missed[columns].eq(1).any(axis=1).sum(), len(missed))
            n_missed = int((patients.detected_overlap == 0).sum())
            v = missed.lesion_volume_cm3
            rows.append({"Cohort": label, "Configuration": title,
                         "Lesions missed": "%d/%d (%.1f)" % (len(missed), len(lesions), 100 * len(missed) / len(lesions)),
                         "Patients missed": "%d/%d (%.1f)" % (n_missed, len(patients), 100 * n_missed / len(patients)),
                         "Discarded by size filter": counts["A"], "Within 20 mm (border zone)": counts["B"],
                         "Clusters only >20 mm away": counts["C"], "No retained cluster": counts["D"],
                         "Detected by another single configuration": other,
                         "Missed volume, median (IQR), mL": "%.1f (%.1f–%.1f)" % (v.median(), v.quantile(.25),
                                                                                 v.quantile(.75))})
    return pd.DataFrame(rows)


def parse_arguments(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m cortseer.missed_lesions", description=__doc__.splitlines()[0])
    parser.add_argument("--results", action="append", required=True,
                        help="COHORT=FOLDER, output folder of cortseer.detection with the minimum cluster volume")
    parser.add_argument("--unfiltered", action="append", required=True,
                        help="COHORT=FOLDER, the same evaluation without a minimum cluster size")
    parser.add_argument("--patients", action="append", required=True,
                        help="COHORT=FILE, per-patient table with case, dataset, field_strength_t and vendor")
    parser.add_argument("--lesions", action="append", required=True,
                        help="COHORT=FILE, per-lesion table with case, lesion_id, lesion_group, diagnosis_basis, "
                             "hemisphere and lobe")
    parser.add_argument("--meld", action="append", default=None, help="COHORT=FOLDER, MELD Graph output folder")
    parser.add_argument("--fcd-cases", action="append", default=None,
                        help="COHORT=FILE, eligible FCD patients written by cortseer.fcd_comparison")
    parser.add_argument("--out", required=True)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    arguments = parse_arguments(argv)
    results = parse_cohorts(arguments.results, "--results")
    unfiltered = parse_cohorts(arguments.unfiltered, "--unfiltered")
    patients = parse_cohorts(arguments.patients, "--patients")
    lesions = parse_cohorts(arguments.lesions, "--lesions")
    meld_dirs = parse_cohorts(arguments.meld, "--meld")
    fcd = parse_cohorts(arguments.fcd_cases, "--fcd-cases")
    frames, per_case, meld = {}, {}, {}
    for name, folder in results.items():
        for option, table in [("--unfiltered", unfiltered), ("--patients", patients), ("--lesions", lesions)]:
            if name not in table:
                raise ValueError("cohort %s needs %s" % (name, option))
        per_case[name] = load_run(folder)
        frame = lesion_frame(folder, unfiltered[name], pd.read_csv(patients[name]), pd.read_csv(lesions[name]),
                             per_case[name])
        if name in meld_dirs:
            if name not in fcd:
                raise ValueError("cohort %s: --meld needs --fcd-cases" % name)
            cases = pd.read_csv(fcd[name]).case.tolist()
            meld_lesions = pd.read_csv(os.path.join(meld_dirs[name], "per_lesion.csv"))
            for arm in ["MELD_T1", "MELD_T1FLAIR"]:
                column = "%s_detected_overlap" % arm
                frame = frame.merge(meld_lesions[["case", "lesion_id", column]].rename(columns={column: "det_" + arm}),
                                    on=["case", "lesion_id"], how="left")
                frame.loc[~frame.case.isin(set(cases)), "det_" + arm] = np.nan
            meld[name] = {"cases": cases}
        frames[name] = frame
    os.makedirs(arguments.out, exist_ok=True)
    table = t2flair_table(frames, per_case, meld)
    table.to_csv(os.path.join(arguments.out, "missed_lesions_t2flair.csv"), index=False)
    compact(table).to_csv(os.path.join(arguments.out, "missed_lesions_t2flair_compact.csv"), index=False)
    by_configuration = configuration_table(frames, per_case)
    by_configuration.to_csv(os.path.join(arguments.out, "missed_lesions_by_configuration.csv"), index=False)
    print(table.to_string(index=False))
    print()
    print(by_configuration.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
