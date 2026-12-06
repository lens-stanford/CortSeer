"""Participant, imaging and lesion characteristics (Table 1 of the article).

Reads the per-case tables in ``data/`` (or tables with the same columns for other cohorts) and
writes one column per cohort. Ages reported in 5-year bins enter the median as bin midpoints;
pediatric counts (21 years or younger) are given as a range from definite to possible when a bin
spans the threshold. Etiology is counted per lesion, by the principal lesion group.

Usage
-----
    python -m cortseer.characteristics --patients data/patients.csv --lesions data/lesions.csv \\
        --controls data/controls.csv --out table1.csv
"""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional, Sequence, Tuple

import pandas as pd

GROUPS = ["FCD", "Tumor", "Indeterminate", "Gliosis", "Encephalocele",
          "Other malformation of cortical development", "MOGHE", "Meningioangiomatosis"]
LOBES = ["frontal", "temporal", "parietal", "occipital", "insula", "cingulate"]
VENDORS = ["Siemens", "Philips", "GE"]


def share(k: int, n: int) -> str:
    pct = 100 * k / n
    return "%d (%s)" % (k, "<1" if 0 < pct < 0.5 else "%.0f" % pct)


def median_iqr(values: pd.Series, digits: int = 0) -> str:
    values = values.dropna()
    form = "%%.%df" % digits
    return (form + " (" + form + "–" + form + ")") % (values.median(), values.quantile(.25), values.quantile(.75))


def participant_rows(table: pd.DataFrame) -> List[Tuple[str, str]]:
    n = len(table)
    definite = int(table.pediatric_definite.sum())
    possible = int(table.pediatric_possible.sum())
    pediatric = share(definite, n) if definite == possible else "%d–%d (%.0f–%.0f)" % (
        definite, possible, 100 * definite / n, 100 * possible / n)
    rows = [("Participants", str(n)),
            ("Age, median (IQR), y", median_iqr(table.age_midpoint)),
            ("Pediatric", pediatric),
            ("Female sex", share(int((table.sex == "F").sum()), n))]
    rows += [("Source dataset: %s" % name, share(int(count), n))
             for name, count in table.dataset.value_counts().sort_index().items()]
    if "control_type" in table:
        rows += [("Control type: %s" % name, share(int(count), n))
                 for name, count in table.control_type.value_counts().items()]
    rows.append(("3-T field strength", share(int((table.field_strength_t == 3).sum()), n)))
    rows += [(vendor, share(int((table.vendor == vendor).sum()), n)) for vendor in VENDORS]
    rows.append(("3D T1-weighted imaging available", share(int(table.t1_3d_available.sum()), n)))
    if "specimen_available" in table:
        rows.append(("Surgical specimen available", share(int(table.specimen_available.sum()), n)))
        rows.append(("Diagnostic histopathology", share(int(table.histopathology_diagnostic.sum()), n)))
    if "n_lesions" in table:
        rows.append(("Two or more lesions", share(int((table.n_lesions >= 2).sum()), n)))
    return rows


def lesion_rows(lesions: pd.DataFrame) -> List[Tuple[str, str]]:
    n = len(lesions)
    rows = [("Lesions", str(n)), ("Volume, median (IQR), mL", median_iqr(lesions.volume_ml, 1))]
    rows += [(group, share(int((lesions.lesion_group == group).sum()), n)) for group in GROUPS]
    rows.append(("Left hemisphere", share(int((lesions.hemisphere == "L").sum()), n)))
    rows += [(lobe.capitalize(), share(int((lesions.lobe == lobe).sum()), n)) for lobe in LOBES]
    return rows


def build(patients: pd.DataFrame, lesions: Optional[pd.DataFrame], controls: Optional[pd.DataFrame]) -> pd.DataFrame:
    columns = {"Patients": dict(participant_rows(patients) + (lesion_rows(lesions) if lesions is not None else []))}
    order = list(columns["Patients"])
    if controls is not None:
        columns["Controls"] = dict(participant_rows(controls))
        previous = None
        for key in columns["Controls"]:
            if key not in order:
                position = order.index(previous) + 1 if previous else 0
                # A new block (e.g. control type) goes after the whole block of the previous row.
                block = previous.split(":")[0] if previous and ":" in previous else None
                while block and position < len(order) and order[position].startswith(block + ":") \
                        and not key.startswith(block + ":"):
                    position += 1
                order.insert(position, key)
            previous = key
    return pd.DataFrame(columns).reindex(order).fillna("N/A")


def parse_arguments(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m cortseer.characteristics", description=__doc__.splitlines()[0])
    parser.add_argument("--patients", required=True)
    parser.add_argument("--lesions", default=None)
    parser.add_argument("--controls", default=None)
    parser.add_argument("--out", required=True)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    arguments = parse_arguments(argv)
    patients = pd.read_csv(arguments.patients)
    lesions = pd.read_csv(arguments.lesions) if arguments.lesions else None
    controls = pd.read_csv(arguments.controls) if arguments.controls else None
    table = build(patients, lesions, controls)
    table.to_csv(arguments.out, index_label="characteristic")
    print(table.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
