"""Paired results of CortSeer and MELD Graph behind the exact McNemar tests of Table 4.

For each pair of methods assessed in the same participants, the participants are counted in four
cells: correct with both methods, with CortSeer only, with MELD Graph only and with neither. Correct
means lesion detected (patients, at least one voxel of overlap) or no predicted cluster (controls).
Patients are those of the FCD comparison set of ``cortseer.fcd_comparison``; CortSeer and MELD
Graph are paired with the same input (T1, T1+T2-FLAIR). Controls are those with MELD Graph runs of
both inputs outside ``--separate-dataset`` (the head-to-head controls of
``cortseer.controls_comparison``); every CortSeer configuration is paired with each MELD Graph input,
the same-input pairs flagged. The exact McNemar test uses the two discordant cells.

Files written to ``--out``: ``paired_discordance.csv`` (every pair) and
``paired_discordance_same_input.csv`` (same-input pairs only).

Usage
-----
    python -m cortseer.discordance --results internal=RESULTS --meld internal=MELD_RESULTS \\
        --fcd-cases internal=OUT/internal_fcd_cases.csv --controls CONTROLS_RESULTS \\
        --meld-controls data/meld_controls.csv --out OUT
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from cortseer.compare import load_per_case, parse_cohorts, subset
from cortseer.stats import format_count, mcnemar_exact, short_p

PATIENT_PAIRS = [("T1-only", "MELD_T1", "CortSeer T1", "MELD Graph T1"),
                 ("T1_FLAIR", "MELD_T1FLAIR", "CortSeer T1+T2-FLAIR", "MELD Graph T1+T2-FLAIR")]
CONTROL_MODELS = {"T1-only": "CortSeer T1", "T1_FLAIR": "CortSeer T1+T2-FLAIR", "FLAIR-only": "CortSeer T2-FLAIR",
                  "Union": "CortSeer union"}
ARMS = {"T1": "MELD Graph T1", "T1+T2-FLAIR": "MELD Graph T1+T2-FLAIR"}
SAME_INPUT = {("T1-only", "T1"), ("T1_FLAIR", "T1+T2-FLAIR")}


def four_cells(a: Sequence[bool], b: Sequence[bool]) -> dict:
    a = np.asarray(a, bool)
    b = np.asarray(b, bool)
    return {"Both correct": int((a & b).sum()), "CortSeer only correct": int((a & ~b).sum()),
            "MELD Graph only correct": int((~a & b).sum()), "Neither correct": int((~a & ~b).sum())}


def pair_row(set_label: str, name_a: str, name_b: str, same: bool, a, b) -> dict:
    p, _, _ = mcnemar_exact(a, b)
    n = len(a)
    return {"Set": set_label, "Comparison": "%s vs %s" % (name_a, name_b), "Same input": "Yes" if same else "No",
            "Participants": n, **four_cells(a, b),
            "CortSeer correct": format_count(int(np.sum(a)), n), "MELD Graph correct": format_count(int(np.sum(b)), n),
            "P value": short_p(p, space=True)}


def parse_arguments(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m cortseer.discordance", description=__doc__.splitlines()[0])
    parser.add_argument("--results", action="append", default=None,
                        help="COHORT=FOLDER, CortSeer output folder of cortseer.detection")
    parser.add_argument("--meld", action="append", default=None, help="COHORT=FOLDER, MELD Graph output folder")
    parser.add_argument("--fcd-cases", action="append", default=None,
                        help="COHORT=FILE, eligible FCD patients written by cortseer.fcd_comparison")
    parser.add_argument("--controls", default=None, help="output folder of cortseer.controls")
    parser.add_argument("--meld-controls", default=None,
                        help="MELD Graph per-control outcomes (case, dataset, arm, meld_fp)")
    parser.add_argument("--separate-dataset", action="append", default=None,
                        help="dataset left out of the control comparison (default LEMON)")
    parser.add_argument("--out", required=True)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    arguments = parse_arguments(argv)
    results = parse_cohorts(arguments.results, "--results")
    meld = parse_cohorts(arguments.meld, "--meld")
    fcd = parse_cohorts(arguments.fcd_cases, "--fcd-cases")
    rows = []
    for name, folder in results.items():
        if name not in meld or name not in fcd:
            raise ValueError("cohort %s needs --meld and --fcd-cases" % name)
        cases = pd.read_csv(fcd[name]).case.tolist()
        for model, arm, label_a, label_b in PATIENT_PAIRS:
            a = subset(load_per_case(os.path.join(folder, "per_case_%s.csv" % model)), cases, label_a)
            b = subset(load_per_case(os.path.join(meld[name], "per_case_%s.csv" % arm)), cases, label_b)
            rows.append(pair_row("%s, FCD only" % name.capitalize(), label_a, label_b, True,
                                 a.detected_overlap.to_numpy(bool), b.detected_overlap.to_numpy(bool)))
    if arguments.controls:
        if not arguments.meld_controls:
            raise ValueError("--controls needs --meld-controls")
        separate = arguments.separate_dataset or ["LEMON"]
        runs = pd.read_csv(arguments.meld_controls)
        runs = runs[~runs.dataset.isin(separate)].assign(specific=lambda t: (t.meld_fp == 0).astype(int))
        wide = runs.pivot_table(index="case", columns="arm", values="specific").dropna()
        for arm, label_b in ARMS.items():
            for model, label_a in CONTROL_MODELS.items():
                clean = pd.read_csv(os.path.join(arguments.controls, "per_control_%s.csv" % model)).set_index("case").clean
                missing = wide.index.difference(clean.index)
                if len(missing):
                    raise ValueError("MELD Graph controls without a CortSeer result: %s" % missing[:3].tolist())
                rows.append(pair_row("Controls", label_a, label_b, (model, arm) in SAME_INPUT,
                                     clean.reindex(wide.index).to_numpy(bool), wide[arm].to_numpy(bool)))
    table = pd.DataFrame(rows)
    os.makedirs(arguments.out, exist_ok=True)
    table.to_csv(os.path.join(arguments.out, "paired_discordance.csv"), index=False)
    same = table[table["Same input"] == "Yes"].drop(columns=["Same input"])
    same.to_csv(os.path.join(arguments.out, "paired_discordance_same_input.csv"), index=False)
    print(table.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
