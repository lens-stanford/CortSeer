"""Paired difference in processing time per control, MELD Graph minus CortSeer.

Reads the output folder of ``cortseer.processing_time``: MELD Graph runs with ``in_timing`` = 1
(``total_hours``) and CortSeer cases in the cohort other than the first case of a run
(``seconds_since_previous``). Each MELD Graph input is compared with each CortSeer configuration
in the controls with a time for both; the statistic is the median of the per-control differences,
with a 95% percentile bootstrap interval resampling controls (10,000 iterations, seed 0). Writes
``time_difference_paired.csv`` into the same folder.

The MELD Graph post-reconstruction step (feature extraction, inference and report) ran once per
batch of runs. Its duration per batch, from the last reconstruction end to the last report of the
batch (``meld_batches.csv``), is summarised over the batches that contain at least one timed run,
for each input and for all inputs together, in ``meld_post_reconstruction_per_batch.csv``.

Usage
-----
    python -m cortseer.time_difference PROCESSING_TIME_OUTPUT
"""

from __future__ import annotations

import argparse
import csv
import datetime
import os
import random
import statistics
import sys
from typing import Optional, Sequence

from cortseer.processing_time import ARMS


def read_times(folder: str):
    meld, cortseer = {}, {}
    with open(os.path.join(folder, "meld_runs.csv"), newline="") as handle:
        for row in csv.DictReader(handle):
            if row["in_timing"] == "1":
                meld.setdefault(row["arm"], {})[row["participant"]] = float(row["total_hours"])
    with open(os.path.join(folder, "cortseer_cases.csv"), newline="") as handle:
        for row in csv.DictReader(handle):
            if row["in_cohort"] == "1" and row["is_first_case"] == "0" and row["seconds_since_previous"] != "":
                cortseer.setdefault(row["configuration"], {})[row["case"]] = float(row["seconds_since_previous"]) / 3600
    return meld, cortseer


def paired_differences(meld: dict, cortseer: dict, iterations: int, seed: int) -> list:
    rows = []
    for arm, _ in ARMS:
        for configuration in sorted(cortseer):
            controls = sorted(set(meld.get(arm, {})) & set(cortseer[configuration]))
            if not controls:
                continue
            hours_meld = [meld[arm][c] for c in controls]
            hours_cortseer = [cortseer[configuration][c] for c in controls]
            differences = [a - b for a, b in zip(hours_meld, hours_cortseer)]
            generator = random.Random(seed)
            medians = sorted(statistics.median(generator.choices(differences, k=len(differences)))
                             for _ in range(iterations))
            low, high = medians[int(0.025 * iterations)], medians[int(0.975 * iterations) - 1]
            ratio = statistics.median(a / b for a, b in zip(hours_meld, hours_cortseer) if b > 0)
            rows.append({"meld_input": arm, "cortseer_configuration": configuration, "paired_controls": len(controls),
                         "median_meld_hours": round(statistics.median(hours_meld), 3),
                         "median_cortseer_seconds": round(3600 * statistics.median(hours_cortseer), 1),
                         "median_difference_hours": round(statistics.median(differences), 3),
                         "ci95_low_hours": round(low, 3), "ci95_high_hours": round(high, 3),
                         "median_ratio_meld_to_cortseer": round(ratio, 0)})
    return rows


def batch_times(folder: str) -> list:
    """Post-reconstruction time per batch, in hours, for batches with at least one timed run."""
    with open(os.path.join(folder, "meld_runs.csv"), newline="") as handle:
        timed = [row for row in csv.DictReader(handle) if row["in_timing"] == "1"]
    with open(os.path.join(folder, "meld_batches.csv"), newline="") as handle:
        hours = {row["batch"]: (datetime.datetime.fromisoformat(row["last_pdf"]) -
                                datetime.datetime.fromisoformat(row["last_reconstruction_end"])).total_seconds() / 3600
                 for row in csv.DictReader(handle)}
    groups = [(arm, {r["batch"] for r in timed if r["arm"] == arm}) for arm, _ in ARMS]
    groups.append(("all inputs", {r["batch"] for r in timed}))
    rows = []
    for label, batches in groups:
        values = sorted(hours[b] for b in batches)
        if not values:
            continue
        q1, _, q3 = statistics.quantiles(values, n=4, method="inclusive") if len(values) > 1 else (values[0],) * 3
        rows.append({"meld_input": label, "batches": len(values), "median_hours": round(statistics.median(values), 3),
                     "q1_hours": round(q1, 3), "q3_hours": round(q3, 3)})
    return rows


def write_rows(path: str, rows: list) -> None:
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def parse_arguments(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m cortseer.time_difference", description=__doc__.splitlines()[0])
    parser.add_argument("results_dir", help="output folder of cortseer.processing_time")
    parser.add_argument("--iterations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    arguments = parse_arguments(argv)
    meld, cortseer = read_times(arguments.results_dir)
    rows = paired_differences(meld, cortseer, arguments.iterations, arguments.seed)
    if not rows:
        raise SystemExit("no paired controls found in %s" % arguments.results_dir)
    write_rows(os.path.join(arguments.results_dir, "time_difference_paired.csv"), rows)
    batches = batch_times(arguments.results_dir)
    if batches:
        write_rows(os.path.join(arguments.results_dir, "meld_post_reconstruction_per_batch.csv"), batches)
    for row in rows:
        print("MELD Graph %-12s vs CortSeer %-12s n=%3d  median difference %.2f h [%.2f, %.2f]  ratio %.0f" % (
            row["meld_input"], row["cortseer_configuration"], row["paired_controls"], row["median_difference_hours"],
            row["ci95_low_hours"], row["ci95_high_hours"], row["median_ratio_meld_to_cortseer"]))
    for row in batches:
        print("MELD Graph post-reconstruction, %-12s %3d batches  median %.2f h (IQR %.2f-%.2f)" % (
            row["meld_input"], row["batches"], row["median_hours"], row["q1_hours"], row["q3_hours"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
