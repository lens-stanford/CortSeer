"""Processing time per control of MELD Graph and CortSeer, from the files written by each pipeline.

MELD Graph: two measured components are added for each run.

1. FreeSurfer reconstruction: ``RUNTIME_HOURS`` in ``<fs-timing>/<run>/recon-all.done``.
2. Post-reconstruction time (feature extraction, inference, report). MELD Graph processed runs in
   batches, one run after another. Runs are grouped into batches by the modification time of their
   report PDF (a new batch starts after a gap longer than ``--batch-gap-min``); per run, the
   post-reconstruction time is (last PDF of the batch - last reconstruction end of the batch) / runs
   in the batch. A batch in which a PDF precedes the last reconstruction end contradicts this
   assumption; it is flagged and excluded from the summary.

Batches are built from all runs with a time; the summary is restricted to runs of controls in the
cohort (``--control-ref``). Run folders with the suffix ``WF`` used the T1+T2-FLAIR input, the others
T1 alone.

CortSeer: nnU-Net writes ``predict_from_raw_data_args.json`` at the start of a prediction run and each
case on completion, one after another. The time per case is the interval since the previous case
(first case: since the json, which includes model loading; reported apart). This is throughput under
batch conditions, since preprocessing of the next case overlaps with inference of the current one.

``--exclude-source`` drops sources from the cohort for both methods; ``--host`` keeps only MELD Graph
runs whose ``recon-all.done`` HOST matches. Every control and input without a time is listed in
``meld_cohort_controls_without_timing.csv`` with the reason. Quartiles use linear interpolation
between order statistics (``statistics.quantiles``, method "inclusive", as numpy's default). Inputs
are only read; the output folder must be new or empty.

Usage
-----
    python -m cortseer.processing_time --fs-timing FS_TIMING --meld-predictions MELD_PREDICTIONS \\
        --cortseer T2-FLAIR DIR --cortseer T1 DIR --cortseer T1+T2-FLAIR DIR \\
        --control-ref DIR --exclude-source LEMON --host HOST --out-dir OUT
"""

from __future__ import annotations

import argparse
import collections
import csv
import datetime
import json
import os
import platform
import statistics
import sys
from typing import Optional, Sequence

from cortseer import __version__

TIME_ZONES = {"PDT": -7, "PST": -8, "UTC": 0, "GMT": 0, "EDT": -4, "EST": -5, "CEST": 2, "CET": 1}
ARMS = (("T1", ""), ("T1+T2-FLAIR", "WF"))
EMPTY_SUMMARY = {"n": 0, "median": "", "q1": "", "q3": "", "min": "", "max": ""}


def parse_freesurfer_time(text: str) -> datetime.datetime:
    parts = text.split()
    zone = None
    if len(parts) >= 2 and parts[-2] in TIME_ZONES:
        zone = parts.pop(-2)
    moment = datetime.datetime.strptime(" ".join(parts), "%a %b %d %H:%M:%S %Y")
    if zone is None:
        return moment.astimezone()
    offset = datetime.timezone(datetime.timedelta(hours=TIME_ZONES[zone]))
    return moment.replace(tzinfo=offset).astimezone()


def modified(path: str) -> datetime.datetime:
    return datetime.datetime.fromtimestamp(os.path.getmtime(path)).astimezone()


def describe(values) -> dict:
    values = sorted(values)
    if not values:
        return dict(EMPTY_SUMMARY)
    if len(values) == 1:
        q1 = q3 = values[0]
    else:
        q1, _, q3 = statistics.quantiles(values, n=4, method="inclusive")
    return {"n": len(values), "median": statistics.median(values), "q1": q1, "q3": q3,
            "min": values[0], "max": values[-1]}


def participant(run: str) -> str:
    return run[:-2] if run.endswith("WF") else run


def arm_of(run: str) -> str:
    return ARMS[1][0] if run.endswith("WF") else ARMS[0][0]


def read_recon_done(path: str) -> dict:
    fields = {}
    with open(path, errors="ignore") as handle:
        for line in handle:
            parts = line.strip().split(" ", 1)
            if len(parts) == 2:
                fields[parts[0]] = parts[1]
    return fields


def write_csv(path: str, rows, fields) -> None:
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(row[k], 4) if isinstance(row.get(k), float) else row.get(k, "") for k in fields})


def meld_runs(fs_dir: str, prediction_dir: str, cohort: set, gap_minutes: float):
    runs, unusable = [], {}
    for run in sorted(set(os.listdir(fs_dir)) | set(os.listdir(prediction_dir))):
        if run.startswith("fsaverage"):
            continue
        done = os.path.join(fs_dir, run, "recon-all.done")
        reports = os.path.join(prediction_dir, run, "reports")
        if not os.path.isfile(done):
            unusable[run] = "no recon-all.done"
            continue
        fields = read_recon_done(done)
        try:
            hours = float(fields["RUNTIME_HOURS"])
            start, end = parse_freesurfer_time(fields["START_TIME"]), parse_freesurfer_time(fields["END_TIME"])
        except (KeyError, ValueError):
            unusable[run] = "recon-all.done incomplete (reconstruction did not finish)"
            continue
        pdfs = [os.path.join(reports, name) for name in os.listdir(reports)
                if name.lower().endswith(".pdf")] if os.path.isdir(reports) else []
        if not pdfs:
            unusable[run] = "no MELD report PDF"
            continue
        runs.append({"run": run, "participant": participant(run), "arm": arm_of(run),
                     "fs_start": start, "fs_end": end, "fs_hours": hours,
                     "pdf_time": max(modified(p) for p in pdfs),
                     "host": fields.get("HOST", ""), "fs_version": fields.get("VERSION", "")})
    runs.sort(key=lambda r: r["pdf_time"])

    batches = []
    for run in runs:
        if batches and (run["pdf_time"] - batches[-1][-1]["pdf_time"]).total_seconds() / 60 <= gap_minutes:
            batches[-1].append(run)
        else:
            batches.append([run])
    batch_rows = []
    for number, batch in enumerate(batches):
        last_reconstruction = max(r["fs_end"] for r in batch)
        first_pdf, last_pdf = min(r["pdf_time"] for r in batch), max(r["pdf_time"] for r in batch)
        per_run = (last_pdf - last_reconstruction).total_seconds() / 60 / len(batch)
        flagged = first_pdf < last_reconstruction
        batch_rows.append({"batch": number, "runs": len(batch),
                           "cohort_runs": sum(r["participant"] in cohort for r in batch),
                           "last_reconstruction_end": last_reconstruction.isoformat(),
                           "first_pdf": first_pdf.isoformat(), "last_pdf": last_pdf.isoformat(),
                           "post_reconstruction_min_per_run": per_run,
                           "flag_pdf_before_last_reconstruction": int(flagged)})
        for run in batch:
            run.update(batch=number, batch_runs=len(batch), post_min=per_run, flagged=int(flagged),
                       total_hours=run["fs_hours"] + per_run / 60)
    for run in runs:
        midpoint = run["fs_start"] + (run["fs_end"] - run["fs_start"]) / 2
        run["concurrent_reconstructions"] = sum(1 for other in runs if other["fs_start"] <= midpoint <= other["fs_end"])
        run["in_cohort"] = int(run["participant"] in cohort)
    return runs, batch_rows, unusable


def cortseer_cases(configurations):
    rows, first_cases = [], {}
    for label, folder in configurations:
        start_file = os.path.join(folder, "predict_from_raw_data_args.json")
        outputs = sorted((modified(os.path.join(folder, name)), name)
                         for name in os.listdir(folder) if name.endswith(".nii.gz"))
        previous = modified(start_file) if os.path.isfile(start_file) else None
        for index, (written, name) in enumerate(outputs):
            seconds = (written - previous).total_seconds() if previous is not None else ""
            rows.append({"configuration": label, "case": name[:-7], "written": written.isoformat(),
                         "seconds_since_previous": seconds, "is_first_case": int(index == 0)})
            previous = written
        first_cases[label] = rows[-len(outputs)]["seconds_since_previous"] if outputs else ""
    return rows, first_cases


def missing_times(cohort: set, runs, unusable: dict) -> list:
    by_run = {r["run"]: r for r in runs}
    missing = []
    for control in sorted(cohort):
        for arm, suffix in ARMS:
            run = control + suffix
            record = by_run.get(run)
            if record and record["in_timing"]:
                continue
            if record is None:
                reason = unusable.get(run, "no MELD run on disk")
            elif not record["host_ok"]:
                reason = "run on other host (%s)" % record["host"]
            elif record["flagged"]:
                reason = "run in a flagged batch (excluded)"
            else:
                reason = "not timed"
            missing.append({"participant": control, "arm": arm, "run": run, "reason": reason})
    return missing


def summarise(runs, missing, cases, first_cases, cohort: set) -> list:
    rows = []

    def add(method, metric, unit, values, note=""):
        rows.append(dict(method=method, metric=metric, unit=unit, **values, note=note))

    for arm, _ in ARMS:
        timed = [r for r in runs if r["in_timing"] and r["arm"] == arm]
        method = "MELD Graph %s" % arm
        add(method, "total pipeline time per run", "hours", describe(r["total_hours"] for r in timed),
            "%d runs in %d of %d cohort controls" % (len(timed), len({r["participant"] for r in timed}), len(cohort)))
        add(method, "FreeSurfer reconstruction per run", "hours", describe(r["fs_hours"] for r in timed))
        add(method, "post-reconstruction time per run", "minutes", describe(r["post_min"] for r in timed))
        add(method, "concurrent reconstructions at run midpoint", "runs",
            describe(r["concurrent_reconstructions"] for r in timed))
        reasons = collections.Counter("run on other host" if m["reason"].startswith("run on other host") else m["reason"]
                                      for m in missing if m["arm"] == arm)
        add(method, "controls without a time", "controls", dict(EMPTY_SUMMARY, n=sum(reasons.values())),
            "; ".join("%s: %d" % item for item in sorted(reasons.items())))
    for label, first in first_cases.items():
        values = [r["seconds_since_previous"] for r in cases
                  if r["configuration"] == label and r["in_cohort"] and not r["is_first_case"]]
        add("CortSeer %s" % label, "time per case (interval between consecutive outputs)", "seconds",
            describe(values), "%d cohort cases timed; first case of the run, incl. model loading, %s s" % (
                len(values), round(first, 1) if first != "" else ""))
    return rows


def parse_arguments(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m cortseer.processing_time", description=__doc__.splitlines()[0])
    parser.add_argument("--fs-timing", required=True, help="folder with <run>/recon-all.done")
    parser.add_argument("--meld-predictions", required=True, help="folder with <run>/reports/*.pdf")
    parser.add_argument("--cortseer", nargs=2, action="append", metavar=("LABEL", "DIR"), required=True)
    parser.add_argument("--control-ref", required=True, help="folder whose .nii.gz names define the cohort controls")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--batch-gap-min", type=float, default=60.0)
    parser.add_argument("--exclude-source", nargs="*", default=[], help="source prefixes to drop, e.g. LEMON")
    parser.add_argument("--host", default=None, help="keep only MELD Graph runs whose recon-all.done HOST equals this")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    arguments = parse_arguments(argv)
    if os.path.exists(arguments.out_dir) and os.listdir(arguments.out_dir):
        raise SystemExit("output directory not empty: %s" % arguments.out_dir)
    os.makedirs(arguments.out_dir, exist_ok=True)

    cohort = {name[:-7] for name in os.listdir(arguments.control_ref) if name.endswith(".nii.gz")}
    cohort = {c for c in cohort if not any(c.startswith(source + "_") for source in arguments.exclude_source)}
    runs, batches, unusable = meld_runs(arguments.fs_timing, arguments.meld_predictions, cohort,
                                        arguments.batch_gap_min)
    for run in runs:
        run["host_ok"] = int(arguments.host is None or run["host"] == arguments.host)
        run["in_timing"] = int(run["in_cohort"] and not run["flagged"] and run["host_ok"])
    cases, first_cases = cortseer_cases(arguments.cortseer)
    for case in cases:
        case["in_cohort"] = int(case["case"] in cohort)
    missing = missing_times(cohort, runs, unusable)

    out = arguments.out_dir
    write_csv(os.path.join(out, "meld_runs.csv"),
              [dict(r, fs_start=r["fs_start"].isoformat(), fs_end=r["fs_end"].isoformat(),
                    pdf_time=r["pdf_time"].isoformat()) for r in runs],
              ["run", "participant", "arm", "in_cohort", "host_ok", "in_timing", "batch", "batch_runs", "flagged",
               "fs_start", "fs_end", "fs_hours", "pdf_time", "post_min", "total_hours",
               "concurrent_reconstructions", "host", "fs_version"])
    write_csv(os.path.join(out, "meld_batches.csv"), batches, list(batches[0]) if batches else ["batch"])
    write_csv(os.path.join(out, "meld_cohort_controls_without_timing.csv"), missing,
              ["participant", "arm", "run", "reason"])
    write_csv(os.path.join(out, "cortseer_cases.csv"), cases,
              ["configuration", "case", "in_cohort", "written", "seconds_since_previous", "is_first_case"])
    rows = summarise(runs, missing, cases, first_cases, cohort)
    write_csv(os.path.join(out, "summary.csv"), rows,
              ["method", "metric", "unit", "n", "median", "q1", "q3", "min", "max", "note"])

    info = {"module": "cortseer.processing_time", "version": __version__,
            "run_at": datetime.datetime.now().astimezone().isoformat(), "python": platform.python_version(),
            "arguments": vars(arguments), "meld_runs_with_timing": len(runs), "meld_batches": len(batches),
            "meld_batches_flagged": sum(b["flag_pdf_before_last_reconstruction"] for b in batches),
            "meld_hosts": sorted({r["host"] for r in runs}),
            "freesurfer_versions": sorted({r["fs_version"] for r in runs})}
    with open(os.path.join(out, "run_info.json"), "w") as handle:
        json.dump(info, handle, indent=2)

    for row in rows:
        if row["median"] == "":
            print("%-26s %-52s n=%-4d %s" % (row["method"], row["metric"], row["n"], row["note"]))
        else:
            print("%-26s %-52s n=%-4d median %.2f (IQR %.2f-%.2f) %s" % (
                row["method"], row["metric"], row["n"], row["median"], row["q1"], row["q3"], row["unit"]))
    print("batches %d, flagged %d" % (len(batches), info["meld_batches_flagged"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
