"""Lesion-level sensitivity by diagnosis group for every CortSeer configuration and both MELD Graph
inputs, at internal and external testing (Table S5), and the corresponding dot-and-interval plot
(Figure S2).

A lesion is detected when a retained predicted cluster shares at least one voxel with it. 95% CIs
come from a percentile bootstrap that resamples patients (10,000 iterations), because lesions of one
patient are not independent. MELD Graph is designed for FCD only, so it is reported only for the FCD
lesions of the FCD comparison cohort (the patients of Table 4); all other MELD Graph cells are N/A.
Diagnoses other than FCD, tumor, indeterminate, gliosis and encephalocele are grouped as Other.
The All lesions row repeats the per-lesion sensitivity of Tables 2 and 3, with the intervals of the
evaluation summary (``summary.csv`` of ``cortseer.detection``) when it is available.

Usage
-----
    python -m cortseer.diagnosis table --label internal --cortseer RESULTS --meld MELD_RESULTS \\
        --lesions data/lesions.csv --fcd-cases TABLES/internal_fcd_cases.csv --out OUT
    python -m cortseer.diagnosis plot OUT/internal_diagnosis_sensitivity.csv \\
        OUT/external_diagnosis_sensitivity.csv --out OUT/Figure_diagnosis
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from typing import Optional, Sequence

import numpy as np
import pandas as pd

GROUPS = ["FCD", "Tumor", "Indeterminate", "Gliosis", "Encephalocele"]
ORDER = GROUPS + ["Other", "All lesions"]
CORTSEER = {"CortSeer T2-FLAIR": "FLAIR-only", "CortSeer T1+T2-FLAIR": "T1+FLAIR", "CortSeer T1": "T1-only",
            "CortSeer union": "Union"}
MELD = {"MELD Graph T1+T2-FLAIR": "MELD_T1FLAIR", "MELD Graph T1": "MELD_T1"}
MODELS = list(CORTSEER) + list(MELD)
ITERATIONS = 10000


def lesion_interval(frame: pd.DataFrame, column: str, seed: int = 0):
    """Percentile CI of pooled lesion sensitivity, resampling patients with replacement."""
    grouped = frame.dropna(subset=[column]).groupby("case")[column].agg(["sum", "count"])
    if len(grouped) == 0:
        return (float("nan"), float("nan"))
    k, n = grouped["sum"].to_numpy(float), grouped["count"].to_numpy(float)
    index = np.random.default_rng(seed).integers(0, len(grouped), (ITERATIONS, len(grouped)))
    estimates = k[index].sum(1) / n[index].sum(1)
    return (float(np.percentile(estimates, 2.5)), float(np.percentile(estimates, 97.5)))


def cell(k: int, n: int, ci) -> str:
    if n == 0:
        return "N/A"
    text = "%.1f (%d/%d)" % (100.0 * k / n, k, n)
    if ci is not None and np.isfinite(ci[0]):
        text += " [%.1f, %.1f]" % (100 * ci[0], 100 * ci[1])
    return text


def assemble(cortseer_lesions: pd.DataFrame, meld_lesions: pd.DataFrame, lesions: pd.DataFrame,
             fcd_cases: Sequence[str]) -> pd.DataFrame:
    """One row per lesion with the diagnosis group and the detection of every model (NaN = not assessed)."""
    frame = cortseer_lesions[["case", "lesion_id"] + ["%s_detected_overlap" % v for v in CORTSEER.values()]].copy()
    groups = lesions[["case", "lesion_id", "lesion_group"]]
    frame = frame.merge(groups, on=["case", "lesion_id"], how="left", validate="one_to_one")
    if frame.lesion_group.isna().any():
        raise ValueError("lesions without a diagnosis group: %s" % frame[frame.lesion_group.isna()].case.tolist()[:5])
    meld = meld_lesions[["case", "lesion_id"] + ["%s_detected_overlap" % v for v in MELD.values()]]
    frame = frame.merge(meld, on=["case", "lesion_id"], how="left", validate="one_to_one")
    for label, key in {**CORTSEER, **MELD}.items():
        frame[label] = frame["%s_detected_overlap" % key]
    frame["group"] = frame.lesion_group.where(frame.lesion_group.isin(GROUPS), "Other")
    keep = frame.case.isin(set(fcd_cases)) & (frame.group == "FCD")
    for label in MELD:
        frame.loc[~keep, label] = np.nan
    if frame.loc[keep, "case"].nunique() != len(set(fcd_cases)):
        raise ValueError("FCD comparison patients missing from the per-lesion table")
    return frame


def summarise(frame: pd.DataFrame, label: str, summary: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """summary: evaluation summary indexed by model key, used for the CIs of the All lesions row."""
    rows = []
    for group in ORDER:
        subset = frame if group == "All lesions" else frame[frame.group == group]
        if len(subset) == 0:
            continue
        row = {"cohort": label, "diagnosis": group, "lesions": len(subset), "patients": subset.case.nunique()}
        for model in MODELS:
            if model in MELD and group != "FCD":
                row[model], row[model + " detected"], row[model + " assessed"] = "N/A", 0, 0
                continue
            assessed = subset.dropna(subset=[model])
            k, n = int(assessed[model].sum()), len(assessed)
            key = CORTSEER.get(model)
            if group == "All lesions" and summary is not None and key in summary.index:
                reference = summary.loc[key]
                if (int(reference.lesions_detected), int(reference.lesions)) != (k, n):
                    raise ValueError("per-lesion counts disagree with summary.csv for %s" % model)
                interval = (float(reference.sensitivity_lesion_ci_low), float(reference.sensitivity_lesion_ci_high))
            else:
                interval = lesion_interval(assessed, model)
            row[model] = cell(k, n, interval) if n else "N/A"
            row[model + " detected"], row[model + " assessed"] = k, n
        rows.append(row)
    return pd.DataFrame(rows)


def plot(tables: Sequence[str], out: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.spines.top": False,
                                "axes.spines.right": False, "savefig.dpi": 300})
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    style = [("CortSeer T2-FLAIR", "#1f4e9c", "o", True), ("CortSeer T1+T2-FLAIR", "#009e73", "s", True),
             ("CortSeer T1", "#e69f00", "D", True), ("CortSeer union", "#cc79a7", "^", True),
             ("MELD Graph T1+T2-FLAIR", "#555555", "o", False), ("MELD Graph T1", "#999999", "s", False)]
    rows_shown = ["All lesions", "FCD", "Tumor", "Indeterminate", "Gliosis", "Encephalocele"]
    figure, axes = plt.subplots(1, len(tables), figsize=(7.2, 4.6))
    axes = np.atleast_1d(axes)
    offsets = np.linspace(0.30, -0.30, len(style))
    for axis, path, title in zip(axes, tables, ["A  Internal testing", "B  External testing"]):
        table = pd.read_csv(path).set_index("diagnosis")
        rows = [r for r in rows_shown if r in table.index]
        for i, r in enumerate(rows):
            y = len(rows) - 1 - i
            if i % 2 == 0:
                axis.axhspan(y - 0.45, y + 0.45, color="#f3f3f3", zorder=0, lw=0)
            for (model, colour, marker, filled), dy in zip(style, offsets):
                match = re.match(r"([\d.]+) \((\d+)/(\d+)\) \[([\d.]+), ([\d.]+)\]", str(table.loc[r, model]))
                if match is None:
                    continue
                estimate, low, high = float(match.group(1)), float(match.group(4)), float(match.group(5))
                axis.plot([low, high], [y + dy] * 2, color=colour, lw=1.1, solid_capstyle="round", zorder=2)
                axis.plot(estimate, y + dy, marker=marker, ms=4.6, color=colour, mfc=colour if filled else "white",
                          mew=1.1, zorder=3, ls="none")
        axis.set_yticks(range(len(rows)))
        axis.set_yticklabels(["%s\n(n = %d)" % (r, int(table.loc[r, "lesions"])) for r in reversed(rows)], fontsize=7.5)
        axis.set_ylim(-0.6, len(rows) - 0.4)
        axis.axhline(len(rows) - 1.5, color="#bbbbbb", lw=0.6)
        axis.set_xlim(-2, 102)
        axis.set_xticks([0, 20, 40, 60, 80, 100])
        axis.set_xlabel("Lesion-level sensitivity (%)")
        axis.grid(axis="x", color="#e5e5e5", lw=0.6)
        axis.set_axisbelow(True)
        axis.tick_params(axis="y", length=0)
        axis.set_title(title, loc="left", fontweight="bold", fontsize=9.5)
    handles = [Line2D([], [], color=c, marker=m, mfc=c if f else "white", mew=1.1, ms=5, lw=1.1, label=n)
               for n, c, m, f in style]
    figure.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.01))
    figure.tight_layout(rect=(0, 0.09, 1, 1), w_pad=2.0)
    for extension in ("png", "tiff", "pdf"):
        figure.savefig("%s.%s" % (out, extension), dpi=300, bbox_inches="tight")
    print("wrote %s.png, .tiff, .pdf" % out)


def self_test() -> None:
    cases = ["p%02d" % i for i in range(40)]
    lesions = pd.DataFrame({"case": cases, "lesion_id": 1,
                            "lesion_group": ["FCD"] * 20 + ["Tumor"] * 10 + ["Gliosis"] * 5 + ["Meningioangiomatosis"] * 5})
    detected = np.array([1, 0] * 20)
    cortseer = pd.DataFrame({"case": cases, "lesion_id": 1, **{"%s_detected_overlap" % v: detected for v in CORTSEER.values()}})
    meld = pd.DataFrame({"case": cases, "lesion_id": 1, **{"%s_detected_overlap" % v: 1 for v in MELD.values()}})
    frame = assemble(cortseer, meld, lesions, cases[:10])
    table = summarise(frame, "test").set_index("diagnosis")
    assert table.loc["All lesions", "CortSeer T2-FLAIR"].startswith("50.0 (20/40)"), table.loc["All lesions"]
    assert table.loc["FCD", "MELD Graph T1"].startswith("100.0 (10/10)"), table.loc["FCD"]
    assert table.loc["Tumor", "MELD Graph T1"] == "N/A"
    assert table.loc["Other", "lesions"] == 5
    print("Self-test complete: 0 check(s) failed.")


def parse_arguments(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m cortseer.diagnosis", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    table = sub.add_parser("table")
    table.add_argument("--label", required=True)
    table.add_argument("--cortseer", required=True, help="CortSeer output folder of cortseer.detection")
    table.add_argument("--meld", required=True, help="MELD Graph output folder of cortseer.detection")
    table.add_argument("--lesions", required=True, help="per-lesion table with case, lesion_id, lesion_group")
    table.add_argument("--fcd-cases", required=True, help="eligible FCD patients written by cortseer.fcd_comparison")
    table.add_argument("--out", required=True)
    drawing = sub.add_parser("plot")
    drawing.add_argument("tables", nargs="+", help="outputs of the table command (internal, then external)")
    drawing.add_argument("--out", default="Figure_diagnosis")
    sub.add_parser("self-test")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    arguments = parse_arguments(argv)
    self_test()
    if arguments.command == "self-test":
        return 0
    if arguments.command == "plot":
        plot(arguments.tables, arguments.out)
        return 0
    os.makedirs(arguments.out, exist_ok=True)
    frame = assemble(pd.read_csv(os.path.join(arguments.cortseer, "per_lesion.csv")),
                     pd.read_csv(os.path.join(arguments.meld, "per_lesion.csv")),
                     pd.read_csv(arguments.lesions), pd.read_csv(arguments.fcd_cases).case.astype(str).tolist())
    summary_path = os.path.join(arguments.cortseer, "summary.csv")
    summary = pd.read_csv(summary_path).set_index("model") if os.path.exists(summary_path) else None
    table = summarise(frame, arguments.label, summary)
    path = os.path.join(arguments.out, "%s_diagnosis_sensitivity.csv" % arguments.label)
    table.to_csv(path, index=False)
    print(table[["diagnosis", "lesions"] + MODELS].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
