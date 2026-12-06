"""Specificity of CortSeer and MELD Graph in the same lesion-free controls, paired exact McNemar.

A control is a MELD Graph false positive when MELD Graph reports any cluster (its own thresholds,
no CortSeer size filter). CortSeer outcomes are the ``clean`` column of the per-control files of
``cortseer.controls``. Specificity is given with Wilson score intervals.

Three analyses are written:

* per MELD Graph input (T1, T1+T2-FLAIR): every control with a MELD Graph run of that input;
* head to head: controls with MELD Graph runs of both inputs, all methods on the same controls;
* controls of ``--separate-dataset`` (LEMON in the article, where MELD Graph was run on a subset
  only), reported apart and excluded from the two analyses above.

Two further files describe the controls themselves. ``controls_specificity_by_source.csv`` gives
specificity by source dataset: for each CortSeer configuration in all controls, and for each MELD
Graph input in the controls with a run of that input, with the comparison set as a total
(Supplementary Table S7 of the article). ``per_control_outcomes.csv`` has one row per control
with the outcome of every method and the MELD Graph analysis the control belongs to. The source
dataset of each control is read from ``--controls`` (a per-control table with ``case`` and
``dataset``, such as ``data/controls.csv``); without it, the source is taken from the MELD Graph
table and controls without a MELD Graph run have no source.

Usage
-----
    python -m cortseer.controls_comparison --cortseer CONTROLS_RESULTS --meld data/meld_controls.csv \\
        --controls data/controls.csv --out OUT
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Optional, Sequence

import pandas as pd

from cortseer.stats import format_p, format_percent, mcnemar_exact, wilson_interval

CORTSEER = {"FLAIR-only": "CortSeer T2-FLAIR", "T1-only": "CortSeer T1",
            "T1_FLAIR": "CortSeer T1+T2-FLAIR", "Union": "CortSeer union"}
ARMS = ["T1", "T1+T2-FLAIR"]
HEAD_TO_HEAD = [("FLAIR-only", "T1+T2-FLAIR"), ("FLAIR-only", "T1"), ("T1_FLAIR", "T1+T2-FLAIR"),
                ("T1-only", "T1"), ("Union", "T1+T2-FLAIR")]
OUTCOME_COLUMNS = {"FLAIR-only": "cortseer_t2flair_specific", "T1-only": "cortseer_t1_specific",
                   "T1_FLAIR": "cortseer_t1t2flair_specific", "Union": "cortseer_union_specific",
                   "T1": "meld_t1_specific", "T1+T2-FLAIR": "meld_t1t2flair_specific"}


def specificity(outcomes: pd.Series) -> dict:
    k, n = int(outcomes.sum()), len(outcomes)
    low, high = wilson_interval(k, n)
    return {"n": n, "specific": k, "pct": 100 * k / n, "ci_low": 100 * low, "ci_high": 100 * high,
            "text": format_percent(k, n, (100 * low, 100 * high))}


def compare(cortseer: pd.Series, meld: pd.Series) -> dict:
    p, cortseer_only, meld_only = mcnemar_exact(cortseer.to_numpy(bool), meld.to_numpy(bool))
    return {"n": len(meld), "cortseer_specific": int(cortseer.sum()), "meld_specific": int(meld.sum()),
            "specific_cortseer_only": cortseer_only, "specific_meld_only": meld_only,
            "p_exact_mcnemar": p, "p_text": format_p(p)}


def analyse(cortseer: dict, meld: pd.DataFrame, separate: Sequence[str]):
    unknown = sorted(set(meld.arm) - set(ARMS))
    if unknown:
        raise ValueError("MELD Graph inputs must be %s, found %s" % (" or ".join(ARMS), unknown))
    meld = meld.assign(meld_specific=(meld.meld_fp == 0).astype(int))
    main = meld[~meld.dataset.isin(separate)]
    summary, tests = [], []
    for arm in ARMS:
        runs = main[main.arm == arm].set_index("case")
        if not runs.index.is_unique:
            raise ValueError("duplicate MELD Graph runs for %s" % arm)
        missing = sorted(set(runs.index) - set(cortseer["FLAIR-only"].index))
        if missing:
            raise ValueError("MELD Graph controls without a CortSeer result: %s" % missing[:3])
        by_source = "; ".join("%s %d/%d" % (s, int(g.sum()), len(g)) for s, g in runs.groupby("dataset").meld_specific)
        summary.append({"method": "MELD Graph, %s" % arm, **specificity(runs.meld_specific), "by_source": by_source})
        for model, label in CORTSEER.items():
            outcome = cortseer[model].reindex(runs.index)
            summary.append({"method": "%s, same %d controls as MELD %s" % (label, len(runs), arm),
                            **specificity(outcome), "by_source": ""})
            tests.append({"comparison": "%s vs MELD Graph %s" % (label, arm), **compare(outcome, runs.meld_specific)})

    wide = main.pivot_table(index="case", columns="arm", values="meld_specific").dropna()
    head = []
    for model, label in CORTSEER.items():
        head.append({"method": label, **specificity(cortseer[model].reindex(wide.index))})
    for arm in ARMS:
        head.append({"method": "MELD Graph, %s" % arm, **specificity(wide[arm])})
    head_tests = [{"comparison": "%s vs MELD Graph %s" % (CORTSEER[m], arm),
                   **compare(cortseer[m].reindex(wide.index), wide[arm])} for m, arm in HEAD_TO_HEAD]

    apart = []
    for arm in ARMS:
        runs = meld[meld.dataset.isin(separate) & (meld.arm == arm)]
        if len(runs):
            apart.append({"datasets": ", ".join(separate), "arm": arm, **specificity(runs.meld_specific)})
    return (pd.DataFrame(summary), pd.DataFrame(tests), pd.DataFrame(head), pd.DataFrame(head_tests),
            pd.DataFrame(apart))


def by_source(cortseer: dict, meld: pd.DataFrame, sources: pd.Series, separate: Sequence[str]) -> pd.DataFrame:
    """Specificity per source dataset; for MELD Graph also in the comparison set (separate datasets left out)."""
    rows = []
    for model, label in CORTSEER.items():
        outcomes = cortseer[model]
        source = sources.reindex(outcomes.index).fillna("unknown")
        for name, group in outcomes.groupby(source):
            rows.append({"method": label, "source": name, **specificity(group)})
        rows.append({"method": label, "source": "All controls", **specificity(outcomes)})
    specific = meld.assign(meld_specific=(meld.meld_fp == 0).astype(int))
    for arm in ARMS:
        runs = specific[specific.arm == arm]
        for name, group in runs.groupby("dataset").meld_specific:
            rows.append({"method": "MELD Graph, %s" % arm, "source": name, **specificity(group)})
        compared = runs[~runs.dataset.isin(separate)]
        if len(compared):
            rows.append({"method": "MELD Graph, %s" % arm, "source": "Comparison set",
                         **specificity(compared.meld_specific)})
    return pd.DataFrame(rows)


def per_control(cortseer: dict, meld: pd.DataFrame, sources: pd.Series, separate: Sequence[str]) -> pd.DataFrame:
    """One row per control: source, outcome of every method (1 = no cluster) and MELD Graph analysis."""
    table = pd.DataFrame({OUTCOME_COLUMNS[m]: cortseer[m].astype(int) for m in CORTSEER})
    table.index.name = "case"
    specific = meld.assign(meld_specific=1 - meld.meld_fp).pivot_table(index="case", columns="arm",
                                                                       values="meld_specific")
    for arm in ARMS:
        column = specific[arm] if arm in specific else pd.Series(dtype=float)
        table[OUTCOME_COLUMNS[arm]] = column.reindex(table.index).astype("Int64")
    both = table[OUTCOME_COLUMNS["T1"]].notna() & table[OUTCOME_COLUMNS["T1+T2-FLAIR"]].notna()
    any_run = table[OUTCOME_COLUMNS["T1"]].notna() | table[OUTCOME_COLUMNS["T1+T2-FLAIR"]].notna()
    source = sources.reindex(table.index)
    table.insert(0, "dataset", source)
    apart = source.isin(separate)
    table["meld_analysis"] = ""
    table.loc[both & ~apart, "meld_analysis"] = "head to head"
    table.loc[any_run & apart, "meld_analysis"] = "reported apart"
    return table.reset_index()


def parse_arguments(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m cortseer.controls_comparison",
                                     description=__doc__.splitlines()[0])
    parser.add_argument("--cortseer", required=True, help="output folder of cortseer.controls")
    parser.add_argument("--meld", required=True, help="MELD Graph per-control outcomes (case, dataset, arm, meld_fp)")
    parser.add_argument("--controls", default=None, help="per-control table with case and dataset (source)")
    parser.add_argument("--separate-dataset", action="append", default=None,
                        help="dataset reported apart (default LEMON)")
    parser.add_argument("--out", required=True)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    arguments = parse_arguments(argv)
    separate = arguments.separate_dataset or ["LEMON"]
    cortseer = {m: pd.read_csv(os.path.join(arguments.cortseer, "per_control_%s.csv" % m))
                .set_index("case")["clean"].astype(bool) for m in CORTSEER}
    meld = pd.read_csv(arguments.meld)
    summary, tests, head, head_tests, apart = analyse(cortseer, meld, separate)
    sources = meld.drop_duplicates("case").set_index("case").dataset
    if arguments.controls:
        sources = pd.read_csv(arguments.controls).set_index("case").dataset
        unknown = sorted(set(cortseer["FLAIR-only"].index) - set(sources.index))
        if unknown:
            raise ValueError("controls missing from %s: %s" % (arguments.controls, unknown[:3]))
    os.makedirs(arguments.out, exist_ok=True)
    summary.to_csv(os.path.join(arguments.out, "controls_specificity_paired_summary.csv"), index=False)
    tests.to_csv(os.path.join(arguments.out, "controls_paired_tests.csv"), index=False)
    head.to_csv(os.path.join(arguments.out, "controls_head_to_head.csv"), index=False)
    head_tests.to_csv(os.path.join(arguments.out, "controls_head_to_head_tests.csv"), index=False)
    apart.to_csv(os.path.join(arguments.out, "controls_meld_separate_datasets.csv"), index=False)
    by_source(cortseer, meld, sources, separate).to_csv(
        os.path.join(arguments.out, "controls_specificity_by_source.csv"), index=False)
    per_control(cortseer, meld, sources, separate).to_csv(
        os.path.join(arguments.out, "per_control_outcomes.csv"), index=False)
    print(summary[["method", "text", "by_source"]].to_string(index=False))
    print("\nHead to head, %d controls with both MELD Graph inputs" % (head.n.iloc[0] if len(head) else 0))
    print(head[["method", "text"]].to_string(index=False))
    print(head_tests[["comparison", "specific_cortseer_only", "specific_meld_only", "p_text"]].to_string(index=False))
    if len(apart):
        print("\nReported apart:")
        print(apart.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
