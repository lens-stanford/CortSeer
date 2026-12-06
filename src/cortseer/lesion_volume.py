"""Lesion sensitivity by lesion volume, and how much of a difference between cohorts volume explains.

Lesions are grouped by the volume of their reference mask (``lesion_volume_cm3`` of
``per_lesion.csv``) into fixed bins: < 1, 1 to < 2.5, 2.5 to < 5, 5 to < 10 and >= 10 mL. Lesion
sensitivity is given for every CortSeer configuration with patient-level bootstrap intervals (seeds
of the evaluation run, see ``cortseer.compare``); T1-containing configurations include the lesions
of patients with a 3D T1-weighted acquisition.

With two cohorts (``--results internal=... --results external=...``; the first is the reference),
lesions of the two cohorts are compared within each bin with a two-sided Fisher exact test (T2-FLAIR,
not computed when a cohort has fewer than 10 lesions in the bin; lesions of one patient are treated
as independent), and three analyses ask whether the volume mix explains the difference in T2-FLAIR
lesion sensitivity between the cohorts. These analyses were defined after the results were known:

* A, direct standardization: each lesion of the second cohort is given the sensitivity of the
  reference cohort in its volume bin, and the mean is the sensitivity expected if only the volume
  mix differed; the share explained is (reference minus expected) / (reference minus observed);
* B, the same with ten strata (volume bin by FCD or other lesion type);
* C, logistic regression of lesion detection on cohort, log2 volume and an FCD indicator, giving the
  odds ratio of the second cohort against the reference, unadjusted and adjusted.

Intervals of A to C are percentile bootstrap intervals from ``--iterations`` resamples of patients,
drawn separately within each cohort (seeds 11 for A and B, 12 for C).

Files written to ``--out``: ``volume_bins_all_configurations.csv``, ``volume_bins_t2flair.csv`` and,
with two cohorts, ``volume_gap.csv``.

Usage
-----
    python -m cortseer.lesion_volume --results internal=RESULTS --results external=EXTERNAL_RESULTS \\
        --lesions internal=data/lesions.csv --lesions external=EXTERNAL_LESIONS --out OUT
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from cortseer.compare import CONFIGURATIONS, configuration_seed, lesion_sensitivity, lesion_table, parse_cohorts
from cortseer.stats import fisher_exact_p, format_count, short_p

BINS = [0, 1, 2.5, 5, 10, np.inf]
BIN_LABELS = ["<1", "1 to <2.5", "2.5 to <5", "5 to <10", "≥10"]
MIN_TESTED = 10
FLAIR = "det_FLAIR-only"


def volume_bin(volumes) -> np.ndarray:
    """Bin index of each volume; bins are closed below and open above."""
    return pd.cut(pd.Series(volumes, dtype=float), BINS, right=False,
                  labels=list(range(len(BIN_LABELS)))).astype(int).to_numpy()


def logistic_fit(design: np.ndarray, outcome: np.ndarray, iterations: int = 60) -> np.ndarray:
    """Maximum-likelihood logistic regression coefficients (Newton-Raphson)."""
    beta = np.zeros(design.shape[1])
    for _ in range(iterations):
        p = 1 / (1 + np.exp(-design @ beta))
        weights = p * (1 - p)
        hessian = design.T @ (design * weights[:, None]) + 1e-9 * np.eye(design.shape[1])
        step = np.linalg.solve(hessian, design.T @ (outcome - p))
        beta = beta + step
        if np.abs(step).max() < 1e-10:
            break
    return beta


def per_patient_counts(lesions: pd.DataFrame, strata: str, n_strata: int, column: str):
    """Lesions and detected lesions per patient (rows, in order of first appearance) and stratum."""
    cases = list(dict.fromkeys(lesions.case))
    index = {c: i for i, c in enumerate(cases)}
    totals = np.zeros((len(cases), n_strata))
    detected = np.zeros((len(cases), n_strata))
    for case, stratum, hit in zip(lesions.case, lesions[strata], lesions[column]):
        totals[index[case], stratum] += 1
        detected[index[case], stratum] += hit
    return cases, totals, detected


def standardized(ref_totals, ref_detected, totals) -> float:
    """Expected sensitivity of the second cohort under the reference sensitivity of each stratum.

    Strata without reference lesions take the pooled reference sensitivity.
    """
    n_ref, k_ref, n = ref_totals.sum(0), ref_detected.sum(0), totals.sum(0)
    pooled = k_ref.sum() / n_ref.sum()
    sensitivity = np.where(n_ref > 0, k_ref / np.where(n_ref > 0, n_ref, 1), pooled)
    return float((n * sensitivity).sum() / n.sum())


def bootstrap_standardization(ref_totals, ref_detected, totals, detected, iterations: int, seed: int = 11):
    generator = np.random.default_rng(seed)
    out = np.empty((iterations, 3))
    for i in range(iterations):
        a = generator.integers(0, len(ref_totals), len(ref_totals))
        b = generator.integers(0, len(totals), len(totals))
        out[i] = (ref_detected[a].sum() / ref_totals[a].sum(), detected[b].sum() / totals[b].sum(),
                  standardized(ref_totals[a], ref_detected[a], totals[b]))
    return out


def bin_rows(frames: Dict[str, pd.DataFrame], iterations: int) -> pd.DataFrame:
    rows = []
    for name, frame in frames.items():
        for model in CONFIGURATIONS:
            for b in range(len(BIN_LABELS)):
                k, n, ci, patients = lesion_sensitivity(frame[frame.bin == b], "det_" + model,
                                                        configuration_seed(model, 1), iterations)
                rows.append({"cohort": name, "model": model, "bin": b, "k": k, "n": n, "ci": ci})
    return pd.DataFrame(rows)


def bin_tables(frames: Dict[str, pd.DataFrame], iterations: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    results = bin_rows(frames, iterations)
    names = list(frames)
    rows = []
    for b, label in enumerate(BIN_LABELS):
        row = {"Lesion volume, mL": label}
        for name in names:
            part = results[(results.cohort == name) & (results.bin == b)].set_index("model")
            total = int(results[(results.cohort == name) & (results.model == "FLAIR-only")].n.sum())
            title = name.capitalize()
            n = int(part.at["FLAIR-only", "n"])
            row["%s, lesions (%% of cohort)" % title] = "%d (%.1f)" % (n, 100 * n / total)
            for model, column in CONFIGURATIONS.items():
                row["%s, %s" % (title, column)] = format_count(int(part.at[model, "k"]), int(part.at[model, "n"]),
                                                               part.at[model, "ci"])
        if len(names) == 2:
            a, c = (results[(results.cohort == n) & (results.model == "FLAIR-only") & (results.bin == b)].iloc[0]
                    for n in names)
            if min(a.n, c.n) < MIN_TESTED:
                text = "not tested (fewer than %d in a group)" % MIN_TESTED
            else:
                text = short_p(fisher_exact_p(int(a.k), int(a.n), int(c.k), int(c.n)))
            row["P value, T2-FLAIR, %s vs %s" % (names[0], names[1])] = text
        rows.append(row)
    table = pd.DataFrame(rows)
    flair = [c for c in table.columns if not any(c.endswith(", " + x) for x in ("T1", "T1+T2-FLAIR", "Union"))]
    return table, table[flair]


def gap_table(frames: Dict[str, pd.DataFrame], iterations: int) -> pd.DataFrame:
    (ref_name, ref), (name, other) = frames.items()
    for frame in (ref, other):
        frame["bin_type"] = frame.bin * 2 + frame.fcd
    gap = {}
    for variant, strata, n_strata in [("A", "bin", 5), ("B", "bin_type", 10)]:
        _, n_ref, k_ref = per_patient_counts(ref, strata, n_strata, FLAIR)
        _, n_oth, k_oth = per_patient_counts(other, strata, n_strata, FLAIR)
        expected = standardized(n_ref, k_ref, n_oth)
        boot = bootstrap_standardization(n_ref, k_ref, n_oth, k_oth, iterations)
        observed_ref, observed = k_ref.sum() / n_ref.sum(), k_oth.sum() / n_oth.sum()
        share = (boot[:, 0] - boot[:, 2]) / (boot[:, 0] - boot[:, 1])
        gap[variant] = {"ref": observed_ref, "observed": observed, "expected": expected,
                        "expected_ci": np.percentile(boot[:, 2], [2.5, 97.5]),
                        "difference": observed - expected,
                        "difference_ci": np.percentile(boot[:, 1] - boot[:, 2], [2.5, 97.5]),
                        "share": (observed_ref - expected) / (observed_ref - observed),
                        "share_ci": np.nanpercentile(share[np.isfinite(share)], [2.5, 97.5])}
    both = pd.concat([ref.assign(second=0), other.assign(second=1)], ignore_index=True)
    outcome = both[FLAIR].to_numpy(float)
    log_volume = np.log2(both.lesion_volume_cm3.to_numpy())
    ones = np.ones(len(outcome))
    designs = {"cohort": np.c_[ones, both.second], "volume": np.c_[ones, both.second, log_volume],
               "volume and FCD": np.c_[ones, both.second, log_volume, both.fcd]}
    groups_ref = [np.where((both.case.to_numpy() == c) & (both.second.to_numpy() == 0))[0]
                  for c in dict.fromkeys(ref.case)]
    groups_oth = [np.where((both.case.to_numpy() == c) & (both.second.to_numpy() == 1))[0]
                  for c in dict.fromkeys(other.case)]
    generator = np.random.default_rng(12)
    boots: Dict[str, List[np.ndarray]] = {k: [] for k in designs}
    for _ in range(iterations):
        a = generator.integers(0, len(groups_ref), len(groups_ref))
        b = generator.integers(0, len(groups_oth), len(groups_oth))
        rows = np.concatenate([groups_ref[j] for j in a] + [groups_oth[j] for j in b])
        for k, design in designs.items():
            boots[k].append(logistic_fit(design[rows], outcome[rows]))
    odds = {}
    for k, design in designs.items():
        beta = logistic_fit(design, outcome)
        samples = np.array(boots[k])
        usable = np.all(np.isfinite(samples), axis=1) & (np.abs(samples).max(axis=1) < 30)
        odds[k] = [(float(np.exp(beta[j])), np.exp(np.percentile(samples[usable, j], [2.5, 97.5])))
                   for j in range(1, design.shape[1])]

    def pct(x):
        return "%.1f" % (100 * x)

    def pct_ci(ci):
        return "[%s, %s]" % (pct(ci[0]), pct(ci[1]))

    def ratio(estimate):
        return {"Estimate": "%.2f" % estimate[0], "95% CI": "[%.2f, %.2f]" % tuple(estimate[1])}

    a, b = gap["A"], gap["B"]
    first, second = ref_name, name
    rows = [
        {"Analysis": "Observed, %s (%d lesions)" % (first, len(ref)), "Estimate": pct(a["ref"]) + "%", "95% CI": ""},
        {"Analysis": "Observed, %s (%d lesions)" % (second, len(other)), "Estimate": pct(a["observed"]) + "%",
         "95% CI": ""},
        {"Analysis": "A. Expected %s, standardized to %s sensitivity by volume bin" % (second, first),
         "Estimate": pct(a["expected"]) + "%", "95% CI": pct_ci(a["expected_ci"])},
        {"Analysis": "A. Observed minus expected %s, percentage points" % second,
         "Estimate": pct(a["difference"]), "95% CI": pct_ci(a["difference_ci"])},
        {"Analysis": "A. Share of the %s-%s difference accounted for by volume mix, %%" % (first, second),
         "Estimate": pct(a["share"]), "95% CI": pct_ci(a["share_ci"])},
        {"Analysis": "B. Expected %s, standardized by volume bin and FCD vs other type" % second,
         "Estimate": pct(b["expected"]) + "%", "95% CI": pct_ci(b["expected_ci"])},
        {"Analysis": "B. Observed minus expected %s, percentage points" % second,
         "Estimate": pct(b["difference"]), "95% CI": pct_ci(b["difference_ci"])},
        {"Analysis": "B. Share of the %s-%s difference accounted for by volume and type mix, %%" % (first, second),
         "Estimate": pct(b["share"]), "95% CI": pct_ci(b["share_ci"])},
        {"Analysis": "C. Odds ratio, %s vs %s, unadjusted" % (second, first), **ratio(odds["cohort"][0])},
        {"Analysis": "C. Odds ratio, %s vs %s, adjusted for log2 volume" % (second, first), **ratio(odds["volume"][0])},
        {"Analysis": "C. Odds ratio, %s vs %s, adjusted for log2 volume and FCD" % (second, first),
         **ratio(odds["volume and FCD"][0])},
        {"Analysis": "C. Odds ratio per doubling of lesion volume (adjusted for cohort)", **ratio(odds["volume"][1])},
    ]
    return pd.DataFrame(rows)


def parse_arguments(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m cortseer.lesion_volume", description=__doc__.splitlines()[0])
    parser.add_argument("--results", action="append", required=True,
                        help="COHORT=FOLDER, output folder of cortseer.detection; the first cohort is the reference")
    parser.add_argument("--lesions", action="append", required=True,
                        help="COHORT=FILE, per-lesion table with case, lesion_id and lesion_group")
    parser.add_argument("--iterations", type=int, default=10000)
    parser.add_argument("--out", required=True)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    arguments = parse_arguments(argv)
    results = parse_cohorts(arguments.results, "--results")
    lesions = parse_cohorts(arguments.lesions, "--lesions")
    if len(results) > 2:
        raise ValueError("give one or two cohorts")
    frames = {}
    for name, folder in results.items():
        if name not in lesions:
            raise ValueError("cohort %s needs --lesions" % name)
        frame = lesion_table(folder, pd.read_csv(lesions[name]))
        frame["bin"] = volume_bin(frame.lesion_volume_cm3)
        frame["fcd"] = (frame.lesion_group == "FCD").astype(int)
        frames[name] = frame
    os.makedirs(arguments.out, exist_ok=True)
    every, flair = bin_tables(frames, arguments.iterations)
    every.to_csv(os.path.join(arguments.out, "volume_bins_all_configurations.csv"), index=False)
    flair.to_csv(os.path.join(arguments.out, "volume_bins_t2flair.csv"), index=False)
    print(flair.to_string(index=False))
    if len(frames) == 2:
        gap = gap_table(frames, arguments.iterations)
        gap.to_csv(os.path.join(arguments.out, "volume_gap.csv"), index=False)
        print()
        print(gap.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
