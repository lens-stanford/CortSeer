"""Detection by subgroup: reference standard, source dataset, scanner and sex (Supplemental Material).

Every table is computed from the per-case and per-lesion files of ``cortseer.detection`` and the
per-case tables of ``data/``. One or more cohorts are given as ``COHORT=PATH`` (for example
``internal=...`` and ``external=...``); the cohort name, capitalized, labels the rows. T2-FLAIR
counts use every patient of the cohort; T1, T1+T2-FLAIR and union counts use the patients with a
3D T1-weighted acquisition (the patients of their per-case files). Intervals are patient-level
percentile bootstrap intervals with the seeds of the evaluation run (see ``cortseer.compare``).
P values are two-sided Fisher exact tests of T2-FLAIR patient detection between the two groups of
a factor; they were not prespecified, are not adjusted and are not computed when a group has
fewer than 10 patients. Groups with more than two levels (source dataset, three vendors) are not
tested.

Files written to ``--out``:

* ``reference_basis_patients.csv``: patient detection by reference standard. Definition A counts
  every patient with a surgical specimen (``specimen_available``); definition B counts patients
  with a diagnostic histopathologic result (``histopathology_diagnostic``) and, in a cohort with
  patients whose lesions have both bases (mixed basis, from ``diagnosis_basis`` of the lesion
  table), splits them into all lesions histopathologic and mixed basis;
* ``reference_basis_lesions.csv`` and ``reference_basis_lesion_types.csv``: lesion detection by the
  basis of each lesion and lesion type, and the lesion types in each basis;
* ``reference_basis_fcd_meld.csv`` (with ``--meld`` and ``--fcd-cases``): CortSeer and MELD Graph
  with the same input in the FCD comparison set of ``cortseer.fcd_comparison``, by definition B,
  with exact McNemar tests in each stratum;
* ``<cohort>_source_dataset.csv`` and ``<cohort>_source_dataset_all_configurations.csv`` for each
  cohort with more than one source dataset: patient and lesion sensitivity, positive predictive
  value, false-positive clusters and Dice by dataset; no tests, because the datasets differ in
  lesion type by construction;
* ``controls_by_source.csv`` (with ``--controls`` and ``--control-table``): specificity of each
  configuration by control source, with Wilson score intervals and the mean number of clusters;
* ``scanner.csv`` and ``<cohort>_dataset_by_scanner.csv``: patient detection by field strength and
  vendor, also within each dataset given by ``--within-dataset`` (MR-RATE by default, the one
  development dataset with both field strengths), and the number of patients per dataset,
  field strength and vendor;
* ``sex.csv``: patient detection by sex, with the number of FCD and tumor lesions in each group;
* ``subgroups_t2flair.csv``: T2-FLAIR patient detection by reference standard (definition B),
  source dataset, field strength, vendor and sex, one column per cohort.

Usage
-----
    python -m cortseer.subgroups --results internal=RESULTS --patients internal=data/patients.csv \\
        --lesions internal=data/lesions.csv --out OUT
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from cortseer.compare import (CONFIGURATIONS, configuration_seed, group_metrics, lesion_sensitivity, lesion_table,
                              load_per_case, load_run, parse_cohorts)
from cortseer.stats import fisher_exact_p, format_count, mcnemar_exact, short_p, wilson_interval

MIN_TESTED = 10
DATASET_ORDER = ["Bonn", "IDEAS", "MR-RATE", "UCSF-PDGM", "Institutional"]
CONTROL_ORDER = ["Bonn", "IDEAS", "LEMON", "Institutional"]
LESION_TYPES = ["FCD", "Tumor", "Indeterminate", "Gliosis", "Encephalocele", "Other MCD", "MOGHE",
                "Meningioangiomatosis"]
TYPE_NAMES = {"Tumor": "tumor", "Indeterminate": "indeterminate", "Gliosis": "gliosis",
              "Encephalocele": "encephalocele", "Meningioangiomatosis": "meningioangiomatosis"}
VENDORS = {"Siemens": "Siemens", "GE": "GE HealthCare", "Philips": "Philips"}
SAME_INPUT = [("T1", "T1-only", "MELD_T1"), ("T1+T2-FLAIR", "T1_FLAIR", "MELD_T1FLAIR")]


def ordered(values, order: Sequence[str]) -> List[str]:
    present = list(dict.fromkeys(values))
    return [v for v in order if v in present] + sorted(v for v in present if v not in order)


def metrics(per_case: Dict[str, pd.DataFrame], cases: Sequence[str], iterations: int) -> Dict[str, dict]:
    return {m: group_metrics(per_case[m], cases, configuration_seed(m, 0), iterations) for m in CONFIGURATIONS}


def cell(result: dict) -> str:
    return format_count(result.get("detected", 0), result["patients"], result.get("sens_ci"))


def fisher(a: dict, b: dict) -> Optional[float]:
    if min(a["patients"], b["patients"]) < MIN_TESTED:
        return None
    return fisher_exact_p(a["detected"], a["patients"], b["detected"], b["patients"])


def mixed_basis(lesions: pd.DataFrame) -> pd.Series:
    """1 for patients with lesions of both bases (histopathologic and radiologic)."""
    return lesions.groupby("case").diagnosis_basis.agg(lambda s: int(s.nunique() > 1))


# Reference standard


def basis_groups(patients: pd.DataFrame, lesions: pd.DataFrame) -> List[tuple]:
    """(definition, group, cases, compared group, comparison label) in table order."""
    table = patients.set_index("case")
    specimen = table.specimen_available == 1
    diagnostic = table.histopathology_diagnostic == 1
    mixed = mixed_basis(lesions).reindex(table.index).fillna(0) == 1
    a, b = "A. Specimen available", "B. Diagnostic histopathology"
    groups = [(a, "Histopathologic specimen", specimen, "No specimen", "no specimen"),
              (a, "No specimen", ~specimen, None, None)]
    if mixed.any():
        groups += [(b, "Diagnostic histopathology, any lesion", diagnostic, "Radiologic only", "radiologic only"),
                   (b, "All lesions histopathologic", diagnostic & ~mixed, "Radiologic only", "radiologic only"),
                   (b, "Mixed basis", diagnostic & mixed, None, None)]
    else:
        groups += [(b, "Diagnostic histopathology", diagnostic, "Radiologic only", "radiologic only")]
    groups.append((b, "Radiologic only", ~diagnostic, None, None))
    return [(d, g, table.index[mask].tolist(), other, label) for d, g, mask, other, label in groups]


def reference_patients(cohorts: Dict[str, dict], iterations: int) -> pd.DataFrame:
    rows = []
    for name, cohort in cohorts.items():
        groups = basis_groups(cohort["patients"], cohort["lesions"])
        results = {g: metrics(cohort["per_case"], cases, iterations) for _, g, cases, _, _ in groups}
        for definition, group, cases, other, label in groups:
            t2 = results[group]["FLAIR-only"]
            text = ""
            if other:
                p = fisher(t2, results[other]["FLAIR-only"])
                text = (short_p(p) if p is not None else "not tested (fewer than %d in a group)" % MIN_TESTED)
                text += " (vs %s)" % label
            elif group == "Mixed basis":
                text = "not tested (%d patients)" % len(cases)
            rows.append({"Cohort": name.capitalize(), "Definition": definition, "Group": group, "Patients": len(cases),
                         "Lesions": t2.get("lesions", 0),
                         **{CONFIGURATIONS[m]: cell(results[group][m]) for m in CONFIGURATIONS},
                         "P value, T2-FLAIR (Fisher)": text})
    return pd.DataFrame(rows)


def reference_lesions(cohorts: Dict[str, dict], iterations: int):
    rows, mix = [], []
    bases = [("Histopathology", "Histopathologic"), ("Radiological only", "Radiologic")]
    for name, cohort in cohorts.items():
        frame = cohort["lesion_frame"]
        types = [t for t in LESION_TYPES if (frame.lesion_group == t).any()]
        for basis, label in bases:
            sub = frame[frame.diagnosis_basis == basis]
            counts = sub.lesion_group.value_counts()
            mix.append({"Cohort": name.capitalize(), "Lesion basis": label, "Lesions": len(sub),
                        **{t: "%d (%.1f)" % (counts.get(t, 0), 100 * counts.get(t, 0) / len(sub)) for t in types}})
            for kind in ["All types", "FCD", "Tumor", "Other types"]:
                if kind == "All types":
                    part = sub
                elif kind == "Other types":
                    part = sub[~sub.lesion_group.isin(["FCD", "Tumor"])]
                else:
                    part = sub[sub.lesion_group == kind]
                row = {"Cohort": name.capitalize(), "Lesion basis": label, "Lesion type": kind, "Lesions": len(part)}
                for m, column in CONFIGURATIONS.items():
                    k, n, ci, _ = lesion_sensitivity(part, "det_" + m, configuration_seed(m, 1), iterations)
                    row[column] = format_count(k, n, ci)
                rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(mix).fillna("0 (0.0)")


def reference_fcd_meld(cohorts: Dict[str, dict]) -> pd.DataFrame:
    rows = []
    for name, cohort in cohorts.items():
        if "meld" not in cohort:
            continue
        fcd = cohort["fcd_cases"]
        diagnostic = cohort["patients"].set_index("case").histopathology_diagnostic.reindex(fcd).to_numpy()
        for label, mask in [("All", np.ones(len(fcd), bool)), ("Diagnostic histopathology", diagnostic == 1),
                            ("Radiologic only", diagnostic == 0)]:
            cases = list(np.array(fcd)[mask])
            row = {"Cohort": name.capitalize(), "Basis (definition B)": label, "Patients": len(cases)}
            flair = cohort["per_case"]["FLAIR-only"].loc[cases].detected_overlap
            row["CortSeer T2-FLAIR"] = format_count(int(flair.sum()), len(cases))
            for inputs, model, arm in SAME_INPUT:
                a = cohort["per_case"][model].loc[cases].detected_overlap
                b = cohort["meld"][arm].loc[cases].detected_overlap
                p, a_only, b_only = mcnemar_exact(a.to_numpy(), b.to_numpy())
                row["CortSeer " + inputs] = format_count(int(a.sum()), len(cases))
                row["MELD Graph " + inputs] = format_count(int(b.sum()), len(cases))
                row["Discordant, %s (CortSeer only/MELD Graph only)" % inputs] = "%d/%d" % (a_only, b_only)
                row["P value, " + inputs] = short_p(p) if len(cases) >= MIN_TESTED else "not tested"
            rows.append(row)
    return pd.DataFrame(rows)


# Source dataset


def type_mix(lesions: pd.DataFrame) -> str:
    counts = lesions.lesion_group.value_counts()
    return ", ".join("%s %d" % (TYPE_NAMES.get(t, t), counts[t]) for t in counts.index)


def dice_text(result: dict) -> str:
    if not result["patients"] or result["dice"] is None:
        return "N/A"
    return "%.2f (%.2f–%.2f)" % result["dice"]


def source_datasets(name: str, cohort: dict, iterations: int):
    per_case, patients, lesions = cohort["per_case"], cohort["patients"], cohort["lesions"]
    datasets = ordered(patients.dataset, DATASET_ORDER)
    groups = {d: patients.case[patients.dataset == d].tolist() for d in datasets}
    total = "All " + name
    groups[total] = per_case["FLAIR-only"].index.tolist()
    results = {d: metrics(per_case, cases, iterations) for d, cases in groups.items()}
    mixes = {d: type_mix(lesions[lesions.dataset == d]) for d in datasets}
    mixes[total] = type_mix(lesions)
    flair = []
    for d in groups:
        r = results[d]["FLAIR-only"]
        flair.append({"Source dataset": d, "Patients": r["patients"], "Lesions": r["lesions"],
                      "Lesion types (no.)": mixes[d],
                      "Sensitivity, patient": format_count(r["detected"], r["patients"], r["sens_ci"]),
                      "Sensitivity, lesion": format_count(r["lesions_detected"], r["lesions"], r["lesion_ci"]),
                      "Positive predictive value, cluster": format_count(r["tp_clusters"], r["clusters"], r["ppv_ci"]),
                      "False-positive clusters per patient, mean": "%.2f" % r["fp_mean"],
                      "Dice, detected patients, median (IQR)": dice_text(r)})
    every = []
    for d in groups:
        for m, column in CONFIGURATIONS.items():
            r = results[d][m]
            every.append({"Source dataset": d, "Configuration": column, "Patients": r["patients"],
                          "Lesions": r["lesions"],
                          "Sensitivity, patient": format_count(r["detected"], r["patients"], r["sens_ci"]),
                          "Sensitivity, lesion": format_count(r["lesions_detected"], r["lesions"], r["lesion_ci"]),
                          "Positive predictive value, cluster": format_count(r["tp_clusters"], r["clusters"],
                                                                             r["ppv_ci"]),
                          "False-positive clusters per patient, mean": "%.2f" % r["fp_mean"]})
    return pd.DataFrame(flair), pd.DataFrame(every)


def controls_by_source(folder: str, sources: pd.Series) -> pd.DataFrame:
    per_control = {m: pd.read_csv(os.path.join(folder, "per_control_%s.csv" % m)).set_index("case")
                   for m in CONFIGURATIONS}
    unknown = sorted(set(per_control["FLAIR-only"].index) - set(sources.index))
    if unknown:
        raise ValueError("controls missing from the control table: %s" % unknown[:3])
    names = ordered(sources.reindex(per_control["FLAIR-only"].index), CONTROL_ORDER)
    rows = []
    for name in names + ["All controls"]:
        groups = {m: t if name == "All controls" else t[sources.reindex(t.index) == name]
                  for m, t in per_control.items()}
        row = {"Control source": name, "Controls": len(groups["FLAIR-only"])}
        for m, column in CONFIGURATIONS.items():
            k, n = int((groups[m].n_clusters == 0).sum()), len(groups[m])
            row[column] = format_count(k, n, wilson_interval(k, n))
        for m, column in CONFIGURATIONS.items():
            row["Clusters per control, " + column] = "%.2f" % groups[m].n_clusters.mean()
        rows.append(row)
    return pd.DataFrame(rows)


# Scanner and sex


def scanner_groups(patients: pd.DataFrame, prefix: str = "") -> List[tuple]:
    groups = []
    for strength in sorted(patients.field_strength_t.dropna().unique(), reverse=True):
        groups.append((prefix + "Field strength", "%g T" % strength,
                       patients.case[patients.field_strength_t == strength].tolist()))
    for vendor, label in VENDORS.items():
        if (patients.vendor == vendor).any():
            groups.append((prefix + "Vendor", label, patients.case[patients.vendor == vendor].tolist()))
    return groups


def sex_groups(patients: pd.DataFrame) -> List[tuple]:
    if not patients.sex.isin(["F", "M"]).all():
        raise ValueError("sex must be F or M for every patient")
    return [("Sex", "Female", patients.case[patients.sex == "F"].tolist()),
            ("Sex", "Male", patients.case[patients.sex == "M"].tolist())]


def factor_table(cohorts: Dict[str, dict], groups_of, iterations: int) -> pd.DataFrame:
    """Patient detection per group, all configurations; Fisher test for factors with two groups."""
    rows = []
    for name, cohort in cohorts.items():
        groups = groups_of(cohort)
        results = {(f, g): metrics(cohort["per_case"], cases, iterations) for f, g, cases in groups}
        levels = {}
        for f, g, _ in groups:
            levels.setdefault(f, []).append(g)
        for f, g, cases in groups:
            t2 = results[(f, g)]["FLAIR-only"]
            text = ""
            if len(levels[f]) == 2 and levels[f][0] == g:
                other = levels[f][1]
                label = other.lower() if f == "Sex" else other
                o = results[(f, other)]["FLAIR-only"]
                p = fisher(t2, o)
                if p is not None:
                    text = "%s (vs %s)" % (short_p(p), label)
                elif o["patients"] < t2["patients"]:
                    text = "not tested (%s group has %d patients)" % (label, o["patients"])
                else:
                    text = "not tested (%s group has %d patients)" % (g, t2["patients"])
            rows.append({"Cohort": name.capitalize(), "Factor": f, "Group": g, "Patients": len(cases),
                         "Lesions": t2.get("lesions", 0),
                         **{CONFIGURATIONS[m]: cell(results[(f, g)][m]) for m in CONFIGURATIONS},
                         "P value, T2-FLAIR (Fisher)": text})
    return pd.DataFrame(rows)


def scanner_table(cohorts: Dict[str, dict], within: Sequence[str], iterations: int) -> pd.DataFrame:
    def groups_of(cohort):
        patients = cohort["patients"]
        groups = scanner_groups(patients)
        for dataset in within:
            if (patients.dataset == dataset).any() and patients.dataset.nunique() > 1:
                groups += scanner_groups(patients[patients.dataset == dataset], "%s only, " % dataset)
        return groups
    return factor_table(cohorts, groups_of, iterations)


def scanner_crosstab(patients: pd.DataFrame) -> pd.DataFrame:
    table = patients.groupby(["dataset", "field_strength_t", "vendor"]).size().reset_index()
    table.columns = ["Source dataset", "Field strength, T", "Vendor", "Patients"]
    table["Vendor"] = table.Vendor.map(VENDORS).fillna(table.Vendor)
    return table


def sex_table(cohorts: Dict[str, dict], iterations: int) -> pd.DataFrame:
    table = factor_table(cohorts, lambda c: sex_groups(c["patients"]), iterations)
    counts = {}
    for name, cohort in cohorts.items():
        for code, group in [("F", "Female"), ("M", "Male")]:
            cases = set(cohort["patients"].case[cohort["patients"].sex == code])
            lesions = cohort["lesions"][cohort["lesions"].case.isin(cases)]
            counts[(name.capitalize(), group)] = ("%d/%d" % ((lesions.lesion_group == "FCD").sum(), len(lesions)),
                                                  "%d/%d" % ((lesions.lesion_group == "Tumor").sum(), len(lesions)))
    keys = list(zip(table.Cohort, table.Group))
    table.insert(5, "FCD lesions", [counts[k][0] for k in keys])
    table.insert(6, "Tumor lesions", [counts[k][1] for k in keys])
    return table.drop(columns=["Factor"])


# One T2-FLAIR table for all factors


def t2flair_table(cohorts: Dict[str, dict], iterations: int) -> pd.DataFrame:
    def groups_of(cohort):
        patients = cohort["patients"]
        groups = [("Reference standard", "Diagnostic histopathology",
                   patients.case[patients.histopathology_diagnostic == 1].tolist()),
                  ("Reference standard", "Radiologic diagnosis only",
                   patients.case[patients.histopathology_diagnostic == 0].tolist())]
        if patients.dataset.nunique() > 1:
            groups += [("Source dataset", d, patients.case[patients.dataset == d].tolist())
                       for d in ordered(patients.dataset, DATASET_ORDER)]
        groups += [g for g in scanner_groups(patients) if g[0] == "Field strength"]
        groups += [("Vendor", label, patients.case[patients.vendor == vendor].tolist())
                   for vendor, label in VENDORS.items()]
        return groups + sex_groups(patients)

    results, keys = {}, []
    for name, cohort in cohorts.items():
        for f, g, cases in groups_of(cohort):
            results[(name, f, g)] = (group_metrics(cohort["per_case"]["FLAIR-only"], cases, 0, iterations)
                                     if cases else {"patients": 0})
            if (f, g) not in keys:
                keys.append((f, g))
    rows = []
    for f, g in keys:
        row = {"Factor": f, "Subgroup": g}
        for name in cohorts:
            r = results.get((name, f, g), {"patients": 0})
            if r["patients"]:
                text = cell(r)
            else:
                text = "N/A" if f == "Source dataset" else "No patients"
            row["%s, T2-FLAIR" % name.capitalize()] = text
        for name in cohorts:
            levels = [k[2] for k in results if k[0] == name and k[1] == f and results[k]["patients"]]
            text = ""
            if f != "Source dataset" and len(levels) == 2 and g == levels[0]:
                p = fisher(results[(name, f, levels[0])], results[(name, f, levels[1])])
                text = short_p(p) if p is not None else "not tested"
                if f == "Vendor":
                    text += " (vs %s)" % levels[1]
            row["%s, P value" % name.capitalize()] = text
        rows.append(row)
    return pd.DataFrame(rows)


def parse_arguments(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m cortseer.subgroups", description=__doc__.splitlines()[0])
    parser.add_argument("--results", action="append", required=True,
                        help="COHORT=FOLDER, output folder of cortseer.detection (CortSeer, primary analysis)")
    parser.add_argument("--patients", action="append", required=True,
                        help="COHORT=FILE, per-patient table with case, dataset, sex, field_strength_t, vendor, "
                             "specimen_available and histopathology_diagnostic")
    parser.add_argument("--lesions", action="append", required=True,
                        help="COHORT=FILE, per-lesion table with case, lesion_id, dataset, lesion_group and "
                             "diagnosis_basis")
    parser.add_argument("--meld", action="append", default=None, help="COHORT=FOLDER, MELD Graph output folder")
    parser.add_argument("--fcd-cases", action="append", default=None,
                        help="COHORT=FILE, eligible FCD patients written by cortseer.fcd_comparison")
    parser.add_argument("--controls", default=None, help="output folder of cortseer.controls")
    parser.add_argument("--control-table", default=None, help="per-control table with case and dataset (source)")
    parser.add_argument("--within-dataset", action="append", default=None,
                        help="dataset whose scanners are also compared on their own (default MR-RATE)")
    parser.add_argument("--iterations", type=int, default=10000)
    parser.add_argument("--out", required=True)
    return parser.parse_args(argv)


def load_cohorts(arguments: argparse.Namespace) -> Dict[str, dict]:
    results = parse_cohorts(arguments.results, "--results")
    patients = parse_cohorts(arguments.patients, "--patients")
    lesions = parse_cohorts(arguments.lesions, "--lesions")
    meld = parse_cohorts(arguments.meld, "--meld")
    fcd = parse_cohorts(arguments.fcd_cases, "--fcd-cases")
    cohorts = {}
    for name, folder in results.items():
        if name not in patients or name not in lesions:
            raise ValueError("cohort %s needs --patients and --lesions" % name)
        per_case = load_run(folder)
        table = pd.read_csv(patients[name])
        unknown = sorted(set(per_case["FLAIR-only"].index) ^ set(table.case))
        if unknown:
            raise ValueError("%s: scored patients and per-patient table differ, e.g. %s" % (name, unknown[:3]))
        lesion_rows = pd.read_csv(lesions[name])
        cohort = {"per_case": per_case, "patients": table, "lesions": lesion_rows,
                  "lesion_frame": lesion_table(folder, lesion_rows)}
        if name in meld:
            if name not in fcd:
                raise ValueError("cohort %s: --meld needs --fcd-cases" % name)
            cohort["meld"] = {arm: load_per_case(os.path.join(meld[name], "per_case_%s.csv" % arm))
                              for arm in ("MELD_T1", "MELD_T1FLAIR")}
            cohort["fcd_cases"] = pd.read_csv(fcd[name]).case.tolist()
        cohorts[name] = cohort
    return cohorts


def main(argv: Optional[Sequence[str]] = None) -> int:
    arguments = parse_arguments(argv)
    cohorts = load_cohorts(arguments)
    iterations = arguments.iterations
    within = arguments.within_dataset or ["MR-RATE"]
    os.makedirs(arguments.out, exist_ok=True)
    out = arguments.out
    outputs = {"reference_basis_patients": reference_patients(cohorts, iterations)}
    outputs["reference_basis_lesions"], outputs["reference_basis_lesion_types"] = reference_lesions(cohorts, iterations)
    if any("meld" in c for c in cohorts.values()):
        outputs["reference_basis_fcd_meld"] = reference_fcd_meld(cohorts)
    for name, cohort in cohorts.items():
        if cohort["patients"].dataset.nunique() > 1:
            flair, every = source_datasets(name, cohort, iterations)
            outputs[name + "_source_dataset"] = flair
            outputs[name + "_source_dataset_all_configurations"] = every
            outputs[name + "_dataset_by_scanner"] = scanner_crosstab(cohort["patients"])
    if arguments.controls:
        if not arguments.control_table:
            raise ValueError("--controls needs --control-table")
        sources = pd.read_csv(arguments.control_table).set_index("case").dataset
        outputs["controls_by_source"] = controls_by_source(arguments.controls, sources)
    outputs["scanner"] = scanner_table(cohorts, within, iterations)
    outputs["sex"] = sex_table(cohorts, iterations)
    outputs["subgroups_t2flair"] = t2flair_table(cohorts, iterations)
    for name, table in outputs.items():
        table.to_csv(os.path.join(out, name + ".csv"), index=False)
    print(outputs["subgroups_t2flair"].to_string(index=False))
    print("\nWritten to %s: %s" % (out, ", ".join(sorted(n + ".csv" for n in outputs))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
