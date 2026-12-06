"""Specificity in lesion-free control participants.

Every prediction is clustered exactly as in the patient evaluation (26-connectivity, components
within 20 mm merged, optional minimum cluster size after merging). A control is specific ("clean")
when no predicted cluster remains. Specificity is reported with Wilson score intervals, because each
control contributes a single binary outcome. In the per-control file, ``n_clusters`` counts the
clusters that remain after the size filter, while ``total_predicted_ml`` and ``largest_cluster_ml``
describe the prediction before it; the per-cluster file lists the remaining clusters, largest first.

The voxelwise union needs one grid. Configurations that read different source acquisitions write
predictions on different grids; since the acquisitions share a physical frame through their affines,
masks are mapped onto the grid of the reference configuration (T2-FLAIR, available for every
participant) by nearest-neighbour resampling. No registration is performed. Individual
configurations are scored on their own grid.

Usage
-----
    python -m cortseer.controls --self-test
    python -m cortseer.controls --controls FLAIR-only=DIR --controls T1-only=DIR \\
        --controls T1+FLAIR=DIR --min-cluster-ml 0.10 --out OUT
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage

from cortseer import __version__
from cortseer.detection import (DEFAULT_UNION_MEMBERS, Config, Reporter, file_digest,
                                flat_predictions, keeps_cluster, label_merged_clusters,
                                minimum_cluster_voxels, model_slug, parse_model_dirs, read_volume,
                                write_table)
from cortseer.stats import wilson_interval


def resample_to_reference(mask: np.ndarray, source_affine: np.ndarray, reference_affine: np.ndarray,
                          reference_shape: Sequence[int]) -> np.ndarray:
    """Map a binary mask onto a reference grid by nearest-neighbour resampling through the affines."""
    if mask.shape == tuple(reference_shape) and np.allclose(source_affine, reference_affine, atol=1e-6):
        return mask
    transform = np.linalg.inv(source_affine) @ reference_affine
    resampled = ndimage.affine_transform(
        mask.astype(np.uint8), transform[:3, :3], offset=transform[:3, 3],
        output_shape=tuple(reference_shape), order=0, mode="constant", cval=0)
    return resampled > 0


def cluster_volumes(mask: np.ndarray, spacing: Sequence[float], config: Config) -> Tuple[List[float], List[float]]:
    """Volumes in mL of the merged clusters of one binary mask, largest first: (all, kept by the minimum size)."""
    labels, count = label_merged_clusters(mask, spacing, replace(config, minimum_cluster_voxels=None,
                                                                   minimum_cluster_ml=None))
    if count == 0:
        return [], []
    voxel_ml = float(np.prod(spacing)) / 1000.0
    sizes = sorted(np.bincount(labels.ravel(), minlength=count + 1)[1:].tolist(), reverse=True)
    minimum = minimum_cluster_voxels(config, spacing)
    return [size * voxel_ml for size in sizes], [size * voxel_ml for size in sizes if keeps_cluster(size, minimum)]


def control_row(case: str, all_volumes: Sequence[float], kept: Sequence[float]) -> dict:
    """Clusters remaining after the size filter; total and largest volume are before the filter."""
    return {"case": case, "n_clusters": len(kept),
            "total_predicted_ml": round(float(sum(all_volumes)), 6),
            "largest_cluster_ml": round(float(max(all_volumes)), 6) if all_volumes else 0.0,
            "clean": int(len(kept) == 0)}


def cluster_rows(case: str, kept: Sequence[float]) -> List[dict]:
    return [{"case": case, "cluster": i, "volume_ml": round(v, 6)} for i, v in enumerate(kept, start=1)]


def specificity_row(model: str, rows: Sequence[dict]) -> dict:
    n = len(rows)
    clean = sum(r["clean"] for r in rows)
    clusters = sum(r["n_clusters"] for r in rows)
    low, high = wilson_interval(clean, n)
    return {"model": model, "controls": n, "controls_clean": clean,
            "specificity": clean / n if n else float("nan"),
            "specificity_ci_low": low, "specificity_ci_high": high,
            "false_positive_clusters": clusters,
            "false_positives_per_control": clusters / n if n else float("nan")}


def self_test(reporter: Reporter, config: Config) -> None:
    reporter.stage(1, "Self-test on synthetic data")
    filtered = replace(config, minimum_cluster_voxels=None, minimum_cluster_ml=0.10)
    unfiltered = replace(config, minimum_cluster_voxels=None, minimum_cluster_ml=None)
    unit = (1.0, 1.0, 1.0)

    mask = np.zeros((80, 80, 80), dtype=bool)
    mask[10:15, 10:15, 10:14] = True
    mask[60:69, 60:71, 60] = True
    all_volumes, kept = cluster_volumes(mask, unit, filtered)
    reporter.check(len(kept) == 1 and abs(kept[0] - 0.100) < 1e-9,
                   "0.10 mL minimum: a 100-voxel (0.100 mL) cluster is kept, a 99-voxel one is dropped",
                   "volumes %s" % [round(v, 3) for v in kept])
    reporter.check(len(cluster_volumes(mask, unit, unfiltered)[1]) == 2,
                   "without a minimum both clusters remain")

    row = control_row("c", all_volumes, kept)
    reporter.check((row["clean"], row["n_clusters"], row["total_predicted_ml"]) == (0, 1, 0.199),
                   "one surviving cluster: not clean; total volume counts the dropped cluster too")
    row = control_row("c", [0.05], [])
    reporter.check((row["clean"], row["largest_cluster_ml"]) == (1, 0.05),
                   "a control whose only cluster is below the minimum is clean")

    mask = np.zeros((80, 80, 80), dtype=bool)
    mask[10:15, 10:15, 10:15] = True
    mask[10:15, 10:15, 28:33] = True
    reporter.check(len(cluster_volumes(mask, unit, unfiltered)[1]) == 1,
                   "two components 13 mm apart merge into one cluster")

    coarse_affine = np.diag([1.0, 1.0, 1.0, 1.0])
    coarse = np.zeros((40, 40, 40), dtype=bool)
    coarse[10:15, 10:15, 10:15] = True
    same = resample_to_reference(coarse, coarse_affine, coarse_affine, (40, 40, 40))
    reporter.check(same is coarse, "a mask already on the reference grid is not resampled")
    fine_affine = np.diag([0.5, 0.5, 0.5, 1.0])
    fine = resample_to_reference(coarse, coarse_affine, fine_affine, (80, 80, 80))
    reporter.check(abs(fine.sum() * 0.125 - coarse.sum()) <= 0.25 * coarse.sum(),
                   "nearest-neighbour resampling onto a 0.5 mm grid preserves volume",
                   "%.1f mm3 vs %.1f mm3" % (fine.sum() * 0.125, coarse.sum()))

    low, high = wilson_interval(235, 289)
    reporter.check(abs(low - 0.7642082) < 1e-6 and abs(high - 0.8538737) < 1e-6,
                   "Wilson interval for 235 of 289", "%.6f to %.6f" % (low, high))
    rows = [control_row("a", [], []), control_row("b", [0.5], [0.5]), control_row("c", [0.01], [])]
    spec = specificity_row("m", rows)
    reporter.check((spec["controls_clean"], spec["false_positive_clusters"]) == (2, 1),
                   "specificity counts clean controls and false-positive clusters")
    reporter.abort_if_failed("stage 1")


def score_controls(reporter: Reporter, config: Config, control_dirs: Dict[str, str],
                   union_members: Sequence[str], union_label: str = "Union"):
    reporter.stage(2, "Input inventory")
    files = {model: flat_predictions(directory) for model, directory in control_dirs.items()}
    for model, found in files.items():
        reporter.check(bool(found), "control predictions found for %s" % model, "%d files" % len(found))
    reporter.abort_if_failed("stage 2")
    union_enabled = bool(union_members) and all(m in files for m in union_members)
    reference_model = union_members[0] if union_enabled else None
    union_cases = sorted(set.intersection(*[set(files[m]) for m in union_members])) if union_enabled else []
    if union_enabled:
        reporter.item("union reference grid", reference_model)
        reporter.item("controls with every union member", len(union_cases))

    reporter.stage(3, "Scoring")
    per_control: Dict[str, List[dict]] = {model: [] for model in files}
    per_cluster: Dict[str, List[dict]] = {model: [] for model in files}
    if union_enabled:
        per_control[union_label] = []
        per_cluster[union_label] = []
    resampled: List[str] = []
    cases = sorted(set().union(*[set(found) for found in files.values()]))
    started = time.time()
    for position, case in enumerate(cases, start=1):
        loaded = {}
        for model, found in files.items():
            if case not in found:
                continue
            volume = read_volume(found[case])
            loaded[model] = volume
            all_volumes, kept = cluster_volumes(volume.data != 0, volume.spacing, config)
            per_control[model].append(control_row(case, all_volumes, kept))
            per_cluster[model].extend(cluster_rows(case, kept))
        if case in union_cases:
            reference = loaded[reference_model]
            combined = reference.data != 0
            moved = False
            for model in union_members[1:]:
                source = loaded[model]
                moved |= source.shape != reference.shape or not np.allclose(
                    source.affine, reference.affine, atol=1e-6)
                combined = combined | resample_to_reference(
                    source.data != 0, source.affine, reference.affine, reference.shape)
            if moved:
                resampled.append(case)
            all_volumes, kept = cluster_volumes(combined, reference.spacing, config)
            per_control[union_label].append(control_row(case, all_volumes, kept))
            per_cluster[union_label].extend(cluster_rows(case, kept))
        if position % 25 == 0 or position == len(cases):
            reporter.write("    scored %d of %d controls (%.0f s elapsed)" % (position, len(cases), time.time() - started))
    if union_enabled:
        reporter.item("controls resampled for the union", len(resampled))
    return per_control, per_cluster, resampled


def parse_arguments(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m cortseer.controls",
                                     description="Specificity in lesion-free controls.",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--controls", action="append", default=None, metavar="MODEL=DIR",
                        help="folder of <case>.nii.gz control predictions")
    parser.add_argument("--union-members", default=",".join(DEFAULT_UNION_MEMBERS),
                        help="comma-separated models in the union; the first defines the union grid")
    parser.add_argument("--min-cluster-voxels", type=int, default=None)
    parser.add_argument("--min-cluster-ml", type=float, default=None)
    parser.add_argument("--out", dest="output_dir", default=None)
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    arguments = parse_arguments(argv)
    if arguments.min_cluster_voxels and arguments.min_cluster_ml:
        raise SystemExit("--min-cluster-voxels and --min-cluster-ml cannot be combined")
    config = Config(minimum_cluster_voxels=arguments.min_cluster_voxels,
                    minimum_cluster_ml=arguments.min_cluster_ml)
    reporter = Reporter()
    try:
        self_test(reporter, config)
    except SystemExit as error:
        return int(error.code or 0)
    if arguments.self_test:
        reporter.write("")
        reporter.write("Self-test complete: %d check(s) failed." % len(reporter.failures))
        return 1 if reporter.failures else 0
    control_dirs = parse_model_dirs(arguments.controls, "--controls")
    if not control_dirs or not arguments.output_dir:
        raise SystemExit("--controls and --out are required")
    union_members = tuple(m for m in arguments.union_members.split(",") if m)
    try:
        per_control, per_cluster, resampled = score_controls(reporter, config, control_dirs, union_members)
    except SystemExit as error:
        return int(error.code or 0)

    reporter.stage(4, "Output")
    os.makedirs(arguments.output_dir, exist_ok=True)
    written = []
    summary = []
    for model, rows in per_control.items():
        name = "per_control_%s.csv" % model_slug(model)
        write_table(os.path.join(arguments.output_dir, name), rows)
        written.append(name)
        name = "per_control_cluster_%s.csv" % model_slug(model)
        write_table(os.path.join(arguments.output_dir, name), per_cluster[model],
                    fieldnames=["case", "cluster", "volume_ml"])
        written.append(name)
        summary.append(specificity_row(model, rows))
        row = summary[-1]
        reporter.item(model, "%d/%d clean (%.1f%%) [%.1f, %.1f]" % (
            row["controls_clean"], row["controls"], 100 * row["specificity"],
            100 * row["specificity_ci_low"], 100 * row["specificity_ci_high"]))
    write_table(os.path.join(arguments.output_dir, "control_specificity.csv"), summary)
    written.append("control_specificity.csv")
    manifest = {
        "script": "cortseer.controls", "cortseer_version": __version__,
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "connectivity": config.connectivity, "merge_distance_mm": config.merge_distance_mm,
        "minimum_cluster_voxels": config.minimum_cluster_voxels,
        "minimum_cluster_ml": config.minimum_cluster_ml,
        "union_members": list(union_members),
        "controls_scored": {model: len(rows) for model, rows in per_control.items()},
        "controls_resampled_for_union": resampled,
        "outputs": {name: file_digest(os.path.join(arguments.output_dir, name)) for name in written},
    }
    with open(os.path.join(arguments.output_dir, "control_run_manifest.json"), "w") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
    reporter.write("")
    reporter.write("Run complete: %d check(s) failed." % len(reporter.failures))
    reporter.save(os.path.join(arguments.output_dir, "control_log.txt"))
    return 1 if reporter.failures else 0


if __name__ == "__main__":
    sys.exit(main())
