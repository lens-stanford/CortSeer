"""Detection metrics for volumetric lesion segmentation models.

Scores binary lesion predictions against curated ground-truth lesion instance maps and reports
patient-level, lesion-level and cluster-level detection performance with bootstrap confidence
intervals. Designed for cross-validated out-of-fold predictions from several models evaluated on a
common cohort, with an optional voxelwise union of models.

Protocol
--------
Predictions and ground truth are binarized. Predicted clusters are 26-connectivity connected
components merged when the minimum voxel-to-voxel distance between them is at most
``merge_distance_mm``; distances are physical, computed from each image header, so anisotropic
acquisitions are handled without resampling. Ground-truth lesions are taken from instance maps in
which each lesion carries a distinct integer label, so lesion identity reflects neuroradiologist
review rather than an automated proximity rule.

An optional minimum cluster size discards merged predicted clusters before scoring. It can be given
as a voxel count (``--min-cluster-voxels``) or as a physical volume (``--min-cluster-ml``); the volume
is the voxel count times the voxel volume from the reference image header zooms, so the same
threshold applies to every acquisition regardless of voxel size.

Two detection criteria are reported side by side. Under the overlap criterion a predicted cluster
detects a lesion when the two share at least one voxel. Under the border-zone criterion a predicted
cluster detects a lesion when the minimum physical distance between them is at most
``border_distance_mm``, which reproduces the tolerance used by surface-based FCD detection methods.

A patient is detected when at least one predicted cluster detects at least one lesion. Lesion-level
sensitivity scores each ground-truth lesion independently. Cluster-level positive predictive value is
the pooled fraction of predicted clusters that detect any lesion. Dice and Jaccard indices are
computed on whole binarized masks.

Execution stages
----------------
Each stage prints its own checks and the run aborts at the first stage that fails, so that no metric
is produced from inputs that have not been validated.

    1  environment and configuration
    2  input inventory
    3  geometry validation
    4  self-test on synthetic data with analytically known results
    5  scoring
    6  aggregation
    7  output and provenance manifest

Usage
-----
    python -m cortseer.detection --self-test
    python -m cortseer.detection --instance-dir MAPS \\
        --predictions FLAIR-only=RESULTS_007 --predictions T1-only=RESULTS_008 \\
        --predictions T1+FLAIR=RESULTS_009 --min-cluster-ml 0.10 --out OUT
    python -m cortseer.detection --instance-dir MAPS --flat-predictions MELD_T1=DIR --out OUT

``--predictions`` points to an nnU-Net results folder and collects the out-of-fold predictions in
``fold_*/validation``; ``--flat-predictions`` points to a folder of ``<case>.nii.gz`` files.
All inputs are opened read-only. Outputs are written to the directory given by ``--out``.
"""

from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import os
import platform
import sys
import time
from dataclasses import dataclass, field, asdict, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import nibabel as nib
import scipy
from scipy import ndimage

from cortseer import __version__

DEFAULT_UNION_MEMBERS = ("FLAIR-only", "T1-only", "T1+FLAIR")
DEFAULT_COMMON_COHORT_MODELS = ("T1-only", "T1+FLAIR")


# Configuration


@dataclass
class Config:
    """Paths and protocol parameters for one evaluation run."""

    prediction_roots: Dict[str, str] = field(default_factory=dict)
    prediction_glob: str = "fold_*/validation/*.nii.gz"
    flat_prediction_dirs: Dict[str, str] = field(default_factory=dict)
    instance_dir: str = ""
    lesion_metadata_csv: str = ""
    output_dir: str = ""

    union_label: str = "Union"
    union_members: Tuple[str, ...] = DEFAULT_UNION_MEMBERS
    common_cohort_models: Tuple[str, ...] = DEFAULT_COMMON_COHORT_MODELS

    connectivity: int = 26
    merge_distance_mm: float = 20.0
    border_distance_mm: float = 20.0
    minimum_cluster_voxels: Optional[int] = None
    minimum_cluster_ml: Optional[float] = None
    crop_margin_mm: float = 25.0
    affine_tolerance_mm: float = 1e-3

    bootstrap_iterations: int = 10000
    random_seed: int = 0

    def model_names(self) -> List[str]:
        return list(self.prediction_roots) + list(self.flat_prediction_dirs)

    def union_enabled(self) -> bool:
        return bool(self.union_members) and all(m in self.model_names() for m in self.union_members)


# Reporting


class Reporter:
    """Writes progress and check results to the console and to a log file."""

    def __init__(self, quiet: bool = False) -> None:
        self.lines: List[str] = []
        self.failures: List[str] = []
        self.warnings: List[str] = []
        self.quiet = quiet

    def write(self, text: str = "") -> None:
        if not self.quiet:
            print(text, flush=True)
        self.lines.append(text)

    def stage(self, number: int, title: str) -> None:
        self.write("")
        self.write("=" * 78)
        self.write("STAGE %d  %s" % (number, title))
        self.write("=" * 78)

    def item(self, key: str, value) -> None:
        self.write("    %-46s %s" % (key, value))

    def check(self, passed: bool, description: str, detail: str = "", severity: str = "error") -> bool:
        tag = "PASS" if passed else ("WARN" if severity == "warning" else "FAIL")
        self.write("  [%s] %s%s" % (tag, description, (" | " + detail) if detail else ""))
        if not passed:
            (self.warnings if severity == "warning" else self.failures).append(description)
        return passed

    def abort_if_failed(self, stage_name: str) -> None:
        if self.failures:
            self.write("")
            self.write("Run aborted after %s: %d check(s) failed." % (stage_name, len(self.failures)))
            for item in self.failures:
                self.write("    " + item)
            raise SystemExit(1)

    def save(self, path: str) -> None:
        with open(path, "w") as handle:
            handle.write("\n".join(self.lines) + "\n")


# Image handling


@dataclass
class Volume:
    data: np.ndarray
    spacing: Tuple[float, float, float]
    affine: np.ndarray
    shape: Tuple[int, ...]

    @property
    def voxel_volume_mm3(self) -> float:
        return float(np.prod(self.spacing))


def read_volume(path: str) -> Volume:
    image = nib.load(path)
    data = np.asanyarray(image.dataobj)
    spacing = tuple(float(z) for z in image.header.get_zooms()[:3])
    return Volume(data, spacing, np.asarray(image.affine, dtype=float), tuple(data.shape))


def geometry_matches(a: Volume, b: Volume, affine_tolerance_mm: float) -> bool:
    """Grids are compatible when shapes are identical and affines agree to the given tolerance.

    Shape equality is required for voxelwise comparison. Header zoom fields are not compared, since
    small floating-point differences between otherwise identical grids are common and do not affect
    voxel correspondence.
    """
    return a.shape == b.shape and np.allclose(a.affine, b.affine, atol=affine_tolerance_mm)


def crop_to_union_bounding_box(masks: Sequence[np.ndarray], margin_mm: float,
                               spacing: Sequence[float]) -> List[np.ndarray]:
    """Crop arrays to the bounding box of their union plus a physical margin.

    The margin is at least the largest distance threshold used downstream, so cropping cannot change
    any distance-based decision.
    """
    union = np.zeros_like(masks[0], dtype=bool)
    for mask in masks:
        union |= mask != 0
    if not union.any():
        return list(masks)
    coordinates = np.array(np.where(union))
    lower = coordinates.min(axis=1)
    upper = coordinates.max(axis=1) + 1
    margin_voxels = [int(np.ceil(margin_mm / s)) + 1 for s in spacing]
    lower = np.maximum(lower - margin_voxels, 0)
    upper = np.minimum(upper + margin_voxels, masks[0].shape)
    window = tuple(slice(int(lower[i]), int(upper[i])) for i in range(3))
    return [mask[window] for mask in masks]


# Clustering and scoring


def connectivity_structure(connectivity: int) -> np.ndarray:
    if connectivity == 6:
        return ndimage.generate_binary_structure(3, 1)
    if connectivity == 26:
        return ndimage.generate_binary_structure(3, 3)
    raise ValueError("connectivity must be 6 or 26, received %r" % connectivity)


def minimum_cluster_voxels(config: Config, spacing: Sequence[float]) -> Optional[float]:
    """Minimum cluster size in voxels for an image with the given spacing, or None."""
    if config.minimum_cluster_voxels and config.minimum_cluster_ml:
        raise ValueError("set a minimum cluster size in voxels or in mL, not both")
    if config.minimum_cluster_ml:
        # Physical threshold: the voxel count needed depends on the voxel volume of this image.
        return config.minimum_cluster_ml / (float(np.prod(spacing)) / 1000.0)
    return config.minimum_cluster_voxels


def keeps_cluster(voxels: int, minimum_voxels: Optional[float]) -> bool:
    # The tolerance keeps a cluster lying exactly on the threshold despite rounding of the zooms.
    return not minimum_voxels or voxels >= minimum_voxels - 1e-9


def label_merged_clusters(mask: np.ndarray, spacing: Sequence[float], config: Config) -> Tuple[np.ndarray, int]:
    """Label connected components, merging those within ``merge_distance_mm`` of one another.

    The merge is realised by dilating the mask by half the threshold in physical space and labelling
    the dilated field: two components receive the same label exactly when the gap between them is at
    most the threshold. Merging is transitive. The minimum cluster size, if set, is applied to the
    merged clusters.
    """
    structure = connectivity_structure(config.connectivity)
    if not mask.any():
        return np.zeros(mask.shape, dtype=np.int32), 0
    distance = ndimage.distance_transform_edt(~mask, sampling=spacing)
    dilated_labels, _ = ndimage.label(distance <= (config.merge_distance_mm / 2.0), structure=structure)
    merged = np.where(mask, dilated_labels, 0).astype(np.int32)
    present = [value for value in np.unique(merged) if value != 0]
    relabelled = np.zeros_like(merged)
    for index, value in enumerate(present, start=1):
        relabelled[merged == value] = index
    count = len(present)
    minimum_voxels = minimum_cluster_voxels(config, spacing)
    if minimum_voxels:
        kept = 0
        filtered = np.zeros_like(relabelled)
        for label in range(1, count + 1):
            if keeps_cluster(int((relabelled == label).sum()), minimum_voxels):
                kept += 1
                filtered[relabelled == label] = kept
        relabelled, count = filtered, kept
    return relabelled, count


@dataclass
class CaseResult:
    case: str
    n_lesions: int
    n_clusters: int
    predicted_voxels: int
    lesion_voxels: int
    overlapping_voxels: int
    dice: float
    jaccard: float
    detected_overlap: int
    lesions_detected_overlap: int
    true_positive_clusters_overlap: int
    false_positive_clusters_overlap: int
    detected_border: int
    lesions_detected_border: int
    true_positive_clusters_border: int
    false_positive_clusters_border: int
    clusters: List[dict] = field(default_factory=list)
    lesions: List[dict] = field(default_factory=list)


def score_case(case: str, prediction: np.ndarray, instance_map: np.ndarray,
               spacing: Sequence[float], config: Config) -> CaseResult:
    """Score one case: clustering, both detection criteria, and whole-mask overlap indices."""
    prediction_cropped, instance_cropped = crop_to_union_bounding_box(
        [prediction != 0, instance_map], config.crop_margin_mm, spacing)
    cluster_labels, n_clusters = label_merged_clusters(prediction_cropped != 0, spacing, config)
    lesion_ids = [int(value) for value in np.unique(instance_cropped) if value != 0]
    n_lesions = len(lesion_ids)

    # Overlap indices are computed on the whole binarized prediction, before the size filter.
    predicted_voxels = int((prediction_cropped != 0).sum())
    lesion_voxels = int((instance_cropped != 0).sum())
    overlapping = int(np.logical_and(prediction_cropped != 0, instance_cropped != 0).sum())
    denominator = predicted_voxels + lesion_voxels
    dice = (2.0 * overlapping / denominator) if denominator else float("nan")
    union_voxels = denominator - overlapping
    jaccard = (overlapping / union_voxels) if union_voxels else float("nan")

    overlap_relation = np.zeros((n_clusters, n_lesions), dtype=bool)
    border_relation = np.zeros((n_clusters, n_lesions), dtype=bool)
    shared_voxels = np.zeros((n_clusters, n_lesions), dtype=int)
    for column, lesion_id in enumerate(lesion_ids):
        lesion_mask = instance_cropped == lesion_id
        distance_to_lesion = ndimage.distance_transform_edt(~lesion_mask, sampling=spacing)
        for row in range(n_clusters):
            cluster_mask = cluster_labels == row + 1
            shared = int(np.logical_and(cluster_mask, lesion_mask).sum())
            shared_voxels[row, column] = shared
            overlap_relation[row, column] = shared > 0
            if shared > 0:
                border_relation[row, column] = True
            elif cluster_mask.any():
                border_relation[row, column] = bool(
                    distance_to_lesion[cluster_mask].min() <= config.border_distance_mm)

    def summarise(relation: np.ndarray) -> Tuple[int, int, int, int]:
        true_positives = int(relation.any(axis=1).sum()) if n_clusters else 0
        lesions_found = int(relation.any(axis=0).sum()) if n_lesions else 0
        return true_positives, n_clusters - true_positives, lesions_found, int(lesions_found >= 1)

    tp_overlap, fp_overlap, lesions_overlap, patient_overlap = summarise(overlap_relation)
    tp_border, fp_border, lesions_border, patient_border = summarise(border_relation)

    voxel_volume = float(np.prod(spacing))
    clusters = []
    for row in range(n_clusters):
        voxels = int((cluster_labels == row + 1).sum())
        clusters.append({
            "case": case,
            "cluster": row + 1,
            "voxels": voxels,
            "volume_cm3": round(voxels * voxel_volume / 1000.0, 4),
            "detects_lesion_overlap": int(overlap_relation[row].any()),
            "detects_lesion_border": int(border_relation[row].any()),
            "lesions_overlapped": "|".join(
                str(lesion_ids[column]) for column in np.where(overlap_relation[row])[0]),
        })
    lesions = []
    for column, lesion_id in enumerate(lesion_ids):
        lesions.append({
            "case": case,
            "lesion_id": lesion_id,
            "lesion_voxels": int((instance_cropped == lesion_id).sum()),
            "lesion_volume_cm3": round(int((instance_cropped == lesion_id).sum()) * voxel_volume / 1000.0, 4),
            "detected_overlap": int(overlap_relation[:, column].any()) if n_clusters else 0,
            "detected_border": int(border_relation[:, column].any()) if n_clusters else 0,
            "overlapping_voxels": int(shared_voxels[:, column].sum()),
        })

    return CaseResult(
        case=case, n_lesions=n_lesions, n_clusters=n_clusters, predicted_voxels=predicted_voxels,
        lesion_voxels=lesion_voxels, overlapping_voxels=overlapping, dice=dice, jaccard=jaccard,
        detected_overlap=patient_overlap, lesions_detected_overlap=lesions_overlap,
        true_positive_clusters_overlap=tp_overlap, false_positive_clusters_overlap=fp_overlap,
        detected_border=patient_border, lesions_detected_border=lesions_border,
        true_positive_clusters_border=tp_border, false_positive_clusters_border=fp_border,
        clusters=clusters, lesions=lesions)


# Statistics


def bootstrap_ratio_interval(numerators: Sequence[float], denominators: Sequence[float],
                             iterations: int, seed: int) -> Tuple[float, float]:
    """Percentile bootstrap interval for a ratio of sums, resampled at the case level."""
    numerators = np.asarray(numerators, dtype=float)
    denominators = np.asarray(denominators, dtype=float)
    n = len(numerators)
    if n == 0 or denominators.sum() == 0:
        return (float("nan"), float("nan"))
    generator = np.random.default_rng(seed)
    estimates = np.empty(iterations)
    for index in range(iterations):
        sample = generator.integers(0, n, n)
        total = denominators[sample].sum()
        estimates[index] = numerators[sample].sum() / total if total > 0 else np.nan
    low, high = np.nanpercentile(estimates, [2.5, 97.5])
    return (float(low), float(high))


def format_ratio(numerator: int, denominator: int, interval: Optional[Tuple[float, float]] = None) -> str:
    if denominator == 0:
        return "not estimable"
    text = "%5.1f%% (%d/%d)" % (100.0 * numerator / denominator, numerator, denominator)
    if interval is not None:
        text += " [%.1f, %.1f]" % (100.0 * interval[0], 100.0 * interval[1])
    return text


# Stages


def case_name(path: str) -> str:
    return os.path.basename(path)[: -len(".nii.gz")]


def pooled_predictions(root: str, pattern: str) -> Dict[str, str]:
    """Map case identifier to prediction path, taking the first occurrence across folds."""
    found: Dict[str, str] = {}
    for path in sorted(glob.glob(os.path.join(root, pattern))):
        found.setdefault(case_name(path), path)
    return found


def flat_predictions(directory: str) -> Dict[str, str]:
    return {case_name(path): path for path in sorted(glob.glob(os.path.join(directory, "*.nii.gz")))}


def stage_environment(reporter: Reporter, config: Config, mode: str) -> None:
    reporter.stage(1, "Environment and configuration")
    reporter.item("cortseer version", __version__)
    reporter.item("python", platform.python_version())
    reporter.item("platform", platform.platform())
    reporter.item("numpy / scipy / nibabel", "%s / %s / %s" % (np.__version__, scipy.__version__, nib.__version__))
    reporter.item("connectivity", config.connectivity)
    reporter.item("cluster merge distance (mm)", config.merge_distance_mm)
    reporter.item("border-zone distance (mm)", config.border_distance_mm)
    reporter.item("minimum cluster size (voxels)", config.minimum_cluster_voxels or "none")
    reporter.item("minimum cluster size (mL, from header zooms)", config.minimum_cluster_ml or "none")
    reporter.item("affine tolerance (mm)", config.affine_tolerance_mm)
    reporter.item("bootstrap iterations", config.bootstrap_iterations)
    reporter.item("random seed", config.random_seed)
    reporter.item("output directory", config.output_dir or "none")
    reporter.item("mode", mode)


def stage_inventory(reporter: Reporter, config: Config) -> Tuple[Dict[str, Dict[str, str]], Dict[str, str], List[str]]:
    reporter.stage(2, "Input inventory")
    instance_maps = flat_predictions(config.instance_dir)
    reporter.check(bool(instance_maps), "ground-truth instance maps found",
                   "%d files in %s" % (len(instance_maps), config.instance_dir))
    predictions: Dict[str, Dict[str, str]] = {}
    for model, root in config.prediction_roots.items():
        if not os.path.isdir(root):
            reporter.check(False, "prediction directory exists for %s" % model, root)
            continue
        cases = pooled_predictions(root, config.prediction_glob)
        all_paths = sorted(glob.glob(os.path.join(root, config.prediction_glob)))
        reporter.check(len(all_paths) == len(cases),
                       "one prediction file per case for %s" % model,
                       "%d files, %d unique cases" % (len(all_paths), len(cases)))
        predictions[model] = cases
    for model, directory in config.flat_prediction_dirs.items():
        if not os.path.isdir(directory):
            reporter.check(False, "prediction directory exists for %s" % model, directory)
            continue
        predictions[model] = flat_predictions(directory)
        reporter.check(bool(predictions[model]), "predictions found for %s" % model,
                       "%d files" % len(predictions[model]))
    for model, cases in predictions.items():
        reporter.item("cases with a prediction, %s" % model, len(cases))
    reporter.check(len(predictions) == len(config.model_names()),
                   "all configured models have predictions",
                   "%d of %d" % (len(predictions), len(config.model_names())))
    reporter.abort_if_failed("stage 2")

    cohort_sets = [set(predictions[model]) for model in config.common_cohort_models if model in predictions]
    common = sorted(set.intersection(*cohort_sets) & set(instance_maps)) if cohort_sets else []
    reporter.item("common cohort (%s)" % ", ".join(config.common_cohort_models), len(common))
    return predictions, instance_maps, common


def stage_geometry(reporter: Reporter, config: Config, predictions: Dict[str, Dict[str, str]],
                   instance_maps: Dict[str, str]) -> Tuple[List[str], Dict[str, List[str]]]:
    reporter.stage(3, "Geometry validation")
    reporter.write("  Shapes must be identical and affines must agree to %g mm for voxelwise comparison."
                   % config.affine_tolerance_mm)
    mismatches: Dict[str, List[str]] = {}
    reference_geometry: Dict[str, Volume] = {}
    for case, path in instance_maps.items():
        reference_geometry[case] = read_volume(path)
    for model, cases in predictions.items():
        bad = []
        for case, path in cases.items():
            if case not in reference_geometry:
                continue
            if not geometry_matches(read_volume(path), reference_geometry[case], config.affine_tolerance_mm):
                bad.append(case)
                mismatches.setdefault(case, []).append(model)
        reporter.check(not bad, "prediction grids match the ground truth for %s" % model,
                       "%d mismatched: %s" % (len(bad), ", ".join(bad[:8])))
    union_eligible: List[str] = []
    if config.union_enabled():
        union_eligible = sorted(
            case for case in instance_maps
            if all(case in predictions.get(model, {}) for model in config.union_members)
            and case not in mismatches)
        reporter.item("cases eligible for the voxelwise union", len(union_eligible))
    else:
        reporter.item("voxelwise union", "not computed (not all of %s configured)" % ", ".join(config.union_members))
    if mismatches:
        reporter.write("  Mismatched cases are excluded from the affected model and from the union.")
        reporter.write("  No image is resampled.")
    return union_eligible, mismatches


def stage_self_test(reporter: Reporter, config: Config) -> None:
    """Score synthetic cases whose correct results can be derived by hand."""
    reporter.stage(4, "Self-test on synthetic data")
    # The protocol checks use clusters smaller than any production size threshold, so they run with
    # the threshold disabled; the threshold itself is tested separately at the end.
    filtered_config = config
    config = replace(config, minimum_cluster_voxels=None, minimum_cluster_ml=None)
    reporter.item("minimum cluster size, protocol checks", "disabled (threshold tested separately)")
    spacing = (1.0, 1.0, 1.0)
    shape = (60, 60, 60)
    checks: List[Tuple[str, bool, str]] = []

    def empty():
        return np.zeros(shape, dtype=np.int16)

    instance = empty()
    instance[10:14, 10:14, 10:14] = 1
    instance[40:44, 40:44, 40:44] = 2
    prediction = empty()
    prediction[11:13, 11:13, 11:13] = 1
    prediction[41:43, 41:43, 41:43] = 1
    result = score_case("two_lesions_both_found", prediction, instance, spacing, config)
    checks.append(("two lesions, one cluster on each: 2 clusters, 2 lesions detected, no false positive",
                   (result.n_clusters, result.lesions_detected_overlap, result.false_positive_clusters_overlap,
                    result.detected_overlap) == (2, 2, 0, 1),
                   "clusters=%d lesions=%d fp=%d" % (result.n_clusters, result.lesions_detected_overlap,
                                                     result.false_positive_clusters_overlap)))

    instance = empty()
    instance[10:14, 10:14, 10:14] = 1
    prediction = empty()
    prediction[10:14, 10:14, 20:24] = 1
    result = score_case("border_zone_only", prediction, instance, spacing, config)
    checks.append(("cluster 7 mm from the lesion: not detected by overlap, detected within the border zone",
                   (result.detected_overlap, result.detected_border, result.false_positive_clusters_overlap,
                    result.false_positive_clusters_border) == (0, 1, 1, 0),
                   "overlap=%d border=%d" % (result.detected_overlap, result.detected_border)))

    instance = empty()
    instance[10:14, 10:14, 10:14] = 1
    instance[10:14, 10:14, 24:28] = 2
    prediction = empty()
    prediction[10:14, 10:14, 10:28] = 1
    result = score_case("one_cluster_two_lesions", prediction, instance, spacing, config)
    checks.append(("one cluster spanning two lesions: 1 cluster, 2 lesions detected, PPV counts it once",
                   (result.n_clusters, result.lesions_detected_overlap,
                    result.true_positive_clusters_overlap) == (1, 2, 1),
                   "clusters=%d lesions=%d tp=%d" % (result.n_clusters, result.lesions_detected_overlap,
                                                     result.true_positive_clusters_overlap)))

    instance = empty()
    instance[10:14, 10:14, 10:14] = 1
    prediction = empty()
    prediction[10:12, 10:14, 10:14] = 1
    result = score_case("dice_half", prediction, instance, spacing, config)
    expected_dice = 2.0 * 32 / (32 + 64)
    checks.append(("Dice for a prediction covering half the lesion equals %.4f" % expected_dice,
                   abs(result.dice - expected_dice) < 1e-9, "computed %.6f" % result.dice))

    anisotropic = (1.0, 1.0, 5.0)
    instance = np.zeros((40, 40, 20), dtype=np.int16)
    instance[10:14, 10:14, 5] = 1
    prediction = np.zeros((40, 40, 20), dtype=np.int16)
    prediction[10:14, 10:14, 9] = 1
    result = score_case("anisotropic_border", prediction, instance, anisotropic, config)
    checks.append(("with 5 mm slices, a 20 mm gap across slices is inside the border zone, not an overlap",
                   (result.detected_overlap, result.detected_border) == (0, 1),
                   "overlap=%d border=%d" % (result.detected_overlap, result.detected_border)))

    instance = empty()
    instance[10:14, 10:14, 10:14] = 1
    result = score_case("empty_prediction", empty(), instance, spacing, config)
    checks.append(("empty prediction: nothing detected, no cluster, Dice zero",
                   (result.n_clusters, result.detected_overlap, result.dice) == (0, 0, 0.0),
                   "clusters=%d detected=%d dice=%.1f" % (result.n_clusters, result.detected_overlap, result.dice)))

    instance = empty()
    instance[10:14, 10:14, 10:14] = 1
    prediction = empty()
    prediction[10:14, 10:14, 10:14] = 1
    prediction[10:14, 10:14, 26:30] = 1
    result = score_case("merge_within_threshold", prediction, instance, spacing, config)
    checks.append(("two predicted components 13 mm apart merge into one cluster",
                   result.n_clusters == 1, "clusters=%d" % result.n_clusters))

    prediction = empty()
    prediction[10:14, 10:14, 10:14] = 1
    prediction[10:14, 10:14, 40:44] = 1
    result = score_case("no_merge_beyond_threshold", prediction, instance, spacing, config)
    checks.append(("two predicted components 27 mm apart remain separate clusters",
                   result.n_clusters == 2, "clusters=%d" % result.n_clusters))

    # Volume threshold: one lesion with a large true-positive cluster, plus a false-positive cluster
    # far away whose size sits just above or just below 0.10 mL at the given voxel size.
    volume_config = replace(filtered_config, minimum_cluster_voxels=None, minimum_cluster_ml=0.10)
    voxel_config = replace(filtered_config, minimum_cluster_voxels=100, minimum_cluster_ml=None)

    def volume_case(block):
        grid = (160, 160, 80)
        instance = np.zeros(grid, dtype=np.int16)
        instance[5:25, 5:25, 5:15] = 1
        prediction = np.zeros(grid, dtype=np.int16)
        prediction[5:25, 5:25, 5:15] = 1
        prediction[100:100 + block[0], 100:100 + block[1], 60:60 + block[2]] = 1
        return prediction, instance

    volume_cases = [
        ("1 mm isotropic, 100 voxels (0.100 mL): kept", (1.0, 1.0, 1.0), (10, 10, 1), 2),
        ("1 mm isotropic, 99 voxels (0.099 mL): discarded", (1.0, 1.0, 1.0), (9, 11, 1), 1),
        ("0.5 x 0.5 x 1 mm, 400 voxels (0.100 mL): kept", (0.5, 0.5, 1.0), (20, 20, 1), 2),
        ("0.5 x 0.5 x 1 mm, 399 voxels (0.09975 mL): discarded", (0.5, 0.5, 1.0), (21, 19, 1), 1),
        ("1 x 1 x 3 mm, 34 voxels (0.102 mL): kept", (1.0, 1.0, 3.0), (17, 2, 1), 2),
        ("1 x 1 x 3 mm, 33 voxels (0.099 mL): discarded", (1.0, 1.0, 3.0), (11, 3, 1), 1),
    ]
    for description, voxel_size, block, expected_clusters in volume_cases:
        prediction, instance = volume_case(block)
        result = score_case("volume_threshold", prediction, instance, voxel_size, volume_config)
        checks.append(("minimum cluster volume 0.10 mL, %s" % description,
                       (result.n_clusters, result.false_positive_clusters_overlap, result.detected_overlap)
                       == (expected_clusters, expected_clusters - 1, 1),
                       "clusters=%d fp=%d" % (result.n_clusters, result.false_positive_clusters_overlap)))

    prediction, instance = volume_case((21, 19, 1))
    by_voxels = score_case("voxel_threshold", prediction, instance, (0.5, 0.5, 1.0), voxel_config)
    by_volume = score_case("volume_threshold", prediction, instance, (0.5, 0.5, 1.0), volume_config)
    checks.append(("0.5 x 0.5 x 1 mm, 399 voxels: kept by a 100-voxel minimum, discarded by a 0.10 mL minimum",
                   (by_voxels.n_clusters, by_volume.n_clusters) == (2, 1),
                   "voxels=%d volume=%d" % (by_voxels.n_clusters, by_volume.n_clusters)))

    instance = np.zeros((40, 40, 20), dtype=np.int16)
    instance[10:14, 10:14, 5:7] = 1
    prediction = np.zeros((40, 40, 20), dtype=np.int16)
    prediction[10:14, 10:14, 5:7] = 1
    result = score_case("small_true_positive", prediction, instance, (1.0, 1.0, 1.0), volume_config)
    checks.append(("a 32-voxel (0.032 mL) cluster on a lesion is discarded, so the lesion is missed",
                   (result.n_clusters, result.detected_overlap, result.lesions_detected_overlap) == (0, 0, 0),
                   "clusters=%d detected=%d" % (result.n_clusters, result.detected_overlap)))

    for description, passed, detail in checks:
        reporter.check(passed, description, detail)
    reporter.abort_if_failed("stage 4")


def stage_scoring(reporter: Reporter, config: Config, predictions: Dict[str, Dict[str, str]],
                  instance_maps: Dict[str, str], union_eligible: Sequence[str],
                  mismatches: Dict[str, List[str]]) -> Dict[str, List[CaseResult]]:
    reporter.stage(5, "Scoring")
    names = list(predictions) + ([config.union_label] if config.union_enabled() else [])
    results: Dict[str, List[CaseResult]] = {name: [] for name in names}
    union_set = set(union_eligible)
    cases = sorted(instance_maps)
    started = time.time()
    for position, case in enumerate(cases, start=1):
        reference = read_volume(instance_maps[case])
        instance_map = reference.data.astype(np.int32)
        for model, paths in predictions.items():
            if case not in paths or model in mismatches.get(case, []):
                continue
            prediction = read_volume(paths[case])
            if not geometry_matches(prediction, reference, config.affine_tolerance_mm):
                continue
            results[model].append(score_case(case, prediction.data, instance_map, reference.spacing, config))
        if case in union_set:
            combined = np.zeros(reference.shape, dtype=bool)
            for model in config.union_members:
                combined |= read_volume(predictions[model][case]).data != 0
            results[config.union_label].append(
                score_case(case, combined, instance_map, reference.spacing, config))
        if position % 25 == 0 or position == len(cases):
            reporter.write("    scored %d of %d cases (%.0f s elapsed)" % (position, len(cases), time.time() - started))
    for model, scored in results.items():
        reporter.check(bool(scored), "cases scored for %s" % model, "%d cases" % len(scored))
    return results


def summarise_results(model: str, scored: Sequence[CaseResult], config: Config, seed: int) -> dict:
    """Pooled detection metrics with patient-level bootstrap intervals for one model."""
    detected = np.array([r.detected_overlap for r in scored], dtype=float)
    lesions_found = np.array([r.lesions_detected_overlap for r in scored], dtype=float)
    lesion_counts = np.array([r.n_lesions for r in scored], dtype=float)
    true_positives = np.array([r.true_positive_clusters_overlap for r in scored], dtype=float)
    cluster_counts = np.array([r.n_clusters for r in scored], dtype=float)
    false_positives = np.array([r.false_positive_clusters_overlap for r in scored], dtype=float)
    patient_ci = bootstrap_ratio_interval(detected, np.ones_like(detected), config.bootstrap_iterations, seed)
    lesion_ci = bootstrap_ratio_interval(lesions_found, lesion_counts, config.bootstrap_iterations, seed + 1)
    ppv_ci = bootstrap_ratio_interval(true_positives, cluster_counts, config.bootstrap_iterations, seed + 2)
    dice_values = np.array([r.dice for r in scored if r.detected_overlap == 1], dtype=float)
    return {
        "model": model,
        "cases": len(scored),
        "lesions": int(lesion_counts.sum()),
        "patients_detected": int(detected.sum()),
        "sensitivity_patient": float(detected.mean()),
        "sensitivity_patient_ci_low": patient_ci[0],
        "sensitivity_patient_ci_high": patient_ci[1],
        "lesions_detected": int(lesions_found.sum()),
        "sensitivity_lesion": float(lesions_found.sum() / lesion_counts.sum()),
        "sensitivity_lesion_ci_low": lesion_ci[0],
        "sensitivity_lesion_ci_high": lesion_ci[1],
        "predicted_clusters": int(cluster_counts.sum()),
        "true_positive_clusters": int(true_positives.sum()),
        "ppv_cluster": float(true_positives.sum() / cluster_counts.sum()) if cluster_counts.sum() else float("nan"),
        "ppv_cluster_ci_low": ppv_ci[0],
        "ppv_cluster_ci_high": ppv_ci[1],
        "false_positive_clusters": int(false_positives.sum()),
        "false_positives_per_case_median": float(np.median(false_positives)),
        "false_positives_per_case_mean": float(false_positives.mean()),
        "cases_without_false_positive": int((false_positives == 0).sum()),
        "dice_detected_median": float(np.median(dice_values)) if dice_values.size else float("nan"),
        "patients_detected_border": int(sum(r.detected_border for r in scored)),
        "lesions_detected_border": int(sum(r.lesions_detected_border for r in scored)),
    }


def stage_aggregate(reporter: Reporter, config: Config, results: Dict[str, List[CaseResult]]) -> List[dict]:
    reporter.stage(6, "Aggregation")
    reporter.write("  Confidence intervals are percentile bootstrap intervals with %d iterations,"
                   % config.bootstrap_iterations)
    reporter.write("  resampled at the case level. A fixed seed makes every interval reproducible.")
    reporter.write("")
    summary: List[dict] = []
    header = "  %-14s %5s %7s  %-28s %-28s %-28s" % (
        "model", "cases", "lesions", "sensitivity, patient", "sensitivity, lesion", "PPV, cluster")
    reporter.write(header)
    reporter.write("  " + "-" * (len(header) - 2))
    for index, (model, scored) in enumerate(results.items()):
        if not scored:
            continue
        # Each model has its own seed block, so intervals do not depend on which other models are run.
        row = summarise_results(model, scored, config, config.random_seed + index * 100)
        summary.append(row)
        reporter.write("  %-14s %5d %7d  %-28s %-28s %-28s" % (
            model, row["cases"], row["lesions"],
            format_ratio(row["patients_detected"], row["cases"],
                         (row["sensitivity_patient_ci_low"], row["sensitivity_patient_ci_high"])),
            format_ratio(row["lesions_detected"], row["lesions"],
                         (row["sensitivity_lesion_ci_low"], row["sensitivity_lesion_ci_high"])),
            format_ratio(row["true_positive_clusters"], row["predicted_clusters"],
                         (row["ppv_cluster_ci_low"], row["ppv_cluster_ci_high"]))))
    return summary


def write_table(path: str, rows: List[dict], fieldnames: Optional[List[str]] = None) -> None:
    fieldnames = list(fieldnames or [])
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def file_digest(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()[:16]


def model_slug(model: str) -> str:
    return model.replace("+", "_").replace(" ", "_").replace("/", "_")


def stage_output(reporter: Reporter, config: Config, results: Dict[str, List[CaseResult]],
                 summary: List[dict], mismatches: Dict[str, List[str]],
                 lesion_metadata: Dict[Tuple[str, int], dict]) -> None:
    reporter.stage(7, "Output and provenance")
    os.makedirs(config.output_dir, exist_ok=True)
    written: List[str] = []

    def save(name: str, rows: List[dict]) -> None:
        if not rows:
            return
        write_table(os.path.join(config.output_dir, name), rows)
        written.append(name)
        reporter.item(name, "%d rows" % len(rows))

    for model, scored in results.items():
        if not scored:
            continue
        case_rows = []
        for result in scored:
            row = asdict(result)
            row.pop("clusters")
            row.pop("lesions")
            case_rows.append(row)
        save("per_case_%s.csv" % model_slug(model), case_rows)
        save("per_cluster_%s.csv" % model_slug(model), [c for r in scored for c in r.clusters])

    lesion_rows: Dict[Tuple[str, int], dict] = {}
    for model, scored in results.items():
        for result in scored:
            for lesion in result.lesions:
                key = (lesion["case"], lesion["lesion_id"])
                row = lesion_rows.setdefault(key, {
                    "case": lesion["case"], "lesion_id": lesion["lesion_id"],
                    "lesion_voxels": lesion["lesion_voxels"], "lesion_volume_cm3": lesion["lesion_volume_cm3"]})
                row["%s_detected_overlap" % model] = lesion["detected_overlap"]
                row["%s_detected_border" % model] = lesion["detected_border"]
    for key, row in lesion_rows.items():
        metadata = lesion_metadata.get(key, {})
        row["hemisphere"] = metadata.get("hemisphere", "")
        row["lobe"] = metadata.get("lobe", "")
    save("per_lesion.csv", [lesion_rows[key] for key in sorted(lesion_rows)])
    save("summary.csv", summary)
    save("geometry_mismatches.csv",
         [{"case": case, "models": ";".join(models)} for case, models in sorted(mismatches.items())])

    configuration = asdict(config)
    for key in ("prediction_roots", "flat_prediction_dirs"):
        configuration[key] = {model: os.path.basename(os.path.normpath(path))
                              for model, path in configuration[key].items()}
    for key in ("instance_dir", "lesion_metadata_csv", "output_dir"):
        configuration[key] = os.path.basename(os.path.normpath(configuration[key])) if configuration[key] else ""
    manifest = {
        "script": "cortseer.detection",
        "cortseer_version": __version__,
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "python": platform.python_version(),
        "libraries": {"numpy": np.__version__, "scipy": scipy.__version__, "nibabel": nib.__version__},
        "configuration": configuration,
        "cases_scored": {model: len(scored) for model, scored in results.items() if scored},
        "geometry_mismatches": {case: models for case, models in mismatches.items()},
        "outputs": {name: file_digest(os.path.join(config.output_dir, name)) for name in written},
    }
    with open(os.path.join(config.output_dir, "run_manifest.json"), "w") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
    reporter.item("run_manifest.json", "%d outputs recorded with checksums" % len(written))
    reporter.write("")
    reporter.write("  All outputs written to %s" % config.output_dir)


def read_lesion_metadata(path: str) -> Dict[Tuple[str, int], dict]:
    if not path or not os.path.exists(path):
        return {}
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    metadata: Dict[Tuple[str, int], dict] = {}
    for row in rows:
        case = row.get("case_id") or row.get("case")
        if case is None or "lesion_id" not in row:
            continue
        metadata[(case, int(row["lesion_id"]))] = row
    return metadata


def parse_model_dirs(items: Optional[Sequence[str]], option: str) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit("%s expects MODEL=DIR, got %s" % (option, item))
        name, directory = item.split("=", 1)
        mapping[name] = directory
    return mapping


def parse_arguments(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m cortseer.detection",
        description="Detection metrics for volumetric lesion segmentation models.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--out", dest="output_dir", default=None, help="output directory")
    parser.add_argument("--instance-dir", default=None, help="ground-truth instance maps (<case>.nii.gz)")
    parser.add_argument("--lesion-metadata", default=None,
                        help="per-lesion CSV with case_id, lesion_id, hemisphere and lobe columns")
    parser.add_argument("--predictions", action="append", default=None, metavar="MODEL=DIR",
                        help="nnU-Net results folder; out-of-fold predictions in fold_*/validation")
    parser.add_argument("--flat-predictions", action="append", default=None, metavar="MODEL=DIR",
                        help="folder of <case>.nii.gz predictions")
    parser.add_argument("--union-members", default=",".join(DEFAULT_UNION_MEMBERS),
                        help="comma-separated models combined in the voxelwise union")
    parser.add_argument("--common-cohort-models", default=",".join(DEFAULT_COMMON_COHORT_MODELS),
                        help="comma-separated models whose cases define the common cohort")
    parser.add_argument("--self-test", action="store_true", help="run the synthetic self-test and exit")
    parser.add_argument("--check-only", action="store_true",
                        help="run the inventory, geometry and self-test stages and exit")
    parser.add_argument("--bootstrap", type=int, default=None, help="bootstrap iterations")
    parser.add_argument("--seed", type=int, default=None, help="random seed")
    parser.add_argument("--min-cluster-voxels", type=int, default=None,
                        help="discard merged predicted clusters smaller than this many voxels")
    parser.add_argument("--min-cluster-ml", type=float, default=None,
                        help="discard merged predicted clusters smaller than this volume in mL")
    return parser.parse_args(argv)


def build_config(arguments: argparse.Namespace) -> Config:
    config = Config()
    config.output_dir = arguments.output_dir or ""
    config.instance_dir = arguments.instance_dir or ""
    config.lesion_metadata_csv = arguments.lesion_metadata or ""
    config.prediction_roots = parse_model_dirs(arguments.predictions, "--predictions")
    config.flat_prediction_dirs = parse_model_dirs(arguments.flat_predictions, "--flat-predictions")
    config.union_members = tuple(m for m in arguments.union_members.split(",") if m)
    config.common_cohort_models = tuple(m for m in arguments.common_cohort_models.split(",") if m)
    if arguments.bootstrap is not None:
        config.bootstrap_iterations = arguments.bootstrap
    if arguments.seed is not None:
        config.random_seed = arguments.seed
    config.minimum_cluster_voxels = arguments.min_cluster_voxels
    config.minimum_cluster_ml = arguments.min_cluster_ml
    if config.minimum_cluster_voxels and config.minimum_cluster_ml:
        raise SystemExit("--min-cluster-voxels and --min-cluster-ml cannot be combined")
    return config


def main(argv: Optional[Sequence[str]] = None) -> int:
    arguments = parse_arguments(argv)
    config = build_config(arguments)
    reporter = Reporter()
    if arguments.self_test:
        try:
            stage_environment(reporter, config, "self-test only")
            stage_self_test(reporter, config)
        except SystemExit as error:
            return int(error.code or 0)
        reporter.write("")
        reporter.write("Self-test complete: %d check(s) failed." % len(reporter.failures))
        return 1 if reporter.failures else 0

    if not (config.instance_dir and config.output_dir and config.model_names()):
        raise SystemExit("--instance-dir, --out and at least one of --predictions or --flat-predictions are required")
    try:
        stage_environment(reporter, config, "validation only" if arguments.check_only else "full evaluation")
        predictions, instance_maps, _ = stage_inventory(reporter, config)
        union_eligible, mismatches = stage_geometry(reporter, config, predictions, instance_maps)
        stage_self_test(reporter, config)
        if arguments.check_only:
            reporter.write("")
            reporter.write("Validation complete: no metrics computed.")
            os.makedirs(config.output_dir, exist_ok=True)
            reporter.save(os.path.join(config.output_dir, "evaluation_log.txt"))
            return 1 if reporter.failures else 0

        results = stage_scoring(reporter, config, predictions, instance_maps, union_eligible, mismatches)
        summary = stage_aggregate(reporter, config, results)
        metadata = read_lesion_metadata(config.lesion_metadata_csv)
        stage_output(reporter, config, results, summary, mismatches, metadata)

        reporter.write("")
        reporter.write("Run complete: %d check(s) failed, %d warning(s)." % (len(reporter.failures), len(reporter.warnings)))
        for item in reporter.warnings:
            reporter.write("    WARN: " + item)
        reporter.save(os.path.join(config.output_dir, "evaluation_log.txt"))
        return 1 if reporter.failures else 0
    except SystemExit as error:
        os.makedirs(config.output_dir, exist_ok=True)
        reporter.save(os.path.join(config.output_dir, "evaluation_log.txt"))
        return int(error.code or 0)


if __name__ == "__main__":
    sys.exit(main())
