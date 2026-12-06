"""False-positive clusters in lesion-free controls, by control source and cluster volume.

Every cluster that remains in a control after merging and the minimum cluster volume is a false
positive. From the per-control files of ``cortseer.controls`` this module counts, for the T2-FLAIR,
T1 and T1+T2-FLAIR configurations in all controls and in each source (``--control-table``): controls
with at least one cluster, clusters, clusters per control, the median and interquartile range of
cluster volume and the number of clusters in four volume bins (0.10 to < 0.25, 0.25 to < 0.50,
0.50 to < 1.0 and >= 1.0 mL).

With ``--predictions MODEL=DIR`` and ``--images DIR`` the side of each cluster is estimated from the
image. The clusters are recomputed from the predictions as in ``cortseer.controls`` (their volumes
must equal the per-cluster files), and the centroid of each cluster is compared with the midline of
the head at that level: the head is the voxels above 10% of the 99.5th intensity percentile, and the
midline is the median, over rows within 15 mm in the anterior-posterior and superior-inferior
directions, of the midpoint between the leftmost and rightmost head voxel, in the closest canonical
(RAS) orientation. A centroid within 3 mm of the midline is called midline. The image is the input
acquisition on the grid of the prediction (``<case>_0000.nii.gz`` T2-FLAIR, then
``<case>_0001.nii.gz`` T1, nnU-Net naming); without one, the side is not assessable. The estimate
assumes a roughly symmetric head and includes the scalp. The cluster sides are written to
``control_cluster_hemisphere.csv`` (one row per cluster, with case identifiers) and can be reused
with ``--hemisphere``. Anatomic position and appearance of the clusters are not assigned.

File written to ``--out``: ``false_positives_controls.csv``.

Usage
-----
    python -m cortseer.false_positives --controls CONTROLS_RESULTS --control-table data/controls.csv --out OUT \\
        [--predictions FLAIR-only=DIR --predictions T1-only=DIR --predictions T1+FLAIR=DIR --images IMAGES]
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace
from typing import Dict, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
import pandas as pd

from cortseer.detection import Config, geometry_matches, label_merged_clusters, parse_model_dirs, read_volume

MODELS = {"FLAIR-only": "T2-FLAIR", "T1-only": "T1", "T1_FLAIR": "T1+T2-FLAIR"}
MODEL_KEYS = {"FLAIR-only": "FLAIR-only", "T1-only": "T1-only", "T1+FLAIR": "T1_FLAIR", "T1_FLAIR": "T1_FLAIR"}
SOURCE_ORDER = ["Bonn", "IDEAS", "LEMON", "Institutional"]
VOLUME_EDGES = [0, 0.25, 0.50, 1.00, np.inf]
VOLUME_LABELS = ["0.10 to <0.25 mL", "0.25 to <0.50 mL", "0.50 to <1.0 mL", "≥1.0 mL"]
MIDLINE_MM = 3.0
HALF_WINDOW_MM = 15.0
NOT_ASSESSABLE = "Undetermined"


class Midline:
    """Midline of the head in one image (see the module docstring)."""

    def __init__(self, image: nib.Nifti1Image):
        canonical = nib.as_closest_canonical(image)
        data = np.asanyarray(canonical.dataobj).astype(np.float32)
        threshold = 0.10 * np.percentile(data[data > 0], 99.5) if (data > 0).any() else 0
        self.head = data > threshold
        self.inverse = np.linalg.inv(canonical.affine)
        self.zooms = np.array(canonical.header.get_zooms()[:3], float)

    def side(self, world: Sequence[float]) -> Tuple[str, float]:
        i, j, k = (self.inverse @ np.r_[np.asarray(world, float), 1.0])[:3]
        nj = max(1, int(round(HALF_WINDOW_MM / self.zooms[1])))
        nk = max(1, int(round(HALF_WINDOW_MM / self.zooms[2])))
        middles = []
        for jj in range(max(0, int(round(j)) - nj), min(self.head.shape[1], int(round(j)) + nj + 1)):
            for kk in range(max(0, int(round(k)) - nk), min(self.head.shape[2], int(round(k)) + nk + 1)):
                row = np.where(self.head[:, jj, kk])[0]
                if len(row) > 10:
                    middles.append(0.5 * (row[0] + row[-1]))
        if not middles:
            return NOT_ASSESSABLE, float("nan")
        offset = (i - float(np.median(middles))) * self.zooms[0]
        if offset > MIDLINE_MM:
            return "Right", offset
        if offset < -MIDLINE_MM:
            return "Left", offset
        return "Midline", offset


def cluster_centroids(mask: np.ndarray, spacing, affine: np.ndarray, config: Config):
    """Volume (mL) and world centroid of each merged cluster kept by the minimum size."""
    labels, count = label_merged_clusters(mask, spacing, config)
    voxel_ml = float(np.prod(spacing)) / 1000.0
    out = []
    for label in range(1, count + 1):
        voxels = np.array(np.where(labels == label)).T
        centre = voxels.mean(axis=0)
        out.append((len(voxels) * voxel_ml, (affine @ np.r_[centre, 1.0])[:3]))
    return out


def image_on_grid(images: str, case: str, volume) -> Optional[nib.Nifti1Image]:
    for channel in ("0000", "0001"):
        path = os.path.join(images, "%s_%s.nii.gz" % (case, channel))
        if os.path.exists(path) and geometry_matches(read_volume(path), volume, 1e-3):
            return nib.load(path)
    return None


def cluster_sides(predictions: Dict[str, str], images: str, cases: Dict[str, Sequence[str]],
                  minimum_ml: float) -> pd.DataFrame:
    """Recompute the clusters of the given controls and estimate the side of each."""
    config = replace(Config(), minimum_cluster_ml=minimum_ml)
    rows = []
    for model, folder in predictions.items():
        for case in cases[model]:
            volume = read_volume(os.path.join(folder, case + ".nii.gz"))
            clusters = cluster_centroids(np.asarray(volume.data) != 0, volume.spacing, volume.affine, config)
            image = image_on_grid(images, case, volume) if images else None
            midline = Midline(image) if image is not None else None
            for index, (ml, world) in enumerate(sorted(clusters, key=lambda c: -c[0]), start=1):
                side, offset = midline.side(world) if midline else (NOT_ASSESSABLE, float("nan"))
                rows.append({"case": case, "model": model, "cluster": index, "volume_ml": round(ml, 6),
                             "x_mm": world[0], "y_mm": world[1], "z_mm": world[2], "hemisphere": side,
                             "midline_offset_mm": offset})
    return pd.DataFrame(rows, columns=["case", "model", "cluster", "volume_ml", "x_mm", "y_mm", "z_mm",
                                       "hemisphere", "midline_offset_mm"])


def burden(clusters: pd.DataFrame, group: str, controls: int, sides: Optional[pd.Series]) -> dict:
    volumes = clusters.volume_ml.to_numpy()
    k = clusters.case.nunique()
    row = {"Group": group, "Participants": controls,
           "Participants with ≥1 false-positive cluster": "%d (%.1f)" % (k, 100 * k / controls),
           "False-positive clusters": len(clusters),
           "Clusters per participant, mean": "%.2f" % (len(clusters) / controls),
           "Cluster volume, median (IQR), mL": ("%.2f (%.2f–%.2f)" % (np.median(volumes), np.quantile(volumes, .25),
                                                                      np.quantile(volumes, .75))
                                                if len(volumes) else "NA")}
    bins = pd.Series(pd.cut(volumes, VOLUME_EDGES, right=False, labels=VOLUME_LABELS)).value_counts()
    for label in VOLUME_LABELS:
        row[label] = int(bins.get(label, 0))
    if sides is not None:
        counts = sides.fillna(NOT_ASSESSABLE).value_counts()
        text = "%d/%d/%d" % (counts.get("Left", 0), counts.get("Right", 0), counts.get("Midline", 0))
        if counts.get(NOT_ASSESSABLE, 0):
            text += " (%d not assessable)" % counts[NOT_ASSESSABLE]
        row["Left/right/midline"] = text
    return row


def burden_table(folder: str, sources: pd.Series, sides: Optional[pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for model, label in MODELS.items():
        controls = pd.read_csv(os.path.join(folder, "per_control_%s.csv" % model))
        clusters = pd.read_csv(os.path.join(folder, "per_control_cluster_%s.csv" % model))
        unknown = sorted(set(controls.case) - set(sources.index))
        if unknown:
            raise ValueError("controls missing from the control table: %s" % unknown[:3])
        if len(clusters) != int(controls.n_clusters.sum()):
            raise ValueError("%s: per-cluster and per-control files disagree" % model)
        side = None
        if sides is not None:
            own = sides[sides.model == model].set_index(["case", "cluster"])
            keys = list(zip(clusters.case, clusters.cluster))
            if len(own) != len(clusters) or not own.index.isin(keys).all():
                raise ValueError("%s: recomputed clusters differ from the per-cluster file" % model)
            if not np.allclose(own.loc[keys].volume_ml.to_numpy(), clusters.volume_ml.to_numpy(), atol=1e-5):
                raise ValueError("%s: recomputed cluster volumes differ from the per-cluster file" % model)
            side = pd.Series(own.loc[keys].hemisphere.to_numpy(), index=clusters.index)
        source = clusters.case.map(sources)
        rows.append({"Configuration": label, **burden(clusters, "All controls", len(controls), side)})
        control_source = controls.case.map(sources)
        names = [s for s in SOURCE_ORDER if s in set(control_source)] + sorted(set(control_source) - set(SOURCE_ORDER))
        for name in names:
            part = clusters[source == name]
            rows.append({"Configuration": label,
                         **burden(part, name, int((control_source == name).sum()),
                                  None if side is None else side[source == name])})
    return pd.DataFrame(rows)


def parse_arguments(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m cortseer.false_positives", description=__doc__.splitlines()[0])
    parser.add_argument("--controls", required=True, help="output folder of cortseer.controls")
    parser.add_argument("--control-table", required=True, help="per-control table with case and dataset (source)")
    parser.add_argument("--predictions", action="append", default=None,
                        help="MODEL=DIR with <case>.nii.gz control predictions (FLAIR-only, T1-only, T1+FLAIR)")
    parser.add_argument("--images", default=None, help="folder with <case>_0000.nii.gz and <case>_0001.nii.gz")
    parser.add_argument("--hemisphere", default=None, help="control_cluster_hemisphere.csv of an earlier run")
    parser.add_argument("--min-cluster-ml", type=float, default=0.10)
    parser.add_argument("--out", required=True)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    arguments = parse_arguments(argv)
    sources = pd.read_csv(arguments.control_table).set_index("case").dataset
    os.makedirs(arguments.out, exist_ok=True)
    sides = None
    if arguments.hemisphere:
        sides = pd.read_csv(arguments.hemisphere)
    elif arguments.predictions:
        predictions = {MODEL_KEYS[k]: v for k, v in parse_model_dirs(arguments.predictions, "--predictions").items()}
        if set(predictions) != set(MODELS):
            raise ValueError("--predictions needs FLAIR-only, T1-only and T1+FLAIR")
        with_clusters = {}
        for model in MODELS:
            table = pd.read_csv(os.path.join(arguments.controls, "per_control_%s.csv" % model))
            with_clusters[model] = table.case[table.n_clusters > 0].tolist()
        sides = cluster_sides(predictions, arguments.images, with_clusters, arguments.min_cluster_ml)
        sides.to_csv(os.path.join(arguments.out, "control_cluster_hemisphere.csv"), index=False)
    table = burden_table(arguments.controls, sources, sides)
    table.to_csv(os.path.join(arguments.out, "false_positives_controls.csv"), index=False)
    print(table.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
