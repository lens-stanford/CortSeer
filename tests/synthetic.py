"""A small synthetic study with known answers, written as NIfTI files and per-case tables.

Six patients, three prediction configurations in nnU-Net fold layout, MELD Graph predictions, and
four controls whose T1 predictions lie on a coarser grid than the T2-FLAIR predictions. Expected
results under the 0.10 mL minimum cluster volume are listed in ``EXPECTED``.
"""

from __future__ import annotations

import os

import nibabel as nib
import numpy as np
import pandas as pd

SHAPE = (48, 48, 32)
FINE = (0.5, 0.5, 1.0)

# Patient-level detection under the 0.10 mL minimum (1 = detected), per configuration.
EXPECTED = {
    "FLAIR-only": {"P1": 1, "P2": 1, "P3": 0, "P4": 1, "P5": 1, "P6": 0},
    "T1-only": {"P1": 1, "P2": 0, "P3": 0, "P4": 1, "P5": 1},
    "T1+FLAIR": {"P1": 1, "P2": 1, "P3": 1, "P4": 0, "P5": 1},
    "Union": {"P1": 1, "P2": 1, "P3": 1, "P4": 1, "P5": 1},
}


def save(path: str, data: np.ndarray, spacing=(1.0, 1.0, 1.0)) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    image = nib.Nifti1Image(data.astype(np.uint8), np.diag(list(spacing) + [1.0]))
    image.header.set_zooms(spacing)
    nib.save(image, path)


def block(*slices) -> np.ndarray:
    mask = np.zeros(SHAPE, dtype=np.uint8)
    mask[slices] = 1
    return mask


LESION = (slice(10, 16), slice(10, 16), slice(10, 14))
FAR_LARGE = (slice(36, 42), slice(36, 42), slice(24, 28))
FAR_SMALL = (slice(40, 44), slice(40, 44), slice(28, 29))


def patient_masks():
    """Instance map and per-configuration predictions for each patient (1 mm isotropic).

    ``on_lesion`` is 108 voxels (0.108 mL, kept by a 0.10 mL minimum); ``small_on_lesion`` and
    ``far_small`` are 4 and 16 voxels (dropped); ``far_large`` is 144 voxels more than 20 mm from
    the lesion (a kept false positive).
    """
    lesion = block(*LESION)
    on_lesion = block(slice(10, 16), slice(10, 16), slice(10, 13))
    small_on_lesion = block(slice(12, 14), slice(12, 14), slice(12, 13))
    far_large = block(*FAR_LARGE)
    far_small = block(*FAR_SMALL)
    second = lesion.copy()
    second[30:34, 30:34, 4:8] = 2
    empty = np.zeros(SHAPE, dtype=np.uint8)
    cases = {
        "P1": (lesion, {"FLAIR-only": on_lesion, "T1-only": on_lesion, "T1+FLAIR": on_lesion}),
        "P2": (lesion, {"FLAIR-only": on_lesion | far_large, "T1-only": far_large, "T1+FLAIR": on_lesion}),
        "P3": (lesion, {"FLAIR-only": small_on_lesion, "T1-only": empty, "T1+FLAIR": on_lesion | far_small}),
        "P4": (second, {"FLAIR-only": on_lesion, "T1-only": on_lesion, "T1+FLAIR": empty}),
        "P5": (lesion, {"FLAIR-only": on_lesion, "T1-only": on_lesion, "T1+FLAIR": on_lesion}),
        "P6": (lesion, {"FLAIR-only": far_small}),
    }
    return cases


def write_study(root: str) -> dict:
    """Write the synthetic study under ``root`` and return the paths."""
    paths = {"instance_maps": os.path.join(root, "instance_maps"), "controls": {}, "predictions": {},
             "meld": {}}
    folders = {"FLAIR-only": "Dataset001_FLAIR", "T1-only": "Dataset002_T1", "T1+FLAIR": "Dataset003_T1FLAIR"}
    for model, folder in folders.items():
        paths["predictions"][model] = os.path.join(root, folder)
    for index, (case, (instance, predictions)) in enumerate(patient_masks().items()):
        save(os.path.join(paths["instance_maps"], case + ".nii.gz"), instance)
        for model, mask in predictions.items():
            fold = index % 2
            save(os.path.join(paths["predictions"][model], "fold_%d" % fold, "validation", case + ".nii.gz"), mask)
    for arm, hits in {"MELD_T1": {"P1", "P4"}, "MELD_T1FLAIR": {"P1", "P2", "P4", "P5"}}.items():
        paths["meld"][arm] = os.path.join(root, arm)
        for case in ["P1", "P2", "P3", "P4", "P5"]:
            mask = block(slice(12, 14), slice(12, 14), slice(12, 13)) if case in hits else block(*FAR_LARGE)
            save(os.path.join(paths["meld"][arm], case + ".nii.gz"), mask)

    control_folders = {"FLAIR-only": "controls_flair", "T1-only": "controls_t1", "T1+FLAIR": "controls_t1flair"}
    for model, folder in control_folders.items():
        paths["controls"][model] = os.path.join(root, folder)
    fine_shape = (96, 96, 32)
    for case in ["C1", "C2", "C3", "C4"]:
        flair = np.zeros(fine_shape, dtype=np.uint8)
        if case == "C2":
            flair[20:40, 20:40, 10:14] = 1
        if case == "C3":
            flair[20:24, 20:24, 10] = 1
        save(os.path.join(paths["controls"]["FLAIR-only"], case + ".nii.gz"), flair, FINE)
        t1 = np.zeros(SHAPE, dtype=np.uint8)
        if case == "C4":
            t1[30:36, 30:36, 20:24] = 1
        save(os.path.join(paths["controls"]["T1-only"], case + ".nii.gz"), t1)
        save(os.path.join(paths["controls"]["T1+FLAIR"], case + ".nii.gz"), np.zeros(fine_shape, np.uint8), FINE)

    patients = pd.DataFrame({
        "case": ["P1", "P2", "P3", "P4", "P5", "P6"],
        "dataset": ["A", "A", "B", "B", "B", "A"],
        "sex": ["F", "M", "F", "M", "F", "M"],
        "age_at_scan": ["16-20", "2", "1-5", "30", "40", "25"],
        "age_low": [16, 2, 1, 30, 40, 25], "age_high": [20, 2, 5, 30, 40, 25],
        "age_midpoint": [18, 2, 3, 30, 40, 25],
        "pediatric_definite": [1, 1, 1, 0, 0, 0], "pediatric_possible": [1, 1, 1, 0, 0, 0],
        "field_strength_t": [3.0, 3.0, 1.5, 3.0, 3.0, 3.0],
        "vendor": ["Siemens", "GE", "Philips", "Siemens", "GE", "Siemens"],
        "t1_3d_available": [1, 1, 1, 1, 1, 0],
        "n_lesions": [1, 1, 1, 2, 1, 1],
        "reference_standard": ["Histopathology", "Radiological only", "Histopathology",
                               "Radiological only", "Histopathology", "Radiological only"],
        "specimen_available": [1, 0, 1, 0, 1, 0], "histopathology_diagnostic": [1, 0, 1, 0, 0, 0]})
    lesions = pd.DataFrame({
        "case": ["P1", "P2", "P3", "P4", "P4", "P5", "P6"], "lesion_id": [1, 1, 1, 1, 2, 1, 1],
        "lesion_group": ["FCD", "FCD", "FCD", "FCD", "FCD", "Tumor", "FCD"],
        "hemisphere": ["L", "R", "L", "L", "R", "R", "L"],
        "lobe": ["frontal", "temporal", "parietal", "frontal", "occipital", "insula", "frontal"],
        "volume_ml": [0.144, 0.144, 0.144, 0.144, 0.064, 0.144, 0.144]})
    controls = pd.DataFrame({
        "case": ["C1", "C2", "C3", "C4"], "dataset": ["A", "A", "LEMON", "LEMON"],
        "control_type": ["Healthy volunteer"] * 4, "sex": ["F", "M", "F", "M"],
        "age_midpoint": [30, 40, 22.5, 27.5], "pediatric_definite": [0, 0, 0, 0],
        "pediatric_possible": [0, 0, 1, 0], "field_strength_t": [3.0] * 4,
        "vendor": ["Siemens"] * 4, "t1_3d_available": [1] * 4})
    meld_controls = pd.DataFrame({
        "case": ["C1", "C1", "C2", "C2", "C3"], "dataset": ["A", "A", "A", "A", "LEMON"],
        "arm": ["T1", "T1+T2-FLAIR", "T1", "T1+T2-FLAIR", "T1"], "meld_fp": [1, 1, 0, 1, 0]})
    for name, frame in [("patients", patients), ("lesions", lesions), ("control_table", controls),
                        ("meld_controls", meld_controls)]:
        paths[name] = os.path.join(root, name + ".csv")
        frame.to_csv(paths[name], index=False)
    return paths
