"""Consistency and scope of the released per-case tables in data/."""

import os
import unittest

import pandas as pd

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
PATIENT_DATASETS = {"Bonn", "IDEAS", "MR-RATE", "UCSF-PDGM"}
CONTROL_DATASETS = {"Bonn", "IDEAS", "LEMON"}


def table(name):
    return pd.read_csv(os.path.join(DATA, name + ".csv"))


class ReleasedData(unittest.TestCase):

    def test_only_open_datasets(self):
        self.assertEqual(set(table("patients").dataset), PATIENT_DATASETS)
        self.assertEqual(set(table("lesions").dataset), PATIENT_DATASETS)
        self.assertEqual(set(table("controls").dataset), CONTROL_DATASETS)
        self.assertEqual(set(table("meld_controls").dataset), CONTROL_DATASETS)

    def test_patients_and_lesions_agree(self):
        patients = table("patients").set_index("case")
        lesions = table("lesions")
        self.assertTrue(patients.index.is_unique)
        self.assertEqual(lesions.groupby("case").size().reindex(patients.index).tolist(), patients.n_lesions.tolist())
        self.assertFalse(lesions.duplicated(["case", "lesion_id"]).any())
        self.assertTrue((lesions.volume_ml > 0).all())
        fcd = lesions.groupby("case").lesion_group.apply(lambda g: int((g == "FCD").all()))
        self.assertEqual(fcd.reindex(patients.index).tolist(), patients.all_lesions_fcd.tolist())
        self.assertTrue(patients.cv_fold_t2flair.between(0, 4).all())
        self.assertEqual(patients.cv_fold_t1.notna().tolist(), (patients.t1_3d_available == 1).tolist())

    def test_counts(self):
        self.assertEqual(len(table("patients")), 252)
        self.assertEqual(len(table("lesions")), 268)
        self.assertEqual(len(table("controls")), 270)

    def test_meld_controls_are_known_controls(self):
        controls = set(table("controls").case)
        meld = table("meld_controls")
        self.assertTrue(set(meld.case) <= controls)
        self.assertFalse(meld.duplicated(["case", "arm"]).any())
        self.assertTrue(set(meld.meld_fp) <= {0, 1})
        self.assertTrue(set(meld.arm) <= {"T1", "T1+T2-FLAIR"})

    def test_control_results_cover_released_controls(self):
        results = table("control_results")
        controls = table("controls")
        self.assertEqual(results.case.tolist(), sorted(controls.case))
        self.assertEqual(results.set_index("case").dataset.to_dict(), controls.set_index("case").dataset.to_dict())
        head = results[results.meld_analysis == "head to head"]
        self.assertEqual(len(head), 153)
        self.assertTrue(head.meld_t1_specific.notna().all() and head.meld_t1t2flair_specific.notna().all())
        self.assertEqual(set(results[results.meld_analysis == "reported apart"].dataset), {"LEMON"})

    def test_histopathology_columns(self):
        patients = table("patients")
        self.assertTrue((patients.histopathology_diagnostic <= patients.specimen_available).all())
        self.assertEqual(patients.specimen_available.tolist(),
                         (patients.reference_standard == "Histopathology").astype(int).tolist())

    def test_participant_list(self):
        participants = table("participants")
        patients, controls = table("patients"), table("controls")
        self.assertTrue(participants.case.is_unique)
        self.assertFalse(participants.source_id.isna().any())
        self.assertEqual(sorted(participants[participants.role == "patient"].case), sorted(patients.case))
        self.assertEqual(sorted(participants[participants.role == "control"].case), sorted(controls.case))
        merged = pd.concat([patients[["case", "dataset"]], controls[["case", "dataset"]]]).set_index("case").dataset
        self.assertEqual(participants.set_index("case").dataset.to_dict(), merged.to_dict())
        self.assertFalse(participants.duplicated(["dataset", "source_id"]).any())


if __name__ == "__main__":
    unittest.main()
