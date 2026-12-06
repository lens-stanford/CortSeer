"""Self-tests of the modules added in version 1.1.0, and their released outputs against the article."""

import contextlib
import io
import os
import unittest

import pandas as pd

from cortseer import diagnosis, dice, meld_secondary, missed_volume

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def quiet(function, *args):
    with contextlib.redirect_stdout(io.StringIO()) as output:
        code = function(*args)
    return code, output.getvalue()


class AddedSelfTests(unittest.TestCase):

    def test_self_tests(self):
        for module, argv in [(meld_secondary, ["--self-test"]), (diagnosis, ["self-test"]), (dice, ["--self-test"]),
                             (missed_volume, ["--self-test"])]:
            code, output = quiet(module.main, argv)
            self.assertEqual(code, 0, output)
            self.assertIn("0 check(s) failed", output)


class AddedReleasedResults(unittest.TestCase):

    def test_table4_lesion_ppv_dice(self):
        internal = pd.read_csv(os.path.join(RESULTS, "comparison", "internal_meld_lesion_ppv_dice.csv"), dtype=str, keep_default_na=False).set_index("comparison")
        external = pd.read_csv(os.path.join(RESULTS, "comparison", "external_meld_lesion_ppv_dice.csv"), dtype=str, keep_default_na=False).set_index("comparison")
        row = internal.loc["CortSeer T2-FLAIR vs MELD Graph T1+T2-FLAIR"]
        self.assertEqual(row.lesion_sensitivity_a, "85.0 (108/127) [78.7, 90.6]")
        self.assertEqual(row.lesion_sensitivity_b, "64.6 (82/127) [55.9, 72.9]")
        self.assertEqual(row.ppv_a, "81.3 (109/134) [75.7, 87.2]")
        self.assertEqual(internal.loc["CortSeer T1 vs MELD Graph T1"].lesion_p_text, ".005")
        self.assertEqual(internal.loc["CortSeer T1 vs MELD Graph T1"].ppv_p_text, ".66")
        self.assertEqual(external.loc["CortSeer T1+T2-FLAIR vs MELD Graph T1+T2-FLAIR"].lesion_p_text, ".02")
        self.assertEqual(external.loc["CortSeer T1 vs MELD Graph T1"].dice_p_text, ".004")

    def test_table_s9(self):
        internal = pd.read_csv(os.path.join(RESULTS, "diagnosis", "internal_diagnosis_sensitivity.csv"), dtype=str, keep_default_na=False).set_index("diagnosis")
        external = pd.read_csv(os.path.join(RESULTS, "diagnosis", "external_diagnosis_sensitivity.csv"), dtype=str, keep_default_na=False).set_index("diagnosis")
        self.assertEqual(internal.loc["FCD", "CortSeer T2-FLAIR"], "85.1 (114/134) [79.1, 91.0]")
        self.assertEqual(internal.loc["Encephalocele", "CortSeer T2-FLAIR"], "50.0 (5/10) [20.0, 80.0]")
        self.assertEqual(internal.loc["All lesions", "CortSeer T2-FLAIR"], "87.7 (284/324) [83.9, 91.2]")
        self.assertEqual(internal.loc["Tumor", "MELD Graph T1"], "N/A")
        self.assertEqual(external.loc["FCD", "MELD Graph T1+T2-FLAIR"], "56.2 (18/32) [40.6, 71.9]")
        self.assertEqual(external.loc["All lesions", "CortSeer union"], "79.5 (58/73) [69.4, 88.7]")

    def test_dice_and_missed_volume(self):
        tests = pd.read_csv(os.path.join(RESULTS, "dice", "dice_paired_tests.csv"), dtype=str, keep_default_na=False)
        internal = tests[tests.cohort == "internal"].set_index("comparison").p_holm_text
        self.assertEqual(internal["T2-FLAIR vs T1+T2-FLAIR"], ".13")
        self.assertEqual(internal["T2-FLAIR vs T1"], "<.001")
        volume = pd.read_csv(os.path.join(RESULTS, "missed_volume", "internal_missed_volume.csv"), dtype=str, keep_default_na=False).set_index("model")
        self.assertEqual(volume.loc["FLAIR-only", "missed_volume"], "1.69 mL (IQR, 0.92–2.90)")
        self.assertEqual(volume.loc["FLAIR-only", "detected_volume"], "4.08 mL (IQR, 2.18–8.10)")


if __name__ == "__main__":
    unittest.main()
