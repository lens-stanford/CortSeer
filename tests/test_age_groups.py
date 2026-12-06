"""Age-group rules of cortseer.age_groups on small synthetic tables."""

import contextlib
import io
import os
import tempfile
import unittest

import pandas as pd

from cortseer import age_groups

PATIENTS = pd.DataFrame({
    "case": ["p1", "p2", "p3", "p4", "p5", "p6"],
    "age_at_scan": ["16-20", "21-25", "26-30", "0-3", "3", "1-5"],
    "age_low": [16, 21, 26, 0, None, 1], "age_high": [20, 25, 30, 3, None, 5],
    "pediatric_definite": [1, 0, 0, 1, 1, 1], "pediatric_possible": [1, 1, 0, 1, 1, 1],
})


def per_case(detected, cases=None):
    cases = cases or list(PATIENTS.case)
    return pd.DataFrame({"detected_overlap": detected}, index=pd.Index(cases, name="case"))


class AgeGroups(unittest.TestCase):

    def test_bins_spanning_21_years_are_possibly_pediatric_only(self):
        groups = age_groups.age_groups(PATIENTS)
        self.assertEqual(list(groups), ["Definitely pediatric", "Possibly pediatric", "Adult"])
        self.assertIn("p1", groups["Definitely pediatric"])
        self.assertNotIn("p2", groups["Definitely pediatric"])
        self.assertIn("p2", groups["Possibly pediatric"])
        self.assertEqual(groups["Adult"], ["p3"])

    def test_definitely_pediatric_is_a_subset_of_possibly_pediatric(self):
        groups = age_groups.age_groups(PATIENTS)
        self.assertTrue(set(groups["Definitely pediatric"]) <= set(groups["Possibly pediatric"]))
        broken = PATIENTS.assign(pediatric_possible=[0, 1, 0, 1, 1, 1])
        with self.assertRaises(ValueError):
            age_groups.age_groups(broken)

    def test_exact_ages_give_two_groups(self):
        exact = PATIENTS.assign(pediatric_possible=PATIENTS.pediatric_definite)
        self.assertEqual(list(age_groups.age_groups(exact)), ["Pediatric", "Adult"])

    def test_under_four_uses_bin_upper_bound_then_exact_age(self):
        results = {m: per_case([1, 1, 1, 1, 0, 1]) for m in age_groups.CORTSEER}
        young = age_groups.under_age_table(results, PATIENTS, 4).iloc[0]
        self.assertEqual(young.patients, 2)
        self.assertEqual(young["T2-FLAIR"], "1/2 (50.0)")

    def test_configurations_with_t1_exclude_patients_without_t1(self):
        without_t1 = ["p1", "p2", "p3", "p4", "p6"]
        results = {"FLAIR-only": per_case([1, 1, 0, 1, 1, 1])}
        results.update({m: per_case([1, 0, 0, 1, 1], without_t1) for m in ("T1-only", "T1_FLAIR", "Union")})
        table = age_groups.detection_table(results, age_groups.age_groups(PATIENTS)).set_index("group")
        self.assertEqual(table.at["Definitely pediatric", "T2-FLAIR"], "4/4 (100.0)")
        self.assertEqual(table.at["Definitely pediatric", "T1"], "3/3 (100.0)")
        young = age_groups.under_age_table(results, PATIENTS, 4).iloc[0]
        self.assertEqual((young["T2-FLAIR assessed"], young["Union assessed"]), (2, 1))

    def test_t2flair_must_cover_every_patient(self):
        results = {m: per_case([1, 1, 1, 1, 1], ["p1", "p2", "p3", "p4", "p6"]) for m in age_groups.CORTSEER}
        with self.assertRaises(ValueError):
            age_groups.detection_table(results, age_groups.age_groups(PATIENTS))

    def test_fcd_comparison_uses_same_input_and_exact_mcnemar(self):
        results = {"FLAIR-only": per_case([1, 1, 1, 1, 1, 1]), "T1-only": per_case([1, 1, 1, 1, 1, 1]),
                   "T1_FLAIR": per_case([1, 0, 1, 1, 1, 1]), "MELD_T1": per_case([0, 0, 1, 0, 0, 0]),
                   "MELD_T1FLAIR": per_case([1, 0, 1, 1, 1, 1])}
        table = age_groups.fcd_table(results, age_groups.age_groups(PATIENTS),
                                     ["p1", "p3", "p4", "p5", "p6"]).set_index("group")
        row = table.loc["Definitely pediatric"]
        self.assertEqual(row.patients, 4)
        self.assertEqual((row["CortSeer T1"], row["MELD Graph T1"], row["P, T1"]), (4, 0, "P = .13"))
        self.assertEqual((row["CortSeer T1+T2-FLAIR"], row["P, T1+T2-FLAIR"]), (4, "P > .99"))
        self.assertEqual(table.at["Adult", "patients"], 1)

    def test_command_line(self):
        results = {m: per_case([1, 1, 0, 1, 1, 1]) for m in list(age_groups.CORTSEER) + age_groups.MELD}
        with tempfile.TemporaryDirectory() as folder:
            for model, table in results.items():
                table.to_csv(os.path.join(folder, "per_case_%s.csv" % model))
            PATIENTS.to_csv(os.path.join(folder, "patients.csv"), index=False)
            pd.DataFrame({"case": ["p1", "p3"]}).to_csv(os.path.join(folder, "fcd.csv"), index=False)
            with contextlib.redirect_stdout(io.StringIO()):
                status = age_groups.main(["--label", "toy", "--cortseer", folder, "--meld", folder,
                                          "--patients", os.path.join(folder, "patients.csv"),
                                          "--fcd-cases", os.path.join(folder, "fcd.csv"), "--out", folder])
            self.assertEqual(status, 0)
            for name in ("toy_age_groups_detection.csv", "toy_age_groups_fcd.csv", "toy_under_4_years.csv"):
                self.assertTrue(os.path.exists(os.path.join(folder, name)))


if __name__ == "__main__":
    unittest.main()
