"""The analysis steps run on the released open-dataset per-case results and tables."""

import contextlib
import io
import os
import tempfile
import unittest

import pandas as pd

from cortseer import age_groups, characteristics, controls_comparison, fcd_comparison, tables

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RESULTS = os.path.join(ROOT, "results")


def run(module, argv):
    with contextlib.redirect_stdout(io.StringIO()):
        return module.main(argv)


class ReleasedResults(unittest.TestCase):

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.out = self.directory.name

    def tearDown(self):
        self.directory.cleanup()

    def test_tables_on_open_datasets(self):
        self.assertEqual(run(tables, ["--label", "open", "--results", os.path.join(RESULTS, "internal", "per_case_open_datasets"),
                                      "--lesions", os.path.join(DATA, "lesions.csv"), "--out", self.out]), 0)
        main = pd.read_csv(os.path.join(self.out, "open_main_table.csv"), index_col=0)
        self.assertEqual(int(main.loc["n", "T2-FLAIR full"]), 252)

    def test_fcd_comparison_on_open_datasets(self):
        self.assertEqual(run(fcd_comparison, ["--label", "open",
                                              "--cortseer", os.path.join(RESULTS, "internal", "per_case_open_datasets"),
                                              "--meld", os.path.join(RESULTS, "comparison", "per_case_open_datasets"),
                                              "--patients", os.path.join(DATA, "patients.csv"),
                                              "--lesions", os.path.join(DATA, "lesions.csv"), "--out", self.out]), 0)

    def test_age_groups_on_open_datasets(self):
        cortseer = os.path.join(RESULTS, "internal", "per_case_open_datasets")
        meld = os.path.join(RESULTS, "comparison", "per_case_open_datasets")
        patients = os.path.join(DATA, "patients.csv")
        run(fcd_comparison, ["--label", "open", "--cortseer", cortseer, "--meld", meld, "--patients", patients,
                             "--lesions", os.path.join(DATA, "lesions.csv"), "--out", self.out])
        self.assertEqual(run(age_groups, ["--label", "open", "--cortseer", cortseer, "--meld", meld,
                                          "--patients", patients,
                                          "--fcd-cases", os.path.join(self.out, "open_fcd_cases.csv"), "--out", self.out]), 0)
        detection = pd.read_csv(os.path.join(self.out, "open_age_groups_detection.csv"), index_col="group")
        self.assertEqual(detection.patients["Possibly pediatric"] + detection.patients["Adult"], 252)

    def test_published_age_groups(self):
        folder = os.path.join(RESULTS, "age_groups")
        columns = ["patients", "T2-FLAIR", "T1", "T1+T2-FLAIR", "Union"]
        expected = {
            "internal": [[71, "64/71 (90.1)", "62/71 (87.3)", "63/71 (88.7)", "67/71 (94.4)"],
                         [96, "84/96 (87.5)", "84/96 (87.5)", "84/96 (87.5)", "91/96 (94.8)"],
                         [204, "187/204 (91.7)", "143/191 (74.9)", "167/191 (87.4)", "180/191 (94.2)"]],
            "external": [[28, "20/28 (71.4)", "15/25 (60.0)", "20/25 (80.0)", "21/25 (84.0)"],
                         [48, "36/48 (75.0)", "29/45 (64.4)", "33/45 (73.3)", "36/45 (80.0)"]],
        }
        fcd_columns = ["patients", "CortSeer T2-FLAIR (CortSeer only)", "CortSeer T1", "MELD Graph T1", "P, T1",
                       "CortSeer T1+T2-FLAIR", "MELD Graph T1+T2-FLAIR", "P, T1+T2-FLAIR"]
        expected_fcd = {
            "internal": [[33, 26, 26, 22, "P = .22", 25, 21, "P = .39"],
                         [53, 42, 43, 36, "P = .09", 42, 34, "P = .10"],
                         [73, 66, 56, 46, "P = .04", 63, 48, "P = .003"]],
            "external": [[11, 7, 6, 5, "P > .99", 7, 5, "P = .50"],
                         [21, 17, 15, 13, "P = .63", 18, 13, "P = .06"]],
        }
        groups = {"internal": ["Definitely pediatric", "Possibly pediatric", "Adult"],
                  "external": ["Pediatric", "Adult"]}
        young = []
        for label in ("internal", "external"):
            detection = pd.read_csv(os.path.join(folder, "%s_age_groups_detection.csv" % label), index_col="group")
            fcd = pd.read_csv(os.path.join(folder, "%s_age_groups_fcd.csv" % label), index_col="group")
            self.assertEqual(list(detection.index), groups[label])
            self.assertEqual(detection[columns].values.tolist(), expected[label])
            self.assertEqual(list(fcd.index), groups[label])
            self.assertEqual(fcd[fcd_columns].values.tolist(), expected_fcd[label])
            young.append(pd.read_csv(os.path.join(folder, "%s_under_4_years.csv" % label)).iloc[0])
        young = pd.DataFrame(young)
        self.assertEqual(young.patients.tolist(), [2, 9])
        self.assertEqual((young["T2-FLAIR detected"].sum(), young["T2-FLAIR assessed"].sum()), (9, 11))
        self.assertEqual((young["Union detected"].sum(), young["Union assessed"].sum()), (10, 10))

    def test_controls_comparison_on_open_datasets(self):
        self.assertEqual(run(controls_comparison, ["--cortseer", os.path.join(RESULTS, "controls", "per_control_open_datasets"),
                                                   "--meld", os.path.join(DATA, "meld_controls.csv"),
                                                   "--controls", os.path.join(DATA, "controls.csv"), "--out", self.out]), 0)
        released = pd.read_csv(os.path.join(DATA, "control_results.csv"))
        rerun = pd.read_csv(os.path.join(self.out, "per_control_outcomes.csv"))
        pd.testing.assert_frame_equal(rerun, released)

    def test_published_specificity_by_source(self):
        table = pd.read_csv(os.path.join(RESULTS, "controls", "controls_specificity_by_source.csv"))
        rows = table.set_index(["method", "source"])
        self.assertEqual(rows.loc[("CortSeer T2-FLAIR", "All controls"), ["n", "specific"]].tolist(), [289, 258])
        for method in ["CortSeer T2-FLAIR", "CortSeer T1", "CortSeer T1+T2-FLAIR", "CortSeer union"]:
            sources = table[(table.method == method) & (table.source != "All controls")]
            self.assertEqual(sources.n.sum(), 289)
        expected = {("MELD Graph, T1", "Bonn"): "71.8% (61/85) [61.4, 80.2]",
                    ("MELD Graph, T1", "Institutional"): "36.8% (7/19) [19.1, 59.0]",
                    ("MELD Graph, T1", "Comparison set"): "59.9% (103/172) [52.4, 66.9]",
                    ("MELD Graph, T1", "LEMON"): "54.2% (32/59) [41.7, 66.3]",
                    ("MELD Graph, T1+T2-FLAIR", "IDEAS"): "36.8% (25/68) [26.3, 48.6]",
                    ("MELD Graph, T1+T2-FLAIR", "Comparison set"): "42.4% (73/172) [35.3, 49.9]",
                    ("MELD Graph, T1+T2-FLAIR", "LEMON"): "39.1% (18/46) [26.4, 53.5]"}
        for key, text in expected.items():
            self.assertEqual(rows.loc[key, "text"], text)

    def test_characteristics_on_open_datasets(self):
        path = os.path.join(self.out, "table1.csv")
        self.assertEqual(run(characteristics, ["--patients", os.path.join(DATA, "patients.csv"),
                                               "--lesions", os.path.join(DATA, "lesions.csv"),
                                               "--controls", os.path.join(DATA, "controls.csv"), "--out", path]), 0)
        self.assertEqual(pd.read_csv(path, index_col=0).loc["Participants", "Patients"], "252")


if __name__ == "__main__":
    unittest.main()
