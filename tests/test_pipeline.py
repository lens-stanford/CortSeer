"""End-to-end run of every analysis step on the synthetic study, checked against known answers."""

import contextlib
import io
import os
import tempfile
import unittest

import pandas as pd

from cortseer import (characteristics, compare, controls, controls_comparison, detection, fcd_comparison,
                      figure, sweep, tables)
from tests.synthetic import EXPECTED, write_study


def run(module, argv):
    with contextlib.redirect_stdout(io.StringIO()):
        return module.main(argv)


class SyntheticStudy(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        root = cls.directory.name
        cls.paths = paths = write_study(os.path.join(root, "study"))
        cls.out = out = {name: os.path.join(root, name) for name in
                         ["primary", "unfiltered", "meld", "controls", "controls_unfiltered", "tables",
                          "comparison", "sweep"]}
        predictions = []
        for model in ["FLAIR-only", "T1-only", "T1+FLAIR"]:
            predictions += ["--predictions", "%s=%s" % (model, paths["predictions"][model])]
        common = ["--instance-dir", paths["instance_maps"], "--lesion-metadata", paths["lesions"], "--bootstrap", "200"]
        assert run(detection, common + predictions + ["--min-cluster-ml", "0.10", "--out", out["primary"]]) == 0
        assert run(detection, common + predictions + ["--out", out["unfiltered"]]) == 0
        assert run(detection, common + ["--flat-predictions", "MELD_T1=%s" % paths["meld"]["MELD_T1"],
                                        "--flat-predictions", "MELD_T1FLAIR=%s" % paths["meld"]["MELD_T1FLAIR"],
                                        "--out", out["meld"]]) == 0
        control_args = []
        for model in ["FLAIR-only", "T1-only", "T1+FLAIR"]:
            control_args += ["--controls", "%s=%s" % (model, paths["controls"][model])]
        assert run(controls, control_args + ["--min-cluster-ml", "0.10", "--out", out["controls"]]) == 0
        assert run(controls, control_args + ["--out", out["controls_unfiltered"]]) == 0

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def per_case(self, model, folder="primary"):
        return compare.load_per_case(os.path.join(self.out[folder], "per_case_%s.csv" % detection.model_slug(model)))

    def test_patient_detection_matches_expected(self):
        for model, expected in EXPECTED.items():
            observed = self.per_case(model).detected_overlap.to_dict()
            self.assertEqual(observed, expected, model)

    def test_summary_counts(self):
        summary = pd.read_csv(os.path.join(self.out["primary"], "summary.csv")).set_index("model")
        flair = summary.loc["FLAIR-only"]
        self.assertEqual((flair.cases, flair.lesions, flair.patients_detected, flair.lesions_detected), (6, 7, 4, 4))
        self.assertEqual((flair.predicted_clusters, flair.true_positive_clusters), (5, 4))
        self.assertEqual(summary.loc["Union", "cases"], 5)
        self.assertTrue(flair.sensitivity_patient_ci_low <= flair.sensitivity_patient <= flair.sensitivity_patient_ci_high)

    def test_size_filter_changes_only_small_clusters(self):
        unfiltered = self.per_case("FLAIR-only", "unfiltered")
        self.assertEqual(unfiltered.detected_overlap["P3"], 1)
        self.assertEqual(unfiltered.n_clusters["P6"], 1)
        self.assertEqual(self.per_case("FLAIR-only").n_clusters["P6"], 0)

    def test_tables(self):
        self.assertEqual(run(tables, ["--label", "synthetic", "--results", self.out["primary"],
                                      "--lesions", self.paths["lesions"], "--out", self.out["tables"]]), 0)
        main = pd.read_csv(os.path.join(self.out["tables"], "synthetic_main_table.csv"), index_col=0)
        self.assertTrue(main.loc["sens_patient", "T2-FLAIR full"].startswith("66.7 (4/6)"))
        self.assertTrue(main.loc["sens_patient", "T2-FLAIR common"].startswith("80.0 (4/5)"))
        self.assertTrue(main.loc["sens_patient", "Union"].startswith("100.0 (5/5)"))
        tests = pd.read_csv(os.path.join(self.out["tables"], "synthetic_paired_tests.csv")).set_index("comparison")
        self.assertEqual((tests.loc["T2-FLAIR vs T1", "a_only"], tests.loc["T2-FLAIR vs T1", "b_only"]), (1, 0))
        subgroups = pd.read_csv(os.path.join(self.out["tables"], "synthetic_lesion_subgroups.csv"))
        self.assertEqual(subgroups[subgroups.factor == "Etiology"].lesions.sum(), 6)

    def test_fcd_comparison(self):
        self.assertEqual(run(fcd_comparison, ["--label", "synthetic", "--cortseer", self.out["primary"],
                                              "--meld", self.out["meld"], "--patients", self.paths["patients"],
                                              "--lesions", self.paths["lesions"], "--out", self.out["comparison"]]), 0)
        cases = pd.read_csv(os.path.join(self.out["comparison"], "synthetic_fcd_cases.csv")).case.tolist()
        self.assertEqual(cases, ["P1", "P4"])
        rows = pd.read_csv(os.path.join(self.out["comparison"], "synthetic_fcd_comparator.csv")).set_index("method")
        self.assertEqual(rows.loc["MELD Graph, T1", "detected"], 2)
        self.assertEqual(rows.loc["CortSeer T1+T2-FLAIR", "detected"], 1)

    def test_controls(self):
        summary = pd.read_csv(os.path.join(self.out["controls"], "control_specificity.csv")).set_index("model")
        self.assertEqual(summary.controls_clean.to_dict(), {"FLAIR-only": 3, "T1-only": 3, "T1+FLAIR": 4, "Union": 2})
        unfiltered = pd.read_csv(os.path.join(self.out["controls_unfiltered"], "control_specificity.csv"))
        self.assertEqual(unfiltered.set_index("model").controls_clean["FLAIR-only"], 2)

    def test_controls_comparison_and_figure(self):
        comparison = os.path.join(self.out["comparison"], "controls")
        self.assertEqual(run(controls_comparison, ["--cortseer", self.out["controls"], "--meld",
                                                   self.paths["meld_controls"], "--out", comparison]), 0)
        head = pd.read_csv(os.path.join(comparison, "controls_head_to_head.csv")).set_index("method")
        self.assertEqual(head.n.unique().tolist(), [2])
        self.assertEqual(head.loc["MELD Graph, T1", "specific"], 1)
        apart = pd.read_csv(os.path.join(comparison, "controls_meld_separate_datasets.csv"))
        self.assertEqual(apart.n.tolist(), [1])

        figure_tables = os.path.join(self.out["comparison"], "figure_tables")
        os.makedirs(figure_tables, exist_ok=True)
        for label in ["internal", "external"]:
            run(tables, ["--label", label, "--results", self.out["primary"], "--out", figure_tables])
            run(fcd_comparison, ["--label", label, "--cortseer", self.out["primary"], "--meld", self.out["meld"],
                                 "--patients", self.paths["patients"], "--lesions", self.paths["lesions"],
                                 "--out", figure_tables])
        data = os.path.join(self.out["comparison"], "figure_data.csv")
        self.assertEqual(run(figure, ["data", "--tables", figure_tables, "--controls", self.out["controls"],
                                      "--controls-comparison", comparison, "--out", data]), 0)
        self.assertEqual(len(pd.read_csv(data)), 28)
        self.assertEqual(run(figure, ["plot", data, "--out", os.path.join(self.out["comparison"], "figure")]), 0)
        self.assertTrue(os.path.exists(os.path.join(self.out["comparison"], "figure.png")))

    def test_controls_by_source_and_per_control(self):
        comparison = os.path.join(self.out["comparison"], "controls_by_source")
        self.assertEqual(run(controls_comparison, ["--cortseer", self.out["controls"], "--meld",
                                                   self.paths["meld_controls"], "--controls",
                                                   self.paths["control_table"], "--out", comparison]), 0)
        outcomes = pd.read_csv(os.path.join(comparison, "per_control_outcomes.csv")).set_index("case")
        self.assertEqual(sorted(outcomes.index), ["C1", "C2", "C3", "C4"])
        self.assertEqual(outcomes.dataset.to_dict(), {"C1": "A", "C2": "A", "C3": "LEMON", "C4": "LEMON"})
        self.assertEqual(outcomes.meld_analysis.fillna("").to_dict(),
                         {"C1": "head to head", "C2": "head to head", "C3": "reported apart", "C4": ""})
        self.assertEqual(outcomes.meld_t1_specific[["C1", "C2", "C3"]].tolist(), [0, 1, 1])
        self.assertTrue(pd.isna(outcomes.meld_t1t2flair_specific["C3"]))
        self.assertEqual(int(outcomes.cortseer_t2flair_specific.sum()), 3)
        by_source = pd.read_csv(os.path.join(comparison, "controls_specificity_by_source.csv"))
        rows = by_source.set_index(["method", "source"])
        self.assertEqual(rows.loc[("CortSeer T2-FLAIR", "All controls"), ["n", "specific"]].tolist(), [4, 3])
        flair = by_source[(by_source.method == "CortSeer T2-FLAIR") & (by_source.source != "All controls")]
        self.assertEqual(flair.n.sum(), 4)
        self.assertEqual(rows.loc[("MELD Graph, T1", "A"), ["n", "specific"]].tolist(), [2, 1])
        self.assertEqual(rows.loc[("MELD Graph, T1", "LEMON"), ["n", "specific"]].tolist(), [1, 1])
        self.assertEqual(rows.loc[("MELD Graph, T1", "Comparison set"), "n"], 2)
        self.assertEqual(rows.loc[("MELD Graph, T1+T2-FLAIR", "Comparison set"), "specific"], 0)

    def test_controls_comparison_rejects_unknown_controls(self):
        os.makedirs(self.out["comparison"], exist_ok=True)
        table = os.path.join(self.out["comparison"], "partial_controls.csv")
        pd.read_csv(self.paths["control_table"]).iloc[:2].to_csv(table, index=False)
        with self.assertRaises(ValueError):
            run(controls_comparison, ["--cortseer", self.out["controls"], "--meld", self.paths["meld_controls"],
                                      "--controls", table, "--out", os.path.join(self.out["comparison"], "partial")])

    def test_sweep(self):
        self.assertEqual(run(sweep, ["--results", self.out["unfiltered"], "--controls", self.out["controls_unfiltered"],
                                     "--primary-results", self.out["primary"], "--primary-controls", self.out["controls"],
                                     "--out", self.out["sweep"]]), 0)
        table = pd.read_csv(os.path.join(self.out["sweep"], "cluster_size_sweep.csv"))
        flair = table[table.model == "T2-FLAIR"].set_index("threshold_ml")
        self.assertEqual((flair.patients_detected[0.0], flair.patients_detected[0.1]), (5, 4))
        effect = pd.read_csv(os.path.join(self.out["sweep"], "threshold_effect_mcnemar.csv")).set_index("model")
        self.assertEqual((effect.lost["T2-FLAIR"], effect.gained["T2-FLAIR"]), (1, 0))
        self.assertEqual(effect.controls_cleaned["T2-FLAIR"], 1)

    def test_characteristics(self):
        path = os.path.join(self.directory.name, "table1.csv")
        self.assertEqual(run(characteristics, ["--patients", self.paths["patients"], "--lesions", self.paths["lesions"],
                                               "--controls", self.paths["control_table"], "--out", path]), 0)
        table = pd.read_csv(path, index_col=0)
        self.assertEqual(table.loc["Female sex", "Patients"], "3 (50)")
        self.assertEqual(table.loc["Pediatric", "Controls"], "0–1 (0–25)")
        self.assertEqual(table.loc["Two or more lesions", "Patients"], "1 (17)")
        self.assertEqual(table.loc["Surgical specimen available", "Patients"], "3 (50)")
        self.assertEqual(table.loc["Diagnostic histopathology", "Patients"], "2 (33)")


if __name__ == "__main__":
    unittest.main()
