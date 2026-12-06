"""scripts/reproduce_paper.sh runs from start to end on the synthetic study."""

import os
import subprocess
import sys
import tempfile
import unittest

from tests.synthetic import write_study

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLANS = "nnUNetTrainer__nnUNetResEncUNetMPlans__3d_fullres"


def link(source, target):
    os.makedirs(os.path.dirname(target), exist_ok=True)
    os.symlink(source, target)


class ReproduceScript(unittest.TestCase):

    def test_runs_on_synthetic_inputs(self):
        with tempfile.TemporaryDirectory() as root:
            paths = write_study(os.path.join(root, "study"))
            inputs = os.path.join(root, "inputs")
            datasets = {"FLAIR-only": "Dataset007_v2_FLAIR_only", "T1-only": "Dataset008_v3_T1_only",
                        "T1+FLAIR": "Dataset009_v3_FLAIR_T1"}
            flat = {"FLAIR-only": "FLAIR_only", "T1-only": "T1_only", "T1+FLAIR": "FLAIR_T1"}
            for model, folder in datasets.items():
                link(paths["predictions"][model], os.path.join(inputs, "nnunet", folder, PLANS))
                link(paths["controls"][model], os.path.join(inputs, "controls", flat[model]))
                external = os.path.join(inputs, "external", flat[model])
                os.makedirs(external)
                for fold in sorted(os.listdir(paths["predictions"][model])):
                    validation = os.path.join(paths["predictions"][model], fold, "validation")
                    for name in os.listdir(validation):
                        os.symlink(os.path.join(validation, name), os.path.join(external, name))
            for arm, folder in [("MELD_T1", "T1"), ("MELD_T1FLAIR", "T1FLAIR")]:
                link(paths["meld"][arm], os.path.join(inputs, "meld", folder))
            environment = dict(
                os.environ, PYTHON=sys.executable,
                PYTHONPATH=os.path.join(ROOT, "src") + os.pathsep + os.environ.get("PYTHONPATH", ""),
                INTERNAL_MAPS=paths["instance_maps"], EXTERNAL_MAPS=paths["instance_maps"],
                NNUNET_RESULTS=os.path.join(inputs, "nnunet"), EXTERNAL_PREDICTIONS=os.path.join(inputs, "external"),
                CONTROL_PREDICTIONS=os.path.join(inputs, "controls"), MELD_INTERNAL=os.path.join(inputs, "meld"),
                MELD_EXTERNAL=os.path.join(inputs, "meld"), PATIENTS=paths["patients"], LESIONS=paths["lesions"],
                EXTERNAL_PATIENTS=paths["patients"], EXTERNAL_LESIONS=paths["lesions"],
                CONTROLS=paths["control_table"], MELD_CONTROLS=paths["meld_controls"],
                OUT=os.path.join(root, "out"))
            result = subprocess.run(["bash", os.path.join(ROOT, "scripts", "reproduce_paper.sh")],
                                    capture_output=True, text=True, env=environment)
            self.assertEqual(result.returncode, 0, result.stdout[-3000:] + result.stderr[-3000:])
            for name in ["table1.csv", "tables/internal_main_table.csv", "tables/external_fcd_comparator.csv",
                         "age_groups/internal_age_groups_fcd.csv", "age_groups/external_under_4_years.csv",
                         "controls_comparison/controls_head_to_head.csv",
                         "controls_comparison/controls_specificity_by_source.csv", "sweep/cluster_size_sweep.csv",
                         "sweep/threshold_effect_mcnemar.csv", "Figure_performance.png"]:
                self.assertTrue(os.path.exists(os.path.join(root, "out", name)), name)


if __name__ == "__main__":
    unittest.main()
