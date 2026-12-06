import contextlib
import io
import os
import tempfile
import unittest

from cortseer import meld_inputs


class MeldInputs(unittest.TestCase):

    def test_collects_and_renames(self):
        with tempfile.TemporaryDirectory() as root:
            for name in ["S1", "S1WF", "S2WF", "notes"]:
                os.makedirs(os.path.join(root, "meld", name, "predictions"))
                if name != "notes":
                    open(os.path.join(root, "meld", name, "predictions", "prediction.nii.gz"), "w").close()
            out = os.path.join(root, "flair")
            with contextlib.redirect_stdout(io.StringIO()):
                code = meld_inputs.main(["--meld-output", os.path.join(root, "meld"), "--out", out,
                                         "--strip-suffix", "WF", "--only-suffix", "WF"])
            self.assertEqual(code, 0)
            self.assertEqual(sorted(os.listdir(out)), ["S1.nii.gz", "S2.nii.gz"])
            found = meld_inputs.find_predictions(os.path.join(root, "meld"), strip_suffix="WF", only_suffix="")
            self.assertEqual(sorted(found), ["S1"])
            with self.assertRaises(SystemExit):
                with contextlib.redirect_stdout(io.StringIO()):
                    meld_inputs.main(["--meld-output", os.path.join(root, "meld"), "--out", out,
                                      "--strip-suffix", "WF", "--only-suffix", "WF"])


if __name__ == "__main__":
    unittest.main()
