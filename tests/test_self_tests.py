"""The synthetic self-tests built into the command-line modules must pass."""

import contextlib
import io
import unittest

from cortseer import controls, detection, sweep


def quiet(function, *args):
    with contextlib.redirect_stdout(io.StringIO()) as output:
        code = function(*args)
    return code, output.getvalue()


class SelfTests(unittest.TestCase):

    def test_detection(self):
        code, output = quiet(detection.main, ["--self-test"])
        self.assertEqual(code, 0, output)
        self.assertEqual(output.count("[PASS]"), 16)
        self.assertNotIn("[FAIL]", output)

    def test_controls(self):
        code, output = quiet(controls.main, ["--self-test"])
        self.assertEqual(code, 0, output)
        self.assertNotIn("[FAIL]", output)

    def test_sweep(self):
        code, output = quiet(sweep.main, ["--self-test"])
        self.assertEqual(code, 0, output)
        self.assertNotIn("[FAIL]", output)

    def test_size_options_are_exclusive(self):
        with self.assertRaises(SystemExit):
            quiet(detection.main, ["--self-test", "--min-cluster-ml", "0.1", "--min-cluster-voxels", "100"])


if __name__ == "__main__":
    unittest.main()
