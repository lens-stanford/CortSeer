"""Processing-time measurement on synthetic pipeline outputs with known answers."""

import csv
import datetime
import os
import subprocess
import sys
import tempfile
import unittest

SOURCE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
ZONE = datetime.timezone(datetime.timedelta(hours=-7))


def at(hour, minute=0):
    return datetime.datetime(2026, 10, 4, hour, minute, tzinfo=ZONE)


def run_module(module, *arguments):
    environment = dict(os.environ, PYTHONPATH=SOURCE + os.pathsep + os.environ.get("PYTHONPATH", ""))
    return subprocess.run([sys.executable, "-m", module, *arguments], capture_output=True, text=True, env=environment)


def rows(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


class ProcessingTime(unittest.TestCase):

    def test_meld_and_cortseer_timing(self):
        with tempfile.TemporaryDirectory() as root:
            fs, mp, ref, cs, out = (os.path.join(root, name) for name in ["fs", "mp", "ref", "cs", "out"])

            def meld_run(subject, start, end, hours, host="LEGION", pdf=None, finished=True):
                os.makedirs(os.path.join(fs, subject))
                stamp = "%a %b %d %H:%M:%S PDT %Y"
                text = ("SUBJECT %s\nSTART_TIME %s\nEND_TIME %s\nRUNTIME_HOURS %s\nHOST %s\n"
                        % (subject, start.strftime(stamp), end.strftime(stamp), hours, host)
                        if finished else "SUBJECT %s\n" % subject)
                with open(os.path.join(fs, subject, "recon-all.done"), "w") as handle:
                    handle.write(text)
                if pdf:
                    report = os.path.join(mp, subject, "reports", "report.pdf")
                    os.makedirs(os.path.dirname(report))
                    open(report, "w").close()
                    os.utime(report, (pdf.timestamp(), pdf.timestamp()))

            os.makedirs(mp)
            meld_run("Bonn_ctrl_1", at(12), at(14), 2.0, pdf=at(14, 10))
            meld_run("Bonn_ctrl_1WF", at(12), at(14), 2.2, pdf=at(14, 20))
            meld_run("LEMON_ctrl_2", at(12), at(14), 2.0, pdf=at(14, 30))
            meld_run("IDEAS_ctrl_3", at(16), at(18), 2.0, host="MAC", pdf=at(18, 5))
            meld_run("Bonn_ctrl_4", at(12), at(13), 1.0, finished=False)
            os.makedirs(ref)
            for case in ["Bonn_ctrl_1", "LEMON_ctrl_2", "IDEAS_ctrl_3", "Bonn_ctrl_4"]:
                open(os.path.join(ref, case + ".nii.gz"), "w").close()
            os.makedirs(cs)
            start = at(20).timestamp()
            arguments_file = os.path.join(cs, "predict_from_raw_data_args.json")
            open(arguments_file, "w").close()
            os.utime(arguments_file, (start, start))
            for case, seconds in [("IDEAS_ctrl_3", 20), ("Bonn_ctrl_1", 38), ("LEMON_ctrl_2", 60), ("Bonn_ctrl_4", 78)]:
                path = os.path.join(cs, case + ".nii.gz")
                open(path, "w").close()
                os.utime(path, (start + seconds, start + seconds))

            result = run_module("cortseer.processing_time", "--fs-timing", fs, "--meld-predictions", mp,
                                "--cortseer", "T2-FLAIR", cs, "--control-ref", ref, "--exclude-source", "LEMON",
                                "--host", "LEGION", "--out-dir", out)
            self.assertEqual(result.returncode, 0, result.stderr)
            runs = {r["run"]: r for r in rows(os.path.join(out, "meld_runs.csv"))}
            self.assertAlmostEqual(float(runs["Bonn_ctrl_1"]["post_min"]), 10.0)
            self.assertAlmostEqual(float(runs["Bonn_ctrl_1"]["total_hours"]), 2.0 + 10 / 60, places=3)
            self.assertEqual(runs["LEMON_ctrl_2"]["in_timing"], "0")
            self.assertEqual(runs["IDEAS_ctrl_3"]["in_timing"], "0")
            missing = {r["run"]: r["reason"] for r in rows(os.path.join(out, "meld_cohort_controls_without_timing.csv"))}
            self.assertIn("did not finish", missing["Bonn_ctrl_4"])
            self.assertIn("other host", missing["IDEAS_ctrl_3"])
            self.assertNotIn("LEMON_ctrl_2", missing)
            cases = {r["case"]: r for r in rows(os.path.join(out, "cortseer_cases.csv"))}
            self.assertEqual(float(cases["Bonn_ctrl_4"]["seconds_since_previous"]), 18.0)

            result = run_module("cortseer.time_difference", out)
            self.assertEqual(result.returncode, 0, result.stderr)
            paired = [r for r in rows(os.path.join(out, "time_difference_paired.csv")) if r["meld_input"] == "T1"][0]
            self.assertEqual(paired["paired_controls"], "1")
            self.assertAlmostEqual(float(paired["median_difference_hours"]), round(2.0 + 10 / 60 - 18 / 3600, 3), places=3)
            batches = {r["meld_input"]: r for r in rows(os.path.join(out, "meld_post_reconstruction_per_batch.csv"))}
            self.assertEqual(sorted(batches), ["T1", "T1+T2-FLAIR", "all inputs"])
            self.assertEqual(batches["all inputs"]["batches"], "1")
            self.assertAlmostEqual(float(batches["all inputs"]["median_hours"]), 0.5)


if __name__ == "__main__":
    unittest.main()
