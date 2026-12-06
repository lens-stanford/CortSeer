"""Volume of missed and detected lesions (Section S12).

Compares the reference-mask volume of lesions missed and detected by one CortSeer configuration with
the two-sided Mann-Whitney U test. Lesion volumes are those of the evaluation (``lesion_volume_cm3``
of ``per_lesion.csv``, voxel count times voxel volume).

Usage
-----
    python -m cortseer.missed_volume --results RESULTS --model FLAIR-only --out OUT/missed_volume.csv
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from cortseer.stats import short_p


def compare(per_lesion: pd.DataFrame, model: str) -> dict:
    column = "%s_detected_overlap" % model
    assessed = per_lesion.dropna(subset=[column])
    detected = assessed[assessed[column] == 1].lesion_volume_cm3.to_numpy(float)
    missed = assessed[assessed[column] == 0].lesion_volume_cm3.to_numpy(float)
    p = float(mannwhitneyu(missed, detected, alternative="two-sided").pvalue)

    def describe(values: np.ndarray) -> str:
        return "%.2f mL (IQR, %.2f–%.2f)" % (np.median(values), *np.percentile(values, [25, 75]))

    return {"model": model, "lesions": len(assessed), "missed": len(missed), "detected": len(detected),
            "missed_volume": describe(missed), "detected_volume": describe(detected),
            "p_mann_whitney": p, "p_text": short_p(p)}


def self_test() -> None:
    generator = np.random.default_rng(0)
    volumes = np.concatenate([generator.uniform(0.2, 1.5, 30), generator.uniform(3, 10, 70)])
    frame = pd.DataFrame({"lesion_volume_cm3": volumes, "M_detected_overlap": [0] * 30 + [1] * 70})
    result = compare(frame, "M")
    assert result["missed"] == 30 and result["detected"] == 70 and result["p_mann_whitney"] < 0.001, result
    print("Self-test complete: 0 check(s) failed.")


def parse_arguments(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m cortseer.missed_volume", description=__doc__.splitlines()[0])
    parser.add_argument("--results", help="output folder of cortseer.detection")
    parser.add_argument("--model", action="append", default=None, help="model key, e.g. FLAIR-only (repeatable)")
    parser.add_argument("--out", help="output CSV")
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    arguments = parse_arguments(argv)
    self_test()
    if arguments.self_test:
        return 0
    if not arguments.results or not arguments.out:
        raise SystemExit("--results and --out are required")
    per_lesion = pd.read_csv(os.path.join(arguments.results, "per_lesion.csv"))
    rows = pd.DataFrame([compare(per_lesion, m) for m in (arguments.model or ["FLAIR-only"])])
    os.makedirs(os.path.dirname(os.path.abspath(arguments.out)), exist_ok=True)
    rows.to_csv(arguments.out, index=False)
    print(rows.drop(columns=["p_mann_whitney"]).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
