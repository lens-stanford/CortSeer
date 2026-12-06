"""Collect MELD Graph predictions into a folder of ``<case>.nii.gz`` files for ``cortseer.detection``.

MELD Graph writes one folder per subject with ``predictions/prediction.nii.gz``. The predictions
must lie on the grid of the instance maps; ``cortseer.detection`` rejects any other. This module
copies each prediction to ``OUT/<case>.nii.gz``, where the case name is the subject folder name
after removing an optional prefix and suffix (for example the ``WF`` suffix used for runs with
T2-FLAIR). Files are copied, never moved, and an existing output is never overwritten.

Usage
-----
    python -m cortseer.meld_inputs --meld-output MELD_DIR --out FLAT_DIR [--strip-suffix WF] [--only-suffix WF]
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from typing import Dict, Optional, Sequence

PREDICTION = os.path.join("predictions", "prediction.nii.gz")


def find_predictions(root: str, strip_prefix: str = "", strip_suffix: str = "",
                     only_suffix: Optional[str] = None) -> Dict[str, str]:
    found: Dict[str, str] = {}
    for name in sorted(os.listdir(root)):
        path = os.path.join(root, name, PREDICTION)
        if not os.path.isfile(path):
            continue
        if only_suffix is not None:
            if only_suffix and not name.endswith(only_suffix):
                continue
            if not only_suffix and strip_suffix and name.endswith(strip_suffix):
                continue
        case = name[len(strip_prefix):] if strip_prefix and name.startswith(strip_prefix) else name
        if strip_suffix and case.endswith(strip_suffix):
            case = case[: -len(strip_suffix)]
        if case in found:
            raise ValueError("two MELD Graph folders map to case %s" % case)
        found[case] = path
    return found


def parse_arguments(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m cortseer.meld_inputs", description=__doc__.splitlines()[0])
    parser.add_argument("--meld-output", required=True, help="folder with one MELD Graph output folder per subject")
    parser.add_argument("--out", required=True, help="new folder for <case>.nii.gz copies")
    parser.add_argument("--strip-prefix", default="")
    parser.add_argument("--strip-suffix", default="")
    parser.add_argument("--only-suffix", default=None,
                        help="keep only subject folders ending in this suffix; an empty string keeps those without "
                             "--strip-suffix")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    arguments = parse_arguments(argv)
    found = find_predictions(arguments.meld_output, arguments.strip_prefix, arguments.strip_suffix,
                             arguments.only_suffix)
    if not found:
        raise SystemExit("no %s found under %s" % (PREDICTION, arguments.meld_output))
    os.makedirs(arguments.out, exist_ok=True)
    for case, path in found.items():
        target = os.path.join(arguments.out, case + ".nii.gz")
        if os.path.exists(target):
            raise SystemExit("refusing to overwrite %s" % target)
        shutil.copy2(path, target)
    print("copied %d predictions to %s" % (len(found), arguments.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
