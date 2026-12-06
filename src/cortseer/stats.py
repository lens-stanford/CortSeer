"""Shared statistics: exact McNemar and Fisher tests, Wilson score interval and journal-style formatting.

Patient-level bootstrap intervals are computed by ``cortseer.detection.bootstrap_ratio_interval``,
so that every table uses the same resampling code as the evaluation itself.
"""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
from typing import Optional, Sequence, Tuple

import numpy as np
from scipy.stats import binomtest, fisher_exact, norm


def mcnemar_exact(a: Sequence[bool], b: Sequence[bool]) -> Tuple[float, int, int]:
    """Exact two-sided McNemar test on paired binary outcomes (same patients, same order).

    Returns the P value and the discordant counts (a only, b only).
    """
    a = np.asarray(a, bool)
    b = np.asarray(b, bool)
    if a.shape != b.shape:
        raise ValueError("paired outcomes must have the same length")
    n10 = int((a & ~b).sum())
    n01 = int((~a & b).sum())
    if n01 + n10 == 0:
        return 1.0, n10, n01
    return float(binomtest(n10, n10 + n01, 0.5).pvalue), n10, n01


def wilson_interval(successes: int, total: int, confidence: float = 0.95) -> Tuple[float, float]:
    """Wilson score interval for a binomial proportion, as fractions."""
    if total == 0:
        return (float("nan"), float("nan"))
    z = norm.ppf(1 - (1 - confidence) / 2)
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    spread = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return (max(0.0, float(centre - spread)), min(1.0, float(centre + spread)))


def format_p(p: float) -> str:
    """P value in Radiology style, rounding half up (0.625 -> .63)."""
    if p < 0.001:
        return "P < .001"
    q = Decimal(repr(p)).quantize(Decimal("0.001" if p < 0.01 else "0.01"), rounding=ROUND_HALF_UP)
    if q == Decimal("0.010"):
        q = Decimal("0.01")
    if q >= 1:
        return "P > .99"
    return "P = %s" % str(q)[1:]


def format_percent(k: int, n: int, ci_percent: Optional[Tuple[float, float]] = None) -> str:
    """'90.2% (259/287) [86.8, 93.7]' with the interval given in percent."""
    text = "%.1f%% (%d/%d)" % (100 * k / n, k, n)
    if ci_percent is not None:
        text += " [%.1f, %.1f]" % ci_percent
    return text


def fisher_exact_p(k1: int, n1: int, k2: int, n2: int) -> float:
    """Two-sided Fisher exact test of k1/n1 against k2/n2."""
    return float(fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1])


def short_p(p: float, space: bool = False) -> str:
    """P value for a table cell without the leading 'P': '.05', '<.001', '>.99' (or '< .001')."""
    text = format_p(p)
    if space:
        return text.replace("P = ", "").replace("P ", "")
    return text.replace("P = ", "").replace("P < ", "<").replace("P > ", ">")


def format_count(k: int, n: int, ci: Optional[Tuple[float, float]] = None) -> str:
    """'90.3 (271/300) [87.0, 93.3]' with the interval given as fractions; 'No cases' when n is 0."""
    if n == 0:
        return "No cases"
    text = "%.1f (%d/%d)" % (100 * k / n, k, n)
    if ci is not None and not np.isnan(ci[0]):
        text += " [%.1f, %.1f]" % (100 * ci[0], 100 * ci[1])
    return text
