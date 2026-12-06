"""Four-panel performance figure: CortSeer and MELD Graph sensitivity and specificity.

``data`` collects the plotted values from the analysis outputs into one CSV, so that every point
can be traced to a table; ``plot`` draws the figure from that CSV.

CSV columns: panel, panel_title, section, label, method (CortSeer or MELD Graph), k, n, ci_low,
ci_high (percent) and source (the table the numbers come from). Before plotting, every row is
checked: k <= n, ci_low <= k/n <= ci_high after rounding to one decimal, interval within [0, 100].

Usage
-----
    python -m cortseer.figure data --tables TABLES --controls CONTROLS --controls-comparison COMPARISON \\
        --out figure_data.csv
    python -m cortseer.figure plot figure_data.csv --out Figure_performance
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import textwrap
from collections import OrderedDict
from typing import Optional, Sequence

import pandas as pd

COLORS = {"CortSeer": "#1f4e9c", "MELD Graph": "#8c8c8c"}
LABELS = {"T2-FLAIR": "CortSeer (T2-FLAIR)", "T1+T2-FLAIR": "CortSeer (T1+T2-FLAIR)", "T1": "CortSeer (T1)",
          "Union": "CortSeer (Union)", "MELD Graph T1+T2-FLAIR": "MELD Graph (T1+T2-FLAIR)",
          "MELD Graph T1": "MELD Graph (T1)"}
FCD_ROWS = [("T2-FLAIR", "CortSeer T2-FLAIR", "CortSeer"), ("T1+T2-FLAIR", "CortSeer T1+T2-FLAIR", "CortSeer"),
            ("T1", "CortSeer T1", "CortSeer"), ("Union", "CortSeer union", "CortSeer"),
            ("MELD Graph T1+T2-FLAIR", "MELD Graph, T1+T2-FLAIR", "MELD Graph"),
            ("MELD Graph T1", "MELD Graph, T1", "MELD Graph")]
CONTROL_ROWS = [("T2-FLAIR", "FLAIR-only"), ("T1+T2-FLAIR", "T1+FLAIR"), ("T1", "T1-only"), ("Union", "Union")]
HEAD_TO_HEAD_ROWS = [("T2-FLAIR", "CortSeer T2-FLAIR", "CortSeer"), ("T1+T2-FLAIR", "CortSeer T1+T2-FLAIR", "CortSeer"),
                     ("T1", "CortSeer T1", "CortSeer"), ("MELD Graph T1+T2-FLAIR", "MELD Graph, T1+T2-FLAIR", "MELD Graph"),
                     ("MELD Graph T1", "MELD Graph, T1", "MELD Graph")]
FOOTNOTE = ("Points are estimates; bars are 95% CIs (patient-level bootstrap, 10 000 resamples; "
            "Wilson score intervals for specificity). Detection required at least one overlapping voxel "
            "with the reference mask; CortSeer clusters < 0.10 mL were discarded (MELD Graph applies its "
            "own cluster-size filter).")


def parse_cell(text: str):
    """'90.2 (259/287) [86.8, 93.7]' -> (259, 287, 86.8, 93.7)."""
    k, n = text.split("(")[1].split(")")[0].split("/")
    low, high = text.split("[")[1].rstrip("]").split(",")
    return int(k), int(n), float(low), float(high)


def build_data(tables: str, controls: str, comparison: str) -> list:
    rows = []

    def add(panel, title, section, label, method, k, n, low, high, source):
        rows.append({"panel": panel, "panel_title": title, "section": section, "label": LABELS[label],
                     "method": method, "k": int(k), "n": int(n), "ci_low": round(float(low), 1),
                     "ci_high": round(float(high), 1), "source": source})

    internal = pd.read_csv(os.path.join(tables, "internal_main_table.csv"), index_col=0)
    for label, column in [("T2-FLAIR", "T2-FLAIR full"), ("T1+T2-FLAIR", "T1+T2-FLAIR"), ("T1", "T1"), ("Union", "Union")]:
        add("A", "Internal testing", "", label, "CortSeer", *parse_cell(internal.loc["sens_patient", column]), "Table 2")
    fcd = pd.read_csv(os.path.join(tables, "internal_fcd_comparator.csv")).set_index("method")
    for label, method, family in FCD_ROWS:
        r = fcd.loc[method]
        add("B", "Focal cortical dysplasia only (internal)", "", label, family, r.detected, r.patients,
            r.sens_ci_low, r.sens_ci_high, "Table 4")
    external = pd.read_csv(os.path.join(tables, "external_main_table.csv"), index_col=0)
    for label, column in [("T2-FLAIR", "T2-FLAIR full"), ("T1+T2-FLAIR", "T1+T2-FLAIR"), ("T1", "T1"), ("Union", "Union")]:
        add("C", "External testing", "All lesions", label, "CortSeer",
            *parse_cell(external.loc["sens_patient", column]), "Table 3")
    fcd = pd.read_csv(os.path.join(tables, "external_fcd_comparator.csv")).set_index("method")
    for label, method, family in [row for row in FCD_ROWS if row[0] != "Union"]:
        r = fcd.loc[method]
        add("C", "External testing", "Focal cortical dysplasia only", label, family, r.detected, r.patients,
            r.sens_ci_low, r.sens_ci_high, "Table 4")
    specificity = pd.read_csv(os.path.join(controls, "control_specificity.csv")).set_index("model")
    title = "Specificity in lesion-free controls"
    for label, model in CONTROL_ROWS:
        r = specificity.loc[model]
        add("D", title, "All controls (n = %d)" % r.controls, label, "CortSeer", r.controls_clean, r.controls,
            100 * r.specificity_ci_low, 100 * r.specificity_ci_high, "Table 2")
    head = pd.read_csv(os.path.join(comparison, "controls_head_to_head.csv")).set_index("method")
    for label, method, family in HEAD_TO_HEAD_ROWS:
        r = head.loc[method]
        add("D", title, "Head-to-head controls (n = %d)" % r.n, label, family, r.specific, r.n,
            r.ci_low, r.ci_high, "Table 4")
    return rows


def number(text):
    text = (text or "").strip()
    return float(text) if text else None


def load(path: str) -> OrderedDict:
    panels: OrderedDict = OrderedDict()
    errors = []
    with open(path, newline="", encoding="utf-8-sig") as handle:
        for line, r in enumerate(csv.DictReader(handle), start=2):
            k, n, low, high = number(r["k"]), number(r["n"]), number(r["ci_low"]), number(r["ci_high"])
            row = {"section": r["section"].strip(), "label": r["label"].strip(), "method": r["method"].strip(),
                   "k": k, "n": n, "lo": low, "hi": high}
            if row["method"] not in COLORS:
                errors.append("line %d: unknown method '%s'" % (line, r["method"]))
            if k is None or n is None or low is None or high is None:
                errors.append("line %d: k, n and the interval are required" % line)
            else:
                row["est"] = 100 * k / n
                if k > n:
                    errors.append("line %d: k > n" % line)
                elif not (low <= round(row["est"], 1) <= high) or low < 0 or high > 100:
                    errors.append("line %d: CI [%s, %s] inconsistent with %.1f%%" % (line, low, high, row["est"]))
            panel = panels.setdefault(r["panel"].strip(), {"title": r["panel_title"].strip(), "rows": []})
            panel["rows"].append(row)
    if errors:
        raise SystemExit("figure data failed checks:\n  " + "\n  ".join(errors))
    return OrderedDict(sorted(panels.items()))


def draw(ax, key: str, panel: dict, xmin: float) -> None:
    items, y, previous = [], 0.0, None
    for r in panel["rows"]:
        if r["section"] and r["section"] != previous:
            items.append(("section", y, r["section"]))
            y += 0.8
        previous = r["section"]
        items.append(("row", y, r))
        y += 1.0
    for kind, yy, obj in items:
        if kind == "section":
            ax.text(xmin + 1, yy - 0.05, obj, ha="left", va="center", fontsize=7.5, fontweight="bold", color="#222222")
            ax.plot([xmin, 100], [yy + 0.32, yy + 0.32], color="#b5b5b5", lw=0.6, clip_on=False, zorder=1)
            continue
        colour = COLORS[obj["method"]]
        ax.plot([obj["lo"], obj["hi"]], [yy, yy], color=colour, lw=1.6, solid_capstyle="butt")
        ax.plot(obj["est"], yy, "o", color=colour, ms=5.5, mec="white", mew=0.8, zorder=3)
        ax.text(1.02, yy, "%.1f%%" % obj["est"], transform=ax.get_yaxis_transform(), ha="left", va="center",
                fontsize=7.5)
        ax.annotate("(%d/%d)" % (obj["k"], obj["n"]), xy=(1.02, yy), xycoords=ax.get_yaxis_transform(),
                    xytext=(27, 0), textcoords="offset points", ha="left", va="center", fontsize=6.2, color="#333333")
    ax.set_yticks([yy for kind, yy, _ in items if kind == "row"])
    ax.set_yticklabels([o["label"] for kind, _, o in items if kind == "row"], fontsize=7.5)
    ax.set_ylim(y - 0.4, -0.8)
    ax.set_xlim(xmin, 100)
    ax.grid(axis="x", color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", labelsize=8)
    is_specificity = panel["title"].lower().startswith("specificity")
    ax.set_xlabel("Specificity (%)" if is_specificity else "Patient-level sensitivity (%)", fontsize=8.5)
    ax.text(-0.72, 1.0, "%s  %s" % (key, panel["title"]), transform=ax.transAxes, ha="left", va="bottom",
            fontsize=8.5, fontweight="bold")


def plot(path: str, out: str, xmin: Optional[float] = None, footnote: bool = True) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = load(path)
    lows = [r["lo"] for p in panels.values() for r in p["rows"]]
    xmin = xmin if xmin is not None else max(0, 10 * math.floor((min(lows) - 2) / 10))
    plt.rcParams["font.family"] = "DejaVu Sans"
    keys = list(panels)
    ncol = 2
    nrow = math.ceil(len(keys) / ncol)

    def units(p):
        return len(p["rows"]) + 0.8 * len(set(r["section"] for r in p["rows"] if r["section"]))

    row_units = [max(units(panels[k]) for k in keys[i * ncol:(i + 1) * ncol]) for i in range(nrow)]
    width, per_item, pad_top, pad_bottom = 8.4, 0.24, 0.32, 0.5
    foot = 0.8 if footnote else 0.45
    row_heights = [u * per_item for u in row_units]
    height = foot + sum(h + pad_top + pad_bottom for h in row_heights)
    figure = plt.figure(figsize=(width, height))
    column_x, plot_width = [1.6, 5.85], 1.6
    top = height
    for i in range(nrow):
        top -= pad_top
        for j, key in enumerate(keys[i * ncol:(i + 1) * ncol]):
            h = units(panels[key]) * per_item
            ax = figure.add_axes([column_x[j] / width, (top - h) / height, plot_width / width, h / height])
            draw(ax, key, panels[key], xmin)
        top -= row_heights[i] + pad_bottom
    handles = [plt.Line2D([], [], color=c, marker="o", lw=1.6, ms=5.5, mec="white", label=m) for m, c in COLORS.items()]
    figure.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=8,
                  bbox_to_anchor=(0.5, 0.0))
    if footnote:
        figure.text(0.5, 0.32 / height, textwrap.fill(FOOTNOTE, 150), ha="center", va="bottom", fontsize=6.3,
                    color="#555555")
    figure.savefig(out + ".tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    figure.savefig(out + ".png", dpi=300)
    figure.savefig(out + ".pdf")
    plt.close(figure)
    print("written %s.tiff (600 dpi), %s.png (300 dpi), %s.pdf; panels: %s" % (out, out, out, ", ".join(panels)))


def parse_arguments(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m cortseer.figure", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    data = commands.add_parser("data", help="collect the plotted values into a CSV")
    data.add_argument("--tables", required=True, help="folder with the outputs of cortseer.tables and cortseer.fcd_comparison")
    data.add_argument("--controls", required=True, help="output folder of cortseer.controls")
    data.add_argument("--controls-comparison", required=True, help="output folder of cortseer.controls_comparison")
    data.add_argument("--out", required=True)
    draw_command = commands.add_parser("plot", help="draw the figure from the CSV")
    draw_command.add_argument("csv")
    draw_command.add_argument("--out", default="Figure_performance")
    draw_command.add_argument("--xmin", type=float, default=None)
    draw_command.add_argument("--no-footnote", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    arguments = parse_arguments(argv)
    if arguments.command == "data":
        rows = build_data(arguments.tables, arguments.controls, arguments.controls_comparison)
        with open(arguments.out, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        load(arguments.out)
        print("wrote %d rows to %s" % (len(rows), arguments.out))
    else:
        plot(arguments.csv, arguments.out, arguments.xmin, not arguments.no_footnote)
    return 0


if __name__ == "__main__":
    sys.exit(main())
