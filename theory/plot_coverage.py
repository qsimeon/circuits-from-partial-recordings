"""Generate the coverage figure from missing-pair graphs counted up to relabeling."""
import argparse
import csv
from pathlib import Path
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.analysis import PALETTE, _add_panel_label

COVERAGE_BASE_STYLE = plt.rcParams.copy()
from theory.coverage_modrank import cover_deficiency

ROOT = Path(__file__).resolve().parents[1]


def coverage_counts(n, geng="geng"):
    rows = []
    for m in range(n * (n - 1) // 2 + 1):
        graphs = subprocess.run([geng, "-q", str(n), f"{m}:{m}"],
                                check=True, capture_output=True).stdout.splitlines()
        identified = sum(cover_deficiency(n, list(nx.from_graph6_bytes(graph).edges())) == 0
                         for graph in graphs)
        rows.append({"neurons": n, "missing_pairs": m, "patterns": len(graphs),
                     "identified": identified, "fraction": identified / len(graphs)})
    print(f"n={n}: {sum(row['patterns'] for row in rows)} patterns; "
          f"{sum(row['identified'] for row in rows)} identified", flush=True)
    return rows


def plot_coverage(rows, output_path):
    with plt.rc_context():
        plt.rcParams.update(COVERAGE_BASE_STYLE)
        with plt.rc_context({"font.family": "sans-serif", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 9,
                             "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5,
                             "lines.linewidth": 1.4, "lines.markersize": 3, "pdf.fonttype": 42}):
            fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(5.5, 2.4))
            colors = [PALETTE[key] for key in ("blue", "green", "red", "purple")]
            for n, color, marker in zip(range(6, 10), colors, ("o", "s", "^", "D")):
                subset = [row for row in rows if row["neurons"] == n]
                ax_a.plot([row["missing_pairs"] for row in subset],
                          [row["fraction"] for row in subset], color=color, marker=marker,
                          markevery=2, label=f"$n={n}$")
                limit = n * (n + 1) // 6
                ax_a.axvline(limit, color=color, linestyle="--", linewidth=0.75, alpha=0.75)
            ax_a.set_xlabel("Number of missing pairs $m$")
            ax_a.set_ylabel("Fraction of patterns\n(up to relabeling)")
            ax_a.set_ylim(-0.04, 1.05)
            ax_a.set_xticks([0, 7, 9, 12, 15, 24, 36])
            ax_a.tick_params(axis="x", labelrotation=45)
            for label in ax_a.get_xticklabels():
                label.set_horizontalalignment("right")
            ax_a.legend(frameon=False, ncol=2, loc="upper right", bbox_to_anchor=(1, 0.72), handlelength=1.4)
            ax_a.set_title("Identifying patterns", fontweight="bold")

            n = np.arange(3, 31)
            pairs = n * (n - 1) / 2
            ax_b.plot(n, (n * (n + 1) / 6) / pairs, color=PALETTE["blue"],
                      label="Count limit (necessary)")
            ax_b.plot(n, (n // 3) / pairs, color=PALETTE["green"],
                      label="Any pattern (sufficient)")
            ax_b.axhline(1 / 3, color="0.5", linestyle=":", linewidth=0.8)
            ax_b.axvline(15, color="0.65", linestyle="--", linewidth=0.75)
            for value, label, color, offset in ((40 / 105, "40 / 105", PALETTE["blue"], 8),
                                               (5 / 105, "5 / 105", PALETTE["green"], 8)):
                ax_b.scatter([15], [value], s=15, color=color, zorder=4)
                ax_b.annotate(label, (15, value), xytext=(3, offset),
                              textcoords="offset points", color=color, fontsize=7)
            ax_b.set_xlabel("Number of neurons $n$")
            ax_b.set_ylabel("Fraction of all pairs missing")
            ax_b.set_xticks([3, 10, 15, 20, 30])
            ax_b.set_ylim(0, 0.8)
            ax_b.legend(frameon=False, loc="upper right", handlelength=1.4)
            ax_b.set_title("Necessary and sufficient", fontweight="bold")
            for ax, label in ((ax_a, "A"), (ax_b, "B")):
                _add_panel_label(ax, label, x=-0.20, y=1.13)
                ax.texts[-1].set_fontsize(10)
            fig.subplots_adjust(left=0.12, right=0.985, bottom=0.27, top=0.82, wspace=0.48)
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(output_path, bbox_inches=fig.bbox_inches, pad_inches=0)
            plt.close(fig)
    print(f"Saved: {output_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geng", default="geng")
    parser.add_argument("--output", type=Path, default=ROOT / "paper/figures/fig11_coverage.pdf")
    args = parser.parse_args()
    rows = [row for n in range(6, 10) for row in coverage_counts(n, args.geng)]
    with (ROOT / "theory/coverage_fractions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    plot_coverage(rows, args.output)


if __name__ == "__main__":
    main()
