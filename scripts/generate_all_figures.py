#!/usr/bin/env python
"""Regenerate the nine figures included in the paper.

Run from the repository root:
    uv run python scripts/generate_all_figures.py
"""

import csv
import os
import sys

# Fixed PDF timestamps, so regenerated figures match the committed files byte for byte.
os.environ.setdefault("SOURCE_DATE_EPOCH", "0")
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from sklearn.decomposition import PCA
from scipy.signal import welch
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from experiments.analysis import (
    load_results,
    generate_problem_schematic,
    plot_granger_comparison,
    plot_oracle_crossover,
    plot_operating_regime,
    plot_robustness_oracle,
    plot_granger_compact,
    projected_error_decomposition,
    save_sized_figure,
)
from experiments.run_misregistration import make_figure as plot_misregistration
from theory.plot_coverage import plot_coverage

from experiments.core import (
    random_network_topology,
    create_network_data,
    create_multinetwork_dataset,
    estimate_connectivity_weights,
    projected_gradient_causal,
    get_nonlinearity,
)

RESULTS_DIR = Path("experiments/results")
FIGURES_DIR = Path("paper/figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def generate_fig9_dynamics(output_path):
    """Figure 9: Network dynamics, CPG detection, and recovery analysis.

    2x3 grid:
      Row 1: (A) full-network PCA phase portrait — autonomous
             (B) full-network PCA phase portrait — stimulated
             (C) power spectral density (autonomous vs stimulated)
      Row 2: (D) per-node activity variance (CPG vs non-CPG)
             (E) four error components and projected total
             (F) true vs refined estimated weights (Pearson r)
    """
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 11,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.15,
        "figure.dpi": 300, "lines.linewidth": 2,
    })
    PAL = {"blue": "#4477AA", "cyan": "#66CCEE", "green": "#228833",
           "yellow": "#CCBB44", "red": "#EE6677", "purple": "#AA3377"}
    # Node-type colors
    C_CPG = "#E76F51"    # warm orange-red for CPG nodes
    C_NONCPG = "#2A9D8F" # teal for non-CPG nodes
    CMAP_TIME = "plasma"  # sequential: dark purple → yellow, no white

    np.random.seed(42); torch.manual_seed(42)
    phi = get_nonlinearity("tanh"); N = 15
    W, _ = random_network_topology(N, non_negative_weights=True, force_stable=True)

    # Autonomous dynamics (no stim, all measured)
    data_auto = create_network_data(0, 1000, N, 5, N, 0, True, 0.0, phi, W)
    # Stimulated dynamics (same topology, same CPG if cpg_config provided)
    np.random.seed(42); torch.manual_seed(42)
    data_stim = create_network_data(0, 1000, N, 5, N, 5, False, 1.0, phi, W)

    X_auto = data_auto["activity_data"]
    X_stim = data_stim["activity_data"]
    cpg_mask = data_auto["cpg_nodes_mask"]
    T_plot = len(X_auto)
    t_colors = np.arange(T_plot)

    # Fit PCA on autonomous (full network) — reuse for both projections
    pca_full = PCA(n_components=2).fit(X_auto)

    fig = plt.figure(figsize=(16, 8.5))
    gs = GridSpec(2, 3, hspace=0.42, wspace=0.36)

    def _phase_plot(ax, X_proj, title, add_cbar=False):
        sc = ax.scatter(X_proj[:, 0], X_proj[:, 1], c=t_colors, cmap=CMAP_TIME,
                        s=4, alpha=0.7, edgecolors="none")
        ax.set_title(title, fontweight="bold")
        if add_cbar:
            cb = plt.colorbar(sc, ax=ax, shrink=0.8, pad=0.02)
            cb.set_label("Time step", fontsize=9)

    # Row 1: Full network phase portraits + Power spectrum
    ax = fig.add_subplot(gs[0, 0])
    Xp_auto = pca_full.transform(X_auto)
    _phase_plot(ax, Xp_auto, "(A) Without stimulation")
    ev = pca_full.explained_variance_ratio_
    ax.set_xlabel(f"PC1 ({ev[0]:.0%})"); ax.set_ylabel(f"PC2 ({ev[1]:.0%})")

    ax = fig.add_subplot(gs[0, 1])
    Xp_stim = pca_full.transform(X_stim)
    _phase_plot(ax, Xp_stim, "(B) Gain 1", add_cbar=True)
    ax.set_xlabel(f"PC1 ({ev[0]:.0%})"); ax.set_ylabel(f"PC2 ({ev[1]:.0%})")

    # (C) Power spectrum
    ax = fig.add_subplot(gs[0, 2])
    for label, X_data, color in [("Autonomous", X_auto, PAL["blue"]),
                                  ("Stimulated", X_stim, PAL["red"])]:
        psds = [welch(X_data[:, i], nperseg=min(128, len(X_data) // 2))[1] for i in range(N)]
        f = welch(X_data[:, 0], nperseg=min(128, len(X_data) // 2))[0]
        ax.semilogy(f, np.mean(psds, axis=0), label=label, color=color)
    ax.set_xlabel("Frequency"); ax.set_ylabel("PSD")
    ax.set_title("(C) Power spectrum", fontweight="bold"); ax.legend(fontsize=9)

    # Row 2: Per-node variance + Error decomposition + True vs estimated
    ax = fig.add_subplot(gs[1, 0])
    vars_auto = np.var(X_auto, axis=0)
    bar_colors = [C_CPG if cpg_mask[i] else C_NONCPG for i in range(N)]
    ax.bar(range(N), vars_auto, color=bar_colors, alpha=0.85, edgecolor="#333333", linewidth=0.5)
    ax.axhline(np.median(vars_auto), color="gray", ls="--", lw=1.5, label="Median")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=C_CPG, label="CPG"),
                       Patch(facecolor=C_NONCPG, label="Non-CPG")],
              fontsize=8, loc="upper right")
    ax.set_xlabel("Neuron index"); ax.set_ylabel("Activity variance")
    ax.set_xticks(range(N))
    ax.set_title("(D) Per-node variance", fontweight="bold")

    # (E) Error decomposition
    np.random.seed(42); torch.manual_seed(42)
    ds = create_multinetwork_dataset(50, 1000, N, 5, 10, 5, False, 1.0, phi, True, True)
    est = estimate_connectivity_weights(N, ds)
    terms = projected_error_decomposition(est)
    total = est["approx_W"] - est["true_W"]
    np.testing.assert_allclose(sum(terms), total, atol=1e-10)
    ax = fig.add_subplot(gs[1, 1])
    vals = [np.linalg.norm(term, "fro") / N for term in (*terms, total)]
    ax.bar(["Model", "Input", "Pooling", "Projection", "Total"],
           vals, color=[PAL["blue"], PAL["red"], PAL["cyan"], PAL["green"], PAL["purple"]], alpha=0.85)
    for j, v in enumerate(vals):
        ax.text(j, v + 0.002, f"{v:.3f}", ha="center", fontsize=17, fontweight="bold")
    ax.tick_params(axis="x", labelsize=17, labelrotation=90)
    ax.set_ylim(0, max(vals) * 1.25)
    ax.set_ylabel("$\\|\\cdot\\|_F / N$")
    ax.set_title("(E) Error components (norms do not add)", fontweight="bold", fontsize=10)

    # (F) True vs estimated weights
    ax = fig.add_subplot(gs[1, 2])
    _, grn = projected_gradient_causal(est["cov_x"], est["cov_dtx"])
    tf, ef = est["true_W"].flatten(), grn.flatten()
    ax.scatter(tf, ef, s=5, alpha=0.4, color=PAL["green"])
    ax.plot([0, tf.max()], [0, tf.max()], "k--", lw=1)
    r = np.corrcoef(tf, ef)[0, 1]
    ax.set_xlabel("True $W_{ij}$"); ax.set_ylabel("Estimated $\\hat{W}_{ij}$")
    ax.set_title(f"(F) True vs estimated (r={r:.3f})", fontweight="bold")

    save_sized_figure(output_path, (947.919, 598.450))
    plt.close()
    offdiag = ~np.eye(N, dtype=bool)
    print(f"  Saved: {output_path} (refined r={r:.9f}, all entries)")
    for label, mask in (("all entries", np.ones((N, N), dtype=bool)),
                        ("off-diagonal", offdiag)):
        norms = [np.linalg.norm(term[mask]) / N for term in (*terms, total)]
        print(f"  {label}: model, input, pooling, projection, total = "
              + ", ".join(f"{value:.9f}" for value in norms)
              + f"; input/model={norms[1]/norms[0]:.9f}")
    print(f"  10-of-15 relative unprojected-error residual: "
          f"{np.linalg.norm(terms[2]) / np.linalg.norm(est["cov_dtx"] @ np.linalg.pinv(est["cov_x"]) - est["true_W"]):.9g}")



def main():
    """Regenerate all included figures from saved results and fixed-seed simulations."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    e1 = load_results(RESULTS_DIR / "E1_baseline.json")
    e2 = load_results(RESULTS_DIR / "E2_granger.json")
    e3 = load_results(RESULTS_DIR / "E3_stimulation.json")
    e4 = load_results(RESULTS_DIR / "E4_sparsity.json")
    e5 = load_results(RESULTS_DIR / "E5_nonlinearity.json")
    e6 = load_results(RESULTS_DIR / "E6_oracle_crossover.json")
    e7 = load_results(RESULTS_DIR / "E7_stim_fraction.json")

    generate_problem_schematic(FIGURES_DIR / "fig1_problem_schematic.pdf")
    plot_operating_regime(e1, e3, e4, FIGURES_DIR / "fig2_operating_regime.pdf")
    plot_granger_compact(e2, FIGURES_DIR / "fig3_granger_compact.pdf")
    plot_granger_comparison(e2, FIGURES_DIR / "fig3_granger_refinement.pdf")
    plot_robustness_oracle(e5, e6, e7, FIGURES_DIR / "fig4_robustness_oracle.pdf")
    plot_oracle_crossover(e6, FIGURES_DIR / "fig7_oracle_comparison.pdf")
    generate_fig9_dynamics(FIGURES_DIR / "fig9_dynamics.pdf")
    plot_misregistration(RESULTS_DIR / "E9_misregistration.json", FIGURES_DIR / "fig10_misreg.pdf")
    with (Path(__file__).resolve().parents[1] / "theory/coverage_fractions.csv").open() as stream:
        rows = [{key: float(value) if key == "fraction" else int(value)
                 for key, value in row.items()} for row in csv.DictReader(stream)]
    plot_coverage(rows, FIGURES_DIR / "fig11_coverage.pdf")


if __name__ == "__main__":
    main()
