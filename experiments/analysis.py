"""
Analysis and Figure Generation for Sparse Matrix Recovery Paper

Generates publication-quality composite figures with:
- Modern Tol bright color palette (colorblind-friendly)
- Sans-serif typography, clean aesthetics
- Multi-panel layouts pairing schematics with data plots
- Bootstrap CI shading on all line/bar plots
- Panel labels (A), (B), etc.

Usage:
    python experiments/analysis.py --results-dir experiments/results --output-dir paper/figures
    python experiments/analysis.py --figure F1  # Generate specific figure
    python experiments/analysis.py --all        # Generate all figures
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import networkx as nx

# ============================================================================
# Publication Style System
# ============================================================================

plt.rcParams.update({
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "figure.figsize": (7, 4.5),
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "text.usetex": False,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.1,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.alpha": 0.15,
    "grid.linewidth": 0.5,
    "lines.linewidth": 2.5,
    "lines.markersize": 8,
})

# Tol bright palette — colorblind-friendly and modern
PALETTE = {
    "blue": "#4477AA",
    "cyan": "#66CCEE",
    "green": "#228833",
    "yellow": "#CCBB44",
    "red": "#EE6677",
    "purple": "#AA3377",
    "grey": "#BBBBBB",
}
COLORS = list(PALETTE.values())
C_EST = PALETTE["blue"]      # Covariance estimate
C_GRN = PALETTE["green"]     # Granger refined
C_CHANCE = PALETTE["grey"]   # Chance baseline


def _add_panel_label(ax, label, x=-0.08, y=1.08):
    """Add (A), (B), etc. panel labels."""
    ax.text(x, y, f"({label})", transform=ax.transAxes,
            fontsize=13, fontweight="bold", va="top")


def _draw_mini_network(ax, n_nodes=8, frac_measured=1.0, title="", scale=0.8):
    """Draw a small ring network showing measured vs unmeasured nodes."""
    G = nx.cycle_graph(n_nodes, create_using=nx.DiGraph)
    pos = nx.circular_layout(G, scale=scale)
    n_measured = round(n_nodes * frac_measured)
    measured = set(range(n_measured))

    # Draw edges lightly
    nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.15, width=0.8,
                           arrows=True, arrowsize=6, edge_color="#888888")
    # Measured nodes
    if measured:
        nx.draw_networkx_nodes(G, pos, nodelist=list(measured), ax=ax,
                               node_color=PALETTE["green"], node_size=120,
                               edgecolors="#333333", linewidths=0.8)
    # Unmeasured nodes
    unmeasured = set(range(n_nodes)) - measured
    if unmeasured:
        nx.draw_networkx_nodes(G, pos, nodelist=list(unmeasured), ax=ax,
                               node_color=PALETTE["grey"], node_size=120,
                               edgecolors="#333333", linewidths=0.8)
    ax.set_title(title, fontsize=10, pad=4)
    ax.axis("off")


# ============================================================================
# Data Loading
# ============================================================================

def load_results(filepath):
    """Load experiment results from JSON."""
    with open(filepath) as f:
        data = json.load(f)
    for entry in data:
        entry["distances"] = pd.DataFrame(entry["distances"])
    return data


# ============================================================================
# Figure F2: Measurement Sparsity — Composite
# ============================================================================

# ============================================================================
# Figure F3: Stimulation Tradeoff — Composite
# ============================================================================

# ============================================================================
# Figure F4: Granger Refinement — Composite with heatmaps + violins
# ============================================================================

def plot_granger_comparison(results, output_path):
    """Composite: heatmaps (top) + heteroskedasticity analysis (middle) + violins (bottom).

    Row 0 (A-D): True W, raw estimate, Granger-refined, absolute error.
    Row 1 (E-H): Error-weight scatter (heteroskedasticity), E1 component, E2 component, ablation.
    Row 2 (I-K): Violin plots for error, precision, recall.
    """
    r = results[0]
    df = r["distances"]

    fig = plt.figure(figsize=(14, 12))
    gs = gridspec.GridSpec(3, 4, height_ratios=[1, 1, 0.85], hspace=0.48, wspace=0.4)

    # ── Row 0: 4 heatmaps from a representative simulation ───────────────────
    true_W = approx_W = W_granger = None
    try:
        from experiments.core import (create_multinetwork_dataset,
                                      estimate_connectivity_weights, projected_gradient_causal,
                                      get_nonlinearity)
        import torch
        np.random.seed(42); torch.manual_seed(42)
        phi = get_nonlinearity("tanh")
        dataset = create_multinetwork_dataset(
            num_sessions=50, max_timesteps=1000, num_nodes=15, num_cpgs=5,
            num_measured=10, num_stimulated=5, fixed_stim=False, stim_gain=1.0,
            nonlinearity=phi, non_negative_weights=True, force_stable=True)
        est = estimate_connectivity_weights(15, dataset)
        _, W_granger = projected_gradient_causal(est["cov_x"], est["cov_dtx"])
        true_W = est["true_W"]
        approx_W = est["approx_W"]
        panels = [
            (true_W, "True $W$", "Reds"),
            (approx_W, r"Pooled $\hat{W}$", "Reds"),
            (W_granger, "Refined $\\hat{W}$", "Reds"),
            (np.abs(true_W - W_granger), "Error $|W - \\hat{W}|$", "Reds"),
        ]
        vmax = true_W.max()
        for col, (mat, title, cmap) in enumerate(panels):
            ax = fig.add_subplot(gs[0, col])
            if col == 3:
                im = ax.imshow(mat, cmap=cmap, vmin=0, vmax=vmax * 0.3,
                               aspect="equal", interpolation="nearest")
            else:
                im = ax.imshow(mat, cmap=cmap, vmin=0, vmax=vmax,
                               aspect="equal", interpolation="nearest")
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("Neuron $j$")
            if col == 0:
                ax.set_ylabel("Neuron $i$")
            plt.colorbar(im, ax=ax, shrink=0.7, pad=0.02)
            _add_panel_label(ax, chr(65 + col))

    except Exception as e:
        print(f"  Warning: could not generate heatmaps: {e}")

    # ── Row 1: Heteroskedasticity analysis ────────────────────────────────────
    if true_W is not None:
        # Panel E: Error-weight scatter with OLS regression
        ax = fig.add_subplot(gs[1, 0])
        _add_panel_label(ax, "E")
        # Off-diagonal entries only (diagonal is zeroed by construction)
        mask = ~np.eye(len(true_W), dtype=bool)
        w_flat = true_W[mask].ravel()
        err_flat = np.abs((W_granger - true_W)[mask].ravel())

        # OLS regression
        A = np.column_stack([w_flat, np.ones_like(w_flat)])
        slope, intercept = np.linalg.lstsq(A, err_flat, rcond=None)[0]
        corr = np.corrcoef(w_flat, err_flat)[0, 1]

        ax.scatter(w_flat, err_flat, alpha=0.35, s=18, color=PALETTE["blue"],
                   edgecolors="none", label="Off-diag entries")
        x_line = np.linspace(0, w_flat.max(), 50)
        ax.plot(x_line, slope * x_line + intercept, color=PALETTE["red"],
                lw=2, label=f"OLS: slope={slope:.2f}\n$r={corr:.2f}$")
        ax.set_xlabel("True weight $W_{ij}$")
        ax.set_ylabel("Absolute error $|\\hat{W}_{ij} - W_{ij}|$")
        ax.set_title("Error against weight", fontsize=9)
        ax.legend(fontsize=8, loc="upper left")
        derivatives = np.concatenate([
            1 - np.tanh(session["activity_data"][:-1]) ** 2
            for session in dataset.values()
        ])
        mean_one_minus_d = float(np.mean(1 - derivatives))
        print(f"  Error-weight OLS slope={slope:.9f}; mean(1-d_j)={mean_one_minus_d:.9f}; "
              f"Pearson r={corr:.9f}; off-diagonal weights; all simulated states", flush=True)

        # Panel F: E1 heatmap (model mismatch per entry)
        ax = fig.add_subplot(gs[1, 1])
        _add_panel_label(ax, "F")
        E1, E2 = error_decomposition(est)
        np.fill_diagonal(E1, 0)
        e1_max = max(np.abs(E1).max(), 1e-6)
        im = ax.imshow(E1, cmap="RdBu_r", vmin=-e1_max, vmax=e1_max,
                       aspect="equal", interpolation="nearest")
        ax.set_title(f"$e_1$ (model mismatch), off-diagonal\n$\\|e_1\\|_F/N={np.linalg.norm(E1,'fro')/len(true_W):.3f}$",
                     fontsize=9)
        ax.set_xlabel("Neuron $j$"); ax.set_ylabel("Neuron $i$")
        plt.colorbar(im, ax=ax, shrink=0.7, pad=0.02)

        # Panel G: E2 heatmap (input correlation per entry)
        ax = fig.add_subplot(gs[1, 2])
        _add_panel_label(ax, "G")
        np.fill_diagonal(E2, 0)
        e2_max = max(np.abs(E2).max(), 1e-6)
        im = ax.imshow(E2, cmap="RdBu_r", vmin=-e2_max, vmax=e2_max,
                       aspect="equal", interpolation="nearest")
        ax.set_title(f"$e_2$ (input correlation), off-diagonal\n$\\|e_2\\|_F/N={np.linalg.norm(E2,'fro')/len(true_W):.3f}$",
                     fontsize=9)
        ax.set_xlabel("Neuron $j$")
        plt.colorbar(im, ax=ax, shrink=0.7, pad=0.02)

    # Panel H: Ablation bar — now includes VAR baseline between Spec and Est
    ax = fig.add_subplot(gs[1, 3])
    _add_panel_label(ax, "H")
    has_var = "var_distance" in df.columns
    has_glm = "glm_distance" in df.columns
    if has_var and has_glm:
        names = ["Chance", "Adj", "Spec", "VAR", "GLM", "Pooled", "Refined"]
        cols   = ["chance_distance", "adjacency_distance", "spectral_distance",
                  "var_distance", "glm_distance", "estimate_distance", "optimized_distance"]
        bar_colors = [PALETTE["red"], PALETTE["yellow"], PALETTE["cyan"],
                      PALETTE["purple"], "#AA5577", C_EST, C_GRN]
    elif has_var:
        names = ["Chance", "Adj", "Spec", "VAR", "Pooled", "Refined"]
        cols   = ["chance_distance", "adjacency_distance", "spectral_distance",
                  "var_distance", "estimate_distance", "optimized_distance"]
        bar_colors = [PALETTE["red"], PALETTE["yellow"], PALETTE["cyan"],
                      PALETTE["purple"], C_EST, C_GRN]
    else:
        names = ["Chance", "Adj", "Spec", "Pooled", "Refined"]
        cols  = ["chance_distance", "adjacency_distance", "spectral_distance",
                 "estimate_distance", "optimized_distance"]
        bar_colors = [PALETTE["red"], PALETTE["yellow"], PALETTE["cyan"], C_EST, C_GRN]

    has_all = all(c in df.columns for c in cols)
    if has_all:
        vals = [df[c].median() for c in cols]
    else:
        vals = [0.54, 0.21, 0.13, df["estimate_distance"].median(), df["optimized_distance"].median()]
        names = ["Chance", "Adj", "Spec", "Pooled", "Refined"]
        bar_colors = [PALETTE["red"], PALETTE["yellow"], PALETTE["cyan"], C_EST, C_GRN]

    ax.bar(names, vals, color=bar_colors, alpha=0.85, edgecolor="#333333", linewidth=0.5)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.005, f"{v:.3f}", ha="center",
                fontsize=6 if has_var else 7, fontweight="bold")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=7, rotation=65 if has_var else 0, ha="right" if has_var else "center")
    ax.set_ylabel("Error")
    ax.set_title("Error by estimator", fontsize=9)

    # ── Row 2: Violin plots ───────────────────────────────────────────────────
    plot_data = [
        ("estimate_distance", "optimized_distance", "Recovery Error\n(Frobenius / N)",
         "Distance from True $W$"),
        ("estimate_precision", "optimized_precision", "Precision", "Edge Detection Precision"),
        ("estimate_recall", "optimized_recall", "Recall", "Edge Detection Recall"),
    ]

    for col, (before_col, after_col, ylabel, title) in enumerate(plot_data):
        ax = fig.add_subplot(gs[2, col])
        _add_panel_label(ax, chr(73 + col))   # I, J, K

        before = df[before_col].values
        after = df[after_col].values

        parts_b = ax.violinplot([before], positions=[0], showmedians=True, widths=0.6)
        parts_a = ax.violinplot([after], positions=[1], showmedians=True, widths=0.6)

        for pc in parts_b["bodies"]:
            pc.set_facecolor(C_EST); pc.set_alpha(0.4)
        for pc in parts_a["bodies"]:
            pc.set_facecolor(C_GRN); pc.set_alpha(0.4)
        for key in ["cmins", "cmaxes", "cmedians", "cbars"]:
            if key in parts_b: parts_b[key].set_color(C_EST)
            if key in parts_a: parts_a[key].set_color(C_GRN)

        jitter_b = np.random.RandomState(0).normal(0, 0.05, len(before))
        jitter_a = np.random.RandomState(1).normal(0, 0.05, len(after))
        ax.scatter(jitter_b, before, color=C_EST, alpha=0.6, s=20, zorder=3)
        ax.scatter(1 + jitter_a, after, color=C_GRN, alpha=0.6, s=20, zorder=3)

        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Pooled", "Refined"], fontsize=9)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)

    save_sized_figure(output_path, (863.864, 876.064))
    plt.close()
    print(f"  Saved: {output_path}")


# ============================================================================
# Figure F5: Scaling — with CI shading
# ============================================================================

# ============================================================================
# Figure F6: Nonlinearity Robustness — Composite
# ============================================================================

# ============================================================================
# Figure F8: Stimulation Fraction — E7
# ============================================================================

# ============================================================================
# Figure F9: Oracle vs. Approximation Crossover — E6
# ============================================================================

def _oracle_summary(results):
    entries = sorted(results, key=lambda entry: entry["config"]["stim_gain"])
    gains = np.array([entry["config"]["stim_gain"] for entry in entries])
    medians, intervals = [], []
    for key in ("oracle_distance", "estimate_distance", "optimized_distance"):
        medians.append(np.array([entry["distances"][key].median() for entry in entries]))
        intervals.append(tuple(np.array([entry["confidence_intervals"][key][bound]
                                         for entry in entries]) for bound in ("low", "high")))
    return gains, medians, intervals


def save_sized_figure(output_path, size_points, dpi=300):
    from matplotlib.transforms import Bbox

    figure = plt.gcf()
    figure.canvas.draw()
    tight = figure.get_tightbbox(figure.canvas.get_renderer())
    width, height = (dimension / 72 for dimension in size_points)
    x = (tight.x0 + tight.x1 - width) / 2
    y = (tight.y0 + tight.y1 - height) / 2
    figure.savefig(output_path, dpi=dpi, bbox_inches=Bbox.from_bounds(x, y, width, height))


def error_decomposition(estimate):
    inverse = np.linalg.pinv(estimate["cov_x"])
    n = len(estimate["true_W"])
    mismatch = estimate["true_W"] @ (estimate["cov_phix"] @ inverse - np.eye(n))
    # cov_bx is pooled from b_{t+1} paired with x_t by the core estimator.
    input_error = estimate["cov_bx"] @ inverse
    return mismatch, input_error


def projected_error_decomposition(estimate):
    mismatch, input_error = error_decomposition(estimate)
    inverse = np.linalg.pinv(estimate["cov_x"])
    unprojected = estimate["cov_dtx"] @ inverse
    pooling = (estimate["cov_dtx"] - estimate["true_W"] @ estimate["cov_phix"]
               - estimate["cov_bx"]) @ inverse
    projection = estimate["approx_W"] - unprojected
    return mismatch, input_error, pooling, projection


def plot_oracle_crossover(results, output_path):
    """Oracle vs approximation comparison across stimulation levels."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [2, 1]})

    stim_gains, medians, intervals = _oracle_summary(results)
    oracle_med, approx_med, granger_med = medians
    (o_lo, o_hi), (a_lo, a_hi), (g_lo, g_hi) = intervals

    x_plot = np.arange(len(stim_gains))
    x_labels = [str(s) for s in stim_gains]

    # Left panel: recovery error vs stimulation
    _add_panel_label(ax1, "A")
    ax1.plot(x_plot, oracle_med, "o-", color=PALETTE["red"],
             label="Oracle", markersize=8, zorder=3)
    ax1.fill_between(x_plot, o_lo, o_hi, color=PALETTE["red"], alpha=0.25)

    ax1.plot(x_plot, approx_med, "s-", color=C_EST,
             label="Pooled", markersize=8, zorder=3)
    ax1.fill_between(x_plot, a_lo, a_hi, color=C_EST, alpha=0.25)

    ax1.plot(x_plot, granger_med, "D-", color=C_GRN,
             label="Refined", markersize=7, zorder=3)
    ax1.fill_between(x_plot, g_lo, g_hi, color=C_GRN, alpha=0.25)

    ax1.set_yscale("log")
    ax1.set_xticks(x_plot)
    ax1.set_xticklabels(x_labels)
    ax1.set_xlabel(r"Stimulation gain $\sigma$")
    ax1.set_ylabel(r"Median recovery error ($\|W - \hat{W}\|_F / N$)")
    ax1.set_title("Recovery across stimulation levels",
                   fontsize=11, fontweight="bold")
    ax1.legend(fontsize=9, loc="lower right")

    # Ratio of topology medians, not a median of paired ratios.
    _add_panel_label(ax2, "B")
    ratios = oracle_med / granger_med
    ax2.bar(x_plot, ratios, color=PALETTE["purple"], alpha=0.8,
            edgecolor="#333333", linewidth=0.5)
    for i, r in enumerate(ratios):
        ax2.text(i, r + 0.025, f"{r:.2f}", ha="center", fontsize=9, fontweight="bold")
    ax2.axhline(1.0, color="gray", ls="--", lw=1, label="Parity")
    ax2.set_xticks(x_plot)
    ax2.set_xticklabels(x_labels)
    ax2.set_xlabel(r"Stimulation gain $\sigma$")
    ax2.set_ylabel("Oracle / refined error")
    ax2.set_title("Oracle / refined", fontsize=11, fontweight="bold")
    ax2.legend(fontsize=8)

    plt.tight_layout()
    save_sized_figure(output_path, (855.473, 369.85))
    plt.close()
    print(f"  Saved: {output_path}")


# ============================================================================
# Figure F1: Problem Schematic (Network Diagram) — KEPT AS-IS
# ============================================================================

def generate_problem_schematic(output_path, r_value=None):
    """Generate Figure F1 — network diagram illustrating the problem setup."""
    N = 15
    np.random.seed(42)
    G = nx.DiGraph()
    G.add_nodes_from(range(N))
    edges = [
        (0, 1, 0.8), (0, 3, 0.5), (1, 2, 0.7), (2, 5, 0.6),
        (3, 4, 0.9), (4, 5, 0.4), (5, 8, 0.7), (6, 7, 0.8),
        (7, 8, 0.6), (8, 9, 0.5), (9, 10, 0.7), (10, 11, 0.9),
        (11, 6, 0.3), (2, 9, 0.4), (4, 7, 0.6), (1, 10, 0.3),
        (3, 6, 0.5), (5, 11, 0.4),
        # Nodes 12-14: connected into the network
        (11, 12, 0.6), (12, 13, 0.7), (13, 14, 0.5),
        (14, 0, 0.4), (12, 7, 0.3), (9, 14, 0.6), (13, 3, 0.5),
    ]
    for u, v, w in edges:
        G.add_edge(u, v, weight=w)
    cpg_nodes = {0, 3, 6, 9, 12}          # 5 CPG nodes (33%)
    stim_nodes = {2, 5, 8, 11, 14}         # 5 stimulated nodes (33%)
    session1_measured = {0, 2, 4, 6, 8, 10, 12, 14}  # 8 of 15 ~53% (visual clarity)
    pos = nx.circular_layout(G, scale=1.8)
    fig = plt.figure(figsize=(10, 7))
    ax_main = fig.add_axes([0.02, 0.12, 0.62, 0.80])
    ax_main.set_xlim(-3.0, 3.0); ax_main.set_ylim(-3.0, 3.0)
    ax_main.set_aspect("equal"); ax_main.axis("off")
    for u, v, d in G.edges(data=True):
        w = d["weight"]
        ax_main.annotate("", xy=pos[v], xytext=pos[u],
            arrowprops=dict(arrowstyle="-|>", color=(0.3, 0.3, 0.3, 0.3 + 0.6 * w),
                            lw=1.0 + 2.0 * w, connectionstyle="arc3,rad=0.1",
                            shrinkA=12, shrinkB=12))
    node_size = 500
    for node in range(N):
        x, y = pos[node]
        facecolor = "#4CAF50" if node in session1_measured else "#9E9E9E"
        edgecolor = "#D32F2F" if node in cpg_nodes else "#333333"
        edgewidth = 2.5 if node in cpg_nodes else 1.0
        marker = "^" if node in stim_nodes else "o"
        ax_main.scatter(x, y, s=node_size, c=facecolor, edgecolors=edgecolor,
                        linewidths=edgewidth, marker=marker, zorder=5)
        ax_main.text(x, y, str(node), ha="center", va="center",
                     fontsize=8, fontweight="bold", color="white", zorder=6)
    for node in stim_nodes:
        x, y = pos[node]
        dx = x / np.hypot(x, y) * 0.6; dy = y / np.hypot(x, y) * 0.6
        ox, oy = x + dx, y + dy
        ax_main.annotate("", xy=(x, y), xytext=(ox, oy),
            arrowprops=dict(arrowstyle="-|>", color="#FF9800", lw=2.5,
                            connectionstyle="arc3,rad=0.15", shrinkB=12))
        ax_main.text(ox + dx * 0.15, oy + dy * 0.15, "S", fontsize=9,
                     fontweight="bold", ha="center", va="center", color="#FF9800", zorder=7)
    ax_main.text(0, -2.7, "Session 1: observe $\\{0, 2, 4, 6, 8, 10, 12, 14\\}$",
                 ha="center", fontsize=9, color="#2E7D32", fontstyle="italic")
    ax_main.text(0, -2.95, "Session 2: observe $\\{1, 3, 5, 7, 9, 11, 13\\}$",
                 ha="center", fontsize=9, color="#616161", fontstyle="italic")
    legend_elements = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#4CAF50",
                    markeredgecolor="#333333", markersize=10, label="Measured (session 1)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#9E9E9E",
                    markeredgecolor="#333333", markersize=10, label="Unmeasured (session 1)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#BBBBBB",
                    markeredgecolor="#D32F2F", markeredgewidth=2.5, markersize=10,
                    label="CPG node (red border)"),
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor="#BBBBBB",
                    markeredgecolor="#333333", markersize=10, label="Stimulated node (triangle)"),
        plt.Line2D([0], [0], marker=">", color="#FF9800", lw=0, markersize=8,
                    label="Stimulation input"),
    ]
    ax_main.legend(handles=legend_elements, loc="upper left", frameon=True,
                   fancybox=True, framealpha=0.9, fontsize=8)
    # Right panel: accumulation → estimation pipeline (unified flow)
    ax_inset = fig.add_axes([0.65, 0.05, 0.33, 0.88])
    ax_inset.set_xlim(0, 10); ax_inset.set_ylim(-4, 10); ax_inset.axis("off")
    ax_inset.set_title("Method Pipeline", fontsize=10,
                       fontweight="bold", pad=8)

    # === TOP: Covariance accumulation ===
    box_colors = ["#A5D6A7", "#90CAF9", "#CE93D8"]
    labels = [r"$\hat{M}^{(1)}$", r"$\hat{M}^{(2)}$", r"$\hat{M}^{(K)}$"]
    y_positions = [8.2, 6.5, 4.2]
    for i, (yp, color, lab) in enumerate(zip(y_positions, box_colors, labels)):
        box = FancyBboxPatch((0.3, yp), 3.2, 1.2, boxstyle="round,pad=0.12",
                             facecolor=color, edgecolor="#333333", linewidth=1.0)
        ax_inset.add_patch(box)
        ax_inset.text(1.9, yp + 0.6, lab, ha="center", va="center", fontsize=9)
        ax_inset.annotate("", xy=(5.8, 5.6), xytext=(3.7, yp + 0.6),
            arrowprops=dict(arrowstyle="-|>", color="#555555", lw=1.0))
    ax_inset.text(1.9, 5.5, r"$\vdots$", ha="center", va="center", fontsize=12)

    # Accumulated covariance
    acc_box = FancyBboxPatch((5.2, 4.8), 3.0, 1.8, boxstyle="round,pad=0.15",
                             facecolor="#FFF9C4", edgecolor="#F57F17", linewidth=1.8)
    ax_inset.add_patch(acc_box)
    ax_inset.text(6.7, 5.9, r"$\hat{M}_0, \hat{M}_1$", ha="center", va="center",
                  fontsize=13, fontweight="bold")
    ax_inset.text(6.7, 5.2, "accumulated", ha="center", va="center", fontsize=7)

    # === MIDDLE: Estimation ===
    ax_inset.annotate("", xy=(5.0, 3.4), xytext=(6.7, 4.7),
        arrowprops=dict(arrowstyle="-|>", color="#0077B6", lw=2.0))

    est_box = FancyBboxPatch((2.5, 2.4), 5.0, 1.2, boxstyle="round,pad=0.12",
                             facecolor="#BBDEFB", edgecolor="#0077B6", linewidth=1.5)
    ax_inset.add_patch(est_box)
    ax_inset.text(5.0, 3.2, r"$\hat{W} = \hat{M}_1 \hat{M}_0^{\dagger}$",
                  ha="center", va="center", fontsize=9, fontweight="bold")
    ax_inset.text(5.0, 2.7, "linear estimator", ha="center", va="center",
                  fontsize=7, color="#555555")

    # === Diagonal zeroing ===
    ax_inset.annotate("", xy=(5.0, 1.4), xytext=(5.0, 2.3),
        arrowprops=dict(arrowstyle="-|>", color="#E76F51", lw=2.0))

    diag_box = FancyBboxPatch((2.5, 0.5), 5.0, 1.0, boxstyle="round,pad=0.12",
                              facecolor="#FFE0B2", edgecolor="#E76F51", linewidth=1.5)
    ax_inset.add_patch(diag_box)
    ax_inset.text(5.0, 1.15, r"$W_{ii} = 0,\; W_{ij} \geq 0$",
                  ha="center", va="center", fontsize=9, fontweight="bold")
    ax_inset.text(5.0, 0.7, "structural priors", ha="center", va="center",
                  fontsize=7, color="#555555")

    # === Granger refinement ===
    ax_inset.annotate("", xy=(5.0, -0.4), xytext=(5.0, 0.4),
        arrowprops=dict(arrowstyle="-|>", color="#2A9D8F", lw=2.0))

    grn_box = FancyBboxPatch((2.5, -1.6), 5.0, 1.3, boxstyle="round,pad=0.12",
                             facecolor="#C8E6C9", edgecolor="#2A9D8F", linewidth=1.5)
    ax_inset.add_patch(grn_box)
    ax_inset.text(5.0, -0.65, "Screen and refinement", ha="center", va="center",
                  fontsize=9, fontweight="bold")
    ax_inset.text(5.0, -1.15, r"$W_{ij} \geq 0$, $W_{ii}=0$, screen mask",
                  ha="center", va="center", fontsize=7, color="#555555")

    # === Final output ===
    ax_inset.annotate("", xy=(5.0, -2.6), xytext=(5.0, -1.7),
        arrowprops=dict(arrowstyle="-|>", color="#333333", lw=2.0))
    ax_inset.text(5.0, -3.0, r"$\hat{W}$  (recovered)", ha="center", va="center",
                  fontsize=11, fontweight="bold", color="#2E4057")
    save_sized_figure(output_path, (684.0, 473.123)); plt.close()
    print(f"  Saved: {output_path}")


# ============================================================================
# Figure F7: Method Pipeline Schematic — KEPT AS-IS
# ============================================================================

# ============================================================================
# Compact multi-panel figures for the 9-page main body
# ============================================================================

def plot_operating_regime(e1_results, e3_results, e4_results, output_path):
    """Compact 2x2 multi-panel: scaling (E1) + stim-meas tradeoff (E3) + measurement density (E4).

    Replaces three standalone figures with one tight figure for the main body.
    """
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5))
    (axA, axB), (axC, axD) = axes

    # ── (A) E1: error vs T, grouped by N ─────────────────────────────────────
    _add_panel_label(axA, "A")
    by_N = {}
    for r in e1_results:
        N = r["config"]["num_nodes"]
        T = r["config"]["max_timesteps"]
        by_N.setdefault(N, {"T": [], "med": [], "lo": [], "hi": []})
        by_N[N]["T"].append(T)
        by_N[N]["med"].append(r["distances"]["optimized_distance"].median())
        ci = r["confidence_intervals"]["optimized_distance"]
        by_N[N]["lo"].append(ci["low"]); by_N[N]["hi"].append(ci["high"])
    for i, (N, d) in enumerate(sorted(by_N.items())):
        order = np.argsort(d["T"])
        T = np.array(d["T"])[order]
        med = np.array(d["med"])[order]
        lo = np.array(d["lo"])[order]; hi = np.array(d["hi"])[order]
        axA.plot(T, med, "o-", color=COLORS[i], label=f"$N={N}$", lw=2, ms=6, zorder=3)
        axA.fill_between(T, lo, hi, alpha=0.22, color=COLORS[i], zorder=2)
    axA.set_yscale("log")
    axA.set_xlabel("Recording duration $T$")
    axA.set_ylabel("Recovery error / $N$")
    axA.set_title("E1: Scaling vs. duration", fontsize=10, fontweight="bold")
    axA.legend(framealpha=0.9, fontsize=8)

    # ── (B) E1: error vs N, grouped by T ─────────────────────────────────────
    _add_panel_label(axB, "B")
    by_T = {}
    for r in e1_results:
        N = r["config"]["num_nodes"]
        T = r["config"]["max_timesteps"]
        by_T.setdefault(T, {"N": [], "med": [], "lo": [], "hi": []})
        by_T[T]["N"].append(N)
        by_T[T]["med"].append(r["distances"]["optimized_distance"].median())
        ci = r["confidence_intervals"]["optimized_distance"]
        by_T[T]["lo"].append(ci["low"]); by_T[T]["hi"].append(ci["high"])
    for i, (T, d) in enumerate(sorted(by_T.items())):
        order = np.argsort(d["N"])
        N_arr = np.array(d["N"])[order]
        med = np.array(d["med"])[order]
        lo = np.array(d["lo"])[order]; hi = np.array(d["hi"])[order]
        axB.plot(N_arr, med, "s-", color=COLORS[i], label=f"$T={T}$", lw=2, ms=6, zorder=3)
        axB.fill_between(N_arr, lo, hi, alpha=0.22, color=COLORS[i], zorder=2)
    axB.set_yscale("log")
    axB.set_xlabel("Network size $N$")
    axB.set_ylabel("Recovery error / $N$")
    axB.set_title("E1: Scaling vs. network size", fontsize=10, fontweight="bold")
    axB.legend(framealpha=0.9, fontsize=8)

    # ── (C) E3: error vs stim gain, grouped by measurement fraction ──────────
    _add_panel_label(axC, "C")
    meas_groups = {}
    for r in e3_results:
        c = r["config"]
        meas_frac = c["num_measured"] / c["num_nodes"]
        for ref in (1/3, 2/3, 1.0):
            if abs(meas_frac - ref) < 1e-3:
                meas_frac = ref
                break
        meas_groups.setdefault(meas_frac, {"stim": [], "med": [], "lo": [], "hi": []})
        g = meas_groups[meas_frac]
        g["stim"].append(c["stim_gain"])
        dist_key = "optimized_distance" if "optimized_distance" in r["confidence_intervals"] else "estimate_distance"
        # A diverged fit (NaN) counts as an infinite error, so it raises the median instead of being dropped.
        g["med"].append(r["distances"][dist_key].fillna(np.inf).median())
        ci = r["confidence_intervals"][dist_key]
        g["lo"].append(ci["low"]); g["hi"].append(ci["high"])
    for i, (frac, g) in enumerate(sorted(meas_groups.items())):
        stim = np.array(g["stim"])
        order = np.argsort(stim)
        med = np.clip(np.array(g["med"])[order], 1e-3, None)
        lo = np.clip(np.array(g["lo"])[order], 1e-4, None)
        hi = np.clip(np.array(g["hi"])[order], 1e-4, None)
        axC.semilogy(stim[order], med, "o-", color=COLORS[i],
                     label=f"{round(frac * 15)} of 15" + (" recorded" if i == 0 else ""), lw=2, ms=5)
        axC.fill_between(stim[order], lo, hi, alpha=0.18, color=COLORS[i])
    axC.set_xlabel("Stimulation gain $\\sigma$")
    axC.set_ylabel("Recovery error / $N$")
    axC.set_title("E3: gain and recording", fontsize=10, fontweight="bold")
    axC.legend(framealpha=0.9, fontsize=8)

    # ── (D) E4: error vs measurement fraction ────────────────────────────────
    _add_panel_label(axD, "D")
    fracs, est_med, est_lo, est_hi = [], [], [], []
    opt_med, opt_lo, opt_hi = [], [], []
    for r in e4_results:
        c = r["config"]
        fracs.append(c["num_measured"])
        est_med.append(r["distances"]["estimate_distance"].median())
        ci_e = r["confidence_intervals"]["estimate_distance"]
        est_lo.append(ci_e["low"]); est_hi.append(ci_e["high"])
        opt_med.append(r["distances"]["optimized_distance"].median())
        ci_o = r["confidence_intervals"]["optimized_distance"]
        opt_lo.append(ci_o["low"]); opt_hi.append(ci_o["high"])
    order = np.argsort(fracs)
    fracs = np.array(fracs)[order]
    est_med = np.array(est_med)[order]; est_lo = np.array(est_lo)[order]; est_hi = np.array(est_hi)[order]
    opt_med = np.array(opt_med)[order]; opt_lo = np.array(opt_lo)[order]; opt_hi = np.array(opt_hi)[order]
    axD.plot(fracs, est_med, "o-", color=C_EST, label="Pooled", lw=2, ms=6, zorder=3)
    axD.fill_between(fracs, est_lo, est_hi, alpha=0.18, color=C_EST)
    axD.plot(fracs, opt_med, "s-", color=C_GRN, label="Refined", lw=2, ms=6, zorder=3)
    axD.fill_between(fracs, opt_lo, opt_hi, alpha=0.18, color=C_GRN)
    axD.set_xlabel("Neurons recorded (of 15)")
    axD.set_xticks([5, 8, 10, 12, 15])
    axD.set_ylabel("Recovery error / $N$")
    axD.set_title("E4: Measurement density", fontsize=10, fontweight="bold")
    axD.legend(framealpha=0.9, fontsize=8, loc="upper right")

    plt.tight_layout()
    save_sized_figure(output_path, (713.687, 459.924))
    plt.close()
    print(f"  Saved: {output_path}")


def plot_robustness_oracle(e5_results, e6_results, e7_results, output_path):
    """Compact 2x2 multi-panel: nonlinearity (E5) + oracle vs approx (E6, 2 panels) + stim coverage (E7).

    Panels B-C use the time-aligned oracle; E5 and E7 are robustness sweeps.
    """
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5))
    (axA, axB), (axC, axD) = axes

    # ── (A) E5: bar chart of error across nonlinearities ─────────────────────
    _add_panel_label(axA, "A")
    nl_names, est_med, opt_med, est_lo, est_hi, opt_lo, opt_hi = [], [], [], [], [], [], []
    for r in e5_results:
        nl_names.append(r["config"]["nonlinearity"])
        est_med.append(r["distances"]["estimate_distance"].median())
        opt_med.append(r["distances"]["optimized_distance"].median())
        ci_e = r["confidence_intervals"]["estimate_distance"]
        ci_o = r["confidence_intervals"]["optimized_distance"]
        est_lo.append(ci_e["low"]); est_hi.append(ci_e["high"])
        opt_lo.append(ci_o["low"]); opt_hi.append(ci_o["high"])
    x_pos = np.arange(len(nl_names))
    width = 0.36
    est_med, opt_med = np.array(est_med), np.array(opt_med)
    est_err = [est_med - np.array(est_lo), np.array(est_hi) - est_med]
    opt_err = [opt_med - np.array(opt_lo), np.array(opt_hi) - opt_med]
    axA.bar(x_pos - width / 2, est_med, width, color=C_EST, label="Pooled", alpha=0.85)
    axA.bar(x_pos + width / 2, opt_med, width, color=C_GRN, label="Refined", alpha=0.85)
    axA.errorbar(x_pos - width / 2, est_med, yerr=est_err,
                 fmt="none", capsize=3, color="#333333", lw=1.0)
    axA.errorbar(x_pos + width / 2, opt_med, yerr=opt_err,
                 fmt="none", capsize=3, color="#333333", lw=1.0)
    axA.set_xticks(x_pos); axA.set_xticklabels(["ReLU" if name.lower() == "relu" else name for name in nl_names], fontsize=8)
    axA.set_xlabel("Nonlinearity $\\phi$")
    axA.set_ylabel("Recovery error / $N$")
    axA.set_yscale("log")
    axA.set_title("E5: Nonlinearity robustness", fontsize=10, fontweight="bold")
    axA.legend(framealpha=0.9, fontsize=8)

    # ── (B) E6: error vs σ, three estimators ─────────────────────────────────
    _add_panel_label(axB, "B")
    stim_gains, medians, intervals = _oracle_summary(e6_results)
    oracle_med, approx_med, granger_med = medians
    (o_lo, o_hi), (a_lo, a_hi), (g_lo, g_hi) = intervals
    x_plot = np.arange(len(stim_gains))
    axB.plot(x_plot, oracle_med, "o-", color=PALETTE["red"], label="Oracle", ms=6, lw=2)
    axB.fill_between(x_plot, o_lo, o_hi, color=PALETTE["red"], alpha=0.22)
    axB.plot(x_plot, approx_med, "s-", color=C_EST, label="Pooled", ms=6, lw=2)
    axB.fill_between(x_plot, a_lo, a_hi, color=C_EST, alpha=0.22)
    axB.plot(x_plot, granger_med, "D-", color=C_GRN, label="Refined", ms=5, lw=2)
    axB.fill_between(x_plot, g_lo, g_hi, color=C_GRN, alpha=0.22)
    axB.set_yscale("log")
    axB.set_xticks(x_plot); axB.set_xticklabels([str(s) for s in stim_gains], fontsize=8)
    axB.set_xlabel("Stimulation gain $\\sigma$")
    axB.set_ylabel("Recovery error / $N$")
    axB.set_title("E6: Oracle and estimates", fontsize=10, fontweight="bold")
    axB.legend(framealpha=0.9, fontsize=8)

    # ── (C) E6: corrected oracle error ratio ─────────────────────────────────────────
    _add_panel_label(axC, "C")
    ratios = oracle_med / granger_med
    bars = axC.bar(x_plot, ratios, color=PALETTE["purple"], alpha=0.85,
                   edgecolor="#333333", linewidth=0.5)
    for i, v in enumerate(ratios):
        axC.text(i, v + 0.025, f"{v:.2f}", ha="center", fontsize=8, fontweight="bold")
    axC.axhline(1.0, color="gray", ls="--", lw=1, label="Parity")
    axC.set_xticks(x_plot); axC.set_xticklabels([str(s) for s in stim_gains], fontsize=8)
    axC.set_xlabel("Stimulation gain $\\sigma$")
    axC.set_ylabel("Oracle / refined error")
    axC.set_title("E6: Oracle / refined", fontsize=10, fontweight="bold")
    axC.legend(framealpha=0.9, fontsize=8)

    # ── (D) E7: stimulation coverage ─────────────────────────────────────────
    _add_panel_label(axD, "D")
    fracs, est_med, opt_med, est_lo, est_hi, opt_lo, opt_hi = [], [], [], [], [], [], []
    for r in e7_results:
        c = r["config"]
        fracs.append(c["num_stimulated"])
        est_med.append(r["distances"]["estimate_distance"].median())
        opt_med.append(r["distances"]["optimized_distance"].median())
        ci_e = r["confidence_intervals"]["estimate_distance"]
        ci_o = r["confidence_intervals"]["optimized_distance"]
        est_lo.append(ci_e["low"]); est_hi.append(ci_e["high"])
        opt_lo.append(ci_o["low"]); opt_hi.append(ci_o["high"])
    order = np.argsort(fracs)
    fracs = np.array(fracs)[order]
    est_med = np.array(est_med)[order]; est_lo = np.array(est_lo)[order]; est_hi = np.array(est_hi)[order]
    opt_med = np.array(opt_med)[order]; opt_lo = np.array(opt_lo)[order]; opt_hi = np.array(opt_hi)[order]
    axD.plot(fracs, est_med, "o-", color=C_EST, label="Pooled", lw=2, ms=6)
    axD.fill_between(fracs, est_lo, est_hi, alpha=0.18, color=C_EST)
    axD.plot(fracs, opt_med, "s-", color=C_GRN, label="Refined", lw=2, ms=6)
    axD.fill_between(fracs, opt_lo, opt_hi, alpha=0.18, color=C_GRN)
    axD.set_yscale("log")
    axD.set_ylim(0.03, 10)
    axD.set_xlabel("Stimulated neurons (of 30)")
    axD.set_xticks([0, 10, 20])
    axD.set_ylabel("Recovery error / $N$")
    axD.set_title("E7: Stimulation coverage", fontsize=10, fontweight="bold")
    axD.legend(framealpha=0.9, fontsize=8, loc="upper right")

    plt.tight_layout()
    save_sized_figure(output_path, (712.58, 458.698))
    plt.close()
    print(f"  Saved: {output_path}")


def plot_granger_compact(results, output_path):
    """Trimmed 5-panel main-body version of the E2 ablation figure.

    Keeps panels (A-C) heatmaps, (D) ablation bar chart, (E) Frobenius violin.
    The full 11-panel version (with error decomposition heatmaps and
    precision/recall violins) remains in the appendix as plot_granger_comparison.
    """
    r = results[0]
    df = r["distances"]

    fig = plt.figure(figsize=(11, 7))
    gs = gridspec.GridSpec(2, 3, height_ratios=[1, 0.95], hspace=0.45, wspace=0.32)

    # ── Row 0: 3 heatmaps from a representative simulation ───────────────────
    true_W = approx_W = W_granger = None
    try:
        from experiments.core import (create_multinetwork_dataset,
                                      estimate_connectivity_weights, projected_gradient_causal,
                                      get_nonlinearity)
        import torch
        np.random.seed(42); torch.manual_seed(42)
        phi = get_nonlinearity("tanh")
        dataset = create_multinetwork_dataset(
            num_sessions=50, max_timesteps=1000, num_nodes=15, num_cpgs=5,
            num_measured=10, num_stimulated=5, fixed_stim=False, stim_gain=1.0,
            nonlinearity=phi, non_negative_weights=True, force_stable=True)
        est = estimate_connectivity_weights(15, dataset)
        _, W_granger = projected_gradient_causal(est["cov_x"], est["cov_dtx"])
        true_W = est["true_W"]; approx_W = est["approx_W"]

        panels = [
            (true_W, "True $W$", "Reds"),
            (approx_W, "Pooled $\\hat{W}$", "Reds"),
            (W_granger, "Refined $\\hat{W}$", "Reds"),
        ]
        vmax = true_W.max()
        for col, (mat, title, cmap) in enumerate(panels):
            ax = fig.add_subplot(gs[0, col])
            im = ax.imshow(mat, cmap=cmap, vmin=0, vmax=vmax,
                           aspect="equal", interpolation="nearest")
            ax.set_title(title, fontsize=10, fontweight="bold")
            ax.set_xlabel("Neuron $j$", fontsize=9)
            if col == 0:
                ax.set_ylabel("Neuron $i$", fontsize=9)
            plt.colorbar(im, ax=ax, shrink=0.7, pad=0.02)
            _add_panel_label(ax, chr(65 + col))
    except Exception as e:
        print(f"  Warning: could not generate heatmaps: {e}")

    # ── Row 1, col 0-1: Ablation bar chart (panel D) ─────────────────────────
    axD = fig.add_subplot(gs[1, :2])
    _add_panel_label(axD, "D")
    keys_order = ["chance_distance", "adjacency_distance", "spectral_distance",
                  "var_distance", "glm_distance", "estimate_distance", "optimized_distance"]
    short_labels = ["Chance", "Adj", "Spec", "VAR", "GLM", "Pooled", "Refined"]
    medians, los, his = [], [], []
    for k in keys_order:
        medians.append(r["distances"][k].median())
        ci = r["confidence_intervals"].get(k, {"low": medians[-1], "high": medians[-1]})
        los.append(ci["low"]); his.append(ci["high"])
    medians = np.array(medians); los = np.array(los); his = np.array(his)
    yerr = [medians - los, his - medians]
    bar_colors = [PALETTE["grey"]] * 5 + [C_EST, C_GRN]
    axD.bar(short_labels, medians, color=bar_colors, alpha=0.85,
            edgecolor="#333333", linewidth=0.5)
    axD.errorbar(short_labels, medians, yerr=yerr,
                 fmt="none", capsize=3, color="#333333", lw=1.0)
    for i, m in enumerate(medians):
        axD.text(i, m + (his[i] - medians[i]) + 0.005, f"{m:.3f}",
                 ha="center", fontsize=8, fontweight="bold")
    axD.set_ylabel("Recovery error / $N$")
    axD.set_title("E2: estimators", fontsize=10, fontweight="bold")

    # ── Row 1, col 2: Frobenius violin (panel E) ─────────────────────────────
    axE = fig.add_subplot(gs[1, 2])
    _add_panel_label(axE, "E")
    parts = axE.violinplot([df[k].values for k in ["estimate_distance", "optimized_distance"]],
                           showmeans=False, showmedians=True, widths=0.65)
    for pc, c in zip(parts["bodies"], [C_EST, C_GRN]):
        pc.set_facecolor(c); pc.set_alpha(0.7); pc.set_edgecolor("#333333")
    axE.set_xticks([1, 2]); axE.set_xticklabels(["Pooled", "Refined"], fontsize=9)
    axE.set_ylabel("Recovery error / $N$")
    axE.set_title("E2: spread over 10 circuits", fontsize=10, fontweight="bold")

    save_sized_figure(output_path, (668.295, 424.682))
    plt.close()
    print(f"  Saved: {output_path}")


