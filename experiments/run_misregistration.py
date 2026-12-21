#!/usr/bin/env python
"""
E9: Session mis-registration (imperfect neuron identity tracking).

Pooling covariances across sessions requires knowing that neuron #7 in
session 3 is the same cell as neuron #7 in session 12.  NeuroPAL labeling /
image registration / cell-ID get some fraction of those assignments wrong.

Model: in each session k independently, pick a subset of the measured set
M_k and apply a random DERANGEMENT to their identity labels.  The permutation
is applied to the recorded traces (columns of activity_data), i.e. the
experimenter thinks a trace belongs to neuron i when it actually belongs to
neuron j, so it enters covariance accumulation at the wrong index.  Ground
truth W is never permuted — the corruption must surface as recovery error.
Independence across sessions is what makes this a registration error rather
than a single global relabeling (which would be unidentifiable but harmless).

Usage:
    uv run python experiments/run_misregistration.py            # run sweep
    uv run python experiments/run_misregistration.py --figure   # figure only
"""

import sys
import json
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import bootstrap

sys.path.insert(0, str(Path(__file__).parent.parent))
from experiments.run_single_rep import one_repetition

MISREG_FRACTIONS = [0.0, 0.05, 0.10, 0.20, 0.40]
BASE_CONFIG = dict(
    num_nodes=15, max_timesteps=1000, num_cpgs=5, num_measured=10,
    num_stimulated=5, stim_gain=1.0, nonlinearity="tanh",
)


# ============================================================================
# Corruption model
# ============================================================================

def _num_corrupted(frac, m, rng, literal=False):
    """How many of the m measured neurons get their labels permuted this session.

    A derangement needs >= 2 elements, so a per-session count of exactly 1 is
    unrealizable and round(f*m) is degenerate at the paper's m=10 (f=0.05 -> 0,
    f=0.10 -> 1).  Default rule: randomized rounding onto {0,2,4,...} so that
    E[count] == f*m exactly and the swept fraction on the x-axis stays honest;
    sessions are then sporadically corrupted, which is also how registration
    failures actually occur.  literal=True reproduces the round(f*m) rule.
    """
    target = frac * m
    cap = 2 * (m // 2)
    if literal:
        n = int(np.round(target))
        return 0 if n < 2 else min(n, cap)
    base = 2 * int(target // 2)
    n = base + 2 * int(rng.random() < (target - base) / 2)
    return min(n, cap)


def _derangement(n, rng):
    """Random permutation of range(n) with no fixed points."""
    while True:
        p = rng.permutation(n)
        if np.all(p != np.arange(n)):
            return p


def make_misregistration_hook(frac, rng, literal=False):
    """Build an in-place dataset hook that mislabels traces within each session."""
    def hook(dataset):
        for sess in dataset.values():
            measured = np.flatnonzero(sess["measured_nodes_mask"])
            n = _num_corrupted(frac, len(measured), rng, literal)
            if n < 2:
                continue
            C = rng.choice(measured, size=n, replace=False)
            X = sess["activity_data"]
            # Label C[i] now carries the trace of neuron C[d[i]] != C[i].
            # measured_nodes_mask is unchanged: the experimenter measured the
            # right *set*, only the identities within it are scrambled.
            X[:, C] = X[:, C[_derangement(n, rng)]]
    return hook


# ============================================================================
# Sweep
# ============================================================================

def run_sweep(seed=42, num_networks=10, num_sessions=50, literal=False,
              output_dir=Path("experiments/results")):
    results = []
    for cfg_idx, frac in enumerate(MISREG_FRACTIONS):
        print(f"\n  misreg_fraction={frac:.2f}")
        all_distances = []
        for rep in range(num_networks):
            # Private RNG for the permutations so the global numpy stream (and
            # hence the f=0 baseline) is bit-identical to E1-E8.
            rng = np.random.default_rng(seed + 1000 * cfg_idx + rep)
            hook = make_misregistration_hook(frac, rng, literal)
            distances = one_repetition(
                rep, seed, num_sessions, BASE_CONFIG["max_timesteps"],
                BASE_CONFIG["num_nodes"], BASE_CONFIG["num_cpgs"],
                BASE_CONFIG["num_measured"], BASE_CONFIG["num_stimulated"],
                BASE_CONFIG["stim_gain"], BASE_CONFIG["nonlinearity"],
                dataset_hook=hook,
            )
            all_distances.append(distances)
            print(f"    rep {rep+1}/{num_networks}: est={distances['estimate_distance']:.4f} "
                  f"grn={distances['optimized_distance']:.4f}")

        distance_df = pd.DataFrame(all_distances)
        distance_df.index.name = "repetition"

        dist_cols = [c for c in distance_df.columns if c.endswith("_distance")]
        res = bootstrap((distance_df[dist_cols].to_numpy(),), np.median, axis=0,
                        confidence_level=0.95, n_resamples=1000,
                        rng=np.random.default_rng(0))
        ci_l, ci_u = res.confidence_interval
        CIs = {dist_cols[i]: {"low": float(ci_l[i]), "high": float(ci_u[i])}
               for i in range(len(dist_cols))}

        results.append({
            "config": {**BASE_CONFIG, "experiment": "E9", "misreg_fraction": frac,
                       "random_seed": seed, "num_networks": num_networks,
                       "num_sessions": num_sessions, "literal_rounding": literal},
            "distances": distance_df,
            "confidence_intervals": CIs,
        })

    output_dir.mkdir(parents=True, exist_ok=True)
    out = output_dir / "E9_misregistration.json"
    with open(out, "w") as f:
        json.dump([{"config": r["config"], "distances": r["distances"].to_dict(),
                    "confidence_intervals": r["confidence_intervals"]}
                   for r in results], f, indent=2, default=str)
    print(f"\nResults saved to {out}")
    return results


# ============================================================================
# Figure (Figure 10 of the paper, created at its printed size)
# ============================================================================

def make_figure(results_path=Path("experiments/results/E9_misregistration.json"),
                output_path=Path("paper/figures/fig10_misreg.pdf")):
    import os
    os.environ.setdefault("SOURCE_DATE_EPOCH", "0")  # fixed PDF timestamp
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with plt.rc_context():
        plt.rcdefaults()  # same figure whether run alone or after other figures
        plt.rcParams.update({
            "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
            "font.family": "sans-serif", "mathtext.fontset": "stix",
            "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
            "lines.linewidth": 1.2,
        })

        entries = json.load(open(results_path))
        fracs = np.array([e["config"]["misreg_fraction"] for e in entries])

        def series(key):
            med = np.array([pd.DataFrame(e["distances"])[key].median() for e in entries])
            lo = np.array([e["confidence_intervals"][key]["low"] for e in entries])
            hi = np.array([e["confidence_intervals"][key]["high"] for e in entries])
            return med, lo, hi

        spec_ref = float(pd.DataFrame(entries[0]["distances"])["spectral_distance"].median())

        fig, ax = plt.subplots(figsize=(5.5, 2.6))
        for key, label, color, marker in [
            ("estimate_distance", "Pooled", "#4477AA", "o"),
            ("optimized_distance", "Refined", "#228833", "s"),
        ]:
            med, lo, hi = series(key)
            ax.fill_between(fracs, lo, hi, color=color, alpha=0.20, linewidth=0)
            ax.plot(fracs, med, color=color, marker=marker, markersize=3.5, label=label)

        ax.axhline(spec_ref, color="0.45", linestyle=":", linewidth=1.0)
        ax.annotate(f"Spec ({spec_ref:.3f})", xy=(0.01, spec_ref), xytext=(0, 2),
                    textcoords="offset points", fontsize=6, color="0.35", va="bottom")

        ax.set_xlabel("Expected fraction of recorded neurons relabeled per session")
        ax.set_ylabel(r"Recovery error $\|W-\hat{W}\|_F/N$", fontsize=9)
        ax.set_xticks(fracs)
        ax.set_xticklabels([f"{f:.2f}" for f in fracs])
        ax.grid(alpha=0.15)
        ax.legend(frameon=False, loc="lower right", fontsize=8)
        fig.subplots_adjust(left=0.12, right=0.985, bottom=0.21, top=0.98)

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, bbox_inches=fig.bbox_inches, pad_inches=0)
        plt.close(fig)
        print(f"Figure saved to {output_path}")


# ============================================================================
# Main
# ============================================================================

def main():
    p = argparse.ArgumentParser(description="E9: session mis-registration robustness")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-networks", type=int, default=10)
    p.add_argument("--num-sessions", type=int, default=50)
    p.add_argument("--output-dir", type=str, default="experiments/results")
    p.add_argument("--literal-rounding", action="store_true",
                   help="Use the round(f*|M_k|) count rule instead of randomized rounding")
    p.add_argument("--figure", action="store_true", help="Only regenerate the figure")
    args = p.parse_args()

    output_dir = Path(args.output_dir)
    if not args.figure:
        print("=" * 60)
        print("E9: Session Mis-registration")
        print("=" * 60)
        run_sweep(args.seed, args.num_networks, args.num_sessions,
                  args.literal_rounding, output_dir)
    make_figure(output_dir / "E9_misregistration.json")


if __name__ == "__main__":
    main()
