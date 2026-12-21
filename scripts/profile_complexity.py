"""Wall-clock profile of the Algorithm 1 pipeline, stage by stage.

Mirrors the exact operations in experiments/core.py (which is not modified) so
each stage of `estimate_connectivity_weights` + `projected_gradient_causal` can
be timed in isolation. Reports medians over repetitions and fits the empirical
scaling exponent of total estimator time vs N.

Usage:  uv run python scripts/profile_complexity.py [--reps 5] [--out results/complexity.json]
"""

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.core import (  # noqa: E402
    clamp_W_constraints,
    create_multinetwork_dataset,
    get_nonlinearity,
    least_squares_backsolve,
)

# Matches experiments/run_experiments.py defaults.
T = 1000
K = 50
MEAS_FRAC = 2 / 3
NUM_CPGS = 5
NUM_STIM = 5
STIM_GAIN = 1.0
PHI_NAME = "tanh"
GD_STEPS, GD_SUBITERS, GD_LR = 200, 3, 1e-3


def _t():
    return time.perf_counter()


def accumulate(num_nodes, dataset, phi, full=False):
    """Alg. 1 lines 2-7. `full` also builds the oracle/diagnostic accumulators
    that core.estimate_connectivity_weights computes but Alg. 1 does not use."""
    total_mask = np.zeros((num_nodes, num_nodes))
    cov_x = np.zeros((num_nodes, num_nodes))
    cov_dtx = np.zeros((num_nodes, num_nodes))
    cov_phix = np.zeros((num_nodes, num_nodes))
    cov_bx = np.zeros((num_nodes, num_nodes))

    for k in range(len(dataset)):
        d = dataset[f"session{k}"]
        mask = d["measured_nodes_mask"].reshape(-1, 1)
        X = d["activity_data"]
        n = X.shape[0] - 1
        S = mask @ mask.T
        total_mask += S
        cov_x += ((X[:-1].T @ X[:-1]) / n) * S
        cov_dtx += ((X[1:].T @ X[:-1]) / n) * S
        if full:
            inputs = d["total_input_matrix"]
            cov_phix += ((phi(X[:-1]).T @ X[:-1]) / n) * S
            cov_bx += ((inputs[1:].T @ X[:-1]) / n) * S

    total_mask = np.clip(total_mask, a_min=1, a_max=None)
    return np.divide(cov_x, total_mask), np.divide(cov_dtx, total_mask)


def refine_timed(cov_x, cov_dtx, non_negative_weights=True):
    """core.projected_gradient_causal, instrumented per inner operation."""
    A_init = cov_dtx.copy()
    n = A_init.shape[0]

    t0 = _t()
    B = np.linalg.pinv(cov_x)
    t_pinv = _t() - t0

    t0 = _t()
    zero_positions = [(i, i) for i in range(n)]
    idx = np.argwhere(cov_x > cov_dtx)
    zero_positions.extend((int(i), int(j)) for (i, j) in idx)
    t_mask = _t() - t0

    A = A_init.copy()
    t_matmul = t_clamp = t_backsolve = 0.0
    for _ in range(GD_STEPS):
        A -= GD_LR * (A - A_init)
        for _ in range(GD_SUBITERS):
            t0 = _t()
            W = A @ B
            t_matmul += _t() - t0
            t0 = _t()
            W = clamp_W_constraints(W, zero_positions,
                                    non_negative_weights=non_negative_weights,
                                    zero_diagonal=True)
            t_clamp += _t() - t0
            t0 = _t()
            A = least_squares_backsolve(W, B)
            t_backsolve += _t() - t0
    W_opt = A @ B
    return W_opt, dict(pinv=t_pinv, mask=t_mask, matmul=t_matmul,
                       clamp=t_clamp, backsolve=t_backsolve,
                       n_zero_positions=len(zero_positions))


def run_n(num_nodes, reps, phi):
    num_measured = round(MEAS_FRAC * num_nodes)
    t0 = _t()
    dataset = create_multinetwork_dataset(
        num_sessions=K, max_timesteps=T, num_nodes=num_nodes,
        num_cpgs=NUM_CPGS, num_measured=num_measured, num_stimulated=NUM_STIM,
        fixed_stim=False, stim_gain=STIM_GAIN, nonlinearity=phi,
        non_negative_weights=True, force_stable=True, obs_noise_std=0.0,
    )
    t_sim = _t() - t0

    s = {k: [] for k in ("accum", "accum_full", "pinv", "priors", "refine")}
    refine_break = []
    for _ in range(reps):
        t0 = _t()
        cov_x, cov_dtx = accumulate(num_nodes, dataset, phi)
        s["accum"].append(_t() - t0)

        t0 = _t()
        accumulate(num_nodes, dataset, phi, full=True)
        s["accum_full"].append(_t() - t0)

        t0 = _t()
        W = cov_dtx @ np.linalg.pinv(cov_x)
        s["pinv"].append(_t() - t0)

        t0 = _t()
        np.fill_diagonal(W, 0)
        W = np.maximum(W, 0.0)
        s["priors"].append(_t() - t0)

        t0 = _t()
        _, br = refine_timed(cov_x, cov_dtx)
        s["refine"].append(_t() - t0)
        refine_break.append(br)

    med = {k: float(np.median(v)) for k, v in s.items()}
    med["total"] = med["accum"] + med["pinv"] + med["priors"] + med["refine"]
    med["sim"] = t_sim
    med["num_measured"] = num_measured
    med["refine_breakdown"] = {
        k: float(np.median([b[k] for b in refine_break]))
        for k in refine_break[0]
    }
    return med


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--sizes", type=int, nargs="+", default=[15, 50, 159, 300])
    ap.add_argument("--out", default="results/complexity.json")
    args = ap.parse_args()

    cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                         capture_output=True, text=True).stdout.strip()
    phi = get_nonlinearity(PHI_NAME)

    out = {"machine": {"cpu": cpu, "platform": platform.platform(),
                       "numpy": np.__version__, "blas": "Apple Accelerate"},
           "config": {"T": T, "K": K, "meas_frac": MEAS_FRAC,
                      "gd_steps": GD_STEPS, "gd_subiters": GD_SUBITERS,
                      "reps": args.reps},
           "by_N": {}}

    for n in args.sizes:
        print(f"N={n} ...", flush=True)
        out["by_N"][str(n)] = run_n(n, args.reps, phi)
        print(json.dumps(out["by_N"][str(n)], indent=2), flush=True)

    ns = np.array(args.sizes, dtype=float)
    for stage in ("total", "accum", "pinv", "refine"):
        y = np.array([out["by_N"][str(int(n))][stage] for n in ns])
        slope_all = np.polyfit(np.log(ns), np.log(y), 1)[0]
        slope_top = np.polyfit(np.log(ns[-2:]), np.log(y[-2:]), 1)[0]
        out.setdefault("exponents", {})[stage] = {
            "loglog_slope_all": float(slope_all),
            "loglog_slope_largest_two": float(slope_top),
        }

    p = Path(__file__).resolve().parents[1] / args.out
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {p}")
    print(json.dumps(out["exponents"], indent=2))


if __name__ == "__main__":
    main()
