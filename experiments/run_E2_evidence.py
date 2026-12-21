"""Q11 evidence: rerun the E2 condition (N=15, T=1000, K=50, 10 of 15 measured, 5 CPG, 5 stimulated,
gain 1, tanh, seed 42, 10 topologies) with the time-aligned input term, and save what the manuscripts'
derived claims need: the propagated error decomposition, raw and refined correlations under both masks,
and a CPG detector's F1. The estimator and refinement do not use the input term, so their errors must
reproduce the saved E2 values exactly; that is checked first."""
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from experiments.run_single_rep import one_repetition
from experiments.core import estimate_connectivity_weights

CFG = dict(num_sessions=50, max_timesteps=1000, num_nodes=15, num_cpgs=5, num_measured=10,
           num_stimulated=5, nonlinearity_name="tanh")
SEED, REPS, N = 42, 10, 15
OUT = Path(__file__).parent / "results" / "E2-evidence"
saved = json.load(open(Path(__file__).parent / "results" / "E2_granger.json"))[0]["distances"]
off = ~np.eye(N, dtype=bool)


def corr(a, b, m):
    return float(np.corrcoef(a[m], b[m])[0, 1])


def f1(pred, truth):
    tp = np.sum(pred & truth); fp = np.sum(pred & ~truth); fn = np.sum(~pred & truth)
    return float(2 * tp / (2 * tp + fp + fn))


def pooled_variance(ds):
    s = np.zeros(N); c = np.zeros(N)
    for k in ds:
        m = ds[k]["measured_nodes_mask"].astype(bool)
        s[m] += ds[k]["activity_data"][:, m].var(axis=0); c[m] += 1
    return s / np.maximum(c, 1), c


rows = []
for rep in range(REPS):
    for gain in (1.0, 0.0):
        box = {}
        dist, mats = one_repetition(rep, SEED, stim_gain=gain, return_matrices=True,
                                    dataset_hook=lambda d: box.setdefault("ds", d), **CFG)
        ds = box["ds"]
        cpg = ds["session0"]["cpg_nodes_mask"].astype(bool)
        var, cnt = pooled_variance(ds)
        top = np.zeros(N, bool); top[np.argsort(-var)[:5]] = True
        r = dict(rep=rep, gain=gain, cpg_f1_top5_variance=f1(top, cpg),
                 cpg_true=np.flatnonzero(cpg).tolist(), top5=np.flatnonzero(top).tolist())
        if gain == 1.0:
            for key in ("estimate_distance", "optimized_distance", "weight_correlation"):
                assert abs(dist[key] - saved[key][str(rep)]) < 1e-6, (rep, key, dist[key], saved[key][str(rep)])
            est = estimate_connectivity_weights(N, ds, True)
            W, Cx = est["true_W"], est["cov_x"]
            Ci = np.linalg.inv(Cx)
            e1 = W @ (est["cov_phix"] @ Ci - np.eye(N))
            e2 = est["cov_bx"] @ Ci
            unproj = est["cov_dtx"] @ Ci
            resid = np.abs(unproj - W - e1 - e2).max()
            A, O = mats["approx_W"], mats["optim_W"]
            r.update(identity_residual=float(resid),
                     ratio_input_to_mismatch_all=float(np.linalg.norm(e2) / np.linalg.norm(e1)),
                     ratio_input_to_mismatch_offdiag=float(np.linalg.norm(e2[off]) / np.linalg.norm(e1[off])),
                     raw_corr_all=corr(W, A, np.ones((N, N), bool)), raw_corr_offdiag=corr(W, A, off),
                     refined_corr_all=corr(W, O, np.ones((N, N), bool)), refined_corr_offdiag=corr(W, O, off),
                     min_pair_count=int(est["total_mask"].min()))
        rows.append(r)
        print(json.dumps(r), flush=True)

OUT.mkdir(parents=True, exist_ok=True)
summ = {}
for key in ("identity_residual", "ratio_input_to_mismatch_all", "ratio_input_to_mismatch_offdiag",
            "raw_corr_all", "raw_corr_offdiag", "refined_corr_all", "refined_corr_offdiag"):
    v = [r[key] for r in rows if key in r]
    summ[key] = dict(median=float(np.median(v)), min=float(min(v)), max=float(max(v)))
for g in (1.0, 0.0):
    v = [r["cpg_f1_top5_variance"] for r in rows if r["gain"] == g]
    summ[f"cpg_f1_top5_variance_gain{g:g}"] = dict(median=float(np.median(v)), min=float(min(v)), max=float(max(v)))
summ["cpg_f1_all_neurons_baseline"] = 2 * 5 / (2 * 5 + 10)
json.dump(dict(config=dict(CFG, seed=SEED, reps=REPS), rows=rows, summary=summ),
          open(OUT / "E2_evidence.json", "w"), indent=1)
print(json.dumps(summ, indent=1))
