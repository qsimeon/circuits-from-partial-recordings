"""Q11 evidence, part b: (1) the two-term identity at full observation (15 of 15), where it must hold to
rounding error, against 10 of 15, where masked pooling breaks it; residual size relative to the total
unprojected error. (2) The historical figure metric, with the misaligned input term inputs[:-1]."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent.parent))
from experiments.run_single_rep import one_repetition
from experiments.core import estimate_connectivity_weights

N = 15
CFG = dict(num_sessions=50, max_timesteps=1000, num_nodes=N, num_cpgs=5, num_stimulated=5,
           nonlinearity_name="tanh", stim_gain=1.0)
off = ~np.eye(N, dtype=bool)
rows = []
for measured in (15, 10):
    for rep in range(10):
        box = {}
        one_repetition(rep, 42, num_measured=measured, dataset_hook=lambda d: box.setdefault("ds", d), **CFG)
        ds = box["ds"]
        est = estimate_connectivity_weights(N, ds, True)
        W, Ci = est["true_W"], np.linalg.inv(est["cov_x"])
        e1 = W @ (est["cov_phix"] @ Ci - np.eye(N)); e2 = est["cov_bx"] @ Ci
        tot = est["cov_dtx"] @ Ci - W
        res = tot - e1 - e2
        old = np.zeros((N, N)); tm = np.zeros((N, N))
        for k in ds:
            m = ds[k]["measured_nodes_mask"].reshape(-1, 1); S = m @ m.T
            X = ds[k]["activity_data"]; B = ds[k]["total_input_matrix"]; n = X.shape[0] - 1
            old += ((B[:-1].T @ X[:-1]) / n) * S; tm += S
        e2_old = (old / np.clip(tm, 1, None)) @ Ci
        r = dict(measured=measured, rep=rep,
                 residual_rel=float(np.linalg.norm(res) / np.linalg.norm(tot)),
                 ratio_aligned_all=float(np.linalg.norm(e2) / np.linalg.norm(e1)),
                 ratio_aligned_offdiag=float(np.linalg.norm(e2[off]) / np.linalg.norm(e1[off])),
                 ratio_historical_all=float(np.linalg.norm(e2_old) / np.linalg.norm(e1)),
                 ratio_historical_offdiag=float(np.linalg.norm(e2_old[off]) / np.linalg.norm(e1[off])))
        rows.append(r); print(json.dumps(r), flush=True)
summ = {}
for measured in (15, 10):
    for key in ("residual_rel", "ratio_aligned_all", "ratio_aligned_offdiag", "ratio_historical_all", "ratio_historical_offdiag"):
        v = [r[key] for r in rows if r["measured"] == measured]
        summ[f"{key}_m{measured}"] = dict(median=float(np.median(v)), min=float(min(v)), max=float(max(v)))
out = Path(__file__).parent / "results" / "E2-evidence"
json.dump(dict(rows=rows, summary=summ), open(out / "E2_evidence_b.json", "w"), indent=1)
print(json.dumps(summ, indent=1))
