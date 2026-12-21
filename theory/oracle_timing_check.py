"""Code-correctness check of the E6 oracle (not a paper experiment).

Simulator convention (core.create_network_data): row t of activity_data is x_t,
row t of total_input_matrix is b_t, and x_t = W phi(x_{t-1}) + b_t.
So x_{t+1} = W phi(x_t) + b_{t+1}, and the oracle should subtract Cov(b_{t+1}, x_t).
The time-misaligned comparison subtracts inputs[:-1].T @ X[:-1] / n = Cov(b_t, x_t).
The current core estimator uses the time-aligned input term.

Test: compare the code's oracle with a time-aligned oracle using inputs[1:].
With every neuron observed (no hidden units), x_{t+1} = W phi(x_t) + b_{t+1} holds exactly
row by row, so the time-aligned oracle must return W to rounding error.
"""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, torch
from experiments import core

def estimates(N, ds, nonneg=True):
    keys = ["x", "dtx", "phix", "bx_code", "bx_aligned"]
    acc = {k: np.zeros((N, N)) for k in keys}; M = np.zeros((N, N))
    for s in ds.values():
        m = s["measured_nodes_mask"].reshape(-1, 1).astype(float); S = m @ m.T; M += S
        X = s["activity_data"]; B = s["total_input_matrix"]; phi = s["nonlinearity"]; n = X.shape[0] - 1
        acc["x"] += (X[:-1].T @ X[:-1] / n) * S
        acc["dtx"] += (X[1:].T @ X[:-1] / n) * S
        acc["phix"] += (phi(X[:-1]).T @ X[:-1] / n) * S
        acc["bx_code"] += (B[:-1].T @ X[:-1] / n) * S
        acc["bx_aligned"] += (B[1:].T @ X[:-1] / n) * S
    M = np.clip(M, 1, None)
    c = {k: v / M for k, v in acc.items()}
    def post(A):
        A = A.copy(); np.fill_diagonal(A, 0)
        return np.maximum(A, 0) if nonneg else A
    return dict(
        approx=post(c["dtx"] @ np.linalg.pinv(c["x"])),
        oracle_code=post((c["dtx"] - c["bx_code"]) @ np.linalg.pinv(c["phix"])),
        oracle_aligned=post((c["dtx"] - c["bx_aligned"]) @ np.linalg.pinv(c["phix"])),
        oracle_noinput=post(c["dtx"] @ np.linalg.pinv(c["phix"])),
    )

def run(label, N, K, T, n_meas, n_stim, n_cpg, gain, reps, check_code=False):
    print(f"\n{label}: N={N} K={K} T={T} measured={n_meas} stim={n_stim} cpg={n_cpg} stim_gain={gain}")
    print("   rep  approx    oracle(code)  oracle(time-aligned)  oracle(no input term)")
    for r in range(reps):
        np.random.seed(1000 + r); torch.manual_seed(1000 + r)
        ds = core.create_multinetwork_dataset(K, T, N, n_cpg, n_meas, n_stim, False, gain,
                                              core.get_nonlinearity("tanh"), True, True, 0.0)
        W = ds["session0"]["connection_weights"]
        e = estimates(N, ds)
        d = {k: np.linalg.norm(W - v, "fro") / N for k, v in e.items()}
        print(f"   {r}    {d['approx']:.6f}  {d['oracle_code']:.6f}      {d['oracle_aligned']:.3e}           {d['oracle_noinput']:.6f}")
        if check_code and r == 0:
            ref = core.estimate_connectivity_weights(N, ds, True)
            print("   (my code-oracle equals core.estimate_connectivity_weights oracle_W:",
                  np.allclose(ref["oracle_W"], e["oracle_code"]), "; approx_W:", np.allclose(ref["approx_W"], e["approx"]), ")")

run("A. every neuron observed", 15, 5, 1000, 15, 5, 5, 1.0, 3, check_code=True)
run("B. paper default, 66% measured", 15, 50, 1000, 10, 5, 5, 1.0, 3)
run("C. paper default, stim gain 0.1", 15, 50, 1000, 10, 5, 5, 0.1, 3)
