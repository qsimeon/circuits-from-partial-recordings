import json
import math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "experiments/results"

def medians(filename, key):
    rows = json.loads((ROOT / filename).read_text())
    return [(r["config"], float(np.nanmedian(list(r["distances"][key].values())))) for r in rows]

print("Q9 E3 refined medians by measured count and stimulation gain")
for c, value in medians("E3_stimulation.json", "optimized_distance"):
    print(f"m={c['num_measured']:2d}/15 gain={c['stim_gain']:>4}: {value:.12f}")
print("Q9 E4 refined medians by measured count")
for c, value in medians("E4_sparsity.json", "optimized_distance"):
    print(f"m={c['num_measured']:2d}/15 fraction={c['num_measured']/15:.6f}: {value:.12f}")
print("Q6 E5 refined medians and condition numbers")
for c, value in medians("E5_nonlinearity.json", "optimized_distance"):
    print(f"phi={c['nonlinearity']:8s}: error={value:.12f}")
for c, value in medians("E5_nonlinearity.json", "condition_number"):
    print(f"phi={c['nonlinearity']:8s}: kappa={value:.12f}")
print("Q4 E7 tested stimulated fractions")
for c, value in medians("E7_stim_fraction.json", "optimized_distance"):
    print(f"N={c['num_nodes']}, stimulated={c['num_stimulated']}/{c['num_nodes']}, error={value:.12f}")

N, m, delta = 300, 200, 0.001
q_fixed = m * (m - 1) / (N * (N - 1))
M = N * (N - 1) // 2
fixed_exact = math.ceil(math.log(M / delta) / -math.log1p(-q_fixed))
fixed_conservative = math.ceil(math.log(M / delta) / q_fixed)
q_bernoulli = (2 / 3) ** 2
bernoulli_exact = math.ceil(math.log(N * N / delta) / -math.log1p(-q_bernoulli))
bernoulli_conservative = math.ceil(math.log(N * N / delta) / q_bernoulli)
print(f"Q8 fixed-count masks: N={N}, m={m}, q={q_fixed:.12f}, M={M}, delta={delta}")
print(f"K exact-log={fixed_exact}; conservative exp(-qK)={fixed_conservative}")
print(f"Q8 Bernoulli p=2/3: q={q_bernoulli:.12f}, N^2 union bound, delta={delta}")
print(f"K exact-log={bernoulli_exact}; conservative exp(-qK)={bernoulli_conservative}")
print("Q8 KT/N^2 at tested E1 durations")
for n in (15, 159, 300):
    print(f"N={n}: " + ", ".join(f"T={t}: {50*t/n**2:.6f}" for t in (100, 350, 1000)))
e1 = json.loads((ROOT / "E1_baseline.json").read_text())
for idx in (3, 4, 5):
    cfg = e1[idx]["config"]
    kappa = float(np.nanmedian(list(e1[idx]["distances"]["condition_number"].values())))
    print(f"Q8 N=159 T={cfg['max_timesteps']}: KT/N^2={50*cfg['max_timesteps']/159**2:.6f}; median kappa={kappa:.6f}")

# Positive-edge counterexample: stable linear VAR, independent diagonal innovations.
W = np.array([
    [0.0, 0.6186401355098781, 0.09383096134304421],
    [0.6174592725602679, 0.0, 0.2755357545686867],
    [0.5387370888360182, 0.26634053478580544, 0.0],
])
Q = np.eye(3)
P = np.linalg.solve(np.eye(9) - np.kron(W, W), Q.reshape(-1, order="F")).reshape((3, 3), order="F")
lag1 = W @ P
rho = max(abs(np.linalg.eigvals(W)))
i, j = 1, 2
print("Q5 positive-edge counterexample (identity activation, Q=I)")
print(f"rho(W)={rho:.12f}; min_eig(Q)={np.linalg.eigvalsh(Q).min():.3f}")
print(f"W[{i},{j}]={W[i,j]:.12f}; P[{i},{j}]={P[i,j]:.12f}; lag1[{i},{j}]={lag1[i,j]:.12f}")
print(f"direct term={W[i,j]*P[j,j]:.12f}; sum of other terms={lag1[i,j]-W[i,j]*P[j,j]:.12f}")
print(f"stationary covariance residual={np.max(np.abs(P - (W @ P @ W.T + Q))):.3g}")

# Nonzero-mean check: the raw-moment ratio differs from W, centered covariance does not.
x = np.array([0.0, 2.0])
w, b = 0.5, 1.0
y = w * x + b
raw_ratio = np.mean(y * x) / np.mean(x * x)
centered_ratio = np.mean((y-y.mean()) * (x-x.mean())) / np.mean((x-x.mean())**2)
print("Q6 uncentered versus centered moment check")
print(f"true W={w:.6f}; raw E[y*x]/E[x*x]={raw_ratio:.6f}; centered Cov(y,x)/Var(x)={centered_ratio:.6f}")
