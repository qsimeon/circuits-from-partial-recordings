"""Theory check (not a paper experiment): is full pair coverage necessary for the linear model x_{t+1} = W x_t + e_t, e ~ N(0, Q)?

Claim under test: W is recoverable only if every pair (i, j) is recorded together in some session.
The identifiability-examples appendix of the paper reports the cases: with diagonal noise it is not necessary.

Method: the observable statistics are the entries Sigma_k[i, j] = E[x_{t+k,i} x_{t,j}] for
pairs (i, j) recorded together in some session, at lags k = 0..L. Stationarity gives
Sigma_0 = W Sigma_0 W^T + Q and Sigma_k = W^k Sigma_0. W is locally identifiable at a
parameter point iff the Jacobian of (parameters -> observed entries) has full column rank.
We also fit the observed entries from many random starts to look for a second solution.
"""
import numpy as np
from scipy.optimize import least_squares

rng = np.random.default_rng(20261122)

def stationary_cov(W, Q):
    n = W.shape[0]
    vecS = np.linalg.solve(np.eye(n * n) - np.kron(W, W), Q.reshape(-1))
    S = vecS.reshape(n, n)
    return (S + S.T) / 2

def observed(theta, n, sessions, lags, qmode):
    W = theta[: n * n].reshape(n, n)
    rest = theta[n * n:]
    if qmode == "diag":
        Q = np.diag(rest)
    else:
        L = np.zeros((n, n)); L[np.tril_indices(n)] = rest; Q = L + np.tril(L, -1).T
    S0 = stationary_cov(W, Q)
    pairs0, pairs = set(), set()
    for s in sessions:
        for i in s:
            for j in s:
                pairs.add((i, j))
                if i <= j: pairs0.add((i, j))
    out, Sk = [], S0
    for k in range(lags + 1):
        P = sorted(pairs0) if k == 0 else sorted(pairs)
        out.extend(Sk[i, j] for i, j in P)
        Sk = W @ Sk
    return np.array(out)

def random_point(n, qmode, nonneg=True):
    W = rng.uniform(0.0, 1.0, (n, n)) if nonneg else rng.normal(size=(n, n))
    np.fill_diagonal(W, 0.0)
    W *= 0.8 / max(abs(np.linalg.eigvals(W)))
    if qmode == "diag":
        rest = rng.uniform(0.5, 1.5, n)
    else:
        A = rng.normal(size=(n, n)); Q = A @ A.T / n + np.eye(n); rest = Q[np.tril_indices(n)]
    return np.concatenate([W.reshape(-1), rest])

def jac_rank(theta, *args, h=1e-6):
    f0 = observed(theta, *args)
    J = np.empty((f0.size, theta.size))
    for c in range(theta.size):
        e = np.zeros_like(theta); e[c] = h
        J[:, c] = (observed(theta + e, *args) - observed(theta - e, *args)) / (2 * h)
    sv = np.linalg.svd(J, compute_uv=False)
    return int((sv > sv[0] * 1e-8).sum()), f0.size, sv[-1] / sv[0]

def never_paired(n, sessions):
    seen = {(i, j) for s in sessions for i in s for j in s}
    return [(i, j) for i in range(n) for j in range(i + 1, n) if (i, j) not in seen]

CASES = [
    ("A  full coverage", 5, [[0, 1, 2, 3, 4]], 1, "diag"),
    ("B  pair (0,1) never together (zero-based)", 5, [[0, 2, 3, 4], [1, 2, 3, 4]], 1, "diag"),
    ("C  B with Q unknown, lags 0-1", 5, [[0, 2, 3, 4], [1, 2, 3, 4]], 1, "full"),
    ("C2 B with Q unknown, lags 0-2", 5, [[0, 2, 3, 4], [1, 2, 3, 4]], 2, "full"),
    ("D  two sessions overlapping in one neuron", 5, [[0, 1, 2], [2, 3, 4]], 3, "diag"),
    ("E  no pair ever together (N=2)", 2, [[0], [1]], 4, "diag"),
    ("F  no pair ever together (N=4)", 4, [[0], [1], [2], [3]], 8, "diag"),
]

print("case | N | missing pairs | lags | Q | params | observed | Jacobian rank (5 random points) | locally identifiable")
for name, n, sessions, lags, qmode in CASES:
    ranks, conds = [], []
    for _ in range(5):
        th = random_point(n, qmode)
        r, m, c = jac_rank(th, n, sessions, lags, qmode)
        ranks.append(r); conds.append(c)
    p = th.size
    print(f"{name} | {n} | {len(never_paired(n, sessions))} | 0-{lags} | {qmode} | {p} | {m} | {ranks} | {all(r == p for r in ranks)} | smallest/largest singular value {min(conds):.1e}")

def multistart(name, n, sessions, lags, qmode, starts=40):
    th0 = random_point(n, qmode)
    target = observed(th0, n, sessions, lags, qmode)
    W0 = th0[: n * n].reshape(n, n)
    lo = np.concatenate([np.zeros(n * n), np.full(th0.size - n * n, 1e-3 if qmode == "diag" else -np.inf)])
    hi = np.full(th0.size, np.inf)
    sols = []
    for _ in range(starts):
        x0 = random_point(n, qmode)
        try:
            res = least_squares(lambda t: observed(t, n, sessions, lags, qmode) - target, x0,
                                bounds=(lo, hi), xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=4000)
        except np.linalg.LinAlgError:
            continue
        rel = np.linalg.norm(res.fun) / np.linalg.norm(target)
        if rel < 1e-9:
            sols.append(np.abs(res.x[: n * n].reshape(n, n) - W0).max())
    sols = np.array(sols)
    if sols.size == 0:
        print(f"{name}: no start reached an exact fit (relative residual < 1e-9) in {starts} starts"); return
    print(f"{name}: exact fits {len(sols)}/{starts}; max |W_fit - W_true| over exact fits: "
          f"min {sols.min():.2e}, max {sols.max():.2e}; fits that differ from the truth (>1e-4): {(sols > 1e-4).sum()}")

print("\nGlobal check with W >= 0 (fit observed entries from random starts):")
multistart("B  pair (0,1) never together (zero-based)", 5, [[0, 2, 3, 4], [1, 2, 3, 4]], 1, "diag")
multistart("E  no pair ever together (N=2)", 2, [[0], [1]], 4, "diag")
multistart("D  overlap in one neuron", 5, [[0, 1, 2], [2, 3, 4]], 3, "diag")
multistart("F  no pair ever together (N=4)", 4, [[0], [1], [2], [3]], 8, "diag")
