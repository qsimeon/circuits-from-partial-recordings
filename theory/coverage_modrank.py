"""Exact generic-rank tools for the coverage question (proposal evidence, not a paper experiment).

Model: x_{t+1} = W x_t + e_t, e_t white and uncorrelated with x_t, covariance D diagonal, rho(W) < 1.
Sigma0 = Cov(x_t) solves Sigma0 = W Sigma0 W^T + D; Sigma1 = Cov(x_{t+1}, x_t) = W Sigma0.
Pooled data: Sigma0 and Sigma1 entries on the diagonal and on every pair recorded together.
W is generically locally identifiable from a coverage pattern iff the Jacobian of
(W, D) -> observed entries has full column rank at a generic point. We compute that rank exactly
in arithmetic modulo a prime P at a random point: a full rank there proves full generic rank over
the rationals (the rank of a reduction mod P never exceeds the generic rank); a deficient rank is
evidence of generic deficiency, wrong with probability at most (minor degree) / P per point.
"""
import itertools
import numpy as np
import sympy as sp

P = int(sp.prevprime(2 ** 28))


def mm(A, B):
    return (A.astype(object) @ B.astype(object) % P).astype(np.int64)


def solve_mod(A, B):
    A = A.copy() % P
    B = B.copy() % P
    n = A.shape[0]
    for c in range(n):
        nz = np.nonzero(A[c:, c])[0]
        if nz.size == 0:
            raise ZeroDivisionError("singular modulo P")
        r = c + nz[0]
        if r != c:
            A[[c, r]] = A[[r, c]]
            B[[c, r]] = B[[r, c]]
        iv = pow(int(A[c, c]), P - 2, P)
        A[c] = A[c] * iv % P
        B[c] = B[c] * iv % P
        f = A[:, c].copy()
        f[c] = 0
        A = (A - np.outer(f, A[c]) % P) % P
        B = (B - np.outer(f, B[c]) % P) % P
    return B


def rank_mod(J):
    J = J.copy() % P
    rows, cols = J.shape
    r = 0
    for c in range(cols):
        if r == rows:
            break
        nz = np.nonzero(J[r:, c])[0]
        if nz.size == 0:
            continue
        p = r + nz[0]
        if p != r:
            J[[r, p]] = J[[p, r]]
        iv = pow(int(J[r, c]), P - 2, P)
        J[r] = J[r] * iv % P
        f = J[:, c].copy()
        f[r] = 0
        J = (J - np.outer(f, J[r]) % P) % P
        r += 1
    return r


def params(n, autapses):
    return [(a, b) for a in range(n) for b in range(n) if autapses or a != b]


def moment_jacobian(n, autapses, rng, support=None):
    """Jacobian of all Sigma0 (upper triangle) and Sigma1 entries w.r.t. (W, D), mod P.

    support: optional 0/1 matrix; W is random on it and zero elsewhere (a sparse, non-generic
    point). The parameters are still every allowed entry of W, since the support is unknown.
    """
    W = rng.integers(1, P, (n, n))
    if support is not None:
        W = W * support
    if not autapses:
        np.fill_diagonal(W, 0)
    d = rng.integers(1, P, n)
    A = (np.eye(n * n, dtype=np.int64) - np.kron(W, W) % P) % P
    S0 = solve_mod(A, np.diag(d).reshape(-1, 1)).reshape(n, n)
    WS0, S0Wt = mm(W, S0), mm(S0, W.T)
    ps = params(n, autapses)
    rhs = []
    for a, b in ps:
        R = np.zeros((n, n), np.int64)
        R[a, :] = (R[a, :] + S0Wt[b, :]) % P
        R[:, a] = (R[:, a] + WS0[:, b]) % P
        rhs.append(R.reshape(-1))
    for c in range(n):
        R = np.zeros((n, n), np.int64)
        R[c, c] = 1
        rhs.append(R.reshape(-1))
    dS0 = solve_mod(A, np.stack(rhs, axis=1))
    iu = np.triu_indices(n)
    cols = []
    for k in range(dS0.shape[1]):
        D0 = dS0[:, k].reshape(n, n)
        D1 = mm(W, D0)
        if k < len(ps):
            a, b = ps[k]
            D1[a, :] = (D1[a, :] + S0[b, :]) % P
        cols.append(np.concatenate([D0[iu], D1.reshape(-1)]))
    return np.stack(cols, axis=1)


def observed_rows(n, missing):
    miss = {frozenset(e) for e in missing}
    rows = []
    k = 0
    for i in range(n):
        for j in range(i, n):
            if i == j or frozenset((i, j)) not in miss:
                rows.append(k)
            k += 1
    base = n * (n + 1) // 2
    for i in range(n):
        for j in range(n):
            if i == j or frozenset((i, j)) not in miss:
                rows.append(base + i * n + j)
    return rows


def coverage_rank(J, n, missing):
    return rank_mod(J[observed_rows(n, missing)])


def bound(n, autapses):
    """Largest number of never-co-recorded pairs the count allows."""
    return (n * (n - 1) // 2 + (0 if autapses else n)) // 3


def equations_rank(n, autapses, rng):
    """Rank, mod P at a random circuit, of the derivative of the admissibility equations
    F = (off-diagonal of Sigma0 - Sigma1 Sigma0^-1 Sigma1^T, and diag(Sigma1 Sigma0^-1) without
    self-connections) with respect to every entry of Sigma0 and Sigma1. Full row rank means the set of
    admissible moment pairs is cut out regularly by F near generic circuits, so its tangent space is
    the kernel of dF; the cover bound uses this."""
    W = rng.integers(1, P, (n, n))
    if not autapses:
        np.fill_diagonal(W, 0)
    d = rng.integers(1, P, n)
    A = (np.eye(n * n, dtype=np.int64) - np.kron(W, W) % P) % P
    S0 = solve_mod(A, np.diag(d).reshape(-1, 1)).reshape(n, n)
    S0inv = solve_mod(S0, np.eye(n, dtype=np.int64))
    iu = np.triu_indices(n, 1)
    cols = []

    def column(S, U):
        dD = (S - mm(U, W.T) - mm(W, U.T) + mm(mm(W, S), W.T)) % P
        out = [dD[iu]]
        if not autapses:
            out.append(np.diag(mm((U - mm(W, S)) % P, S0inv)))
        return np.concatenate(out)

    Z = np.zeros((n, n), np.int64)
    for i in range(n):
        for j in range(i, n):
            S = Z.copy(); S[i, j] = 1; S[j, i] = 1
            cols.append(column(S, Z))
    for i in range(n):
        for j in range(n):
            U = Z.copy(); U[i, j] = 1
            cols.append(column(Z, U))
    J = np.stack(cols, axis=1)
    return rank_mod(J), J.shape[0]


def cover_deficiency(n, missing, autapses=False):
    """Lower bound on the generic rank deficiency, from the count and the cover bound.

    Cover bound: if every never-recorded pair touches a set A of a <= n/2 neurons, the noise equations
    inside the fully recorded block B (the other b = n - a neurons) vary only through off-diagonal parts
    of C Y^T + Y C^T, with C = W[B, A] fixed and Y (b x a) free: a space of dimension at most
    ab - a(a-1)/2. The equations then have rank at most (n if no self-connections, else 0) + 2a(n - a)
    in the 3 m_A missing entries. Making the other missing pairs recorded can only lower the deficiency,
    so the bound applies to the m_A pairs touching any such A."""
    E = n * (n - 1) // 2 + (0 if autapses else n)
    best = max(0, 3 * len(missing) - E)
    if not missing:
        return best
    u = np.array([i for i, _ in missing]); v = np.array([j for _, j in missing])
    for a in range(1, n // 2 + 1):
        cap = (0 if autapses else n) + 2 * a * (n - a)
        if cap >= E:
            continue
        combos = np.array(list(itertools.combinations(range(n), a)))
        masks = (1 << combos).sum(axis=1)
        touched = (((masks[:, None] >> u[None, :]) & 1) | ((masks[:, None] >> v[None, :]) & 1)).sum(axis=1)
        best = max(best, 3 * int(touched.max()) - cap)
    return best
