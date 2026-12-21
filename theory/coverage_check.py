"""Which coverage patterns identify W from pooled lag-0 and lag-1 covariances (proposal evidence).

Not a paper experiment. Model: x_{t+1} = W x_t + e_t, e_t white and uncorrelated with x_t, with
diagonal covariance D, rho(W) < 1, no self-connections (W_ii = 0) unless stated. Pooled data: the
entries of Sigma0 = Cov(x_t) and Sigma1 = Cov(x_{t+1}, x_t) on the diagonal and on every pair of
neurons recorded together in some session. M is the set of pairs never recorded together.

Ranks are exact: the Jacobian of (W, D) -> pooled entries is computed modulo a prime at a random
point (coverage_modrank.py). Its deficiency there is an upper bound on the generic deficiency (a full
rank proves generic local identifiability). The count and the cover bound (cover_deficiency) give a
proved lower bound. Where the two agree, the generic deficiency is determined exactly.
Run: uv run --with numpy --with networkx --with sympy --with scipy python -u coverage_check.py
"""
import collections, itertools
import numpy as np
import networkx as nx
import sympy as sp
from scipy.optimize import least_squares
from coverage_modrank import P, moment_jacobian, coverage_rank, params, bound, equations_rank, cover_deficiency

rng = np.random.default_rng(20261207)
NPAR = lambda n, aut=False: len(params(n, aut)) + n


print(f"prime modulus {P}\n")
print("0. Regularity of the admissibility equations (needed by the cover bound): rank of dF / number of equations")
for aut in (False, True):
    print("  " + ("self-connections free" if aut else "no self-connections (paper model)") + ": " +
          ", ".join(f"N={n} {r}/{e}" for n in (*range(2, 11), 12, 15, 18) for r, e in [equations_rank(n, aut, rng)]))

print("\n1. Every pattern of never-recorded pairs, up to relabeling, N = 2..7 (and one pair past the count)")
atlas = nx.graph_atlas_g()
for aut in (False, True):
    print("  " + ("self-connections free" if aut else "no self-connections (paper model)"))
    for n in range(2, 8):
        Js = [moment_jacobian(n, aut, rng) for _ in range(3)]
        mmax = bound(n, aut)
        tally, fails, exact, tot, below = collections.Counter(), [], 0, 0, 0
        for g in atlas:
            if g.number_of_nodes() != n or g.number_of_edges() > mmax + 1:
                continue
            e = list(g.edges())
            d = NPAR(n, aut) - max(coverage_rank(J, n, e) for J in Js)
            p = cover_deficiency(n, e, aut)
            tally[(g.number_of_edges() <= mmax, d == 0)] += 1
            tot += 1; exact += d == p; below += d < p
            if g.number_of_edges() <= mmax and d:
                fails.append((sorted(e), d, p))
        print(f"    N={n}: count allows {mmax} of {n*(n-1)//2} pairs missing; within the count "
              f"{tally[(True, True)]} identified, {tally[(True, False)]} not; one past the count "
              f"{tally[(False, True)]} identified, {tally[(False, False)]} not; deficiency equals the bound "
              f"in {exact}/{tot} (below the proved bound: {below})")
        for e, d, p in fails:
            print(f"      within the count, not identified: {e}, deficiency {d}, bound {p}")


def random_missing(n, m):
    pairs = list(itertools.combinations(range(n), 2))
    return [pairs[i] for i in rng.choice(len(pairs), size=m, replace=False)]


print("\n2. Uniform random patterns at the count limit (paper model)")
for n in (8, 10, 12, 15):
    J = moment_jacobian(n, False, rng)
    mmax = bound(n, False)
    pats = [random_missing(n, mmax) for _ in range(20)]
    at = sum(coverage_rank(J, n, e) == NPAR(n) for e in pats)
    zero = sum(cover_deficiency(n, e) == 0 for e in pats)
    past = sum(coverage_rank(J, n, random_missing(n, mmax + 1)) == NPAR(n) for _ in range(5))
    print(f"  N={n}: limit {mmax} of {n*(n-1)//2} pairs ({mmax/(n*(n-1)/2):.0%}); identified at the limit "
          f"{at}/20 (bound predicts 0 for {zero}/20); one past {past}/5")

print("\n3. Groups of k neurons never recorded with each other, each recorded with c others")
for n in (8, 12, 15, 18):
    J = moment_jacobian(n, False, rng)
    exact = tot = within = 0
    row = []
    for c in (0, 1, 2, 3):
        for k in range(1, n - c + 1):
            S, others = list(range(k)), list(range(k, n))
            miss = list(itertools.combinations(S, 2))
            for i in S:
                part = set(rng.choice(others, c, replace=False)) if c else set()
                miss += [(i, j) for j in others if j not in part]
            d = NPAR(n) - coverage_rank(J, n, miss)
            tot += 1; exact += d == cover_deficiency(n, miss); within += 3 * len(miss) <= n * (n + 1) // 2
            if k <= 4 and c <= 2:
                row.append(f"k{k}c{c} {d}")
    print(f"  N={n}: {tot} designs ({within} within the count); deficiency equals the bound in {exact}/{tot}")
    print("    " + ", ".join(row))

print("\n4. Random patterns within the count, 100 of each kind")


def biased_missing(n, m):
    """Missing pairs drawn with weight w_i w_j, w heavy-tailed: a few neurons miss most partners."""
    w = rng.pareto(1.0, n) + 0.05
    pairs = list(itertools.combinations(range(n), 2))
    p = np.array([w[i] * w[j] for i, j in pairs]); p /= p.sum()
    return [pairs[i] for i in rng.choice(len(pairs), size=m, replace=False, p=p)]


def block_missing(n, m, groups=1):
    """Missing pairs drawn among pairs that touch one or two random sets of neurons."""
    pairs = set()
    for _ in range(groups):
        A = set(rng.choice(n, int(rng.integers(1, n // 2 + 1)), replace=False))
        pairs |= {p for p in itertools.combinations(range(n), 2) if p[0] in A or p[1] in A}
    pairs = sorted(pairs)
    return [pairs[i] for i in rng.choice(len(pairs), size=min(m, len(pairs)), replace=False)]


for aut in (False, True):
    print("  " + ("self-connections free" if aut else "no self-connections (paper model)"))
    for n in (8, 9, 10, 12):
        J = moment_jacobian(n, aut, rng)
        mmax = bound(n, aut)
        out = []
        for name, gen in (("biased", biased_missing), ("one set", block_missing),
                          ("two sets", lambda n, m: block_missing(n, m, 2))):
            fails = exact = 0
            for _ in range(100):
                e = gen(n, int(rng.integers(max(1, mmax // 2), mmax + 1)))
                d = NPAR(n, aut) - coverage_rank(J, n, e)
                fails += d > 0; exact += d == cover_deficiency(n, e, aut)
            out.append(f"{name}: {fails} not identified, bound exact {exact}/100")
        print(f"    N={n}: " + "; ".join(out))

print("\n5. Designs at N = 15 (paper model, limit 40 pairs)")
n = 15
J = moment_jacobian(n, False, rng)
designs = [(f"{k} neuron(s) only ever recorded alone", [(i, j) for i in range(k) for j in range(i + 1, n)]) for k in (1, 2, 3)]
designs += [(f"{k} neurons never recorded with each other", list(itertools.combinations(range(k), 2))) for k in (8, 9, 10)]
for o in (1, 2, 3, 4, 5):
    a = (n - o) // 2
    designs.append((f"two sessions sharing {o} neuron(s), {a} and {n - o - a} recorded apart",
                    [(i, j) for i in range(a) for j in range(a, n - o)]))
for name, miss in designs:
    d = NPAR(n) - coverage_rank(J, n, miss)
    print(f"  {name}: {len(miss)} missing; deficiency {d} (bound {cover_deficiency(n, miss)})")


def missing_from_sessions(n, sessions):
    rec = {frozenset(p) for s in sessions for p in itertools.combinations(s, 2)}
    return [p for p in itertools.combinations(range(n), 2) if frozenset(p) not in rec]


print("\n5b. Patterns within the count that are not identified")
for name, nn, sessions in [
        ("N=8: sessions {0,1}, {2..7}, {1,2}", 8, [[0, 1], list(range(2, 8)), [1, 2]]),
        ("N=8: neuron 0 alone; sessions {2..7}, {1,2}, {1,3}", 8, [[0], list(range(2, 8)), [1, 2], [1, 3]]),
        ("N=10: sessions {3..9} and pairs 01, 03, 14, 25, 26, 27", 10,
         [list(range(3, 10)), [0, 1], [0, 3], [1, 4], [2, 5], [2, 6], [2, 7]])]:
    e = missing_from_sessions(nn, sessions)
    d = NPAR(nn) - coverage_rank(moment_jacobian(nn, False, rng), nn, e)
    print(f"  {name}: {len(e)} missing (limit {bound(nn, False)}; spare equations {nn*(nn+1)//2 - 3*len(e)}); "
          f"deficiency {d} (bound {cover_deficiency(nn, e)})")


def paper_support(n):
    """Mirror of experiments/core.py random_network_topology: raise the density until the random
    digraph without self-loops is strongly connected."""
    density, step = 0.0, 0.001
    while True:
        density = min(density + step, 1.0)
        step = min(1.1 * step, 1 - density)
        A = rng.choice([0, 1], size=(n, n), p=[1 - density, density])
        A[np.diag_indices(n)] = 0
        if nx.is_strongly_connected(nx.from_numpy_array(A.T, create_using=nx.DiGraph)):
            return A


n = 15
print("\n6. The paper's generator, N = 15: one new sparse support and uniform random pattern per trial; full rank modulo P with all off-diagonal weights unknown")
for m in (10, 20, 30, 40):
    oks, dens = 0, []
    for _ in range(10):
        A = paper_support(n); dens.append(A.sum() / (n * (n - 1)))
        oks += coverage_rank(moment_jacobian(n, False, rng, support=A), n, random_missing(n, m)) == NPAR(n)
    print(f"  {m} missing pairs: full rank in {oks} of 10 trials (edge density {min(dens):.2f}-{max(dens):.2f})")

print("\n7. Global uniqueness")
R = sp.Rational
W = sp.Matrix([[0, R(1, 5), R(2, 5)], [R(3, 10), 0, R(1, 5)], [R(1, 10), R(1, 2), 0]])
D = sp.diag(1, R(4, 5), R(6, 5))
S0 = sp.Matrix(3, 3, list((sp.eye(9) - sp.kronecker_product(W, W)).LUsolve(sp.Matrix(D.reshape(9, 1)))))
S1 = W * S0
s, u, v, z = sp.symbols("s u v z")
A = S0.copy(); A[0, 1] = A[1, 0] = s
B = S1.copy(); B[0, 1] = u; B[1, 0] = v
det, adj = A.det(), A.adjugate()
Mx, WB = det * A - B * adj * B.T, B * adj
eqs = [sp.expand(Mx[i, j]) for i in range(3) for j in range(i + 1, 3)] + [sp.expand(WB[i, i]) for i in range(3)]
G = sp.groebner(eqs + [1 - z * det], z, u, v, s, order="lex")
sols = sp.solve(G.exprs, [z, u, v, s], dict=True)
print(f"  exact, N=3, pair (0,1) never recorded together: rho(W) {max(abs(complex(e)) for e in W.evalf().eigenvals()):.4f}; "
      f"complex solutions {len(sols)}; equal to the truth {all(sol[s] == S0[0, 1] and sol[u] == S1[0, 1] and sol[v] == S1[1, 0] for sol in sols)}")


def instance(n, seed, rho=0.8):
    r = np.random.default_rng(seed)
    W = r.uniform(0.1, 1.0, (n, n)); np.fill_diagonal(W, 0)
    W *= rho / max(abs(np.linalg.eigvals(W)))
    S0 = np.linalg.solve(np.eye(n * n) - np.kron(W, W), np.diag(r.uniform(0.5, 1.5, n)).reshape(-1)).reshape(n, n)
    S0 = (S0 + S0.T) / 2
    return W, S0, W @ S0


def completions(n, missing, S0, S1, starts):
    def fill(x):
        A, B = S0.copy(), S1.copy()
        for t, (i, j) in enumerate(missing):
            A[i, j] = A[j, i] = x[3 * t]; B[i, j] = x[3 * t + 1]; B[j, i] = x[3 * t + 2]
        return A, B

    def resid(x):
        A, B = fill(x)
        Wc = np.linalg.solve(A.T, B.T).T
        return np.concatenate([(A - Wc @ A @ Wc.T)[np.triu_indices(n, 1)], np.diag(Wc)])

    sd = np.sqrt(np.diag(S0)); found = []
    for _ in range(starts):
        x0 = np.concatenate([rng.uniform(-0.95, 0.95, 3) * sd[i] * sd[j] for i, j in missing])
        try:
            res = least_squares(resid, x0, method="lm", xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=1500)
        except np.linalg.LinAlgError:
            continue
        if np.abs(res.fun).max() > 1e-11:
            continue
        A, B = fill(res.x)
        if np.linalg.eigvalsh(A).min() <= 0:
            continue
        Wc = np.linalg.solve(A.T, B.T).T
        if np.diag(A - Wc @ A @ Wc.T).min() <= 0:
            continue
        if not any(np.abs(res.x - f).max() < 1e-7 for f, _, _ in found):
            found.append((res.x, Wc, A))
    return found


CASES = [(3, [(0, 1), (0, 2)], "N=3, neuron 0 only ever recorded alone (limit; as many equations as unknowns)"),
         (4, [(0, 1), (0, 2), (1, 3)], "N=4, three pairs missing (limit)"),
         (5, [(0, 1), (0, 2), (1, 3), (2, 4), (3, 4)], "N=5, five pairs missing (limit; as many equations as unknowns)")]
for n, missing, name in CASES:
    out = []
    for seed in (1, 2, 3):
        W, S0, S1 = instance(n, seed)
        found = completions(n, missing, S0, S1, starts=120)
        other = [Wc for _, Wc, _ in found if np.abs(Wc - W).max() > 1e-6]
        g = nx.Graph([(i, j) for i in range(n) for j in range(i + 1, n) if (i, j) not in missing]); g.add_nodes_from(range(n))
        comps = list(nx.connected_components(g))
        flip = ""
        if len(comps) > 1:
            T = np.diag([-1.0 if i in comps[0] else 1.0 for i in range(n)])
            flip = f", sign flip among them {any(np.abs(Wc - T @ W @ T).max() < 1e-6 for Wc in other)}"
        out.append(f"{len(found)} admissible, {len(other)} differ from the truth ({sum(Wc.min() >= -1e-12 for Wc in other)} with W >= 0{flip})")
    print(f"  {name}: " + "; ".join(out))

print("\n8. Two non-negative circuits with the same pooled data (N=3, neuron 0 only ever recorded alone)")
n, missing = 3, [(0, 1), (0, 2)]
W, S0, S1 = instance(n, 2)
D = np.diag(S0 - W @ S0 @ W.T)
alt = [(Wc, A) for _, Wc, A in completions(n, missing, S0, S1, starts=120)
       if np.abs(Wc - W).max() > 1e-6 and Wc.min() >= -1e-12]
for Wc, A in alt[:1]:
    Wc = np.where(np.abs(Wc) < 1e-12, 0.0, Wc)
    T0 = np.linalg.solve(np.eye(9) - np.kron(Wc, Wc), np.diag(np.diag(A - Wc @ A @ Wc.T)).reshape(-1)).reshape(3, 3)
    T1 = Wc @ T0
    obs = [(0, 0), (1, 1), (2, 2), (1, 2), (2, 1)]
    diff = max(max(abs(T0[i, j] - S0[i, j]), abs(T1[i, j] - S1[i, j])) for i, j in obs)
    np.set_printoptions(precision=4, suppress=True)
    print("  true W:\n", W, "\n  noise variances", D)
    print("  other W:\n", Wc, "\n  noise variances", np.diag(T0 - Wc @ T0 @ Wc.T))
    print(f"  spectral radii {max(abs(np.linalg.eigvals(W))):.4f} and {max(abs(np.linalg.eigvals(Wc))):.4f}; "
          f"largest difference in any recorded entry, recomputed from each circuit at full precision: {diff:.1e}")
    print(f"  same-time covariance of the unrecorded pairs (0,1), (0,2): true {S0[0,1]:.4f}, {S0[0,2]:.4f}; other {T0[0,1]:.4f}, {T0[0,2]:.4f}")
    print(f"  largest weight difference {np.abs(Wc - W).max():.4f}")
