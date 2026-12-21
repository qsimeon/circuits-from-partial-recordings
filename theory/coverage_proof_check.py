"""Evidence for the sufficiency results added to COVERAGE.md (paper model unless stated).

1. Lemma 1: the deficiency equals the dimension of the kernel system (N), (Z) in the missing entries.
2. Lemma 2: the small-weight limit system never reports a smaller deficiency than the exact rank.
3. Theorem 6 (peeling) and Theorem 7 (one neuron carries every missing pair): exact full rank on
   patterns the theorems cover, at 8 to 18 neurons.
4. Reach of each certificate: all patterns up to seven neurons, and uniform random patterns at 15.
Exact ranks are computed modulo the prime of coverage_modrank at random points.
"""
import collections
import numpy as np, networkx as nx
from coverage_modrank import P, mm, solve_mod, rank_mod, moment_jacobian, coverage_rank, params, bound

rng = np.random.default_rng(20261216)
NPAR = lambda n: len(params(n, False)) + n
ATLAS = nx.graph_atlas_g()


def kernel_deficiency(n, missing):
    """dim of {(S, T) on the missing pairs : offdiag(S - T W' - W T' + W S W') = 0, diag((T - W S) S0^-1) = 0}."""
    W = rng.integers(1, P, (n, n)); np.fill_diagonal(W, 0)
    d = rng.integers(1, P, n)
    A = (np.eye(n * n, dtype=np.int64) - np.kron(W, W) % P) % P
    S0 = solve_mod(A, np.diag(d).reshape(-1, 1)).reshape(n, n)
    S0inv = solve_mod(S0, np.eye(n, dtype=np.int64))
    iu = np.triu_indices(n, 1)
    cols = []
    for (i, j) in missing:
        S = np.zeros((n, n), np.int64); S[i, j] = S[j, i] = 1
        T = np.zeros((n, n), np.int64)
        for S_, T_ in ((S, T),):
            pass
        units = [(S, T)]
        for (p, q) in ((i, j), (j, i)):
            T2 = np.zeros((n, n), np.int64); T2[p, q] = 1
            units.append((np.zeros((n, n), np.int64), T2))
        for S_, T_ in units:
            dD = (S_ - mm(T_, W.T) - mm(W, T_.T) + mm(mm(W, S_), W.T)) % P
            dW = mm((T_ - mm(W, S_)) % P, S0inv)
            cols.append(np.concatenate([dD[iu], np.diag(dW)]))
    return 3 * len(missing) - rank_mod(np.stack(cols, axis=1))


def limit_deficiency(n, missing, V):
    """Kernel dimension of the small-weight limit system (Lemma 2) at the zero-diagonal matrix V, D = I."""
    Ms = {frozenset(e) for e in missing}
    rec = [(a, b) for a in range(n) for b in range(a + 1, n) if frozenset((a, b)) not in Ms]
    VVt = mm(V, V.T)
    cols = []
    for (i, j) in missing:
        for (p, q) in ((i, j), (j, i)):
            Q = np.zeros((n, n), np.int64)
            Q[p, :] = (Q[p, :] + V[:, q]) % P
            Q[:, p] = (Q[:, p] + V[:, q]) % P
            S = np.zeros((n, n), np.int64)
            for (a, b) in missing:
                S[a, b] = S[b, a] = Q[a, b]
            dg = np.diag(mm(V, S)).copy()
            dg[p] = (dg[p] + VVt[q, p]) % P
            cols.append(np.concatenate([np.array([Q[a, b] for a, b in rec], np.int64), dg % P]))
    return len(cols) - rank_mod(np.stack(cols, axis=1))


def peelable(n, missing):
    deg = collections.Counter(); nbr = collections.defaultdict(set)
    for a, b in missing:
        deg[a] += 1; deg[b] += 1; nbr[a].add(b); nbr[b].add(a)
    done = [p for p in range(n) if deg[p] == 0]; rest = [p for p in range(n) if deg[p]]
    while rest:
        ok = [p for p in rest if sum(1 for b in done if b not in nbr[p]) >= deg[p]]
        if not ok:
            return False
        done.append(ok[0]); rest.remove(ok[0])
    return True


def randV(n):
    V = rng.integers(1, P, (n, n)); np.fill_diagonal(V, 0); return V


def exact_def(n, missing, J):
    return NPAR(n) - coverage_rank(J, n, missing)


def atlas_patterns(n):
    for g in ATLAS:
        if g.number_of_nodes() == n and 0 < g.number_of_edges() <= bound(n, False):
            yield list(g.edges())


print(f"prime modulus {P}\n")
print("1. Lemma 1: kernel-system deficiency equals the Jacobian deficiency (every pattern within the count)")
for n in range(3, 8):
    J = moment_jacobian(n, False, rng)
    agree = tot = 0
    for e in atlas_patterns(n):
        tot += 1; agree += kernel_deficiency(n, e) == exact_def(n, e, J)
    print(f"   N={n}: {agree}/{tot} agree")

print("\n2. Lemma 2: the small-weight limit never reports less than the exact deficiency (same patterns)")
for n in range(3, 8):
    J = moment_jacobian(n, False, rng); V = randV(n)
    below = tot = zero = 0
    for e in atlas_patterns(n):
        lim, ex = limit_deficiency(n, e, V), exact_def(n, e, J)
        tot += 1; below += lim < ex; zero += lim == 0
    print(f"   N={n}: {tot} patterns, limit below exact {below}, limit certifies identification in {zero}")

print("\n3. Theorems 6 and 7 against the exact rank")
pairs_of = lambda n: [(a, b) for a in range(n) for b in range(a + 1, n)]
for n in (8, 10, 12, 15, 18):
    J = moment_jacobian(n, False, rng)
    tested = fails = 0
    for t in range(400):
        m = int(rng.integers(1, bound(n, False) + 1)); prs = pairs_of(n)
        e = [prs[i] for i in rng.choice(len(prs), m, replace=False)]
        if peelable(n, e):
            tested += 1; fails += exact_def(n, e, J) != 0
        if tested >= 25:
            break
    star = 0
    for k in (1, 2, n // 2, n - 1):
        others = list(rng.permutation(np.arange(1, n))[:k])
        star += exact_def(n, [(0, int(j)) for j in others], J) == 0
    print(f"   N={n}: peelable random patterns {tested}, not identified {fails}; "
          f"one neuron carrying 1, 2, {n//2} or {n-1} missing pairs: identified in {star} of 4")

print("\n4. Reach of each certificate")
for n in range(3, 8):
    V = randV(n); c = collections.Counter()
    for e in atlas_patterns(n):
        c["patterns"] += 1; c["peeling"] += peelable(n, e); c["small-weight limit"] += limit_deficiency(n, e, V) == 0
    print(f"   N={n}: " + ", ".join(f"{k} {v}" for k, v in c.items()))
n = 15; V = randV(n); prs = pairs_of(n)
for m in (5, 10, 15, 20, 30, 40):
    c = collections.Counter()
    for t in range(40):
        e = [prs[i] for i in rng.choice(len(prs), m, replace=False)]
        c["peeling"] += peelable(n, e); c["small-weight limit"] += limit_deficiency(n, e, V) == 0
    print(f"   N=15, {m} uniform random missing pairs, 40 patterns: " + ", ".join(f"{k} {v}" for k, v in c.items()))
