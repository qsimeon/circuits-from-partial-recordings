"""Nine-neuron pattern with full generic rank whose small-weight limit system (Lemma 2) has nullity 2."""
import itertools, numpy as np
from coverage_modrank import P, rank_mod, mm, moment_jacobian, coverage_rank, params, cover_deficiency

def LV(n, missing, V):
    Ms = {frozenset(e) for e in missing}
    rec = [(a, b) for a in range(n) for b in range(a + 1, n) if frozenset((a, b)) not in Ms]
    mis = [(a, b) for a in range(n) for b in range(a + 1, n) if frozenset((a, b)) in Ms]
    VVt = mm(V, V.T)
    cols = []
    for (i, j) in mis:
        for (p, q) in ((i, j), (j, i)):
            Q = np.zeros((n, n), np.int64)
            Q[p, :] = (Q[p, :] + V[:, q]) % P
            Q[:, p] = (Q[:, p] + V[:, q]) % P
            S = np.zeros((n, n), np.int64)
            for (a, b) in mis:
                S[a, b] = S[b, a] = Q[a, b]
            dg = np.diag(mm(V, S)).copy()
            dg[p] = (dg[p] + VVt[q, p]) % P
            cols.append(np.concatenate([np.array([Q[a, b] for a, b in rec], np.int64), dg % P]))
    if not cols:
        return 0
    return len(cols) - rank_mod(np.stack(cols, axis=1))

def randV(n, rng):
    V = rng.integers(1, P, (n, n)); np.fill_diagonal(V, 0); return V

n=9
rec={frozenset(p) for p in itertools.combinations(range(2,9),2)}-{frozenset(x) for x in [(2,4),(4,5),(5,6)]}
rec|={frozenset(x) for x in [(0,2),(0,3),(1,3)]}
mis=[(a,b) for a,b in itertools.combinations(range(n),2) if frozenset((a,b)) not in rec]
print("missing", len(mis), "bound", cover_deficiency(n, mis, False))
rng=np.random.default_rng(7)
NP=len(params(n,False))+n
print("deficiency", min(NP-coverage_rank(moment_jacobian(n,False,rng),n,mis) for _ in range(2)))
print("limit nullity", min(LV(n,mis,randV(n,rng)) for _ in range(2)))
