"""Exact (computer-algebra) global identifiability check for one instance with a never-co-observed pair.

Model: x_{t+1} = W x_t + e_t, e_t white with diagonal covariance Q, stationary (rho(W) < 1).
Design: N = 4 neurons, lags 0 and 1, every pair co-observed EXCEPT pair (0, 1).
Unobserved moments: s = Sigma0[0,1], u = Sigma1[0,1], v = Sigma1[1,0].
Given (s, u, v), Sigma0 and Sigma1 are complete and W = Sigma1 Sigma0^{-1}; Q diagonal requires
the off-diagonal entries of Sigma0 - Sigma1 Sigma0^{-1} Sigma1^T to vanish.
We solve that polynomial system exactly (Groebner basis) and list every solution.
If the true (s, u, v) is the only real solution with Sigma0 positive definite (and the implied Q
positive and W stable), then W is globally identified from this incomplete-coverage design.
"""
import sympy as sp

R = sp.Rational
W = sp.Matrix([[0, R(1, 5), R(1, 10), R(3, 10)],
               [R(1, 4), 0, R(1, 5), 0],
               [0, R(3, 10), 0, R(1, 5)],
               [R(1, 5), R(1, 10), R(1, 4), 0]])
Q = sp.diag(1, R(3, 2), R(4, 5), R(6, 5))
N = 4
print("rho(W) =", max(abs(complex(ev)) for ev in W.evalf().eigenvals()))

# exact stationary covariance: vec(S) = (I - W kron W)^{-1} vec(Q)
K = sp.kronecker_product(W, W)
vecS = (sp.eye(N * N) - K).LUsolve(sp.Matrix(Q.reshape(N * N, 1)))
S0 = sp.Matrix(N, N, list(vecS))
S1 = W * S0
assert sp.simplify(S0 - W * S0 * W.T - Q) == sp.zeros(N, N)

s, u, v = sp.symbols("s u v")
S0x = S0.copy(); S0x[0, 1] = s; S0x[1, 0] = s
S1x = S1.copy(); S1x[0, 1] = u; S1x[1, 0] = v
det = S0x.det()
M = det * S0x - S1x * S0x.adjugate() * S1x.T          # = det * (S0 - S1 S0^{-1} S1^T)
eqs = [sp.expand(M[i, j]) for i in range(N) for j in range(i + 1, N)]
truth = (S0[0, 1], S1[0, 1], S1[1, 0])
print("true (s, u, v) =", tuple(float(t) for t in truth))
print("equations vanish at truth:", all(sp.simplify(e.subs({s: truth[0], u: truth[1], v: truth[2]})) == 0 for e in eqs))

# saturate away det = 0 (Sigma0 must be invertible): add 1 - z*det
z = sp.symbols("z")
G = sp.groebner(eqs + [1 - z * det], z, u, v, s, order="lex")
print("Groebner basis size:", len(G.exprs), "; zero-dimensional ideal:", G.is_zero_dimensional)
for g in G.exprs:
    P = sp.Poly(g, z, u, v, s)
    print("  basis element: total degree", P.total_degree(), "; leading monomial", P.monoms()[0], "; variables", sorted(str(x) for x in g.free_symbols))
sols = sp.solve(G.exprs, [z, u, v, s], dict=True)
print("number of complex solutions:", len(sols))
real_pd = []
for sol in sols:
    vals = {k: sp.nsimplify(sol[k]) for k in (s, u, v)}
    if not all(sp.im(sp.N(vals[k], 30)) == 0 for k in vals):
        print("  complex solution:", {str(k): complex(sp.N(vals[k])) for k in vals}); continue
    S0c = S0x.subs(vals); S1c = S1x.subs(vals)
    pd = all(sp.N(S0c[:k, :k].det()) > 0 for k in range(1, N + 1))
    Wc = S1c * S0c.inv()
    Qc = S0c - Wc * S0c * Wc.T
    import numpy as np
    rho = max(abs(np.linalg.eigvals(np.array(sp.N(Wc, 30).tolist(), dtype=float))))
    is_truth = all(sp.simplify(vals[k] - t) == 0 for k, t in zip((s, u, v), truth))
    print(f"  real solution s={float(vals[s]):.6f} u={float(vals[u]):.6f} v={float(vals[v]):.6f}  "
          f"Sigma0 PD={pd}  diag Q>0={all(sp.N(Qc[i, i]) > 0 for i in range(N))}  rho(W)={rho:.4f}  truth={is_truth}")
    if pd: real_pd.append(is_truth)
print("admissible real solutions:", len(real_pd), "; all equal truth:", all(real_pd))
