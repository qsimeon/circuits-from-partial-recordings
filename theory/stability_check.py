"""Theory check of the May manuscript's stability claim (Sec. 2 and App. 'Spectral Radius and Stability').

Claim: for x_{t+1} = W phi(x_t) with 1-Lipschitz phi and rho(W) ~ 1 (or <= 1),
the autonomous map 'contracts' to the origin.

Checks:
 1. Non-negative W, rho(W) < 1: componentwise bound |dx_{t+1}| <= W |dx_t| gives
    convergence at geometric rate rho (weighted max norm). Expect fast decay.
 2. Non-negative W, rho(W) = 1 exactly (the paper's E-setting): origin still attracts
    (Lyapunov V = v^T |x|, v = left Perron vector), but there is no contraction constant
    below 1; decay near the origin is sub-geometric (cubic tanh term only).
 3. Signed W, rho(W) < 1: search for a nonzero fixed point or non-decaying orbit of
    x -> W tanh(x). rho(W) < 1 alone is not a sufficient global-stability condition.
 4. Appendix line: 'rho(W) <= 1 implies ||W^k|| <= C (1+eps)^k, ensuring bounded iterates.'
    Jordan block with rho = 1 shows linear iterates grow without bound.
"""
import numpy as np

rng = np.random.default_rng(0)
N = 15

def rand_nonneg(N, p=0.3):
    W = rng.random((N, N)) * (rng.random((N, N)) < p)
    np.fill_diagonal(W, 0)
    return W

def scale(W, r):
    return W * (r / max(abs(np.linalg.eigvals(W))))

def run(W, x0, T):
    x = x0.copy(); norms = []
    for _ in range(T):
        x = W @ np.tanh(x); norms.append(np.abs(x).max())
    return np.array(norms)

print("1. Non-negative W, rho = 0.9")
W = scale(rand_nonneg(N), 0.9)
n = run(W, rng.normal(0, 5, N), 400)
print(f"   |x|_inf at t=50,100,200,400: {n[49]:.2e} {n[99]:.2e} {n[199]:.2e} {n[399]:.2e}")
print(f"   empirical rate (t=200..400): {(n[399]/n[199])**(1/200):.4f}  (rho = 0.9)")

print("2. Non-negative W, rho = 1.0 (paper's default)")
W1 = scale(rand_nonneg(N), 1.0)
n = run(W1, rng.normal(0, 5, N), 20000)
for t in [100, 1000, 10000, 20000]:
    print(f"   t={t:>6}: |x|_inf = {n[t-1]:.3e}   sqrt(t)*|x| = {np.sqrt(t)*n[t-1]:.3f}")
print("   (sqrt(t)*|x| roughly constant => decay ~ t^-1/2: attracts, but no contraction rate < 1)")

print("3. Signed W, rho < 1: search for non-decaying orbits of x -> W tanh(x)")
found = 0; tried = 0
for trial in range(4000):
    n2 = rng.integers(2, 6)
    A = rng.normal(0, 1, (n2, n2))
    r = rng.uniform(0.5, 0.99)
    A = scale(A, r)
    x0 = rng.normal(0, 3, n2)
    nn = run(A, x0, 3000)
    tried += 1
    if nn[-1] > 1e-3 and nn[-500:].min() > 1e-3:
        found += 1
        if found <= 3:
            print(f"   N={n2} rho={r:.3f} ||W||_2={np.linalg.norm(A,2):.2f}: |x| after 3000 steps = {nn[-1]:.3f} (min over last 500 = {nn[-500:].min():.3f})")
            print("   W =", np.array2string(A, precision=3, suppress_small=True).replace("\n", "\n       "))
print(f"   {found} of {tried} random signed W with rho<1 had a persistent nonzero orbit")

print("4. Linear iterates with rho = 1, Jordan block")
J = np.array([[1.0, 1.0], [0.0, 1.0]])
x = np.array([0.0, 1.0])
for k in [1, 10, 100, 1000]:
    print(f"   k={k:>5}: |J^k x| = {np.linalg.norm(np.linalg.matrix_power(J, k) @ x):.1f}")

print("5. Refine the signed counterexample with a root finder")
from scipy.optimize import fsolve
W = np.array([[ 0.121,  0.893,  0.737,  0.209],
              [ 0.316,  0.263,  1.087,  0.729],
              [ 0.745,  0.054, -0.137, -0.283],
              [-0.361,  0.326, -1.237,  0.029]])
print("rho(W) with 3-decimal entries:", max(abs(np.linalg.eigvals(W))))
rng = np.random.default_rng(1)
x = rng.normal(0, 3, 4)
for _ in range(20000):
    x = W @ np.tanh(x)
x2 = W @ np.tanh(x)
print("orbit point:", x, " step change:", np.abs(x2 - x).max())
xs = fsolve(lambda z: W @ np.tanh(z) - z, x, xtol=1e-14)
print("fixed point x*:", xs, " residual:", np.abs(W @ np.tanh(xs) - xs).max())
J = W @ np.diag(1 - np.tanh(xs) ** 2)
print("Jacobian spectral radius at x*:", max(abs(np.linalg.eigvals(J))), "(<1 => x* is a stable nonzero equilibrium)")
