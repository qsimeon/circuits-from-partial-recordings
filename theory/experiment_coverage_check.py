"""Expected pair coverage of the experiment designs.

Each session records a uniform random subset of m of N neurons (experiments/core.py),
and K sessions are pooled. A pair is never recorded together with probability
(1 - m(m-1)/(N(N-1)))^K, independently of the pair.
"""
from math import comb

K = 50
designs = [(15, 5), (15, 8), (15, 10), (15, 12), (15, 15), (30, 20), (159, 106), (300, 200)]
print(f"{'N':>4} {'m':>4} {'P(pair missing)':>16} {'E[missing pairs]':>17} {'of pairs':>9}")
for N, m in designs:
    q = (1 - m * (m - 1) / (N * (N - 1))) ** K
    print(f"{N:>4} {m:>4} {q:>16.3e} {comb(N, 2) * q:>17.3e} {comb(N, 2):>9}")
