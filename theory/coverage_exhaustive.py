"""Every coverage pattern, with any number of missing pairs, up to relabeling, for 3 to 8 neurons in
the paper's model and 2 to 8 with self-connections: exact modular deficiency versus the proved lower
bound (Proposition 4). Patterns up to seven neurons come from the networkx graph atlas; eight-neuron
patterns are generated edge by edge up to 14 missing pairs, and the rest are their complements."""
import collections, itertools, time
import numpy as np, networkx as nx
from coverage_modrank import moment_jacobian, coverage_rank, params, cover_deficiency


def graphs(n, emax):
    allpairs = list(itertools.combinations(range(n), 2))
    level = [nx.empty_graph(n)]; out = list(level)
    for k in range(1, emax + 1):
        buckets = collections.defaultdict(list); new = []
        for g in level:
            for e in allpairs:
                if g.has_edge(*e):
                    continue
                h = g.copy(); h.add_edge(*e)
                key = (tuple(sorted(d for _, d in h.degree())), nx.weisfeiler_lehman_graph_hash(h, iterations=4))
                if any(nx.is_isomorphic(h, o) for o in buckets[key]):
                    continue
                buckets[key].append(h); new.append(h)
        level = new; out += new
    return out


rng = np.random.default_rng(20261217)
t0 = time.time()
by_n = {n: [g for g in nx.graph_atlas_g() if g.number_of_nodes() == n] for n in range(2, 8)}
low = graphs(8, 14)
by_n[8] = low + [nx.complement(g) for g in low if g.number_of_edges() < 14]
for n, gs in by_n.items():
    for aut in (False, True):
        if n == 2 and not aut:
            continue
        NP = len(params(n, aut)) + n
        Js = [moment_jacobian(n, aut, rng) for _ in range(3)]
        equal = 0; bad = []
        for g in gs:
            e = list(g.edges())
            d = NP - max(coverage_rank(J, n, e) for J in Js)
            b = cover_deficiency(n, e, aut)
            equal += d == b
            if d != b:
                bad.append((e, d, b))
        print(f"N={n} " + ("self-connections free" if aut else "paper model") +
              f": {len(gs)} patterns, deficiency equals the bound in {equal}", flush=True)
        for x in bad[:5]:
            print("   mismatch", x)
print(f"done ({time.time() - t0:.0f} s)")
