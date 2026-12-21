"""Every coverage pattern on ten neurons (12,005,168 up to relabeling, from nauty's geng), both models:
exact modular deficiency versus the proved lower bound. One random point per model and worker first;
any pattern where they differ is retried at three fresh points. Results per number of missing pairs
are saved as they finish, so a rerun skips finished counts."""
import json, os, subprocess, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np, networkx as nx
from coverage_modrank import moment_jacobian, coverage_rank, params, cover_deficiency

N = 10
OUT = Path(__file__).resolve().parent / "exhaustive10_results"
_J = {}


def init(seed):
    rng = np.random.default_rng(seed + os.getpid())
    for aut in (False, True):
        _J[aut] = moment_jacobian(N, aut, rng)
    _J["rng"] = rng


def check(line):
    g = nx.from_graph6_bytes(line)
    e = list(g.edges())
    res = []
    for aut in (False, True):
        NP = len(params(N, aut)) + N
        b = cover_deficiency(N, e, aut)
        d = NP - coverage_rank(_J[aut], N, e)
        if d != b:
            d = NP - max(coverage_rank(moment_jacobian(N, aut, _J["rng"]), N, e) for _ in range(3))
        res.append((d, b))
    return e, res


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    geng = sys.argv[1] if len(sys.argv) > 1 else "geng"
    t0 = time.time()
    with Pool(12, initializer=init, initargs=(20261217,)) as pool:
        for m in range(0, N * (N - 1) // 2 + 1):
            path = f"{OUT}/m{m:02d}.json"
            if os.path.exists(path):
                continue
            lines = subprocess.run([geng, "-q", str(N), f"{m}:{m}"], capture_output=True, check=True).stdout.split()
            out = pool.map(check, lines, chunksize=64)
            summary = {"missing_pairs": m, "patterns": len(out)}
            for k, name in enumerate(("paper_model", "self_connections")):
                summary[name + "_equal"] = sum(r[k][0] == r[k][1] for _, r in out)
                summary[name + "_mismatches"] = [(e, r[k]) for e, r in out if r[k][0] != r[k][1]][:20]
            json.dump(summary, open(path, "w"))
            print(f"m={m}: {len(out)} patterns; equal paper {summary['paper_model_equal']}, "
                  f"self {summary['self_connections_equal']} ({time.time() - t0:.0f} s)", flush=True)
    tot = [json.load(open(f"{OUT}/m{m:02d}.json")) for m in range(N * (N - 1) // 2 + 1)]
    print(f"total {sum(s['patterns'] for s in tot)} patterns; deficiency equals the bound in "
          f"{sum(s['paper_model_equal'] for s in tot)} (paper model) and {sum(s['self_connections_equal'] for s in tot)} (self-connections)")
