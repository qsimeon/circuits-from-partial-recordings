"""Check the saved experiment results behind the paper's tables.

Run from the repository root: uv run python scripts/verify_saved_results.py
"""
import json
import math
import statistics
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "experiments" / "results"


def load(name):
    return json.loads((RESULTS / name).read_text())


def values(entry, key):
    return list(entry["distances"][key].values())


def median_inf(xs):
    """Median with a diverged fit (NaN) counted as an infinite error."""
    return statistics.median(math.inf if x is None or math.isnan(x) else x for x in xs)


# Completeness: E1 to E8 have 52 configurations of 10 circuits; E9 has 5 levels of 10.
configs = 0
for path in sorted(RESULTS.glob("E[1-8]_*.json")):
    entries = json.loads(path.read_text())
    configs += len(entries)
    for entry in entries:
        assert len(values(entry, "optimized_distance")) == 10, path.name
assert configs == 52, configs
e9 = load("E9_misregistration.json")
assert len(e9) == 5 and all(len(values(e, "optimized_distance")) == 10 for e in e9)
print("E1-E8: 52 configurations, 520 circuit repetitions. E9: 5 levels, 50 repetitions.")

# E6 medians (Table 3 of the paper).
table = {0.0: (None, 2.733, 1.561), 0.1: (0.051, 0.118, 0.118), 0.25: (0.038, 0.089, 0.084),
         0.5: (0.033, 0.079, 0.076), 1.0: (0.028, 0.086, 0.083), 2.0: (0.026, 0.110, 0.108),
         5.0: (0.026, 0.142, 0.143)}
for entry in load("E6_oracle_crossover.json"):
    gain = entry["config"]["stim_gain"]
    oracle, pooled, refined = (median_inf(values(entry, k)) for k in
                               ("oracle_distance", "estimate_distance", "optimized_distance"))
    want = table[gain]
    if want[0] is None:
        assert oracle < 1e-8, oracle
    else:
        assert f"{oracle:.3f}" == f"{want[0]:.3f}", (gain, oracle)
    assert f"{pooled:.3f}" == f"{want[1]:.3f}", (gain, pooled)
    assert f"{refined:.3f}" == f"{want[2]:.3f}", (gain, refined)
print("E6: oracle, pooled and refined medians match Table 3 at all 7 gains.")

# E9 summary values quoted in the text.
med = [statistics.median(values(e, "optimized_distance")) for e in e9]
assert [f"{m:.3f}" for m in med] == ["0.083", "0.095", "0.104", "0.125", "0.145"], med
spec = statistics.median(values(e9[0], "spectral_distance"))
cross = 0.1 + 0.1 * (spec - med[2]) / (med[3] - med[2])
assert 0.17 < cross < 0.18, cross
print(f"E9: refined medians match; crossing with Spec by linear interpolation at {cross:.3f}.")

# Every fit whose error is not finite or exceeds 10 (diverged).
print("Diverged or non-finite fits (error not finite or above 10):")
for path in sorted(RESULTS.glob("E*.json")):
    for entry in json.loads(path.read_text()):
        c = entry["config"]
        for key in ("estimate_distance", "optimized_distance"):
            for rep, x in entry["distances"].get(key, {}).items():
                if x is None or not math.isfinite(x) or x > 10:
                    print(f"  {path.stem}: gain {c.get('stim_gain')}, {c.get('num_measured')} of "
                          f"{c.get('num_nodes')} recorded, circuit {rep}, {key} = {x}")
