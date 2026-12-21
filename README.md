# Which partial recordings identify a neural circuit?

Code, saved results and Lean proofs for the paper *Which Partial Recordings Identify a Neural Circuit? Coverage Conditions and a Pooled-Covariance Estimator* (Quilee Simeon, arXiv:2603.18497).

Imaging rarely records a whole circuit at once. Each session sees a few neurons, and the connectivity matrix has to be inferred from the same-time and one-step covariances of the pairs that were recorded together. The paper asks which recording designs still determine the circuit when some pairs are never recorded together, and studies a pooled-covariance estimator on synthetic circuits.

## Layout

| Folder | Contents |
|---|---|
| `theory/` | One script per theoretical computation (coverage conditions, exhaustive enumeration up to ten neurons, identifiability examples, stability), each with its saved output `.out.txt`. `theory/README.md` maps them to the paper. |
| `experiments/` | Simulator, estimators and the runners for experiments E1 to E9; saved results in `experiments/results/`. |
| `scripts/` | `generate_all_figures.py` rebuilds every figure in the paper from the saved results; `verify_saved_results.py` checks the saved result inventory. |
| `tests/` | Regression tests for the oracle timing and the figure data. |
| `lean/` | Lean 4 / Mathlib proofs of seven lemmas (Appendix C of the paper). |
| `paper/` | LaTeX source, bibliography and figures. |

Appendix J of the paper lists the saved result and script behind every reported number.

## Reproduce

Requires [uv](https://docs.astral.sh/uv/). The nine- and ten-neuron enumerations also need nauty's `geng` on `PATH`.

```sh
uv sync
uv run python scripts/generate_all_figures.py      # every figure, from saved results (about a minute)
uv run pytest -q tests                              # regression tests
uv run python experiments/run_experiments.py        # rerun E1 to E8 (about ten minutes on a laptop)
uv run python experiments/run_misregistration.py    # rerun E9
uv run python theory/coverage_exhaustive.py         # exact coverage results up to eight neurons
```

Each theory script writes the same output as its saved `.out.txt`; `theory/README.md` gives run times and which outputs can differ in the last digit across library versions.

Lean proofs, with [elan](https://github.com/leanprover/elan) installed:

```sh
cd lean && lake exe cache get && lake build
```

## Licence

MIT.
