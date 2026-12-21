# Theory evidence

Run the commands below from the repository root with the project environment. The scripts use NumPy, SciPy, SymPy and NetworkX; the nine- and ten-neuron sweeps also require nauty's `geng` on `PATH`. Saved `.out.txt` files preserve the reference outputs; timings and numerical formatting can vary across library versions. Identification means generic local identification unless a script explicitly checks global uniqueness.

`coverage_modrank.py` supplies exact arithmetic modulo a prime, the moment Jacobian, the observation-count limit, and the proved cover-deficiency lower bound. Run `uv run python theory/coverage_modrank.py` to check imports; it has no console output. The other coverage scripts import its functions.

`coverage_check.py` checks the count and cover bounds, admissibility regularity, designed and sampled missing-pair patterns, and examples of global ambiguity. Run `uv run python theory/coverage_check.py`. This broad numerical survey can take several minutes.

`coverage_proof_check.py` compares the missing-moment kernel with the Jacobian, checks the small-weight system, and tests the peeling and single-neuron sufficient conditions. Run `uv run python theory/coverage_proof_check.py`. This survey runs in under a minute on the reference environment.

`coverage_exhaustive.py` checks the exact generic deficiency against the proved lower bound for every pattern up to eight neurons, up to relabeling. Run `uv run python theory/coverage_exhaustive.py`. The eight-neuron enumeration and ranks can take several minutes.

`coverage_exhaustive9.py` checks all 274,668 nine-neuron patterns in both diagonal models for Proposition 4. Run `uv run python theory/coverage_exhaustive9.py`. This is a long multiprocessing sweep; completed missing-pair counts in `theory/exhaustive9_results/` are reused. To recompute without overwriting the reference results, copy the script and `coverage_modrank.py` into a separate directory first.

`coverage_exhaustive10.py` checks all 12,005,168 ten-neuron patterns in both diagonal models for Proposition 4. Run `uv run python theory/coverage_exhaustive10.py`. This is a long multiprocessing sweep; completed missing-pair counts in `theory/exhaustive10_results/` are reused. To recompute without overwriting the reference results, copy the script and `coverage_modrank.py` into a separate directory first.

`coverage_limit_example9.py` checks the nine-neuron, 15-missing-pair example with exact generic deficiency zero but small-weight-limit nullity two. Run `uv run python theory/coverage_limit_example9.py`.

`global_identifiability_exact.py` solves an incomplete-coverage four-neuron instance exactly with a Groebner basis and tests positive definiteness, positive noise variances and stability for every solution. Run `uv run python theory/global_identifiability_exact.py`.

`identifiability_check.py` compares local numerical ranks for diagonal and unrestricted innovations and several lag ranges, then searches for alternative nonnegative circuits. Run `uv run python theory/identifiability_check.py`. The random-start nonlinear fits are not global proofs.

`stability_check.py` checks decay for nonnegative networks, a signed stable-linear/nonzero-nonlinear-equilibrium counterexample, and a unit-radius Jordan block. Run `uv run python theory/stability_check.py`.

`oracle_timing_check.py` compares explicitly time-misaligned and time-aligned input corrections, including full-observation exact recovery and partial-observation examples. Run `uv run python theory/oracle_timing_check.py`. The saved reference output predates the corrected estimator: its code-oracle equality is `True`; the current estimator instead agrees with the time-aligned oracle, so that diagnostic is expected to become `False` without changing the comparison numbers.

`methods_checks.py` reproduces the fixed-count and Bernoulli session bounds, E1 condition numbers, E3–E5 and E7 summary values, the positive-edge screening counterexample, and the raw-moment mean-bias example. Run `uv run python theory/methods_checks.py`.

`plot_coverage.py` enumerates missing-pair graphs with `geng -q n m:m`, applies `cover_deficiency` in the zero-diagonal model, and generates the coverage figure and per-count fractions. Run `uv run python theory/plot_coverage.py`. Each graph is counted once up to relabeling, not weighted by its number of labeled realizations. Proposition 4 makes the bound exact for the plotted sizes. The second panel compares the necessary observation-count limit with the sufficient guarantee for any pattern; these are not interchangeable thresholds.

All nine included figures are generated with `uv run python scripts/generate_all_figures.py`, using the saved coverage fractions. To recompute those fractions from graphs, run `uv run python theory/plot_coverage.py`. Run `uv run pytest -q tests` for the oracle-timing and plotting regressions.

`zero_diagonal_full_noise_check.py` compares the Jacobian rank with unrestricted noise covariance in the zero-diagonal and self-connection models (Table 5, cases G and H). Run `uv run python theory/zero_diagonal_full_noise_check.py`.

`experiment_coverage_check.py` gives, for each experimental design, the probability that a pair is never recorded together across the 50 sessions and the expected number of such pairs. Run `uv run python theory/experiment_coverage_check.py`.
