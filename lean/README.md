# Lean proofs

Seven lemmas behind the paper, checked by Lean 4 and Mathlib (toolchain in `lean-toolchain`), with no unproved steps.

| File | Statement |
|---|---|
| `SparseMatrixRecoveryLean/Recovery.lean` | Statement 1. If the one-step covariance is C₁ = W C₀ and C₀ is invertible, then W = C₁ C₀⁻¹, and no other weight matrix gives the same pair of covariances. |
| `SparseMatrixRecoveryLean/Oracle.lean` | Statement 2. If every neuron is observed and x_{t+1} = W φ(x_t) + b_{t+1} at every step, the oracle ((Y − B) Xᵀ)(Φ Xᵀ)⁻¹ returns W exactly. |
| `SparseMatrixRecoveryLean/SignFlip.lean` | Statement 3. Flipping the sign of a group of neurons (T = diag(±1)) turns a circuit W into T W T with the same diagonal noise; both moment equations still hold, every covariance between two neurons with the same sign is unchanged, and every weight across the group boundary is negated. So a coverage pattern that never records the group with the rest cannot identify signed weights globally. |
| `SparseMatrixRecoveryLean/Ring.lean` | Statement 4. A circuit with W Wᵀ = Wᵀ W = c·1, such as a ring of equal weights, and its transpose (the same ring wired the other way, its time reversal) have the same same-time covariance and the same single-neuron autocovariance at every lag. For the three-neuron ring with weight r ≠ 0 the two circuits differ, so single-neuron recordings cannot identify the direction. |
| `SparseMatrixRecoveryLean/Contraction.lean` | Statement 5. With non-negative weights, a 1-Lipschitz nonlinearity and a positive vector u with uᵀW ≤ ρ uᵀ (the left Perron vector, for an irreducible W), the update x ↦ W φ(x) shrinks every difference by ρ in the norm Σ uⱼ\|zⱼ\|. Below ρ = 1 this is a contraction; at ρ = 1 it gives no rate. |
| `SparseMatrixRecoveryLean/Tanh.lean` | Statement 6. tanh is 1-Lipschitz (its derivative is 1/cosh², at most 1), so Statement 5 holds for the paper's nonlinearity. |
| `SparseMatrixRecoveryLean/FixedPoint.lean` | Statement 7. Under the hypotheses of Statement 5 with u strictly positive and ρ < 1, the update x ↦ W φ(x) + c has at most one fixed point for any constant input c. |

Build with `lake build` (after `lake exe cache get` on a fresh clone, which downloads compiled Mathlib).

Not formalized: the existence of the left Perron vector for an irreducible non-negative W, which supplies u in Statements 5 and 7. Mathlib (v4.37.0) defines irreducible and primitive matrices (`Mathlib/LinearAlgebra/Matrix/Irreducible/Defs.lean`) but does not yet prove the Perron-Frobenius theorem. Any explicit positive u with uᵀW ≤ ρuᵀ works; u = 1 gives the column-sum condition.
