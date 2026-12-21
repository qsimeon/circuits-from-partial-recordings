import Mathlib
import SparseMatrixRecoveryLean.Recovery

/-!
# Statement 2: the oracle's in-sample identity

Stack the recorded time steps as columns. `X` holds the states x_t, `Φ` the transformed states
φ(x_t), `Y` the next states x_{t+1} and `B` the inputs b_{t+1} that arrive with them. If every
neuron is observed and the simulator's update `x_{t+1} = W φ(x_t) + b_{t+1}` holds at every step,
then `(Y − B) Xᵀ = W (Φ Xᵀ)`, and the oracle `((Y − B) Xᵀ)(Φ Xᵀ)⁻¹` returns `W` exactly.
Pairing `x_{t+1}` with `b_t` instead, as the earlier code did, breaks the first equation.
-/

open Matrix

variable {n τ : Type*} [Fintype n] [DecidableEq n] [Fintype τ] {K : Type*} [Field K]

theorem oracle_exact (W : Matrix n n K) (X Φ Y B : Matrix n τ K) (h : Y = W * Φ + B)
    (hinv : IsUnit (Φ * Xᵀ).det) : W = ((Y - B) * Xᵀ) * (Φ * Xᵀ)⁻¹ := by
  have hYB : Y - B = W * Φ := by rw [h, add_sub_cancel_right]
  exact recover_W W (Φ * Xᵀ) ((Y - B) * Xᵀ) (by rw [hYB, Matrix.mul_assoc]) hinv
