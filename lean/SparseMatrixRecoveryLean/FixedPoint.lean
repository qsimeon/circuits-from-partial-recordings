import Mathlib
import SparseMatrixRecoveryLean.Contraction

/-!
# Statement 7: one fixed point below the Perron bound

Under the hypotheses of Statement 5 with a strictly positive weight vector `u` and `ρ < 1`, the
noise-free update `x ↦ W φ(x) + c`, for any constant input `c`, has at most one fixed point.
Two fixed points `x` and `y` would satisfy `‖x − y‖ᵤ ≤ ρ ‖x − y‖ᵤ`, which forces `x = y`. This
is the property the paper's stability statement needs; the signed counterexample in the claim
comparison (a second, nonzero fixed point) shows it can fail without non-negative weights.
-/

open Matrix

namespace FixedPoint

variable {n : Type*} [Fintype n]

theorem unique (W : Matrix n n ℝ) (hW : ∀ i j, 0 ≤ W i j) (u : n → ℝ) (hu : ∀ i, 0 < u i)
    (ρ : ℝ) (hρ1 : ρ < 1) (hρ : ∀ j, ∑ i, u i * W i j ≤ ρ * u j) (φ : ℝ → ℝ)
    (hφ : ∀ a b, |φ a - φ b| ≤ |a - b|) (c x y : n → ℝ)
    (hx : x = W *ᵥ (φ ∘ x) + c) (hy : y = W *ᵥ (φ ∘ y) + c) : x = y := by
  set d := ∑ j, u j * |x j - y j| with hd
  have hdiff : ∀ i, x i - y i = (W *ᵥ (φ ∘ x)) i - (W *ᵥ (φ ∘ y)) i := by
    intro i
    have h1 := congrFun hx i
    have h2 := congrFun hy i
    simp only [Pi.add_apply] at h1 h2
    linarith
  have hle : d ≤ ρ * d := by
    have := Contraction.weighted W hW u (fun i => (hu i).le) ρ hρ φ hφ x y
    simpa [hd, hdiff] using this
  have hnn : 0 ≤ d := Finset.sum_nonneg fun j _ => mul_nonneg (hu j).le (abs_nonneg _)
  have hzero : d = 0 := by nlinarith
  have hterm := (Finset.sum_eq_zero_iff_of_nonneg
    (fun j _ => mul_nonneg (hu j).le (abs_nonneg (x j - y j)))).mp hzero
  funext j
  have := hterm j (Finset.mem_univ j)
  rcases mul_eq_zero.mp this with h | h
  · exact absurd h (hu j).ne'
  · exact sub_eq_zero.mp (abs_eq_zero.mp h)

end FixedPoint
