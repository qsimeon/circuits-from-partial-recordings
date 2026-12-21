import Mathlib
import SparseMatrixRecoveryLean.Contraction

/-!
# Statement 6: tanh is 1-Lipschitz

The nonlinearity in the paper's simulator is `tanh`. Its derivative is `1 / cosh² x`, which lies
in `(0, 1]` because `cosh x ≥ 1`, so `|tanh a − tanh b| ≤ |a − b|`. This discharges the Lipschitz
hypothesis of Statement 5 for the paper's model.
-/

namespace TanhLip

open Real

lemma hasDerivAt_tanh (x : ℝ) : HasDerivAt tanh (1 / cosh x ^ 2) x := by
  have h := (hasDerivAt_sinh x).div (hasDerivAt_cosh x) (cosh_pos x).ne'
  have e : (sinh / cosh) = tanh := by
    funext y; rw [Pi.div_apply, tanh_eq_sinh_div_cosh]
  rw [e] at h
  convert h using 1
  have hc : cosh x ≠ 0 := (cosh_pos x).ne'
  field_simp
  nlinarith [cosh_sq x]

theorem lipschitz : LipschitzWith 1 tanh := by
  refine lipschitzWith_of_nnNorm_deriv_le (fun x => (hasDerivAt_tanh x).differentiableAt) ?_
  intro x
  rw [(hasDerivAt_tanh x).deriv, ← NNReal.coe_le_coe, coe_nnNorm, NNReal.coe_one, Real.norm_eq_abs]
  have h1 : 1 ≤ cosh x := one_le_cosh x
  have hpos : 0 < cosh x ^ 2 := by positivity
  rw [abs_of_pos (by positivity)]
  rw [div_le_one hpos]
  nlinarith

theorem abs_sub_le (a b : ℝ) : |tanh a - tanh b| ≤ |a - b| := by
  have := lipschitz.dist_le_mul a b
  simpa [Real.dist_eq] using this

/-- Statement 5 for the paper's nonlinearity. -/
theorem tanh_contraction {n : Type*} [Fintype n] (W : Matrix n n ℝ) (hW : ∀ i j, 0 ≤ W i j)
    (u : n → ℝ) (hu : ∀ i, 0 ≤ u i) (ρ : ℝ) (hρ : ∀ j, ∑ i, u i * W i j ≤ ρ * u j)
    (x y : n → ℝ) :
    ∑ i, u i * |(W.mulVec (tanh ∘ x)) i - (W.mulVec (tanh ∘ y)) i| ≤
      ρ * ∑ j, u j * |x j - y j| :=
  Contraction.weighted W hW u hu ρ hρ tanh abs_sub_le x y

end TanhLip
