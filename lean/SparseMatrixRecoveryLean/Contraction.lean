import Mathlib

/-!
# Statement 5: contraction in a Perron-weighted norm

The update is `x ↦ W φ(x)` (plus an input that cancels in a difference). Suppose every weight
is non-negative, `φ` is 1-Lipschitz (as `tanh` is), and a positive weight vector `u` satisfies
`Σᵢ uᵢ Wᵢⱼ ≤ ρ uⱼ` for every `j` (for an irreducible `W`, the left Perron vector gives this with
`ρ` the spectral radius). Then in the weighted norm `‖z‖ᵤ = Σⱼ uⱼ |zⱼ|` the update shrinks every
difference by the factor `ρ`. With `ρ < 1` this is a contraction; at `ρ = 1` it gives no rate,
which is the gap in the paper's stability statement.
-/

open Matrix

namespace Contraction

variable {n : Type*} [Fintype n]

theorem weighted (W : Matrix n n ℝ) (hW : ∀ i j, 0 ≤ W i j) (u : n → ℝ) (hu : ∀ i, 0 ≤ u i)
    (ρ : ℝ) (hρ : ∀ j, ∑ i, u i * W i j ≤ ρ * u j) (φ : ℝ → ℝ)
    (hφ : ∀ a b, |φ a - φ b| ≤ |a - b|) (x y : n → ℝ) :
    ∑ i, u i * |(W *ᵥ (φ ∘ x)) i - (W *ᵥ (φ ∘ y)) i| ≤ ρ * ∑ j, u j * |x j - y j| := by
  have row : ∀ i, |(W *ᵥ (φ ∘ x)) i - (W *ᵥ (φ ∘ y)) i| ≤ ∑ j, W i j * |x j - y j| := by
    intro i
    have hdiff : (W *ᵥ (φ ∘ x)) i - (W *ᵥ (φ ∘ y)) i = ∑ j, W i j * (φ (x j) - φ (y j)) := by
      simp only [mulVec, dotProduct, Function.comp, ← Finset.sum_sub_distrib, mul_sub]
    rw [hdiff]
    calc |∑ j, W i j * (φ (x j) - φ (y j))| ≤ ∑ j, |W i j * (φ (x j) - φ (y j))| :=
          Finset.abs_sum_le_sum_abs _ _
      _ = ∑ j, W i j * |φ (x j) - φ (y j)| := by
          congr 1; funext j; rw [abs_mul, abs_of_nonneg (hW i j)]
      _ ≤ ∑ j, W i j * |x j - y j| :=
          Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (hφ _ _) (hW i j)
  calc ∑ i, u i * |(W *ᵥ (φ ∘ x)) i - (W *ᵥ (φ ∘ y)) i|
      ≤ ∑ i, u i * ∑ j, W i j * |x j - y j| :=
        Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (row i) (hu i)
    _ = ∑ j, (∑ i, u i * W i j) * |x j - y j| := by
        simp only [Finset.mul_sum, Finset.sum_mul, mul_assoc]
        exact Finset.sum_comm
    _ ≤ ∑ j, (ρ * u j) * |x j - y j| :=
        Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_right (hρ j) (abs_nonneg _)
    _ = ρ * ∑ j, u j * |x j - y j| := by
        rw [Finset.mul_sum]; congr 1; funext j; ring

end Contraction
