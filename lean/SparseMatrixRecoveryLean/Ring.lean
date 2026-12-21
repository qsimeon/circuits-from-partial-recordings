import Mathlib

/-!
# Statement 4: the three-neuron ring and its time reversal

If the weights satisfy `W Wᵀ = Wᵀ W = c · 1`, as a ring of equal weights does, then `W` and
its transpose `Wᵀ` (the same ring wired the other way, which is the time reversal) have the
same scalar same-time covariance `σ · 1` under the same noise, and every single-neuron
autocovariance `(Wᵏ Σ₀)ᵢᵢ` agrees at every lag `k`. So recording one neuron at a time cannot tell
the two directions apart, although the circuits differ.
-/

open Matrix

namespace Ring

variable {n : Type*} [Fintype n] [DecidableEq n]

/-- The same-time equation for a scaled orthogonal circuit with scalar covariance. -/
lemma lyapunov (W : Matrix n n ℝ) (σ c : ℝ) (hW : W * Wᵀ = c • (1 : Matrix n n ℝ)) :
    σ • (1 : Matrix n n ℝ) = W * (σ • 1) * Wᵀ + ((1 - c) * σ) • 1 := by
  rw [Matrix.mul_smul, Matrix.mul_one, Matrix.smul_mul, hW, smul_smul, ← add_smul]
  congr 1
  ring

/-- Reversal: `W` and `Wᵀ` share the same-time covariance and every single-neuron
autocovariance at every lag. -/
theorem reversal (W : Matrix n n ℝ) (σ c : ℝ) (hW : W * Wᵀ = c • (1 : Matrix n n ℝ))
    (hW' : Wᵀ * W = c • (1 : Matrix n n ℝ)) :
    (σ • (1 : Matrix n n ℝ) = W * (σ • 1) * Wᵀ + ((1 - c) * σ) • 1) ∧
    (σ • (1 : Matrix n n ℝ) = Wᵀ * (σ • 1) * Wᵀᵀ + ((1 - c) * σ) • 1) ∧
    (∀ (k : ℕ) (i : n), ((Wᵀ) ^ k * (σ • 1)) i i = (W ^ k * (σ • 1)) i i) := by
  refine ⟨lyapunov W σ c hW, ?_, ?_⟩
  · exact lyapunov Wᵀ σ c (by rw [transpose_transpose]; exact hW')
  · intro k i
    simp only [Matrix.mul_smul, Matrix.mul_one, Matrix.smul_apply, smul_eq_mul]
    rw [← transpose_pow, transpose_apply]

/-- The ring 0 → 1 → 2 → 0 as a permutation matrix (row i, column j: weight from j onto i). -/
def P : Matrix (Fin 3) (Fin 3) ℝ := !![0, 0, 1; 1, 0, 0; 0, 1, 0]

lemma P_orth : P * Pᵀ = 1 ∧ Pᵀ * P = 1 := by
  constructor <;>
  · ext i j
    fin_cases i <;> fin_cases j <;> simp [P, Matrix.mul_apply, Fin.sum_univ_three]

/-- The two rings with weight `r ≠ 0` are different circuits with the same single-neuron data. -/
theorem three_ring (r σ : ℝ) (hr : r ≠ 0) :
    r • P ≠ (r • P)ᵀ ∧
    ∀ (k : ℕ) (i : Fin 3), (((r • P)ᵀ) ^ k * (σ • 1)) i i = ((r • P) ^ k * (σ • 1)) i i := by
  have h1 : (r • P) * (r • P)ᵀ = (r * r) • (1 : Matrix (Fin 3) (Fin 3) ℝ) := by
    rw [transpose_smul, Matrix.smul_mul, Matrix.mul_smul, P_orth.1, smul_smul]
  have h2 : (r • P)ᵀ * (r • P) = (r * r) • (1 : Matrix (Fin 3) (Fin 3) ℝ) := by
    rw [transpose_smul, Matrix.smul_mul, Matrix.mul_smul, P_orth.2, smul_smul]
  refine ⟨fun h => hr ?_, (reversal (r • P) σ (r * r) h1 h2).2.2⟩
  have := congrFun (congrFun h 1) 0
  simpa [P] using this

end Ring
