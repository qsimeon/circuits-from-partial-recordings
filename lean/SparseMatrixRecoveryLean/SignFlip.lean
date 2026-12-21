import Mathlib

/-!
# Statement 3: the sign-flip symmetry

Pick a group of neurons and flip its sign: `T = diagonal t` with `t i = ±1`. The circuit
`T W T` keeps every weight inside a group or between two neurons outside it and negates
every weight that crosses the group's boundary. With the same diagonal noise `D`, its
same-time covariance is `T Σ₀ T` and its one-step covariance is `T Σ₁ T`, so every entry
between two neurons with the same sign is unchanged. If the recorded pairs never join the
group to the rest, the two circuits give the same recorded data: this is why such a coverage
pattern never identifies signed weights globally.
-/

open Matrix

namespace SignFlip

variable {n : Type*} [Fintype n] [DecidableEq n]

/-- Multiplying twice by an involution cancels. -/
lemma cancel (T X : Matrix n n ℝ) (hT : T * T = 1) : T * (T * X) = X := by
  rw [← Matrix.mul_assoc, hT, Matrix.one_mul]

/-- Conjugating by a symmetric involution preserves the same-time (Lyapunov) equation. -/
theorem lag0 (T W S D : Matrix n n ℝ) (hT : T * T = 1) (hTt : Tᵀ = T)
    (h : S = W * S * Wᵀ + D) :
    T * S * T = (T * W * T) * (T * S * T) * (T * W * T)ᵀ + T * D * T := by
  have hWt : (T * W * T)ᵀ = T * Wᵀ * T := by
    rw [Matrix.transpose_mul, Matrix.transpose_mul, hTt, Matrix.mul_assoc]
  rw [hWt]
  conv_lhs => rw [h]
  simp only [Matrix.add_mul, Matrix.mul_add, Matrix.mul_assoc, cancel T _ hT]

/-- Conjugating by an involution preserves the one-step equation Σ₁ = W Σ₀. -/
theorem lag1 (T W S S₁ : Matrix n n ℝ) (hT : T * T = 1) (h : S₁ = W * S) :
    T * S₁ * T = (T * W * T) * (T * S * T) := by
  rw [h]
  simp only [Matrix.mul_assoc, cancel T _ hT]

/-- A sign pattern gives a symmetric involution. -/
lemma diag_involution (t : n → ℝ) (ht : ∀ i, t i * t i = 1) :
    diagonal t * diagonal t = 1 ∧ (diagonal t)ᵀ = diagonal t := by
  refine ⟨?_, diagonal_transpose t⟩
  rw [diagonal_mul_diagonal, ← diagonal_one]
  exact congrArg diagonal (funext ht)

/-- Diagonal noise is unchanged by the flip. -/
lemma noise_fixed (t d : n → ℝ) (ht : ∀ i, t i * t i = 1) :
    diagonal t * diagonal d * diagonal t = diagonal d := by
  rw [diagonal_mul_diagonal, diagonal_mul_diagonal]
  congr 1
  funext i
  calc t i * d i * t i = d i * (t i * t i) := by ring
    _ = d i := by rw [ht i, mul_one]

/-- Entries of the flipped matrix. -/
lemma entry (t : n → ℝ) (M : Matrix n n ℝ) (i j : n) :
    (diagonal t * M * diagonal t) i j = t i * M i j * t j := by
  simp [Matrix.mul_diagonal, Matrix.diagonal_mul]

/-- The symmetry. With signs `t`, the circuit `T W T` and the same diagonal noise satisfy both
moment equations with `T Σ₀ T` and `T Σ₁ T`; every covariance entry between two neurons with
the same sign is unchanged; and every weight between neurons with different signs is negated. -/
theorem sign_flip (t d : n → ℝ) (ht : ∀ i, t i * t i = 1) (W S S₁ : Matrix n n ℝ)
    (h0 : S = W * S * Wᵀ + diagonal d) (h1 : S₁ = W * S) :
    let T := diagonal t
    (T * S * T = (T * W * T) * (T * S * T) * (T * W * T)ᵀ + diagonal d) ∧
    (T * S₁ * T = (T * W * T) * (T * S * T)) ∧
    (∀ i j, t i = t j → (T * S * T) i j = S i j ∧ (T * S₁ * T) i j = S₁ i j) ∧
    (∀ i j, t i ≠ t j → (T * W * T) i j = -W i j) := by
  intro T
  obtain ⟨hT, hTt⟩ := diag_involution t ht
  have hval : ∀ i, t i = 1 ∨ t i = -1 := fun i => by
    have : (t i - 1) * (t i + 1) = 0 := by linear_combination ht i
    rcases mul_eq_zero.mp this with h | h
    · left; linarith
    · right; linarith
  refine ⟨?_, lag1 T W S S₁ hT h1, ?_, ?_⟩
  · rw [← noise_fixed t d ht]
    exact lag0 T W S (diagonal d) hT hTt h0
  · intro i j hij
    simp only [T, entry]
    rw [← hij]
    constructor
    · calc t i * S i j * t i = S i j * (t i * t i) := by ring
        _ = S i j := by rw [ht i, mul_one]
    · calc t i * S₁ i j * t i = S₁ i j * (t i * t i) := by ring
        _ = S₁ i j := by rw [ht i, mul_one]
  · intro i j hij
    simp only [T, entry]
    rcases hval i with hi | hi <;> rcases hval j with hj | hj
    · exact absurd (hi.trans hj.symm) hij
    · rw [hi, hj]; ring
    · rw [hi, hj]; ring
    · exact absurd (hi.trans hj.symm) hij

end SignFlip
