import Mathlib

/-!
# Statement 1: recovering the weights from two lagged covariances

In the linear model `x_{t+1} = W x_t + ε_t` with noise uncorrelated with the current state,
the one-step covariance is `C₁ = W C₀`, where `C₀` is the same-time covariance. When every pair
of neurons is recorded together, both matrices are known, and if `C₀` is invertible the weights
follow as `W = C₁ C₀⁻¹`. No other weight matrix produces the same pair of covariances.
-/

open Matrix

variable {n : Type*} [Fintype n] [DecidableEq n] {K : Type*} [Field K]

/-- The pooled estimator returns the true weights from the population moments. -/
theorem recover_W (W C₀ C₁ : Matrix n n K) (h : C₁ = W * C₀) (hC₀ : IsUnit C₀.det) :
    W = C₁ * C₀⁻¹ := by
  rw [h, Matrix.mul_assoc, Matrix.mul_nonsing_inv _ hC₀, Matrix.mul_one]

/-- Two weight matrices that produce the same covariances are equal. -/
theorem W_unique (W W' C₀ C₁ : Matrix n n K) (h : C₁ = W * C₀) (h' : C₁ = W' * C₀)
    (hC₀ : IsUnit C₀.det) : W = W' := by
  rw [recover_W W C₀ C₁ h hC₀, recover_W W' C₀ C₁ h' hC₀]

/-- The one-step covariance identity itself: if the noise term is uncorrelated with the state
(`N = 0`), then `C₁ = W C₀ + N` reduces to `C₁ = W C₀`, so `recover_W` applies. -/
theorem recover_W_of_uncorrelated (W C₀ C₁ N : Matrix n n K) (h : C₁ = W * C₀ + N) (hN : N = 0)
    (hC₀ : IsUnit C₀.det) : W = C₁ * C₀⁻¹ :=
  recover_W W C₀ C₁ (by simpa [hN] using h) hC₀

/-- A concrete check over the reals: the statement specializes to real matrices. -/
example (W C₀ : Matrix (Fin 3) (Fin 3) ℝ) (hC₀ : IsUnit C₀.det) : W = (W * C₀) * C₀⁻¹ :=
  recover_W W C₀ (W * C₀) rfl hC₀
