module

public import Paper.Math.Bootstrap.DiscreteBihari
import Mathlib.Tactic

/-!
# Chapter 5 — Anisotropic `(B_ℓ, α)`-Bootstrap & Canonical `α = 1/L`
-/

namespace Paper.Math.Bootstrap

open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 2: Theorem 1.3 (Anisotropic `(B_ℓ, α)`-Bootstrap & Canonical `α = 1/L`) -/

lemma erase_nonempty {L : ℕ} (hL : 1 ≤ L) (ℓ : Fin (L + 1)) :
    (Finset.univ.erase ℓ : Finset (Fin (L + 1))).Nonempty := by
  have hcard : 0 < (Finset.univ.erase ℓ : Finset (Fin (L + 1))).card := by
    rw [Finset.card_erase_of_mem (Finset.mem_univ ℓ), Finset.card_univ, Fintype.card_fin]
    omega
  exact Finset.card_pos.mp hcard

/-- Off-target initialization spectral product `P_{0, -ℓ} = ∏_{r ≠ ℓ} ρ_r`. -/
def P0_excl {L : ℕ} (ℓ : Fin (L + 1)) (ρ : Fin (L + 1) → ℝ) : ℝ :=
  ∏ r ∈ Finset.univ.erase ℓ, ρ r

lemma P0_excl_pos {L : ℕ} (ℓ : Fin (L + 1)) {ρ : Fin (L + 1) → ℝ} (hρ : ∀ s, 0 < ρ s) :
    0 < P0_excl ℓ ρ :=
  Finset.prod_pos fun r _ => hρ r

/-- Explicit spectral horizon `T_spec^{(ℓ)}(B_ℓ, α)`. -/
def T_spec {L : ℕ} (hL : 1 ≤ L) (ℓ : Fin (L + 1)) (D_CE R B_ℓ α : ℝ)
    (ρ : Fin (L + 1) → ℝ) : ℝ :=
  min ((B_ℓ - ρ ℓ) / ((1 + α) ^ L * D_CE * R * P0_excl ℓ ρ))
    ((Finset.univ.erase ℓ).inf' (erase_nonempty hL ℓ) fun s =>
      (α * ρ s ^ 2) / ((1 + α) ^ (L - 1) * D_CE * R * B_ℓ * P0_excl ℓ ρ))

lemma T_spec_pos {L : ℕ} (hL : 1 ≤ L) (ℓ : Fin (L + 1))
    {D_CE R B_ℓ α : ℝ} (hD : 0 < D_CE) (hR : 0 < R) (hα : 0 < α)
    {ρ : Fin (L + 1) → ℝ} (hρ : ∀ s, 0 < ρ s) (hB : ρ ℓ < B_ℓ) :
    0 < T_spec hL ℓ D_CE R B_ℓ α ρ := by
  have hP0 : 0 < P0_excl ℓ ρ := P0_excl_pos ℓ hρ
  have hB_pos : 0 < B_ℓ := lt_trans (hρ ℓ) hB
  have h1α : 0 < 1 + α := by linarith
  unfold T_spec
  rw [lt_min_iff]
  refine ⟨div_pos (by linarith) (by positivity), ?_⟩
  rw [Finset.lt_inf'_iff]
  intro s _
  have hρs : 0 < ρ s := hρ s
  exact div_pos (by positivity) (by positivity)

/-- Linear-in-`t` layerwise displacement envelope `Δ_s(t)`. -/
def Δ_env {L : ℕ} (ℓ : Fin (L + 1)) (η D_CE R B_ℓ α : ℝ)
    (ρ : Fin (L + 1) → ℝ) (t : ℕ) (s : Fin (L + 1)) : ℝ :=
  if s = ℓ then
    η * (t : ℝ) * D_CE * R * (1 + α) ^ L * P0_excl ℓ ρ
  else
    η * (t : ℝ) * D_CE * R * B_ℓ * (1 + α) ^ (L - 1) * (P0_excl ℓ ρ / ρ s)

/-- Linear-in-`t` layerwise spectral envelope `Λ_s(t) = ρ_s + Δ_s(t)`. -/
def Λ_env {L : ℕ} (ℓ : Fin (L + 1)) (η D_CE R B_ℓ α : ℝ)
    (ρ : Fin (L + 1) → ℝ) (t : ℕ) (s : Fin (L + 1)) : ℝ :=
  ρ s + Δ_env ℓ η D_CE R B_ℓ α ρ t s

/-- Static spectral box ceiling `Λ_s^{max}` (`B_ℓ` for `s = ℓ`, `(1 + α) ρ_s` for `s ≠ ℓ`). -/
def Λ_max {L : ℕ} (ℓ : Fin (L + 1)) (B_ℓ α : ℝ) (ρ : Fin (L + 1) → ℝ) (s : Fin (L + 1)) : ℝ :=
  if s = ℓ then B_ℓ else (1 + α) * ρ s

/-- Upstream spectral product `Λ_{up, ℓ}(t) = ∏_{s < ℓ} Λ_s(t)`. -/
def Λ_up_env {L : ℕ} (ℓ : Fin (L + 1)) (η D_CE R B_ℓ α : ℝ)
    (ρ : Fin (L + 1) → ℝ) (t : ℕ) : ℝ :=
  ∏ s ∈ Finset.univ.filter (fun s : Fin (L + 1) => s.val < ℓ.val),
    Λ_env ℓ η D_CE R B_ℓ α ρ t s

/-- Downstream Jacobian spectral product `Λ_{down, ℓ}(t) = ∏_{s > ℓ + 1} Λ_s(t)`. -/
def Λ_down_env {L : ℕ} (ℓ : Fin (L + 1)) (η D_CE R B_ℓ α : ℝ)
    (ρ : Fin (L + 1) → ℝ) (t : ℕ) : ℝ :=
  ∏ s ∈ Finset.univ.filter (fun s : Fin (L + 1) => ℓ.val + 1 < s.val),
    Λ_env ℓ η D_CE R B_ℓ α ρ t s

/-- Effective readout downstream product `Λ̃_{down, ℓ}(t) = ∏_{s > ℓ} Λ_s(t)`. -/
def Λ_down_tilde_env {L : ℕ} (ℓ : Fin (L + 1)) (η D_CE R B_ℓ α : ℝ)
    (ρ : Fin (L + 1) → ℝ) (t : ℕ) : ℝ :=
  ∏ s ∈ Finset.univ.filter (fun s : Fin (L + 1) => ℓ.val < s.val),
    Λ_env ℓ η D_CE R B_ℓ α ρ t s

/-- Theorem 1.3(1): Anisotropic `(B_ℓ, α)`-bootstrap for arbitrary depth `L ≥ 1`. -/
theorem anisotropic_multilayer_spectral_bootstrap {L : ℕ} (hL : 1 ≤ L) (ℓ : Fin (L + 1))
    {η D_CE R B_ℓ α : ℝ} (hη : 0 < η) (hD : 0 < D_CE) (hR : 0 < R) (hα : 0 < α)
    (ρ : Fin (L + 1) → ℝ) (hρ : ∀ s, 0 < ρ s) (hB : ρ ℓ < B_ℓ)
    (W_norm Δ_norm : ℕ → Fin (L + 1) → ℝ)
    (hW_nonneg : ∀ τ s, 0 ≤ W_norm τ s)
    (h0 : ∀ s, W_norm 0 s ≤ ρ s ∧ Δ_norm 0 s = 0)
    (hstep : ∀ τ s,
      let g_bound := D_CE * R * ∏ r ∈ Finset.univ.erase s, W_norm τ r
      W_norm (τ + 1) s ≤ W_norm τ s + η * g_bound ∧
      Δ_norm (τ + 1) s ≤ Δ_norm τ s + η * g_bound)
    (t : ℕ) (ht : η * (t : ℝ) ≤ T_spec hL ℓ D_CE R B_ℓ α ρ) :
    (∀ s, Δ_norm t s ≤ Δ_env ℓ η D_CE R B_ℓ α ρ t s) ∧
    (∀ s, W_norm t s ≤ Λ_env ℓ η D_CE R B_ℓ α ρ t s) ∧
    (∀ s, Λ_env ℓ η D_CE R B_ℓ α ρ t s ≤ Λ_max ℓ B_ℓ α ρ s) ∧
    (W_norm t ℓ ≤ B_ℓ) ∧
    (∀ s, s ≠ ℓ → W_norm t s ≤ (1 + α) * ρ s) := by
  have hP0 : 0 < P0_excl ℓ ρ := P0_excl_pos ℓ hρ
  have hB_pos : 0 < B_ℓ := lt_trans (hρ ℓ) hB
  have h1α_pos : 0 < 1 + α := by linarith
  have hΛ_le_max : ∀ τ : ℕ, η * (τ : ℝ) ≤ T_spec hL ℓ D_CE R B_ℓ α ρ →
      ∀ s, Λ_env ℓ η D_CE R B_ℓ α ρ τ s ≤ Λ_max ℓ B_ℓ α ρ s := by
    intro τ hτ s
    unfold Λ_env Δ_env Λ_max
    by_cases hs : s = ℓ
    · subst hs
      simp only [↓reduceIte]
      have h1 : η * (τ : ℝ) ≤ (B_ℓ - ρ s) / ((1 + α) ^ L * D_CE * R * P0_excl s ρ) :=
        le_trans hτ (min_le_left _ _)
      have hden : 0 < (1 + α) ^ L * D_CE * R * P0_excl s ρ := by positivity
      have hmul := (le_div_iff₀ hden).mp h1
      linarith
    · simp only [hs, ↓reduceIte]
      have hs_mem : s ∈ Finset.univ.erase ℓ := Finset.mem_erase.mpr ⟨hs, Finset.mem_univ s⟩
      have h1 : η * (τ : ℝ) ≤
          (α * ρ s ^ 2) / ((1 + α) ^ (L - 1) * D_CE * R * B_ℓ * P0_excl ℓ ρ) :=
        le_trans hτ (le_trans (min_le_right _ _) (Finset.inf'_le _ hs_mem))
      have hden : 0 < (1 + α) ^ (L - 1) * D_CE * R * B_ℓ * P0_excl ℓ ρ := by positivity
      have hmul := (le_div_iff₀ hden).mp h1
      have hρs : 0 < ρ s := hρ s
      have hΔ : η * (τ : ℝ) * D_CE * R * B_ℓ * (1 + α) ^ (L - 1) * (P0_excl ℓ ρ / ρ s) ≤
          α * ρ s := by
        rw [show η * (τ : ℝ) * D_CE * R * B_ℓ * (1 + α) ^ (L - 1) * (P0_excl ℓ ρ / ρ s) =
            (η * (τ : ℝ) * ((1 + α) ^ (L - 1) * D_CE * R * B_ℓ * P0_excl ℓ ρ)) / ρ s by ring]
        rw [div_le_iff₀ hρs]
        nlinarith
      linarith
  have hmain : ∀ τ : ℕ, η * (τ : ℝ) ≤ T_spec hL ℓ D_CE R B_ℓ α ρ →
      (∀ s, Δ_norm τ s ≤ Δ_env ℓ η D_CE R B_ℓ α ρ τ s) ∧
      (∀ s, W_norm τ s ≤ Λ_env ℓ η D_CE R B_ℓ α ρ τ s) := by
    intro τ
    induction τ with
    | zero =>
      intro _
      refine ⟨fun s => ?_, fun s => ?_⟩
      · rw [(h0 s).2]; unfold Δ_env; split_ifs <;> simp
      · unfold Λ_env Δ_env; split_ifs <;> simpa using (h0 s).1
    | succ τ ih =>
      intro hτ1
      have hτ : η * (τ : ℝ) ≤ T_spec hL ℓ D_CE R B_ℓ α ρ := by
        have hle : (τ : ℝ) ≤ ((τ + 1 : ℕ) : ℝ) := by exact_mod_cast Nat.le_succ τ
        exact le_trans (mul_le_mul_of_nonneg_left hle hη.le) hτ1
      obtain ⟨ihΔ, ihW⟩ := ih hτ
      have hW_max : ∀ r, W_norm τ r ≤ Λ_max ℓ B_ℓ α ρ r := fun r =>
        le_trans (ihW r) (hΛ_le_max τ hτ r)
      have hg_bound : ∀ s,
          η * (D_CE * R * ∏ r ∈ Finset.univ.erase s, W_norm τ r) ≤
            Δ_env ℓ η D_CE R B_ℓ α ρ (τ + 1) s - Δ_env ℓ η D_CE R B_ℓ α ρ τ s := by
        intro s
        by_cases hs : s = ℓ
        · subst hs
          have hprod : ∏ r ∈ Finset.univ.erase s, W_norm τ r ≤
              (1 + α) ^ L * P0_excl s ρ := by
            calc ∏ r ∈ Finset.univ.erase s, W_norm τ r
                ≤ ∏ r ∈ Finset.univ.erase s, ((1 + α) * ρ r) :=
                  prod_le_prod_of_nonneg _ (fun r _ => hW_nonneg τ r) fun r hr => by
                    have hr_ne : r ≠ s := (Finset.mem_erase.mp hr).1
                    simpa [Λ_max, hr_ne] using hW_max r
              _ = (1 + α) ^ (Finset.univ.erase s).card * ∏ r ∈ Finset.univ.erase s, ρ r := by
                  rw [Finset.prod_mul_distrib, Finset.prod_const]
              _ = (1 + α) ^ L * P0_excl s ρ := by
                  rw [Finset.card_erase_of_mem (Finset.mem_univ s), Finset.card_univ,
                    Fintype.card_fin]
                  rfl
          have hdiff : Δ_env s η D_CE R B_ℓ α ρ (τ + 1) s - Δ_env s η D_CE R B_ℓ α ρ τ s =
              η * (D_CE * R * ((1 + α) ^ L * P0_excl s ρ)) := by
            unfold Δ_env; simp only [↓reduceIte]; push_cast; ring
          rw [hdiff]
          exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hprod (by positivity)) hη.le
        · have hℓ_mem : ℓ ∈ Finset.univ.erase s := Finset.mem_erase.mpr ⟨Ne.symm hs, Finset.mem_univ ℓ⟩
          have hs_mem : s ∈ Finset.univ.erase ℓ := Finset.mem_erase.mpr ⟨hs, Finset.mem_univ s⟩
          have herase_comm : (Finset.univ.erase s).erase ℓ = (Finset.univ.erase ℓ).erase s :=
            Finset.erase_right_comm
          have hcard2 : ((Finset.univ.erase s).erase ℓ).card = L - 1 := by
            rw [Finset.card_erase_of_mem hℓ_mem, Finset.card_erase_of_mem (Finset.mem_univ s),
              Finset.card_univ, Fintype.card_fin]
            omega
          have hP0_div : ∏ r ∈ (Finset.univ.erase s).erase ℓ, ρ r = P0_excl ℓ ρ / ρ s := by
            rw [herase_comm]
            have hmul_eq := Finset.mul_prod_erase (Finset.univ.erase ℓ) ρ hs_mem
            have hρs_ne : ρ s ≠ 0 := (hρ s).ne'
            dsimp [P0_excl]
            rw [← hmul_eq, mul_div_cancel_left₀ _ hρs_ne]
          have hprod : ∏ r ∈ Finset.univ.erase s, W_norm τ r ≤
              B_ℓ * (1 + α) ^ (L - 1) * (P0_excl ℓ ρ / ρ s) := by
            rw [← Finset.mul_prod_erase (Finset.univ.erase s) (W_norm τ) hℓ_mem]
            have hℓ_le : W_norm τ ℓ ≤ B_ℓ := by simpa [Λ_max] using hW_max ℓ
            have hrest : ∏ r ∈ (Finset.univ.erase s).erase ℓ, W_norm τ r ≤
                (1 + α) ^ (L - 1) * (P0_excl ℓ ρ / ρ s) := by
              calc ∏ r ∈ (Finset.univ.erase s).erase ℓ, W_norm τ r
                  ≤ ∏ r ∈ (Finset.univ.erase s).erase ℓ, ((1 + α) * ρ r) :=
                    prod_le_prod_of_nonneg _ (fun r _ => hW_nonneg τ r) fun r hr => by
                      have hr_ne : r ≠ ℓ := (Finset.mem_erase.mp hr).1
                      simpa [Λ_max, hr_ne] using hW_max r
                _ = (1 + α) ^ ((Finset.univ.erase s).erase ℓ).card *
                      ∏ r ∈ (Finset.univ.erase s).erase ℓ, ρ r := by
                    rw [Finset.prod_mul_distrib, Finset.prod_const]
                _ = (1 + α) ^ (L - 1) * (P0_excl ℓ ρ / ρ s) := by
                    rw [hcard2, hP0_div]
            have hrest_nn : 0 ≤ ∏ r ∈ (Finset.univ.erase s).erase ℓ, W_norm τ r :=
              Finset.prod_nonneg fun r _ => hW_nonneg τ r
            calc W_norm τ ℓ * ∏ r ∈ (Finset.univ.erase s).erase ℓ, W_norm τ r
                ≤ B_ℓ * ((1 + α) ^ (L - 1) * (P0_excl ℓ ρ / ρ s)) :=
                  mul_le_mul hℓ_le hrest hrest_nn hB_pos.le
              _ = B_ℓ * (1 + α) ^ (L - 1) * (P0_excl ℓ ρ / ρ s) := by ring
          have hdiff : Δ_env ℓ η D_CE R B_ℓ α ρ (τ + 1) s - Δ_env ℓ η D_CE R B_ℓ α ρ τ s =
              η * (D_CE * R * (B_ℓ * (1 + α) ^ (L - 1) * (P0_excl ℓ ρ / ρ s))) := by
            unfold Δ_env; simp only [hs, ↓reduceIte]; push_cast; ring
          rw [hdiff]
          exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hprod (by positivity)) hη.le
      refine ⟨fun s => ?_, fun s => ?_⟩
      · have hst := (hstep τ s).2
        have hgb := hg_bound s
        linarith [ihΔ s]
      · have hst := (hstep τ s).1
        have hgb := hg_bound s
        have hW := ihW s
        unfold Λ_env at hW ⊢
        linarith
  obtain ⟨hΔ, hW⟩ := hmain t ht
  have hmax := hΛ_le_max t ht
  refine ⟨hΔ, hW, hmax, ?_, ?_⟩
  · simpa [Λ_max] using le_trans (hW ℓ) (hmax ℓ)
  · intro s hs
    simpa [Λ_max, hs] using le_trans (hW s) (hmax s)

/-- Auxiliary lemma: for any subset `S ⊆ univ.erase ℓ`, the product of `W_norm t s` over `S`
is bounded by the product of `Λ_env` and by `(1 + 1/L)^|S| * ∏ ρ ≤ exp 1 * ∏ ρ`. -/
lemma prod_subset_erase_le_exp {L : ℕ} (hL : 1 ≤ L) (ℓ : Fin (L + 1))
    {η D_CE R B_ℓ : ℝ} (hη : 0 < η) (hD : 0 < D_CE) (hR : 0 < R)
    (ρ : Fin (L + 1) → ℝ) (hρ : ∀ s, 0 < ρ s) (hB : ρ ℓ < B_ℓ)
    (W_norm Δ_norm : ℕ → Fin (L + 1) → ℝ)
    (hW_nonneg : ∀ τ s, 0 ≤ W_norm τ s)
    (h0 : ∀ s, W_norm 0 s ≤ ρ s ∧ Δ_norm 0 s = 0)
    (hstep : ∀ τ s,
      let g_bound := D_CE * R * ∏ r ∈ Finset.univ.erase s, W_norm τ r
      W_norm (τ + 1) s ≤ W_norm τ s + η * g_bound ∧
      Δ_norm (τ + 1) s ≤ Δ_norm τ s + η * g_bound)
    (t : ℕ) (ht : η * (t : ℝ) ≤ T_spec hL ℓ D_CE R B_ℓ ((L : ℝ)⁻¹) ρ)
    (S : Finset (Fin (L + 1))) (hS : ℓ ∉ S) :
    (∏ s ∈ S, W_norm t s ≤ ∏ s ∈ S, Λ_env ℓ η D_CE R B_ℓ ((L : ℝ)⁻¹) ρ t s) ∧
    (∏ s ∈ S, Λ_env ℓ η D_CE R B_ℓ ((L : ℝ)⁻¹) ρ t s ≤
      (1 + (L : ℝ)⁻¹) ^ S.card * ∏ s ∈ S, ρ s) ∧
    ((1 + (L : ℝ)⁻¹) ^ S.card * ∏ s ∈ S, ρ s ≤ Real.exp 1 * ∏ s ∈ S, ρ s) := by
  have hα : (0 : ℝ) < (L : ℝ)⁻¹ := inv_pos.mpr (Nat.cast_pos.mpr (by omega))
  have hboot := anisotropic_multilayer_spectral_bootstrap hL ℓ hη hD hR hα ρ hρ hB
    W_norm Δ_norm hW_nonneg h0 hstep t ht
  obtain ⟨_, hW, hΛmax, _, _⟩ := hboot
  have hΛ_nn : ∀ s, 0 ≤ Λ_env ℓ η D_CE R B_ℓ ((L : ℝ)⁻¹) ρ t s := fun s =>
    le_trans (hW_nonneg t s) (hW s)
  have h1 : ∏ s ∈ S, W_norm t s ≤ ∏ s ∈ S, Λ_env ℓ η D_CE R B_ℓ ((L : ℝ)⁻¹) ρ t s :=
    prod_le_prod_of_nonneg S (fun s _ => hW_nonneg t s) (fun s _ => hW s)
  have h2 : ∏ s ∈ S, Λ_env ℓ η D_CE R B_ℓ ((L : ℝ)⁻¹) ρ t s ≤
      (1 + (L : ℝ)⁻¹) ^ S.card * ∏ s ∈ S, ρ s := by
    calc ∏ s ∈ S, Λ_env ℓ η D_CE R B_ℓ ((L : ℝ)⁻¹) ρ t s
        ≤ ∏ s ∈ S, ((1 + (L : ℝ)⁻¹) * ρ s) :=
          prod_le_prod_of_nonneg S (fun s _ => hΛ_nn s) fun s hs => by
            have hne : s ≠ ℓ := fun h => hS (h ▸ hs)
            simpa [Λ_max, hne] using hΛmax s
      _ = (1 + (L : ℝ)⁻¹) ^ S.card * ∏ s ∈ S, ρ s := by
          rw [Finset.prod_mul_distrib, Finset.prod_const]
  have hcard : S.card ≤ L := by
    have hsub : S ⊆ Finset.univ.erase ℓ := fun s hs =>
      Finset.mem_erase.mpr ⟨fun h => hS (h ▸ hs), Finset.mem_univ s⟩
    calc S.card ≤ (Finset.univ.erase ℓ).card := Finset.card_le_card hsub
      _ = L := by
          rw [Finset.card_erase_of_mem (Finset.mem_univ ℓ), Finset.card_univ, Fintype.card_fin]
          simp
  have h3 : (1 + (L : ℝ)⁻¹) ^ S.card * ∏ s ∈ S, ρ s ≤ Real.exp 1 * ∏ s ∈ S, ρ s :=
    mul_le_mul_of_nonneg_right (depth_independent_amplification_pow_le_exp hL hcard)
      (Finset.prod_nonneg fun s _ => (hρ s).le)
  exact ⟨h1, h2, h3⟩

/-- Theorem 1.3(2)–(3): Canonical `α = 1/L` bootstrap with depth-independent `exp 1`
upstream and downstream spectral product bounds, plus the explicit lower bound on
`T_spec(B_ℓ, 1/L)`. -/
theorem theorem_1_3_anisotropic_bootstrap_canonical {L : ℕ} (hL : 1 ≤ L) (ℓ : Fin (L + 1))
    {η D_CE R B_ℓ : ℝ} (hη : 0 < η) (hD : 0 < D_CE) (hR : 0 < R)
    (ρ : Fin (L + 1) → ℝ) (hρ : ∀ s, 0 < ρ s) (hB : ρ ℓ < B_ℓ)
    (W_norm Δ_norm : ℕ → Fin (L + 1) → ℝ)
    (hW_nonneg : ∀ τ s, 0 ≤ W_norm τ s)
    (h0 : ∀ s, W_norm 0 s ≤ ρ s ∧ Δ_norm 0 s = 0)
    (hstep : ∀ τ s,
      let g_bound := D_CE * R * ∏ r ∈ Finset.univ.erase s, W_norm τ r
      W_norm (τ + 1) s ≤ W_norm τ s + η * g_bound ∧
      Δ_norm (τ + 1) s ≤ Δ_norm τ s + η * g_bound)
    (t : ℕ) (ht : η * (t : ℝ) ≤ T_spec hL ℓ D_CE R B_ℓ ((L : ℝ)⁻¹) ρ) :
    let S_up := Finset.univ.filter (fun s : Fin (L + 1) => s.val < ℓ.val)
    let S_down := Finset.univ.filter (fun s : Fin (L + 1) => ℓ.val + 1 < s.val)
    let S_down_tilde := Finset.univ.filter (fun s : Fin (L + 1) => ℓ.val < s.val)
    (∏ s ∈ S_up, W_norm t s ≤ Λ_up_env ℓ η D_CE R B_ℓ ((L : ℝ)⁻¹) ρ t ∧
      Λ_up_env ℓ η D_CE R B_ℓ ((L : ℝ)⁻¹) ρ t ≤ Real.exp 1 * ∏ s ∈ S_up, ρ s) ∧
    (∏ s ∈ S_down, W_norm t s ≤ Λ_down_env ℓ η D_CE R B_ℓ ((L : ℝ)⁻¹) ρ t ∧
      Λ_down_env ℓ η D_CE R B_ℓ ((L : ℝ)⁻¹) ρ t ≤ Real.exp 1 * ∏ s ∈ S_down, ρ s) ∧
    (∏ s ∈ S_down_tilde, W_norm t s ≤ Λ_down_tilde_env ℓ η D_CE R B_ℓ ((L : ℝ)⁻¹) ρ t ∧
      Λ_down_tilde_env ℓ η D_CE R B_ℓ ((L : ℝ)⁻¹) ρ t ≤
        Real.exp 1 * ∏ s ∈ S_down_tilde, ρ s) := by
  have hup_nmem : ℓ ∉ Finset.univ.filter (fun s : Fin (L + 1) => s.val < ℓ.val) := by
    simp
  have hdown_nmem : ℓ ∉ Finset.univ.filter (fun s : Fin (L + 1) => ℓ.val + 1 < s.val) := by
    simp
  have hdt_nmem : ℓ ∉ Finset.univ.filter (fun s : Fin (L + 1) => ℓ.val < s.val) := by
    simp
  have hup := prod_subset_erase_le_exp hL ℓ hη hD hR ρ hρ hB W_norm Δ_norm hW_nonneg h0 hstep
    t ht _ hup_nmem
  have hdown := prod_subset_erase_le_exp hL ℓ hη hD hR ρ hρ hB W_norm Δ_norm hW_nonneg h0 hstep
    t ht _ hdown_nmem
  have hdt := prod_subset_erase_le_exp hL ℓ hη hD hR ρ hρ hB W_norm Δ_norm hW_nonneg h0 hstep
    t ht _ hdt_nmem
  exact ⟨⟨hup.1, le_trans hup.2.1 hup.2.2⟩,
         ⟨hdown.1, le_trans hdown.2.1 hdown.2.2⟩,
         ⟨hdt.1, le_trans hdt.2.1 hdt.2.2⟩⟩

/-- Explicit lower bound on the canonical spectral horizon `T_spec(B_ℓ, 1/L)` (Theorem 1.3(3)). -/
lemma T_spec_canonical_lower_bound {L : ℕ} (hL : 1 ≤ L) (ℓ : Fin (L + 1))
    {D_CE R B_ℓ ρmin : ℝ} (hD : 0 < D_CE) (hR : 0 < R)
    (ρ : Fin (L + 1) → ℝ) (hρ : ∀ s, 0 < ρ s) (hB : ρ ℓ < B_ℓ)
    (hρmin_pos : 0 < ρmin) (hρmin : ∀ s, s ≠ ℓ → ρmin ≤ ρ s) :
    (Real.exp 1 * D_CE * R * P0_excl ℓ ρ)⁻¹ * min (B_ℓ - ρ ℓ) (ρmin ^ 2 / ((L : ℝ) * B_ℓ)) ≤
      T_spec hL ℓ D_CE R B_ℓ ((L : ℝ)⁻¹) ρ := by
  have hL_pos : (0 : ℝ) < (L : ℝ) := Nat.cast_pos.mpr (by omega)
  have hP0 : 0 < P0_excl ℓ ρ := P0_excl_pos ℓ hρ
  have hB_pos : 0 < B_ℓ := lt_trans (hρ ℓ) hB
  have hampL : (1 + (L : ℝ)⁻¹) ^ L ≤ Real.exp 1 := depth_independent_amplification_le_exp hL
  have hampL1 : (1 + (L : ℝ)⁻¹) ^ (L - 1) ≤ Real.exp 1 :=
    depth_independent_amplification_pow_le_exp hL (Nat.sub_le L 1)
  have h1L_pos : 0 < 1 + (L : ℝ)⁻¹ := by positivity
  have hinv_nn : 0 ≤ (Real.exp 1 * D_CE * R * P0_excl ℓ ρ)⁻¹ := by positivity
  unfold T_spec
  rw [le_min_iff]
  refine ⟨?_, ?_⟩
  · have h1 : (Real.exp 1 * D_CE * R * P0_excl ℓ ρ)⁻¹ *
        min (B_ℓ - ρ ℓ) (ρmin ^ 2 / ((L : ℝ) * B_ℓ)) ≤
        (B_ℓ - ρ ℓ) / (Real.exp 1 * D_CE * R * P0_excl ℓ ρ) := by
      rw [div_eq_inv_mul (B_ℓ - ρ ℓ)]
      exact mul_le_mul_of_nonneg_left (min_le_left _ _) hinv_nn
    have h2 : (B_ℓ - ρ ℓ) / (Real.exp 1 * D_CE * R * P0_excl ℓ ρ) ≤
        (B_ℓ - ρ ℓ) / ((1 + (L : ℝ)⁻¹) ^ L * D_CE * R * P0_excl ℓ ρ) := by
      refine div_le_div_of_nonneg_left (by linarith) (by positivity) ?_
      have hfac : 0 ≤ D_CE * R * P0_excl ℓ ρ := by positivity
      calc (1 + (L : ℝ)⁻¹) ^ L * D_CE * R * P0_excl ℓ ρ
          = (1 + (L : ℝ)⁻¹) ^ L * (D_CE * R * P0_excl ℓ ρ) := by ring
        _ ≤ Real.exp 1 * (D_CE * R * P0_excl ℓ ρ) := mul_le_mul_of_nonneg_right hampL hfac
        _ = Real.exp 1 * D_CE * R * P0_excl ℓ ρ := by ring
    exact le_trans h1 h2
  · rw [Finset.le_inf'_iff]
    intro s hs
    have hs_ne : s ≠ ℓ := (Finset.mem_erase.mp hs).1
    have hsq : ρmin ^ 2 ≤ ρ s ^ 2 := pow_le_pow_left₀ hρmin_pos.le (hρmin s hs_ne) 2
    have h1 : (Real.exp 1 * D_CE * R * P0_excl ℓ ρ)⁻¹ *
        min (B_ℓ - ρ ℓ) (ρmin ^ 2 / ((L : ℝ) * B_ℓ)) ≤
        (Real.exp 1 * D_CE * R * P0_excl ℓ ρ)⁻¹ * (ρmin ^ 2 / ((L : ℝ) * B_ℓ)) :=
      mul_le_mul_of_nonneg_left (min_le_right _ _)
        (inv_nonneg.mpr (by positivity))
    have h2 : (Real.exp 1 * D_CE * R * P0_excl ℓ ρ)⁻¹ * (ρmin ^ 2 / ((L : ℝ) * B_ℓ)) =
        ((L : ℝ)⁻¹ * ρmin ^ 2) / (Real.exp 1 * D_CE * R * B_ℓ * P0_excl ℓ ρ) := by
      field_simp [hL_pos.ne', hD.ne', hR.ne', hB_pos.ne', hP0.ne', (Real.exp_pos 1).ne']
    have h3 : ((L : ℝ)⁻¹ * ρmin ^ 2) / (Real.exp 1 * D_CE * R * B_ℓ * P0_excl ℓ ρ) ≤
        ((L : ℝ)⁻¹ * ρ s ^ 2) / ((1 + (L : ℝ)⁻¹) ^ (L - 1) * D_CE * R * B_ℓ * P0_excl ℓ ρ) := by
      calc ((L : ℝ)⁻¹ * ρmin ^ 2) / (Real.exp 1 * D_CE * R * B_ℓ * P0_excl ℓ ρ)
          ≤ ((L : ℝ)⁻¹ * ρ s ^ 2) / (Real.exp 1 * D_CE * R * B_ℓ * P0_excl ℓ ρ) :=
            div_le_div_of_nonneg_right
              (mul_le_mul_of_nonneg_left hsq (inv_nonneg.mpr hL_pos.le)) (by positivity)
        _ ≤ ((L : ℝ)⁻¹ * ρ s ^ 2) /
              ((1 + (L : ℝ)⁻¹) ^ (L - 1) * D_CE * R * B_ℓ * P0_excl ℓ ρ) := by
            refine div_le_div_of_nonneg_left (by positivity) (by positivity) ?_
            have hfac : 0 ≤ D_CE * R * B_ℓ * P0_excl ℓ ρ := by positivity
            calc (1 + (L : ℝ)⁻¹) ^ (L - 1) * D_CE * R * B_ℓ * P0_excl ℓ ρ
                = (1 + (L : ℝ)⁻¹) ^ (L - 1) * (D_CE * R * B_ℓ * P0_excl ℓ ρ) := by ring
              _ ≤ Real.exp 1 * (D_CE * R * B_ℓ * P0_excl ℓ ρ) :=
                  mul_le_mul_of_nonneg_right hampL1 hfac
              _ = Real.exp 1 * D_CE * R * B_ℓ * P0_excl ℓ ρ := by ring
    linarith

end
end
end Paper.Math.Bootstrap
