module

public import Paper.Math.Ratchet.StochasticMarginHitting
import Mathlib.Tactic

/-!
# Paper.Derived.CorridorAzuma — Stopped Azuma–Hoeffding First-Exit & Positive-Drift Tails

Provides `first_exit_scalar_azuma_tail`, `first_exit_cone_azuma_tail`, and
`phase0_positive_drift_azuma_tail` along `prefixStochTraj step θ₀ ω`.
-/

namespace Paper.CoherentFitting

open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

section
open Classical

private lemma prefixStochTraj_zero_eq
    {State Ω : Type*} (step : ℕ → State → Ω → State) (θ₀ : State)
    {T : ℕ} (hT : T = 0) (ω : Fin T → Ω) (h : T ≤ T) :
    prefixStochTraj step θ₀ ω T h = θ₀ := by
  subst hT; rfl

/-- Shared stopped-process Azuma–Hoeffding helper along `prefixStochTraj step θ₀ ω`. -/
private lemma stopped_azuma_tail
    {State Ω : Type*} [Fintype Ω] [DecidableEq Ω]
    (P : Ω → ℝ) (hP_nn : ∀ B : Ω, 0 ≤ P B) (hP_sum : ∑ B : Ω, P B = 1)
    (step : ℕ → State → Ω → State) (θ₀ : State)
    (Φ : State → ℝ) (Active : State → Prop)
    {T : ℕ} (hT : 1 ≤ T) {μ_step R_step Δ : ℝ}
    (hR : 0 < R_step) (hΔ : 0 ≤ Δ)
    (hstep_bd : ∀ (k : ℕ) (θ : State), k < T → Active θ →
      ∀ B : Ω, |Φ (step k θ B) - Φ θ| ≤ R_step)
    (hdrift : ∀ (k : ℕ) (θ : State), k < T → Active θ →
      μ_step ≤ ∑ B : Ω, P B * (Φ (step k θ B) - Φ θ))
    (E_fail : Finset (Fin T → Ω))
    (hE_fail : ∀ ω ∈ E_fail, ∃ (t_stop : ℕ) (ht : t_stop ≤ T),
      (∀ (j : ℕ) (hj : j < t_stop),
        Active (prefixStochTraj step θ₀ ω j (le_trans hj.le ht))) ∧
      (t_stop = T ∨ (¬ Active (prefixStochTraj step θ₀ ω t_stop ht) ∧ μ_step = 0)) ∧
      Φ (prefixStochTraj step θ₀ ω t_stop ht) - Φ θ₀ ≤ (T : ℝ) * μ_step - Δ) :
    ∑ ω ∈ E_fail, prodProb P T ω ≤
      Real.exp (-(Δ ^ 2 / (2 * (T : ℝ) * R_step ^ 2))) := by
  let Y : Fin T → (Fin T → Ω) → ℝ := fun k ω =>
    if ∀ (j : ℕ) (hj : j ≤ k.val),
        Active (prefixStochTraj step θ₀ ω j (Nat.le_trans hj (Nat.le_of_lt k.isLt)))
    then
      Φ (prefixStochTraj step θ₀ ω (k.val + 1) k.isLt) -
        Φ (prefixStochTraj step θ₀ ω k.val (Nat.le_of_lt k.isLt))
    else μ_step
  have hadapt : ∀ (k : Fin T) (ω₁ ω₂ : Fin T → Ω),
      (∀ j : Fin T, j.val ≤ k.val → ω₁ j = ω₂ j) → Y k ω₁ = Y k ω₂ := by
    intro k ω₁ ω₂ hEq
    have hpref : ∀ (j : ℕ) (hj : j ≤ k.val),
        prefixStochTraj step θ₀ ω₁ j (Nat.le_trans hj (Nat.le_of_lt k.isLt)) =
          prefixStochTraj step θ₀ ω₂ j (Nat.le_trans hj (Nat.le_of_lt k.isLt)) := fun j hj =>
      prefixStochTraj_congr step θ₀ j (Nat.le_trans hj (Nat.le_of_lt k.isLt))
        fun r hr => hEq r (le_trans (Nat.le_of_lt hr) hj)
    have hsucc :
        prefixStochTraj step θ₀ ω₁ (k.val + 1) k.isLt =
          prefixStochTraj step θ₀ ω₂ (k.val + 1) k.isLt :=
      prefixStochTraj_congr step θ₀ (k.val + 1) k.isLt fun r hr => hEq r (Nat.lt_succ_iff.mp hr)
    have hiff :
        (∀ (j : ℕ) (hj : j ≤ k.val),
          Active (prefixStochTraj step θ₀ ω₁ j (Nat.le_trans hj (Nat.le_of_lt k.isLt)))) ↔
        (∀ (j : ℕ) (hj : j ≤ k.val),
          Active (prefixStochTraj step θ₀ ω₂ j (Nat.le_trans hj (Nat.le_of_lt k.isLt)))) := by
      constructor <;> intro h j hj
      · rw [← hpref j hj]; exact h j hj
      · rw [hpref j hj]; exact h j hj
    dsimp [Y]
    by_cases h1 : ∀ (j : ℕ) (hj : j ≤ k.val),
        Active (prefixStochTraj step θ₀ ω₁ j (Nat.le_trans hj (Nat.le_of_lt k.isLt)))
    · rw [ite_eq_left h1, ite_eq_left (hiff.mp h1), hpref k.val le_rfl, hsucc]
    · rw [ite_eq_right h1, ite_eq_right (fun h2 => h1 (hiff.mpr h2))]
  have hcond : ∀ (k : Fin T) (ω_pre : Fin T → Ω),
      ∃ a b : ℝ, b - a ≤ 2 * R_step ∧
        (∀ u : Ω, a ≤ Y k (Function.update ω_pre k u) ∧ Y k (Function.update ω_pre k u) ≤ b) ∧
        μ_step ≤ ∑ u : Ω, P u * Y k (Function.update ω_pre k u) := by
    intro k ω_pre
    have hupd_eq : ∀ (u : Ω) (j : ℕ) (hj : j ≤ k.val),
        prefixStochTraj step θ₀ (Function.update ω_pre k u) j
            (Nat.le_trans hj (Nat.le_of_lt k.isLt)) =
          prefixStochTraj step θ₀ ω_pre j (Nat.le_trans hj (Nat.le_of_lt k.isLt)) := by
      intro u j hj
      apply prefixStochTraj_congr
      intro r hr
      have hrk : r ≠ k := fun h => by have : r.val = k.val := congrArg Fin.val h; omega
      exact Function.update_of_ne hrk u ω_pre
    set θ_k := prefixStochTraj step θ₀ ω_pre k.val (Nat.le_of_lt k.isLt)
    by_cases hok : ∀ (j : ℕ) (hj : j ≤ k.val),
        Active (prefixStochTraj step θ₀ ω_pre j (Nat.le_trans hj (Nat.le_of_lt k.isLt)))
    · have hθ_k_act : Active θ_k := hok k.val le_rfl
      have heval : ∀ u : Ω, Y k (Function.update ω_pre k u) = Φ (step k.val θ_k u) - Φ θ_k := by
        intro u
        have hok_u : ∀ (j : ℕ) (hj : j ≤ k.val),
            Active (prefixStochTraj step θ₀ (Function.update ω_pre k u) j
              (Nat.le_trans hj (Nat.le_of_lt k.isLt))) := fun j hj => by
          rw [hupd_eq u j hj]; exact hok j hj
        have hstep_u :
            prefixStochTraj step θ₀ (Function.update ω_pre k u) (k.val + 1) k.isLt =
              step k.val θ_k u := by
          dsimp [prefixStochTraj]
          rw [hupd_eq u k.val le_rfl]
          change step k.val θ_k (Function.update ω_pre k u k) = step k.val θ_k u
          rw [Function.update_self]
        dsimp [Y]
        rw [ite_eq_left hok_u, hstep_u, hupd_eq u k.val le_rfl]
      refine ⟨-R_step, R_step, by linarith,
        fun u => by rw [heval u]; exact abs_le.mp (hstep_bd k.val θ_k k.isLt hθ_k_act u), ?_⟩
      simp_rw [heval]
      exact hdrift k.val θ_k k.isLt hθ_k_act
    · have heval : ∀ u : Ω, Y k (Function.update ω_pre k u) = μ_step := by
        intro u
        have hnot_u : ¬ ∀ (j : ℕ) (hj : j ≤ k.val),
            Active (prefixStochTraj step θ₀ (Function.update ω_pre k u) j
              (Nat.le_trans hj (Nat.le_of_lt k.isLt))) := fun h =>
          hok fun j hj => by rw [← hupd_eq u j hj]; exact h j hj
        dsimp [Y]; rw [ite_eq_right hnot_u]
      refine ⟨μ_step, μ_step, by linarith [hR], fun u => by rw [heval u]; exact ⟨le_rfl, le_rfl⟩, ?_⟩
      simp_rw [heval, ← Finset.sum_mul, hP_sum, one_mul]; exact le_rfl
  have hdev : ∀ ω ∈ E_fail, ∑ k : Fin T, Y k ω ≤ (T : ℝ) * μ_step - Δ := by
    intro ω hω
    rcases hE_fail ω hω with ⟨t_stop, ht_le, hbefore, hstop_cond, hbound⟩
    have htele : ∀ (m : ℕ) (hm : m ≤ t_stop),
        ∑ k : Fin T, (if k.val < m then Y k ω else 0) =
          Φ (prefixStochTraj step θ₀ ω m (le_trans hm ht_le)) - Φ θ₀ := by
      intro m
      induction m with
      | zero => intro _; simp [prefixStochTraj]
      | succ m ihm =>
        intro hm1
        have hm_le : m ≤ t_stop := Nat.le_of_succ_le hm1
        have hprev := ihm hm_le
        let k_m : Fin T := ⟨m, lt_of_lt_of_le hm1 ht_le⟩
        have hsum_split :
            (∑ k : Fin T, if k.val < m + 1 then Y k ω else 0) =
              (∑ k : Fin T, if k.val < m then Y k ω else 0) + Y k_m ω := by
          have hpt : ∀ k : Fin T,
              (if k.val < m + 1 then Y k ω else 0) =
                (if k.val < m then Y k ω else 0) + (if k = k_m then Y k ω else 0) := by
            intro k
            by_cases hlt_m : k.val < m
            · have hne : k ≠ k_m := fun h => Nat.ne_of_lt hlt_m (congrArg Fin.val h)
              simp only [hlt_m, Nat.lt_succ_of_lt hlt_m, hne, ↓reduceIte, add_zero]
            · by_cases heq_m : k.val = m
              · have hlt_m1 : k.val < m + 1 := by omega
                have heq_fin : k = k_m := Fin.ext heq_m
                simp only [hlt_m, hlt_m1, ↓reduceIte, zero_add]
                simp only [heq_fin, ↓reduceIte]
              · have hnot1 : ¬ k.val < m + 1 := by omega
                have hne : k ≠ k_m := fun h => heq_m (congrArg Fin.val h)
                simp only [hlt_m, hnot1, hne, ↓reduceIte, add_zero]
          simp_rw [hpt]
          rw [Finset.sum_add_distrib, Finset.sum_ite_eq']
          simp only [Finset.mem_univ, ↓reduceIte]
        have hok_m : ∀ (j : ℕ) (hj : j ≤ k_m.val),
            Active (prefixStochTraj step θ₀ ω j (Nat.le_trans hj (Nat.le_of_lt k_m.isLt))) :=
          fun j hj => hbefore j (lt_of_le_of_lt hj hm1)
        have hY_km : Y k_m ω =
            Φ (prefixStochTraj step θ₀ ω (m + 1) (le_trans hm1 ht_le)) -
              Φ (prefixStochTraj step θ₀ ω m (le_trans hm_le ht_le)) := by
          dsimp [Y, k_m]; rw [ite_eq_left hok_m]
        rw [hsum_split, hprev, hY_km]; ring
    have hpost_zero : ∑ k : Fin T, (if t_stop ≤ k.val then Y k ω else 0) = 0 := by
      refine Finset.sum_eq_zero fun k _ => ?_
      split_ifs with hk_ge
      · rcases hstop_cond with ht_eq | ⟨hnot_act, hμ0⟩
        · exfalso; have := k.isLt; omega
        · have hnot_ok : ¬ ∀ (j : ℕ) (hj : j ≤ k.val),
              Active (prefixStochTraj step θ₀ ω j (Nat.le_trans hj (Nat.le_of_lt k.isLt))) :=
            fun h => hnot_act (h t_stop hk_ge)
          dsimp [Y]; rw [ite_eq_right hnot_ok, hμ0]
      · rfl
    have hsum_split_all :
        ∑ k : Fin T, Y k ω =
          (∑ k : Fin T, if k.val < t_stop then Y k ω else 0) +
            (∑ k : Fin T, if t_stop ≤ k.val then Y k ω else 0) := by
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun k _ => ?_
      by_cases hlt : k.val < t_stop
      · have hnot : ¬ t_stop ≤ k.val := by omega
        simp [hlt, hnot]
      · have hge : t_stop ≤ k.val := by omega
        simp [hlt, hge]
    rw [hsum_split_all, htele t_stop le_rfl, hpost_zero, add_zero]
    exact hbound
  exact adapted_azuma_hoeffding_lower_tail P hP_nn hP_sum hT Y hR hΔ hadapt hcond E_fail hdev

/-- **Stopped-Process Scalar First-Exit Azuma–Hoeffding Lower Tail (`first_exit_scalar_azuma_tail`)**:
For `Φ : State → ℝ` with `c + Δ ≤ Φ θ₀` (`0 < Δ`) and corridor-conditioned increments bounded by
`R_step > 0` with nonnegative expected drift inside `InCorridor`, bounds the first-exit event
`{ω | ∃ t ≤ T, (∀ j < t, InCorridor (θ_j)) ∧ Φ (θ_t) < c}` by `exp (-(Δ^2 / (2 * T * R_step^2)))`
(and `0` when `T = 0`). -/
theorem first_exit_scalar_azuma_tail
    {State Ω : Type*} [Fintype Ω] [DecidableEq Ω]
    (P : Ω → ℝ) (hP_nn : ∀ B : Ω, 0 ≤ P B) (hP_sum : ∑ B : Ω, P B = 1)
    (step : ℕ → State → Ω → State) (θ₀ : State)
    (Φ : State → ℝ) (InCorridor : State → Prop)
    {T : ℕ} {c Δ R_step : ℝ}
    (hΔ : 0 < Δ) (hR : 0 < R_step) (hinit : c + Δ ≤ Φ θ₀)
    (hstep_bd : ∀ (k : ℕ) (θ : State), k < T → InCorridor θ →
      ∀ B : Ω, |Φ (step k θ B) - Φ θ| ≤ R_step)
    (hdrift : ∀ (k : ℕ) (θ : State), k < T → InCorridor θ →
      0 ≤ ∑ B : Ω, P B * (Φ (step k θ B) - Φ θ)) :
    let firstExitCoordEvent : Finset (Fin T → Ω) :=
      Finset.univ.filter fun ω : Fin T → Ω =>
        ∃ (t : ℕ) (ht : t ≤ T),
          (∀ (j : ℕ) (hj : j < t),
            InCorridor (prefixStochTraj step θ₀ ω j (le_trans hj.le ht))) ∧
          Φ (prefixStochTraj step θ₀ ω t ht) < c
    ∑ ω ∈ firstExitCoordEvent, prodProb P T ω ≤
      if T = 0 then (0 : ℝ) else Real.exp (-(Δ ^ 2 / (2 * (T : ℝ) * R_step ^ 2))) := by
  intro firstExitCoordEvent
  by_cases hT0 : T = 0
  · rw [ite_eq_left hT0]
    have hempty : firstExitCoordEvent = ∅ := by
      rw [Finset.eq_empty_iff_forall_notMem]
      intro ω hω
      rcases (Finset.mem_filter.mp hω).2 with ⟨t, ht, _, hlt⟩
      have ht0 : t = 0 := by omega
      subst ht0; simp only [prefixStochTraj] at hlt; linarith
    rw [hempty, Finset.sum_empty]
  · rw [ite_eq_right hT0]
    have hT_pos : 1 ≤ T := Nat.pos_of_ne_zero hT0
    refine stopped_azuma_tail P hP_nn hP_sum step θ₀ Φ
      (fun θ => InCorridor θ ∧ c ≤ Φ θ) hT_pos (μ_step := 0) hR hΔ.le
      (fun k θ hk hact B => hstep_bd k θ hk hact.1 B)
      (fun k θ hk hact => hdrift k θ hk hact.1)
      firstExitCoordEvent ?_
    intro ω hω
    rcases (Finset.mem_filter.mp hω).2 with ⟨t₀, ht₀, hcorr₀, hΦ₀⟩
    have hex : ∃ (t : ℕ) (ht : t ≤ T), Φ (prefixStochTraj step θ₀ ω t ht) < c := ⟨t₀, ht₀, hΦ₀⟩
    let t_first : ℕ := Nat.find hex
    obtain ⟨ht_le, hΦ_first⟩ := Nat.find_spec hex
    have ht_le_t0 : t_first ≤ t₀ := Nat.find_min' hex ⟨ht₀, hΦ₀⟩
    refine ⟨t_first, ht_le, ?_, Or.inr ⟨fun h => by linarith [h.2], rfl⟩, by linarith⟩
    intro j hj
    refine ⟨hcorr₀ j (lt_of_lt_of_le hj ht_le_t0), ?_⟩
    by_contra hnot
    exact Nat.find_min hex hj ⟨le_trans hj.le ht_le, not_le.mp hnot⟩

/-- **Multi-Coordinate Cone First-Exit Azuma–Hoeffding Union Bound (`first_exit_cone_azuma_tail`)**:
Given `M` coordinates `Φ : Fin M → State → ℝ` with thresholds `c : Fin M → ℝ`, buffer `0 < Δ`
(`c r + Δ ≤ Φ r θ₀`), step radius `0 < R_step`, and deterministic invariant `InGeo` preserved up to
first cone exit (`InCorridor θ := InGeo θ ∧ ∀ r, c r ≤ Φ r θ`), bounds the exit event from
`InCorridor` by `M * exp (-(Δ^2 / (2 * T * R_step^2)))` (and `0` when `T = 0`). -/
theorem first_exit_cone_azuma_tail
    {State Ω : Type*} [Fintype Ω] [DecidableEq Ω]
    (P : Ω → ℝ) (hP_nn : ∀ B : Ω, 0 ≤ P B) (hP_sum : ∑ B : Ω, P B = 1)
    (step : ℕ → State → Ω → State) (θ₀ : State)
    {M : ℕ} (Φ : Fin M → State → ℝ) (c : Fin M → ℝ) (InGeo : State → Prop)
    {T : ℕ} {Δ R_step : ℝ}
    (hΔ : 0 < Δ) (hR : 0 < R_step) (hinit : ∀ r : Fin M, c r + Δ ≤ Φ r θ₀)
    (hgeo : ∀ (ω : Fin T → Ω) (t : ℕ) (ht : t ≤ T),
      (∀ (j : ℕ) (hj : j < t),
        InGeo (prefixStochTraj step θ₀ ω j (le_trans hj.le ht)) ∧
        ∀ r : Fin M, c r ≤ Φ r (prefixStochTraj step θ₀ ω j (le_trans hj.le ht))) →
      InGeo (prefixStochTraj step θ₀ ω t ht))
    (hstep_bd : ∀ (r : Fin M) (k : ℕ) (θ : State), k < T →
      (InGeo θ ∧ ∀ q : Fin M, c q ≤ Φ q θ) →
      ∀ B : Ω, |Φ r (step k θ B) - Φ r θ| ≤ R_step)
    (hdrift : ∀ (r : Fin M) (k : ℕ) (θ : State), k < T →
      (InGeo θ ∧ ∀ q : Fin M, c q ≤ Φ q θ) →
      0 ≤ ∑ B : Ω, P B * (Φ r (step k θ B) - Φ r θ)) :
    let InCorridor : State → Prop := fun θ => InGeo θ ∧ ∀ r : Fin M, c r ≤ Φ r θ
    let exitEvent : Finset (Fin T → Ω) :=
      Finset.univ.filter fun ω : Fin T → Ω =>
        ∃ (t : ℕ) (ht : t ≤ T), ¬ InCorridor (prefixStochTraj step θ₀ ω t ht)
    ∑ ω ∈ exitEvent, prodProb P T ω ≤
      if T = 0 then (0 : ℝ) else (M : ℝ) * Real.exp (-(Δ ^ 2 / (2 * (T : ℝ) * R_step ^ 2))) := by
  intro InCorridor exitEvent
  let coordExit : Fin M → Finset (Fin T → Ω) := fun r =>
    Finset.univ.filter fun ω : Fin T → Ω =>
      ∃ (t : ℕ) (ht : t ≤ T),
        (∀ (j : ℕ) (hj : j < t),
          InCorridor (prefixStochTraj step θ₀ ω j (le_trans hj.le ht))) ∧
        Φ r (prefixStochTraj step θ₀ ω t ht) < c r
  have hcoord_tail : ∀ r : Fin M,
      ∑ ω ∈ coordExit r, prodProb P T ω ≤
        if T = 0 then (0 : ℝ) else Real.exp (-(Δ ^ 2 / (2 * (T : ℝ) * R_step ^ 2))) := fun r => by
    dsimp only [coordExit]
    convert first_exit_scalar_azuma_tail P hP_nn hP_sum step θ₀ (Φ r) InCorridor
      hΔ hR (hinit r) (fun k θ hk h => hstep_bd r k θ hk h)
      (fun k θ hk h => hdrift r k θ hk h)
  have hpt : ∀ ω ∈ exitEvent,
      prodProb P T ω ≤ ∑ r : Fin M, (if ω ∈ coordExit r then prodProb P T ω else 0) := by
    intro ω hω
    have hex : ∃ (t : ℕ) (ht : t ≤ T), ¬ InCorridor (prefixStochTraj step θ₀ ω t ht) :=
      (Finset.mem_filter.mp hω).2
    let t_first : ℕ := Nat.find hex
    obtain ⟨ht_le, hnot_corr⟩ := Nat.find_spec hex
    have hbefore : ∀ (j : ℕ) (hj : j < t_first),
        InCorridor (prefixStochTraj step θ₀ ω j (le_trans hj.le ht_le)) := by
      intro j hj; by_contra hnot; exact Nat.find_min hex hj ⟨le_trans hj.le ht_le, hnot⟩
    have hgeo_first := hgeo ω t_first ht_le hbefore
    have hex_r : ∃ r : Fin M, Φ r (prefixStochTraj step θ₀ ω t_first ht_le) < c r := by
      by_contra hnot; push Not at hnot; exact hnot_corr ⟨hgeo_first, hnot⟩
    rcases hex_r with ⟨r₀, hr₀⟩
    have hmem : ω ∈ coordExit r₀ :=
      Finset.mem_filter.mpr ⟨Finset.mem_univ ω, ⟨t_first, ht_le, hbefore, hr₀⟩⟩
    calc prodProb P T ω
        = (if ω ∈ coordExit r₀ then prodProb P T ω else 0) := by rw [ite_eq_left hmem]
      _ ≤ ∑ r : Fin M, (if ω ∈ coordExit r then prodProb P T ω else 0) :=
          Finset.single_le_sum
            (f := fun r : Fin M => if ω ∈ coordExit r then prodProb P T ω else 0)
            (fun r _ => by split_ifs <;> [exact prodProb_nonneg hP_nn T ω; exact le_rfl])
            (Finset.mem_univ r₀)
  calc ∑ ω ∈ exitEvent, prodProb P T ω
      ≤ ∑ ω ∈ exitEvent, ∑ r : Fin M, (if ω ∈ coordExit r then prodProb P T ω else 0) :=
        Finset.sum_le_sum hpt
    _ ≤ ∑ ω : Fin T → Ω, ∑ r : Fin M, (if ω ∈ coordExit r then prodProb P T ω else 0) :=
        Finset.sum_le_univ_sum_of_nonneg fun ω => Finset.sum_nonneg fun r _ => by
          split_ifs <;> [exact prodProb_nonneg hP_nn T ω; exact le_rfl]
    _ = ∑ r : Fin M, ∑ ω : Fin T → Ω, (if ω ∈ coordExit r then prodProb P T ω else 0) :=
        Finset.sum_comm
    _ = ∑ r : Fin M, ∑ ω ∈ coordExit r, prodProb P T ω := by
        refine Finset.sum_congr rfl fun r _ => ?_
        rw [← Finset.sum_filter]; congr 1; ext ω; simp
    _ ≤ ∑ _r : Fin M,
          (if T = 0 then (0 : ℝ) else Real.exp (-(Δ ^ 2 / (2 * (T : ℝ) * R_step ^ 2)))) :=
        Finset.sum_le_sum fun r _ => hcoord_tail r
    _ = (M : ℝ) *
          (if T = 0 then (0 : ℝ) else Real.exp (-(Δ ^ 2 / (2 * (T : ℝ) * R_step ^ 2)))) := by
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    _ = if T = 0 then (0 : ℝ) else (M : ℝ) * Real.exp (-(Δ ^ 2 / (2 * (T : ℝ) * R_step ^ 2))) := by
        split_ifs <;> ring

/-- **Phase-0 Positive-Drift Azuma–Hoeffding Lower Tail (`phase0_positive_drift_azuma_tail`)**:
For `Ψ : State → ℝ` with corridor-conditioned step bound `R_step > 0` and positive expected drift
`μ > 0` on `InCorridor θ`, bounds `{ω | (∀ t ≤ T, InCorridor θ_t) ∧ Ψ θ_T < Ψ θ₀ + T * μ - Δ}`
(`0 < Δ`) by `exp (-(Δ^2 / (2 * T * R_step^2)))` (and `0` when `T = 0`). -/
theorem phase0_positive_drift_azuma_tail
    {State Ω : Type*} [Fintype Ω] [DecidableEq Ω]
    (P : Ω → ℝ) (hP_nn : ∀ B : Ω, 0 ≤ P B) (hP_sum : ∑ B : Ω, P B = 1)
    (step : ℕ → State → Ω → State) (θ₀ : State)
    (Ψ : State → ℝ) (InCorridor : State → Prop)
    {T : ℕ} {μ Δ R_step : ℝ}
    (_hμ : 0 < μ) (hΔ : 0 < Δ) (hR : 0 < R_step)
    (hstep_bd : ∀ (k : ℕ) (θ : State), k < T → InCorridor θ →
      ∀ B : Ω, |Ψ (step k θ B) - Ψ θ| ≤ R_step)
    (hdrift : ∀ (k : ℕ) (θ : State), k < T → InCorridor θ →
      μ ≤ ∑ B : Ω, P B * (Ψ (step k θ B) - Ψ θ)) :
    let phase0FailEvent : Finset (Fin T → Ω) :=
      Finset.univ.filter fun ω : Fin T → Ω =>
        (∀ (t : ℕ) (ht : t ≤ T),
          InCorridor (prefixStochTraj step θ₀ ω t ht)) ∧
        Ψ (prefixStochTraj step θ₀ ω T le_rfl) < Ψ θ₀ + (T : ℝ) * μ - Δ
    ∑ ω ∈ phase0FailEvent, prodProb P T ω ≤
      if T = 0 then (0 : ℝ) else Real.exp (-(Δ ^ 2 / (2 * (T : ℝ) * R_step ^ 2))) := by
  intro phase0FailEvent
  by_cases hT0 : T = 0
  · rw [ite_eq_left hT0]
    have hempty : phase0FailEvent = ∅ := by
      rw [Finset.eq_empty_iff_forall_notMem]
      intro ω hω
      rcases (Finset.mem_filter.mp hω).2 with ⟨_, hlt⟩
      rw [prefixStochTraj_zero_eq step θ₀ hT0 ω le_rfl, hT0] at hlt
      simp only [Nat.cast_zero, zero_mul, add_zero] at hlt
      linarith
    rw [hempty, Finset.sum_empty]
  · rw [ite_eq_right hT0]
    have hT_pos : 1 ≤ T := Nat.pos_of_ne_zero hT0
    refine stopped_azuma_tail P hP_nn hP_sum step θ₀ Ψ InCorridor
      hT_pos (μ_step := μ) hR hΔ.le hstep_bd hdrift phase0FailEvent ?_
    intro ω hω
    rcases (Finset.mem_filter.mp hω).2 with ⟨hcorr, hlt⟩
    refine ⟨T, le_rfl, fun j hj => hcorr j (le_trans hj.le le_rfl), Or.inl rfl, by linarith⟩

end

end
end
end Paper.CoherentFitting
