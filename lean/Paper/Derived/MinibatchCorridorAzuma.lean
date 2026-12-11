module

public import Paper.Math.Ratchet.MinibatchMGF
public import Paper.Math.Ratchet.StochasticMarginHitting
import Mathlib.Tactic

/-!
# Paper.Derived.MinibatchCorridorAzuma — Stopped Minibatch First-Exit Azuma–Hoeffding Tails

Provides `first_exit_scalar_minibatch_azuma_tail` and `first_exit_cone_minibatch_azuma_tail`
along `prefixStochTraj step θ₀ ω` over `Paper.Ch5.finitePoolBatchProb n m_b`.
-/

namespace Paper.CoherentFitting

open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

section
open Classical

/-- **Stopped-Process Scalar Minibatch First-Exit Azuma–Hoeffding Lower Tail**:
On `Ω := Fin m_b → Fin n` (`0 < n`, `1 ≤ m_b`) with `P := Paper.Ch5.finitePoolBatchProb n m_b`,
bounds `{ω | ∃ t ≤ T, (∀ j < t, InCorridor (θ_j)) ∧ Φ (θ_t) < c}` under bounded negative drift
`-μ_neg ≤ 𝔼[X] - c_curv` (`0 ≤ μ_neg`) and `c + Δ_eff + T * μ_neg ≤ Φ θ₀` by
`exp (-((m_b : ℝ) * Δ_eff^2 / (2 * T * R_step^2)))` (and `0` when `T = 0`). -/
theorem first_exit_scalar_minibatch_azuma_tail
    {State : Type*} {n m_b : ℕ} (hn : 0 < n) (hm : 1 ≤ m_b)
    (step : ℕ → State → (Fin m_b → Fin n) → State) (θ₀ : State)
    (Φ : State → ℝ) (InCorridor : State → Prop)
    {T : ℕ} {c Δ_eff μ_neg R_step : ℝ}
    (hΔ : 0 < Δ_eff) (hμ_neg : 0 ≤ μ_neg) (hR : 0 < R_step)
    (hinit : c + Δ_eff + (T : ℝ) * μ_neg ≤ Φ θ₀)
    (hcond : ∀ (k : ℕ) (θ : State), k < T → InCorridor θ →
      ∃ (X : Fin n → ℝ) (c_curv : ℝ),
        (∀ u : Fin n, |X u| ≤ R_step) ∧
        -μ_neg ≤ (n : ℝ)⁻¹ * ∑ u : Fin n, X u - c_curv ∧
        (∀ B : Fin m_b → Fin n,
          (m_b : ℝ)⁻¹ * ∑ r : Fin m_b, X (B r) - c_curv ≤ Φ (step k θ B) - Φ θ)) :
    let firstExitCoordEvent : Finset (Fin T → (Fin m_b → Fin n)) :=
      Finset.univ.filter fun ω : Fin T → (Fin m_b → Fin n) =>
        ∃ (t : ℕ) (ht : t ≤ T),
          (∀ (j : ℕ) (hj : j < t),
            InCorridor (prefixStochTraj step θ₀ ω j (le_trans hj.le ht))) ∧
          Φ (prefixStochTraj step θ₀ ω t ht) < c
    ∑ ω ∈ firstExitCoordEvent, prodProb (Paper.Ch5.finitePoolBatchProb n m_b) T ω ≤
      if T = 0 then (0 : ℝ) else Real.exp (-((m_b : ℝ) * Δ_eff ^ 2 / (2 * (T : ℝ) * R_step ^ 2))) := by
  intro firstExitCoordEvent
  by_cases hT0 : T = 0
  · rw [ite_eq_left hT0]
    have hempty : firstExitCoordEvent = ∅ := Finset.eq_empty_iff_forall_notMem.mpr fun ω hω => by
      rcases (Finset.mem_filter.mp hω).2 with ⟨t, ht, _, hlt⟩
      have ht0 : t = 0 := by omega
      subst ht0; simp only [prefixStochTraj] at hlt; simp [hT0] at hinit; linarith
    rw [hempty, Finset.sum_empty]
  · rw [ite_eq_right hT0]
    have hT_pos : 1 ≤ T := Nat.pos_of_ne_zero hT0
    let Ω := Fin m_b → Fin n
    let Active : State → Prop := fun θ => InCorridor θ ∧ c ≤ Φ θ
    let Y : Fin T → (Fin T → Ω) → ℝ := fun k ω =>
      if ∀ (j : ℕ) (hj : j ≤ k.val),
          Active (prefixStochTraj step θ₀ ω j (Nat.le_trans hj k.isLt.le))
      then Φ (prefixStochTraj step θ₀ ω (k.val + 1) k.isLt) -
        Φ (prefixStochTraj step θ₀ ω k.val k.isLt.le)
      else 0
    have hadapt : ∀ (k : Fin T) (ω₁ ω₂ : Fin T → Ω),
        (∀ j : Fin T, j.val ≤ k.val → ω₁ j = ω₂ j) → Y k ω₁ = Y k ω₂ := by
      intro k ω₁ ω₂ hEq
      have hpref : ∀ (j : ℕ) (hj : j ≤ k.val),
          prefixStochTraj step θ₀ ω₁ j (Nat.le_trans hj k.isLt.le) =
            prefixStochTraj step θ₀ ω₂ j (Nat.le_trans hj k.isLt.le) := fun j hj =>
        prefixStochTraj_congr step θ₀ j _ fun r hr => hEq r (le_trans hr.le hj)
      have hsucc : prefixStochTraj step θ₀ ω₁ (k.val + 1) k.isLt =
          prefixStochTraj step θ₀ ω₂ (k.val + 1) k.isLt :=
        prefixStochTraj_congr step θ₀ (k.val + 1) k.isLt fun r hr => hEq r (Nat.lt_succ_iff.mp hr)
      have hiff : (∀ (j : ℕ) (hj : j ≤ k.val),
            Active (prefixStochTraj step θ₀ ω₁ j (Nat.le_trans hj k.isLt.le))) ↔
          (∀ (j : ℕ) (hj : j ≤ k.val),
            Active (prefixStochTraj step θ₀ ω₂ j (Nat.le_trans hj k.isLt.le))) :=
        ⟨fun h j hj => by rw [← hpref j hj]; exact h j hj,
         fun h j hj => by rw [hpref j hj]; exact h j hj⟩
      dsimp [Y]
      by_cases h1 : ∀ (j : ℕ) (hj : j ≤ k.val),
          Active (prefixStochTraj step θ₀ ω₁ j (Nat.le_trans hj k.isLt.le))
      · rw [ite_eq_left h1, ite_eq_left (hiff.mp h1), hpref k.val le_rfl, hsucc]
      · rw [ite_eq_right h1, ite_eq_right (fun h2 => h1 (hiff.mpr h2))]
    have hcond_Y : ∀ (k : Fin T) (ω_pre : Fin T → Ω),
        ∃ (X : Fin n → ℝ) (c_curv : ℝ), (∀ u : Fin n, |X u| ≤ R_step) ∧
          -μ_neg ≤ (n : ℝ)⁻¹ * ∑ u : Fin n, X u - c_curv ∧
          (∀ B : Ω, (m_b : ℝ)⁻¹ * ∑ r : Fin m_b, X (B r) - c_curv ≤
            Y k (Function.update ω_pre k B)) := by
      intro k ω_pre
      have hupd_eq : ∀ (B : Ω) (j : ℕ) (hj : j ≤ k.val),
          prefixStochTraj step θ₀ (Function.update ω_pre k B) j (Nat.le_trans hj k.isLt.le) =
            prefixStochTraj step θ₀ ω_pre j (Nat.le_trans hj k.isLt.le) := fun B j hj =>
        prefixStochTraj_congr step θ₀ j _ fun r _ => Function.update_of_ne
          (fun h => by have : r.val = k.val := congrArg Fin.val h; omega) B ω_pre
      set θ_k := prefixStochTraj step θ₀ ω_pre k.val k.isLt.le
      by_cases hok : ∀ (j : ℕ) (hj : j ≤ k.val),
          Active (prefixStochTraj step θ₀ ω_pre j (Nat.le_trans hj k.isLt.le))
      · obtain ⟨X, c_curv, hX, hdrift, hlb⟩ := hcond k.val θ_k k.isLt (hok k.val le_rfl).1
        refine ⟨X, c_curv, hX, hdrift, fun B => ?_⟩
        have hok_B : ∀ (j : ℕ) (hj : j ≤ k.val), Active (prefixStochTraj step θ₀
            (Function.update ω_pre k B) j (Nat.le_trans hj k.isLt.le)) := fun j hj => by
          rw [hupd_eq B j hj]; exact hok j hj
        have hstep_B : prefixStochTraj step θ₀ (Function.update ω_pre k B) (k.val + 1) k.isLt =
            step k.val θ_k B := by
          dsimp [prefixStochTraj]; rw [hupd_eq B k.val le_rfl]
          change step k.val θ_k (Function.update ω_pre k B k) = step k.val θ_k B
          rw [Function.update_self]
        dsimp [Y]; rw [ite_eq_left hok_B, hstep_B, hupd_eq B k.val le_rfl]; exact hlb B
      · refine ⟨fun _ => 0, 0, fun _ => by rw [abs_zero]; exact hR.le, by simp; linarith, fun B => ?_⟩
        have hnot_B : ¬ ∀ (j : ℕ) (hj : j ≤ k.val), Active (prefixStochTraj step θ₀
            (Function.update ω_pre k B) j (Nat.le_trans hj k.isLt.le)) :=
          fun h => hok fun j hj => by rw [← hupd_eq B j hj]; exact h j hj
        dsimp [Y]; rw [ite_eq_right hnot_B]; simp
    have hdev : ∀ ω ∈ firstExitCoordEvent, ∑ k : Fin T, Y k ω ≤ (T : ℝ) * (-μ_neg) - Δ_eff := by
      intro ω hω
      rcases (Finset.mem_filter.mp hω).2 with ⟨t₀, ht₀, hcorr₀, hΦ₀⟩
      have hex : ∃ (t : ℕ) (ht : t ≤ T), Φ (prefixStochTraj step θ₀ ω t ht) < c := ⟨t₀, ht₀, hΦ₀⟩
      let t_first : ℕ := Nat.find hex
      obtain ⟨ht_le, hΦ_first⟩ := Nat.find_spec hex
      have hbefore : ∀ (j : ℕ) (hj : j < t_first),
          Active (prefixStochTraj step θ₀ ω j (le_trans hj.le ht_le)) := fun j hj =>
        ⟨hcorr₀ j (lt_of_lt_of_le hj (Nat.find_min' hex ⟨ht₀, hΦ₀⟩)),
         Classical.byContradiction fun hnot => Nat.find_min hex hj ⟨le_trans hj.le ht_le, not_le.mp hnot⟩⟩
      have hnot_act : ¬ Active (prefixStochTraj step θ₀ ω t_first ht_le) := fun h => by linarith [h.2]
      have htele : ∀ (m : ℕ) (hm_le : m ≤ t_first),
          ∑ k : Fin T, (if k.val < m then Y k ω else 0) =
            Φ (prefixStochTraj step θ₀ ω m (le_trans hm_le ht_le)) - Φ θ₀ := by
        intro m
        induction m with
        | zero => intro _; simp [prefixStochTraj]
        | succ m ihm =>
          intro hm1
          have hm_le : m ≤ t_first := Nat.le_of_succ_le hm1
          let k_m : Fin T := ⟨m, lt_of_lt_of_le hm1 ht_le⟩
          have hsum_split : (∑ k : Fin T, if k.val < m + 1 then Y k ω else 0) =
              (∑ k : Fin T, if k.val < m then Y k ω else 0) + Y k_m ω := by
            have hs : (∑ k : Fin T, if k = k_m then Y k ω else 0) = Y k_m ω := by simp
            rw [← hs, ← Finset.sum_add_distrib]
            refine Finset.sum_congr rfl fun k _ => ?_
            rcases lt_trichotomy k.val m with hlt_m | heq_m | hgt_m
            · simp [hlt_m, Nat.lt_succ_of_lt hlt_m, show k ≠ k_m from fun h => hlt_m.ne (congrArg Fin.val h)]
            · have hk_eq : k = k_m := Fin.ext heq_m
              simp [hk_eq, k_m]
            · simp [not_lt_of_gt hgt_m, show ¬ k.val < m + 1 by omega, show k ≠ k_m from fun h => hgt_m.ne' (congrArg Fin.val h)]
          have hok_m : ∀ (j : ℕ) (hj : j ≤ k_m.val),
              Active (prefixStochTraj step θ₀ ω j (Nat.le_trans hj k_m.isLt.le)) :=
            fun j hj => hbefore j (lt_of_le_of_lt hj hm1)
          have hY_km : Y k_m ω = Φ (prefixStochTraj step θ₀ ω (m + 1) (le_trans hm1 ht_le)) -
              Φ (prefixStochTraj step θ₀ ω m (le_trans hm_le ht_le)) := by
            dsimp [Y, k_m]; rw [ite_eq_left hok_m]
          rw [hsum_split, ihm hm_le, hY_km]; ring
      have hsum_eq : ∑ k : Fin T, Y k ω = ∑ k : Fin T, if k.val < t_first then Y k ω else 0 := by
        refine Finset.sum_congr rfl fun k _ => ?_
        split_ifs with hk_lt
        · rfl
        · have hnot_ok : ¬ ∀ (j : ℕ) (hj : j ≤ k.val),
              Active (prefixStochTraj step θ₀ ω j (Nat.le_trans hj k.isLt.le)) :=
            fun h => hnot_act (h t_first (Nat.le_of_not_lt hk_lt))
          dsimp [Y]; rw [ite_eq_right hnot_ok]
      rw [hsum_eq, htele t_first le_rfl, mul_neg]; linarith
    exact adapted_minibatch_azuma_hoeffding_lower_tail hn hm hT_pos Y (μ_step := -μ_neg)
      hR hΔ.le hadapt hcond_Y firstExitCoordEvent hdev

/-- **Multi-Coordinate Cone Minibatch First-Exit Azuma–Hoeffding Union Bound**:
Union bound over `r : Fin M` for `first_exit_scalar_minibatch_azuma_tail`, bounding the exit event
from `InCorridor θ := InGeo θ ∧ ∀ r, c r ≤ Φ r θ` by
`M * exp (-((m_b : ℝ) * Δ_eff^2 / (2 * T * R_step^2)))` (and `0` when `T = 0`). -/
theorem first_exit_cone_minibatch_azuma_tail
    {State : Type*} {n m_b : ℕ} (hn : 0 < n) (hm : 1 ≤ m_b)
    (step : ℕ → State → (Fin m_b → Fin n) → State) (θ₀ : State)
    {M : ℕ} (Φ : Fin M → State → ℝ) (c : Fin M → ℝ) (InGeo : State → Prop)
    {T : ℕ} {Δ_eff R_step : ℝ} (μ_neg : Fin M → ℝ)
    (hΔ : 0 < Δ_eff) (hμ_neg : ∀ r : Fin M, 0 ≤ μ_neg r) (hR : 0 < R_step)
    (hinit : ∀ r : Fin M, c r + Δ_eff + (T : ℝ) * μ_neg r ≤ Φ r θ₀)
    (hgeo : ∀ (ω : Fin T → (Fin m_b → Fin n)) (t : ℕ) (ht : t ≤ T),
      (∀ (j : ℕ) (hj : j < t),
        InGeo (prefixStochTraj step θ₀ ω j (le_trans hj.le ht)) ∧
        ∀ r : Fin M, c r ≤ Φ r (prefixStochTraj step θ₀ ω j (le_trans hj.le ht))) →
      InGeo (prefixStochTraj step θ₀ ω t ht))
    (hcond : ∀ (r : Fin M) (k : ℕ) (θ : State), k < T →
      (InGeo θ ∧ ∀ q : Fin M, c q ≤ Φ q θ) →
      ∃ (X : Fin n → ℝ) (c_curv : ℝ),
        (∀ u : Fin n, |X u| ≤ R_step) ∧
        -(μ_neg r) ≤ (n : ℝ)⁻¹ * ∑ u : Fin n, X u - c_curv ∧
        (∀ B : Fin m_b → Fin n,
          (m_b : ℝ)⁻¹ * ∑ s : Fin m_b, X (B s) - c_curv ≤ Φ r (step k θ B) - Φ r θ)) :
    let InCorridor : State → Prop := fun θ => InGeo θ ∧ ∀ r : Fin M, c r ≤ Φ r θ
    let exitEvent : Finset (Fin T → (Fin m_b → Fin n)) :=
      Finset.univ.filter fun ω : Fin T → (Fin m_b → Fin n) =>
        ∃ (t : ℕ) (ht : t ≤ T), ¬ InCorridor (prefixStochTraj step θ₀ ω t ht)
    ∑ ω ∈ exitEvent, prodProb (Paper.Ch5.finitePoolBatchProb n m_b) T ω ≤
      if T = 0 then (0 : ℝ)
      else (M : ℝ) * Real.exp (-((m_b : ℝ) * Δ_eff ^ 2 / (2 * (T : ℝ) * R_step ^ 2))) := by
  intro InCorridor exitEvent
  let Ω := Fin m_b → Fin n
  let P := Paper.Ch5.finitePoolBatchProb n m_b
  have hp_nn : ∀ B : Ω, 0 ≤ P B := fun _ => inv_nonneg.mpr (pow_pos (Nat.cast_pos.mpr hn) m_b).le
  let coordExit : Fin M → Finset (Fin T → Ω) := fun r =>
    Finset.univ.filter fun ω : Fin T → Ω =>
      ∃ (t : ℕ) (ht : t ≤ T),
        (∀ (j : ℕ) (hj : j < t), InCorridor (prefixStochTraj step θ₀ ω j (le_trans hj.le ht))) ∧
        Φ r (prefixStochTraj step θ₀ ω t ht) < c r
  have hcoord_tail : ∀ r : Fin M, ∑ ω ∈ coordExit r, prodProb P T ω ≤
      if T = 0 then (0 : ℝ) else Real.exp (-((m_b : ℝ) * Δ_eff ^ 2 / (2 * (T : ℝ) * R_step ^ 2))) :=
    fun r => by
      dsimp only [coordExit]
      convert first_exit_scalar_minibatch_azuma_tail hn hm step θ₀ (Φ r) InCorridor
        hΔ (hμ_neg r) hR (hinit r) (fun k θ hk h => hcond r k θ hk h)
  have hpt : ∀ ω ∈ exitEvent, prodProb P T ω ≤
      ∑ r : Fin M, if ω ∈ coordExit r then prodProb P T ω else 0 := by
    intro ω hω
    have hex : ∃ (t : ℕ) (ht : t ≤ T), ¬ InCorridor (prefixStochTraj step θ₀ ω t ht) :=
      (Finset.mem_filter.mp hω).2
    let t_first : ℕ := Nat.find hex
    obtain ⟨ht_le, hnot_corr⟩ := Nat.find_spec hex
    have hbefore : ∀ (j : ℕ) (hj : j < t_first),
        InCorridor (prefixStochTraj step θ₀ ω j (le_trans hj.le ht_le)) :=
      fun j hj => Classical.byContradiction fun hnot =>
        Nat.find_min hex hj ⟨le_trans hj.le ht_le, hnot⟩
    obtain ⟨r₀, hr₀⟩ : ∃ r : Fin M, Φ r (prefixStochTraj step θ₀ ω t_first ht_le) < c r := by
      by_contra hnot; push Not at hnot; exact hnot_corr ⟨hgeo ω t_first ht_le hbefore, hnot⟩
    have hmem : ω ∈ coordExit r₀ :=
      Finset.mem_filter.mpr ⟨Finset.mem_univ ω, ⟨t_first, ht_le, hbefore, hr₀⟩⟩
    calc prodProb P T ω
        = if ω ∈ coordExit r₀ then prodProb P T ω else 0 := by rw [ite_eq_left hmem]
      _ ≤ ∑ r : Fin M, if ω ∈ coordExit r then prodProb P T ω else 0 := Finset.single_le_sum
          (f := fun r : Fin M => if ω ∈ coordExit r then prodProb P T ω else 0)
          (fun r _ => by split_ifs <;> [exact prodProb_nonneg hp_nn T ω; exact le_rfl]) (Finset.mem_univ r₀)
  calc ∑ ω ∈ exitEvent, prodProb P T ω
      ≤ ∑ ω ∈ exitEvent, ∑ r : Fin M, if ω ∈ coordExit r then prodProb P T ω else 0 := Finset.sum_le_sum hpt
    _ ≤ ∑ ω : Fin T → Ω, ∑ r : Fin M, if ω ∈ coordExit r then prodProb P T ω else 0 :=
        Finset.sum_le_univ_sum_of_nonneg fun ω => Finset.sum_nonneg fun r _ => by
          split_ifs <;> [exact prodProb_nonneg hp_nn T ω; exact le_rfl]
    _ = ∑ r : Fin M, ∑ ω ∈ coordExit r, prodProb P T ω := by
        rw [Finset.sum_comm]; refine Finset.sum_congr rfl fun r _ => ?_
        rw [← Finset.sum_filter]; congr 1; ext ω; simp
    _ ≤ ∑ _r : Fin M, if T = 0 then (0 : ℝ) else Real.exp (-((m_b : ℝ) * Δ_eff ^ 2 / (2 * (T : ℝ) * R_step ^ 2))) :=
        Finset.sum_le_sum fun r _ => hcoord_tail r
    _ = if T = 0 then (0 : ℝ) else (M : ℝ) * Real.exp (-((m_b : ℝ) * Δ_eff ^ 2 / (2 * (T : ℝ) * R_step ^ 2))) := by
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]; split_ifs <;> ring

end
end
end
end Paper.CoherentFitting
