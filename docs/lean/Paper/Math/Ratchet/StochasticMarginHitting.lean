module

public import Paper.Math.Ratchet.AdaptedAzuma
public import Paper.Math.Splitting.TimescaleAndMainTheorem
public import Paper.Math.Splitting.TubularClosure
public import Paper.Math.Splitting.MicroscopicDischarges
public import Paper.Math.Splitting.TwoStageSplitting
public import Paper.Math.Splitting.CapacityRelease
public import Paper.Math.Splitting.DiscreteClosureAndMulticlass
public import Paper.Math.Splitting.CrossStageInterference
public import Paper.Math.Ratchet.SnrAndMultiBlockTension
import Mathlib.Tactic

/-!
# Paper.Math.Ratchet.StochasticMarginHitting — Stochastic Trajectory Margin Hitting & CE Notch Retention

Provides `prefixStochTraj`, `prefixStochTraj_congr`, and
`stochastic_multistep_margin_hitting_high_prob`.
-/

namespace Paper.CoherentFitting

open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- Causal `N`-step stochastic trajectory driven by mini-batch sequence `ω : Fin N → Ω`. -/
def prefixStochTraj {S Ω : Type*} (step : ℕ → S → Ω → S) (s₀ : S) {N : ℕ}
    (ω : Fin N → Ω) : ∀ k : ℕ, k ≤ N → S
  | 0, _ => s₀
  | k + 1, hk =>
      step k (prefixStochTraj step s₀ ω k (Nat.le_of_succ_le hk))
        (ω ⟨k, Nat.lt_of_succ_le hk⟩)

lemma prefixStochTraj_congr {S Ω : Type*} (step : ℕ → S → Ω → S) (s₀ : S) {N : ℕ}
    {ω₁ ω₂ : Fin N → Ω} :
    ∀ (k : ℕ) (hk : k ≤ N),
      (∀ j : Fin N, j.val < k → ω₁ j = ω₂ j) →
      prefixStochTraj step s₀ ω₁ k hk = prefixStochTraj step s₀ ω₂ k hk
  | 0, _, _ => rfl
  | k + 1, hk, hpre => by
      dsimp [prefixStochTraj]
      have hprev := prefixStochTraj_congr step s₀ k (Nat.le_of_succ_le hk)
        (fun j hj => hpre j (Nat.lt_succ_of_lt hj))
      have hcur : ω₁ ⟨k, Nat.lt_of_succ_le hk⟩ = ω₂ ⟨k, Nat.lt_of_succ_le hk⟩ :=
        hpre ⟨k, Nat.lt_of_succ_le hk⟩ (Nat.lt_succ_self k)
      rw [hprev, hcur]

/-- **Theorem G3-A1 (`stochastic_multistep_margin_hitting_high_prob`, Discharging Deterministic `hm_grow`)**:
Genuine multi-step product-measure (`1 - δ`) trajectory closure over `N`-step mini-batch draws
`ω ∈ Fin N → (Fin m_s → Fin n_pool)` (`1 ≤ n_pool`, `1 ≤ m_s`) for an actual realized stochastic
mini-batch trajectory `θ_k(ω) = prefixStochTraj step θ_start ω k hk` whose positive SNR drift
`E_u[Δm k θ u] ≥ η * (β_s / 2)` holds while `m_obs θ < γ₀`, and whose post-saturation dynamics
follow CE notch retention:
1. **Sub-Gaussian hitting-failure tail**:
   `noHitEvent.card / ((n_pool ^ m_s) ^ N) ≤ exp (- (N * (η * (β_s / 4))^2 / (2 * R_step^2))) ≤ δ`;
2. **High-probability (`≥ 1 - δ`) realized hitting & post-hit CE notch retention**:
   for every realized `ω ∈ goodEvent` (measure `≥ 1 - δ`), there exists `k_hit ≤ N` with
   `γ₀ ≤ m_obs (θ_{k_hit}(ω))`, and at step `N`,
   `M_buf - η * κ_ret ≤ m_obs (θ_N(ω))` and `1 - ceProb (m_obs (θ_N(ω))) ≤ exp (-(M_buf - η * κ_ret))`. -/
theorem stochastic_multistep_margin_hitting_high_prob
    {S : Type*} {n_pool m_s N : ℕ}
    (hn_pool : 1 ≤ n_pool) (_hm_s : 1 ≤ m_s)
    (step : ℕ → S → (Fin m_s → Fin n_pool) → S)
    (θ_start : S) (m_obs : S → ℝ)
    (Δm : ℕ → S → (Fin m_s → Fin n_pool) → ℝ)
    {γ₀ η β_s m_low R_step δ g_self κ_ret M_buf : ℝ}
    (hη : 0 < η) (hβ_s : 0 < β_s) (hR : 0 < R_step)
    (hδ_pos : 0 < δ) (_hδ_le : δ ≤ 1)
    (hm_start : m_low ≤ m_obs θ_start)
    (hN_drift : Paper.Math.Splitting.Multistage.discreteStageStepCount γ₀ η m_low (β_s / 4) ≤ N)
    (hN_conf : 2 * R_step ^ 2 * Real.log (1 / δ) / (η * (β_s / 4)) ^ 2 ≤ (N : ℝ))
    (hstep_grow : ∀ (k : ℕ) (θ : S) (u : Fin m_s → Fin n_pool),
      k < N → m_obs θ < γ₀ → m_obs θ + Δm k θ u ≤ m_obs (step k θ u))
    (hcond_snr : ∀ (k : ℕ) (θ : S),
      k < N → m_obs θ < γ₀ →
      (∃ a b : ℝ, b - a ≤ 2 * R_step ∧
        (∀ u : Fin m_s → Fin n_pool, a ≤ Δm k θ u ∧ Δm k θ u ≤ b)) ∧
      η * (β_s / 2) ≤
        ∑ u : Fin m_s → Fin n_pool, Paper.Ch5.finitePoolBatchProb n_pool m_s u * Δm k θ u)
    (hg_self : 0 < g_self) (hκ_ret : 0 ≤ κ_ret)
    (hM_buf_le : M_buf ≤ γ₀)
    (hrepair : κ_ret ≤ g_self * (1 - Paper.Math.Splitting.Multistage.ceProb M_buf))
    (hbuf : η * κ_ret < M_buf)
    (hstep_ret : ∀ (k : ℕ) (θ : S) (u : Fin m_s → Fin n_pool),
      k < N →
      m_obs θ + η * (g_self * (1 - Paper.Math.Splitting.Multistage.ceProb (m_obs θ)) - κ_ret) ≤
        m_obs (step k θ u)) :
    let Ω := Fin m_s → Fin n_pool
    let P_N := prodProb (Paper.Ch5.finitePoolBatchProb n_pool m_s) N
    let totalCard : ℝ := (((n_pool ^ m_s) ^ N : ℕ) : ℝ)
    let noHitEvent : Finset (Fin N → Ω) :=
      Finset.univ.filter (fun ω : Fin N → Ω =>
        ∀ (k : ℕ) (hk : k ≤ N), m_obs (prefixStochTraj step θ_start ω k hk) < γ₀)
    let goodEvent : Finset (Fin N → Ω) := Finset.univ \ noHitEvent
    ((noHitEvent.card : ℝ) / totalCard = ∑ ω ∈ noHitEvent, P_N ω ∧
      (noHitEvent.card : ℝ) / totalCard ≤
        Real.exp (-((N : ℝ) * (η * (β_s / 4)) ^ 2 / (2 * R_step ^ 2))) ∧
      (noHitEvent.card : ℝ) / totalCard ≤ δ) ∧
    (1 - δ ≤ (goodEvent.card : ℝ) / totalCard ∧
      ∀ ω ∈ goodEvent,
        (∃ (k_hit : ℕ) (hk : k_hit ≤ N),
          γ₀ ≤ m_obs (prefixStochTraj step θ_start ω k_hit hk)) ∧
        M_buf - η * κ_ret ≤ m_obs (prefixStochTraj step θ_start ω N le_rfl) ∧
        1 - Paper.Math.Splitting.Multistage.ceProb (m_obs (prefixStochTraj step θ_start ω N le_rfl)) ≤
          Real.exp (-(M_buf - η * κ_ret))) := by
  classical
  intro Ω P_N totalCard noHitEvent goodEvent
  have hN_ge1 : 1 ≤ N := le_trans (le_max_left 1 _) hN_drift
  have hN_pos : (0 : ℝ) < (N : ℝ) := by
    exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hN_ge1)
  have hn_pos : (0 : ℝ) < (n_pool : ℝ) := by
    exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hn_pool)
  have hnm_pos : (0 : ℝ) < (n_pool : ℝ) ^ m_s := pow_pos hn_pos m_s
  have htot_pos : 0 < totalCard := by
    dsimp [totalCard]
    rw [Nat.cast_pow, Nat.cast_pow]
    exact pow_pos hnm_pos N
  let p : Ω → ℝ := Paper.Ch5.finitePoolBatchProb n_pool m_s
  have hp_nn : ∀ u : Ω, 0 ≤ p u := fun _ => inv_nonneg.mpr hnm_pos.le
  have hp_sum : ∑ u : Ω, p u = 1 := by
    dsimp [p, Paper.Ch5.finitePoolBatchProb, Ω]
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_pi, Finset.prod_const,
      Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    simp [Nat.cast_pow, mul_inv_cancel₀ hnm_pos.ne']
  set μ_step : ℝ := η * (β_s / 2)
  let Y_tilde : Fin N → (Fin N → Ω) → ℝ := fun k ω =>
    let θ_k := prefixStochTraj step θ_start ω k.val (Nat.le_of_lt k.isLt)
    if m_obs θ_k < γ₀ then Δm k.val θ_k (ω k) else μ_step
  have hadapt : ∀ (k : Fin N) (ω₁ ω₂ : Fin N → Ω),
      (∀ j : Fin N, j.val ≤ k.val → ω₁ j = ω₂ j) → Y_tilde k ω₁ = Y_tilde k ω₂ := by
    intro k ω₁ ω₂ hEq
    dsimp [Y_tilde]
    have hθ_eq :
        prefixStochTraj step θ_start ω₁ k.val (Nat.le_of_lt k.isLt) =
          prefixStochTraj step θ_start ω₂ k.val (Nat.le_of_lt k.isLt) :=
      prefixStochTraj_congr step θ_start k.val (Nat.le_of_lt k.isLt)
        (fun j hj => hEq j (Nat.le_of_lt hj))
    have hcur : ω₁ k = ω₂ k := hEq k le_rfl
    rw [hθ_eq, hcur]
  have hcond : ∀ (k : Fin N) (ω_pre : Fin N → Ω),
      ∃ a b : ℝ, b - a ≤ 2 * R_step ∧
        (∀ u : Ω, a ≤ Y_tilde k (Function.update ω_pre k u) ∧
          Y_tilde k (Function.update ω_pre k u) ≤ b) ∧
        μ_step ≤ ∑ u : Ω, p u * Y_tilde k (Function.update ω_pre k u) := by
    intro k ω_pre
    set θ_k := prefixStochTraj step θ_start ω_pre k.val (Nat.le_of_lt k.isLt)
    have hθ_upd : ∀ u : Ω,
        prefixStochTraj step θ_start (Function.update ω_pre k u) k.val (Nat.le_of_lt k.isLt) =
          θ_k := by
      intro u
      apply prefixStochTraj_congr
      intro j hj
      have hjk : j ≠ k := fun h => Nat.ne_of_lt hj (congrArg Fin.val h)
      exact Function.update_of_ne hjk u ω_pre
    by_cases hlt : m_obs θ_k < γ₀
    · obtain ⟨⟨a, b, hba, hab⟩, hsnr⟩ := hcond_snr k.val θ_k k.isLt hlt
      have heval : ∀ u : Ω, Y_tilde k (Function.update ω_pre k u) = Δm k.val θ_k u := by
        intro u
        dsimp [Y_tilde]
        simp only [hθ_upd u, hlt, ↓reduceIte, Function.update_self]
      refine ⟨a, b, hba, fun u => ?_, ?_⟩
      · rw [heval u]; exact hab u
      · simp_rw [heval]; exact hsnr
    · have heval : ∀ u : Ω, Y_tilde k (Function.update ω_pre k u) = μ_step := by
        intro u
        dsimp [Y_tilde]
        simp only [hθ_upd u, hlt, ↓reduceIte]
      refine ⟨μ_step, μ_step, by linarith, fun u => by rw [heval u]; exact ⟨le_rfl, le_rfl⟩, ?_⟩
      simp_rw [heval, ← Finset.sum_mul, hp_sum, one_mul]
      exact le_rfl
  set Δ_tot : ℝ := (N : ℝ) * (η * (β_s / 4))
  have hΔ_nn : 0 ≤ Δ_tot := by positivity
  have hN_ceil_le : Nat.ceil ((γ₀ - m_low) / (η * (β_s / 4))) ≤ N :=
    le_trans (le_max_right 1 _) hN_drift
  have hrate4_pos : 0 < η * (β_s / 4) := by positivity
  have hgap_le_Δ : γ₀ - m_low ≤ Δ_tot := by
    have h1 : (γ₀ - m_low) / (η * (β_s / 4)) ≤ (N : ℝ) :=
      le_trans (Nat.le_ceil _) (by exact_mod_cast hN_ceil_le)
    exact (div_le_iff₀ hrate4_pos).mp h1
  have hnoHit_dev : ∀ ω ∈ noHitEvent, ∑ k : Fin N, Y_tilde k ω ≤ (N : ℝ) * μ_step - Δ_tot := by
    intro ω hω
    have hno : ∀ (k : ℕ) (hk : k ≤ N), m_obs (prefixStochTraj step θ_start ω k hk) < γ₀ :=
      (Finset.mem_filter.mp hω).2
    have htele : ∀ (m : ℕ) (hm : m ≤ N),
        m_obs θ_start +
            ∑ k : Fin N, (if k.val < m then Y_tilde k ω else 0) ≤
          m_obs (prefixStochTraj step θ_start ω m hm) := by
      intro m
      induction m with
      | zero =>
        intro _
        simp [prefixStochTraj]
      | succ m ihm =>
        intro hm1
        have hm_le : m ≤ N := Nat.le_of_succ_le hm1
        have hm_lt : m < N := Nat.lt_of_succ_le hm1
        have hprev := ihm hm_le
        let k_m : Fin N := ⟨m, hm_lt⟩
        have hsum_split :
            (∑ k : Fin N, if k.val < m + 1 then Y_tilde k ω else 0) =
              (∑ k : Fin N, if k.val < m then Y_tilde k ω else 0) + Y_tilde k_m ω := by
          have hpt : ∀ k : Fin N,
              (if k.val < m + 1 then Y_tilde k ω else 0) =
                (if k.val < m then Y_tilde k ω else 0) +
                  (if k = k_m then Y_tilde k ω else 0) := by
            intro k
            by_cases hlt_m : k.val < m
            · have hlt_m1 : k.val < m + 1 := Nat.lt_succ_of_lt hlt_m
              have hne : k ≠ k_m := fun h => Nat.ne_of_lt hlt_m (congrArg Fin.val h)
              simp only [hlt_m, hlt_m1, hne, ↓reduceIte, add_zero]
            · by_cases heq_m : k.val = m
              · have hlt_m1 : k.val < m + 1 := by omega
                have heq_fin : k = k_m := Fin.ext heq_m
                simp only [hlt_m, hlt_m1, ↓reduceIte, zero_add]; simp only [heq_fin, ↓reduceIte]
              · have hnot1 : ¬ k.val < m + 1 := by omega
                have hne : k ≠ k_m := fun h => heq_m (congrArg Fin.val h)
                simp only [hlt_m, hnot1, hne, ↓reduceIte, add_zero]
          simp_rw [hpt]
          rw [Finset.sum_add_distrib, Finset.sum_ite_eq']
          simp only [Finset.mem_univ, ↓reduceIte]
        rw [hsum_split]
        have hY_km :
            Y_tilde k_m ω =
              Δm m (prefixStochTraj step θ_start ω m hm_le) (ω k_m) := by
          dsimp [Y_tilde, k_m]
          have hlt_cur := hno m hm_le
          simp only [hlt_cur, ↓reduceIte]
        rw [hY_km]
        have hstep_m := hstep_grow m (prefixStochTraj step θ_start ω m hm_le) (ω k_m)
          hm_lt (hno m hm_le)
        dsimp [prefixStochTraj]
        linarith
    have hfull := htele N le_rfl
    have hsum_all :
        (∑ k : Fin N, if k.val < N then Y_tilde k ω else 0) = ∑ k : Fin N, Y_tilde k ω :=
      Finset.sum_congr rfl fun k _ => by simp [k.isLt]
    rw [hsum_all] at hfull
    have hlt_end : m_obs (prefixStochTraj step θ_start ω N le_rfl) < γ₀ := hno N le_rfl
    have hsum_lt : ∑ k : Fin N, Y_tilde k ω < Δ_tot := by linarith
    have hμ_sub : (N : ℝ) * μ_step - Δ_tot = Δ_tot := by
      dsimp [μ_step, Δ_tot]; ring
    linarith
  have htail := adapted_azuma_hoeffding_lower_tail p hp_nn hp_sum hN_ge1 Y_tilde hR hΔ_nn
    hadapt hcond noHitEvent hnoHit_dev
  have hcard_eq : ∀ E : Finset (Fin N → Ω),
      (E.card : ℝ) / totalCard = ∑ ω ∈ E, P_N ω := by
    intro E
    dsimp [P_N]
    simp_rw [prodProb_finitePoolBatchProb_eq n_pool m_s N]
    rw [Finset.sum_const, nsmul_eq_mul, div_eq_mul_inv]
  have hexp_simp :
      -(Δ_tot ^ 2 / (2 * (N : ℝ) * R_step ^ 2)) =
        -((N : ℝ) * (η * (β_s / 4)) ^ 2 / (2 * R_step ^ 2)) := by
    dsimp [Δ_tot]
    field_simp [hN_pos.ne', hR.ne']
  rw [hexp_simp] at htail
  have htail_le_δ :
      Real.exp (-((N : ℝ) * (η * (β_s / 4)) ^ 2 / (2 * R_step ^ 2))) ≤ δ := by
    have hsq_pos : 0 < (η * (β_s / 4)) ^ 2 := sq_pos_of_pos hrate4_pos
    have h2R_pos : 0 < 2 * R_step ^ 2 := by positivity
    have hmul1 : 2 * R_step ^ 2 * Real.log (1 / δ) ≤ (N : ℝ) * (η * (β_s / 4)) ^ 2 :=
      (div_le_iff₀ hsq_pos).mp hN_conf
    have hlog_le : Real.log (1 / δ) ≤ (N : ℝ) * (η * (β_s / 4)) ^ 2 / (2 * R_step ^ 2) := by
      rw [le_div_iff₀ h2R_pos]
      linarith
    have hneg_le : -((N : ℝ) * (η * (β_s / 4)) ^ 2 / (2 * R_step ^ 2)) ≤ Real.log δ := by
      have hlog_inv : Real.log (1 / δ) = -Real.log δ := by
        rw [one_div, Real.log_inv]
      linarith
    calc Real.exp (-((N : ℝ) * (η * (β_s / 4)) ^ 2 / (2 * R_step ^ 2)))
        ≤ Real.exp (Real.log δ) := Real.exp_le_exp.mpr hneg_le
      _ = δ := Real.exp_log hδ_pos
  have hnoHit_prob : (noHitEvent.card : ℝ) / totalCard ≤
      Real.exp (-((N : ℝ) * (η * (β_s / 4)) ^ 2 / (2 * R_step ^ 2))) := by
    rw [hcard_eq noHitEvent]
    exact htail
  have hnoHit_δ : (noHitEvent.card : ℝ) / totalCard ≤ δ := hnoHit_prob.trans htail_le_δ
  have huniv_div : ((Finset.univ : Finset (Fin N → Ω)).card : ℝ) / totalCard = 1 := by
    rw [hcard_eq Finset.univ]
    exact prodProb_sum_eq_one hp_sum N
  have hgood_prob : 1 - δ ≤ (goodEvent.card : ℝ) / totalCard := by
    have hpart_nat :
        goodEvent.card + noHitEvent.card = (Finset.univ : Finset (Fin N → Ω)).card := by
      dsimp [goodEvent]
      exact Finset.card_sdiff_add_card_eq_card (Finset.subset_univ noHitEvent)
    have hpart_real :
        (goodEvent.card : ℝ) + (noHitEvent.card : ℝ) =
          ((Finset.univ : Finset (Fin N → Ω)).card : ℝ) := by
      exact_mod_cast hpart_nat
    have hdiv_sum :
        (goodEvent.card : ℝ) / totalCard + (noHitEvent.card : ℝ) / totalCard = 1 := by
      rw [← add_div, hpart_real, huniv_div]
    linarith
  refine ⟨⟨hcard_eq noHitEvent, hnoHit_prob, hnoHit_δ⟩, hgood_prob, ?_⟩
  intro ω hω_good
  have hω_not_fail : ω ∉ noHitEvent := (Finset.mem_sdiff.mp hω_good).2
  have hex_hit : ∃ (k_hit : ℕ) (hk : k_hit ≤ N),
      γ₀ ≤ m_obs (prefixStochTraj step θ_start ω k_hit hk) := by
    by_contra hno
    apply hω_not_fail
    refine Finset.mem_filter.mpr ⟨Finset.mem_univ ω, fun k hk => ?_⟩
    by_contra hge
    exact hno ⟨k, hk, not_lt.mp hge⟩
  rcases hex_hit with ⟨k_hit, hk_hit, hhit_ge⟩
  -- Extend m_obs(θ_t(ω)) past t = N by self-repairing steps to apply `ce_notch_retention_uniform`
  let m_ext : ℕ → ℝ := fun t =>
    Nat.recOn t (m_obs θ_start) (fun n acc =>
      if hn1 : n + 1 ≤ N then
        m_obs (prefixStochTraj step θ_start ω (n + 1) hn1)
      else
        acc + η * (g_self * (1 - Paper.Math.Splitting.Multistage.ceProb acc) - κ_ret))
  have hm_ext_eq : ∀ (t : ℕ) (ht : t ≤ N),
      m_ext t = m_obs (prefixStochTraj step θ_start ω t ht) := by
    intro t
    cases t with
    | zero =>
      intro _
      rfl
    | succ n =>
      intro hn1
      dsimp [m_ext]
      simp only [hn1, ↓reduceDIte]
  have hm_ext_step : ∀ t : ℕ, k_hit ≤ t →
      m_ext t + η * (g_self * (1 - Paper.Math.Splitting.Multistage.ceProb (m_ext t)) - κ_ret) ≤
        m_ext (t + 1) := by
    intro t _
    by_cases ht1 : t + 1 ≤ N
    · have ht_le : t ≤ N := Nat.le_of_succ_le ht1
      have ht_lt : t < N := Nat.lt_of_succ_le ht1
      have hnext : m_ext (t + 1) = m_obs (prefixStochTraj step θ_start ω (t + 1) ht1) :=
        hm_ext_eq (t + 1) ht1
      rw [hm_ext_eq t ht_le, hnext]
      dsimp [prefixStochTraj]
      exact hstep_ret t (prefixStochTraj step θ_start ω t ht_le) (ω ⟨t, ht_lt⟩) ht_lt
    · change m_ext t + η * (g_self * (1 - Paper.Math.Splitting.Multistage.ceProb (m_ext t)) - κ_ret) ≤
          (if hn1 : t + 1 ≤ N then
            m_obs (prefixStochTraj step θ_start ω (t + 1) hn1)
          else
            m_ext t + η * (g_self * (1 - Paper.Math.Splitting.Multistage.ceProb (m_ext t)) - κ_ret))
      simp only [ht1, ↓reduceDIte]; exact le_rfl
  have hinit_ext : γ₀ ≤ m_ext k_hit := by
    rw [hm_ext_eq k_hit hk_hit]
    exact hhit_ge
  have hret := Paper.Math.Splitting.Multistage.ce_notch_retention_uniform hη hg_self hκ_ret hM_buf_le hrepair
    hbuf hinit_ext hm_ext_step
  have hat_N := hret.2 (N - k_hit)
  have hshift : k_hit + (N - k_hit) = N := Nat.add_sub_of_le hk_hit
  rw [hshift, hm_ext_eq N le_rfl] at hat_N
  exact ⟨⟨k_hit, hk_hit, hhit_ge⟩, hat_N.1, hat_N.2⟩

end
end
end Paper.CoherentFitting
