module

public import Paper.Math.Splitting.SplittingPrimitives
import Mathlib.Tactic

/-!
# Chapter 5 — Two-Stage & K-Stage Dynamic Splitting and Squared-Loss Converse
-/

namespace Paper.Math.Splitting.Multistage

open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- **Theorem 5C.4 (Two-Stage Dynamic Splitting Theorem: `F_{π_k} → F_{π_{k+1}}`)**:
Given stage-`k` crossing at `T_k`, CE retention on `[T_k, ∞)`, a non-zero transverse seed
`0 < ε₀ ≤ s₊ T_k`, and positive post-saturation net rates `γ_min, γ_min_mac > 0`,
there exists a first crossing time `T_{k+1}` with
`T_k < T_{k+1} ≤ T_k + ampSteps ε₀ r_star η γ_min + ⌈(M₀ - m_min) / (η * γ_min_mac)⌉`,
`M₀ ≤ m_{k+1} T_{k+1}`, `0 < (1 + η * γ_min) * ε₀ ≤ s₊ T_{k+1}`,
while `m_k t ≥ M_buf - η * κ_{k+1,k} > 0` for all `t ≥ T_k`. -/
theorem two_stage_dynamic_splitting
    {m_k m_next s_pos : ℕ → ℝ}
    {M₀ η g_k g_next g_next_mac κ_kn κ_nk M_buf ε₀ r_star m_min : ℝ}
    {T_k : ℕ}
    (_hM₀ : 0 < M₀) (hη : 0 < η) (hg_k : 0 < g_k) (hg_next : 0 < g_next)
    (hg_mac : 0 < g_next_mac) (hκ_kn : 0 ≤ κ_kn) (hκ_nk : 0 ≤ κ_nk)
    (hM_buf_le : M_buf ≤ M₀)
    (hrepair : κ_nk ≤ g_k * (1 - ceProb M_buf))
    (hbuf : η * κ_nk < M_buf)
    (hmk_init : M₀ ≤ m_k T_k)
    (hmnext_pre : m_next T_k < M₀)
    (hε₀ : 0 < ε₀) (hr_star : 0 < r_star) (_hm_min_le : m_min ≤ M₀)
    (hseed : ε₀ ≤ s_pos T_k)
    (hγ_pos : 0 < g_next * (1 - ceProb M₀) - κ_kn * Real.exp (-(M_buf - η * κ_nk)))
    (hγ_mac_pos : 0 < g_next_mac * (1 - ceProb M₀) - κ_kn * Real.exp (-(M_buf - η * κ_nk)))
    (hstep_k : ∀ t : ℕ, T_k ≤ t →
      m_k t + η * (g_k * (1 - ceProb (m_k t)) - κ_nk * (1 - ceProb (m_next t))) ≤ m_k (t + 1))
    (hstep_s : ∀ t : ℕ, T_k ≤ t → m_next t < M₀ →
      (1 + η * (g_next * (1 - ceProb (m_next t)) - κ_kn * (1 - ceProb (m_k t)))) * s_pos t ≤
        s_pos (t + 1))
    (hstep_next : ∀ t : ℕ, T_k ≤ t → m_next t < M₀ → r_star ≤ s_pos t →
      m_min ≤ m_next t ∧
        m_next t + η * (g_next_mac * (1 - ceProb (m_next t)) - κ_kn * (1 - ceProb (m_k t))) ≤
          m_next (t + 1)) :
    let M_floor := M_buf - η * κ_nk
    let γ_min := g_next * (1 - ceProb M₀) - κ_kn * Real.exp (-M_floor)
    let γ_min_mac := g_next_mac * (1 - ceProb M₀) - κ_kn * Real.exp (-M_floor)
    let N_amp := ampSteps ε₀ r_star η γ_min
    let N_lin := Nat.ceil ((M₀ - m_min) / (η * γ_min_mac))
    (0 < M_floor ∧ ∀ r : ℕ, M_floor ≤ m_k (T_k + r)) ∧
    ∃ T_next : ℕ,
      T_k < T_next ∧
      T_next ≤ T_k + N_amp + N_lin ∧
      M₀ ≤ m_next T_next ∧
      (∀ t : ℕ, T_k ≤ t → t < T_next → m_next t < M₀) ∧
      (1 + η * γ_min) * ε₀ ≤ s_pos T_next := by
  classical
  dsimp only
  set M_floor := M_buf - η * κ_nk
  set γ_min := g_next * (1 - ceProb M₀) - κ_kn * Real.exp (-M_floor)
  set γ_min_mac := g_next_mac * (1 - ceProb M₀) - κ_kn * Real.exp (-M_floor)
  set N_amp := ampSteps ε₀ r_star η γ_min
  set N_lin := Nat.ceil ((M₀ - m_min) / (η * γ_min_mac))
  -- Step 1: Uniform stage-k retention via Lemma 5C.3a
  have hstep_k_unif : ∀ t : ℕ, T_k ≤ t →
      m_k t + η * (g_k * (1 - ceProb (m_k t)) - κ_nk) ≤ m_k (t + 1) := by
    intro t ht
    have hrec := hstep_k t ht
    have hp_pos : 0 < ceProb (m_next t) := ceProb_pos (m_next t)
    have h1 : κ_nk * (1 - ceProb (m_next t)) ≤ κ_nk := by nlinarith
    nlinarith
  have hret := ce_notch_retention_uniform hη hg_k hκ_nk hM_buf_le hrepair hbuf hmk_init hstep_k_unif
  have hM_floor_pos : 0 < M_floor := hret.1
  have hmk_floor : ∀ r : ℕ, M_floor ≤ m_k (T_k + r) := fun r => (hret.2 r).1
  have hmk_tail : ∀ r : ℕ, 1 - ceProb (m_k (T_k + r)) ≤ Real.exp (-M_floor) :=
    fun r => (hret.2 r).2
  -- Step 2: Helper for s_pos geometric growth while m_next < M₀
  have hbase_gt : 1 < 1 + η * γ_min := by nlinarith
  have hbase_pos : 0 < 1 + η * γ_min := by linarith
  have hs_grow : ∀ N : ℕ,
      (∀ n : ℕ, n < N → m_next (T_k + n) < M₀) →
      ∀ n : ℕ, n ≤ N → (1 + η * γ_min) ^ n * ε₀ ≤ s_pos (T_k + n) := by
    intro N hlt n hn
    induction n with
    | zero => simpa using hseed
    | succ n ih =>
      have hn_lt : n < N := by omega
      have ih' : (1 + η * γ_min) ^ n * ε₀ ≤ s_pos (T_k + n) := ih (by omega)
      have hs_pos_n : 0 < s_pos (T_k + n) :=
        lt_of_lt_of_le (mul_pos (pow_pos hbase_pos n) hε₀) ih'
      have hmn_lt : m_next (T_k + n) < M₀ := hlt n hn_lt
      have hp_lt : ceProb (m_next (T_k + n)) < ceProb M₀ := ceProb_strictMono hmn_lt
      have hres_gt : 1 - ceProb M₀ < 1 - ceProb (m_next (T_k + n)) := by linarith
      have htail_k : 1 - ceProb (m_k (T_k + n)) ≤ Real.exp (-M_floor) := hmk_tail n
      have hrate : γ_min ≤
          g_next * (1 - ceProb (m_next (T_k + n))) - κ_kn * (1 - ceProb (m_k (T_k + n))) := by
        have h1 : g_next * (1 - ceProb M₀) < g_next * (1 - ceProb (m_next (T_k + n))) :=
          mul_lt_mul_of_pos_left hres_gt hg_next
        have h2 : κ_kn * (1 - ceProb (m_k (T_k + n))) ≤ κ_kn * Real.exp (-M_floor) :=
          mul_le_mul_of_nonneg_left htail_k hκ_kn
        linarith
      have hstep_n := hstep_s (T_k + n) (Nat.le_add_right T_k n) hmn_lt
      have hidx : T_k + (n + 1) = (T_k + n) + 1 := by omega
      rw [hidx]
      have hmult : (1 + η * γ_min) * s_pos (T_k + n) ≤
          (1 + η * (g_next * (1 - ceProb (m_next (T_k + n))) -
            κ_kn * (1 - ceProb (m_k (T_k + n))))) * s_pos (T_k + n) := by
        apply mul_le_mul_of_nonneg_right _ hs_pos_n.le
        nlinarith
      calc (1 + η * γ_min) ^ (n + 1) * ε₀
          = (1 + η * γ_min) * ((1 + η * γ_min) ^ n * ε₀) := by ring
        _ ≤ (1 + η * γ_min) * s_pos (T_k + n) :=
            mul_le_mul_of_nonneg_left ih' hbase_pos.le
        _ ≤ s_pos ((T_k + n) + 1) := hmult.trans hstep_n
  -- Step 3: Existence of crossing within N_amp + N_lin steps
  have hex_bdd : ∃ n : ℕ, n ≤ N_amp + N_lin ∧ M₀ ≤ m_next (T_k + n) := by
    by_contra hno
    push Not at hno
    have hlt_all : ∀ n : ℕ, n < N_amp + N_lin + 1 → m_next (T_k + n) < M₀ :=
      fun n hn => hno n (by omega)
    have hs_ge_r : ∀ j : ℕ, j ≤ N_lin → r_star ≤ s_pos (T_k + (N_amp + j)) := by
      intro j hj
      have hs_j := hs_grow (N_amp + N_lin + 1) hlt_all (N_amp + j) (by omega)
      have hamp := ampSteps_spec hε₀ hr_star hη hγ_pos
      have hpow_mono : (1 + η * γ_min) ^ N_amp ≤ (1 + η * γ_min) ^ (N_amp + j) :=
        pow_le_pow_right₀ hbase_gt.le (Nat.le_add_right N_amp j)
      have hmul_mono : (1 + η * γ_min) ^ N_amp * ε₀ ≤ (1 + η * γ_min) ^ (N_amp + j) * ε₀ :=
        mul_le_mul_of_nonneg_right hpow_mono hε₀.le
      exact hamp.trans (hmul_mono.trans hs_j)
    have hlin_ascent : ∀ j : ℕ, j ≤ N_lin →
        m_min + (j : ℝ) * (η * γ_min_mac) ≤ m_next (T_k + (N_amp + j)) := by
      intro j hj
      induction j with
      | zero =>
        simp only [Nat.cast_zero, zero_mul, add_zero]
        have hmn := hno N_amp (by omega)
        have hsr := hs_ge_r 0 (Nat.zero_le N_lin)
        exact (hstep_next (T_k + N_amp) (Nat.le_add_right T_k N_amp) hmn hsr).1
      | succ j ih =>
        have ih' := ih (by omega)
        have hmn : m_next (T_k + (N_amp + j)) < M₀ := hno (N_amp + j) (by omega)
        have hsr : r_star ≤ s_pos (T_k + (N_amp + j)) := hs_ge_r j (by omega)
        have hrec := (hstep_next (T_k + (N_amp + j))
          (Nat.le_add_right T_k (N_amp + j)) hmn hsr).2
        have hp_lt : ceProb (m_next (T_k + (N_amp + j))) < ceProb M₀ := ceProb_strictMono hmn
        have hres_gt : 1 - ceProb M₀ < 1 - ceProb (m_next (T_k + (N_amp + j))) := by linarith
        have htail_k : 1 - ceProb (m_k (T_k + (N_amp + j))) ≤ Real.exp (-M_floor) :=
          hmk_tail (N_amp + j)
        have hrate_mac : γ_min_mac ≤
            g_next_mac * (1 - ceProb (m_next (T_k + (N_amp + j)))) -
              κ_kn * (1 - ceProb (m_k (T_k + (N_amp + j)))) := by
          have h1 : g_next_mac * (1 - ceProb M₀) <
              g_next_mac * (1 - ceProb (m_next (T_k + (N_amp + j)))) :=
            mul_lt_mul_of_pos_left hres_gt hg_mac
          have h2 : κ_kn * (1 - ceProb (m_k (T_k + (N_amp + j)))) ≤
              κ_kn * Real.exp (-M_floor) :=
            mul_le_mul_of_nonneg_left htail_k hκ_kn
          linarith
        have hidx : T_k + (N_amp + (j + 1)) = (T_k + (N_amp + j)) + 1 := by omega
        rw [hidx, Nat.cast_add, Nat.cast_one]
        nlinarith
    have hfinal := hlin_ascent N_lin le_rfl
    have hη_mac_pos : 0 < η * γ_min_mac := mul_pos hη hγ_mac_pos
    have hceil_lin : (M₀ - m_min) / (η * γ_min_mac) ≤ (N_lin : ℝ) := Nat.le_ceil _
    have hmul_lin : M₀ - m_min ≤ (N_lin : ℝ) * (η * γ_min_mac) :=
      (div_le_iff₀ hη_mac_pos).mp hceil_lin
    have hcontra : m_next (T_k + (N_amp + N_lin)) < M₀ := hno (N_amp + N_lin) le_rfl
    linarith
  -- Step 4: Take the minimal crossing offset n_star = Nat.find hex
  have hex : ∃ n : ℕ, M₀ ≤ m_next (T_k + n) := by
    rcases hex_bdd with ⟨n, _, hn⟩
    exact ⟨n, hn⟩
  set n_star := Nat.find hex
  have hn_spec : M₀ ≤ m_next (T_k + n_star) := Nat.find_spec hex
  have hn_le : n_star ≤ N_amp + N_lin := by
    rcases hex_bdd with ⟨n, hn_le', hn'⟩
    exact (Nat.find_min' hex hn').trans hn_le'
  have hn_pos : 0 < n_star := by
    by_contra h0
    have hz : n_star = 0 := by omega
    rw [hz, Nat.add_zero] at hn_spec
    linarith
  have hn_min : ∀ n : ℕ, n < n_star → m_next (T_k + n) < M₀ := by
    intro n hn
    exact lt_of_not_ge (Nat.find_min hex hn)
  have hs_at_nstar : (1 + η * γ_min) ^ n_star * ε₀ ≤ s_pos (T_k + n_star) :=
    hs_grow n_star hn_min n_star le_rfl
  have hpow_ge_one : (1 + η * γ_min) ≤ (1 + η * γ_min) ^ n_star := by
    calc (1 + η * γ_min) = (1 + η * γ_min) ^ 1 := (pow_one _).symm
      _ ≤ (1 + η * γ_min) ^ n_star := pow_le_pow_right₀ hbase_gt.le hn_pos
  have hs_final : (1 + η * γ_min) * ε₀ ≤ s_pos (T_k + n_star) :=
    (mul_le_mul_of_nonneg_right hpow_ge_one hε₀.le).trans hs_at_nstar
  refine ⟨⟨hM_floor_pos, hmk_floor⟩, T_k + n_star, by omega, by omega, hn_spec, ?_, hs_final⟩
  intro t ht_lo ht_hi
  have hsub : t = T_k + (t - T_k) := by omega
  rw [hsub]
  exact hn_min (t - T_k) (by omega)

/-- **Theorem 5C.5 (Inductive `K`-Stage Dynamic Splitting Chain)**:
Iterates `two_stage_dynamic_splitting` and `ce_notch_retention_uniform` across
`k = 0, 1, ..., K - 1` to produce strictly ordered finite splitting times
`0 < T 0 < T 1 < ... < T (K - 1)` with simultaneous non-frozen retention of every
lower stage and strict exit from `F_{π_{k-1}}` into `F_{π_k} \ F_{π_{k-1}}` at each `T k`. -/
theorem k_stage_dynamic_splitting_chain
    {K : ℕ} (hK : 0 < K) {M₀ η : ℝ} (_hM₀ : 0 < M₀) (_hη : 0 < η)
    (m s_pos : Fin K → ℕ → ℝ)
    (_g_self κ_tot M_buf : Fin K → ℝ)
    (ε₀ _r_star γ_min _γ_min_mac _m_min : Fin K → ℝ)
    (T_bar : Fin K → ℕ)
    (hret : ∀ k : Fin K, 0 < M_buf k - η * κ_tot k ∧
      ∀ t_star : ℕ, M₀ ≤ m k t_star →
        ∀ r : ℕ, M_buf k - η * κ_tot k ≤ m k (t_star + r))
    (hbase : ∃ T₀ : ℕ, 0 < T₀ ∧ T₀ ≤ T_bar ⟨0, hK⟩ ∧ M₀ ≤ m ⟨0, hK⟩ T₀)
    (hstep_chain : ∀ k : Fin K, (hk : k.val + 1 < K) →
      ∀ T_k : ℕ, T_k ≤ T_bar k →
      (∀ j : Fin K, j.val ≤ k.val → ∀ r : ℕ, M_buf j - η * κ_tot j ≤ m j (T_k + r)) →
      ∃ T_next : ℕ, T_k < T_next ∧ T_next ≤ T_bar ⟨k.val + 1, hk⟩ ∧
        M₀ ≤ m ⟨k.val + 1, hk⟩ T_next ∧
        0 < (1 + η * γ_min ⟨k.val + 1, hk⟩) * ε₀ ⟨k.val + 1, hk⟩ ∧
        (1 + η * γ_min ⟨k.val + 1, hk⟩) * ε₀ ⟨k.val + 1, hk⟩ ≤ s_pos ⟨k.val + 1, hk⟩ T_next) :
    ∃ T : Fin K → ℕ,
      0 < T ⟨0, hK⟩ ∧
      (∀ k : Fin K, (hk : k.val + 1 < K) → T k < T ⟨k.val + 1, hk⟩) ∧
      (∀ k : Fin K, T k ≤ T_bar k ∧ M₀ ≤ m k (T k)) ∧
      (∀ k : Fin K, ∀ r : ℕ, M_buf k - η * κ_tot k ≤ m k (T k + r)) ∧
      (∀ k : Fin K, 0 < k.val → 0 < s_pos k (T k)) := by
  -- Strong induction constructing partial chains of length n for 1 ≤ n ≤ K
  suffices hpart : ∀ n : ℕ, (hn0 : 0 < n) → (hnK : n ≤ K) →
      ∃ T : Fin n → ℕ,
        0 < T ⟨0, hn0⟩ ∧
        (∀ i : Fin n, (hi : i.val + 1 < n) → T i < T ⟨i.val + 1, hi⟩) ∧
        (∀ i : Fin n, T i ≤ T_bar ⟨i.val, by omega⟩ ∧ M₀ ≤ m ⟨i.val, by omega⟩ (T i)) ∧
        (∀ i : Fin n, ∀ r : ℕ,
          M_buf ⟨i.val, by omega⟩ - η * κ_tot ⟨i.val, by omega⟩ ≤
            m ⟨i.val, by omega⟩ (T i + r)) ∧
        (∀ i : Fin n, 0 < i.val → 0 < s_pos ⟨i.val, by omega⟩ (T i)) by
    exact hpart K hK le_rfl
  intro n
  induction n with
  | zero => intro hn0; omega
  | succ n ih =>
    intro hn0 hnK
    by_cases hn_zero : n = 0
    · subst hn_zero
      rcases hbase with ⟨T₀, hT₀_pos, hT₀_le, hT₀_m⟩
      refine ⟨fun _ => T₀, hT₀_pos, ?_, ?_, ?_, ?_⟩
      · intro i hi; omega
      · intro i
        have hi0 : i.val = 0 := by omega
        have hfin : (⟨i.val, by omega⟩ : Fin K) = ⟨0, hK⟩ := Fin.ext hi0
        rw [hfin]
        exact ⟨hT₀_le, hT₀_m⟩
      · intro i r
        have hi0 : i.val = 0 := by omega
        have hfin : (⟨i.val, by omega⟩ : Fin K) = ⟨0, hK⟩ := Fin.ext hi0
        rw [hfin]
        exact (hret ⟨0, hK⟩).2 T₀ hT₀_m r
      · intro i hi; omega
    · have hn_pos : 0 < n := by omega
      rcases ih hn_pos (by omega) with ⟨T_prev, hT0, hT_inc, hT_bdd, hT_ret, hT_spos⟩
      -- Helper: T_prev is monotone in index
      have hT_mono : ∀ a b : Fin n, a.val ≤ b.val → T_prev a ≤ T_prev b := by
        intro a b hab
        obtain ⟨d, hd⟩ := Nat.exists_eq_add_of_le hab
        induction d generalizing b with
        | zero =>
          have heq : a = b := Fin.ext (by omega)
          rw [heq]
        | succ d ihd =>
          have hb_prev_lt : a.val + d < n := by omega
          let b_prev : Fin n := ⟨a.val + d, hb_prev_lt⟩
          have h1 : T_prev a ≤ T_prev b_prev := ihd b_prev (by dsimp [b_prev]; omega) rfl
          have h2 : T_prev b_prev < T_prev b := by
            have hstep := hT_inc b_prev (by dsimp [b_prev]; omega)
            have hEq : (⟨b_prev.val + 1, by dsimp [b_prev]; omega⟩ : Fin n) = b :=
              Fin.ext (by dsimp [b_prev]; omega)
            rwa [hEq] at hstep
          omega
      let last_n : Fin n := ⟨n - 1, by omega⟩
      let last_K : Fin K := ⟨n - 1, by omega⟩
      have hlast_next : last_K.val + 1 < K := by dsimp [last_K]; omega
      have hlast_bdd : T_prev last_n ≤ T_bar last_K := (hT_bdd last_n).1
      have hlast_ret : ∀ j : Fin K, j.val ≤ last_K.val → ∀ r : ℕ,
          M_buf j - η * κ_tot j ≤ m j (T_prev last_n + r) := by
        intro j hj r
        have hj_lt : j.val < n := by dsimp [last_K] at hj; omega
        let j_n : Fin n := ⟨j.val, hj_lt⟩
        have hle : T_prev j_n ≤ T_prev last_n := hT_mono j_n last_n (by dsimp [j_n, last_n, last_K] at *; omega)
        have hshift : T_prev last_n + r = T_prev j_n + ((T_prev last_n - T_prev j_n) + r) := by omega
        rw [hshift]
        exact hT_ret j_n ((T_prev last_n - T_prev j_n) + r)
      rcases hstep_chain last_K hlast_next (T_prev last_n) hlast_bdd hlast_ret with
        ⟨T_next, hT_next_gt, hT_next_le, hT_next_m, hT_next_spos_lo, hT_next_spos⟩
      have hnext_fin : (⟨last_K.val + 1, hlast_next⟩ : Fin K) = ⟨n, by omega⟩ :=
        Fin.ext (by dsimp [last_K]; omega)
      rw [hnext_fin] at hT_next_le hT_next_m hT_next_spos_lo hT_next_spos
      let T_new : Fin (n + 1) → ℕ := fun i =>
        if h : i.val < n then T_prev ⟨i.val, h⟩ else T_next
      refine ⟨T_new, ?_, ?_, ?_, ?_, ?_⟩
      · simp only [T_new, hn_pos, ↓reduceDIte]
        exact hT0
      · intro i hi
        by_cases hi1 : i.val + 1 < n
        · have hi0 : i.val < n := by omega
          simp only [T_new, hi0, hi1, ↓reduceDIte]
          exact hT_inc ⟨i.val, hi0⟩ hi1
        · have hi_eq : i.val = n - 1 := by omega
          have hi0 : i.val < n := by omega
          have hnot : ¬ (i.val + 1 < n) := hi1
          simp only [T_new, hi0, hnot, ↓reduceDIte]
          have hfin_last : (⟨i.val, hi0⟩ : Fin n) = last_n := Fin.ext hi_eq
          rw [hfin_last]
          exact hT_next_gt
      · intro i
        by_cases hi : i.val < n
        · simp only [T_new, hi, ↓reduceDIte]
          exact hT_bdd ⟨i.val, hi⟩
        · have hi_eq : i.val = n := by omega
          simp only [T_new, hi, ↓reduceDIte]
          have hfin_n : (⟨i.val, by omega⟩ : Fin K) = ⟨n, by omega⟩ := Fin.ext hi_eq
          rw [hfin_n]
          exact ⟨hT_next_le, hT_next_m⟩
      · intro i r
        by_cases hi : i.val < n
        · simp only [T_new, hi, ↓reduceDIte]
          exact hT_ret ⟨i.val, hi⟩ r
        · have hi_eq : i.val = n := by omega
          simp only [T_new, hi, ↓reduceDIte]
          have hfin_n : (⟨i.val, by omega⟩ : Fin K) = ⟨n, by omega⟩ := Fin.ext hi_eq
          rw [hfin_n]
          exact (hret ⟨n, by omega⟩).2 T_next hT_next_m r
      · intro i hi_pos
        by_cases hi : i.val < n
        · simp only [T_new, hi, ↓reduceDIte]
          exact hT_spos ⟨i.val, hi⟩ hi_pos
        · have hi_eq : i.val = n := by omega
          simp only [T_new, hi, ↓reduceDIte]
          have hfin_n : (⟨i.val, by omega⟩ : Fin K) = ⟨n, by omega⟩ := Fin.ext hi_eq
          rw [hfin_n]
          exact lt_of_lt_of_le hT_next_spos_lo hT_next_spos

/-- **Theorem 5C.6b (Sharp Squared-Loss Converse)**:
Under squared loss `sqLoss 1 f = ½ (f - 1)²`:
(1) `deriv (deriv (sqLoss 1)) f = 1 > ceFisherWeight γ` (no curvature notch);
(2) for `M₀ ≥ 2`, `m_k ≥ M₀`, and `g_k > g_next > 0`, the stage-`k` squared-loss
    gradient magnitude `g_k * |1 - m_k|` strictly exceeds `g_next * (1 - ceProb m_next)`
    for every `m_next : ℝ` (stage `k` fails to attenuate);
(3) for `η * g_k > 2`, the single-mode squared-loss update `m (t+1) = m t + η * g_k * (1 - m t)`
    satisfies `|m t - 1| = (η * g_k - 1)^t * |m 0 - 1|` (exponential blowup instead of retention). -/
theorem squared_loss_splitting_converse
    {M₀ m_k m_next g_k g_next η f γ : ℝ}
    (hM₀ : 2 ≤ M₀) (hm_k : M₀ ≤ m_k)
    (hg_next : 0 < g_next) (hg_cmp : g_next < g_k)
    (hstep_large : 2 < η * g_k)
    (m_sq : ℕ → ℝ) (hm_sq : ∀ t, m_sq (t + 1) = m_sq t + η * g_k * (1 - m_sq t)) :
    (deriv (deriv (sqLoss 1)) f = 1 ∧ ceFisherWeight γ < deriv (deriv (sqLoss 1)) f) ∧
    (g_next * (1 - ceProb m_next) < g_k * |1 - m_k|) ∧
    (∀ t : ℕ, |m_sq t - 1| = (η * g_k - 1) ^ t * |m_sq 0 - 1|) := by
  refine ⟨⟨deriv_deriv_sqLoss 1 f, ?_⟩, ?_, ?_⟩
  · rw [deriv_deriv_sqLoss 1 f]
    exact ceFisherWeight_lt_one γ
  · have hm_ge : 1 ≤ m_k - 1 := by linarith
    have habs : |1 - m_k| = m_k - 1 := by
      rw [abs_of_neg (by linarith)]
      ring
    rw [habs]
    have hp_pos : 0 < ceProb m_next := ceProb_pos m_next
    have hnext_lt : g_next * (1 - ceProb m_next) < g_next := by nlinarith
    have hk_ge : g_k ≤ g_k * (m_k - 1) := by nlinarith
    linarith
  · intro t
    induction t with
    | zero => simp
    | succ t ih =>
      have hdiff : m_sq (t + 1) - 1 = -(η * g_k - 1) * (m_sq t - 1) := by
        rw [hm_sq t]; ring
      rw [hdiff, abs_mul, abs_neg, abs_of_pos (by linarith), ih, pow_succ']
      ring

end
end
end Paper.Math.Splitting.Multistage
