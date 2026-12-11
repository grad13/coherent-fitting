module

public import Paper.Math.Ratchet.StochasticMarginHitting
import Mathlib.Tactic

/-!
# Paper.Math.Ratchet.BarrierRetention — Barrier Retention Lemma (Lemma C.5)

Provides `retentionWindowEvent`, `am_gm_excursion_exponent`, `fixed_window_excursion_azuma_tail`,
and `barrier_retention_lemma` (last-crossing excursion union bound `≤ (T^2 / 2) * exp(...)`) for
post-saturation retention over arbitrary finite-step product measures `prodProb P T`.
-/

namespace Paper.CoherentFitting

open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

section
open Classical

private def splitAppendEquiv (Ω : Type*) (A B : ℕ) :
    (Fin A → Ω) × (Fin B → Ω) ≃ (Fin (A + B) → Ω) where
  toFun x i := if h : i.val < A then x.1 ⟨i.val, h⟩ else x.2 ⟨i.val - A, by omega⟩
  invFun ω := (fun i => ω ⟨i.val, by omega⟩, fun j => ω ⟨A + j.val, by omega⟩)
  left_inv := by
    rintro ⟨ω₁, ω₂⟩; ext i
    · simp only [Fin.isLt, ↓reduceDIte, Fin.eta]
    · have h : ¬ A + i.val < A := by omega
      simp only [h, ↓reduceDIte, Nat.add_sub_cancel_left, Fin.eta]
  right_inv ω := by
    funext i; by_cases h : i.val < A
    · simp only [h, ↓reduceDIte, Fin.eta]
    · simp only [h, ↓reduceDIte]; congr 1; ext; dsimp; omega

private lemma prodProb_splitAppendEquiv {Ω : Type*} (p : Ω → ℝ) (A B : ℕ)
    (ω₁ : Fin A → Ω) (ω₂ : Fin B → Ω) :
    prodProb p (A + B) (splitAppendEquiv Ω A B (ω₁, ω₂)) = prodProb p A ω₁ * prodProb p B ω₂ := by
  induction B with
  | zero =>
    have h0 : splitAppendEquiv Ω A 0 (ω₁, ω₂) = ω₁ := by
      funext i; dsimp [splitAppendEquiv]; simp
    exact (congrArg (prodProb p A) h0).trans (by simp [prodProb])
  | succ B ih =>
    have hsnoc : splitAppendEquiv Ω A (B + 1) (ω₁, ω₂) =
        snocSeq (splitAppendEquiv Ω A B (ω₁, fun j => ω₂ j.castSucc)) (ω₂ (Fin.last B)) := by
      funext k; by_cases hk : k.val < A + B
      · rw [show k = (⟨k.val, hk⟩ : Fin (A + B)).castSucc from Fin.ext rfl, snocSeq_castSucc]
        dsimp [splitAppendEquiv]
      · rw [show k = Fin.last (A + B) from Fin.ext (by dsimp [Fin.last]; omega), snocSeq_last]
        dsimp [splitAppendEquiv, Fin.last]
        simp only [show ¬ A + B < A by omega, ↓reduceDIte, Nat.add_sub_cancel_left]
    have hstep := congrArg (prodProb p (A + (B + 1))) hsnoc
    rw [hstep]
    change prodProb p ((A + B) + 1)
        (snocSeq (splitAppendEquiv Ω A B (ω₁, fun j => ω₂ j.castSucc)) (ω₂ (Fin.last B))) = _
    rw [prodProb_snocSeq, ih (fun j => ω₂ j.castSucc)]
    have hB : prodProb p (B + 1) ω₂ =
        prodProb p B (fun j => ω₂ j.castSucc) * p (ω₂ (Fin.last B)) := by
      unfold prodProb; exact Fin.prod_univ_castSucc (fun k => p (ω₂ k))
    rw [hB, mul_assoc]

private def castSeqEquiv (Ω : Type*) {N M : ℕ} (h : N = M) : (Fin N → Ω) ≃ (Fin M → Ω) where
  toFun ω i := ω ⟨i.val, by omega⟩
  invFun ω i := ω ⟨i.val, by omega⟩
  left_inv _ := by funext i; rfl
  right_inv _ := by funext i; rfl

private lemma prodProb_castSeqEquiv {Ω : Type*} (p : Ω → ℝ) {N M : ℕ} (h : N = M) (ω : Fin N → Ω) :
    prodProb p M (castSeqEquiv Ω h ω) = prodProb p N ω := by subst h; rfl

private lemma prefixStochTraj_eq_of_eq {S Ω : Type*} (step : ℕ → S → Ω → S) (s₀ : S) {N : ℕ}
    (ω : Fin N → Ω) {a b : ℕ} (hab : a = b) (ha : a ≤ N) (hb : b ≤ N) :
    prefixStochTraj step s₀ ω a ha = prefixStochTraj step s₀ ω b hb := by subst hab; rfl

private lemma prefixStochTraj_castSeqEquiv {S Ω : Type*} (step : ℕ → S → Ω → S) (s₀ : S)
    {N M : ℕ} (h : N = M) (ω : Fin N → Ω) (k : ℕ) (hkM : k ≤ M) (hkN : k ≤ N) :
    prefixStochTraj step s₀ (castSeqEquiv Ω h ω) k hkM = prefixStochTraj step s₀ ω k hkN := by
  subst h; rfl

private lemma prefixStochTraj_splitAppend_left {S Ω : Type*} (step : ℕ → S → Ω → S) (θ₀ : S)
    (A B : ℕ) (ω₁ : Fin A → Ω) (ω₂ : Fin B → Ω) :
    ∀ (t : ℕ) (ht : t ≤ A),
      prefixStochTraj step θ₀ (splitAppendEquiv Ω A B (ω₁, ω₂)) t (le_trans ht (by omega)) =
        prefixStochTraj step θ₀ ω₁ t ht := by
  intro t; induction t with
  | zero => intro _; rfl
  | succ t ih =>
    intro ht1; dsimp [prefixStochTraj]; rw [ih (Nat.le_of_succ_le ht1)]
    dsimp [splitAppendEquiv]; simp only [Nat.lt_of_succ_le ht1, ↓reduceDIte]

private lemma prefixStochTraj_splitAppend_right {S Ω : Type*} (step : ℕ → S → Ω → S) (θ₀ : S)
    (A B : ℕ) (ω₁ : Fin A → Ω) (ω₂ : Fin B → Ω) :
    ∀ (r : ℕ) (hr : r ≤ B),
      prefixStochTraj step θ₀ (splitAppendEquiv Ω A B (ω₁, ω₂)) (A + r) (by omega) =
        prefixStochTraj (fun j => step (A + j))
          (prefixStochTraj step θ₀ ω₁ A le_rfl) ω₂ r hr := by
  intro r; induction r with
  | zero => intro _; exact prefixStochTraj_splitAppend_left step θ₀ A B ω₁ ω₂ A le_rfl
  | succ r ih =>
    intro hr1
    have hprev : prefixStochTraj step θ₀ (splitAppendEquiv Ω A B (ω₁, ω₂)) (A + r)
        (Nat.le_of_succ_le (by omega : A + (r + 1) ≤ A + B)) =
        prefixStochTraj (fun j => step (A + j)) (prefixStochTraj step θ₀ ω₁ A le_rfl) ω₂ r
          (Nat.le_of_succ_le hr1) := ih (Nat.le_of_succ_le hr1)
    dsimp [prefixStochTraj]
    have hbatch : splitAppendEquiv Ω A B (ω₁, ω₂)
        ⟨A + r, Nat.lt_of_succ_le (by omega : A + (r + 1) ≤ A + B)⟩ =
        ω₂ ⟨r, Nat.lt_of_succ_le hr1⟩ := by
      dsimp [splitAppendEquiv]; simp only [show ¬ A + r < A by omega, ↓reduceDIte, Nat.add_sub_cancel_left]
    rw [hprev, hbatch]

private lemma sum_ite_mem_univ {α : Type*} [Fintype α] [DecidableEq α] (S : Finset α) (f : α → ℝ) :
    (∑ x : α, if x ∈ S then f x else 0) = ∑ x ∈ S, f x := by
  have hflt : Finset.univ.filter (fun x => x ∈ S) = S := by
    ext x; exact Finset.mem_filter.trans (and_iff_right (Finset.mem_univ x))
  rw [← Finset.sum_filter, hflt]

private lemma sum_biUnion_le_of_nonneg {α ι : Type*} [Fintype α] [DecidableEq α] [DecidableEq ι]
    (s : Finset ι) (f : ι → Finset α) (g : α → ℝ) (hg : ∀ x, 0 ≤ g x) :
    ∑ x ∈ s.biUnion f, g x ≤ ∑ i ∈ s, ∑ x ∈ f i, g x := by
  calc ∑ x ∈ s.biUnion f, g x
      ≤ ∑ x ∈ s.biUnion f, ∑ i ∈ s, (if x ∈ f i then g x else 0) :=
        Finset.sum_le_sum fun x hx => by
          obtain ⟨i, hi, hxi⟩ := Finset.mem_biUnion.mp hx
          exact le_trans (by simp [hxi]) (Finset.single_le_sum
            (fun j _ => by split_ifs <;> [exact hg x; exact le_rfl]) hi)
    _ ≤ ∑ x : α, ∑ i ∈ s, (if x ∈ f i then g x else 0) :=
        Finset.sum_le_univ_sum_of_nonneg fun x =>
          Finset.sum_nonneg fun i _ => by split_ifs <;> [exact hg x; exact le_rfl]
    _ = ∑ i ∈ s, ∑ x : α, (if x ∈ f i then g x else 0) := Finset.sum_comm
    _ = ∑ i ∈ s, ∑ x ∈ f i, g x :=
        Finset.sum_congr rfl fun i _ => sum_ite_mem_univ (f i) g

/-- Last-crossing excursion event on window `[t₁, t₂]` inside `InCorridor`. -/
def retentionWindowEvent
    {S Ω : Type*} [Fintype Ω] [DecidableEq Ω]
    (step : ℕ → S → Ω → S) (θ₀ : S) (m : S → ℝ) (InCorridor : S → Prop)
    (T : ℕ) (M_buf : ℝ) (t₁ t₂ : ℕ) : Finset (Fin T → Ω) :=
  Finset.univ.filter (fun ω : Fin T → Ω =>
    (∀ (t : ℕ) (ht : t ≤ T), InCorridor (prefixStochTraj step θ₀ ω t ht)) ∧
    (∃ (ht₁ : t₁ ≤ T), M_buf ≤ m (prefixStochTraj step θ₀ ω t₁ ht₁)) ∧
    (∀ (j : ℕ) (hj : j ≤ T), t₁ < j → j < t₂ → m (prefixStochTraj step θ₀ ω j hj) < M_buf) ∧
    (∃ (ht₂ : t₂ ≤ T), m (prefixStochTraj step θ₀ ω t₂ ht₂) ≤ M_buf / 2))

/-- **AM–GM Excursion Exponent Lower Bound (`am_gm_excursion_exponent`)**:
Eliminates excursion length `L ≥ 1` via `(M_buf / 4 + L * η * μ_ret)^2 ≥ L * η * μ_ret * M_buf`. -/
lemma am_gm_excursion_exponent
    {M_buf μ_ret η G_m : ℝ} {L : ℕ}
    (_hM : 0 < M_buf) (_hμ : 0 < μ_ret) (hη : 0 < η) (hG : 0 < G_m) (hL : 1 ≤ L) :
    μ_ret * M_buf / (2 * η * G_m ^ 2) ≤
      (M_buf / 4 + (L : ℝ) * (η * μ_ret)) ^ 2 / (2 * (L : ℝ) * (η * G_m) ^ 2) := by
  have hL_pos : (0 : ℝ) < (L : ℝ) := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hL)
  have hden1 : 0 < 2 * η * G_m ^ 2 := by positivity
  have hden2 : 0 < 2 * (L : ℝ) * (η * G_m) ^ 2 := by positivity
  rw [div_le_div_iff₀ hden1 hden2]
  have hsq : (L : ℝ) * η * μ_ret * M_buf ≤ (M_buf / 4 + (L : ℝ) * (η * μ_ret)) ^ 2 := by
    linarith [sq_nonneg (M_buf / 4 - (L : ℝ) * (η * μ_ret))]
  linarith [mul_le_mul_of_nonneg_right hsq hden1.le,
    show μ_ret * M_buf * (2 * (L : ℝ) * (η * G_m) ^ 2) =
      (L : ℝ) * η * μ_ret * M_buf * (2 * η * G_m ^ 2) by ring]

/-- **Fixed-Window Excursion Azuma–Hoeffding Tail (`fixed_window_excursion_azuma_tail`)**:
For any fixed `t₁ < t₂ ≤ T`, the product-measure probability of `retentionWindowEvent ... t₁ t₂`
is at most `exp (- (μ_ret * M_buf / (2 * η * G_m ^ 2)))`, uniformly in `t₁, t₂, T`. -/
theorem fixed_window_excursion_azuma_tail
    {S Ω : Type*} [Fintype Ω] [DecidableEq Ω]
    (P : Ω → ℝ) (hP_nn : ∀ u : Ω, 0 ≤ P u) (hP_sum : ∑ u : Ω, P u = 1)
    (step : ℕ → S → Ω → S) (θ₀ : S) (m : S → ℝ) (InCorridor : S → Prop)
    {T : ℕ} {M_buf μ_ret η G_m : ℝ}
    (hM : 0 < M_buf) (hμ : 0 < μ_ret) (hη : 0 < η) (hG : 0 < G_m)
    (hstep_quarter : η * G_m ≤ M_buf / 4)
    (hstep_bd : ∀ (k : ℕ) (θ : S) (u : Ω), k < T → InCorridor θ → |m (step k θ u) - m θ| ≤ η * G_m)
    (hdrift : ∀ (k : ℕ) (θ : S), k < T → InCorridor θ → m θ < M_buf →
      η * μ_ret ≤ ∑ u : Ω, P u * (m (step k θ u) - m θ))
    (t₁ t₂ : ℕ) (ht₁₂ : t₁ < t₂) (ht₂ : t₂ ≤ T) :
    ∑ ω ∈ retentionWindowEvent step θ₀ m InCorridor T M_buf t₁ t₂, prodProb P T ω ≤
      Real.exp (-(μ_ret * M_buf / (2 * η * G_m ^ 2))) := by
  let W := retentionWindowEvent step θ₀ m InCorridor T M_buf t₁ t₂
  by_cases ht₁_next : t₂ ≤ t₁ + 1
  · have ht₂_eq : t₂ = t₁ + 1 := by omega
    have hW_empty : W = ∅ := by
      rw [Finset.eq_empty_iff_forall_notMem]; intro ω hω
      rcases (Finset.mem_filter.mp hω).2 with ⟨hcorr, ⟨ht₁_le, hm₁⟩, _, ⟨ht₂_le, hm₂⟩⟩
      rw [prefixStochTraj_eq_of_eq step θ₀ ω ht₂_eq ht₂_le (by omega)] at hm₂
      have hm₂' : m (step t₁ (prefixStochTraj step θ₀ ω t₁ ht₁_le) (ω ⟨t₁, by omega⟩)) ≤ M_buf / 2 := hm₂
      have hbd := hstep_bd t₁ (prefixStochTraj step θ₀ ω t₁ ht₁_le) (ω ⟨t₁, by omega⟩) (by omega) (hcorr t₁ ht₁_le)
      linarith [(abs_le.mp hbd).1]
    change ∑ ω ∈ W, prodProb P T ω ≤ _
    rw [hW_empty, Finset.sum_empty]; exact (Real.exp_pos _).le
  · set T_pre := t₁ + 1; set L := t₂ - (t₁ + 1); set T_post := T - t₂
    have hL : 1 ≤ L := by omega
    have hT : (T_pre + L) + T_post = T := by omega
    have hT_pre_L : T_pre + L = t₂ := by omega
    let e₁ := splitAppendEquiv Ω T_pre L; let e₂ := splitAppendEquiv Ω (T_pre + L) T_post
    let e₃ := castSeqEquiv Ω hT; let step_mid : ℕ → S → Ω → S := fun j => step (T_pre + j)
    let failMid : (Fin T_pre → Ω) → Finset (Fin L → Ω) := fun ω_pre =>
      let θ_pre := prefixStochTraj step θ₀ ω_pre T_pre le_rfl
      Finset.univ.filter (fun ω_mid : Fin L → Ω =>
        InCorridor (prefixStochTraj step θ₀ ω_pre t₁ (by omega)) ∧
        M_buf ≤ m (prefixStochTraj step θ₀ ω_pre t₁ (by omega)) ∧
        (∀ (r : ℕ) (hr : r < L), InCorridor (prefixStochTraj step_mid θ_pre ω_mid r hr.le) ∧
          m (prefixStochTraj step_mid θ_pre ω_mid r hr.le) < M_buf) ∧
        m (prefixStochTraj step_mid θ_pre ω_mid L le_rfl) ≤ M_buf / 2)
    have hper_pre : ∀ ω_pre : Fin T_pre → Ω,
        ∑ ω_mid ∈ failMid ω_pre, prodProb P L ω_mid ≤ Real.exp (-(μ_ret * M_buf / (2 * η * G_m ^ 2))) := by
      intro ω_pre; set θ_pre := prefixStochTraj step θ₀ ω_pre T_pre le_rfl
      let Y : Fin L → (Fin L → Ω) → ℝ := fun r ω_mid =>
        let θ_r := prefixStochTraj step_mid θ_pre ω_mid r.val r.isLt.le
        if InCorridor θ_r ∧ m θ_r < M_buf then m (step_mid r.val θ_r (ω_mid r)) - m θ_r else η * μ_ret
      have hadapt : ∀ (r : Fin L) (ω₁ ω₂ : Fin L → Ω),
          (∀ j : Fin L, j.val ≤ r.val → ω₁ j = ω₂ j) → Y r ω₁ = Y r ω₂ := fun r ω₁ ω₂ hEq => by
        have hpref := prefixStochTraj_congr step_mid θ_pre r.val r.isLt.le fun j hj => hEq j (Nat.le_of_lt hj)
        dsimp [Y]; rw [hpref, hEq r le_rfl]
      have hcond : ∀ (r : Fin L) (ω_loc : Fin L → Ω),
          ∃ a b : ℝ, b - a ≤ 2 * (η * G_m) ∧
            (∀ u : Ω, a ≤ Y r (Function.update ω_loc r u) ∧ Y r (Function.update ω_loc r u) ≤ b) ∧
            η * μ_ret ≤ ∑ u : Ω, P u * Y r (Function.update ω_loc r u) := by
        intro r ω_loc; set θ_r := prefixStochTraj step_mid θ_pre ω_loc r.val r.isLt.le
        have hupd : ∀ u : Ω, prefixStochTraj step_mid θ_pre (Function.update ω_loc r u) r.val r.isLt.le = θ_r :=
          fun u => prefixStochTraj_congr step_mid θ_pre r.val r.isLt.le fun j hj =>
            Function.update_of_ne (fun h => Nat.ne_of_lt hj (congrArg Fin.val h)) u ω_loc
        by_cases hact : InCorridor θ_r ∧ m θ_r < M_buf
        · have heval : ∀ u : Ω, Y r (Function.update ω_loc r u) = m (step_mid r.val θ_r u) - m θ_r :=
            fun u => by dsimp [Y]; rw [hupd u, Function.update_self]; split_ifs; rfl
          refine ⟨-(η * G_m), η * G_m, by linarith, fun u => ?_, ?_⟩
          · rw [heval u, ← abs_le]; exact hstep_bd (T_pre + r.val) θ_r u (by omega) hact.1
          · simp_rw [heval]; exact hdrift (T_pre + r.val) θ_r (by omega) hact.1 hact.2
        · have heval : ∀ u : Ω, Y r (Function.update ω_loc r u) = η * μ_ret :=
            fun u => by dsimp [Y]; rw [hupd u]; split_ifs; rfl
          refine ⟨η * μ_ret, η * μ_ret, by simp only [sub_self]; positivity,
            fun u => by rw [heval u]; exact ⟨le_rfl, le_rfl⟩, ?_⟩
          simp_rw [heval, ← Finset.sum_mul, hP_sum, one_mul]; exact le_rfl
      have hfail_dev : ∀ ω_mid ∈ failMid ω_pre,
          ∑ r : Fin L, Y r ω_mid ≤ (L : ℝ) * (η * μ_ret) - (M_buf / 4 + (L : ℝ) * (η * μ_ret)) := by
        intro ω_mid hω_mid
        rcases (Finset.mem_filter.mp hω_mid).2 with ⟨hcorr_t₁, hm_t₁, hmid_act, hm_end⟩
        have htele : ∀ (n : ℕ) (hn : n ≤ L),
            (∑ r : Fin n, Y ⟨r.val, lt_of_lt_of_le r.isLt hn⟩ ω_mid) =
              m (prefixStochTraj step_mid θ_pre ω_mid n hn) - m θ_pre := by
          intro n; induction n with
          | zero => intro _; simp [prefixStochTraj]
          | succ n ihn =>
            intro hn1; rw [Fin.sum_univ_castSucc]
            change (∑ r : Fin n, Y ⟨r.val, lt_of_lt_of_le r.isLt (Nat.le_of_succ_le hn1)⟩ ω_mid) +
              Y ⟨n, hn1⟩ ω_mid = _
            rw [ihn (Nat.le_of_succ_le hn1)]
            have hY : Y ⟨n, hn1⟩ ω_mid = m (prefixStochTraj step_mid θ_pre ω_mid (n + 1) hn1) -
                m (prefixStochTraj step_mid θ_pre ω_mid n (Nat.le_of_succ_le hn1)) := by
              dsimp [Y]; split_ifs with h
              · rfl
              · exact absurd (hmid_act n hn1) h
            rw [hY]; ring
        have hsum_eq : ∑ r : Fin L, Y r ω_mid = m (prefixStochTraj step_mid θ_pre ω_mid L le_rfl) - m θ_pre :=
          htele L le_rfl
        have hm_step : |m θ_pre - m (prefixStochTraj step θ₀ ω_pre t₁ (by omega))| ≤ η * G_m :=
          hstep_bd t₁ (prefixStochTraj step θ₀ ω_pre t₁ (by omega)) (ω_pre ⟨t₁, by omega⟩) (by omega) hcorr_t₁
        linarith [(abs_le.mp hm_step).1]
      exact (adapted_azuma_hoeffding_lower_tail P hP_nn hP_sum hL Y (mul_pos hη hG) (by positivity)
        hadapt hcond (failMid ω_pre) hfail_dev).trans
        (Real.exp_le_exp.mpr (neg_le_neg (am_gm_excursion_exponent hM hμ hη hG hL)))
    have hmem_imp : ∀ (ω_pre : Fin T_pre → Ω) (ω_mid : Fin L → Ω) (ω_post : Fin T_post → Ω),
        e₃ (e₂ (e₁ (ω_pre, ω_mid), ω_post)) ∈ W → ω_mid ∈ failMid ω_pre := by
      intro ω_pre ω_mid ω_post hmem
      rcases (Finset.mem_filter.mp hmem).2 with ⟨hcorr, ⟨_, hm₁⟩, hmid, ⟨ht₂_le, hm₂⟩⟩
      have hpre_eq : ∀ (k : ℕ) (hk : k ≤ T_pre),
          prefixStochTraj step θ₀ (e₃ (e₂ (e₁ (ω_pre, ω_mid), ω_post))) k (le_trans hk (by omega)) =
            prefixStochTraj step θ₀ ω_pre k hk := fun k hk => by
        rw [prefixStochTraj_castSeqEquiv step θ₀ hT _ k _ (le_trans hk (by omega)),
          prefixStochTraj_splitAppend_left step θ₀ (T_pre + L) T_post _ _ k (le_trans hk (by omega)),
          prefixStochTraj_splitAppend_left step θ₀ T_pre L ω_pre ω_mid k hk]
      have hmid_eq : ∀ (r : ℕ) (hr : r ≤ L),
          prefixStochTraj step θ₀ (e₃ (e₂ (e₁ (ω_pre, ω_mid), ω_post))) (T_pre + r) (by omega) =
            prefixStochTraj step_mid (prefixStochTraj step θ₀ ω_pre T_pre le_rfl) ω_mid r hr := fun r hr => by
        rw [prefixStochTraj_castSeqEquiv step θ₀ hT _ (T_pre + r) _ (by omega),
          prefixStochTraj_splitAppend_left step θ₀ (T_pre + L) T_post _ _ (T_pre + r) (by omega),
          prefixStochTraj_splitAppend_right step θ₀ T_pre L ω_pre ω_mid r hr]
      refine Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_, ?_, ?_, ?_⟩
      · simpa [hpre_eq t₁ (by omega)] using hcorr t₁ (by omega)
      · simpa [hpre_eq t₁ (by omega)] using hm₁
      · intro r hr; exact ⟨by simpa [hmid_eq r hr.le] using hcorr (T_pre + r) (by omega),
          by simpa [hmid_eq r hr.le] using hmid (T_pre + r) (by omega) (by omega) (by omega)⟩
      · rw [prefixStochTraj_eq_of_eq step θ₀ _ hT_pre_L.symm ht₂_le (by omega), hmid_eq L le_rfl] at hm₂; exact hm₂
    rw [← sum_ite_mem_univ W (prodProb P T), ← Equiv.sum_comp e₃, ← Equiv.sum_comp e₂,
      Fintype.sum_prod_type]
    simp_rw [← Equiv.sum_comp e₁, Fintype.sum_prod_type]
    calc ∑ ω_pre : Fin T_pre → Ω, ∑ ω_mid : Fin L → Ω, ∑ ω_post : Fin T_post → Ω,
          (if e₃ (e₂ (e₁ (ω_pre, ω_mid), ω_post)) ∈ W then
            prodProb P T (e₃ (e₂ (e₁ (ω_pre, ω_mid), ω_post))) else 0)
        ≤ ∑ ω_pre : Fin T_pre → Ω, ∑ ω_mid : Fin L → Ω, ∑ ω_post : Fin T_post → Ω,
            (if ω_mid ∈ failMid ω_pre then
              prodProb P T_pre ω_pre * prodProb P L ω_mid * prodProb P T_post ω_post else 0) :=
          Finset.sum_le_sum fun ω_pre _ => Finset.sum_le_sum fun ω_mid _ =>
            Finset.sum_le_sum fun ω_post _ => by
              by_cases hw : e₃ (e₂ (e₁ (ω_pre, ω_mid), ω_post)) ∈ W
              · simp only [hw, hmem_imp ω_pre ω_mid ω_post hw, ↓reduceIte]
                dsimp [e₃, e₂, e₁]
                rw [prodProb_castSeqEquiv, prodProb_splitAppendEquiv, prodProb_splitAppendEquiv]
              · simp only [hw, ↓reduceIte]; split_ifs
                · exact mul_nonneg (mul_nonneg (prodProb_nonneg hP_nn T_pre ω_pre)
                    (prodProb_nonneg hP_nn L ω_mid)) (prodProb_nonneg hP_nn T_post ω_post)
                · exact le_rfl
      _ = ∑ ω_pre : Fin T_pre → Ω, prodProb P T_pre ω_pre * ∑ ω_mid ∈ failMid ω_pre, prodProb P L ω_mid := by
          refine Finset.sum_congr rfl fun ω_pre _ => ?_
          have hmid_eq : ∀ ω_mid : Fin L → Ω, (∑ ω_post : Fin T_post → Ω,
              if ω_mid ∈ failMid ω_pre then prodProb P T_pre ω_pre * prodProb P L ω_mid * prodProb P T_post ω_post else 0) =
              if ω_mid ∈ failMid ω_pre then prodProb P T_pre ω_pre * prodProb P L ω_mid else 0 := fun ω_mid => by
            by_cases hm : ω_mid ∈ failMid ω_pre
            · simp only [hm, ↓reduceIte, ← Finset.mul_sum, prodProb_sum_eq_one hP_sum T_post, mul_one]
            · simp only [hm, ↓reduceIte, Finset.sum_const_zero]
          simp_rw [hmid_eq, sum_ite_mem_univ (failMid ω_pre), ← Finset.mul_sum]
      _ ≤ ∑ ω_pre : Fin T_pre → Ω, prodProb P T_pre ω_pre * Real.exp (-(μ_ret * M_buf / (2 * η * G_m ^ 2))) :=
          Finset.sum_le_sum fun ω_pre _ => mul_le_mul_of_nonneg_left (hper_pre ω_pre) (prodProb_nonneg hP_nn T_pre ω_pre)
      _ = Real.exp (-(μ_ret * M_buf / (2 * η * G_m ^ 2))) := by
          rw [← Finset.sum_mul, prodProb_sum_eq_one hP_sum T_pre, one_mul]

/-- **Barrier Retention Lemma (`barrier_retention_lemma`, Lemma C.5)**:
Any corridor trajectory dropping from `γ₀ ≥ M_buf` to `≤ M_buf / 2` enters a last-crossing
window `(t₁, t₂)` with `t₁ + 1 < t₂ ≤ T` (since a single `η * G_m ≤ M_buf / 4` step cannot drop
from `M_buf` to `M_buf / 2`). Union-bounding `fixed_window_excursion_azuma_tail` over the
`T * (T - 1) / 2 ≤ T^2 / 2` ordered pairs yields the `((T : ℝ)^2 / 2) * exp(...)` bound. -/
theorem barrier_retention_lemma
    {S Ω : Type*} [Fintype Ω] [DecidableEq Ω]
    (P : Ω → ℝ) (hP_nn : ∀ u : Ω, 0 ≤ P u) (hP_sum : ∑ u : Ω, P u = 1)
    (step : ℕ → S → Ω → S) (θ₀ : S) (m : S → ℝ) (InCorridor : S → Prop)
    {T : ℕ} {γ₀ M_buf μ_ret η G_m : ℝ}
    (hM : 0 < M_buf) (hM_le_γ₀ : M_buf ≤ γ₀)
    (hμ : 0 < μ_ret) (hη : 0 < η) (hG : 0 < G_m)
    (hstep_quarter : η * G_m ≤ M_buf / 4)
    (hstep_bd : ∀ (k : ℕ) (θ : S) (u : Ω), k < T → InCorridor θ → |m (step k θ u) - m θ| ≤ η * G_m)
    (hdrift : ∀ (k : ℕ) (θ : S), k < T → InCorridor θ → m θ < M_buf →
      η * μ_ret ≤ ∑ u : Ω, P u * (m (step k θ u) - m θ)) :
    let excursionFailEvent : Finset (Fin T → Ω) :=
      Finset.univ.filter (fun ω : Fin T → Ω =>
        (∀ (t : ℕ) (ht : t ≤ T), InCorridor (prefixStochTraj step θ₀ ω t ht)) ∧
        ∃ (k : ℕ) (hk : k ≤ T), γ₀ ≤ m (prefixStochTraj step θ₀ ω k hk) ∧
          ∃ (t₂ : ℕ) (ht₂ : t₂ ≤ T), k ≤ t₂ ∧ m (prefixStochTraj step θ₀ ω t₂ ht₂) ≤ M_buf / 2)
    ∑ ω ∈ excursionFailEvent, prodProb P T ω ≤
      ((T : ℝ) ^ 2 / 2) * Real.exp (-(μ_ret * M_buf / (2 * η * G_m ^ 2))) := by
  intro excursionFailEvent
  let pairs : Finset (Fin T × Fin T) := Finset.univ.filter (fun p : Fin T × Fin T => p.1.val < p.2.val)
  have hsub : excursionFailEvent ⊆
      pairs.biUnion (fun p => retentionWindowEvent step θ₀ m InCorridor T M_buf p.1.val (p.2.val + 1)) := by
    intro ω hω
    rcases (Finset.mem_filter.mp hω).2 with ⟨hcorr, k, hk, hγ, t₂, ht₂, hk_le_t₂, hm_t₂⟩
    have hk_lt_t₂ : k < t₂ := by
      by_contra hnot; rw [prefixStochTraj_eq_of_eq step θ₀ ω (by omega : k = t₂) hk ht₂] at hγ; linarith
    have hex_d : ∃ d : ℕ, d ≤ t₂ ∧ k ≤ t₂ - d ∧
        ∃ hle : t₂ - d ≤ T, M_buf ≤ m (prefixStochTraj step θ₀ ω (t₂ - d) hle) :=
      ⟨t₂ - k, Nat.sub_le t₂ k, by omega, by omega, by
        rw [prefixStochTraj_eq_of_eq step θ₀ ω (show t₂ - (t₂ - k) = k by omega) (by omega) hk]
        exact hM_le_γ₀.trans hγ⟩
    let d_min := Nat.find hex_d
    rcases Nat.find_spec hex_d with ⟨hd_le, hk_le_t₁, ht₁_le, hm_t₁⟩
    set t₁ := t₂ - d_min
    have hd_pos : 1 ≤ d_min := by
      by_contra hd0
      rw [prefixStochTraj_eq_of_eq step θ₀ ω (by dsimp [t₁]; omega : t₁ = t₂) ht₁_le ht₂] at hm_t₁; linarith
    have ht₁_next_lt : t₁ + 1 < t₂ := by
      by_contra hle
      have ht_next_eq : t₂ = t₁ + 1 := by omega
      have hhm₂ := hm_t₂
      rw [prefixStochTraj_eq_of_eq step θ₀ ω ht_next_eq ht₂ (by omega)] at hhm₂
      have hm₂' : m (step t₁ (prefixStochTraj step θ₀ ω t₁ ht₁_le) (ω ⟨t₁, by omega⟩)) ≤ M_buf / 2 := hhm₂
      have hbd := hstep_bd t₁ (prefixStochTraj step θ₀ ω t₁ ht₁_le) (ω ⟨t₁, by omega⟩) (by omega) (hcorr t₁ ht₁_le)
      linarith [(abs_le.mp hbd).1]
    have hwin : ω ∈ retentionWindowEvent step θ₀ m InCorridor T M_buf t₁ t₂ := by
      refine Finset.mem_filter.mpr ⟨Finset.mem_univ _, hcorr, ⟨ht₁_le, hm_t₁⟩, ?_, ⟨ht₂, hm_t₂⟩⟩
      intro j hj ht₁_lt_j hj_lt_t₂; by_contra hnot
      exact Nat.find_min hex_d (by omega : t₂ - j < d_min) ⟨Nat.sub_le t₂ j, by omega, by omega, by
        rw [prefixStochTraj_eq_of_eq step θ₀ ω (show t₂ - (t₂ - j) = j by omega) (by omega) hj]
        exact not_lt.mp hnot⟩
    let p : Fin T × Fin T := (⟨t₁, by omega⟩, ⟨t₂ - 1, by omega⟩)
    refine Finset.mem_biUnion.mpr ⟨p, Finset.mem_filter.mpr ⟨Finset.mem_univ _, by dsimp [p]; omega⟩, ?_⟩
    rw [show p.1.val = t₁ by rfl, show p.2.val + 1 = t₂ by dsimp [p]; omega]; exact hwin
  have hcard_le : (pairs.card : ℝ) ≤ (T : ℝ) ^ 2 / 2 := by
    let pairs' : Finset (Fin T × Fin T) := Finset.univ.filter (fun p : Fin T × Fin T => p.2.val < p.1.val)
    have hdisj : Disjoint pairs pairs' := Finset.disjoint_filter.mpr fun p _ h1 h2 => by omega
    have hcard_eq : pairs'.card = pairs.card := by
      refine Finset.card_bij (fun p _ => (p.2, p.1)) (fun p hp => ?_) (fun a _ b _ h => ?_) (fun q hq => ?_)
      · simp only [pairs, pairs', Finset.mem_filter, Finset.mem_univ, true_and] at hp ⊢; exact hp
      · cases a; cases b; cases h; rfl
      · exact ⟨(q.2, q.1), by simp only [pairs, pairs', Finset.mem_filter, Finset.mem_univ, true_and] at hq ⊢; exact hq, rfl⟩
    have hunion : pairs.card + pairs'.card ≤ T * T := by
      rw [← Finset.card_union_of_disjoint hdisj]
      exact (Finset.card_le_univ _).trans_eq (by rw [Fintype.card_prod, Fintype.card_fin])
    have hreal : (2 : ℝ) * (pairs.card : ℝ) ≤ (T : ℝ) ^ 2 := by
      simpa [Nat.cast_mul, sq] using (Nat.cast_le.mpr (by omega : 2 * pairs.card ≤ T * T) :
        ((2 * pairs.card : ℕ) : ℝ) ≤ ((T * T : ℕ) : ℝ))
    linarith
  calc ∑ ω ∈ excursionFailEvent, prodProb P T ω
      ≤ ∑ ω ∈ pairs.biUnion (fun p => retentionWindowEvent step θ₀ m InCorridor T M_buf p.1.val (p.2.val + 1)),
          prodProb P T ω := Finset.sum_le_sum_of_subset_of_nonneg hsub fun ω _ _ => prodProb_nonneg hP_nn T ω
    _ ≤ ∑ p ∈ pairs, ∑ ω ∈ retentionWindowEvent step θ₀ m InCorridor T M_buf p.1.val (p.2.val + 1), prodProb P T ω :=
        sum_biUnion_le_of_nonneg pairs _ (prodProb P T) (prodProb_nonneg hP_nn T)
    _ ≤ ∑ _p ∈ pairs, Real.exp (-(μ_ret * M_buf / (2 * η * G_m ^ 2))) :=
        Finset.sum_le_sum fun p hp => fixed_window_excursion_azuma_tail P hP_nn hP_sum step θ₀ m
          InCorridor hM hμ hη hG hstep_quarter hstep_bd hdrift p.1.val (p.2.val + 1)
          (by have := (Finset.mem_filter.mp hp).2; omega) (by omega)
    _ = (pairs.card : ℝ) * Real.exp (-(μ_ret * M_buf / (2 * η * G_m ^ 2))) := by rw [Finset.sum_const, nsmul_eq_mul]
    _ ≤ ((T : ℝ) ^ 2 / 2) * Real.exp (-(μ_ret * M_buf / (2 * η * G_m ^ 2))) :=
        mul_le_mul_of_nonneg_right hcard_le (Real.exp_pos _).le

end
end
end
end Paper.CoherentFitting
