module

public import Paper.Math.Ratchet.BarrierRetention
public import Paper.Math.Ratchet.MinibatchMGF
import Mathlib.Tactic

/-! # Paper.Math.Ratchet.MinibatchBarrierRetention — Minibatch-Compressed Barrier Retention -/

namespace Paper.CoherentFitting
open Paper.Vanilla
open scoped BigOperators
@[expose] public section
noncomputable section
set_option autoImplicit false
section
open Classical

private def splitAppendEquiv (Ω : Type*) (A B : ℕ) : (Fin A → Ω) × (Fin B → Ω) ≃ (Fin (A + B) → Ω) where
  toFun x i := if h : i.val < A then x.1 ⟨i.val, h⟩ else x.2 ⟨i.val - A, by omega⟩
  invFun ω := (fun i => ω ⟨i.val, by omega⟩, fun j => ω ⟨A + j.val, by omega⟩)
  left_inv := by rintro ⟨ω₁, ω₂⟩; ext i <;> [simp only [Fin.isLt, ↓reduceDIte, Fin.eta];
    simp only [show ¬ A + i.val < A by omega, ↓reduceDIte, Nat.add_sub_cancel_left, Fin.eta]]
  right_inv ω := by
    funext i; by_cases h : i.val < A
    · simp only [h, ↓reduceDIte, Fin.eta]
    · simp only [h, ↓reduceDIte]; congr 1; ext; dsimp; omega

private def castSeqEquiv (Ω : Type*) {N M : ℕ} (h : N = M) : (Fin N → Ω) ≃ (Fin M → Ω) where
  toFun ω i := ω ⟨i.val, by omega⟩
  invFun ω i := ω ⟨i.val, by omega⟩
  left_inv _ := by funext i; rfl
  right_inv _ := by funext i; rfl

private lemma prefixStochTraj_eq_of_eq {S Ω : Type*} (step : ℕ → S → Ω → S) (s₀ : S) {N : ℕ} (ω : Fin N → Ω)
    {a b : ℕ} (hab : a = b) (ha : a ≤ N) (hb : b ≤ N) : prefixStochTraj step s₀ ω a ha = prefixStochTraj step s₀ ω b hb := by subst hab; rfl

private lemma prefixStochTraj_castSeqEquiv {S Ω : Type*} (step : ℕ → S → Ω → S) (s₀ : S) {N M : ℕ} (h : N = M)
    (ω : Fin N → Ω) (k : ℕ) (hkM : k ≤ M) (hkN : k ≤ N) :
    prefixStochTraj step s₀ (castSeqEquiv Ω h ω) k hkM = prefixStochTraj step s₀ ω k hkN := by subst h; rfl

private lemma prefixStochTraj_splitAppend_left {S Ω : Type*} (step : ℕ → S → Ω → S) (θ₀ : S) (A B : ℕ)
    (ω₁ : Fin A → Ω) (ω₂ : Fin B → Ω) : ∀ (t : ℕ) (ht : t ≤ A),
      prefixStochTraj step θ₀ (splitAppendEquiv Ω A B (ω₁, ω₂)) t (le_trans ht (by omega)) = prefixStochTraj step θ₀ ω₁ t ht
  | 0, _ => rfl
  | t + 1, ht1 => by
    dsimp [prefixStochTraj]; rw [prefixStochTraj_splitAppend_left step θ₀ A B ω₁ ω₂ t (Nat.le_of_succ_le ht1)]
    dsimp [splitAppendEquiv]; simp only [Nat.lt_of_succ_le ht1, ↓reduceDIte]

private lemma prefixStochTraj_splitAppend_right {S Ω : Type*} (step : ℕ → S → Ω → S) (θ₀ : S) (A B : ℕ)
    (ω₁ : Fin A → Ω) (ω₂ : Fin B → Ω) : ∀ (r : ℕ) (hr : r ≤ B),
      prefixStochTraj step θ₀ (splitAppendEquiv Ω A B (ω₁, ω₂)) (A + r) (by omega) =
        prefixStochTraj (fun j => step (A + j)) (prefixStochTraj step θ₀ ω₁ A le_rfl) ω₂ r hr
  | 0, _ => prefixStochTraj_splitAppend_left step θ₀ A B ω₁ ω₂ A le_rfl
  | r + 1, hr1 => by
    have hprev := prefixStochTraj_splitAppend_right step θ₀ A B ω₁ ω₂ r (Nat.le_of_succ_le hr1)
    dsimp [prefixStochTraj]
    have hbatch : splitAppendEquiv Ω A B (ω₁, ω₂) ⟨A + r, Nat.lt_of_succ_le (by omega : A + (r + 1) ≤ A + B)⟩ =
        ω₂ ⟨r, Nat.lt_of_succ_le hr1⟩ := by
      dsimp [splitAppendEquiv]; simp only [show ¬ A + r < A by omega, ↓reduceDIte, Nat.add_sub_cancel_left]
    rw [hprev, hbatch]

private lemma sum_ite_mem_univ {α : Type*} [Fintype α] [DecidableEq α] (S : Finset α) (f : α → ℝ) :
    (∑ x : α, if x ∈ S then f x else 0) = ∑ x ∈ S, f x := by
  rw [← Finset.sum_filter]; congr 1; ext x; exact Finset.mem_filter.trans (and_iff_right (Finset.mem_univ x))

private lemma sum_biUnion_le_of_nonneg {α ι : Type*} [Fintype α] [DecidableEq α] [DecidableEq ι]
    (s : Finset ι) (f : ι → Finset α) (g : α → ℝ) (hg : ∀ x, 0 ≤ g x) :
    ∑ x ∈ s.biUnion f, g x ≤ ∑ i ∈ s, ∑ x ∈ f i, g x :=
  calc ∑ x ∈ s.biUnion f, g x
      ≤ ∑ x : α, ∑ i ∈ s, (if x ∈ f i then g x else 0) :=
        (Finset.sum_le_sum fun x hx => by
          obtain ⟨i, hi, hxi⟩ := Finset.mem_biUnion.mp hx
          exact le_trans (by simp [hxi]) (Finset.single_le_sum (fun j _ => by split_ifs <;> [exact hg x; exact le_rfl]) hi)).trans
          (Finset.sum_le_univ_sum_of_nonneg fun x => Finset.sum_nonneg fun i _ => by split_ifs <;> [exact hg x; exact le_rfl])
    _ = ∑ i ∈ s, ∑ x ∈ f i, g x := by rw [Finset.sum_comm]; exact Finset.sum_congr rfl fun i _ => sum_ite_mem_univ (f i) g

/-- **Minibatch Barrier Retention Lemma (`minibatch_barrier_retention_lemma`)**:
`m_b`-compressed version of `barrier_retention_lemma` (Lemma C.5) on `Ω := Fin m_b → Fin n`
with `P := Paper.Ch5.finitePoolBatchProb n m_b`, yielding `((T : ℝ)^2 / 2) * exp(-(m_b * μ_ret * M_buf / (2 * η * G_ret^2)))`. -/
theorem minibatch_barrier_retention_lemma
    {S : Type*} {n m_b T : ℕ} (hn : 0 < n) (hm : 1 ≤ m_b)
    (step : ℕ → S → (Fin m_b → Fin n) → S) (θ₀ : S) (m : S → ℝ) (InCorridor : S → Prop)
    {γ₀ M_buf μ_ret η G_ret G_step : ℝ} (hM : 0 < M_buf) (hM_le_γ₀ : M_buf ≤ γ₀) (hμ : 0 < μ_ret) (hη : 0 < η) (hG_ret : 0 < G_ret)
    (hstep_quarter : η * G_step ≤ M_buf / 4)
    (hcross_lb : ∀ (k : ℕ) (θ : S) (B : Fin m_b → Fin n),
      k < T → InCorridor θ → M_buf ≤ m θ → m (step k θ B) < M_buf →
      M_buf - η * G_step ≤ m (step k θ B))
    (haffine_lb : ∀ (k : ℕ) (θ : S), k < T → InCorridor θ → m θ < M_buf →
      ∃ (X : Fin n → ℝ) (c_curv : ℝ), (∀ u : Fin n, |X u| ≤ η * G_ret) ∧
        (∀ B : Fin m_b → Fin n, (m_b : ℝ)⁻¹ * ∑ r : Fin m_b, X (B r) - c_curv ≤ m (step k θ B) - m θ) ∧
        η * μ_ret ≤ ((n : ℝ)⁻¹ * ∑ u : Fin n, X u) - c_curv) :
    let Ω := Fin m_b → Fin n; let P : Ω → ℝ := Paper.Ch5.finitePoolBatchProb n m_b
    let excursionFailEvent : Finset (Fin T → Ω) := Finset.univ.filter (fun ω : Fin T → Ω =>
      (∀ (t : ℕ) (ht : t ≤ T), InCorridor (prefixStochTraj step θ₀ ω t ht)) ∧
      ∃ (k : ℕ) (hk : k ≤ T), γ₀ ≤ m (prefixStochTraj step θ₀ ω k hk) ∧
        ∃ (t₂ : ℕ) (ht₂ : t₂ ≤ T), k ≤ t₂ ∧ m (prefixStochTraj step θ₀ ω t₂ ht₂) ≤ M_buf / 2)
    ∑ ω ∈ excursionFailEvent, prodProb P T ω ≤ ((T : ℝ) ^ 2 / 2) * Real.exp (-((m_b : ℝ) * μ_ret * M_buf / (2 * η * G_ret ^ 2))) := by
  intro Ω P excursionFailEvent
  have hP_nn : ∀ B : Ω, 0 ≤ P B := fun _ => inv_nonneg.mpr (pow_pos (Nat.cast_pos.mpr hn) m_b).le
  have hP_sum : ∑ B : Ω, P B = 1 := by
    have hnm : (0 : ℝ) < (n : ℝ) ^ m_b := pow_pos (Nat.cast_pos.mpr hn) m_b
    dsimp [P, Paper.Ch5.finitePoolBatchProb]; rw [Finset.sum_const, Finset.card_univ, Fintype.card_pi,
      Finset.prod_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]; simp [Nat.cast_pow, mul_inv_cancel₀ hnm.ne']
  have hwin_tail : ∀ (t₁ t₂ : ℕ), t₁ < t₂ → t₂ ≤ T →
      ∑ ω ∈ retentionWindowEvent step θ₀ m InCorridor T M_buf t₁ t₂, prodProb P T ω ≤
        Real.exp (-((m_b : ℝ) * μ_ret * M_buf / (2 * η * G_ret ^ 2))) := by
    intro t₁ t₂ ht₁₂ ht₂; let W := retentionWindowEvent step θ₀ m InCorridor T M_buf t₁ t₂
    by_cases ht₁_next : t₂ ≤ t₁ + 1
    · have ht₂_eq : t₂ = t₁ + 1 := by omega
      have hW_empty : W = ∅ := by
        rw [Finset.eq_empty_iff_forall_notMem]; intro ω hω
        rcases (Finset.mem_filter.mp hω).2 with ⟨hcorr, ⟨ht₁_le, hm₁⟩, _, ⟨ht₂_le, hm₂⟩⟩
        rw [prefixStochTraj_eq_of_eq step θ₀ ω ht₂_eq ht₂_le (by omega)] at hm₂
        have hm₂' : m (step t₁ (prefixStochTraj step θ₀ ω t₁ ht₁_le) (ω ⟨t₁, by omega⟩)) ≤ M_buf / 2 := hm₂
        linarith [hcross_lb t₁ (prefixStochTraj step θ₀ ω t₁ ht₁_le) (ω ⟨t₁, by omega⟩) (by omega) (hcorr t₁ ht₁_le) hm₁ (by linarith)]
      change ∑ ω ∈ W, prodProb P T ω ≤ _; rw [hW_empty, Finset.sum_empty]; exact (Real.exp_pos _).le
    · set T_pre := t₁ + 1; set L := t₂ - (t₁ + 1); set T_post := T - t₂
      have hL : 1 ≤ L := by omega
      have hT : (T_pre + L) + T_post = T := by omega
      have hT_pre_L : T_pre + L = t₂ := by omega
      let e₁ := splitAppendEquiv Ω T_pre L; let e₂ := splitAppendEquiv Ω (T_pre + L) T_post
      let e₃ := castSeqEquiv Ω hT; let step_mid : ℕ → S → Ω → S := fun j => step (T_pre + j)
      let failMid : (Fin T_pre → Ω) → Finset (Fin L → Ω) := fun ω_pre =>
        let θ_pre := prefixStochTraj step θ₀ ω_pre T_pre le_rfl
        Finset.univ.filter (fun ω_mid : Fin L → Ω =>
          InCorridor (prefixStochTraj step θ₀ ω_pre t₁ (by omega)) ∧ M_buf ≤ m (prefixStochTraj step θ₀ ω_pre t₁ (by omega)) ∧
          (∀ (r : ℕ) (hr : r < L), InCorridor (prefixStochTraj step_mid θ_pre ω_mid r hr.le) ∧
            m (prefixStochTraj step_mid θ_pre ω_mid r hr.le) < M_buf) ∧
          m (prefixStochTraj step_mid θ_pre ω_mid L le_rfl) ≤ M_buf / 2)
      have hper_pre : ∀ ω_pre : Fin T_pre → Ω, ∑ ω_mid ∈ failMid ω_pre, prodProb P L ω_mid ≤
          Real.exp (-((m_b : ℝ) * μ_ret * M_buf / (2 * η * G_ret ^ 2))) := fun ω_pre => by
        set θ_pre := prefixStochTraj step θ₀ ω_pre T_pre le_rfl
        let Y : Fin L → (Fin L → Ω) → ℝ := fun r ω_mid =>
          let θ_r := prefixStochTraj step_mid θ_pre ω_mid r.val r.isLt.le
          if InCorridor θ_r ∧ m θ_r < M_buf then m (step_mid r.val θ_r (ω_mid r)) - m θ_r else η * μ_ret
        have hadapt : ∀ (r : Fin L) (ω₁ ω₂ : Fin L → Ω), (∀ j : Fin L, j.val ≤ r.val → ω₁ j = ω₂ j) → Y r ω₁ = Y r ω₂ :=
          fun r ω₁ ω₂ hEq => by dsimp [Y]; rw [prefixStochTraj_congr step_mid θ_pre r.val r.isLt.le fun j hj => hEq j (Nat.le_of_lt hj), hEq r le_rfl]
        have hcond : ∀ (r : Fin L) (ω_loc : Fin L → Ω), ∃ (X : Fin n → ℝ) (c_curv : ℝ),
            (∀ u : Fin n, |X u| ≤ η * G_ret) ∧ η * μ_ret ≤ (n : ℝ)⁻¹ * ∑ u : Fin n, X u - c_curv ∧
            (∀ B : Ω, (m_b : ℝ)⁻¹ * ∑ s : Fin m_b, X (B s) - c_curv ≤ Y r (Function.update ω_loc r B)) := fun r ω_loc => by
          set θ_r := prefixStochTraj step_mid θ_pre ω_loc r.val r.isLt.le
          have hupd : ∀ B : Ω, prefixStochTraj step_mid θ_pre (Function.update ω_loc r B) r.val r.isLt.le = θ_r := fun B =>
            prefixStochTraj_congr step_mid θ_pre r.val r.isLt.le fun j hj => Function.update_of_ne (fun h => Nat.ne_of_lt hj (congrArg Fin.val h)) B ω_loc
          by_cases hact : InCorridor θ_r ∧ m θ_r < M_buf
          · obtain ⟨X, c_curv, hX, hlb, hdrift⟩ := haffine_lb (T_pre + r.val) θ_r (by omega) hact.1 hact.2
            exact ⟨X, c_curv, hX, hdrift, fun B => by dsimp [Y]; simp only [hupd B, Function.update_self, hact]; exact hlb B⟩
          · exact ⟨fun _ => 0, -(η * μ_ret), fun _ => by simp [(mul_pos hη hG_ret).le], by simp,
              fun B => by dsimp [Y]; simp only [hupd B, hact, ↓reduceIte]; simp⟩
        have hfail_dev : ∀ ω_mid ∈ failMid ω_pre, ∑ r : Fin L, Y r ω_mid ≤ (L : ℝ) * (η * μ_ret) - (M_buf / 4 + (L : ℝ) * (η * μ_ret)) := by
          intro ω_mid hω_mid; rcases (Finset.mem_filter.mp hω_mid).2 with ⟨hcorr_t₁, hm_t₁, hmid_act, hm_end⟩
          have htele : ∀ (s : ℕ) (hs : s ≤ L), (∑ r : Fin s, Y ⟨r.val, lt_of_lt_of_le r.isLt hs⟩ ω_mid) =
              m (prefixStochTraj step_mid θ_pre ω_mid s hs) - m θ_pre := fun s => by
            induction s with | zero => intro _; simp [prefixStochTraj] | succ s ihs =>
              intro hs1; rw [Fin.sum_univ_castSucc]
              change (∑ r : Fin s, Y ⟨r.val, lt_of_lt_of_le r.isLt (Nat.le_of_succ_le hs1)⟩ ω_mid) + Y ⟨s, hs1⟩ ω_mid = _
              rw [ihs (Nat.le_of_succ_le hs1)]
              have hY : Y ⟨s, hs1⟩ ω_mid = m (prefixStochTraj step_mid θ_pre ω_mid (s + 1) hs1) -
                  m (prefixStochTraj step_mid θ_pre ω_mid s (Nat.le_of_succ_le hs1)) := by dsimp [Y]; split_ifs with h <;> [rfl; exact absurd (hmid_act s hs1) h]
              rw [hY]; ring
          have hsum_eq : ∑ r : Fin L, Y r ω_mid = m (prefixStochTraj step_mid θ_pre ω_mid L le_rfl) - m θ_pre := htele L le_rfl
          have hθ_pre_lt : m θ_pre < M_buf := (hmid_act 0 hL).2
          have hm_step : M_buf - η * G_step ≤ m θ_pre :=
            hcross_lb t₁ (prefixStochTraj step θ₀ ω_pre t₁ (by omega)) (ω_pre ⟨t₁, by omega⟩) (by omega) hcorr_t₁ hm_t₁ hθ_pre_lt
          linarith
        have hexp : (m_b : ℝ) * μ_ret * M_buf / (2 * η * G_ret ^ 2) ≤ (m_b : ℝ) * (M_buf / 4 + (L : ℝ) * (η * μ_ret)) ^ 2 / (2 * (L : ℝ) * (η * G_ret) ^ 2) := by
          have h0 := mul_le_mul_of_nonneg_left (am_gm_excursion_exponent hM hμ hη hG_ret hL) (Nat.cast_nonneg m_b)
          linarith [show (m_b : ℝ) * μ_ret * M_buf / (2 * η * G_ret ^ 2) = (m_b : ℝ) * (μ_ret * M_buf / (2 * η * G_ret ^ 2)) by ring,
            show (m_b : ℝ) * ((M_buf / 4 + (L : ℝ) * (η * μ_ret)) ^ 2 / (2 * (L : ℝ) * (η * G_ret) ^ 2)) = (m_b : ℝ) * (M_buf / 4 + (L : ℝ) * (η * μ_ret)) ^ 2 / (2 * (L : ℝ) * (η * G_ret) ^ 2) by ring]
        exact (adapted_minibatch_azuma_hoeffding_lower_tail hn hm hL Y (mul_pos hη hG_ret)
          (by positivity : 0 ≤ M_buf / 4 + (L : ℝ) * (η * μ_ret)) hadapt hcond (failMid ω_pre) hfail_dev).trans (Real.exp_le_exp.mpr (neg_le_neg hexp))
      have hmem_imp : ∀ ω_pre ω_mid ω_post, e₃ (e₂ (e₁ (ω_pre, ω_mid), ω_post)) ∈ W → ω_mid ∈ failMid ω_pre := by
        intro ω_pre ω_mid ω_post hmem; rcases (Finset.mem_filter.mp hmem).2 with ⟨hcorr, ⟨_, hm₁⟩, hmid, ⟨ht₂_le, hm₂⟩⟩
        have hpre_eq : ∀ k (hk : k ≤ T_pre), prefixStochTraj step θ₀ (e₃ (e₂ (e₁ (ω_pre, ω_mid), ω_post))) k (le_trans hk (by omega)) =
            prefixStochTraj step θ₀ ω_pre k hk := fun k hk => by rw [prefixStochTraj_castSeqEquiv step θ₀ hT _ k _ (le_trans hk (by omega)),
              prefixStochTraj_splitAppend_left step θ₀ (T_pre + L) T_post _ _ k (le_trans hk (by omega)), prefixStochTraj_splitAppend_left step θ₀ T_pre L ω_pre ω_mid k hk]
        have hmid_eq : ∀ r (hr : r ≤ L), prefixStochTraj step θ₀ (e₃ (e₂ (e₁ (ω_pre, ω_mid), ω_post))) (T_pre + r) (by omega) =
            prefixStochTraj step_mid (prefixStochTraj step θ₀ ω_pre T_pre le_rfl) ω_mid r hr := fun r hr => by rw [prefixStochTraj_castSeqEquiv step θ₀ hT _ (T_pre + r) _ (by omega),
              prefixStochTraj_splitAppend_left step θ₀ (T_pre + L) T_post _ _ (T_pre + r) (by omega), prefixStochTraj_splitAppend_right step θ₀ T_pre L ω_pre ω_mid r hr]
        refine Finset.mem_filter.mpr ⟨Finset.mem_univ _, by simpa [hpre_eq t₁ (by omega)] using hcorr t₁ (by omega),
          by simpa [hpre_eq t₁ (by omega)] using hm₁, fun r hr => ⟨by simpa [hmid_eq r hr.le] using hcorr (T_pre + r) (by omega),
            by simpa [hmid_eq r hr.le] using hmid (T_pre + r) (by omega) (by omega) (by omega)⟩, ?_⟩
        rw [prefixStochTraj_eq_of_eq step θ₀ _ hT_pre_L.symm ht₂_le (by omega), hmid_eq L le_rfl] at hm₂; exact hm₂
      have hprod_eq : ∀ ω_pre ω_mid ω_post, prodProb P T (e₃ (e₂ (e₁ (ω_pre, ω_mid), ω_post))) =
          prodProb P T_pre ω_pre * prodProb P L ω_mid * prodProb P T_post ω_post := fun ω_pre ω_mid ω_post => by
        dsimp only [P]; rw [prodProb_finitePoolBatchProb_eq, prodProb_finitePoolBatchProb_eq, prodProb_finitePoolBatchProb_eq, prodProb_finitePoolBatchProb_eq, hT.symm]; simp only [pow_add, Nat.cast_mul, _root_.mul_inv_rev]; ring
      change ∑ ω ∈ W, prodProb P T ω ≤ _; rw [← sum_ite_mem_univ W (prodProb P T), ← Equiv.sum_comp e₃, ← Equiv.sum_comp e₂, Fintype.sum_prod_type]
      simp_rw [← Equiv.sum_comp e₁, Fintype.sum_prod_type]
      calc ∑ ω_pre : Fin T_pre → Ω, ∑ ω_mid : Fin L → Ω, ∑ ω_post : Fin T_post → Ω,
            (if e₃ (e₂ (e₁ (ω_pre, ω_mid), ω_post)) ∈ W then prodProb P T (e₃ (e₂ (e₁ (ω_pre, ω_mid), ω_post))) else 0)
          ≤ ∑ ω_pre : Fin T_pre → Ω, ∑ ω_mid : Fin L → Ω, ∑ ω_post : Fin T_post → Ω,
              (if ω_mid ∈ failMid ω_pre then prodProb P T_pre ω_pre * prodProb P L ω_mid * prodProb P T_post ω_post else 0) :=
            Finset.sum_le_sum fun ω_pre _ => Finset.sum_le_sum fun ω_mid _ => Finset.sum_le_sum fun ω_post _ => by
              by_cases hw : e₃ (e₂ (e₁ (ω_pre, ω_mid), ω_post)) ∈ W
              · simp only [hw, hmem_imp ω_pre ω_mid ω_post hw, ↓reduceIte, hprod_eq]; exact le_rfl
              · simp only [hw, ↓reduceIte]; split_ifs <;>
                  [exact mul_nonneg (mul_nonneg (prodProb_nonneg hP_nn T_pre ω_pre) (prodProb_nonneg hP_nn L ω_mid)) (prodProb_nonneg hP_nn T_post ω_post); exact le_rfl]
        _ = ∑ ω_pre : Fin T_pre → Ω, prodProb P T_pre ω_pre * ∑ ω_mid ∈ failMid ω_pre, prodProb P L ω_mid :=
            Finset.sum_congr rfl fun ω_pre _ => by
              have hpost : ∀ ω_mid : Fin L → Ω, (∑ ω_post : Fin T_post → Ω,
                  if ω_mid ∈ failMid ω_pre then prodProb P T_pre ω_pre * prodProb P L ω_mid * prodProb P T_post ω_post else 0) =
                  if ω_mid ∈ failMid ω_pre then prodProb P T_pre ω_pre * prodProb P L ω_mid else 0 := fun ω_mid => by
                by_cases hm_mem : ω_mid ∈ failMid ω_pre <;> simp [hm_mem, ← Finset.mul_sum, prodProb_sum_eq_one hP_sum T_post]
              simp_rw [hpost, sum_ite_mem_univ (failMid ω_pre), ← Finset.mul_sum]
        _ ≤ Real.exp (-((m_b : ℝ) * μ_ret * M_buf / (2 * η * G_ret ^ 2))) :=
            (Finset.sum_le_sum fun ω_pre _ => mul_le_mul_of_nonneg_left (hper_pre ω_pre) (prodProb_nonneg hP_nn T_pre ω_pre)).trans_eq
              (by rw [← Finset.sum_mul, prodProb_sum_eq_one hP_sum T_pre, one_mul])
  let pairs : Finset (Fin T × Fin T) := Finset.univ.filter (fun p : Fin T × Fin T => p.1.val < p.2.val)
  have hsub : excursionFailEvent ⊆ pairs.biUnion (fun p => retentionWindowEvent step θ₀ m InCorridor T M_buf p.1.val (p.2.val + 1)) := by
    intro ω hω; rcases (Finset.mem_filter.mp hω).2 with ⟨hcorr, k, hk, hγ, t₂, ht₂, hk_le_t₂, hm_t₂⟩
    have hk_lt_t₂ : k < t₂ := by by_contra hnot; rw [prefixStochTraj_eq_of_eq step θ₀ ω (by omega : k = t₂) hk ht₂] at hγ; linarith
    have hex_d : ∃ d : ℕ, d ≤ t₂ ∧ k ≤ t₂ - d ∧ ∃ hle : t₂ - d ≤ T, M_buf ≤ m (prefixStochTraj step θ₀ ω (t₂ - d) hle) :=
      ⟨t₂ - k, Nat.sub_le t₂ k, by omega, by omega, by
        rw [prefixStochTraj_eq_of_eq step θ₀ ω (show t₂ - (t₂ - k) = k by omega) (by omega) hk]; exact hM_le_γ₀.trans hγ⟩
    let d_min := Nat.find hex_d; rcases Nat.find_spec hex_d with ⟨hd_le, hk_le_t₁, ht₁_le, hm_t₁⟩; set t₁ := t₂ - d_min
    have hd_pos : 1 ≤ d_min := by by_contra hd0; rw [prefixStochTraj_eq_of_eq step θ₀ ω (by dsimp [t₁]; omega : t₁ = t₂) ht₁_le ht₂] at hm_t₁; linarith
    have ht₁_next_lt : t₁ + 1 < t₂ := by
      by_contra hle; have ht_next_eq : t₂ = t₁ + 1 := by omega
      have hhm₂ := hm_t₂; rw [prefixStochTraj_eq_of_eq step θ₀ ω ht_next_eq ht₂ (by omega)] at hhm₂
      have hm₂' : m (step t₁ (prefixStochTraj step θ₀ ω t₁ ht₁_le) (ω ⟨t₁, by omega⟩)) ≤ M_buf / 2 := hhm₂
      linarith [hcross_lb t₁ (prefixStochTraj step θ₀ ω t₁ ht₁_le) (ω ⟨t₁, by omega⟩) (by omega) (hcorr t₁ ht₁_le) hm_t₁ (by linarith)]
    have hwin : ω ∈ retentionWindowEvent step θ₀ m InCorridor T M_buf t₁ t₂ := by
      refine Finset.mem_filter.mpr ⟨Finset.mem_univ _, hcorr, ⟨ht₁_le, hm_t₁⟩, ?_, ⟨ht₂, hm_t₂⟩⟩
      intro j hj ht₁_lt_j hj_lt_t₂; by_contra hnot
      exact Nat.find_min hex_d (by omega : t₂ - j < d_min) ⟨Nat.sub_le t₂ j, by omega, by omega, by
        rw [prefixStochTraj_eq_of_eq step θ₀ ω (show t₂ - (t₂ - j) = j by omega) (by omega) hj]; exact not_lt.mp hnot⟩
    let p : Fin T × Fin T := (⟨t₁, by omega⟩, ⟨t₂ - 1, by omega⟩)
    refine Finset.mem_biUnion.mpr ⟨p, Finset.mem_filter.mpr ⟨Finset.mem_univ _, by dsimp [p]; omega⟩, ?_⟩
    rw [show p.1.val = t₁ by rfl, show p.2.val + 1 = t₂ by dsimp [p]; omega]; exact hwin
  have hcard_le : (pairs.card : ℝ) ≤ (T : ℝ) ^ 2 / 2 := by
    let pairs' : Finset (Fin T × Fin T) := Finset.univ.filter (fun p : Fin T × Fin T => p.2.val < p.1.val)
    have hdisj : Disjoint pairs pairs' := Finset.disjoint_filter.mpr fun p _ h1 h2 => by omega
    have hcard_eq : pairs'.card = pairs.card := Finset.card_bij (fun p _ => (p.2, p.1))
      (fun p hp => by simp only [pairs, pairs', Finset.mem_filter, Finset.mem_univ, true_and] at hp ⊢; exact hp) (fun a _ b _ h => by cases a; cases b; cases h; rfl)
      (fun q hq => ⟨(q.2, q.1), by simp only [pairs, pairs', Finset.mem_filter, Finset.mem_univ, true_and] at hq ⊢; exact hq, rfl⟩)
    have hunion : pairs.card + pairs'.card ≤ T * T := by
      rw [← Finset.card_union_of_disjoint hdisj]; exact (Finset.card_le_univ _).trans_eq (by rw [Fintype.card_prod, Fintype.card_fin])
    have hreal : (2 : ℝ) * (pairs.card : ℝ) ≤ (T : ℝ) ^ 2 := by
      simpa [Nat.cast_mul, sq] using (Nat.cast_le.mpr (by omega : 2 * pairs.card ≤ T * T) : ((2 * pairs.card : ℕ) : ℝ) ≤ ((T * T : ℕ) : ℝ))
    linarith
  calc ∑ ω ∈ excursionFailEvent, prodProb P T ω
      ≤ ∑ ω ∈ pairs.biUnion (fun p => retentionWindowEvent step θ₀ m InCorridor T M_buf p.1.val (p.2.val + 1)), prodProb P T ω :=
        Finset.sum_le_sum_of_subset_of_nonneg hsub fun ω _ _ => prodProb_nonneg hP_nn T ω
    _ ≤ ∑ p ∈ pairs, ∑ ω ∈ retentionWindowEvent step θ₀ m InCorridor T M_buf p.1.val (p.2.val + 1), prodProb P T ω :=
        sum_biUnion_le_of_nonneg pairs _ (prodProb P T) (prodProb_nonneg hP_nn T)
    _ ≤ ∑ _p ∈ pairs, Real.exp (-((m_b : ℝ) * μ_ret * M_buf / (2 * η * G_ret ^ 2))) :=
        Finset.sum_le_sum fun p hp => hwin_tail p.1.val (p.2.val + 1) (by have := (Finset.mem_filter.mp hp).2; omega) (by omega)
    _ = (pairs.card : ℝ) * Real.exp (-((m_b : ℝ) * μ_ret * M_buf / (2 * η * G_ret ^ 2))) := by rw [Finset.sum_const, nsmul_eq_mul]
    _ ≤ ((T : ℝ) ^ 2 / 2) * Real.exp (-((m_b : ℝ) * μ_ret * M_buf / (2 * η * G_ret ^ 2))) := mul_le_mul_of_nonneg_right hcard_le (Real.exp_pos _).le

end
end
end
end Paper.CoherentFitting
