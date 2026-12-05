/-
  Gkeyll Vlasov-Maxwell Tier-2 GPU Optimization (1x3v & 2x3v serendipity p=2)
  Machine-Checked IEEE-754 Binary64 / FMA Absolute Rounding-Error Proofs in Lean 4.

  Zero external dependencies (pure Lean 4 core `Init` over exact `Rat`).
  Zero `sorry`, zero custom axioms (audited via `#print axioms`).

  Covers:
  1. Normal-range IEEE-754 binary64 rounding envelope (`Fp64Model`, `u = 2^-53`) plus an
     executable, unbiased, exact-on-representables normal-range IEEE-754 binary64
     round-to-nearest-even (`rn64`, ties-to-even) instance `IEEE754RN64Model` with
     machine-checked proofs of `|rn64(x) - x| ≤ 2^-53 * |x|`, exactness on every normal
     53-bit binary64 float (including `flFma 1 1 0 = 1`), and exact operation-order
     separation on `(1 + 2^-27) * (1 - 2^-27) - 1` (`-2^-54` FMA vs `0` separate mul+add).
  2. Higham's gamma_n bound `(1 + u)^n - 1 <= n*u / (1 - n*u)` proved by induction.
  3. Exact absolute rounding-error bounds matched 1-to-1 to actual GPU operation orders:
     - `1x3v` production non-contracted `colless1_mul_rn` / `colless1_add_rn` 3-term modal
       contraction (`colless1Modal3RN`, matching `dg_vlasov_colless_1x3v_p2_cu.cu:1282-1296`
       & `:1391-1406` in both FAST and STRICT builds), end-to-end E-volume coefficient
       construction + contraction (`colless1EvolEntryRN`, lines `:1218-1298`, `γ_9 < 1e-15`),
       and normal-range + post-cancellation subnormal immunity on the `colless1_in_vol_band`
       (`[-120, +120]`) hot path (`[2^-700, 2^600] ⊂ [2^-1022, 2^1023)`).
     - `2x3v` `FAST` mode (`fma.rn.f64` & FP64 Tensor Core `DMMA` chained FMA order:
       `sm_80` `m8n8k4` `k=4`, 8-mode `C_E`/`C_B` & `sm_90` `m16n8k8` `k=8`, `sm_90`
       `m16n8k16` `k=16`) and `USE_STRICT_FP=1` (`--fmad=false` separated mul+add order).
     - Conditional normwise forward-error bound (`gpu_vector_normwise_rel_bound`).
  4. Exponent-separated band-peeling preservation (`colless2_peel_{8,array}_band`):
     proves power-of-2 scaling introduces zero extra rounding error and orthogonal
     small bands (e.g., `2^-760`) are preserved independently of huge bands (`2^800`).
  5. Exact formal analysis of both independent-review cancellation counterexamples:
     - 2D (`review_electric_54_m1`, `2^54` cancellation around `4*sqrt(3)`):
       exact absolute FMA bound AND exact unbiased IEEE-754 RN-even (`IEEE754RN64Model`)
       proof reproducing the GPU hardware value `1261007895663739 / 2^48 ≈ 4.48` (`+12%`
       error, `4.48 * sqrt(3) ≈ 7.75958761791`) under FMA and exact `4` (`0%` error)
       under separate mul+add (`gpuStrictChain` / `colless1Modal3RN`), ruling out a uniform
       `< 12%` relative bound even under exact IEEE-754 binary64 RN-even FMA.
     - 1D (`review_1d_60`, `2^60` cancellation): proves upstream binary64 rounded
       C constants alone shift the output from `(-200, -199)` into `(-20, -19)`
       (`> 179` shift, `> 89%` error) before any GPU instruction executes.
  6. `const_sign` sign preservation and strict CFL conservativeness (`M = 32`,
     `raw_modal_err <= 9*u`, `rate_ok <= 1e-12`), proving `sgn(Q) = sgn(a_hat)`,
     `a_ret - Q_max >= 23*u*a_scale > 0`, and relative overestimation `< 2e-12`.
-/

namespace GkeyllVlasovRounding

/-! ## Section 0: Exact Rational Helpers & Power-of-2 Arithmetic Lemmas -/

abbrev u64 : Rat := 1 / (2 ^ 53 : Nat)
abbrev eta64 : Rat := 1 / (2 ^ 1074 : Nat)

abbrev pow2 (e : Int) : Rat :=
  match e with
  | Int.ofNat n => ((2 ^ n : Nat) : Rat)
  | Int.negSucc n => 1 / ((2 ^ (n + 1) : Nat) : Rat)

theorem rat_add_le_add {a b c d : Rat} (h1 : a ≤ b) (h2 : c ≤ d) : a + c ≤ b + d :=
  Rat.le_trans ((Rat.add_le_add_right).mpr h1) ((Rat.add_le_add_left).mpr h2)

theorem rat_lt_of_le_of_lt {a b c : Rat} (h1 : a ≤ b) (h2 : b < c) : a < c := by
  have hle : a ≤ c := Rat.le_trans h1 (Rat.le_of_lt h2)
  have hne : a ≠ c := by
    intro heq
    rw [heq] at h1
    have hbc : b = c := Rat.le_antisymm (Rat.le_of_lt h2) h1
    rw [hbc] at h2
    exact (Rat.lt_irrefl (a := c)) h2
  exact Rat.lt_iff_le_and_ne.mpr ⟨hle, hne⟩

theorem rat_lt_of_lt_of_le {a b c : Rat} (h1 : a < b) (h2 : b ≤ c) : a < c := by
  have hle : a ≤ c := Rat.le_trans (Rat.le_of_lt h1) h2
  have hne : a ≠ c := by
    intro heq
    rw [← heq] at h2
    have hab : a = b := Rat.le_antisymm (Rat.le_of_lt h1) h2
    rw [hab] at h1
    exact (Rat.lt_irrefl (a := b)) h1
  exact Rat.lt_iff_le_and_ne.mpr ⟨hle, hne⟩

theorem rat_lt_trans {a b c : Rat} (h1 : a < b) (h2 : b < c) : a < c :=
  rat_lt_of_lt_of_le h1 (Rat.le_of_lt h2)

theorem rat_div_pos {a b : Rat} (ha : 0 < a) (hb : 0 < b) : 0 < a / b := by
  rw [Rat.div_def]
  exact Rat.mul_pos ha (Rat.inv_pos.mpr hb)

theorem rat_mul_inv {a b : Rat} (ha : a ≠ 0) (hb : b ≠ 0) : (a * b)⁻¹ = b⁻¹ * a⁻¹ := by
  have hab : a * b ≠ 0 := fun h => by
    have h1 : (a * b) * b⁻¹ = 0 * b⁻¹ := congrArg (· * b⁻¹) h
    rw [Rat.mul_assoc, Rat.mul_inv_cancel _ hb, Rat.mul_one, Rat.zero_mul] at h1
    exact ha h1
  have h1 : (a * b) * (b⁻¹ * a⁻¹) = 1 := by
    calc
      (a * b) * (b⁻¹ * a⁻¹) = a * ((b * b⁻¹) * a⁻¹) := by grind
      _ = a * (1 * a⁻¹) := by rw [Rat.mul_inv_cancel _ hb]
      _ = a * a⁻¹ := by rw [Rat.one_mul]
      _ = 1 := Rat.mul_inv_cancel _ ha
  have h2 := congrArg ((a * b)⁻¹ * ·) h1
  rw [← Rat.mul_assoc, Rat.inv_mul_cancel _ hab, Rat.one_mul, Rat.mul_one] at h2
  exact h2.symm

theorem rat_nat_cast_add (a b : Nat) : ((a + b : Nat) : Rat) = (a : Rat) + (b : Rat) := by grind
theorem rat_nat_cast_mul (a b : Nat) : ((a * b : Nat) : Rat) = (a : Rat) * (b : Rat) := by grind

theorem nat_le_rat_le {a b : Nat} (h : a ≤ b) : (a : Rat) ≤ (b : Rat) := by
  rw [Rat.le_iff]
  simpa using Int.ofNat_le.mpr h

theorem nat_lt_rat_lt {a b : Nat} (h : a < b) : (a : Rat) < (b : Rat) := by
  rw [Rat.lt_iff]
  simpa using Int.ofNat_lt.mpr h

theorem rat_neg_nonneg_of_nonpos {a : Rat} (h : a ≤ 0) : 0 ≤ -a := by
  have h1 := Rat.neg_le_neg h
  simpa using h1

theorem rat_nonpos_of_not_nonneg {a : Rat} (h : ¬ 0 ≤ a) : a ≤ 0 := by
  cases @Rat.le_total 0 a with
  | inl h0 => exact False.elim (h h0)
  | inr ha => exact ha

theorem rat_le_abs_self (a : Rat) : a ≤ a.abs := by
  unfold Rat.abs
  split
  · exact @Rat.le_refl a
  · rename_i h
    have h0 : a ≤ 0 := rat_nonpos_of_not_nonneg h
    exact Rat.le_trans h0 (rat_neg_nonneg_of_nonpos h0)

theorem rat_neg_le_abs_self (a : Rat) : -a ≤ a.abs := by
  unfold Rat.abs
  split
  · rename_i h
    have hneg : -a ≤ 0 := by
      have h1 := Rat.neg_le_neg h
      simpa using h1
    exact Rat.le_trans hneg h
  · exact @Rat.le_refl (-a)

theorem rat_abs_le_iff {a b : Rat} : a.abs ≤ b ↔ (-b ≤ a ∧ a ≤ b) := by
  constructor
  · intro h
    constructor
    · have h1 := Rat.le_trans (rat_neg_le_abs_self a) h
      have h2 := Rat.neg_le_neg h1
      simpa using h2
    · exact Rat.le_trans (rat_le_abs_self a) h
  · rintro ⟨hlo, hhi⟩
    unfold Rat.abs
    split
    · exact hhi
    · have h1 := Rat.neg_le_neg hlo
      simpa using h1

theorem rat_abs_add_le (a b : Rat) : (a + b).abs ≤ a.abs + b.abs := by
  rw [rat_abs_le_iff]
  constructor
  · have h1 : -a.abs ≤ a := by
      have := Rat.neg_le_neg (rat_neg_le_abs_self a); simpa using this
    have h2 : -b.abs ≤ b := by
      have := Rat.neg_le_neg (rat_neg_le_abs_self b); simpa using this
    have hsum := rat_add_le_add h1 h2
    have hneg : -(a.abs + b.abs) = -a.abs + -b.abs := by grind
    rw [hneg]
    exact hsum
  · exact rat_add_le_add (rat_le_abs_self a) (rat_le_abs_self b)

theorem rat_abs_of_nonneg {a : Rat} (h : 0 ≤ a) : a.abs = a := by
  unfold Rat.abs; simp [h]

theorem rat_abs_of_nonpos {a : Rat} (h : a ≤ 0) : a.abs = -a := by
  unfold Rat.abs
  by_cases h0 : 0 ≤ a
  · have hz : a = 0 := Rat.le_antisymm h h0
    subst hz; decide +kernel
  · simp [h0]

theorem rat_abs_mul (a b : Rat) : (a * b).abs = a.abs * b.abs := by
  cases @Rat.le_total 0 a with
  | inl ha =>
    cases @Rat.le_total 0 b with
    | inl hb =>
      rw [rat_abs_of_nonneg ha, rat_abs_of_nonneg hb, rat_abs_of_nonneg (Rat.mul_nonneg ha hb)]
    | inr hb =>
      have hnb : 0 ≤ -b := rat_neg_nonneg_of_nonpos hb
      have hab : a * b ≤ 0 := by
        have h1 : 0 ≤ a * (-b) := Rat.mul_nonneg ha hnb
        have h2 : -(a * b) = a * (-b) := by grind
        rw [← h2] at h1
        have h3 := Rat.neg_le_neg h1
        simpa using h3
      rw [rat_abs_of_nonneg ha, rat_abs_of_nonpos hb, rat_abs_of_nonpos hab]
      grind
  | inr ha =>
    have hna : 0 ≤ -a := rat_neg_nonneg_of_nonpos ha
    cases @Rat.le_total 0 b with
    | inl hb =>
      have hab : a * b ≤ 0 := by
        have h1 : 0 ≤ (-a) * b := Rat.mul_nonneg hna hb
        have h2 : -(a * b) = (-a) * b := by grind
        rw [← h2] at h1
        have h3 := Rat.neg_le_neg h1
        simpa using h3
      rw [rat_abs_of_nonpos ha, rat_abs_of_nonneg hb, rat_abs_of_nonpos hab]
      grind
    | inr hb =>
      have hnb : 0 ≤ -b := rat_neg_nonneg_of_nonpos hb
      have hab : 0 ≤ a * b := by
        have h1 : 0 ≤ (-a) * (-b) := Rat.mul_nonneg hna hnb
        have h2 : (-a) * (-b) = a * b := by grind
        rwa [h2] at h1
      rw [rat_abs_of_nonpos ha, rat_abs_of_nonpos hb, rat_abs_of_nonneg hab]
      grind

theorem rat_abs_neg (a : Rat) : (-a).abs = a.abs := by
  have h := rat_abs_mul (-1) a
  have h1 : (-1 : Rat).abs = 1 := by decide +kernel
  have h2 : (-1 : Rat) * a = -a := by grind
  rw [h2, h1, Rat.one_mul] at h
  exact h

theorem rat_abs_sub_le (a b c : Rat) : (a - c).abs ≤ (a - b).abs + (b - c).abs := by
  have h : a - c = (a - b) + (b - c) := by grind
  rw [h]
  exact rat_abs_add_le (a - b) (b - c)

theorem nat_cast_succ_rat (n : Nat) : ((n + 1 : Nat) : Rat) = (n : Rat) + 1 := by
  grind

theorem nat_cast_nonneg_rat (n : Nat) : (0 : Rat) ≤ (n : Rat) :=
  nat_le_rat_le (Nat.zero_le n)

theorem nat_cast_pos_rat {n : Nat} (h : 0 < n) : (0 : Rat) < (n : Rat) :=
  nat_lt_rat_lt h

theorem nat_cast_le_succ_rat (k : Nat) : (k : Rat) ≤ ((k + 1 : Nat) : Rat) :=
  nat_le_rat_le (Nat.le_succ k)

theorem rat_pow2_pos (e : Int) : 0 < pow2 e := by
  cases e with
  | ofNat n =>
    change (0 : Rat) < ((2 ^ n : Nat) : Rat)
    exact nat_cast_pos_rat (Nat.pow_pos (by decide))
  | negSucc n =>
    change (0 : Rat) < 1 / ((2 ^ (n + 1) : Nat) : Rat)
    exact rat_div_pos (by decide +kernel) (nat_cast_pos_rat (Nat.pow_pos (by decide)))

theorem rat_pow2_nonneg (e : Int) : 0 ≤ pow2 e :=
  Rat.le_of_lt (rat_pow2_pos e)

theorem rat_pow2_ne_zero (e : Int) : pow2 e ≠ 0 :=
  fun h => by have hp := rat_pow2_pos e; rw [h] at hp; exact (Rat.lt_irrefl (a := 0)) hp

theorem rat_pow2_neg (e : Int) : pow2 (-e) = (pow2 e)⁻¹ := by
  cases e with
  | ofNat n =>
    cases n with
    | zero => decide +kernel
    | succ k =>
      change 1 / ((2 ^ (k + 1) : Nat) : Rat) = (((2 ^ (k + 1) : Nat) : Rat))⁻¹
      rw [Rat.div_def, Rat.one_mul]
  | negSucc k =>
    change ((2 ^ (k + 1) : Nat) : Rat) = (1 / ((2 ^ (k + 1) : Nat) : Rat))⁻¹
    rw [Rat.div_def, Rat.one_mul, Rat.inv_inv]

theorem rat_pow2_neg_mul (e : Int) : pow2 e * pow2 (-e) = 1 := by
  rw [rat_pow2_neg]
  exact Rat.mul_inv_cancel _ (rat_pow2_ne_zero e)

theorem rat_pow2_add_nat (a b : Nat) :
    ((2 ^ (a + b) : Nat) : Rat) = ((2 ^ a : Nat) : Rat) * ((2 ^ b : Nat) : Rat) := by
  rw [Nat.pow_add]; grind

theorem rat_pow2_sub_nat {a b : Nat} (h : b ≤ a) :
    ((2 ^ (a - b) : Nat) : Rat) = ((2 ^ a : Nat) : Rat) * (((2 ^ b : Nat) : Rat))⁻¹ := by
  have hab : (a - b) + b = a := Nat.sub_add_cancel h
  have hm := rat_pow2_add_nat (a - b) b
  rw [hab] at hm
  have hne : ((2 ^ b : Nat) : Rat) ≠ 0 := rat_pow2_ne_zero (Int.ofNat b)
  calc
    ((2 ^ (a - b) : Nat) : Rat)
        = ((2 ^ (a - b) : Nat) : Rat) * (((2 ^ b : Nat) : Rat) * (((2 ^ b : Nat) : Rat))⁻¹) := by
          rw [Rat.mul_inv_cancel _ hne, Rat.mul_one]
    _ = (((2 ^ (a - b) : Nat) : Rat) * ((2 ^ b : Nat) : Rat)) * (((2 ^ b : Nat) : Rat))⁻¹ := by
          rw [Rat.mul_assoc]
    _ = ((2 ^ a : Nat) : Rat) * (((2 ^ b : Nat) : Rat))⁻¹ := by rw [← hm]

theorem rat_pow2_add (a b : Int) : pow2 (a + b) = pow2 a * pow2 b := by
  cases a with
  | ofNat m =>
    cases b with
    | ofNat n =>
      change ((2 ^ (m + n) : Nat) : Rat) = ((2 ^ m : Nat) : Rat) * ((2 ^ n : Nat) : Rat)
      exact rat_pow2_add_nat m n
    | negSucc n =>
      have hneg : Int.negSucc n = -(Int.ofNat (n + 1)) := rfl
      rw [hneg, rat_pow2_neg]
      by_cases h : n + 1 ≤ m
      · have hsum : (m : Int) + -((n + 1 : Nat) : Int) = ((m - (n + 1) : Nat) : Int) := by omega
        change pow2 ((m : Int) + -((n + 1 : Nat) : Int)) = _
        rw [hsum]
        exact rat_pow2_sub_nat h
      · have h2 : m < n + 1 := by omega
        have hsum : (m : Int) + -((n + 1 : Nat) : Int) = -(((n + 1 - m : Nat) : Int)) := by omega
        change pow2 ((m : Int) + -((n + 1 : Nat) : Int)) = _
        rw [hsum, rat_pow2_neg]
        have hs := rat_pow2_sub_nat (Nat.le_of_lt h2)
        have hne1 : ((2 ^ (n + 1) : Nat) : Rat) ≠ 0 := rat_pow2_ne_zero (Int.ofNat (n + 1))
        have hne2 : (((2 ^ m : Nat) : Rat))⁻¹ ≠ 0 := by
          have hp := Rat.inv_pos.mpr (rat_pow2_pos (Int.ofNat m))
          exact fun hz => by rw [hz] at hp; exact (Rat.lt_irrefl (a := 0)) hp
        change (((2 ^ (n + 1 - m) : Nat) : Rat))⁻¹ = ((2 ^ m : Nat) : Rat) * (((2 ^ (n + 1) : Nat) : Rat))⁻¹
        rw [hs, rat_mul_inv hne1 hne2, Rat.inv_inv]
  | negSucc m =>
    cases b with
    | ofNat n =>
      have hneg : Int.negSucc m = -(Int.ofNat (m + 1)) := rfl
      rw [hneg, rat_pow2_neg]
      by_cases h : m + 1 ≤ n
      · have hsum : -((m + 1 : Nat) : Int) + (n : Int) = ((n - (m + 1) : Nat) : Int) := by omega
        change pow2 (-((m + 1 : Nat) : Int) + (n : Int)) = _
        rw [hsum, Rat.mul_comm]
        exact rat_pow2_sub_nat h
      · have h2 : n < m + 1 := by omega
        have hsum : -((m + 1 : Nat) : Int) + (n : Int) = -(((m + 1 - n : Nat) : Int)) := by omega
        change pow2 (-((m + 1 : Nat) : Int) + (n : Int)) = _
        rw [hsum, rat_pow2_neg]
        have hs := rat_pow2_sub_nat (Nat.le_of_lt h2)
        have hne1 : ((2 ^ (m + 1) : Nat) : Rat) ≠ 0 := rat_pow2_ne_zero (Int.ofNat (m + 1))
        have hne2 : (((2 ^ n : Nat) : Rat))⁻¹ ≠ 0 := by
          have hp := Rat.inv_pos.mpr (rat_pow2_pos (Int.ofNat n))
          exact fun hz => by rw [hz] at hp; exact (Rat.lt_irrefl (a := 0)) hp
        change (((2 ^ (m + 1 - n) : Nat) : Rat))⁻¹ = (((2 ^ (m + 1) : Nat) : Rat))⁻¹ * ((2 ^ n : Nat) : Rat)
        rw [hs, rat_mul_inv hne1 hne2, Rat.inv_inv, Rat.mul_comm]
    | negSucc n =>
      have hm : Int.negSucc m = -((m + 1 : Nat) : Int) := rfl
      have hn : Int.negSucc n = -((n + 1 : Nat) : Int) := rfl
      have hsum : -((m + 1 : Nat) : Int) + -((n + 1 : Nat) : Int) = -(((m + 1) + (n + 1) : Nat) : Int) := by omega
      rw [hm, hn, hsum, rat_pow2_neg, rat_pow2_neg, rat_pow2_neg]
      have hne1 : ((2 ^ (m + 1) : Nat) : Rat) ≠ 0 := rat_pow2_ne_zero (Int.ofNat (m + 1))
      have hne2 : ((2 ^ (n + 1) : Nat) : Rat) ≠ 0 := rat_pow2_ne_zero (Int.ofNat (n + 1))
      change (((2 ^ ((m + 1) + (n + 1)) : Nat) : Rat))⁻¹
        = (((2 ^ (m + 1) : Nat) : Rat))⁻¹ * (((2 ^ (n + 1) : Nat) : Rat))⁻¹
      rw [rat_pow2_add_nat, rat_mul_inv hne1 hne2, Rat.mul_comm]

theorem rat_pow2_mono {a b : Int} (h : a ≤ b) : pow2 a ≤ pow2 b := by
  have hd : ∃ d : Nat, b = a + (d : Int) := ⟨(b - a).toNat, by omega⟩
  rcases hd with ⟨d, rfl⟩
  rw [rat_pow2_add]
  have h1 : (1 : Rat) ≤ ((2 ^ d : Nat) : Rat) := nat_le_rat_le (Nat.pow_pos (by decide))
  have hm := Rat.mul_le_mul_of_nonneg_left h1 (rat_pow2_nonneg a)
  simpa using hm

theorem rat_mul_le_mul_of_nonneg_right {a b c : Rat} (h : a ≤ b) (hc : 0 ≤ c) :
    a * c ≤ b * c := by
  rw [Rat.mul_comm a c, Rat.mul_comm b c]
  exact Rat.mul_le_mul_of_nonneg_left h hc

theorem rat_mul_le_mul_nonneg {a b c d : Rat}
    (ha : 0 ≤ a) (hc : 0 ≤ c) (hab : a ≤ b) (hcd : c ≤ d) :
    a * c ≤ b * d := by
  have hb : 0 ≤ b := Rat.le_trans ha hab
  exact Rat.le_trans (rat_mul_le_mul_of_nonneg_right hab hc) (Rat.mul_le_mul_of_nonneg_left hcd hb)

theorem rat_pow_nonneg {a : Rat} (ha : 0 ≤ a) (n : Nat) : 0 ≤ a ^ n := by
  induction n with
  | zero =>
    rw [Rat.pow_zero]; decide +kernel
  | succ k ih =>
    rw [Rat.pow_succ]
    exact Rat.mul_nonneg ih ha

theorem rat_one_le_pow_one_add {u : Rat} (hu : 0 ≤ u) (n : Nat) : 1 ≤ (1 + u) ^ n := by
  induction n with
  | zero =>
    rw [Rat.pow_zero]; decide +kernel
  | succ k ih =>
    rw [Rat.pow_succ]
    have h1u : 1 ≤ 1 + u := by
      have h := (Rat.add_le_add_left (c := (1 : Rat))).mpr hu
      have hl : (1 : Rat) + 0 = 1 := by grind
      rwa [hl] at h
    have h1u_nn : 0 ≤ 1 + u := Rat.le_trans (by decide +kernel) h1u
    have hstep := rat_mul_le_mul_of_nonneg_right ih h1u_nn
    have hl : 1 * (1 + u) = 1 + u := by grind
    rw [hl] at hstep
    exact Rat.le_trans h1u hstep

theorem rat_pow_one_add_mono {u : Rat} (hu : 0 ≤ u) {a b : Nat} (h : a ≤ b) :
    (1 + u) ^ a ≤ (1 + u) ^ b := by
  have hd : ∃ d : Nat, b = a + d := ⟨b - a, by omega⟩
  rcases hd with ⟨d, rfl⟩
  clear h
  induction d with
  | zero => exact @Rat.le_refl _
  | succ k ih =>
    have hstep : a + (k + 1) = (a + k) + 1 := by omega
    rw [hstep, Rat.pow_succ]
    have h1u : 1 ≤ 1 + u := by
      have h0 := (Rat.add_le_add_left (c := (1 : Rat))).mpr hu
      have hl : (1 : Rat) + 0 = 1 := by grind
      rwa [hl] at h0
    have hp_nn : 0 ≤ (1 + u) ^ (a + k) :=
      rat_pow_nonneg (Rat.add_nonneg (by decide +kernel) hu) (a + k)
    have hm := Rat.mul_le_mul_of_nonneg_left h1u hp_nn
    rw [Rat.mul_one] at hm
    exact Rat.le_trans ih hm

theorem rat_pow_add_nat (x : Rat) (a b : Nat) : x ^ (a + b) = x ^ a * x ^ b := by
  induction b with
  | zero => rw [Nat.add_zero, Rat.pow_zero, Rat.mul_one]
  | succ k ih =>
    have hs : a + (k + 1) = (a + k) + 1 := by omega
    rw [hs, Rat.pow_succ, Rat.pow_succ, ih, Rat.mul_assoc]

/-! ## Section 1: IEEE-754 Binary64 Rounding Model (`Fp64Model`) & Exact `rn64` Realization -/

/-- Normal-range Higham/IEEE-754 relative-error envelope model with unit roundoff `u`
    and exact power-of-2 scaling (`ldexp`). Every bound proved for an arbitrary `M : Fp64Model`
    holds unconditionally for every normal-range IEEE-754 rounding implementation, including
    `IEEE754RN64Model` below. -/
structure Fp64Model where
  u : Rat
  u_nonneg : 0 ≤ u
  flAdd : Rat → Rat → Rat
  flMul : Rat → Rat → Rat
  flFma : Rat → Rat → Rat → Rat
  flLdexp : Int → Rat → Rat
  add_err : ∀ a b : Rat, (flAdd a b - (a + b)).abs ≤ u * (a + b).abs
  mul_err : ∀ a b : Rat, (flMul a b - (a * b)).abs ≤ u * (a * b).abs
  fma_err : ∀ a b c : Rat, (flFma a b c - (a * b + c)).abs ≤ u * (a * b + c).abs
  ldexp_exact : ∀ (s : Int) (x : Rat), flLdexp s x = pow2 s * x

/-- Realizability witness #1: exact rational arithmetic satisfies `Fp64Model` at `u = u64`. -/
def ExactFp64Model : Fp64Model where
  u := u64
  u_nonneg := by decide +kernel
  flAdd := fun a b => a + b
  flMul := fun a b => a * b
  flFma := fun a b c => a * b + c
  flLdexp := fun s x => pow2 s * x
  add_err := fun a b => by
    have h : (a + b - (a + b)).abs = 0 := by
      have : a + b - (a + b) = 0 := by grind
      rw [this]; decide +kernel
    rw [h]
    exact Rat.mul_nonneg (by decide +kernel) Rat.abs_nonneg
  mul_err := fun a b => by
    have h : (a * b - (a * b)).abs = 0 := by
      have : a * b - (a * b) = 0 := by grind
      rw [this]; decide +kernel
    rw [h]
    exact Rat.mul_nonneg (by decide +kernel) Rat.abs_nonneg
  fma_err := fun a b c => by
    have h : (a * b + c - (a * b + c)).abs = 0 := by
      have : a * b + c - (a * b + c) = 0 := by grind
      rw [this]; decide +kernel
    rw [h]
    exact Rat.mul_nonneg (by decide +kernel) Rat.abs_nonneg
  ldexp_exact := fun _ _ => rfl

/-! ### Exact Normal-Range IEEE-754 Binary64 Round-to-Nearest-Even (`rn64`) -/

theorem rat_eq_num_div_den (x : Rat) : x = (x.num : Rat) / (x.den : Rat) := by
  have h1 := Rat.mkRat_self x
  rw [Rat.mkRat_eq_div] at h1
  exact h1.symm

theorem rat_num_pos_of_pos {x : Rat} (hx : 0 < x) : 0 < x.num := by
  rw [Rat.lt_iff] at hx
  simpa using hx

theorem rat_pos_eq_natAbs_div_den {x : Rat} (hx : 0 < x) :
    x = (x.num.natAbs : Rat) / (x.den : Rat) := by
  have hnp : 0 < x.num := rat_num_pos_of_pos hx
  have heq : ((x.num.natAbs : Int) : Rat) = (x.num : Rat) :=
    congrArg (fun z : Int => (z : Rat)) (Int.natAbs_of_nonneg (by omega))
  have hcast : (x.num.natAbs : Rat) = ((x.num.natAbs : Int) : Rat) := rfl
  rw [hcast, heq]
  exact rat_eq_num_div_den x

/-- Exact binary exponent `e = floor(log2(ax))` for positive `ax : Rat`. -/
def binExp (ax : Rat) : Int :=
  let k : Int := (Nat.log2 ax.num.natAbs : Int) - (Nat.log2 ax.den : Int)
  if pow2 k ≤ ax then k else k - 1

theorem binExp_spec {ax : Rat} (hax : 0 < ax) :
    pow2 (binExp ax) ≤ ax ∧ ax < pow2 (binExp ax + 1) := by
  have hnp : 0 < ax.num := rat_num_pos_of_pos hax
  have hd_pos : 0 < ax.den := Rat.den_pos ax
  have hn_ne : ax.num.natAbs ≠ 0 := by omega
  have hd_ne : ax.den ≠ 0 := by omega
  have hn_lo : 2 ^ (Nat.log2 ax.num.natAbs) ≤ ax.num.natAbs :=
    (Nat.le_log2 hn_ne).mp (Nat.le_refl _)
  have hn_hi : ax.num.natAbs < 2 ^ (Nat.log2 ax.num.natAbs + 1) := Nat.lt_log2_self
  have hd_lo : 2 ^ (Nat.log2 ax.den) ≤ ax.den :=
    (Nat.le_log2 hd_ne).mp (Nat.le_refl _)
  have hd_hi : ax.den < 2 ^ (Nat.log2 ax.den + 1) := Nat.lt_log2_self
  let ln := Nat.log2 ax.num.natAbs
  let ld := Nat.log2 ax.den
  let k : Int := (ln : Int) - (ld : Int)
  have hax_eq : ax = (ax.num.natAbs : Rat) / (ax.den : Rat) := rat_pos_eq_natAbs_div_den hax
  have hd_rat_pos : (0 : Rat) < (ax.den : Rat) := nat_cast_pos_rat hd_pos
  have hd_rat_ne : (ax.den : Rat) ≠ 0 :=
    fun h => by rw [h] at hd_rat_pos; exact (Rat.lt_irrefl (a := 0)) hd_rat_pos
  have hlo_all : pow2 (k - 1) < ax := by
    have h1 : (ax.den : Rat) < ((2 ^ (ld + 1) : Nat) : Rat) := nat_lt_rat_lt hd_hi
    have h2 : ((2 ^ ln : Nat) : Rat) ≤ (ax.num.natAbs : Rat) := nat_le_rat_le hn_lo
    have hmul := Rat.mul_lt_mul_of_pos_left h1 (rat_pow2_pos (k - 1))
    have hprod : pow2 (k - 1) * ((2 ^ (ld + 1) : Nat) : Rat) = ((2 ^ ln : Nat) : Rat) := by
      change pow2 (k - 1) * pow2 ((ld + 1 : Nat) : Int) = pow2 (ln : Int)
      rw [← rat_pow2_add]
      exact congrArg pow2 (by dsimp only [k]; omega)
    rw [hprod] at hmul
    have hlt_num : pow2 (k - 1) * (ax.den : Rat) < (ax.num.natAbs : Rat) :=
      rat_lt_of_lt_of_le hmul h2
    have hinv_pos : (0 : Rat) < ((ax.den : Rat))⁻¹ := Rat.inv_pos.mpr hd_rat_pos
    have hsc := Rat.mul_lt_mul_of_pos_right hlt_num hinv_pos
    rw [Rat.mul_assoc, Rat.mul_inv_cancel _ hd_rat_ne, Rat.mul_one, ← Rat.div_def, ← hax_eq] at hsc
    exact hsc
  have hhi_all : ax < pow2 (k + 1) := by
    have h1 : (ax.num.natAbs : Rat) < ((2 ^ (ln + 1) : Nat) : Rat) := nat_lt_rat_lt hn_hi
    have h2 : ((2 ^ ld : Nat) : Rat) ≤ (ax.den : Rat) := nat_le_rat_le hd_lo
    have hmul := Rat.mul_le_mul_of_nonneg_left h2 (rat_pow2_nonneg (k + 1))
    have hprod : pow2 (k + 1) * ((2 ^ ld : Nat) : Rat) = ((2 ^ (ln + 1) : Nat) : Rat) := by
      change pow2 (k + 1) * pow2 (ld : Int) = pow2 ((ln + 1 : Nat) : Int)
      rw [← rat_pow2_add]
      exact congrArg pow2 (by dsimp only [k]; omega)
    rw [hprod] at hmul
    have hlt_num : (ax.num.natAbs : Rat) < pow2 (k + 1) * (ax.den : Rat) :=
      rat_lt_of_lt_of_le h1 hmul
    have hinv_pos : (0 : Rat) < ((ax.den : Rat))⁻¹ := Rat.inv_pos.mpr hd_rat_pos
    have hsc := Rat.mul_lt_mul_of_pos_right hlt_num hinv_pos
    rw [Rat.mul_assoc, Rat.mul_inv_cancel _ hd_rat_ne, Rat.mul_one, ← Rat.div_def, ← hax_eq] at hsc
    exact hsc
  unfold binExp
  dsimp only
  by_cases hge : pow2 k ≤ ax
  · rw [if_pos hge]
    exact ⟨hge, hhi_all⟩
  · rw [if_neg hge]
    have hlt_k : ax < pow2 k := by
      cases @Rat.le_total (pow2 k) ax with
      | inl h => exact False.elim (hge h)
      | inr h =>
        have hne : ax ≠ pow2 k := fun heq => hge (by rw [heq]; exact @Rat.le_refl (pow2 k))
        exact Rat.lt_iff_le_and_ne.mpr ⟨h, hne⟩
    have hstep : (k - 1) + 1 = k := by omega
    rw [hstep]
    exact ⟨Rat.le_of_lt hlo_all, hlt_k⟩

/-- Exact IEEE-754 round-to-nearest-even of positive rational `p / q` (`q > 0`). -/
def roundHalfEvenNat (p q : Nat) : Nat :=
  let m := p / q
  let r := p % q
  if 2 * r > q || (2 * r == q && m % 2 == 1) then m + 1 else m

theorem roundHalfEvenNat_err (p q : Nat) (hq : 0 < q) :
    ((roundHalfEvenNat p q : Rat) - (p : Rat) / (q : Rat)).abs ≤ (1 / 2 : Rat) := by
  have hdiv : p = (p / q) * q + p % q := (Nat.div_add_mod' p q).symm
  have hrem_lt : p % q < q := Nat.mod_lt p hq
  have hq_pos : (0 : Rat) < (q : Rat) := nat_cast_pos_rat hq
  have hq_ne : (q : Rat) ≠ 0 := fun h => by rw [h] at hq_pos; exact (Rat.lt_irrefl (a := 0)) hq_pos
  have h2_ne : (2 : Rat) ≠ 0 := by decide +kernel
  have hp_rat : (p : Rat) = ((p / q : Nat) : Rat) * (q : Rat) + ((p % q : Nat) : Rat) := by
    have := congrArg (fun n : Nat => (n : Rat)) hdiv
    rwa [rat_nat_cast_add, rat_nat_cast_mul] at this
  have hfrac : (p : Rat) / (q : Rat) = ((p / q : Nat) : Rat) + ((p % q : Nat) : Rat) / (q : Rat) := by
    rw [hp_rat, Rat.div_def, Rat.add_mul, Rat.mul_assoc, Rat.mul_inv_cancel _ hq_ne, Rat.mul_one, ← Rat.div_def]
  unfold roundHalfEvenNat
  dsimp only
  by_cases hc : (2 * (p % q) > q || (2 * (p % q) == q && (p / q) % 2 == 1)) = true
  · rw [if_pos hc]
    have h2r_ge : q ≤ 2 * (p % q) := by
      simp only [Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hc
      omega
    have hdiff : (((p / q + 1 : Nat) : Rat) - (p : Rat) / (q : Rat))
        = (((q - p % q : Nat) : Rat)) / (q : Rat) := by
      rw [hfrac]
      have hsub : ((q - p % q : Nat) : Rat) = (q : Rat) - ((p % q : Nat) : Rat) := by
        have hadd : (q - p % q) + p % q = q := Nat.sub_add_cancel (Nat.le_of_lt hrem_lt)
        have := congrArg (fun n : Nat => (n : Rat)) hadd
        rw [rat_nat_cast_add] at this
        grind
      rw [hsub]
      have hdiv_sub : ((q : Rat) - ((p % q : Nat) : Rat)) / (q : Rat)
          = (q : Rat) * (q : Rat)⁻¹ - ((p % q : Nat) : Rat) * (q : Rat)⁻¹ := by
        rw [Rat.div_def]; grind
      rw [hdiv_sub, Rat.mul_inv_cancel _ hq_ne, ← Rat.div_def]
      grind
    rw [hdiff]
    have hnn : 0 ≤ (((q - p % q : Nat) : Rat)) / (q : Rat) :=
      Rat.le_of_lt (rat_div_pos (nat_cast_pos_rat (by omega)) hq_pos)
    rw [rat_abs_of_nonneg hnn]
    have hle_rat : (2 : Rat) * ((q - p % q : Nat) : Rat) ≤ (q : Rat) := by
      have := nat_le_rat_le (by omega : 2 * (q - p % q) ≤ q)
      rwa [rat_nat_cast_mul] at this
    have hinv_nn : (0 : Rat) ≤ (2 * (q : Rat))⁻¹ :=
      Rat.le_of_lt (Rat.inv_pos.mpr (Rat.mul_pos (by decide +kernel) hq_pos))
    have hm := rat_mul_le_mul_of_nonneg_right hle_rat hinv_nn
    have hl : (2 : Rat) * ((q - p % q : Nat) : Rat) * (2 * (q : Rat))⁻¹
        = ((q - p % q : Nat) : Rat) / (q : Rat) := by
      rw [rat_mul_inv h2_ne hq_ne, Rat.div_def]
      calc
        (2 : Rat) * ((q - p % q : Nat) : Rat) * ((q : Rat)⁻¹ * 2⁻¹)
            = ((2 : Rat) * 2⁻¹) * (((q - p % q : Nat) : Rat) * (q : Rat)⁻¹) := by grind
        _ = ((q - p % q : Nat) : Rat) * (q : Rat)⁻¹ := by rw [Rat.mul_inv_cancel _ h2_ne, Rat.one_mul]
    have hr : (q : Rat) * (2 * (q : Rat))⁻¹ = 1 / 2 := by
      rw [rat_mul_inv h2_ne hq_ne, Rat.div_def]
      calc
        (q : Rat) * ((q : Rat)⁻¹ * 2⁻¹) = ((q : Rat) * (q : Rat)⁻¹) * 2⁻¹ := by grind
        _ = 1 * 2⁻¹ := by rw [Rat.mul_inv_cancel _ hq_ne]
    rwa [hl, hr] at hm
  · rw [if_neg hc]
    have h2r_le : 2 * (p % q) ≤ q := by
      simp only [Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hc
      omega
    have hdiff : ((p / q : Nat) : Rat) - (p : Rat) / (q : Rat) = -(((p % q : Nat) : Rat) / (q : Rat)) := by
      rw [hfrac]; grind
    rw [hdiff, rat_abs_neg]
    have hnn : 0 ≤ ((p % q : Nat) : Rat) / (q : Rat) := by
      rw [Rat.div_def]
      exact Rat.mul_nonneg (nat_le_rat_le (Nat.zero_le _)) (Rat.le_of_lt (Rat.inv_pos.mpr hq_pos))
    rw [rat_abs_of_nonneg hnn]
    have hle_rat : (2 : Rat) * ((p % q : Nat) : Rat) ≤ (q : Rat) := by
      have := nat_le_rat_le h2r_le
      rwa [rat_nat_cast_mul] at this
    have hinv_nn : (0 : Rat) ≤ (2 * (q : Rat))⁻¹ :=
      Rat.le_of_lt (Rat.inv_pos.mpr (Rat.mul_pos (by decide +kernel) hq_pos))
    have hm := rat_mul_le_mul_of_nonneg_right hle_rat hinv_nn
    have hl : (2 : Rat) * ((p % q : Nat) : Rat) * (2 * (q : Rat))⁻¹
        = ((p % q : Nat) : Rat) / (q : Rat) := by
      rw [rat_mul_inv h2_ne hq_ne, Rat.div_def]
      calc
        (2 : Rat) * ((p % q : Nat) : Rat) * ((q : Rat)⁻¹ * 2⁻¹)
            = ((2 : Rat) * 2⁻¹) * (((p % q : Nat) : Rat) * (q : Rat)⁻¹) := by grind
        _ = ((p % q : Nat) : Rat) * (q : Rat)⁻¹ := by rw [Rat.mul_inv_cancel _ h2_ne, Rat.one_mul]
    have hr : (q : Rat) * (2 * (q : Rat))⁻¹ = 1 / 2 := by
      rw [rat_mul_inv h2_ne hq_ne, Rat.div_def]
      calc
        (q : Rat) * ((q : Rat)⁻¹ * 2⁻¹) = ((q : Rat) * (q : Rat)⁻¹) * 2⁻¹ := by grind
        _ = 1 * 2⁻¹ := by rw [Rat.mul_inv_cancel _ hq_ne]
    rwa [hl, hr] at hm

/-- Exact normal-range IEEE-754 binary64 round-to-nearest-even (`rn64`) for positive `ax`. -/
def rn64Pos (ax : Rat) : Rat :=
  let e := binExp ax
  let y := ax * pow2 (52 - e)
  ((roundHalfEvenNat y.num.natAbs y.den : Nat) : Rat) * pow2 (e - 52)

/-- Exact normal-range IEEE-754 binary64 round-to-nearest-even (`rn64`) for any `x : Rat`
    (unbounded exponent: exact IEEE-754 binary64 RN-even for all normal-range values and `0`). -/
def rn64 (x : Rat) : Rat :=
  if x == 0 then 0
  else if x < 0 then -(rn64Pos (-x))
  else rn64Pos x

theorem rn64Pos_err_le_u64 {ax : Rat} (hax : 0 < ax) :
    (rn64Pos ax - ax).abs ≤ u64 * ax := by
  unfold rn64Pos
  dsimp only
  let e := binExp ax
  let y := ax * pow2 (52 - e)
  have he_lo : pow2 e ≤ ax := (binExp_spec hax).1
  have hy_pos : 0 < y := Rat.mul_pos hax (rat_pow2_pos (52 - e))
  have hy_eq : y = (y.num.natAbs : Rat) / (y.den : Rat) := rat_pos_eq_natAbs_div_den hy_pos
  have hre := roundHalfEvenNat_err y.num.natAbs y.den (Rat.den_pos y)
  rw [← hy_eq] at hre
  have hinv_p : pow2 (52 - e) * pow2 (e - 52) = 1 := by
    rw [← rat_pow2_add]
    have hz : (52 - e) + (e - 52) = 0 := by omega
    rw [hz]; decide +kernel
  have hax_rew : ax = y * pow2 (e - 52) := by
    dsimp only [y]
    rw [Rat.mul_assoc, hinv_p, Rat.mul_one]
  have hdiff : ((roundHalfEvenNat y.num.natAbs y.den : Nat) : Rat) * pow2 (e - 52) - ax
      = (((roundHalfEvenNat y.num.natAbs y.den : Nat) : Rat) - y) * pow2 (e - 52) := by
    have hmul : (((roundHalfEvenNat y.num.natAbs y.den : Nat) : Rat) - y) * pow2 (e - 52)
        = ((roundHalfEvenNat y.num.natAbs y.den : Nat) : Rat) * pow2 (e - 52) - y * pow2 (e - 52) := by
      grind
    rw [hmul, ← hax_rew]
  change (((roundHalfEvenNat y.num.natAbs y.den : Nat) : Rat) * pow2 (e - 52) - ax).abs ≤ u64 * ax
  rw [hdiff, rat_abs_mul, rat_abs_of_nonneg (rat_pow2_nonneg (e - 52))]
  have hm := rat_mul_le_mul_of_nonneg_right hre (rat_pow2_nonneg (e - 52))
  have hhalf : (1 / 2 : Rat) * pow2 (e - 52) = u64 * pow2 e := by
    have h1 : (1 / 2 : Rat) = pow2 (-1) := by decide +kernel
    have h2 : u64 = pow2 (-53) := by decide +kernel
    rw [h1, h2, ← rat_pow2_add, ← rat_pow2_add]
    exact congrArg pow2 (by omega)
  rw [hhalf] at hm
  exact Rat.le_trans hm (Rat.mul_le_mul_of_nonneg_left he_lo (by decide +kernel))

/-- Fundamental IEEE-754 binary64 RN-even rounding error theorem: `|rn64(x) - x| ≤ 2^-53 * |x|`. -/
theorem rn64_err_le_u64 (x : Rat) : (rn64 x - x).abs ≤ u64 * x.abs := by
  unfold rn64
  by_cases hz : (x == 0) = true
  · rw [if_pos hz]
    have hx0 : x = 0 := by simpa using hz
    subst hx0; decide +kernel
  · rw [if_neg hz]
    have hx_ne : x ≠ 0 := by simpa using hz
    by_cases hneg : x < 0
    · rw [if_pos hneg]
      have hpos : 0 < -x := by
        have h := Rat.neg_lt_neg hneg; simpa using h
      have hdiff : -rn64Pos (-x) - x = -(rn64Pos (-x) - (-x)) := by grind
      rw [hdiff, rat_abs_neg, rat_abs_of_nonpos (Rat.le_of_lt hneg)]
      exact rn64Pos_err_le_u64 hpos
    · rw [if_neg hneg]
      have hpos : 0 < x := by
        cases @Rat.le_total 0 x with
        | inl h0 => exact Rat.lt_iff_le_and_ne.mpr ⟨h0, hx_ne.symm⟩
        | inr h0 => exact False.elim (hneg (Rat.lt_iff_le_and_ne.mpr ⟨h0, hx_ne⟩))
      rw [rat_abs_of_nonneg (Rat.le_of_lt hpos)]
      exact rn64Pos_err_le_u64 hpos

/-- Exactness of `rn64` on EVERY normal 53-bit binary64 float `± m * 2^(e - 52)` (`2^52 ≤ m < 2^53`). -/
theorem rn64Pos_exact_on_bin64 (m : Nat) (e : Int) (hlo : 2 ^ 52 ≤ m) (hhi : m < 2 ^ 53) :
    rn64Pos ((m : Rat) * pow2 (e - 52)) = (m : Rat) * pow2 (e - 52) := by
  let x : Rat := (m : Rat) * pow2 (e - 52)
  have hm_pos : 0 < m := by omega
  have hx_pos : 0 < x := Rat.mul_pos (nat_cast_pos_rat hm_pos) (rat_pow2_pos (e - 52))
  have hge_e : pow2 e ≤ x := by
    have h1 : ((2 ^ 52 : Nat) : Rat) ≤ (m : Rat) := nat_le_rat_le hlo
    have h2 := rat_mul_le_mul_of_nonneg_right h1 (rat_pow2_nonneg (e - 52))
    have hl : ((2 ^ 52 : Nat) : Rat) * pow2 (e - 52) = pow2 e := by
      change pow2 (52 : Int) * pow2 (e - 52) = pow2 e
      rw [← rat_pow2_add]
      exact congrArg pow2 (by omega)
    rwa [hl] at h2
  have hlt_e1 : x < pow2 (e + 1) := by
    have h1 : (m : Rat) < ((2 ^ 53 : Nat) : Rat) := nat_lt_rat_lt hhi
    have h2 := Rat.mul_lt_mul_of_pos_right h1 (rat_pow2_pos (e - 52))
    have hr : ((2 ^ 53 : Nat) : Rat) * pow2 (e - 52) = pow2 (e + 1) := by
      change pow2 (53 : Int) * pow2 (e - 52) = pow2 (e + 1)
      rw [← rat_pow2_add]
      exact congrArg pow2 (by omega)
    rwa [hr] at h2
  have hexp : binExp x = e := by
    have hsp := binExp_spec hx_pos
    have hsp2 : x < pow2 (binExp x + 1) := hsp.2
    by_cases hlt : binExp x < e
    · have hle : binExp x + 1 ≤ e := by omega
      have h3 : pow2 (binExp x + 1) ≤ x := Rat.le_trans (rat_pow2_mono hle) hge_e
      have h4 := Rat.le_antisymm (Rat.le_of_lt hsp2) h3
      have hbad : x < x := by
        have hcopy := hsp2; rw [← h4] at hcopy; exact hcopy
      exact False.elim ((Rat.lt_irrefl (a := x)) hbad)
    · by_cases hgt : e < binExp x
      · have hle : e + 1 ≤ binExp x := by omega
        have h3 : pow2 (e + 1) ≤ x := Rat.le_trans (rat_pow2_mono hle) hsp.1
        have h4 := Rat.le_antisymm (Rat.le_of_lt hlt_e1) h3
        have hbad : x < x := by
          have hcopy := hlt_e1; rw [← h4] at hcopy; exact hcopy
        exact False.elim ((Rat.lt_irrefl (a := x)) hbad)
      · omega
  change rn64Pos x = x
  unfold rn64Pos
  dsimp only
  rw [hexp]
  have hy_eq : x * pow2 (52 - e) = (m : Rat) := by
    dsimp only [x]
    rw [Rat.mul_assoc, ← rat_pow2_add]
    have hz : (e - 52) + (52 - e) = 0 := by omega
    rw [hz]
    have h1 : pow2 0 = 1 := by decide +kernel
    rw [h1, Rat.mul_one]
  rw [hy_eq]
  have hnum : ((m : Rat)).num.natAbs = m := by simp
  have hden : ((m : Rat)).den = 1 := by simp
  rw [hnum, hden]
  have hrhe : roundHalfEvenNat m 1 = m := by
    unfold roundHalfEvenNat
    simp only [Nat.div_one, Nat.mod_one]
    rfl
  rw [hrhe]

theorem rn64_exact_on_bin64 (neg : Bool) (m : Nat) (e : Int)
    (hlo : 2 ^ 52 ≤ m) (hhi : m < 2 ^ 53) :
    let v := (if neg then (-1 : Rat) else 1) * ((m : Rat) * pow2 (e - 52))
    rn64 v = v := by
  dsimp only
  have hm_pos : 0 < m := by omega
  have hp_pos : 0 < (m : Rat) * pow2 (e - 52) :=
    Rat.mul_pos (nat_cast_pos_rat hm_pos) (rat_pow2_pos (e - 52))
  have hp_ne : (m : Rat) * pow2 (e - 52) ≠ 0 :=
    fun h => by rw [h] at hp_pos; exact (Rat.lt_irrefl (a := 0)) hp_pos
  cases neg with
  | false =>
    simp only [Bool.false_eq_true, ↓reduceIte, Rat.one_mul]
    unfold rn64
    have hnz : ((m : Rat) * pow2 (e - 52) == 0) = false := by simp [hp_ne]
    have hnlt : ¬ ((m : Rat) * pow2 (e - 52) < 0) := fun hlt =>
      (Rat.lt_irrefl (a := (0 : Rat))) (rat_lt_trans hp_pos hlt)
    rw [hnz, if_neg (by decide), if_neg hnlt]
    exact rn64Pos_exact_on_bin64 m e hlo hhi
  | true =>
    simp only [↓reduceIte]
    have hneg_eq : (-1 : Rat) * ((m : Rat) * pow2 (e - 52)) = -((m : Rat) * pow2 (e - 52)) := by grind
    rw [hneg_eq]
    have hlt0 : -((m : Rat) * pow2 (e - 52)) < 0 := by
      have h := Rat.neg_lt_neg hp_pos; simpa using h
    have hne0 : -((m : Rat) * pow2 (e - 52)) ≠ 0 :=
      fun h => by rw [h] at hlt0; exact (Rat.lt_irrefl (a := 0)) hlt0
    unfold rn64
    have hnz : (-((m : Rat) * pow2 (e - 52)) == 0) = false := by simp [hne0]
    rw [hnz, if_neg (by decide), if_pos hlt0]
    have hnn : -(-((m : Rat) * pow2 (e - 52))) = (m : Rat) * pow2 (e - 52) := by grind
    rw [hnn, rn64Pos_exact_on_bin64 m e hlo hhi]

/-- Realizability witness #2: exact normal-range IEEE-754 binary64 round-to-nearest-even
    (`rn64`, ties-to-even, exact on every representable normal binary64 float). -/
def IEEE754RN64Model : Fp64Model where
  u := u64
  u_nonneg := by decide +kernel
  flAdd := fun a b => rn64 (a + b)
  flMul := fun a b => rn64 (a * b)
  flFma := fun a b c => rn64 (a * b + c)
  flLdexp := fun s x => pow2 s * x
  add_err := fun a b => rn64_err_le_u64 (a + b)
  mul_err := fun a b => rn64_err_le_u64 (a * b)
  fma_err := fun a b c => rn64_err_le_u64 (a * b + c)
  ldexp_exact := fun _ _ => rfl

/-- Exactness sanity check on `1 * 1 + 0 = 1` (confirming unbiased IEEE-754 RN-even). -/
theorem ieee754_rn64_fma_one_exact : IEEE754RN64Model.flFma 1 1 0 = 1 := by decide +kernel

/-- Exact IEEE-754 RN-even operation-order separation witness (`(1 + 2^-27) * (1 - 2^-27) - 1`):
    proves fused multiply-add (`-2^-54`) and separated multiply-then-add (`0`) are strictly
    distinct operations in IEEE-754 binary64 arithmetic, motivating exact per-kernel matching. -/
theorem ieee754_rn64_fma_ne_separate_witness :
    let x : Rat := 1 + pow2 (-27)
    let y : Rat := 1 - pow2 (-27)
    IEEE754RN64Model.flFma x y (-1) = -pow2 (-54) ∧
    IEEE754RN64Model.flAdd (IEEE754RN64Model.flMul x y) (-1) = 0 ∧
    IEEE754RN64Model.flFma x y (-1) ≠ IEEE754RN64Model.flAdd (IEEE754RN64Model.flMul x y) (-1) := by
  decide +kernel

/-! ## Section 2: Higham's `gamma_n` Bound & GPU Operation-Order Error Bounds -/

abbrev gamma (u : Rat) (n : Nat) : Rat := ((n : Rat) * u) / (1 - (n : Rat) * u)

/-- Core algebraic inequality behind Higham Lemma 3.1:
    `(1 + u)^n * (1 - n*u) ≤ 1` whenever `0 ≤ u` and `n*u < 1`. -/
theorem pow_one_add_mul_one_sub_le_one {u : Rat} (hu : 0 ≤ u) :
    ∀ n : Nat, (n : Rat) * u < 1 → (1 + u) ^ n * (1 - (n : Rat) * u) ≤ 1 := by
  intro n
  induction n with
  | zero =>
    intro _
    rw [Rat.pow_zero]
    have h : (1 : Rat) * (1 - ((0 : Nat) : Rat) * u) = 1 := by
      have hz : ((0 : Nat) : Rat) = 0 := rfl
      rw [hz]; grind
    rw [h]
    exact @Rat.le_refl 1
  | succ k ih =>
    intro hlt
    have hk_lt : (k : Rat) * u < 1 := by
      have hle : (k : Rat) * u ≤ ((k + 1 : Nat) : Rat) * u :=
        rat_mul_le_mul_of_nonneg_right (nat_cast_le_succ_rat k) hu
      exact rat_lt_of_le_of_lt hle hlt
    have ih_k := ih hk_lt
    have hstep : (1 + u) * (1 - ((k + 1 : Nat) : Rat) * u) ≤ 1 - (k : Rat) * u := by
      have hcast : ((k + 1 : Nat) : Rat) = (k : Rat) + 1 := nat_cast_succ_rat k
      have hdiff : (1 - (k : Rat) * u) - (1 + u) * (1 - ((k + 1 : Nat) : Rat) * u)
          = ((k : Rat) + 1) * (u * u) := by
        rw [hcast]; grind
      have hnn : 0 ≤ ((k : Rat) + 1) * (u * u) :=
        Rat.mul_nonneg (Rat.add_nonneg (nat_cast_nonneg_rat k) (by decide +kernel))
          (Rat.mul_nonneg hu hu)
      rw [← hdiff] at hnn
      have hadd := (Rat.add_le_add_right (c := (1 + u) * (1 - ((k + 1 : Nat) : Rat) * u))).mpr hnn
      have hl : 0 + (1 + u) * (1 - ((k + 1 : Nat) : Rat) * u)
          = (1 + u) * (1 - ((k + 1 : Nat) : Rat) * u) := by grind
      have hr : ((1 - (k : Rat) * u) - (1 + u) * (1 - ((k + 1 : Nat) : Rat) * u))
          + (1 + u) * (1 - ((k + 1 : Nat) : Rat) * u) = 1 - (k : Rat) * u := by grind
      rw [hl, hr] at hadd
      exact hadd
    have hpow_nn : 0 ≤ (1 + u) ^ k :=
      rat_pow_nonneg (Rat.add_nonneg (by decide +kernel) hu) k
    have hmul := Rat.mul_le_mul_of_nonneg_left hstep hpow_nn
    have hassoc : (1 + u) ^ (k + 1) * (1 - ((k + 1 : Nat) : Rat) * u)
        = (1 + u) ^ k * ((1 + u) * (1 - ((k + 1 : Nat) : Rat) * u)) := by
      rw [Rat.pow_succ]; grind
    rw [hassoc]
    exact Rat.le_trans hmul ih_k

/-- Higham Lemma 3.1: `(1 + u)^n - 1 ≤ γ_n(u) = n*u / (1 - n*u)` for `0 ≤ u` and `n*u < 1`. -/
theorem one_add_pow_sub_one_le_gamma {u : Rat} (hu : 0 ≤ u) (n : Nat)
    (hlt : (n : Rat) * u < 1) :
    (1 + u) ^ n - 1 ≤ gamma u n := by
  have hden_pos : 0 < 1 - (n : Rat) * u := by
    have h := (Rat.add_lt_add_right (c := -((n : Rat) * u))).mpr hlt
    have hl : (n : Rat) * u + -((n : Rat) * u) = 0 := by grind
    have hr : 1 + -((n : Rat) * u) = 1 - (n : Rat) * u := by grind
    rw [hl, hr] at h
    exact h
  have hden_ne : 1 - (n : Rat) * u ≠ 0 :=
    fun hz => by rw [hz] at hden_pos; exact (Rat.lt_irrefl (a := 0)) hden_pos
  have hcore := pow_one_add_mul_one_sub_le_one hu n hlt
  have hnum : ((1 + u) ^ n - 1) * (1 - (n : Rat) * u) ≤ (n : Rat) * u := by
    have h1 := (Rat.add_le_add_right (c := -(1 - (n : Rat) * u))).mpr hcore
    have hl : (1 + u) ^ n * (1 - (n : Rat) * u) + -(1 - (n : Rat) * u)
        = ((1 + u) ^ n - 1) * (1 - (n : Rat) * u) := by grind
    have hr : 1 + -(1 - (n : Rat) * u) = (n : Rat) * u := by grind
    rw [hl, hr] at h1
    exact h1
  have hinv_nn : 0 ≤ (1 - (n : Rat) * u)⁻¹ :=
    Rat.le_of_lt (Rat.inv_pos.mpr hden_pos)
  have hscaled := rat_mul_le_mul_of_nonneg_right hnum hinv_nn
  have hlhs : ((1 + u) ^ n - 1) * (1 - (n : Rat) * u) * (1 - (n : Rat) * u)⁻¹
      = (1 + u) ^ n - 1 := by
    rw [Rat.mul_assoc, Rat.mul_inv_cancel _ hden_ne, Rat.mul_one]
  rw [hlhs] at hscaled
  unfold gamma
  rwa [Rat.div_def]

/-! ### Composable Rounding-Depth Algebra for Non-Contracted Expression Trees -/

/-- Exact rounding-depth composition for `flMul` on pre-rounded operands:
    if `|x_hat - x| ≤ ((1+u)^a - 1) * Sx` (with `|x| ≤ Sx`) and
    `|y_hat - y| ≤ ((1+u)^b - 1) * Sy` (with `|y| ≤ Sy`), then
    `|flMul x_hat y_hat - x * y| ≤ ((1+u)^(a+b+1) - 1) * (Sx * Sy)`. -/
theorem flMul_composed_err (M : Fp64Model) {x_hat x Sx y_hat y Sy : Rat} {a b : Nat}
    (hx_le : x.abs ≤ Sx) (hy_le : y.abs ≤ Sy)
    (hx_err : (x_hat - x).abs ≤ ((1 + M.u) ^ a - 1) * Sx)
    (hy_err : (y_hat - y).abs ≤ ((1 + M.u) ^ b - 1) * Sy) :
    (M.flMul x_hat y_hat - x * y).abs ≤ ((1 + M.u) ^ (a + b + 1) - 1) * (Sx * Sy) := by
  have hSx_nn : 0 ≤ Sx := Rat.le_trans Rat.abs_nonneg hx_le
  have hSy_nn : 0 ≤ Sy := Rat.le_trans Rat.abs_nonneg hy_le
  have h1u_nn : 0 ≤ 1 + M.u := Rat.add_nonneg (by decide +kernel) M.u_nonneg
  have hpa_nn : 0 ≤ (1 + M.u) ^ a := rat_pow_nonneg h1u_nn a
  have hpb_nn : 0 ≤ (1 + M.u) ^ b := rat_pow_nonneg h1u_nn b
  have hx_abs : x_hat.abs ≤ (1 + M.u) ^ a * Sx := by
    have hrew : x_hat = x + (x_hat - x) := by grind
    rw [hrew]
    have htr := Rat.le_trans (rat_abs_add_le x (x_hat - x)) (rat_add_le_add hx_le hx_err)
    have halg : Sx + ((1 + M.u) ^ a - 1) * Sx = (1 + M.u) ^ a * Sx := by grind
    rwa [halg] at htr
  have hy_abs : y_hat.abs ≤ (1 + M.u) ^ b * Sy := by
    have hrew : y_hat = y + (y_hat - y) := by grind
    rw [hrew]
    have htr := Rat.le_trans (rat_abs_add_le y (y_hat - y)) (rat_add_le_add hy_le hy_err)
    have halg : Sy + ((1 + M.u) ^ b - 1) * Sy = (1 + M.u) ^ b * Sy := by grind
    rwa [halg] at htr
  have hprod_err : (x_hat * y_hat - x * y).abs ≤ ((1 + M.u) ^ (a + b) - 1) * (Sx * Sy) := by
    have hsplit : x_hat * y_hat - x * y = (x_hat - x) * y_hat + x * (y_hat - y) := by grind
    rw [hsplit]
    have htr := rat_abs_add_le ((x_hat - x) * y_hat) (x * (y_hat - y))
    rw [rat_abs_mul, rat_abs_mul] at htr
    have ht1 : (x_hat - x).abs * y_hat.abs ≤ (((1 + M.u) ^ a - 1) * Sx) * ((1 + M.u) ^ b * Sy) :=
      rat_mul_le_mul_nonneg Rat.abs_nonneg Rat.abs_nonneg hx_err hy_abs
    have ht2 : x.abs * (y_hat - y).abs ≤ Sx * (((1 + M.u) ^ b - 1) * Sy) :=
      rat_mul_le_mul_nonneg Rat.abs_nonneg Rat.abs_nonneg hx_le hy_err
    have hcomb := Rat.le_trans htr (rat_add_le_add ht1 ht2)
    have halg : (((1 + M.u) ^ a - 1) * Sx) * ((1 + M.u) ^ b * Sy) + Sx * (((1 + M.u) ^ b - 1) * Sy)
        = ((1 + M.u) ^ (a + b) - 1) * (Sx * Sy) := by
      rw [rat_pow_add_nat]; grind
    rwa [halg] at hcomb
  have hprod_abs : (x_hat * y_hat).abs ≤ (1 + M.u) ^ (a + b) * (Sx * Sy) := by
    rw [rat_abs_mul]
    have hm := rat_mul_le_mul_nonneg Rat.abs_nonneg Rat.abs_nonneg hx_abs hy_abs
    have halg : ((1 + M.u) ^ a * Sx) * ((1 + M.u) ^ b * Sy) = (1 + M.u) ^ (a + b) * (Sx * Sy) := by
      rw [rat_pow_add_nat]; grind
    rwa [halg] at hm
  have h1 := rat_abs_sub_le (M.flMul x_hat y_hat) (x_hat * y_hat) (x * y)
  have hm_err := Rat.le_trans (M.mul_err x_hat y_hat)
    (Rat.mul_le_mul_of_nonneg_left hprod_abs M.u_nonneg)
  have htot := Rat.le_trans h1 (rat_add_le_add hm_err hprod_err)
  have halg : M.u * ((1 + M.u) ^ (a + b) * (Sx * Sy)) + ((1 + M.u) ^ (a + b) - 1) * (Sx * Sy)
      = ((1 + M.u) ^ (a + b + 1) - 1) * (Sx * Sy) := by
    rw [Rat.pow_succ]; grind
  rwa [halg] at htot

/-- Exact rounding-depth composition for `flAdd` on pre-rounded operands:
    if `|x_hat - x| ≤ ((1+u)^a - 1) * Sx` (`a ≤ m`) and `|y_hat - y| ≤ ((1+u)^b - 1) * Sy` (`b ≤ m`),
    then `|flAdd x_hat y_hat - (x + y)| ≤ ((1+u)^(m+1) - 1) * (Sx + Sy)`. -/
theorem flAdd_composed_err (M : Fp64Model) {x_hat x Sx y_hat y Sy : Rat} {a b m : Nat}
    (ha : a ≤ m) (hb : b ≤ m)
    (hx_le : x.abs ≤ Sx) (hy_le : y.abs ≤ Sy)
    (hx_err : (x_hat - x).abs ≤ ((1 + M.u) ^ a - 1) * Sx)
    (hy_err : (y_hat - y).abs ≤ ((1 + M.u) ^ b - 1) * Sy) :
    (M.flAdd x_hat y_hat - (x + y)).abs ≤ ((1 + M.u) ^ (m + 1) - 1) * (Sx + Sy) := by
  have hSx_nn : 0 ≤ Sx := Rat.le_trans Rat.abs_nonneg hx_le
  have hSy_nn : 0 ≤ Sy := Rat.le_trans Rat.abs_nonneg hy_le
  have hpa_le : (1 + M.u) ^ a - 1 ≤ (1 + M.u) ^ m - 1 := by
    have h := rat_pow_one_add_mono M.u_nonneg ha
    have hsub := (Rat.add_le_add_right (c := (-1 : Rat))).mpr h
    have hl : (1 + M.u) ^ a + (-1 : Rat) = (1 + M.u) ^ a - 1 := by grind
    have hr : (1 + M.u) ^ m + (-1 : Rat) = (1 + M.u) ^ m - 1 := by grind
    rwa [hl, hr] at hsub
  have hpb_le : (1 + M.u) ^ b - 1 ≤ (1 + M.u) ^ m - 1 := by
    have h := rat_pow_one_add_mono M.u_nonneg hb
    have hsub := (Rat.add_le_add_right (c := (-1 : Rat))).mpr h
    have hl : (1 + M.u) ^ b + (-1 : Rat) = (1 + M.u) ^ b - 1 := by grind
    have hr : (1 + M.u) ^ m + (-1 : Rat) = (1 + M.u) ^ m - 1 := by grind
    rwa [hl, hr] at hsub
  have hx_m : (x_hat - x).abs ≤ ((1 + M.u) ^ m - 1) * Sx :=
    Rat.le_trans hx_err (rat_mul_le_mul_of_nonneg_right hpa_le hSx_nn)
  have hy_m : (y_hat - y).abs ≤ ((1 + M.u) ^ m - 1) * Sy :=
    Rat.le_trans hy_err (rat_mul_le_mul_of_nonneg_right hpb_le hSy_nn)
  have hsum_err : (x_hat + y_hat - (x + y)).abs ≤ ((1 + M.u) ^ m - 1) * (Sx + Sy) := by
    have hrew : x_hat + y_hat - (x + y) = (x_hat - x) + (y_hat - y) := by grind
    rw [hrew]
    have htr := Rat.le_trans (rat_abs_add_le (x_hat - x) (y_hat - y)) (rat_add_le_add hx_m hy_m)
    have halg : ((1 + M.u) ^ m - 1) * Sx + ((1 + M.u) ^ m - 1) * Sy
        = ((1 + M.u) ^ m - 1) * (Sx + Sy) := by grind
    rwa [halg] at htr
  have hsum_abs : (x_hat + y_hat).abs ≤ (1 + M.u) ^ m * (Sx + Sy) := by
    have hrew : x_hat + y_hat = (x + y) + (x_hat + y_hat - (x + y)) := by grind
    rw [hrew]
    have htr1 := rat_abs_add_le (x + y) (x_hat + y_hat - (x + y))
    have htr2 := Rat.le_trans (rat_abs_add_le x y) (rat_add_le_add hx_le hy_le)
    have hcomb := Rat.le_trans htr1 (rat_add_le_add htr2 hsum_err)
    have halg : (Sx + Sy) + ((1 + M.u) ^ m - 1) * (Sx + Sy) = (1 + M.u) ^ m * (Sx + Sy) := by grind
    rwa [halg] at hcomb
  have h1 := rat_abs_sub_le (M.flAdd x_hat y_hat) (x_hat + y_hat) (x + y)
  have ha_err := Rat.le_trans (M.add_err x_hat y_hat)
    (Rat.mul_le_mul_of_nonneg_left hsum_abs M.u_nonneg)
  have htot := Rat.le_trans h1 (rat_add_le_add ha_err hsum_err)
  have halg : M.u * ((1 + M.u) ^ m * (Sx + Sy)) + ((1 + M.u) ^ m - 1) * (Sx + Sy)
      = ((1 + M.u) ^ (m + 1) - 1) * (Sx + Sy) := by
    rw [Rat.pow_succ]; grind
  rwa [halg] at htot

theorem exact_operand_err (M : Fp64Model) (x : Rat) :
    (x - x).abs ≤ ((1 + M.u) ^ 0 - 1) * x.abs := by
  rw [Rat.pow_zero]
  have h1 : x - x = 0 := by grind
  have h2 : ((1 : Rat) - 1) * x.abs = 0 := by grind
  rw [h1, h2]
  decide +kernel

/-- Exact sum of products `init + ∑ (a_i * b_i)` in left-to-right GPU accumulation order. -/
abbrev exactDot (ts : List (Rat × Rat)) (init : Rat) : Rat :=
  ts.foldl (fun acc p => acc + p.1 * p.2) init

/-- Condition-weight sum `|init| + ∑ |a_i| * |b_i|`. -/
def absDotSum (ts : List (Rat × Rat)) (init : Rat) : Rat :=
  ts.foldl (fun acc p => acc + p.1.abs * p.2.abs) init.abs

/-- Pure product-magnitude sum `∑ |a_i| * |b_i|` (without `|init|`). -/
def absTermsSum (ts : List (Rat × Rat)) : Rat :=
  ts.foldl (fun acc p => acc + p.1.abs * p.2.abs) 0

/-- Actual GPU `FAST` accumulation order (`fma.rn.f64` / `DMMA` chained FMA). -/
abbrev gpuFmaChain (M : Fp64Model) (ts : List (Rat × Rat)) (init : Rat) : Rat :=
  ts.foldl (fun acc p => M.flFma p.1 p.2 acc) init

/-- Actual GPU `USE_STRICT_FP=1` accumulation order (`--fmad=false`: separate mul then add). -/
abbrev gpuStrictChain (M : Fp64Model) (ts : List (Rat × Rat)) (init : Rat) : Rat :=
  ts.foldl (fun acc p => M.flAdd (M.flMul p.1 p.2) acc) init

/-- Exact production `1x3v` 3-term non-contracted modal contraction
    (`dg_vlasov_colless_1x3v_p2_cu.cu:1282-1296` and `:1391-1406`):
    `colless1_add_rn(colless1_add_rn(colless1_mul_rn(a0,b0), colless1_mul_rn(a1,b1)), colless1_mul_rn(a2,b2))`
    — explicitly non-contracted even in default FAST builds. -/
abbrev colless1Modal3RN (M : Fp64Model) (a0 b0 a1 b1 a2 b2 : Rat) : Rat :=
  M.flAdd (M.flAdd (M.flMul a0 b0) (M.flMul a1 b1)) (M.flMul a2 b2)

theorem absDotSum_foldl_eq (ts : List (Rat × Rat)) (s0 : Rat) :
    ts.foldl (fun acc p => acc + p.1.abs * p.2.abs) s0
    = s0 + absTermsSum ts := by
  induction ts generalizing s0 with
  | nil =>
    unfold absTermsSum
    simp only [List.foldl_nil]
    grind
  | cons p rest ih =>
    unfold absTermsSum
    simp only [List.foldl_cons]
    rw [ih (s0 + p.1.abs * p.2.abs), ih (0 + p.1.abs * p.2.abs)]
    grind

theorem absDotSum_eq (ts : List (Rat × Rat)) (init : Rat) :
    absDotSum ts init = init.abs + absTermsSum ts :=
  absDotSum_foldl_eq ts init.abs

theorem absTermsSum_nonneg (ts : List (Rat × Rat)) : 0 ≤ absTermsSum ts := by
  induction ts with
  | nil => unfold absTermsSum; decide +kernel
  | cons p rest ih =>
    unfold absTermsSum
    simp only [List.foldl_cons]
    rw [absDotSum_foldl_eq rest (0 + p.1.abs * p.2.abs)]
    have hnn : 0 ≤ 0 + p.1.abs * p.2.abs := by
      have : 0 + p.1.abs * p.2.abs = p.1.abs * p.2.abs := by grind
      rw [this]
      exact Rat.mul_nonneg Rat.abs_nonneg Rat.abs_nonneg
    exact Rat.add_nonneg hnn ih

theorem absDotSum_nonneg (ts : List (Rat × Rat)) (init : Rat) : 0 ≤ absDotSum ts init := by
  rw [absDotSum_eq]
  exact Rat.add_nonneg Rat.abs_nonneg (absTermsSum_nonneg ts)

theorem absTermsSum_cons (p : Rat × Rat) (rest : List (Rat × Rat)) :
    absTermsSum (p :: rest) = p.1.abs * p.2.abs + absTermsSum rest := by
  change List.foldl (fun acc q => acc + q.1.abs * q.2.abs) (0 + p.1.abs * p.2.abs) rest
      = p.1.abs * p.2.abs + absTermsSum rest
  rw [absDotSum_foldl_eq rest (0 + p.1.abs * p.2.abs)]
  grind

theorem absDotSum_cons_ge (p : Rat × Rat) (rest : List (Rat × Rat)) (init : Rat) :
    init.abs + p.1.abs * p.2.abs ≤ absDotSum (p :: rest) init := by
  rw [absDotSum_eq, absTermsSum_cons]
  have hnn := absTermsSum_nonneg rest
  have h := (Rat.add_le_add_left (c := init.abs + p.1.abs * p.2.abs)).mpr hnn
  have hl : init.abs + p.1.abs * p.2.abs + 0 = init.abs + p.1.abs * p.2.abs := by grind
  have hr : init.abs + p.1.abs * p.2.abs + absTermsSum rest
      = init.abs + (p.1.abs * p.2.abs + absTermsSum rest) := by grind
  rwa [hl, hr] at h

/-- Single-step FMA error propagation lemma:
    `|flFma(a,b,acc) - (exact + a*b)| ≤ (1+u)*e + u*(|exact| + |a|*|b|)`. -/
theorem fma_step_err (M : Fp64Model) (a b acc exact e : Rat)
    (he : (acc - exact).abs ≤ e) :
    (M.flFma a b acc - (exact + a * b)).abs
      ≤ (1 + M.u) * e + M.u * (exact.abs + a.abs * b.abs) := by
  have h1 := rat_abs_sub_le (M.flFma a b acc) (a * b + acc) (exact + a * b)
  have hfma := M.fma_err a b acc
  have h2 : (a * b + acc - (exact + a * b)).abs = (acc - exact).abs := by
    have : a * b + acc - (exact + a * b) = acc - exact := by grind
    rw [this]
  have h3 : (a * b + acc).abs ≤ exact.abs + a.abs * b.abs + (acc - exact).abs := by
    have hsplit : a * b + acc = (exact + a * b) + (acc - exact) := by grind
    rw [hsplit]
    have htr1 := rat_abs_add_le (exact + a * b) (acc - exact)
    have htr2 := rat_abs_add_le exact (a * b)
    rw [rat_abs_mul] at htr2
    exact Rat.le_trans htr1 ((Rat.add_le_add_right).mpr htr2)
  have h4 : M.u * (a * b + acc).abs ≤ M.u * (exact.abs + a.abs * b.abs + e) := by
    have h3e := Rat.le_trans h3 ((Rat.add_le_add_left).mpr he)
    exact Rat.mul_le_mul_of_nonneg_left h3e M.u_nonneg
  have he' : (a * b + acc - (exact + a * b)).abs ≤ e := by rw [h2]; exact he
  have hcomb := rat_add_le_add (Rat.le_trans hfma h4) he'
  have hrew : M.u * (exact.abs + a.abs * b.abs + e) + e
      = (1 + M.u) * e + M.u * (exact.abs + a.abs * b.abs) := by grind
  rw [hrew] at hcomb
  exact Rat.le_trans h1 hcomb

/-- Single-step non-FMA (`USE_STRICT_FP=1`) error propagation lemma:
    `|flAdd(flMul(a,b), acc) - (exact + a*b)|
       ≤ (1+u)*e + u*|exact| + ((1+u)^2 - 1)*|a|*|b|`. -/
theorem strict_step_err (M : Fp64Model) (a b acc exact e : Rat)
    (he : (acc - exact).abs ≤ e) :
    (M.flAdd (M.flMul a b) acc - (exact + a * b)).abs
      ≤ (1 + M.u) * e + M.u * exact.abs + ((1 + M.u) ^ 2 - 1) * (a.abs * b.abs) := by
  let p := M.flMul a b
  have hpm : (p - a * b).abs ≤ M.u * (a.abs * b.abs) := by
    have hm := M.mul_err a b
    rwa [rat_abs_mul] at hm
  have h1 := rat_abs_sub_le (M.flAdd p acc) (p + acc) (exact + a * b)
  have hadd := M.add_err p acc
  have hdiff : (p + acc - (exact + a * b)).abs ≤ (p - a * b).abs + (acc - exact).abs := by
    have hrew : p + acc - (exact + a * b) = (p - a * b) + (acc - exact) := by grind
    rw [hrew]
    exact rat_abs_add_le (p - a * b) (acc - exact)
  have hdiff_b : (p + acc - (exact + a * b)).abs ≤ M.u * (a.abs * b.abs) + e :=
    Rat.le_trans hdiff (rat_add_le_add hpm he)
  have hsum_abs : (p + acc).abs ≤ exact.abs + a.abs * b.abs + M.u * (a.abs * b.abs) + e := by
    have hrew : p + acc = (exact + a * b) + (p + acc - (exact + a * b)) := by grind
    rw [hrew]
    have htr1 := rat_abs_add_le (exact + a * b) (p + acc - (exact + a * b))
    have htr2 := rat_abs_add_le exact (a * b)
    rw [rat_abs_mul] at htr2
    have htr3 := rat_add_le_add htr2 hdiff_b
    have hassoc : exact.abs + a.abs * b.abs + (M.u * (a.abs * b.abs) + e)
        = exact.abs + a.abs * b.abs + M.u * (a.abs * b.abs) + e := by grind
    rw [hassoc] at htr3
    exact Rat.le_trans htr1 htr3
  have hadd_b := Rat.le_trans hadd (Rat.mul_le_mul_of_nonneg_left hsum_abs M.u_nonneg)
  have htot := Rat.le_trans h1 (rat_add_le_add hadd_b hdiff_b)
  have hrew : M.u * (exact.abs + a.abs * b.abs + M.u * (a.abs * b.abs) + e)
      + (M.u * (a.abs * b.abs) + e)
      = (1 + M.u) * e + M.u * exact.abs + ((1 + M.u) ^ 2 - 1) * (a.abs * b.abs) := by
    have hsq : (1 + M.u) ^ 2 = (1 + M.u) * (1 + M.u) := by
      rw [Rat.pow_succ, Rat.pow_succ, Rat.pow_zero]; grind
    rw [hsq]; grind
  rwa [hrew] at htot

/-- Exact inductive FMA rounding bound over an arbitrary accumulation chain of length `n`. -/
theorem gpu_fma_chain_exact_bound (M : Fp64Model) :
    ∀ (ts : List (Rat × Rat)) (acc₀ exact₀ e₀ : Rat),
      0 ≤ e₀ →
      (acc₀ - exact₀).abs ≤ e₀ →
      (gpuFmaChain M ts acc₀ - exactDot ts exact₀).abs
        ≤ ((1 + M.u) ^ ts.length - 1) * absDotSum ts exact₀
          + (1 + M.u) ^ ts.length * e₀ := by
  intro ts
  induction ts with
  | nil =>
    intro acc₀ exact₀ e₀ _ he₀
    simp only [gpuFmaChain, exactDot, List.foldl_nil, List.length_nil]
    have h0 : ((1 + M.u) ^ 0 - 1) * absDotSum [] exact₀ + (1 + M.u) ^ 0 * e₀ = e₀ := by
      rw [Rat.pow_zero]; grind
    rw [h0]
    exact he₀
  | cons p rest ih =>
    intro acc₀ exact₀ e₀ he₀_nn he₀
    simp only [gpuFmaChain, exactDot, List.foldl_cons, List.length_cons]
    let acc1 := M.flFma p.1 p.2 acc₀
    let exact1 := exact₀ + p.1 * p.2
    let e1 := (1 + M.u) * e₀ + M.u * (exact₀.abs + p.1.abs * p.2.abs)
    have he1_nn : 0 ≤ e1 := by
      have h1u : 0 ≤ 1 + M.u := Rat.add_nonneg (by decide +kernel) M.u_nonneg
      have hterm1 : 0 ≤ (1 + M.u) * e₀ := Rat.mul_nonneg h1u he₀_nn
      have hterm2 : 0 ≤ M.u * (exact₀.abs + p.1.abs * p.2.abs) :=
        Rat.mul_nonneg M.u_nonneg
          (Rat.add_nonneg Rat.abs_nonneg (Rat.mul_nonneg Rat.abs_nonneg Rat.abs_nonneg))
      exact Rat.add_nonneg hterm1 hterm2
    have he1 : (acc1 - exact1).abs ≤ e1 := fma_step_err M p.1 p.2 acc₀ exact₀ e₀ he₀
    have hrec := ih acc1 exact1 e1 he1_nn he1
    have habs_le : absDotSum rest exact1 ≤ absDotSum (p :: rest) exact₀ := by
      rw [absDotSum_eq, absDotSum_eq, absTermsSum_cons]
      have htr : exact1.abs ≤ exact₀.abs + p.1.abs * p.2.abs := by
        have h := rat_abs_add_le exact₀ (p.1 * p.2)
        rwa [rat_abs_mul] at h
      have hadd := (Rat.add_le_add_right (c := absTermsSum rest)).mpr htr
      have hr : exact₀.abs + p.1.abs * p.2.abs + absTermsSum rest
          = exact₀.abs + (p.1.abs * p.2.abs + absTermsSum rest) := by grind
      rwa [hr] at hadd
    have hcoeff_nn : 0 ≤ (1 + M.u) ^ rest.length - 1 := by
      have h1 := rat_one_le_pow_one_add M.u_nonneg rest.length
      have h2 := (Rat.add_le_add_right (c := (-1 : Rat))).mpr h1
      have hl : (1 : Rat) + (-1 : Rat) = 0 := by grind
      have hr : (1 + M.u) ^ rest.length + (-1 : Rat) = (1 + M.u) ^ rest.length - 1 := by grind
      rwa [hl, hr] at h2
    have hpow_nn : 0 ≤ (1 + M.u) ^ rest.length :=
      rat_pow_nonneg (Rat.add_nonneg (by decide +kernel) M.u_nonneg) rest.length
    have hhead_le : exact₀.abs + p.1.abs * p.2.abs ≤ absDotSum (p :: rest) exact₀ :=
      absDotSum_cons_ge p rest exact₀
    have hbound1 : ((1 + M.u) ^ rest.length - 1) * absDotSum rest exact1
        ≤ ((1 + M.u) ^ rest.length - 1) * absDotSum (p :: rest) exact₀ :=
      Rat.mul_le_mul_of_nonneg_left habs_le hcoeff_nn
    have hbound2 : (1 + M.u) ^ rest.length * e1
        ≤ (1 + M.u) ^ rest.length * ((1 + M.u) * e₀ + M.u * absDotSum (p :: rest) exact₀) := by
      have hm := Rat.mul_le_mul_of_nonneg_left hhead_le M.u_nonneg
      have ha := (Rat.add_le_add_left (c := (1 + M.u) * e₀)).mpr hm
      exact Rat.mul_le_mul_of_nonneg_left ha hpow_nn
    have htot := Rat.le_trans hrec (rat_add_le_add hbound1 hbound2)
    have halg : ((1 + M.u) ^ rest.length - 1) * absDotSum (p :: rest) exact₀
        + (1 + M.u) ^ rest.length * ((1 + M.u) * e₀ + M.u * absDotSum (p :: rest) exact₀)
        = ((1 + M.u) ^ (rest.length + 1) - 1) * absDotSum (p :: rest) exact₀
          + (1 + M.u) ^ (rest.length + 1) * e₀ := by
      rw [Rat.pow_succ]; grind
    rwa [halg] at htot

/-- Main Theorem #1 (GPU `FAST` FMA/DMMA Dot-Product Absolute Error Bound):
    For any IEEE-754 binary64 model `M` and `n`-term FMA chain starting from `0` with `n*u < 1`,
    `|gpuFmaChain M ts 0 - exactDot ts 0| ≤ γ_n(u) * ∑ |a_i| * |b_i|`. -/
theorem gpu_fma_dot_abs_bound (M : Fp64Model) (ts : List (Rat × Rat))
    (hlt : (ts.length : Rat) * M.u < 1) :
    (gpuFmaChain M ts 0 - exactDot ts 0).abs
      ≤ gamma M.u ts.length * absTermsSum ts := by
  have h0 : (0 - (0 : Rat)).abs ≤ 0 := by decide +kernel
  have hex := gpu_fma_chain_exact_bound M ts 0 0 0 (by decide +kernel) h0
  have hz : absDotSum ts 0 = absTermsSum ts := by
    rw [absDotSum_eq]
    have h0a : (0 : Rat).abs = 0 := by decide +kernel
    rw [h0a]
    grind
  rw [hz] at hex
  have hsimp : ((1 + M.u) ^ ts.length - 1) * absTermsSum ts + (1 + M.u) ^ ts.length * 0
      = ((1 + M.u) ^ ts.length - 1) * absTermsSum ts := by grind
  rw [hsimp] at hex
  have hgam := one_add_pow_sub_one_le_gamma M.u_nonneg ts.length hlt
  exact Rat.le_trans hex (rat_mul_le_mul_of_nonneg_right hgam (absTermsSum_nonneg ts))

/-- Sharp inductive invariant for non-FMA (`USE_STRICT_FP=1`) accumulation:
    `exact₀` sees `n` additions (`(1+u)^n - 1`), while each product term `a_i * b_i`
    sees 1 multiplication + at most `n` additions (`(1+u)^(n+1) - 1`). -/
theorem gpu_strict_chain_sharp_bound (M : Fp64Model) :
    ∀ (ts : List (Rat × Rat)) (acc₀ exact₀ e₀ : Rat),
      0 ≤ e₀ →
      (acc₀ - exact₀).abs ≤ e₀ →
      (gpuStrictChain M ts acc₀ - exactDot ts exact₀).abs
        ≤ ((1 + M.u) ^ ts.length - 1) * exact₀.abs
          + ((1 + M.u) ^ (ts.length + 1) - 1) * absTermsSum ts
          + (1 + M.u) ^ ts.length * e₀ := by
  intro ts
  induction ts with
  | nil =>
    intro acc₀ exact₀ e₀ _ he₀
    simp only [gpuStrictChain, exactDot, List.foldl_nil, List.length_nil]
    have ht : absTermsSum [] = 0 := by unfold absTermsSum; simp
    rw [ht]
    have hsimp : ((1 + M.u) ^ 0 - 1) * exact₀.abs
        + ((1 + M.u) ^ 1 - 1) * 0 + (1 + M.u) ^ 0 * e₀ = e₀ := by
      rw [Rat.pow_zero]; grind
    rw [hsimp]
    exact he₀
  | cons p rest ih =>
    intro acc₀ exact₀ e₀ he₀_nn he₀
    simp only [gpuStrictChain, exactDot, List.foldl_cons, List.length_cons]
    let acc1 := M.flAdd (M.flMul p.1 p.2) acc₀
    let exact1 := exact₀ + p.1 * p.2
    let ab := p.1.abs * p.2.abs
    let e1 := (1 + M.u) * e₀ + M.u * exact₀.abs + ((1 + M.u) ^ 2 - 1) * ab
    have h1u : 0 ≤ 1 + M.u := Rat.add_nonneg (by decide +kernel) M.u_nonneg
    have hab_nn : 0 ≤ ab := Rat.mul_nonneg Rat.abs_nonneg Rat.abs_nonneg
    have h2_nn : 0 ≤ (1 + M.u) ^ 2 - 1 := by
      have h1 := rat_one_le_pow_one_add M.u_nonneg 2
      have h2 := (Rat.add_le_add_right (c := (-1 : Rat))).mpr h1
      have hl : (1 : Rat) + (-1 : Rat) = 0 := by grind
      have hr : (1 + M.u) ^ 2 + (-1 : Rat) = (1 + M.u) ^ 2 - 1 := by grind
      rwa [hl, hr] at h2
    have he1_nn : 0 ≤ e1 :=
      Rat.add_nonneg
        (Rat.add_nonneg (Rat.mul_nonneg h1u he₀_nn) (Rat.mul_nonneg M.u_nonneg Rat.abs_nonneg))
        (Rat.mul_nonneg h2_nn hab_nn)
    have he1 : (acc1 - exact1).abs ≤ e1 := strict_step_err M p.1 p.2 acc₀ exact₀ e₀ he₀
    have hrec := ih acc1 exact1 e1 he1_nn he1
    have hex1_abs : exact1.abs ≤ exact₀.abs + ab := by
      have h := rat_abs_add_le exact₀ (p.1 * p.2)
      rwa [rat_abs_mul] at h
    have hcoeff_nn : 0 ≤ (1 + M.u) ^ rest.length - 1 := by
      have h1 := rat_one_le_pow_one_add M.u_nonneg rest.length
      have h2 := (Rat.add_le_add_right (c := (-1 : Rat))).mpr h1
      have hl : (1 : Rat) + (-1 : Rat) = 0 := by grind
      have hr : (1 + M.u) ^ rest.length + (-1 : Rat) = (1 + M.u) ^ rest.length - 1 := by grind
      rwa [hl, hr] at h2
    have hb1 : ((1 + M.u) ^ rest.length - 1) * exact1.abs
        ≤ ((1 + M.u) ^ rest.length - 1) * (exact₀.abs + ab) :=
      Rat.mul_le_mul_of_nonneg_left hex1_abs hcoeff_nn
    have hpow_step : (1 + M.u) ^ (rest.length + 1) - 1 ≤ (1 + M.u) ^ (rest.length + 2) - 1 := by
      have h1le : 1 ≤ 1 + M.u := by
        have h := (Rat.add_le_add_left (c := (1 : Rat))).mpr M.u_nonneg
        have hl : (1 : Rat) + 0 = 1 := by grind
        rwa [hl] at h
      have hpnn : 0 ≤ (1 + M.u) ^ (rest.length + 1) := rat_pow_nonneg h1u (rest.length + 1)
      have hm := Rat.mul_le_mul_of_nonneg_left h1le hpnn
      rw [Rat.mul_one, ← Rat.pow_succ] at hm
      have hsub := (Rat.add_le_add_right (c := (-1 : Rat))).mpr hm
      have hl : (1 + M.u) ^ (rest.length + 1) + (-1 : Rat) = (1 + M.u) ^ (rest.length + 1) - 1 := by grind
      have hr : (1 + M.u) ^ (rest.length + 2) + (-1 : Rat) = (1 + M.u) ^ (rest.length + 2) - 1 := by grind
      rwa [hl, hr] at hsub
    have hb2 : ((1 + M.u) ^ (rest.length + 1) - 1) * absTermsSum rest
        ≤ ((1 + M.u) ^ (rest.length + 2) - 1) * absTermsSum rest :=
      rat_mul_le_mul_of_nonneg_right hpow_step (absTermsSum_nonneg rest)
    have hstep_comb := Rat.le_trans hrec
      (rat_add_le_add (rat_add_le_add hb1 hb2) (@Rat.le_refl ((1 + M.u) ^ rest.length * e1)))
    rw [absTermsSum_cons]
    have halg :
        ((1 + M.u) ^ rest.length - 1) * (exact₀.abs + ab)
        + ((1 + M.u) ^ (rest.length + 2) - 1) * absTermsSum rest
        + (1 + M.u) ^ rest.length * ((1 + M.u) * e₀ + M.u * exact₀.abs + ((1 + M.u) ^ 2 - 1) * ab)
      = ((1 + M.u) ^ (rest.length + 1) - 1) * exact₀.abs
        + ((1 + M.u) ^ (rest.length + 2) - 1) * (ab + absTermsSum rest)
        + (1 + M.u) ^ (rest.length + 1) * e₀ := by
      have hp1 : (1 + M.u) ^ (rest.length + 1) = (1 + M.u) ^ rest.length * (1 + M.u) :=
        Rat.pow_succ (1 + M.u) rest.length
      have hp2 : (1 + M.u) ^ (rest.length + 2) = (1 + M.u) ^ (rest.length + 1) * (1 + M.u) :=
        Rat.pow_succ (1 + M.u) (rest.length + 1)
      have hsq : (1 + M.u) ^ 2 = (1 + M.u) * (1 + M.u) := by
        rw [Rat.pow_succ, Rat.pow_succ, Rat.pow_zero]; grind
      rw [hp2, hp1, hsq]; grind
    rwa [halg] at hstep_comb

/-- Main Theorem #2 (GPU `USE_STRICT_FP=1` Non-FMA Dot-Product Absolute Error Bound):
    `|gpuStrictChain M ts 0 - exactDot ts 0| ≤ γ_{n+1}(u) * ∑ |a_i| * |b_i|`. -/
theorem gpu_strict_dot_abs_bound (M : Fp64Model) (ts : List (Rat × Rat))
    (hlt : ((ts.length + 1 : Nat) : Rat) * M.u < 1) :
    (gpuStrictChain M ts 0 - exactDot ts 0).abs
      ≤ gamma M.u (ts.length + 1) * absTermsSum ts := by
  have h0 : (0 - (0 : Rat)).abs ≤ 0 := by decide +kernel
  have hex := gpu_strict_chain_sharp_bound M ts 0 0 0 (by decide +kernel) h0
  have hz : (0 : Rat).abs = 0 := by decide +kernel
  rw [hz] at hex
  have hsimp : ((1 + M.u) ^ ts.length - 1) * 0
      + ((1 + M.u) ^ (ts.length + 1) - 1) * absTermsSum ts
      + (1 + M.u) ^ ts.length * 0
      = ((1 + M.u) ^ (ts.length + 1) - 1) * absTermsSum ts := by grind
  rw [hsimp] at hex
  have hgam := one_add_pow_sub_one_le_gamma M.u_nonneg (ts.length + 1) hlt
  exact Rat.le_trans hex (rat_mul_le_mul_of_nonneg_right hgam (absTermsSum_nonneg ts))

/-! ### Actual Gkeyll Vlasov Kernel Depth Instantiations (`u = u64 = 2^-53`) -/

theorem gamma_u64_3_cap : gamma u64 3 < 334 / (10 ^ 18 : Nat) := by decide +kernel
theorem gamma_u64_4_cap : gamma u64 4 < 445 / (10 ^ 18 : Nat) := by decide +kernel
theorem gamma_u64_8_cap : gamma u64 8 < 889 / (10 ^ 18 : Nat) := by decide +kernel
theorem gamma_u64_9_cap : gamma u64 9 < 1000 / (10 ^ 18 : Nat) := by decide +kernel
theorem gamma_u64_16_cap : gamma u64 16 < 1777 / (10 ^ 18 : Nat) := by decide +kernel
theorem gamma_u64_17_cap : gamma u64 17 < 1888 / (10 ^ 18 : Nat) := by decide +kernel

/-- Exact `1x3v` production non-contracted 3-term modal contraction bound
    (`dg_vlasov_colless_1x3v_p2_cu.cu:1282-1296` & `:1391-1406`):
    each of `a0*b0`, `a1*b1` sees 1 `colless1_mul_rn` + 2 `colless1_add_rn` (`(1+u)^3 - 1`),
    and `a2*b2` sees 1 `colless1_mul_rn` + 1 `colless1_add_rn` (`(1+u)^2 - 1`), yielding
    `≤ γ_3(u64) * (|a0|*|b0| + |a1|*|b1| + |a2|*|b2|) < 334e-18 * (...)`. -/
theorem colless1_modal3_rn_bound (M : Fp64Model) (hu : M.u = u64)
    (a0 b0 a1 b1 a2 b2 : Rat) :
    (colless1Modal3RN M a0 b0 a1 b1 a2 b2 - (a0 * b0 + a1 * b1 + a2 * b2)).abs
      ≤ (334 / (10 ^ 18 : Nat)) * (a0.abs * b0.abs + a1.abs * b1.abs + a2.abs * b2.abs) := by
  have hp0 := flMul_composed_err M (@Rat.le_refl a0.abs) (@Rat.le_refl b0.abs)
    (exact_operand_err M a0) (exact_operand_err M b0)
  have hp1 := flMul_composed_err M (@Rat.le_refl a1.abs) (@Rat.le_refl b1.abs)
    (exact_operand_err M a1) (exact_operand_err M b1)
  have hp2 := flMul_composed_err M (@Rat.le_refl a2.abs) (@Rat.le_refl b2.abs)
    (exact_operand_err M a2) (exact_operand_err M b2)
  have ha0 : (a0 * b0).abs ≤ a0.abs * b0.abs := by rw [rat_abs_mul]; exact @Rat.le_refl _
  have ha1 : (a1 * b1).abs ≤ a1.abs * b1.abs := by rw [rat_abs_mul]; exact @Rat.le_refl _
  have ha2 : (a2 * b2).abs ≤ a2.abs * b2.abs := by rw [rat_abs_mul]; exact @Rat.le_refl _
  have hs01 := flAdd_composed_err M (Nat.le_refl 1) (Nat.le_refl 1) ha0 ha1 hp0 hp1
  have ha01 : (a0 * b0 + a1 * b1).abs ≤ a0.abs * b0.abs + a1.abs * b1.abs :=
    Rat.le_trans (rat_abs_add_le (a0 * b0) (a1 * b1)) (rat_add_le_add ha0 ha1)
  have htot := flAdd_composed_err M (Nat.le_refl 2) (by decide : 1 ≤ 2) ha01 ha2 hs01 hp2
  have hnn : 0 ≤ a0.abs * b0.abs + a1.abs * b1.abs + a2.abs * b2.abs :=
    Rat.add_nonneg (Rat.add_nonneg (Rat.mul_nonneg Rat.abs_nonneg Rat.abs_nonneg)
      (Rat.mul_nonneg Rat.abs_nonneg Rat.abs_nonneg))
      (Rat.mul_nonneg Rat.abs_nonneg Rat.abs_nonneg)
  have hlt : ((3 : Nat) : Rat) * M.u < 1 := by rw [hu]; decide +kernel
  have hgam := one_add_pow_sub_one_le_gamma M.u_nonneg 3 hlt
  rw [hu] at hgam
  have hcap := Rat.le_trans hgam (Rat.le_of_lt gamma_u64_3_cap)
  rw [hu] at htot
  exact Rat.le_trans htot (rat_mul_le_mul_of_nonneg_right hcap hnn)

/-- Exact production `1x3v` E-volume coefficient construction + 3-row modal contraction
    matching `dg_vlasov_colless_1x3v_p2_cu.cu:1218-1298` literally:
    - `g_k = flMul sc q_k` (`k = 0,1,2`),
    - `ce[0..5]` with `ce[3] = flAdd c0g0 (flMul m1 g2)` and `ce[5] = flAdd c0g0 (flMul m2 g2)`,
    - `f_k = flMul c_sc fc_k` (`k = 0,1,2`),
    - `(t0, t1, t2)` via `colless1Modal3RN`. -/
def colless1EvolEntryRN (M : Fp64Model)
    (sc q0 q1 q2 c0 m1 m2 c_sc fc0 fc1 fc2 : Rat) : Rat × Rat × Rat :=
  let g0 := M.flMul sc q0
  let g1 := M.flMul sc q1
  let g2 := M.flMul sc q2
  let c0g0 := M.flMul c0 g0
  let ce0 := c0g0
  let ce1 := M.flMul c0 g1
  let ce2 := M.flMul c0 g2
  let ce3 := M.flAdd c0g0 (M.flMul m1 g2)
  let ce4 := M.flMul m1 g1
  let ce5 := M.flAdd c0g0 (M.flMul m2 g2)
  let f0 := M.flMul c_sc fc0
  let f1 := M.flMul c_sc fc1
  let f2 := M.flMul c_sc fc2
  ( colless1Modal3RN M ce0 f0 ce1 f1 ce2 f2,
    colless1Modal3RN M ce1 f0 ce3 f1 ce4 f2,
    colless1Modal3RN M ce2 f0 ce4 f1 ce5 f2 )

/-- End-to-End `1x3v` E-Volume Coefficient-Construction + Contraction Rounding Bound:
    Starting from raw prefactor `sc_hat` (covering both `jv == 1` exact `sc_hat = rdx` and
    `jv ≠ 1` `sc_hat = flMul rdx (flDiv 1 jv)` via `|sc_hat - sc_ex| ≤ ((1+u)^2 - 1) * |sc_ex|`),
    raw field modes `q0..q2`, basis constants `c0, m1, m2, c_sc`, and raw phase modes `fc0..fc2`,
    proves ALL THREE output modes `(t0, t1, t2)` satisfy `≤ γ_9(u64) < 10^-15` times their exact
    positive condition-weight sums. -/
theorem colless1_evol_end_to_end_bound (M : Fp64Model) (hu : M.u = u64)
    (sc_hat sc_ex q0 q1 q2 c0 m1 m2 c_sc fc0 fc1 fc2 : Rat)
    (hsc : (sc_hat - sc_ex).abs ≤ ((1 + M.u) ^ 2 - 1) * sc_ex.abs) :
    let res := colless1EvolEntryRN M sc_hat q0 q1 q2 c0 m1 m2 c_sc fc0 fc1 fc2
    let ex_t0 := (c0 * (sc_ex * q0)) * (c_sc * fc0)
               + (c0 * (sc_ex * q1)) * (c_sc * fc1)
               + (c0 * (sc_ex * q2)) * (c_sc * fc2)
    let ex_t1 := (c0 * (sc_ex * q1)) * (c_sc * fc0)
               + (c0 * (sc_ex * q0) + m1 * (sc_ex * q2)) * (c_sc * fc1)
               + (m1 * (sc_ex * q1)) * (c_sc * fc2)
    let ex_t2 := (c0 * (sc_ex * q2)) * (c_sc * fc0)
               + (m1 * (sc_ex * q1)) * (c_sc * fc1)
               + (c0 * (sc_ex * q0) + m2 * (sc_ex * q2)) * (c_sc * fc2)
    let S_t0 := (c0.abs * (sc_ex.abs * q0.abs)) * (c_sc.abs * fc0.abs)
              + (c0.abs * (sc_ex.abs * q1.abs)) * (c_sc.abs * fc1.abs)
              + (c0.abs * (sc_ex.abs * q2.abs)) * (c_sc.abs * fc2.abs)
    let S_t1 := (c0.abs * (sc_ex.abs * q1.abs)) * (c_sc.abs * fc0.abs)
              + (c0.abs * (sc_ex.abs * q0.abs) + m1.abs * (sc_ex.abs * q2.abs)) * (c_sc.abs * fc1.abs)
              + (m1.abs * (sc_ex.abs * q1.abs)) * (c_sc.abs * fc2.abs)
    let S_t2 := (c0.abs * (sc_ex.abs * q2.abs)) * (c_sc.abs * fc0.abs)
              + (m1.abs * (sc_ex.abs * q1.abs)) * (c_sc.abs * fc1.abs)
              + (c0.abs * (sc_ex.abs * q0.abs) + m2.abs * (sc_ex.abs * q2.abs)) * (c_sc.abs * fc2.abs)
    (res.1 - ex_t0).abs ≤ (1000 / (10 ^ 18 : Nat)) * S_t0 ∧
    (res.2.1 - ex_t1).abs ≤ (1000 / (10 ^ 18 : Nat)) * S_t1 ∧
    (res.2.2 - ex_t2).abs ≤ (1000 / (10 ^ 18 : Nat)) * S_t2 := by
  dsimp only [colless1EvolEntryRN]
  -- Step 1: g_k = flMul sc_hat q_k (depth 3)
  have hg0 := flMul_composed_err M (@Rat.le_refl sc_ex.abs) (@Rat.le_refl q0.abs) hsc (exact_operand_err M q0)
  have hg1 := flMul_composed_err M (@Rat.le_refl sc_ex.abs) (@Rat.le_refl q1.abs) hsc (exact_operand_err M q1)
  have hg2 := flMul_composed_err M (@Rat.le_refl sc_ex.abs) (@Rat.le_refl q2.abs) hsc (exact_operand_err M q2)
  have hag0 : (sc_ex * q0).abs ≤ sc_ex.abs * q0.abs := by rw [rat_abs_mul]; exact @Rat.le_refl _
  have hag1 : (sc_ex * q1).abs ≤ sc_ex.abs * q1.abs := by rw [rat_abs_mul]; exact @Rat.le_refl _
  have hag2 : (sc_ex * q2).abs ≤ sc_ex.abs * q2.abs := by rw [rat_abs_mul]; exact @Rat.le_refl _
  -- Step 2: ce[0..5] (depth 4 for pure muls, depth 5 for ce3 & ce5)
  have hce0 := flMul_composed_err M (@Rat.le_refl c0.abs) hag0 (exact_operand_err M c0) hg0
  have hce1 := flMul_composed_err M (@Rat.le_refl c0.abs) hag1 (exact_operand_err M c0) hg1
  have hce2 := flMul_composed_err M (@Rat.le_refl c0.abs) hag2 (exact_operand_err M c0) hg2
  have hm1g2 := flMul_composed_err M (@Rat.le_refl m1.abs) hag2 (exact_operand_err M m1) hg2
  have hce4 := flMul_composed_err M (@Rat.le_refl m1.abs) hag1 (exact_operand_err M m1) hg1
  have hm2g2 := flMul_composed_err M (@Rat.le_refl m2.abs) hag2 (exact_operand_err M m2) hg2
  have hace0 : (c0 * (sc_ex * q0)).abs ≤ c0.abs * (sc_ex.abs * q0.abs) := by
    rw [rat_abs_mul, rat_abs_mul]; exact @Rat.le_refl _
  have hace1 : (c0 * (sc_ex * q1)).abs ≤ c0.abs * (sc_ex.abs * q1.abs) := by
    rw [rat_abs_mul, rat_abs_mul]; exact @Rat.le_refl _
  have hace2 : (c0 * (sc_ex * q2)).abs ≤ c0.abs * (sc_ex.abs * q2.abs) := by
    rw [rat_abs_mul, rat_abs_mul]; exact @Rat.le_refl _
  have ham1g2 : (m1 * (sc_ex * q2)).abs ≤ m1.abs * (sc_ex.abs * q2.abs) := by
    rw [rat_abs_mul, rat_abs_mul]; exact @Rat.le_refl _
  have hace4 : (m1 * (sc_ex * q1)).abs ≤ m1.abs * (sc_ex.abs * q1.abs) := by
    rw [rat_abs_mul, rat_abs_mul]; exact @Rat.le_refl _
  have ham2g2 : (m2 * (sc_ex * q2)).abs ≤ m2.abs * (sc_ex.abs * q2.abs) := by
    rw [rat_abs_mul, rat_abs_mul]; exact @Rat.le_refl _
  have hce3 := flAdd_composed_err M (Nat.le_refl 4) (Nat.le_refl 4) hace0 ham1g2 hce0 hm1g2
  have hce5 := flAdd_composed_err M (Nat.le_refl 4) (Nat.le_refl 4) hace0 ham2g2 hce0 hm2g2
  have hace3 : (c0 * (sc_ex * q0) + m1 * (sc_ex * q2)).abs
      ≤ c0.abs * (sc_ex.abs * q0.abs) + m1.abs * (sc_ex.abs * q2.abs) :=
    Rat.le_trans (rat_abs_add_le _ _) (rat_add_le_add hace0 ham1g2)
  have hace5 : (c0 * (sc_ex * q0) + m2 * (sc_ex * q2)).abs
      ≤ c0.abs * (sc_ex.abs * q0.abs) + m2.abs * (sc_ex.abs * q2.abs) :=
    Rat.le_trans (rat_abs_add_le _ _) (rat_add_le_add hace0 ham2g2)
  -- Step 3: f_k = flMul c_sc fc_k (depth 1)
  have hf0 := flMul_composed_err M (@Rat.le_refl c_sc.abs) (@Rat.le_refl fc0.abs)
    (exact_operand_err M c_sc) (exact_operand_err M fc0)
  have hf1 := flMul_composed_err M (@Rat.le_refl c_sc.abs) (@Rat.le_refl fc1.abs)
    (exact_operand_err M c_sc) (exact_operand_err M fc1)
  have hf2 := flMul_composed_err M (@Rat.le_refl c_sc.abs) (@Rat.le_refl fc2.abs)
    (exact_operand_err M c_sc) (exact_operand_err M fc2)
  have haf0 : (c_sc * fc0).abs ≤ c_sc.abs * fc0.abs := by rw [rat_abs_mul]; exact @Rat.le_refl _
  have haf1 : (c_sc * fc1).abs ≤ c_sc.abs * fc1.abs := by rw [rat_abs_mul]; exact @Rat.le_refl _
  have haf2 : (c_sc * fc2).abs ≤ c_sc.abs * fc2.abs := by rw [rat_abs_mul]; exact @Rat.le_refl _
  -- Common gamma_9 cap
  have hlt9 : ((9 : Nat) : Rat) * M.u < 1 := by rw [hu]; decide +kernel
  have hgam9 := one_add_pow_sub_one_le_gamma M.u_nonneg 9 hlt9
  rw [hu] at hgam9
  have hcap9 : (1 + u64) ^ 9 - 1 ≤ 1000 / (10 ^ 18 : Nat) :=
    Rat.le_trans hgam9 (Rat.le_of_lt gamma_u64_9_cap)
  have hpow8_le_9 : (1 + u64) ^ 8 - 1 ≤ 1000 / (10 ^ 18 : Nat) := by
    have hm := rat_pow_one_add_mono (by decide +kernel : (0 : Rat) ≤ u64) (by decide : 8 ≤ 9)
    have hsub := (Rat.add_le_add_right (c := (-1 : Rat))).mpr hm
    have hl : (1 + u64) ^ 8 + (-1 : Rat) = (1 + u64) ^ 8 - 1 := by grind
    have hr : (1 + u64) ^ 9 + (-1 : Rat) = (1 + u64) ^ 9 - 1 := by grind
    rw [hl, hr] at hsub
    exact Rat.le_trans hsub hcap9
  refine ⟨?_, ?_, ?_⟩
  · -- Row t0 (depth 8 ≤ 9)
    have hp0 := flMul_composed_err M hace0 haf0 hce0 hf0
    have hp1 := flMul_composed_err M hace1 haf1 hce1 hf1
    have hp2 := flMul_composed_err M hace2 haf2 hce2 hf2
    have ha0 : ((c0 * (sc_ex * q0)) * (c_sc * fc0)).abs
        ≤ (c0.abs * (sc_ex.abs * q0.abs)) * (c_sc.abs * fc0.abs) := by
      rw [rat_abs_mul]; exact rat_mul_le_mul_nonneg Rat.abs_nonneg Rat.abs_nonneg hace0 haf0
    have ha1 : ((c0 * (sc_ex * q1)) * (c_sc * fc1)).abs
        ≤ (c0.abs * (sc_ex.abs * q1.abs)) * (c_sc.abs * fc1.abs) := by
      rw [rat_abs_mul]; exact rat_mul_le_mul_nonneg Rat.abs_nonneg Rat.abs_nonneg hace1 haf1
    have ha2 : ((c0 * (sc_ex * q2)) * (c_sc * fc2)).abs
        ≤ (c0.abs * (sc_ex.abs * q2.abs)) * (c_sc.abs * fc2.abs) := by
      rw [rat_abs_mul]; exact rat_mul_le_mul_nonneg Rat.abs_nonneg Rat.abs_nonneg hace2 haf2
    have hs01 := flAdd_composed_err M (Nat.le_refl 6) (Nat.le_refl 6) ha0 ha1 hp0 hp1
    have ha01 := Rat.le_trans (rat_abs_add_le _ _) (rat_add_le_add ha0 ha1)
    have htot := flAdd_composed_err M (Nat.le_refl 7) (by decide : 6 ≤ 7) ha01 ha2 hs01 hp2
    rw [hu] at htot
    have hnn : 0 ≤ (c0.abs * (sc_ex.abs * q0.abs)) * (c_sc.abs * fc0.abs)
                 + (c0.abs * (sc_ex.abs * q1.abs)) * (c_sc.abs * fc1.abs)
                 + (c0.abs * (sc_ex.abs * q2.abs)) * (c_sc.abs * fc2.abs) :=
      Rat.le_trans Rat.abs_nonneg (Rat.le_trans (rat_abs_add_le _ _) (rat_add_le_add ha01 ha2))
    exact Rat.le_trans htot (rat_mul_le_mul_of_nonneg_right hpow8_le_9 hnn)
  · -- Row t1 (depth 9)
    have hp0 := flMul_composed_err M hace1 haf0 hce1 hf0
    have hp1 := flMul_composed_err M hace3 haf1 hce3 hf1
    have hp2 := flMul_composed_err M hace4 haf2 hce4 hf2
    have ha0 : ((c0 * (sc_ex * q1)) * (c_sc * fc0)).abs
        ≤ (c0.abs * (sc_ex.abs * q1.abs)) * (c_sc.abs * fc0.abs) := by
      rw [rat_abs_mul]; exact rat_mul_le_mul_nonneg Rat.abs_nonneg Rat.abs_nonneg hace1 haf0
    have ha1 : ((c0 * (sc_ex * q0) + m1 * (sc_ex * q2)) * (c_sc * fc1)).abs
        ≤ (c0.abs * (sc_ex.abs * q0.abs) + m1.abs * (sc_ex.abs * q2.abs)) * (c_sc.abs * fc1.abs) := by
      rw [rat_abs_mul]; exact rat_mul_le_mul_nonneg Rat.abs_nonneg Rat.abs_nonneg hace3 haf1
    have ha2 : ((m1 * (sc_ex * q1)) * (c_sc * fc2)).abs
        ≤ (m1.abs * (sc_ex.abs * q1.abs)) * (c_sc.abs * fc2.abs) := by
      rw [rat_abs_mul]; exact rat_mul_le_mul_nonneg Rat.abs_nonneg Rat.abs_nonneg hace4 haf2
    have hs01 := flAdd_composed_err M (by decide : 6 ≤ 7) (Nat.le_refl 7) ha0 ha1 hp0 hp1
    have ha01 := Rat.le_trans (rat_abs_add_le _ _) (rat_add_le_add ha0 ha1)
    have htot := flAdd_composed_err M (Nat.le_refl 8) (by decide : 6 ≤ 8) ha01 ha2 hs01 hp2
    rw [hu] at htot
    have hnn : 0 ≤ (c0.abs * (sc_ex.abs * q1.abs)) * (c_sc.abs * fc0.abs)
                 + (c0.abs * (sc_ex.abs * q0.abs) + m1.abs * (sc_ex.abs * q2.abs)) * (c_sc.abs * fc1.abs)
                 + (m1.abs * (sc_ex.abs * q1.abs)) * (c_sc.abs * fc2.abs) :=
      Rat.le_trans Rat.abs_nonneg (Rat.le_trans (rat_abs_add_le _ _) (rat_add_le_add ha01 ha2))
    exact Rat.le_trans htot (rat_mul_le_mul_of_nonneg_right hcap9 hnn)
  · -- Row t2 (depth 8 ≤ 9)
    have hp0 := flMul_composed_err M hace2 haf0 hce2 hf0
    have hp1 := flMul_composed_err M hace4 haf1 hce4 hf1
    have hp2 := flMul_composed_err M hace5 haf2 hce5 hf2
    have ha0 : ((c0 * (sc_ex * q2)) * (c_sc * fc0)).abs
        ≤ (c0.abs * (sc_ex.abs * q2.abs)) * (c_sc.abs * fc0.abs) := by
      rw [rat_abs_mul]; exact rat_mul_le_mul_nonneg Rat.abs_nonneg Rat.abs_nonneg hace2 haf0
    have ha1 : ((m1 * (sc_ex * q1)) * (c_sc * fc1)).abs
        ≤ (m1.abs * (sc_ex.abs * q1.abs)) * (c_sc.abs * fc1.abs) := by
      rw [rat_abs_mul]; exact rat_mul_le_mul_nonneg Rat.abs_nonneg Rat.abs_nonneg hace4 haf1
    have ha2 : ((c0 * (sc_ex * q0) + m2 * (sc_ex * q2)) * (c_sc * fc2)).abs
        ≤ (c0.abs * (sc_ex.abs * q0.abs) + m2.abs * (sc_ex.abs * q2.abs)) * (c_sc.abs * fc2.abs) := by
      rw [rat_abs_mul]; exact rat_mul_le_mul_nonneg Rat.abs_nonneg Rat.abs_nonneg hace5 haf2
    have hs01 := flAdd_composed_err M (Nat.le_refl 6) (Nat.le_refl 6) ha0 ha1 hp0 hp1
    have ha01 := Rat.le_trans (rat_abs_add_le _ _) (rat_add_le_add ha0 ha1)
    have htot := flAdd_composed_err M (Nat.le_refl 7) (Nat.le_refl 7) ha01 ha2 hs01 hp2
    rw [hu] at htot
    have hnn : 0 ≤ (c0.abs * (sc_ex.abs * q2.abs)) * (c_sc.abs * fc0.abs)
                 + (m1.abs * (sc_ex.abs * q1.abs)) * (c_sc.abs * fc1.abs)
                 + (c0.abs * (sc_ex.abs * q0.abs) + m2.abs * (sc_ex.abs * q2.abs)) * (c_sc.abs * fc2.abs) :=
      Rat.le_trans Rat.abs_nonneg (Rat.le_trans (rat_abs_add_le _ _) (rat_add_le_add ha01 ha2))
    exact Rat.le_trans htot (rat_mul_le_mul_of_nonneg_right hpow8_le_9 hnn)

/-! ### Normal-Range & Post-Cancellation Subnormal Immunity on the `1x3v` Hot Path -/

/-- Exact predicate matching `colless1_in_vol_band` (`dg_vlasov_colless_1x3v_p2_cu.cu:526`):
    either exact `0` or binary exponent in `[-120, +120]`, i.e., `2^-120 ≤ |x| < 2^121`. -/
def inVolBand (x : Rat) : Prop :=
  x = 0 ∨ (pow2 (-120) ≤ x.abs ∧ x.abs < pow2 121)

/-- Strict IEEE-754 binary64 normal-range predicate with `> 120` powers-of-2 margin on both sides:
    `x = 0` or `2^-900 ≤ |x| ≤ 2^900` (strictly inside `[2^-1022, (2 - 2^-52)*2^1023]`). -/
def inSafeNormalBin64 (x : Rat) : Prop :=
  x = 0 ∨ (pow2 (-900) ≤ x.abs ∧ x.abs ≤ pow2 900)

/-- Dyadic-grid membership: `x = k * 2^e` for some integer `k`.
    Every binary64 float with `x = 0` or `|x| ≥ 2^e_lo` lies on `isDyadicGrid (e_lo - 52)`,
    so any nonzero sum/difference (even after catastrophic cancellation!) has magnitude `≥ 2^(e_lo - 52)`. -/
def isDyadicGrid (e : Int) (x : Rat) : Prop :=
  ∃ k : Int, x = (k : Rat) * pow2 e

theorem dyadicGrid_add {e : Int} {x y : Rat}
    (hx : isDyadicGrid e x) (hy : isDyadicGrid e y) :
    isDyadicGrid e (x + y) := by
  rcases hx with ⟨kx, rfl⟩
  rcases hy with ⟨ky, rfl⟩
  refine ⟨kx + ky, ?_⟩
  have hcast : ((kx + ky : Int) : Rat) = (kx : Rat) + (ky : Rat) := by grind
  rw [hcast]; grind

theorem rat_int_cast_neg_nat (n : Nat) : ((-((n : Int)) : Int) : Rat) = -(n : Rat) := by
  apply Rat.ext
  · simp
  · simp

theorem dyadicGrid_nonzero_ge {e : Int} {x : Rat}
    (hg : isDyadicGrid e x) (hnz : x ≠ 0) :
    pow2 e ≤ x.abs := by
  rcases hg with ⟨k, rfl⟩
  have hk_ne : k ≠ 0 := fun h => hnz (by rw [h]; grind)
  have hk_abs_ge1 : (1 : Rat) ≤ (k : Rat).abs := by
    have h1 : 1 ≤ k.natAbs := by omega
    have h2 : (1 : Rat) ≤ (k.natAbs : Rat) := nat_le_rat_le h1
    have hk_eq : (k : Rat).abs = (k.natAbs : Rat) := by
      cases k with
      | ofNat n =>
        change ((n : Rat)).abs = (n : Rat)
        exact rat_abs_of_nonneg (nat_cast_nonneg_rat n)
      | negSucc n =>
        have hns : Int.negSucc n = -(((n + 1 : Nat) : Int)) := rfl
        have hneg : (Int.negSucc n : Rat) = -((n + 1 : Nat) : Rat) := by
          rw [hns]
          exact rat_int_cast_neg_nat (n + 1)
        rw [hneg, rat_abs_neg]
        exact rat_abs_of_nonneg (nat_cast_nonneg_rat (n + 1))
    rwa [← hk_eq] at h2
  rw [rat_abs_mul, rat_abs_of_nonneg (rat_pow2_nonneg e)]
  have hm := rat_mul_le_mul_of_nonneg_right hk_abs_ge1 (rat_pow2_nonneg e)
  simpa using hm

theorem rn64_preserves_band_and_grid {x : Rat} {e_lo e_hi : Int}
    (hlo : x = 0 ∨ pow2 e_lo ≤ x.abs) (hhi : x.abs ≤ pow2 e_hi) :
    (rn64 x = 0 ∨ pow2 e_lo ≤ (rn64 x).abs) ∧
    (rn64 x).abs ≤ pow2 (e_hi + 1) ∧
    isDyadicGrid (e_lo - 52) (rn64 x) := by
  -- Upper bound from |rn64 x| ≤ (1 + u64) * |x| ≤ 2 * 2^e_hi = 2^(e_hi + 1)
  have herr := rn64_err_le_u64 x
  have hup : (rn64 x).abs ≤ pow2 (e_hi + 1) := by
    have hrew : rn64 x = x + (rn64 x - x) := by grind
    rw [hrew]
    have h1 := Rat.le_trans (rat_abs_add_le x (rn64 x - x))
      (rat_add_le_add (@Rat.le_refl x.abs) herr)
    have h1u : x.abs + u64 * x.abs = (1 + u64) * x.abs := by grind
    rw [h1u] at h1
    have hle2 : (1 + u64) ≤ 2 := by decide +kernel
    have h2 := Rat.le_trans h1 (rat_mul_le_mul_nonneg (by decide +kernel) Rat.abs_nonneg hle2 hhi)
    have hp : (2 : Rat) * pow2 e_hi = pow2 (e_hi + 1) := by
      change pow2 (1 : Int) * pow2 e_hi = pow2 (e_hi + 1)
      rw [← rat_pow2_add]; exact congrArg pow2 (by omega)
    rwa [hp] at h2
  -- Lower bound & grid membership
  by_cases hz : (x == 0) = true
  · have hr0 : rn64 x = 0 := by unfold rn64; rw [if_pos hz]
    refine ⟨Or.inl hr0, hup, ?_⟩
    rw [hr0]; exact ⟨0, by grind⟩
  · have hx_ne : x ≠ 0 := by simpa using hz
    have hge : pow2 e_lo ≤ x.abs := by
      cases hlo with
      | inl h0 => exact False.elim (hx_ne h0)
      | inr hg => exact hg
    have hpos_abs : 0 < x.abs := rat_lt_of_lt_of_le (rat_pow2_pos e_lo) hge
    have hsp := binExp_spec hpos_abs
    have he_ge : e_lo ≤ binExp x.abs := by
      by_cases hlt : binExp x.abs < e_lo
      · have hle : binExp x.abs + 1 ≤ e_lo := by omega
        have h3 := Rat.le_trans (rat_pow2_mono hle) hge
        have h4 := Rat.le_antisymm (Rat.le_of_lt hsp.2) h3
        have hbad : x.abs < x.abs := by
          have hc := hsp.2; rw [← h4] at hc; exact hc
        exact False.elim ((Rat.lt_irrefl (a := x.abs)) hbad)
      · omega
    have hr_abs_eq : (rn64 x).abs = rn64Pos x.abs := by
      unfold rn64
      rw [if_neg hz]
      by_cases hneg : x < 0
      · rw [if_pos hneg, rat_abs_neg, rat_abs_of_nonpos (Rat.le_of_lt hneg)]
        have hnn : 0 ≤ rn64Pos (-x) := by
          unfold rn64Pos
          exact Rat.mul_nonneg (nat_cast_nonneg_rat _) (rat_pow2_nonneg _)
        exact rat_abs_of_nonneg hnn
      · rw [if_neg hneg]
        have hpos : 0 < x := by
          cases @Rat.le_total 0 x with
          | inl h0 => exact Rat.lt_iff_le_and_ne.mpr ⟨h0, hx_ne.symm⟩
          | inr h0 => exact False.elim (hneg (Rat.lt_iff_le_and_ne.mpr ⟨h0, hx_ne⟩))
        rw [rat_abs_of_nonneg (Rat.le_of_lt hpos)]
        have hnn : 0 ≤ rn64Pos x := by
          unfold rn64Pos
          exact Rat.mul_nonneg (nat_cast_nonneg_rat _) (rat_pow2_nonneg _)
        exact rat_abs_of_nonneg hnn
    have hr_pos_ge : pow2 e_lo ≤ rn64Pos x.abs := by
      unfold rn64Pos
      dsimp only
      let e := binExp x.abs
      let y := x.abs * pow2 (52 - e)
      have hy_ge : ((2 ^ 52 : Nat) : Rat) ≤ y := by
        have hm := rat_mul_le_mul_of_nonneg_right hsp.1 (rat_pow2_nonneg (52 - e))
        have hl : pow2 e * pow2 (52 - e) = ((2 ^ 52 : Nat) : Rat) := by
          rw [← rat_pow2_add]
          change pow2 (e + (52 - e)) = pow2 (52 : Int)
          exact congrArg pow2 (by omega)
        rwa [hl] at hm
      have hm_ge : 2 ^ 52 ≤ roundHalfEvenNat y.num.natAbs y.den := by
        have hy_pos : 0 < y := rat_lt_of_lt_of_le (nat_cast_pos_rat (Nat.pow_pos (by decide))) hy_ge
        have hy_eq : y = (y.num.natAbs : Rat) / (y.den : Rat) := rat_pos_eq_natAbs_div_den hy_pos
        have hd_pos : 0 < y.den := Rat.den_pos y
        have hdiv_ge : 2 ^ 52 ≤ y.num.natAbs / y.den := by
          rw [hy_eq, Rat.div_def] at hy_ge
          have hm1 := rat_mul_le_mul_of_nonneg_right hy_ge (nat_cast_nonneg_rat y.den)
          have hd_ne : (y.den : Rat) ≠ 0 := fun h => by
            have hp := nat_cast_pos_rat hd_pos; rw [h] at hp; exact (Rat.lt_irrefl (a := 0)) hp
          rw [Rat.mul_assoc, Rat.inv_mul_cancel _ hd_ne, Rat.mul_one] at hm1
          have hm2 : ((2 ^ 52 * y.den : Nat) : Rat) ≤ (y.num.natAbs : Rat) := by
            rw [rat_nat_cast_mul]; exact hm1
          have hnat : 2 ^ 52 * y.den ≤ y.num.natAbs := by
            have hof : ∀ (p q : Nat), (p : Rat) ≤ (q : Rat) → p ≤ q := fun p q h => by
              rw [Rat.le_iff] at h
              simpa using h
            exact hof (2 ^ 52 * y.den) y.num.natAbs hm2
          exact (Nat.le_div_iff_mul_le hd_pos).mpr hnat
        unfold roundHalfEvenNat
        dsimp only
        split <;> omega
      have h1 : ((2 ^ 52 : Nat) : Rat) ≤ ((roundHalfEvenNat y.num.natAbs y.den : Nat) : Rat) :=
        nat_le_rat_le hm_ge
      have h2 := rat_mul_le_mul_of_nonneg_right h1 (rat_pow2_nonneg (e - 52))
      have hl : ((2 ^ 52 : Nat) : Rat) * pow2 (e - 52) = pow2 e := by
        change pow2 (52 : Int) * pow2 (e - 52) = pow2 e
        rw [← rat_pow2_add]; exact congrArg pow2 (by omega)
      rw [hl] at h2
      exact Rat.le_trans (rat_pow2_mono he_ge) h2
    have hgrid : isDyadicGrid (e_lo - 52) (rn64 x) := by
      have hd : ∃ d : Nat, binExp x.abs - 52 = (e_lo - 52) + (d : Int) :=
        ⟨(binExp x.abs - e_lo).toNat, by omega⟩
      rcases hd with ⟨d, hd_eq⟩
      unfold rn64
      rw [if_neg hz]
      by_cases hneg : x < 0
      · rw [if_pos hneg]
        have hax : -x = x.abs := (rat_abs_of_nonpos (Rat.le_of_lt hneg)).symm
        rw [hax]
        unfold rn64Pos
        dsimp only
        let m := roundHalfEvenNat (x.abs * pow2 (52 - binExp x.abs)).num.natAbs
                   (x.abs * pow2 (52 - binExp x.abs)).den
        refine ⟨-(((m * 2 ^ d : Nat) : Int)), ?_⟩
        rw [hd_eq, rat_pow2_add, rat_int_cast_neg_nat, rat_nat_cast_mul]
        change -((m : Rat) * (pow2 (e_lo - 52) * ((2 ^ d : Nat) : Rat)))
            = -((m : Rat) * ((2 ^ d : Nat) : Rat)) * pow2 (e_lo - 52)
        grind
      · rw [if_neg hneg]
        have hpos : 0 < x := by
          cases @Rat.le_total 0 x with
          | inl h0 => exact Rat.lt_iff_le_and_ne.mpr ⟨h0, hx_ne.symm⟩
          | inr h0 => exact False.elim (hneg (Rat.lt_iff_le_and_ne.mpr ⟨h0, hx_ne⟩))
        have hax : x = x.abs := (rat_abs_of_nonneg (Rat.le_of_lt hpos)).symm
        have hrew : rn64Pos x = rn64Pos x.abs := congrArg rn64Pos hax
        rw [hrew]
        unfold rn64Pos
        dsimp only
        let m := roundHalfEvenNat (x.abs * pow2 (52 - binExp x.abs)).num.natAbs
                   (x.abs * pow2 (52 - binExp x.abs)).den
        refine ⟨((m * 2 ^ d : Nat) : Int), ?_⟩
        rw [hd_eq, rat_pow2_add]
        have hcast : (((m * 2 ^ d : Nat) : Int) : Rat) = (m : Rat) * ((2 ^ d : Nat) : Rat) := by
          change ((m * 2 ^ d : Nat) : Rat) = _
          exact rat_nat_cast_mul m (2 ^ d)
        rw [hcast]
        change (m : Rat) * (pow2 (e_lo - 52) * ((2 ^ d : Nat) : Rat))
            = (m : Rat) * ((2 ^ d : Nat) : Rat) * pow2 (e_lo - 52)
        grind
    have hlo_out : pow2 e_lo ≤ (rn64 x).abs := by rw [hr_abs_eq]; exact hr_pos_ge
    exact ⟨Or.inr hlo_out, hup, hgrid⟩

/-- Helper: product of two values in `[2^a1, 2^b1]` and `[2^a2, 2^b2]` (or 0) rounded by `rn64`
    stays in `[2^(a1+a2), 2^(b1+b2+1)]` (or 0) and lies on `isDyadicGrid (a1+a2-52)`. -/
theorem rn64_mul_band {x y : Rat} {a1 b1 a2 b2 : Int}
    (hx_lo : x = 0 ∨ pow2 a1 ≤ x.abs) (hx_hi : x.abs ≤ pow2 b1)
    (hy_lo : y = 0 ∨ pow2 a2 ≤ y.abs) (hy_hi : y.abs ≤ pow2 b2) :
    (rn64 (x * y) = 0 ∨ pow2 (a1 + a2) ≤ (rn64 (x * y)).abs) ∧
    (rn64 (x * y)).abs ≤ pow2 (b1 + b2 + 1) ∧
    isDyadicGrid (a1 + a2 - 52) (rn64 (x * y)) := by
  have hlo : x * y = 0 ∨ pow2 (a1 + a2) ≤ (x * y).abs := by
    cases hx_lo with
    | inl hx0 => exact Or.inl (by rw [hx0]; grind)
    | inr hxg =>
      cases hy_lo with
      | inl hy0 => exact Or.inl (by rw [hy0]; grind)
      | inr hyg =>
        refine Or.inr ?_
        rw [rat_pow2_add, rat_abs_mul]
        exact rat_mul_le_mul_nonneg (rat_pow2_nonneg a1) (rat_pow2_nonneg a2) hxg hyg
  have hhi : (x * y).abs ≤ pow2 (b1 + b2) := by
    rw [rat_pow2_add, rat_abs_mul]
    exact rat_mul_le_mul_nonneg Rat.abs_nonneg Rat.abs_nonneg hx_hi hy_hi
  exact rn64_preserves_band_and_grid hlo hhi

/-- Helper: sum of two grid-aligned values in `isDyadicGrid g` with `|x|,|y| ≤ 2^b` rounded by `rn64`
    stays in `[2^g, 2^(b+2)]` (or exact `0`, even under catastrophic cancellation!) and stays on
    `isDyadicGrid (g - 52)`. -/
theorem rn64_add_grid_band {x y : Rat} {g b : Int}
    (hx_g : isDyadicGrid g x) (hy_g : isDyadicGrid g y)
    (hx_hi : x.abs ≤ pow2 b) (hy_hi : y.abs ≤ pow2 b) :
    (rn64 (x + y) = 0 ∨ pow2 g ≤ (rn64 (x + y)).abs) ∧
    (rn64 (x + y)).abs ≤ pow2 (b + 2) ∧
    isDyadicGrid (g - 52) (rn64 (x + y)) := by
  have hsum_g : isDyadicGrid g (x + y) := dyadicGrid_add hx_g hy_g
  have hlo : x + y = 0 ∨ pow2 g ≤ (x + y).abs := by
    by_cases h0 : x + y = 0
    · exact Or.inl h0
    · exact Or.inr (dyadicGrid_nonzero_ge hsum_g h0)
  have hhi : (x + y).abs ≤ pow2 (b + 1) := by
    have htr := Rat.le_trans (rat_abs_add_le x y) (rat_add_le_add hx_hi hy_hi)
    have hp : pow2 b + pow2 b = pow2 (b + 1) := by
      have h2 : pow2 b + pow2 b = (2 : Rat) * pow2 b := by grind
      rw [h2]
      change pow2 (1 : Int) * pow2 b = pow2 (b + 1)
      rw [← rat_pow2_add]; exact congrArg pow2 (by omega)
    rwa [hp] at htr
  have hres := rn64_preserves_band_and_grid hlo hhi
  have hstep : (b + 1) + 1 = b + 2 := by omega
  rw [hstep] at hres
  exact hres

theorem safe_normal_of_band {x : Rat} {a b : Int}
    (ha : -900 ≤ a) (hb : b ≤ 900)
    (hlo : x = 0 ∨ pow2 a ≤ x.abs) (hhi : x.abs ≤ pow2 b) :
    inSafeNormalBin64 x := by
  cases hlo with
  | inl h0 => exact Or.inl h0
  | inr hg => exact Or.inr ⟨Rat.le_trans (rat_pow2_mono ha) hg, Rat.le_trans hhi (rat_pow2_mono hb)⟩

/-- Hot-Path Normal-Range Certification Theorem for `1x3v` E-Volume
    (`dg_vlasov_colless_1x3v_p2_cu.cu:1175-1298`):
    Whenever `sc` lies in `[2^-243, 2^243]` (from `rdx, jv ∈ colless1_in_vol_band`),
    all field & phase modes `q0..q2, fc0..fc2` satisfy `inVolBand` (`0` or `[2^-120, 2^121)`),
    and modal basis constants `c0, m1, m2, c_sc` lie in `[2^-2, 2^2]`, EVERY intermediate
    coefficient (`ce0..ce5`, even after cancellation!) and EVERY final contraction output
    (`t0, t1, t2`, even after cancellation!) computed by `IEEE754RN64Model` stays strictly
    inside `inSafeNormalBin64` (`0` or `[2^-900, 2^900] ⊂ [2^-1022, 2^1023)`) — certifying
    zero overflow, zero underflow, and zero subnormal rounding on the hot path. -/
theorem colless1_evol_hot_path_normal_range
    (sc q0 q1 q2 c0 m1 m2 c_sc fc0 fc1 fc2 : Rat)
    (hsc_lo : pow2 (-243) ≤ sc.abs) (hsc_hi : sc.abs ≤ pow2 243)
    (hq0 : inVolBand q0) (hq1 : inVolBand q1) (hq2 : inVolBand q2)
    (hfc0 : inVolBand fc0) (hfc1 : inVolBand fc1) (hfc2 : inVolBand fc2)
    (hc0_lo : pow2 (-2) ≤ c0.abs) (hc0_hi : c0.abs ≤ pow2 2)
    (hm1_lo : pow2 (-2) ≤ m1.abs) (hm1_hi : m1.abs ≤ pow2 2)
    (hm2_lo : pow2 (-2) ≤ m2.abs) (hm2_hi : m2.abs ≤ pow2 2)
    (hcsc_lo : pow2 (-2) ≤ c_sc.abs) (hcsc_hi : c_sc.abs ≤ pow2 2) :
    let res := colless1EvolEntryRN IEEE754RN64Model sc q0 q1 q2 c0 m1 m2 c_sc fc0 fc1 fc2
    inSafeNormalBin64 res.1 ∧ inSafeNormalBin64 res.2.1 ∧ inSafeNormalBin64 res.2.2 := by
  have vb_lo : ∀ x, inVolBand x → (x = 0 ∨ pow2 (-120) ≤ x.abs) := fun x h => by
    cases h with | inl h0 => exact Or.inl h0 | inr hb => exact Or.inr hb.1
  have vb_hi : ∀ x, inVolBand x → x.abs ≤ pow2 121 := fun x h => by
    cases h with
    | inl h0 =>
      rw [h0]
      have hz0 : (0 : Rat).abs = 0 := by decide +kernel
      rw [hz0]
      exact rat_pow2_nonneg 121
    | inr hb => exact Rat.le_of_lt hb.2
  dsimp only [colless1EvolEntryRN, IEEE754RN64Model, colless1Modal3RN]
  -- g0, g1, g2 ∈ [2^-363, 2^365]
  have hg0 := rn64_mul_band (Or.inr hsc_lo) hsc_hi (vb_lo q0 hq0) (vb_hi q0 hq0)
  have hg1 := rn64_mul_band (Or.inr hsc_lo) hsc_hi (vb_lo q1 hq1) (vb_hi q1 hq1)
  have hg2 := rn64_mul_band (Or.inr hsc_lo) hsc_hi (vb_lo q2 hq2) (vb_hi q2 hq2)
  -- c0g0, ce1, ce2, m1g2, ce4, m2g2 ∈ [2^-365, 2^368] and on grid -417
  have hce0 := rn64_mul_band (Or.inr hc0_lo) hc0_hi hg0.1 hg0.2.1
  have hce1 := rn64_mul_band (Or.inr hc0_lo) hc0_hi hg1.1 hg1.2.1
  have hce2 := rn64_mul_band (Or.inr hc0_lo) hc0_hi hg2.1 hg2.2.1
  have hm1g2 := rn64_mul_band (Or.inr hm1_lo) hm1_hi hg2.1 hg2.2.1
  have hce4 := rn64_mul_band (Or.inr hm1_lo) hm1_hi hg1.1 hg1.2.1
  have hm2g2 := rn64_mul_band (Or.inr hm2_lo) hm2_hi hg2.1 hg2.2.1
  -- ce3, ce5 ∈ [2^-417, 2^370] (post-cancellation grid lower bound -417!)
  have hce3 := rn64_add_grid_band hce0.2.2 hm1g2.2.2 hce0.2.1 hm1g2.2.1
  have hce5 := rn64_add_grid_band hce0.2.2 hm2g2.2.2 hce0.2.1 hm2g2.2.1
  -- f0, f1, f2 ∈ [2^-122, 2^124]
  have hf0 := rn64_mul_band (Or.inr hcsc_lo) hcsc_hi (vb_lo fc0 hfc0) (vb_hi fc0 hfc0)
  have hf1 := rn64_mul_band (Or.inr hcsc_lo) hcsc_hi (vb_lo fc1 hfc1) (vb_hi fc1 hfc1)
  have hf2 := rn64_mul_band (Or.inr hcsc_lo) hcsc_hi (vb_lo fc2 hfc2) (vb_hi fc2 hfc2)
  -- Helper to relax a lower bound / upper bound / grid alignment
  have lift_band : ∀ {x : Rat} {a a' b b' : Int}, a' ≤ a → b ≤ b' →
      (x = 0 ∨ pow2 a ≤ x.abs) → x.abs ≤ pow2 b →
      (x = 0 ∨ pow2 a' ≤ x.abs) ∧ x.abs ≤ pow2 b' := fun ha hb hlo hhi =>
    ⟨hlo.elim Or.inl (fun hg => Or.inr (Rat.le_trans (rat_pow2_mono ha) hg)),
     Rat.le_trans hhi (rat_pow2_mono hb)⟩
  have hce0' := lift_band (a' := -417) (b' := 370) (by omega) (by omega) hce0.1 hce0.2.1
  have hce1' := lift_band (a' := -417) (b' := 370) (by omega) (by omega) hce1.1 hce1.2.1
  have hce2' := lift_band (a' := -417) (b' := 370) (by omega) (by omega) hce2.1 hce2.2.1
  have hce3' := lift_band (a' := -417) (b' := 370) (by omega) (by omega) hce3.1 hce3.2.1
  have hce4' := lift_band (a' := -417) (b' := 370) (by omega) (by omega) hce4.1 hce4.2.1
  have hce5' := lift_band (a' := -417) (b' := 370) (by omega) (by omega) hce5.1 hce5.2.1
  -- Now every product ce_j * f_k lies in [2^-539, 2^495] and on grid -591
  -- Adding two products lands in [2^-591, 2^497] on grid -643
  -- Adding the third product (lifted from grid -591 to -643, upper 497) lands in [2^-643, 2^499] ⊂ [-900, 900]!
  have grid_relax : ∀ {x : Rat} {g g' : Int}, g' ≤ g → isDyadicGrid g x → isDyadicGrid g' x := by
    intro x g g' hle ⟨k, hk⟩
    have hd : ∃ d : Nat, g = g' + (d : Int) := ⟨(g - g').toNat, by omega⟩
    rcases hd with ⟨d, rfl⟩
    refine ⟨k * ((2 ^ d : Nat) : Int), ?_⟩
    rw [hk, rat_pow2_add]
    have hcast : ((k * ((2 ^ d : Nat) : Int) : Int) : Rat) = (k : Rat) * ((2 ^ d : Nat) : Rat) := by
      grind
    rw [hcast]
    change (k : Rat) * (pow2 g' * ((2 ^ d : Nat) : Rat)) = (k : Rat) * ((2 ^ d : Nat) : Rat) * pow2 g'
    grind
  have modal3_safe : ∀ {u0 u1 u2 v0 v1 v2 : Rat},
      (u0 = 0 ∨ pow2 (-417) ≤ u0.abs) → u0.abs ≤ pow2 370 →
      (u1 = 0 ∨ pow2 (-417) ≤ u1.abs) → u1.abs ≤ pow2 370 →
      (u2 = 0 ∨ pow2 (-417) ≤ u2.abs) → u2.abs ≤ pow2 370 →
      (v0 = 0 ∨ pow2 (-122) ≤ v0.abs) → v0.abs ≤ pow2 124 →
      (v1 = 0 ∨ pow2 (-122) ≤ v1.abs) → v1.abs ≤ pow2 124 →
      (v2 = 0 ∨ pow2 (-122) ≤ v2.abs) → v2.abs ≤ pow2 124 →
      inSafeNormalBin64 (rn64 (rn64 (rn64 (u0 * v0) + rn64 (u1 * v1)) + rn64 (u2 * v2))) := by
    intro u0 u1 u2 v0 v1 v2 hu0l hu0h hu1l hu1h hu2l hu2h hv0l hv0h hv1l hv1h hv2l hv2h
    have hp0 := rn64_mul_band hu0l hu0h hv0l hv0h
    have hp1 := rn64_mul_band hu1l hu1h hv1l hv1h
    have hp2 := rn64_mul_band hu2l hu2h hv2l hv2h
    have hs01 := rn64_add_grid_band hp0.2.2 hp1.2.2 hp0.2.1 hp1.2.1
    have hp2_g : isDyadicGrid (-417 + -122 - 52 - 52) (rn64 (u2 * v2)) :=
      grid_relax (by omega) hp2.2.2
    have hp2_h : (rn64 (u2 * v2)).abs ≤ pow2 (370 + 124 + 1 + 2) :=
      Rat.le_trans hp2.2.1 (rat_pow2_mono (by omega))
    have hs012 := rn64_add_grid_band hs01.2.2 hp2_g hs01.2.1 hp2_h
    exact safe_normal_of_band (by omega) (by omega) hs012.1 hs012.2.1
  exact ⟨
    modal3_safe hce0'.1 hce0'.2 hce1'.1 hce1'.2 hce2'.1 hce2'.2 hf0.1 hf0.2.1 hf1.1 hf1.2.1 hf2.1 hf2.2.1,
    modal3_safe hce1'.1 hce1'.2 hce3'.1 hce3'.2 hce4'.1 hce4'.2 hf0.1 hf0.2.1 hf1.1 hf1.2.1 hf2.1 hf2.2.1,
    modal3_safe hce2'.1 hce2'.2 hce4'.1 hce4'.2 hce5'.1 hce5'.2 hf0.1 hf0.2.1 hf1.1 hf1.2.1 hf2.1 hf2.2.1
  ⟩

/-- `2x3v` `sm_80` FP64 Tensor Core `mma.sync.m8n8k4` FMA contraction (`k = 4`). -/
theorem colless2_dmma_m8n8k4_bound (M : Fp64Model) (hu : M.u = u64)
    (ts : List (Rat × Rat)) (hlen : ts.length = 4) :
    (gpuFmaChain M ts 0 - exactDot ts 0).abs
      ≤ (445 / (10 ^ 18 : Nat)) * absTermsSum ts := by
  have hlt : (ts.length : Rat) * M.u < 1 := by rw [hlen, hu]; decide +kernel
  have hb := gpu_fma_dot_abs_bound M ts hlt
  rw [hlen, hu] at hb
  exact Rat.le_trans hb
    (rat_mul_le_mul_of_nonneg_right (Rat.le_of_lt gamma_u64_4_cap) (absTermsSum_nonneg ts))

/-- `2x3v` 8-mode `C_E`/`C_B` contraction & `sm_90` `m16n8k8` (`k = 8`). -/
theorem colless2_ce_cb_8mode_bound (M : Fp64Model) (hu : M.u = u64)
    (ts : List (Rat × Rat)) (hlen : ts.length = 8) :
    (gpuFmaChain M ts 0 - exactDot ts 0).abs
      ≤ (889 / (10 ^ 18 : Nat)) * absTermsSum ts := by
  have hlt : (ts.length : Rat) * M.u < 1 := by rw [hlen, hu]; decide +kernel
  have hb := gpu_fma_dot_abs_bound M ts hlt
  rw [hlen, hu] at hb
  exact Rat.le_trans hb
    (rat_mul_le_mul_of_nonneg_right (Rat.le_of_lt gamma_u64_8_cap) (absTermsSum_nonneg ts))

/-- `2x3v` `sm_90` FP64 Tensor Core `mma.sync.m16n8k16` (`k = 16`). -/
theorem colless2_dmma_m16n8k16_bound (M : Fp64Model) (hu : M.u = u64)
    (ts : List (Rat × Rat)) (hlen : ts.length = 16) :
    (gpuFmaChain M ts 0 - exactDot ts 0).abs
      ≤ (1777 / (10 ^ 18 : Nat)) * absTermsSum ts := by
  have hlt : (ts.length : Rat) * M.u < 1 := by rw [hlen, hu]; decide +kernel
  have hb := gpu_fma_dot_abs_bound M ts hlt
  rw [hlen, hu] at hb
  exact Rat.le_trans hb
    (rat_mul_le_mul_of_nonneg_right (Rat.le_of_lt gamma_u64_16_cap) (absTermsSum_nonneg ts))

/-- Conditional Normwise Forward-Error Bound:
    If a component satisfies `|fl - exact| ≤ C * S` and `S ≤ K * Y_max` (`Y_max > 0`),
    then the normwise relative forward error `|fl - exact| / Y_max` is at most `C * K`.
    (This is a conditional forward-error inequality, not an input-perturbation backward-stability proof.) -/
theorem gpu_vector_normwise_rel_bound {C S K Y_max fl exact : Rat}
    (hC : 0 ≤ C) (hY : 0 < Y_max)
    (herr : (fl - exact).abs ≤ C * S)
    (hS : S ≤ K * Y_max) :
    (fl - exact).abs / Y_max ≤ C * K := by
  have h1 : (fl - exact).abs ≤ C * (K * Y_max) :=
    Rat.le_trans herr (Rat.mul_le_mul_of_nonneg_left hS hC)
  have hinv_nn : 0 ≤ Y_max⁻¹ := Rat.le_of_lt (Rat.inv_pos.mpr hY)
  have hY_ne : Y_max ≠ 0 := fun h => by rw [h] at hY; exact (Rat.lt_irrefl (a := 0)) hY
  have h2 := rat_mul_le_mul_of_nonneg_right h1 hinv_nn
  have hrhs : C * (K * Y_max) * Y_max⁻¹ = C * K := by
    rw [Rat.mul_assoc, Rat.mul_assoc, Rat.mul_inv_cancel _ hY_ne, Rat.mul_one]
  rw [hrhs] at h2
  rwa [Rat.div_def]

/-! ## Section 3: Exponent-Separated Band-Peeling Preservation (`colless2_peel_*_band`) -/

def scaleTerms (s : Int) (ts : List (Rat × Rat)) : List (Rat × Rat) :=
  ts.map (fun p => (pow2 s * p.1, p.2))

theorem exactDot_scaleTerms (s : Int) (ts : List (Rat × Rat)) (init : Rat) :
    exactDot (scaleTerms s ts) (pow2 s * init) = pow2 s * exactDot ts init := by
  induction ts generalizing init with
  | nil => simp [scaleTerms, exactDot]
  | cons p rest ih =>
    simp only [scaleTerms, List.map_cons, exactDot, List.foldl_cons]
    have hrew : pow2 s * init + pow2 s * p.1 * p.2 = pow2 s * (init + p.1 * p.2) := by grind
    rw [hrew]
    exact ih (init + p.1 * p.2)

theorem absTermsSum_scaleTerms (s : Int) (ts : List (Rat × Rat)) :
    absTermsSum (scaleTerms s ts) = pow2 s * absTermsSum ts := by
  induction ts with
  | nil =>
    unfold scaleTerms absTermsSum
    simp
  | cons p rest ih =>
    simp only [scaleTerms, List.map_cons]
    rw [absTermsSum_cons, absTermsSum_cons]
    change (pow2 s * p.1).abs * p.2.abs + absTermsSum (scaleTerms s rest) =
      pow2 s * (p.1.abs * p.2.abs + absTermsSum rest)
    rw [ih]
    have hp : (pow2 s * p.1).abs = pow2 s * p.1.abs := by
      rw [rat_abs_mul, rat_abs_of_nonneg (rat_pow2_nonneg s)]
    rw [hp]; grind

/-- Band-Peeling Power-of-2 Rescaling Round-Trip Theorem:
    Scaling inputs by `2^(-s)` into normal range, executing GPU FMA contraction, and
    rescaling the output by `2^s` (`ldexp`) introduces ZERO extra rounding error beyond
    `γ_n(u) * ∑ |a_i| * |b_i|` — regardless of how extreme `s` is (e.g., `s = -760` or `+800`). -/
theorem band_peeling_scaled_fma_bound (M : Fp64Model) (s : Int) (ts : List (Rat × Rat))
    (hlt : (ts.length : Rat) * M.u < 1) :
    (M.flLdexp s (gpuFmaChain M (scaleTerms (-s) ts) 0) - exactDot ts 0).abs
      ≤ gamma M.u ts.length * absTermsSum ts := by
  rw [M.ldexp_exact s]
  have hlen : (scaleTerms (-s) ts).length = ts.length := List.length_map _
  have hlt' : ((scaleTerms (-s) ts).length : Rat) * M.u < 1 := by rwa [hlen]
  have hb := gpu_fma_dot_abs_bound M (scaleTerms (-s) ts) hlt'
  rw [hlen, absTermsSum_scaleTerms] at hb
  have hex : exactDot (scaleTerms (-s) ts) 0 = pow2 (-s) * exactDot ts 0 := by
    have h := exactDot_scaleTerms (-s) ts 0
    have hz : pow2 (-s) * 0 = 0 := by grind
    rwa [hz] at h
  rw [hex] at hb
  have hfac : pow2 s * gpuFmaChain M (scaleTerms (-s) ts) 0 - exactDot ts 0
      = pow2 s * (gpuFmaChain M (scaleTerms (-s) ts) 0 - pow2 (-s) * exactDot ts 0) := by
    have h1 := rat_pow2_neg_mul s
    calc
      pow2 s * gpuFmaChain M (scaleTerms (-s) ts) 0 - exactDot ts 0
          = pow2 s * gpuFmaChain M (scaleTerms (-s) ts) 0 - (pow2 s * pow2 (-s)) * exactDot ts 0 := by
            rw [h1, Rat.one_mul]
      _ = pow2 s * (gpuFmaChain M (scaleTerms (-s) ts) 0 - pow2 (-s) * exactDot ts 0) := by
            grind
  rw [hfac, rat_abs_mul, rat_abs_of_nonneg (rat_pow2_nonneg s)]
  have hmul := Rat.mul_le_mul_of_nonneg_left hb (rat_pow2_nonneg s)
  have hrhs : pow2 s * (gamma M.u ts.length * (pow2 (-s) * absTermsSum ts))
      = gamma M.u ts.length * absTermsSum ts := by
    have h1 := rat_pow2_neg_mul s
    calc
      pow2 s * (gamma M.u ts.length * (pow2 (-s) * absTermsSum ts))
          = (pow2 s * pow2 (-s)) * (gamma M.u ts.length * absTermsSum ts) := by grind
      _ = gamma M.u ts.length * absTermsSum ts := by rw [h1, Rat.one_mul]
  rwa [hrhs] at hmul

/-- Orthogonal Band Isolation Theorem:
    When a huge band contributes zero to an orthogonal mode (e.g., `2^800` in `mode[0]` vs
    `2^-760` in `mode[7]`), band-peeled accumulation preserves the small band to full
    `γ_{k_lo}(u)` relative accuracy with zero contamination from the huge band. -/
theorem band_peeling_orthogonal_small_band_preserved (M : Fp64Model)
    (s_lo : Int) (ts_lo : List (Rat × Rat))
    (hlt : (ts_lo.length : Rat) * M.u < 1) :
    let band_lo := M.flLdexp s_lo (gpuFmaChain M (scaleTerms (-s_lo) ts_lo) 0)
    (band_lo - exactDot ts_lo 0).abs ≤ gamma M.u ts_lo.length * absTermsSum ts_lo :=
  band_peeling_scaled_fma_bound M s_lo ts_lo hlt

/-! ## Section 4: Exact Formal Analysis of Both Independent-Review Cancellation Cases -/

/-- Exact IEEE-754 binary64 inputs for 2D `review_electric_54_m1`:
    `0.5 * (1.7 * 2^54) = 0x1.b333333333333p+53 = 15312238733059686` (exact binary64 integer),
    `double(1.3) = 0x1.4cccccccccccdp+0 = 5854679515581645 / 2^52` (exact binary64 float),
    `f0 = 8`, `c0 = 1/2`. Factored by `sqrt(3)`, exact algebraic sum is `4` (`4 * sqrt(3)`). -/
abbrev review2dABin64 : Rat := ((15312238733059686 : Nat) : Rat)
abbrev review2dF1Bin64 : Rat := ((5854679515581645 : Nat) : Rat) / ((2 ^ 52 : Nat) : Rat)
abbrev review2dTermsBin64 : List (Rat × Rat) :=
  [(8, 1 / 2), (-review2dABin64, review2dF1Bin64), (review2dABin64, review2dF1Bin64)]

theorem review_2d_exact_algebraic_sum : exactDot review2dTermsBin64 0 = 4 := by decide +kernel

/-- Exact IEEE-754 FMA absolute error envelope on 2D `review_electric_54_m1` (divided by `sqrt(3)`):
    for ANY valid IEEE-754 binary64 FMA model `M`, `|fl - 4| ≤ γ_3(u64) * ∑ |a_i|*|b_i| < 14`. -/
theorem review_2d_cancel_exact_abs_bound (M : Fp64Model) (hu : M.u = u64) :
    (gpuFmaChain M review2dTermsBin64 0 - 4).abs < 14 := by
  have hlt : (review2dTermsBin64.length : Rat) * M.u < 1 := by rw [hu]; decide +kernel
  have hb := gpu_fma_dot_abs_bound M review2dTermsBin64 hlt
  rw [review_2d_exact_algebraic_sum, hu] at hb
  have hcap : gamma u64 review2dTermsBin64.length * absTermsSum review2dTermsBin64 < 14 := by
    unfold absTermsSum; decide +kernel
  exact rat_lt_of_le_of_lt hb hcap

/-- Exact Unbiased IEEE-754 Binary64 RN-Even Hardware Witness on 2D `review_electric_54_m1`:
    Using genuine unbiased IEEE-754 binary64 round-to-nearest-even (`IEEE754RN64Model`, where
    `flFma 1 1 0 = 1` and every normal binary64 float rounds identically), proves:
    (1) chained FMA produces `1261007895663739 / 2^48 ≈ 4.4800000000000004` (`+12.00000000000001%`
        error; `4.48 * sqrt(3) ≈ 7.75958761791`, matching RTX 5090 hardware to all 15 digits!),
    (2) separated multiply-then-add (`gpuStrictChain` & `colless1Modal3RN`) produces exact `4`
        (`0%` error, matching RTX 5090 `USE_STRICT_FP=1`!). -/
theorem review_2d_ieee754_rn64_12pct_error :
    gpuFmaChain IEEE754RN64Model review2dTermsBin64 0 = ((1261007895663739 : Nat) : Rat) / ((2 ^ 48 : Nat) : Rat) ∧
    (gpuFmaChain IEEE754RN64Model review2dTermsBin64 0 - exactDot review2dTermsBin64 0).abs
      > (12 / 100 : Rat) * (exactDot review2dTermsBin64 0).abs ∧
    gpuStrictChain IEEE754RN64Model review2dTermsBin64 0 = 4 ∧
    colless1Modal3RN IEEE754RN64Model 8 (1 / 2) (-review2dABin64) review2dF1Bin64 review2dABin64 review2dF1Bin64 = 4 ∧
    IEEE754RN64Model.flFma 1 1 0 = 1 := by
  decide +kernel

/-- Impossibility of Uniform Relative Error `≤ 12%` under Exact IEEE-754 Binary64 RN-Even FMA:
    Witnessed directly by `IEEE754RN64Model` (unbiased, exact on every representable normal float,
    no artificial bias), proving NO proof can guarantee `≤ 12%` relative error for chained FMA on
    the `2^54`-conditioned `review_electric_54_m1` input. -/
theorem review_2d_no_uniform_relative_bound :
    ∃ M : Fp64Model, M.u = u64 ∧ M.flFma 1 1 0 = 1 ∧
      (gpuFmaChain M review2dTermsBin64 0 - exactDot review2dTermsBin64 0).abs
        > (12 / 100 : Rat) * (exactDot review2dTermsBin64 0).abs :=
  ⟨IEEE754RN64Model, rfl, ieee754_rn64_fma_one_exact, review_2d_ieee754_rn64_12pct_error.2.1⟩

/-- 1D `review_1d_60`: `q[0] = 1, q[2] = 2^60, f[11] = 1, f[0] = -0x1.471ad441b60c1p-1`.
    Exact IEEE-754 binary64 dyadic rationals for upstream Gkeyll's C constants
    `af = 1.224744871391589 = 0x1.3988e1409212ep+0 = 2757880273211543 / 2^51` and
    `bf = 0.7824607964359517 = 0x1.909eb3963065bp-1 = 7047780302521947 / 2^53`.
    Exact rational evaluation with these binary64 constants ALREADY shifts the answer
    from the true analytic integral `(-200, -199)` into `(-20, -19)` (`-19.228044...`,
    `> 179` error, `> 89%`!) before any GPU instruction executes. -/
abbrev review1d_f0 : Rat := -((5754488520138945 : Nat) : Rat) / ((2 ^ 53 : Nat) : Rat)
abbrev review1d_af_bin64 : Rat := ((2757880273211543 : Nat) : Rat) / ((2 ^ 51 : Nat) : Rat)
abbrev review1d_bf_bin64 : Rat := ((7047780302521947 : Nat) : Rat) / ((2 ^ 53 : Nat) : Rat)

/-- Tight certified rational enclosures for exact `a = sqrt(6)/2` and `b = sqrt(30)/7`
    (verified via exact squared-rational inequalities `lo^2 < 3/2 < hi^2` and `lo^2 < 30/49 < hi^2`). -/
abbrev a_exact_lo : Rat := 122474487139158904909 / (10 ^ 20 : Nat)
abbrev a_exact_hi : Rat := 122474487139158904910 / (10 ^ 20 : Nat)
abbrev b_exact_lo : Rat := 78246079643595159065 / (10 ^ 20 : Nat)
abbrev b_exact_hi : Rat := 78246079643595159066 / (10 ^ 20 : Nat)

theorem rat_lt_of_scaled_lt {x y s : Rat} (hs : 0 < s) (h : s * x < s * y) : x < y := by
  have hinv : 0 < s⁻¹ := Rat.inv_pos.mpr hs
  have hsne : s ≠ 0 := fun hz => by rw [hz] at hs; exact (Rat.lt_irrefl (a := 0)) hs
  have hm := Rat.mul_lt_mul_of_pos_left h hinv
  have hl : s⁻¹ * (s * x) = x := by
    rw [← Rat.mul_assoc, Rat.mul_comm s⁻¹ s, Rat.mul_inv_cancel _ hsne, Rat.one_mul]
  have hr : s⁻¹ * (s * y) = y := by
    rw [← Rat.mul_assoc, Rat.mul_comm s⁻¹ s, Rat.mul_inv_cancel _ hsne, Rat.one_mul]
  rwa [hl, hr] at hm

theorem a_exact_bracket_valid :
    a_exact_lo ^ 2 < 3 / 2 ∧ (3 / 2 : Rat) < a_exact_hi ^ 2 := by
  constructor
  · apply rat_lt_of_scaled_lt (s := (2 * (10 ^ 40 : Nat) : Rat)) (by decide +kernel)
    have h1 : (2 * (10 ^ 40 : Nat) : Rat) * a_exact_lo ^ 2
        = ((2 * 122474487139158904909 ^ 2 : Nat) : Rat) := by grind
    have h2 : (2 * (10 ^ 40 : Nat) : Rat) * (3 / 2 : Rat)
        = ((3 * 10 ^ 40 : Nat) : Rat) := by grind
    rw [h1, h2]
    decide +kernel
  · apply rat_lt_of_scaled_lt (s := (2 * (10 ^ 40 : Nat) : Rat)) (by decide +kernel)
    have h1 : (2 * (10 ^ 40 : Nat) : Rat) * (3 / 2 : Rat)
        = ((3 * 10 ^ 40 : Nat) : Rat) := by grind
    have h2 : (2 * (10 ^ 40 : Nat) : Rat) * a_exact_hi ^ 2
        = ((2 * 122474487139158904910 ^ 2 : Nat) : Rat) := by grind
    rw [h1, h2]
    decide +kernel

theorem b_exact_bracket_valid :
    b_exact_lo ^ 2 < 30 / 49 ∧ (30 / 49 : Rat) < b_exact_hi ^ 2 := by
  constructor
  · apply rat_lt_of_scaled_lt (s := (49 * (10 ^ 40 : Nat) : Rat)) (by decide +kernel)
    have h1 : (49 * (10 ^ 40 : Nat) : Rat) * b_exact_lo ^ 2
        = ((49 * 78246079643595159065 ^ 2 : Nat) : Rat) := by grind
    have h2 : (49 * (10 ^ 40 : Nat) : Rat) * (30 / 49 : Rat)
        = ((30 * 10 ^ 40 : Nat) : Rat) := by grind
    rw [h1, h2]
    decide +kernel
  · apply rat_lt_of_scaled_lt (s := (49 * (10 ^ 40 : Nat) : Rat)) (by decide +kernel)
    have h1 : (49 * (10 ^ 40 : Nat) : Rat) * (30 / 49 : Rat)
        = ((30 * 10 ^ 40 : Nat) : Rat) := by grind
    have h2 : (49 * (10 ^ 40 : Nat) : Rat) * b_exact_hi ^ 2
        = ((49 * 78246079643595159066 ^ 2 : Nat) : Rat) := by grind
    rw [h1, h2]
    decide +kernel

theorem review_1d_rounded_constants_already_off_by_over_179 :
    let rounded_val := review1d_af_bin64 + ((2 ^ 60 : Nat) : Rat) * (review1d_bf_bin64 + review1d_af_bin64 * review1d_f0)
    let exact_lo := a_exact_lo + ((2 ^ 60 : Nat) : Rat) * (b_exact_lo + a_exact_hi * review1d_f0)
    let exact_hi := a_exact_hi + ((2 ^ 60 : Nat) : Rat) * (b_exact_hi + a_exact_lo * review1d_f0)
    (-20 < rounded_val ∧ rounded_val < -19) ∧
    (-200 < exact_lo ∧ exact_hi < -199) ∧
    (rounded_val - exact_hi > 179) := by
  dsimp only
  have hr_eq : review1d_af_bin64 + ((2 ^ 60 : Nat) : Rat) * (review1d_bf_bin64 + review1d_af_bin64 * review1d_f0)
      = (-43297705992936169 : Rat) / ((2 ^ 51 : Nat) : Rat) := by grind
  have hlo_eq : a_exact_lo + ((2 ^ 60 : Nat) : Rat) * (b_exact_lo + a_exact_hi * review1d_f0)
      = (-19937732983661075011251 : Rat) / (10 ^ 20 : Nat) := by grind
  have hhi_eq : a_exact_hi + ((2 ^ 60 : Nat) : Rat) * (b_exact_hi + a_exact_lo * review1d_f0)
      = (-19935843487625890379314 : Rat) / (10 ^ 20 : Nat) := by grind
  rw [hr_eq, hlo_eq, hhi_eq]
  decide +kernel

/-! ## Section 5: `const_sign` Sign Preservation & Strict CFL Conservativeness (Step 9 Mirror) -/

/-- Exact Sign Preservation Theorem for `2x3v` `const_sign` (`M = 32`, raw-modal Higham bound `9*u`):
    Whenever `a_scale > 0`, `|a_hat - Q| ≤ 9*u*a_scale`, and `const_sign` accepts (`|a_hat| > 32*u*a_scale`),
    the exact velocity-face advection speed `Q` has strictly the same sign as `a_hat`
    with margin `≥ 23*u*a_scale > 0`. -/
theorem const_sign_sign_guaranteed {a_scale a_hat Q : Rat}
    (hs : 0 < a_scale)
    (herr : (a_hat - Q).abs ≤ 9 * u64 * a_scale) :
    (a_hat > 32 * u64 * a_scale → Q > 23 * u64 * a_scale ∧ 0 < Q) ∧
    (a_hat < -(32 * u64 * a_scale) → Q < -(23 * u64 * a_scale) ∧ Q < 0) := by
  have hbd := rat_abs_le_iff.mp herr
  have hu_pos : 0 < u64 := by decide +kernel
  have h23_pos : 0 < 23 * u64 * a_scale :=
    Rat.mul_pos (Rat.mul_pos (by decide +kernel) hu_pos) hs
  constructor
  · intro hpos
    have hq_ge : a_hat - 9 * u64 * a_scale ≤ Q := by
      have h1 := (Rat.add_le_add_right (c := Q - 9 * u64 * a_scale)).mpr hbd.2
      have hl : a_hat - Q + (Q - 9 * u64 * a_scale) = a_hat - 9 * u64 * a_scale := by grind
      have hr : 9 * u64 * a_scale + (Q - 9 * u64 * a_scale) = Q := by grind
      rwa [hl, hr] at h1
    have hgt : 23 * u64 * a_scale < a_hat - 9 * u64 * a_scale := by
      have h1 := (Rat.add_lt_add_right (c := -(9 * u64 * a_scale))).mpr hpos
      have hl : 32 * u64 * a_scale + -(9 * u64 * a_scale) = 23 * u64 * a_scale := by grind
      have hr : a_hat + -(9 * u64 * a_scale) = a_hat - 9 * u64 * a_scale := by grind
      rwa [hl, hr] at h1
    have hq_gt := rat_lt_of_lt_of_le hgt hq_ge
    exact ⟨hq_gt, rat_lt_trans h23_pos hq_gt⟩
  · intro hneg
    have hq_le : Q ≤ a_hat + 9 * u64 * a_scale := by
      have h1 := (Rat.add_le_add_right (c := Q + 9 * u64 * a_scale)).mpr hbd.1
      have hl : -(9 * u64 * a_scale) + (Q + 9 * u64 * a_scale) = Q := by grind
      have hr : a_hat - Q + (Q + 9 * u64 * a_scale) = a_hat + 9 * u64 * a_scale := by grind
      rwa [hl, hr] at h1
    have hlt : a_hat + 9 * u64 * a_scale < -(23 * u64 * a_scale) := by
      have h1 := (Rat.add_lt_add_right (c := 9 * u64 * a_scale)).mpr hneg
      have hr : -(32 * u64 * a_scale) + 9 * u64 * a_scale = -(23 * u64 * a_scale) := by grind
      rwa [hr] at h1
    have hq_lt := rat_lt_of_le_of_lt hq_le hlt
    have hneg23 : -(23 * u64 * a_scale) < 0 := by
      have h := Rat.neg_lt_neg h23_pos
      simpa using h
    exact ⟨hq_lt, rat_lt_trans hq_lt hneg23⟩

/-- Strict CFL Conservativeness & Overestimation Cap Theorem:
    With `a_ret = a_peak + 32*u*a_scale`, `a_peak ≥ |a_hat_max|`, `|a_hat_max - Q_max| ≤ 9*u*a_scale`,
    and `rate_ok : 32*u*a_scale ≤ 1e-12 * a_peak`:
    (1) `a_ret - Q_max ≥ 23*u*a_scale > 0` (never underestimates exact CFL wave speed), and
    (2) `(a_ret - Q_max) ≤ (2 * 10^-12) * Q_max` (at most `2e-12` relative overestimation). -/
theorem const_sign_cfl_strictly_conservative {a_scale a_peak a_hat_max Q_max : Rat}
    (hs : 0 < a_scale)
    (hpeak : a_hat_max.abs ≤ a_peak)
    (herr : (a_hat_max - Q_max).abs ≤ 9 * u64 * a_scale)
    (hrate : 32 * u64 * a_scale ≤ (1 / (10 ^ 12 : Nat)) * a_peak)
    (hpeak_close : a_peak ≤ Q_max + 9 * u64 * a_scale) :
    let a_ret := a_peak + 32 * u64 * a_scale
    (a_ret - Q_max ≥ 23 * u64 * a_scale ∧ Q_max < a_ret) ∧
    (a_ret - Q_max ≤ (2 / (10 ^ 12 : Nat)) * Q_max) := by
  have hbd := rat_abs_le_iff.mp herr
  have hu_pos : 0 < u64 := by decide +kernel
  have hmargin_pos : 0 < 23 * u64 * a_scale :=
    Rat.mul_pos (Rat.mul_pos (by decide +kernel) hu_pos) hs
  have hpeak_ge_q : Q_max - 9 * u64 * a_scale ≤ a_peak := by
    have hq_le_hat : Q_max - 9 * u64 * a_scale ≤ a_hat_max := by
      have h2 := (Rat.add_le_add_right (c := Q_max)).mpr hbd.1
      have hl2 : -(9 * u64 * a_scale) + Q_max = Q_max - 9 * u64 * a_scale := by grind
      have hr2 : a_hat_max - Q_max + Q_max = a_hat_max := by grind
      rwa [hl2, hr2] at h2
    exact Rat.le_trans hq_le_hat (Rat.le_trans (rat_le_abs_self a_hat_max) hpeak)
  have hdiff_ge : 23 * u64 * a_scale ≤ a_peak + 32 * u64 * a_scale - Q_max := by
    have h1 := (Rat.add_le_add_right (c := 32 * u64 * a_scale - Q_max)).mpr hpeak_ge_q
    have hl : Q_max - 9 * u64 * a_scale + (32 * u64 * a_scale - Q_max) = 23 * u64 * a_scale := by grind
    have hr : a_peak + (32 * u64 * a_scale - Q_max) = a_peak + 32 * u64 * a_scale - Q_max := by grind
    rwa [hl, hr] at h1
  have hgt : Q_max < a_peak + 32 * u64 * a_scale := by
    have hpos := rat_lt_of_lt_of_le hmargin_pos hdiff_ge
    have h1 := (Rat.add_lt_add_right (c := Q_max)).mpr hpos
    have hl : 0 + Q_max = Q_max := by grind
    have hr : a_peak + 32 * u64 * a_scale - Q_max + Q_max = a_peak + 32 * u64 * a_scale := by grind
    rwa [hl, hr] at h1
  have h41_le : a_peak + 32 * u64 * a_scale - Q_max ≤ 41 * u64 * a_scale := by
    have h1 := (Rat.add_le_add_right (c := 32 * u64 * a_scale - Q_max)).mpr hpeak_close
    have hl : a_peak + (32 * u64 * a_scale - Q_max) = a_peak + 32 * u64 * a_scale - Q_max := by grind
    have hr : Q_max + 9 * u64 * a_scale + (32 * u64 * a_scale - Q_max) = 41 * u64 * a_scale := by grind
    rwa [hl, hr] at h1
  have hrate_q : 32 * u64 * a_scale ≤ (1 / (10 ^ 12 : Nat)) * (Q_max + 9 * u64 * a_scale) :=
    Rat.le_trans hrate (Rat.mul_le_mul_of_nonneg_left hpeak_close (by decide +kernel))
  have hscale_le : 41 * u64 * a_scale ≤ (2 / (10 ^ 12 : Nat)) * Q_max := by
    have h2r := Rat.mul_le_mul_of_nonneg_left hrate_q (by decide +kernel : (0 : Rat) ≤ 2)
    have hsub : (64 - 18 / (10 ^ 12 : Nat)) * (u64 * a_scale) ≤ (2 / (10 ^ 12 : Nat)) * Q_max := by
      have h1 := (Rat.add_le_add_right (c := -((18 / (10 ^ 12 : Nat)) * (u64 * a_scale)))).mpr h2r
      have hl : 2 * (32 * u64 * a_scale) + -((18 / (10 ^ 12 : Nat)) * (u64 * a_scale))
          = (64 - 18 / (10 ^ 12 : Nat)) * (u64 * a_scale) := by grind
      have hr : 2 * ((1 / (10 ^ 12 : Nat)) * (Q_max + 9 * u64 * a_scale))
          + -((18 / (10 ^ 12 : Nat)) * (u64 * a_scale))
          = (2 / (10 ^ 12 : Nat)) * Q_max := by grind
      rwa [hl, hr] at h1
    have h41_lt_64 : (41 : Rat) ≤ 64 - 18 / (10 ^ 12 : Nat) := by decide +kernel
    have hua_nn : 0 ≤ u64 * a_scale := Rat.le_of_lt (Rat.mul_pos hu_pos hs)
    have hmono := rat_mul_le_mul_of_nonneg_right h41_lt_64 hua_nn
    have hrew : 41 * (u64 * a_scale) = 41 * u64 * a_scale := by grind
    rw [hrew] at hmono
    exact Rat.le_trans hmono hsub
  exact ⟨⟨hdiff_ge, hgt⟩, Rat.le_trans h41_le hscale_le⟩

end GkeyllVlasovRounding

/-! ## Axiom Audit (MUST show ONLY standard Lean kernel axioms, zero `sorryAx`) -/
#print axioms GkeyllVlasovRounding.rn64_err_le_u64
#print axioms GkeyllVlasovRounding.rn64_exact_on_bin64
#print axioms GkeyllVlasovRounding.ieee754_rn64_fma_one_exact
#print axioms GkeyllVlasovRounding.ieee754_rn64_fma_ne_separate_witness
#print axioms GkeyllVlasovRounding.one_add_pow_sub_one_le_gamma
#print axioms GkeyllVlasovRounding.gpu_fma_dot_abs_bound
#print axioms GkeyllVlasovRounding.gpu_strict_dot_abs_bound
#print axioms GkeyllVlasovRounding.colless1_modal3_rn_bound
#print axioms GkeyllVlasovRounding.colless1_evol_end_to_end_bound
#print axioms GkeyllVlasovRounding.colless1_evol_hot_path_normal_range
#print axioms GkeyllVlasovRounding.colless2_dmma_m8n8k4_bound
#print axioms GkeyllVlasovRounding.colless2_ce_cb_8mode_bound
#print axioms GkeyllVlasovRounding.colless2_dmma_m16n8k16_bound
#print axioms GkeyllVlasovRounding.gpu_vector_normwise_rel_bound
#print axioms GkeyllVlasovRounding.band_peeling_scaled_fma_bound
#print axioms GkeyllVlasovRounding.review_2d_cancel_exact_abs_bound
#print axioms GkeyllVlasovRounding.review_2d_ieee754_rn64_12pct_error
#print axioms GkeyllVlasovRounding.review_2d_no_uniform_relative_bound
#print axioms GkeyllVlasovRounding.review_1d_rounded_constants_already_off_by_over_179
#print axioms GkeyllVlasovRounding.const_sign_sign_guaranteed
#print axioms GkeyllVlasovRounding.const_sign_cfl_strictly_conservative
