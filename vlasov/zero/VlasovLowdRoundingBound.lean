/-
  Gkeyll Vlasov-Maxwell m37 low-dimensional GPU kernels (1x2v & 2x2v serendipity p=2)
  `opt/m37-vl-lowd @ ed46f931f` — Machine-Checked IEEE-754 Binary64 Rounding-Error,
  Constant-Correctness, Normal-Range and const_sign CFL Proofs in Lean 4 (4.33.0).

  Zero external dependencies (pure Lean 4 core `Init` over exact `Rat`).
  Zero `sorry`, zero custom axioms (EVERY theorem audited via `#print axioms` at the end).

  Reuses verbatim the baseline `VlasovRoundingBound.lean` infrastructure (exact unbiased
  normal-range IEEE-754 RN-even `rn64` / `IEEE754RN64Model`, Higham `gamma_n`, band lemmas)
  and adds:
  L1. `rn64_grid`: sharp grid preservation of RN-even (`z ∈ 2^G ℤ ⇒ rn64 z ∈ 2^G ℤ`).
  L2. `FExpr`/`Eval`: rounding-relation semantics in which EVERY `fma` may run fused or as
      separate mul+add and every `a*b + c` may be contracted (covers HostWarp strict
      `-ffp-contract=off`, CUDA `GKYL_FP_CONTRACT_OFF`, CUDA default `--fmad=true`, and any
      mixture), with ONE generic theorem `eval_err`: `|fl - ex| ≤ ((1+u)^depth - 1) * mag`.
  L3. `eval_band_hw`: band calculus proving that EVERY rounding argument (even after
      catastrophic cancellation) is in the binary64 normal range, so `rn64` coincides with
      bounded-exponent hardware at every step (subnormal / underflow / overflow immunity).
  L4. Exact-constant theorems: every landed 2v literal (`DH_LIN = sqrt(3)/2`,
      `DH_QUAD = 3*sqrt(5)/2`, `C0 = 1/sqrt(2)`, `M1D_C*`, `X_1d` entries, `GL4_AX*` and the
      ed46f931f-FIXED `C12_D1_GL4_{0,1}`) is the correctly-rounded (0-ULP) binary64 value of
      its closed form; the OLD `D1_GL4` literals are proved NOT correctly rounded; the 2v
      dH/dv constants are exactly `sqrt(2)` times the 3v ones (`M_dd`/`sqrt(2)` scaling).
  L5. 1x2v landed `E_vol` hot mode and `Bz_vol` hot path: absolute error bounds + normal range.
  L6. 2x2v landed `E_vol` (full landed guard domain) and `Bz_vol` (tight `±120` domain) error
      bounds + normal range, and a machine-checked statement that the band certificate does
      NOT close for 2x2v `Bz_vol` on the landed `±200` guard domain (reported as a finding).
  L7. 2x2v `const_sign` conservative CFL: `amax_peak + margin_max ≥ |Q_j| + 58 u S_j` for
      every GL4 node and the rounded `amax_cfl ≥ Q_max`; sign preservation; overestimate cap.
-/

namespace GkeyllVlasovLowdRounding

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


/-! ## Section L1: Dyadic-Grid Algebra & Grid-Preserving `rn64` (new for `m37` 2v kernels)

The baseline `rn64_preserves_band_and_grid` loses 52 binary orders of grid resolution per
rounding.  For the 2v kernels (products of up to 5 hot-path inputs) we need the sharp fact that
round-to-nearest of a value on the grid `2^G` stays on the grid `2^G` (`rn64_grid`). -/

theorem grid_relax {x : Rat} {g g' : Int} (hle : g' ≤ g) (hx : isDyadicGrid g x) :
    isDyadicGrid g' x := by
  rcases hx with ⟨k, hk⟩
  have hd : ∃ d : Nat, g = g' + (d : Int) := ⟨(g - g').toNat, by omega⟩
  rcases hd with ⟨d, rfl⟩
  refine ⟨k * ((2 ^ d : Nat) : Int), ?_⟩
  rw [hk, rat_pow2_add]
  have hcast : ((k * ((2 ^ d : Nat) : Int) : Int) : Rat) = (k : Rat) * ((2 ^ d : Nat) : Rat) := by
    grind
  rw [hcast]
  change (k : Rat) * (pow2 g' * ((2 ^ d : Nat) : Rat)) = (k : Rat) * ((2 ^ d : Nat) : Rat) * pow2 g'
  grind

theorem dyadicGrid_zero (g : Int) : isDyadicGrid g 0 := ⟨0, by simp⟩

theorem dyadicGrid_mul {g1 g2 : Int} {x y : Rat}
    (hx : isDyadicGrid g1 x) (hy : isDyadicGrid g2 y) : isDyadicGrid (g1 + g2) (x * y) := by
  rcases hx with ⟨kx, rfl⟩
  rcases hy with ⟨ky, rfl⟩
  refine ⟨kx * ky, ?_⟩
  have hcast : ((kx * ky : Int) : Rat) = (kx : Rat) * (ky : Rat) := by grind
  rw [hcast, rat_pow2_add]; grind

theorem dyadicGrid_neg {g : Int} {x : Rat} (hx : isDyadicGrid g x) : isDyadicGrid g (-x) := by
  rcases hx with ⟨k, rfl⟩
  refine ⟨-k, ?_⟩
  have hcast : ((-k : Int) : Rat) = -(k : Rat) := by grind
  rw [hcast]; grind

theorem int_pos_of_mul_pow2_pos {k : Int} {G : Int} (h : 0 < (k : Rat) * pow2 G) : 0 < k := by
  cases Int.lt_or_le 0 k with
  | inl hk => exact hk
  | inr hk =>
    exfalso
    have hn : ∃ n : Nat, k = -((n : Int)) := ⟨(-k).toNat, by omega⟩
    rcases hn with ⟨n, rfl⟩
    rw [rat_int_cast_neg_nat] at h
    have hle : -(n : Rat) * pow2 G ≤ 0 := by
      have h1 : 0 ≤ (n : Rat) * pow2 G := Rat.mul_nonneg (nat_cast_nonneg_rat n) (rat_pow2_nonneg G)
      have h2 : -(n : Rat) * pow2 G = -((n : Rat) * pow2 G) := by grind
      rw [h2]
      have h3 := Rat.neg_le_neg h1
      simpa using h3
    exact (Rat.lt_irrefl (a := (0 : Rat))) (rat_lt_of_lt_of_le h hle)

theorem rat_int_cast_nat (n : Nat) : ((n : Int) : Rat) = (n : Rat) := by
  apply Rat.ext <;> simp

/-- Sharp grid preservation of exact normal-range IEEE-754 RN-even (positive branch). -/
theorem rn64Pos_grid {G : Int} {ax : Rat} (hax : 0 < ax) (hg : isDyadicGrid G ax) :
    isDyadicGrid G (rn64Pos ax) := by
  have hdef : rn64Pos ax =
      ((roundHalfEvenNat (ax * pow2 (52 - binExp ax)).num.natAbs
          (ax * pow2 (52 - binExp ax)).den : Nat) : Rat) * pow2 (binExp ax - 52) := rfl
  rw [hdef]
  generalize hE : binExp ax = E
  by_cases hcase : G ≤ E - 52
  · generalize roundHalfEvenNat (ax * pow2 (52 - E)).num.natAbs (ax * pow2 (52 - E)).den = N
    refine grid_relax hcase ⟨((N : Nat) : Int), ?_⟩
    rw [rat_int_cast_nat]
  · rcases hg with ⟨k, hk⟩
    have hk_pos : 0 < k := int_pos_of_mul_pow2_pos (by rw [← hk]; exact hax)
    have hd : ∃ d : Nat, G + (52 - E) = ((d : Nat) : Int) := ⟨(G + (52 - E)).toNat, by omega⟩
    rcases hd with ⟨d, hd⟩
    have hn : ∃ n : Nat, k = (n : Int) := ⟨k.toNat, by omega⟩
    rcases hn with ⟨n, rfl⟩
    have hy0 : ax * pow2 (52 - E) = ((n * 2 ^ d : Nat) : Rat) := by
      rw [hk, Rat.mul_assoc, ← rat_pow2_add, hd]
      change ((n : Int) : Rat) * ((2 ^ d : Nat) : Rat) = ((n * 2 ^ d : Nat) : Rat)
      rw [rat_int_cast_nat]; grind
    generalize hM : n * 2 ^ d = M at hy0
    rw [hy0]
    have hnum : ((M : Rat)).num.natAbs = M := by simp
    have hden : ((M : Rat)).den = 1 := by simp
    rw [hnum, hden]
    have hr : roundHalfEvenNat M 1 = M := by
      unfold roundHalfEvenNat
      simp only [Nat.div_one, Nat.mod_one]
      rfl
    rw [hr]
    have hback : (M : Rat) * pow2 (E - 52) = ax := by
      rw [← hy0, Rat.mul_assoc, ← rat_pow2_add]
      have hz : (52 - E) + (E - 52) = 0 := by omega
      rw [hz]
      have h1 : pow2 0 = 1 := by decide +kernel
      rw [h1, Rat.mul_one]
    rw [hback]
    exact ⟨(n : Int), hk⟩

/-- Sharp grid preservation: `rn64` maps the dyadic grid `2^G` into itself. -/
theorem rn64_grid {G : Int} {z : Rat} (hg : isDyadicGrid G z) : isDyadicGrid G (rn64 z) := by
  unfold rn64
  by_cases hz : (z == 0) = true
  · rw [if_pos hz]; exact dyadicGrid_zero G
  · rw [if_neg hz]
    have hz_ne : z ≠ 0 := by simpa using hz
    by_cases hneg : z < 0
    · rw [if_pos hneg]
      have hpos : 0 < -z := by
        have h := Rat.neg_lt_neg hneg; simpa using h
      exact dyadicGrid_neg (rn64Pos_grid hpos (dyadicGrid_neg hg))
    · rw [if_neg hneg]
      have hpos : 0 < z := by
        cases @Rat.le_total 0 z with
        | inl h0 => exact Rat.lt_iff_le_and_ne.mpr ⟨h0, hz_ne.symm⟩
        | inr h0 => exact False.elim (hneg (Rat.lt_iff_le_and_ne.mpr ⟨h0, hz_ne⟩))
      exact rn64Pos_grid hpos hg

/-! ### Band invariant `BandInv lo g h v`: `v = 0 ∨ 2^lo ≤ |v|`, `|v| ≤ 2^h`, `v ∈ 2^g ℤ`. -/

def BandInv (lo g h : Int) (v : Rat) : Prop :=
  (v = 0 ∨ pow2 lo ≤ v.abs) ∧ v.abs ≤ pow2 h ∧ isDyadicGrid g v

theorem rat_abs_zero : (0 : Rat).abs = 0 := by decide +kernel

theorem bandInv_zero (lo g h : Int) : BandInv lo g h 0 :=
  ⟨Or.inl rfl, by rw [rat_abs_zero]; exact rat_pow2_nonneg h, dyadicGrid_zero g⟩

theorem bandInv_weaken {lo g h lo' g' h' : Int} {v : Rat}
    (hl : lo' ≤ lo) (hg : g' ≤ g) (hh : h ≤ h') (hb : BandInv lo g h v) : BandInv lo' g' h' v :=
  ⟨hb.1.elim Or.inl (fun hx => Or.inr (Rat.le_trans (rat_pow2_mono hl) hx)),
   Rat.le_trans hb.2.1 (rat_pow2_mono hh), grid_relax hg hb.2.2⟩

theorem bandInv_neg {lo g h : Int} {v : Rat} (hb : BandInv lo g h v) : BandInv lo g h (-v) := by
  refine ⟨?_, ?_, dyadicGrid_neg hb.2.2⟩
  · rcases hb.1 with h0 | hx
    · exact Or.inl (by rw [h0]; decide +kernel)
    · exact Or.inr (by rw [rat_abs_neg]; exact hx)
  · rw [rat_abs_neg]; exact hb.2.1

theorem bandInv_prod {la ga ha lb gb hb : Int} {x y : Rat}
    (hx : BandInv la ga ha x) (hy : BandInv lb gb hb y) :
    BandInv (la + lb) (ga + gb) (ha + hb) (x * y) := by
  refine ⟨?_, ?_, dyadicGrid_mul hx.2.2 hy.2.2⟩
  · rcases hx.1 with hx0 | hxg
    · exact Or.inl (by rw [hx0]; grind)
    · rcases hy.1 with hy0 | hyg
      · exact Or.inl (by rw [hy0]; grind)
      · refine Or.inr ?_
        rw [rat_pow2_add, rat_abs_mul]
        exact rat_mul_le_mul_nonneg (rat_pow2_nonneg la) (rat_pow2_nonneg lb) hxg hyg
  · rw [rat_pow2_add, rat_abs_mul]
    exact rat_mul_le_mul_nonneg Rat.abs_nonneg Rat.abs_nonneg hx.2.1 hy.2.1

theorem pow2_add_self_le {a b : Int} : pow2 a + pow2 b ≤ pow2 (max a b + 1) := by
  have ha := rat_pow2_mono (Int.le_max_left a b)
  have hb := rat_pow2_mono (Int.le_max_right a b)
  have hs := rat_add_le_add ha hb
  have hp : pow2 (max a b) + pow2 (max a b) = pow2 (max a b + 1) := by
    have h2 : pow2 (max a b) + pow2 (max a b) = (2 : Rat) * pow2 (max a b) := by grind
    rw [h2]
    change pow2 (1 : Int) * pow2 (max a b) = pow2 (max a b + 1)
    rw [← rat_pow2_add]; exact congrArg pow2 (by omega)
  rwa [hp] at hs

theorem bandInv_sum {la ga ha lb gb hb : Int} {x y : Rat}
    (hx : BandInv la ga ha x) (hy : BandInv lb gb hb y) :
    BandInv (min ga gb) (min ga gb) (max ha hb + 1) (x + y) := by
  have hgx := grid_relax (Int.min_le_left ga gb) hx.2.2
  have hgy := grid_relax (Int.min_le_right ga gb) hy.2.2
  have hgs := dyadicGrid_add hgx hgy
  refine ⟨?_, ?_, hgs⟩
  · by_cases h0 : x + y = 0
    · exact Or.inl h0
    · exact Or.inr (dyadicGrid_nonzero_ge hgs h0)
  · exact Rat.le_trans (Rat.le_trans (rat_abs_add_le x y) (rat_add_le_add hx.2.1 hy.2.1))
      pow2_add_self_le

theorem bandInv_round {lo g h : Int} {z : Rat} (hb : BandInv lo g h z) :
    BandInv lo g (h + 1) (rn64 z) := by
  have hr := rn64_preserves_band_and_grid hb.1 hb.2.1
  exact ⟨hr.1, hr.2.1, rn64_grid hb.2.2⟩

/-- Strict IEEE-754 binary64 normal range for an exact pre-rounding argument `z`:
    `z = 0` or `2^-1022 ≤ |z| ≤ 2^1022`.  On such `z`, hardware RN-even (bounded exponent)
    coincides with the unbounded `rn64`, and the result is finite (`|rn64 z| ≤ 2^1023`). -/
def normalZ (z : Rat) : Prop :=
  z = 0 ∨ (pow2 (-1022) ≤ z.abs ∧ z.abs ≤ pow2 1022)

theorem normalZ_of_band {lo g h : Int} {z : Rat} (hb : BandInv lo g h z)
    (hlo : -1022 ≤ lo) (hh : h ≤ 1022) : normalZ z := by
  rcases hb.1 with h0 | hx
  · exact Or.inl h0
  · exact Or.inr ⟨Rat.le_trans (rat_pow2_mono hlo) hx, Rat.le_trans hb.2.1 (rat_pow2_mono hh)⟩

/-! ## Section L2: Rounding-Relation Expression Semantics Covering EVERY Contraction Pattern

`Eval u R e v` says `v` is a possible floating-point value of expression `e` when every
rounding `z ↦ v` satisfies `R z v`.  Each `fma` node may execute fused (`fma.rn.f64`) OR
as separate mul+add (`GKYL_FP_CONTRACT_OFF` / `-ffp-contract=off`), and each `add (mul a b) c`
/ `add c (mul a b)` node may additionally be contracted by `nvcc --fmad=true`; so one theorem
covers the HostWarp strict build, the CUDA FAST build and any mixed contraction choice. -/

/-- Expression trees over an input environment `ρ : Nat → Rat`: `var i` is a binary64 kernel
    input `ρ i`, `cst x` a binary64 literal constant, `rin i k j` a PRE-ROUNDED value within
    `((1+u)^k - 1) * ρ j` of the exact `ρ i` with condition weight `ρ j ≥ |ρ i|` (e.g. the
    correctly-rounded `1.0 / jacob_vel`, `k = 1`, `ρ j = |ρ i|`; or a shared-memory `C_E/C_Bz`
    entry built by `gkyl_vc_p2_build_cg_8x8_lane`, `k = 3`, discharged by `cg_entry_*`).
    Leaves carry their declared band `(lo, g, h)`; builders are CLOSED terms, so depth,
    band and safety of every kernel instance are decided by the Lean kernel (`decide`). -/
inductive FExpr where
  | var (i : Nat) (lo g h : Int)
  | cst (x : Rat) (lo g h : Int)
  | rin (i : Nat) (k : Nat) (j : Nat) (lo g h : Int)
  | neg (a : FExpr)
  | mul (a b : FExpr)
  | add (a b : FExpr)
  | fma (a b c : FExpr)
  /-- `fma(a, b, 0.0)`: an FMA (fused, or strict mul-then-add) whose accumulator is an exact
      `+0.0` (first chain step / a contribution added to a zero accumulator). -/
  | fma0 (a b : FExpr)

namespace FExpr

/-- Exact real value with the binary64 input/constant values. -/
def ex (ρ : Nat → Rat) : FExpr → Rat
  | var i _ _ _ => ρ i
  | cst x _ _ _ => x
  | rin i _ _ _ _ _ => ρ i
  | neg a => -(ex ρ a)
  | mul a b => ex ρ a * ex ρ b
  | add a b => ex ρ a + ex ρ b
  | fma a b c => ex ρ a * ex ρ b + ex ρ c
  | fma0 a b => ex ρ a * ex ρ b

/-- Positive condition-weight (`|.|` pushed to the leaves). -/
def mag (ρ : Nat → Rat) : FExpr → Rat
  | var i _ _ _ => (ρ i).abs
  | cst x _ _ _ => x.abs
  | rin _ _ j _ _ _ => ρ j
  | neg a => mag ρ a
  | mul a b => mag ρ a * mag ρ b
  | add a b => mag ρ a + mag ρ b
  | fma a b c => mag ρ a * mag ρ b + mag ρ c
  | fma0 a b => mag ρ a * mag ρ b

/-- Rounding depth (conservative unfused count for `fma`, valid for both executions). -/
def depth : FExpr → Nat
  | var _ _ _ _ => 0
  | cst _ _ _ _ => 0
  | rin _ k _ _ _ _ => k
  | neg a => depth a
  | mul a b => depth a + depth b + 1
  | add a b => max (depth a) (depth b) + 1
  | fma a b c => max (depth a + depth b + 1) (depth c) + 1
  | fma0 a b => depth a + depth b + 2

/-- Band calculus `(lo, g, h)`. -/
def band : FExpr → Int × Int × Int
  | var _ lo g h => (lo, g, h)
  | cst _ lo g h => (lo, g, h)
  | rin _ _ _ lo g h => (lo, g, h)
  | neg a => band a
  | mul a b => ((band a).1 + (band b).1, (band a).2.1 + (band b).2.1, (band a).2.2 + (band b).2.2 + 1)
  | add a b =>
    (min (band a).2.1 (band b).2.1, min (band a).2.1 (band b).2.1, max (band a).2.2 (band b).2.2 + 2)
  | fma a b c =>
    (min ((band a).2.1 + (band b).2.1) (band c).2.1, min ((band a).2.1 + (band b).2.1) (band c).2.1,
     max ((band a).2.2 + (band b).2.2 + 1) (band c).2.2 + 2)
  | fma0 a b => ((band a).1 + (band b).1, (band a).2.1 + (band b).2.1, (band a).2.2 + (band b).2.2 + 2)

/-- Every rounding node's exact pre-rounding argument is provably in the normal range. -/
def safe : FExpr → Bool
  | var _ _ _ _ => true
  | cst _ _ _ _ => true
  | rin _ _ _ _ _ _ => true
  | neg a => safe a
  | mul a b => safe a && safe b &&
      decide (-1022 ≤ (band a).1 + (band b).1) && decide ((band a).2.2 + (band b).2.2 ≤ 1022)
  | add a b => safe a && safe b &&
      decide (-1022 ≤ min (band a).2.1 (band b).2.1) && decide (max (band a).2.2 (band b).2.2 + 1 ≤ 1022)
  | fma a b c => safe a && safe b && safe c &&
      decide (-1022 ≤ (band a).1 + (band b).1) && decide ((band a).2.2 + (band b).2.2 ≤ 1022) &&
      decide (-1022 ≤ min ((band a).2.1 + (band b).2.1) (band c).2.1) &&
      decide (max ((band a).2.2 + (band b).2.2 + 1) (band c).2.2 + 1 ≤ 1022)
  | fma0 a b => safe a && safe b &&
      decide (-1022 ≤ (band a).1 + (band b).1) && decide ((band a).2.2 + (band b).2.2 + 1 ≤ 1022)

/-- Leaf hypotheses: every literal input/constant lies in its declared band. -/
def LeafOK (ρ : Nat → Rat) : FExpr → Prop
  | var i lo g h => BandInv lo g h (ρ i)
  | cst x lo g h => BandInv lo g h x
  | rin _ _ _ _ _ _ => True
  | neg a => LeafOK ρ a
  | mul a b => LeafOK ρ a ∧ LeafOK ρ b
  | add a b => LeafOK ρ a ∧ LeafOK ρ b
  | fma a b c => LeafOK ρ a ∧ LeafOK ρ b ∧ LeafOK ρ c
  | fma0 a b => LeafOK ρ a ∧ LeafOK ρ b

end FExpr

inductive Eval (u : Rat) (R : Rat → Rat → Prop) (ρ : Nat → Rat) : FExpr → Rat → Prop where
  | var (i : Nat) (lo g h : Int) : Eval u R ρ (.var i lo g h) (ρ i)
  | cst (x : Rat) (lo g h : Int) : Eval u R ρ (.cst x lo g h) x
  | rin {i j : Nat} {v : Rat} {k : Nat} {lo g h : Int} :
      (v - ρ i).abs ≤ ((1 + u) ^ k - 1) * ρ j → (ρ i).abs ≤ ρ j → BandInv lo g h v →
      Eval u R ρ (.rin i k j lo g h) v
  | neg {a : FExpr} {va : Rat} : Eval u R ρ a va → Eval u R ρ (.neg a) (-va)
  | mul {a b : FExpr} {va vb v : Rat} :
      Eval u R ρ a va → Eval u R ρ b vb → R (va * vb) v → Eval u R ρ (.mul a b) v
  | add {a b : FExpr} {va vb v : Rat} :
      Eval u R ρ a va → Eval u R ρ b vb → R (va + vb) v → Eval u R ρ (.add a b) v
  | addc {a b c : FExpr} {va vb vc v : Rat} :
      Eval u R ρ a va → Eval u R ρ b vb → Eval u R ρ c vc → R (va * vb + vc) v →
      Eval u R ρ (.add (.mul a b) c) v
  | addc' {a b c : FExpr} {va vb vc v : Rat} :
      Eval u R ρ c vc → Eval u R ρ a va → Eval u R ρ b vb → R (vc + va * vb) v →
      Eval u R ρ (.add c (.mul a b)) v
  | fmaF {a b c : FExpr} {va vb vc v : Rat} :
      Eval u R ρ a va → Eval u R ρ b vb → Eval u R ρ c vc → R (va * vb + vc) v → Eval u R ρ (.fma a b c) v
  | fmaS {a b c : FExpr} {va vb vc w v : Rat} :
      Eval u R ρ a va → Eval u R ρ b vb → Eval u R ρ c vc → R (va * vb) w → R (w + vc) v →
      Eval u R ρ (.fma a b c) v
  | fma0F {a b : FExpr} {va vb v : Rat} :
      Eval u R ρ a va → Eval u R ρ b vb → R (va * vb + 0) v → Eval u R ρ (.fma0 a b) v
  | fma0S {a b : FExpr} {va vb w v : Rat} :
      Eval u R ρ a va → Eval u R ρ b vb → R (va * vb) w → R (w + 0) v → Eval u R ρ (.fma0 a b) v

/-- Standard model relation: `|v - z| ≤ u |z|` (every normal-range IEEE-754 rounding). -/
def RU (u : Rat) (z v : Rat) : Prop := (v - z).abs ≤ u * z.abs
/-- Unbounded-exponent IEEE-754 binary64 RN-even. -/
def RN (z v : Rat) : Prop := v = rn64 z
/-- Hardware-faithful RN-even: `rn64` applied to a normal-range argument (no underflow,
    no subnormal, no overflow), where it coincides with bounded-exponent IEEE-754 binary64. -/
def RHW (z v : Rat) : Prop := v = rn64 z ∧ normalZ z

theorem eval_mono {u : Rat} {R R' : Rat → Rat → Prop} (hR : ∀ z v, R z v → R' z v)
    {ρ : Nat → Rat} {e : FExpr} {v : Rat} (h : Eval u R ρ e v) : Eval u R' ρ e v := by
  induction h with
  | var i lo g h => exact Eval.var i lo g h
  | cst x lo g h => exact Eval.cst x lo g h
  | rin h1 h2 h3 => exact Eval.rin h1 h2 h3
  | neg _ ih => exact Eval.neg ih
  | mul _ _ hr iha ihb => exact Eval.mul iha ihb (hR _ _ hr)
  | add _ _ hr iha ihb => exact Eval.add iha ihb (hR _ _ hr)
  | addc _ _ _ hr iha ihb ihc => exact Eval.addc iha ihb ihc (hR _ _ hr)
  | addc' _ _ _ hr ihc iha ihb => exact Eval.addc' ihc iha ihb (hR _ _ hr)
  | fmaF _ _ _ hr iha ihb ihc => exact Eval.fmaF iha ihb ihc (hR _ _ hr)
  | fmaS _ _ _ hw hr iha ihb ihc => exact Eval.fmaS iha ihb ihc (hR _ _ hw) (hR _ _ hr)
  | fma0F _ _ hr iha ihb => exact Eval.fma0F iha ihb (hR _ _ hr)
  | fma0S _ _ hw hr iha ihb => exact Eval.fma0S iha ihb (hR _ _ hw) (hR _ _ hr)

theorem rn_imp_ru {z v : Rat} (h : RN z v) : RU u64 z v := by
  unfold RN at h; unfold RU; rw [h]; exact rn64_err_le_u64 z

/-! ### Generic composed-error lemmas with an explicit rounding hypothesis -/

theorem pow_sub_one_nonneg {u : Rat} (hu : 0 ≤ u) (n : Nat) : 0 ≤ (1 + u) ^ n - 1 := by
  have h1 := rat_one_le_pow_one_add hu n
  have h2 := (Rat.add_le_add_right (c := (-1 : Rat))).mpr h1
  have hl : (1 : Rat) + (-1 : Rat) = 0 := by grind
  have hr : (1 + u) ^ n + (-1 : Rat) = (1 + u) ^ n - 1 := by grind
  rwa [hl, hr] at h2

theorem pow_sub_one_mono {u : Rat} (hu : 0 ≤ u) {a b : Nat} (h : a ≤ b) :
    (1 + u) ^ a - 1 ≤ (1 + u) ^ b - 1 := by
  have hm := rat_pow_one_add_mono hu h
  have hsub := (Rat.add_le_add_right (c := (-1 : Rat))).mpr hm
  have hl : (1 + u) ^ a + (-1 : Rat) = (1 + u) ^ a - 1 := by grind
  have hr : (1 + u) ^ b + (-1 : Rat) = (1 + u) ^ b - 1 := by grind
  rwa [hl, hr] at hsub

theorem abs_le_of_err {u : Rat} {xh x S : Rat} {a : Nat}
    (hx : x.abs ≤ S) (hxe : (xh - x).abs ≤ ((1 + u) ^ a - 1) * S) :
    xh.abs ≤ (1 + u) ^ a * S := by
  have hrew : xh = x + (xh - x) := by grind
  rw [hrew]
  have htr := Rat.le_trans (rat_abs_add_le x (xh - x)) (rat_add_le_add hx hxe)
  have halg : S + ((1 + u) ^ a - 1) * S = (1 + u) ^ a * S := by grind
  rwa [halg] at htr

theorem prod_composed {u : Rat} {xh x Sx yh y Sy : Rat} {a b : Nat}
    (hx : x.abs ≤ Sx) (hy : y.abs ≤ Sy)
    (hxe : (xh - x).abs ≤ ((1 + u) ^ a - 1) * Sx)
    (hye : (yh - y).abs ≤ ((1 + u) ^ b - 1) * Sy) :
    (xh * yh - x * y).abs ≤ ((1 + u) ^ (a + b) - 1) * (Sx * Sy) := by
  have hy_abs := abs_le_of_err hy hye
  have hsplit : xh * yh - x * y = (xh - x) * yh + x * (yh - y) := by grind
  rw [hsplit]
  have htr := rat_abs_add_le ((xh - x) * yh) (x * (yh - y))
  rw [rat_abs_mul, rat_abs_mul] at htr
  have ht1 : (xh - x).abs * yh.abs ≤ (((1 + u) ^ a - 1) * Sx) * ((1 + u) ^ b * Sy) :=
    rat_mul_le_mul_nonneg Rat.abs_nonneg Rat.abs_nonneg hxe hy_abs
  have ht2 : x.abs * (yh - y).abs ≤ Sx * (((1 + u) ^ b - 1) * Sy) :=
    rat_mul_le_mul_nonneg Rat.abs_nonneg Rat.abs_nonneg hx hye
  have hcomb := Rat.le_trans htr (rat_add_le_add ht1 ht2)
  have halg : (((1 + u) ^ a - 1) * Sx) * ((1 + u) ^ b * Sy) + Sx * (((1 + u) ^ b - 1) * Sy)
      = ((1 + u) ^ (a + b) - 1) * (Sx * Sy) := by
    rw [rat_pow_add_nat]; grind
  rwa [halg] at hcomb

theorem sum_composed {u : Rat} (hu : 0 ≤ u) {xh x Sx yh y Sy : Rat} {a b m : Nat}
    (ha : a ≤ m) (hb : b ≤ m)
    (hxe : (xh - x).abs ≤ ((1 + u) ^ a - 1) * Sx) (hye : (yh - y).abs ≤ ((1 + u) ^ b - 1) * Sy)
    (hSx : 0 ≤ Sx) (hSy : 0 ≤ Sy) :
    (xh + yh - (x + y)).abs ≤ ((1 + u) ^ m - 1) * (Sx + Sy) := by
  have hx_m := Rat.le_trans hxe (rat_mul_le_mul_of_nonneg_right (pow_sub_one_mono hu ha) hSx)
  have hy_m := Rat.le_trans hye (rat_mul_le_mul_of_nonneg_right (pow_sub_one_mono hu hb) hSy)
  have hrew : xh + yh - (x + y) = (xh - x) + (yh - y) := by grind
  rw [hrew]
  have htr := Rat.le_trans (rat_abs_add_le (xh - x) (yh - y)) (rat_add_le_add hx_m hy_m)
  have halg : ((1 + u) ^ m - 1) * Sx + ((1 + u) ^ m - 1) * Sy = ((1 + u) ^ m - 1) * (Sx + Sy) := by
    grind
  rwa [halg] at htr

theorem round_composed {u : Rat} (hu : 0 ≤ u) {zh z S r : Rat} {m : Nat}
    (hz : z.abs ≤ S) (hze : (zh - z).abs ≤ ((1 + u) ^ m - 1) * S) (hr : (r - zh).abs ≤ u * zh.abs) :
    (r - z).abs ≤ ((1 + u) ^ (m + 1) - 1) * S := by
  have hzh := abs_le_of_err hz hze
  have h1 := rat_abs_sub_le r zh z
  have h2 := Rat.le_trans hr (Rat.mul_le_mul_of_nonneg_left hzh hu)
  have htot := Rat.le_trans h1 (rat_add_le_add h2 hze)
  have halg : u * ((1 + u) ^ m * S) + ((1 + u) ^ m - 1) * S = ((1 + u) ^ (m + 1) - 1) * S := by
    rw [Rat.pow_succ]; grind
  rwa [halg] at htot

theorem abs_mul_le {x y Sx Sy : Rat} (hx : x.abs ≤ Sx) (hy : y.abs ≤ Sy) : (x * y).abs ≤ Sx * Sy := by
  rw [rat_abs_mul]; exact rat_mul_le_mul_nonneg Rat.abs_nonneg Rat.abs_nonneg hx hy

theorem abs_add_le2 {x y Sx Sy : Rat} (hx : x.abs ≤ Sx) (hy : y.abs ≤ Sy) : (x + y).abs ≤ Sx + Sy :=
  Rat.le_trans (rat_abs_add_le x y) (rat_add_le_add hx hy)

theorem S_nonneg {x S : Rat} (h : x.abs ≤ S) : 0 ≤ S := Rat.le_trans Rat.abs_nonneg h

/-- **Generic Rounding-Error Theorem** (any contraction pattern, any expression tree):
    `|v - ex e| ≤ ((1+u)^depth(e) - 1) * mag(e)` for every `v` with `Eval u (RU u) e v`. -/
theorem leaf_err (u x : Rat) : (x - x).abs ≤ ((1 + u) ^ 0 - 1) * x.abs := by
  have h1 : x - x = 0 := by grind
  rw [h1, Rat.pow_zero, rat_abs_zero]
  have h2 : ((1 : Rat) - 1) * x.abs = 0 := by grind
  rw [h2]; exact Rat.le_refl

theorem eval_err {u : Rat} (hu : 0 ≤ u) {ρ : Nat → Rat} {e : FExpr} {v : Rat}
    (h : Eval u (RU u) ρ e v) :
    (e.ex ρ).abs ≤ e.mag ρ ∧ (v - e.ex ρ).abs ≤ ((1 + u) ^ e.depth - 1) * e.mag ρ := by
  induction h with
  | var i lo g h => exact ⟨Rat.le_refl, leaf_err u (ρ i)⟩
  | cst x lo g h => exact ⟨Rat.le_refl, leaf_err u x⟩
  | rin herr hm _ => exact ⟨hm, herr⟩
  | @neg a va _ ih =>
    simp only [FExpr.ex, FExpr.mag, FExpr.depth]
    refine ⟨by rw [rat_abs_neg]; exact ih.1, ?_⟩
    have h1 : -va - -a.ex ρ = -(va - a.ex ρ) := by grind
    rw [h1, rat_abs_neg]; exact ih.2
  | @mul a b va vb v _ _ hr iha ihb =>
    simp only [FExpr.ex, FExpr.mag, FExpr.depth]
    have hp := prod_composed iha.1 ihb.1 iha.2 ihb.2
    exact ⟨abs_mul_le iha.1 ihb.1, round_composed hu (abs_mul_le iha.1 ihb.1) hp hr⟩
  | @add a b va vb v _ _ hr iha ihb =>
    simp only [FExpr.ex, FExpr.mag, FExpr.depth]
    have hs := sum_composed hu (Nat.le_max_left a.depth b.depth) (Nat.le_max_right a.depth b.depth)
      iha.2 ihb.2 (S_nonneg iha.1) (S_nonneg ihb.1)
    exact ⟨abs_add_le2 iha.1 ihb.1, round_composed hu (abs_add_le2 iha.1 ihb.1) hs hr⟩
  | @addc a b c va vb vc v _ _ _ hr iha ihb ihc =>
    simp only [FExpr.ex, FExpr.mag, FExpr.depth]
    have hp := prod_composed iha.1 ihb.1 iha.2 ihb.2
    have hm1 : a.depth + b.depth ≤ max (a.depth + b.depth + 1) c.depth :=
      Nat.le_trans (Nat.le_succ _) (Nat.le_max_left _ _)
    have hs := sum_composed hu hm1 (Nat.le_max_right _ _) hp ihc.2
      (Rat.mul_nonneg (S_nonneg iha.1) (S_nonneg ihb.1)) (S_nonneg ihc.1)
    have hab := abs_add_le2 (abs_mul_le iha.1 ihb.1) ihc.1
    exact ⟨hab, round_composed hu hab hs hr⟩
  | @addc' a b c va vb vc v _ _ _ hr ihc iha ihb =>
    simp only [FExpr.ex, FExpr.mag, FExpr.depth]
    have hp := prod_composed iha.1 ihb.1 iha.2 ihb.2
    have hm1 : a.depth + b.depth ≤ max c.depth (a.depth + b.depth + 1) :=
      Nat.le_trans (Nat.le_succ _) (Nat.le_max_right _ _)
    have hs := sum_composed hu (Nat.le_max_left _ _) hm1 ihc.2 hp
      (S_nonneg ihc.1) (Rat.mul_nonneg (S_nonneg iha.1) (S_nonneg ihb.1))
    have hab := abs_add_le2 ihc.1 (abs_mul_le iha.1 ihb.1)
    exact ⟨hab, round_composed hu hab hs hr⟩
  | @fmaF a b c va vb vc v _ _ _ hr iha ihb ihc =>
    simp only [FExpr.ex, FExpr.mag, FExpr.depth]
    have hp := prod_composed iha.1 ihb.1 iha.2 ihb.2
    have hm1 : a.depth + b.depth ≤ max (a.depth + b.depth + 1) c.depth :=
      Nat.le_trans (Nat.le_succ _) (Nat.le_max_left _ _)
    have hs := sum_composed hu hm1 (Nat.le_max_right _ _) hp ihc.2
      (Rat.mul_nonneg (S_nonneg iha.1) (S_nonneg ihb.1)) (S_nonneg ihc.1)
    have hab := abs_add_le2 (abs_mul_le iha.1 ihb.1) ihc.1
    exact ⟨hab, round_composed hu hab hs hr⟩
  | @fmaS a b c va vb vc w v _ _ _ hw hr iha ihb ihc =>
    simp only [FExpr.ex, FExpr.mag, FExpr.depth]
    have hp := prod_composed iha.1 ihb.1 iha.2 ihb.2
    have hwe := round_composed hu (abs_mul_le iha.1 ihb.1) hp hw
    have hs := sum_composed hu (Nat.le_max_left _ _) (Nat.le_max_right _ _) hwe ihc.2
      (Rat.mul_nonneg (S_nonneg iha.1) (S_nonneg ihb.1)) (S_nonneg ihc.1)
    have hab := abs_add_le2 (abs_mul_le iha.1 ihb.1) ihc.1
    exact ⟨hab, round_composed hu hab hs hr⟩
  | @fma0F a b va vb v _ _ hr iha ihb =>
    simp only [FExpr.ex, FExpr.mag, FExpr.depth]
    have hp := prod_composed iha.1 ihb.1 iha.2 ihb.2
    have hp0 : (va * vb + 0 - a.ex ρ * b.ex ρ).abs
        ≤ ((1 + u) ^ (a.depth + b.depth) - 1) * (a.mag ρ * b.mag ρ) := by
      rw [Rat.add_zero]; exact hp
    have hab := abs_mul_le iha.1 ihb.1
    have h1 := round_composed hu hab hp0 hr
    have hm := pow_sub_one_mono hu (by omega : a.depth + b.depth + 1 ≤ a.depth + b.depth + 2)
    exact ⟨hab, Rat.le_trans h1 (rat_mul_le_mul_of_nonneg_right hm (S_nonneg hab))⟩
  | @fma0S a b va vb w v _ _ hw hr iha ihb =>
    simp only [FExpr.ex, FExpr.mag, FExpr.depth]
    have hp := prod_composed iha.1 ihb.1 iha.2 ihb.2
    have hab := abs_mul_le iha.1 ihb.1
    have hwe := round_composed hu hab hp hw
    have hw0 : (w + 0 - a.ex ρ * b.ex ρ).abs
        ≤ ((1 + u) ^ (a.depth + b.depth + 1) - 1) * (a.mag ρ * b.mag ρ) := by
      rw [Rat.add_zero]; exact hwe
    exact ⟨hab, round_composed hu hab hw0 hr⟩

/-- Capped form at `u = u64`: if `depth e ≤ D`, `D*u64 < 1` and `γ_D(u64) ≤ cap`, then
    `|v - ex e| ≤ cap * mag e` for every RN-even / standard-model evaluation `v`. -/
theorem eval_err_cap {ρ : Nat → Rat} {e : FExpr} {v : Rat} {D : Nat} {cap : Rat}
    (h : Eval u64 (RU u64) ρ e v) (hD : e.depth ≤ D) (hDu : (D : Rat) * u64 < 1)
    (hcap : gamma u64 D ≤ cap) :
    (v - e.ex ρ).abs ≤ cap * e.mag ρ := by
  have hu : (0 : Rat) ≤ u64 := by decide +kernel
  have he := eval_err hu h
  have hmono := pow_sub_one_mono hu hD
  have hg := one_add_pow_sub_one_le_gamma hu D hDu
  have hc := Rat.le_trans (Rat.le_trans hmono hg) hcap
  exact Rat.le_trans he.2 (rat_mul_le_mul_of_nonneg_right hc (S_nonneg he.1))

/-! ## Section L3: Band Calculus ⇒ Every Rounding Argument Is Normal (Hardware-Faithful) -/

/-- **Normal-Range / Subnormal-Immunity Theorem** (any expression, any contraction pattern):
    if `safe e` and all leaves lie in their bands, every `rn64` evaluation of `e` (a) lies in
    `band e` and (b) is ALSO an evaluation in which every rounding argument is normal
    (`RHW`), i.e. coincides step-by-step with bounded-exponent IEEE-754 hardware (no
    underflow, no subnormal, no overflow at ANY intermediate, even after cancellation). -/
theorem eval_band_hw {u : Rat} {ρ : Nat → Rat} {e : FExpr} {v : Rat} (h : Eval u RN ρ e v) :
    e.safe = true → e.LeafOK ρ →
      BandInv e.band.1 e.band.2.1 e.band.2.2 v ∧ Eval u RHW ρ e v := by
  induction h with
  | var i lo g h =>
    intro _ hl
    exact ⟨hl, Eval.var i lo g h⟩
  | cst x lo g h =>
    intro _ hl
    exact ⟨hl, Eval.cst x lo g h⟩
  | rin h1 h2 h3 =>
    intro _ _
    exact ⟨h3, Eval.rin h1 h2 h3⟩
  | neg _ ih =>
    intro hs hl
    have r := ih hs hl
    exact ⟨bandInv_neg r.1, Eval.neg r.2⟩
  | @mul a b va vb v _ _ hr iha ihb =>
    intro hs hl
    simp only [FExpr.band]
    simp only [FExpr.safe, Bool.and_eq_true, decide_eq_true_eq] at hs
    obtain ⟨⟨⟨hsa, hsb⟩, hlo⟩, hhi⟩ := hs
    have ra := iha hsa hl.1
    have rb := ihb hsb hl.2
    have hz := bandInv_prod ra.1 rb.1
    have hv : v = rn64 (va * vb) := hr
    refine ⟨?_, Eval.mul ra.2 rb.2 ⟨hv, normalZ_of_band hz hlo hhi⟩⟩
    rw [hv]; exact bandInv_round hz
  | @add a b va vb v _ _ hr iha ihb =>
    intro hs hl
    simp only [FExpr.band]
    simp only [FExpr.safe, Bool.and_eq_true, decide_eq_true_eq] at hs
    obtain ⟨⟨⟨hsa, hsb⟩, hlo⟩, hhi⟩ := hs
    have ra := iha hsa hl.1
    have rb := ihb hsb hl.2
    have hz := bandInv_sum ra.1 rb.1
    have hv : v = rn64 (va + vb) := hr
    refine ⟨?_, Eval.add ra.2 rb.2 ⟨hv, normalZ_of_band hz hlo hhi⟩⟩
    rw [hv]
    exact bandInv_weaken (Int.le_refl _) (Int.le_refl _) (by omega) (bandInv_round hz)
  | @addc a b c va vb vc v _ _ _ hr iha ihb ihc =>
    intro hs hl
    simp only [FExpr.band]
    simp only [FExpr.safe, Bool.and_eq_true, decide_eq_true_eq] at hs
    obtain ⟨⟨⟨⟨⟨⟨hsa, hsb⟩, _⟩, _⟩, hsc⟩, hlo⟩, hhi⟩ := hs
    have ra := iha hsa hl.1.1
    have rb := ihb hsb hl.1.2
    have rc := ihc hsc hl.2
    have hz := bandInv_sum (bandInv_prod ra.1 rb.1) rc.1
    have hz' := bandInv_weaken (Int.le_refl _) (Int.le_refl _)
      (h' := max (a.band.2.2 + b.band.2.2 + 1) c.band.2.2 + 1) (by omega) hz
    have hv : v = rn64 (va * vb + vc) := hr
    refine ⟨?_, Eval.addc ra.2 rb.2 rc.2 ⟨hv, normalZ_of_band hz' hlo hhi⟩⟩
    rw [hv]
    exact bandInv_weaken (Int.le_refl _) (Int.le_refl _) (by omega) (bandInv_round hz')
  | @addc' a b c va vb vc v _ _ _ hr ihc iha ihb =>
    intro hs hl
    simp only [FExpr.band]
    simp only [FExpr.safe, Bool.and_eq_true, decide_eq_true_eq] at hs
    obtain ⟨⟨⟨hsc, ⟨⟨⟨hsa, hsb⟩, _⟩, _⟩⟩, hlo⟩, hhi⟩ := hs
    have ra := iha hsa hl.2.1
    have rb := ihb hsb hl.2.2
    have rc := ihc hsc hl.1
    have hz := bandInv_sum rc.1 (bandInv_prod ra.1 rb.1)
    have hz' := bandInv_weaken (Int.le_refl _) (Int.le_refl _)
      (h' := max c.band.2.2 (a.band.2.2 + b.band.2.2 + 1) + 1) (by omega) hz
    have hv : v = rn64 (vc + va * vb) := hr
    refine ⟨?_, Eval.addc' rc.2 ra.2 rb.2 ⟨hv, normalZ_of_band hz' hlo hhi⟩⟩
    rw [hv]
    exact bandInv_weaken (Int.le_refl _) (Int.le_refl _) (by omega) (bandInv_round hz')
  | @fmaF a b c va vb vc v _ _ _ hr iha ihb ihc =>
    intro hs hl
    simp only [FExpr.band]
    simp only [FExpr.safe, Bool.and_eq_true, decide_eq_true_eq] at hs
    obtain ⟨⟨⟨⟨⟨⟨hsa, hsb⟩, hsc⟩, _⟩, _⟩, hlo⟩, hhi⟩ := hs
    have ra := iha hsa hl.1
    have rb := ihb hsb hl.2.1
    have rc := ihc hsc hl.2.2
    have hz := bandInv_sum (bandInv_prod ra.1 rb.1) rc.1
    have hz' := bandInv_weaken (Int.le_refl _) (Int.le_refl _)
      (h' := max (a.band.2.2 + b.band.2.2 + 1) c.band.2.2 + 1) (by omega) hz
    have hv : v = rn64 (va * vb + vc) := hr
    refine ⟨?_, Eval.fmaF ra.2 rb.2 rc.2 ⟨hv, normalZ_of_band hz' hlo hhi⟩⟩
    rw [hv]
    exact bandInv_weaken (Int.le_refl _) (Int.le_refl _) (by omega) (bandInv_round hz')
  | @fmaS a b c va vb vc w v _ _ _ hw hr iha ihb ihc =>
    intro hs hl
    simp only [FExpr.band]
    simp only [FExpr.safe, Bool.and_eq_true, decide_eq_true_eq] at hs
    obtain ⟨⟨⟨⟨⟨⟨hsa, hsb⟩, hsc⟩, hplo⟩, hphi⟩, hlo⟩, hhi⟩ := hs
    have ra := iha hsa hl.1
    have rb := ihb hsb hl.2.1
    have rc := ihc hsc hl.2.2
    have hp := bandInv_prod ra.1 rb.1
    have hwv : w = rn64 (va * vb) := hw
    have hwb : BandInv (a.band.1 + b.band.1) (a.band.2.1 + b.band.2.1)
        (a.band.2.2 + b.band.2.2 + 1) w := by rw [hwv]; exact bandInv_round hp
    have hz := bandInv_sum hwb rc.1
    have hv : v = rn64 (w + vc) := hr
    refine ⟨?_, Eval.fmaS ra.2 rb.2 rc.2 ⟨hwv, normalZ_of_band hp hplo hphi⟩
      ⟨hv, normalZ_of_band hz hlo hhi⟩⟩
    rw [hv]
    exact bandInv_weaken (Int.le_refl _) (Int.le_refl _) (by omega) (bandInv_round hz)
  | @fma0F a b va vb v _ _ hr iha ihb =>
    intro hs hl
    simp only [FExpr.band]
    simp only [FExpr.safe, Bool.and_eq_true, decide_eq_true_eq] at hs
    obtain ⟨⟨⟨hsa, hsb⟩, hlo⟩, hhi⟩ := hs
    have ra := iha hsa hl.1
    have rb := ihb hsb hl.2
    have hp := bandInv_prod ra.1 rb.1
    have hz : BandInv (a.band.1 + b.band.1) (a.band.2.1 + b.band.2.1) (a.band.2.2 + b.band.2.2)
        (va * vb + 0) := by rw [Rat.add_zero]; exact hp
    have hv : v = rn64 (va * vb + 0) := hr
    refine ⟨?_, Eval.fma0F ra.2 rb.2 ⟨hv, normalZ_of_band hz hlo (by omega)⟩⟩
    rw [hv]
    exact bandInv_weaken (Int.le_refl _) (Int.le_refl _) (by omega) (bandInv_round hz)
  | @fma0S a b va vb w v _ _ hw hr iha ihb =>
    intro hs hl
    simp only [FExpr.band]
    simp only [FExpr.safe, Bool.and_eq_true, decide_eq_true_eq] at hs
    obtain ⟨⟨⟨hsa, hsb⟩, hlo⟩, hhi⟩ := hs
    have ra := iha hsa hl.1
    have rb := ihb hsb hl.2
    have hp := bandInv_prod ra.1 rb.1
    have hwv : w = rn64 (va * vb) := hw
    have hwb : BandInv (a.band.1 + b.band.1) (a.band.2.1 + b.band.2.1)
        (a.band.2.2 + b.band.2.2 + 1) w := by rw [hwv]; exact bandInv_round hp
    have hz : BandInv (a.band.1 + b.band.1) (a.band.2.1 + b.band.2.1)
        (a.band.2.2 + b.band.2.2 + 1) (w + 0) := by rw [Rat.add_zero]; exact hwb
    have hv : v = rn64 (w + 0) := hr
    refine ⟨?_, Eval.fma0S ra.2 rb.2 ⟨hwv, normalZ_of_band hp hlo (by omega)⟩
      ⟨hv, normalZ_of_band hz hlo hhi⟩⟩
    rw [hv]
    exact bandInv_weaken (Int.le_refl _) (Int.le_refl _) (by omega) (bandInv_round hz)

/-- Final-value corollary: the result itself is `0` or a finite normal binary64 in band. -/
theorem eval_normal_result {u : Rat} {ρ : Nat → Rat} {e : FExpr} {v : Rat} (h : Eval u RN ρ e v)
    (hs : e.safe = true) (hl : e.LeafOK ρ) (hlo : -1022 ≤ e.band.1) (hhi : e.band.2.2 ≤ 1023) :
    v = 0 ∨ (pow2 (-1022) ≤ v.abs ∧ v.abs ≤ pow2 1023) := by
  have hb := (eval_band_hw h hs hl).1
  rcases hb.1 with h0 | hx
  · exact Or.inl h0
  · exact Or.inr ⟨Rat.le_trans (rat_pow2_mono hlo) hx, Rat.le_trans hb.2.1 (rat_pow2_mono hhi)⟩


/-! ## Section L4: Exact Constant Correctness (0 ULP) & Exact 2v Algebra

Binary64 literal `b64 M E = M * 2^E` with `2^52 < M < 2^53` (strictly inside its binade, so
its RN-even rounding interval is exactly the open half-ulp interval `(rnLo, rnHi)`).
Mantissas/exponents were extracted from the landed `C12_*`/`C22_*` source literals (and are
cross-checked by `verify_vl_lowd_algebra.py` section A: every literal at `ulps=0`). -/

def b64 (M : Nat) (E : Int) : Rat := (M : Rat) * pow2 E
def rnLo (M : Nat) (E : Int) : Rat := ((2 * M - 1 : Nat) : Rat) * pow2 (E - 1)
def rnHi (M : Nat) (E : Int) : Rat := ((2 * M + 1 : Nat) : Rat) * pow2 (E - 1)

/-- `b64 M E` is the correctly-rounded (RN-even, 0 ULP) binary64 value of `sqrt c`:
    `rnLo² < c < rnHi²` (see `RNsqrt_sound`). -/
def RNsqrt (c : Rat) (M : Nat) (E : Int) : Prop :=
  2 ^ 52 < M ∧ M < 2 ^ 53 ∧ rnLo M E * rnLo M E < c ∧ c < rnHi M E * rnHi M E

instance (c : Rat) (M : Nat) (E : Int) : Decidable (RNsqrt c M E) := by
  unfold RNsqrt; exact inferInstance

theorem sq_le_sq_of_le {a b : Rat} (ha : 0 ≤ a) (h : a ≤ b) : a * a ≤ b * b :=
  rat_mul_le_mul_nonneg ha ha h h

theorem rnHi_nonneg (M : Nat) (E : Int) : 0 ≤ rnHi M E :=
  Rat.mul_nonneg (nat_cast_nonneg_rat _) (rat_pow2_nonneg _)

/-- Semantics of `RNsqrt`: every `x ≥ 0` with `x ≤ rnLo` has `x² < c`, every `x ≥ rnHi` has
    `x² > c`; hence `sqrt c ∈ (rnLo, rnHi)` and `RN(sqrt c) = b64 M E` (0 ULP, never a tie). -/
theorem RNsqrt_sound {c : Rat} {M : Nat} {E : Int} (h : RNsqrt c M E) (x : Rat) (hx : 0 ≤ x) :
    (x ≤ rnLo M E → x * x < c) ∧ (rnHi M E ≤ x → c < x * x) := by
  obtain ⟨_, _, hlo, hhi⟩ := h
  refine ⟨fun hle => rat_lt_of_le_of_lt (sq_le_sq_of_le hx hle) hlo,
          fun hge => rat_lt_of_lt_of_le hhi (sq_le_sq_of_le (rnHi_nonneg M E) hge)⟩

/-- Gauss-Legendre-4 node polynomial in `t = x^2`: `P4(x) = (35 x^4 - 30 x^2 + 3) / 8`. -/
def gl4P (t : Rat) : Rat := 35 * t * t - 30 * t + 3

theorem gl4P_diff (ta tb : Rat) : gl4P tb - gl4P ta = (tb - ta) * (35 * (ta + tb) - 30) := by
  unfold gl4P; grind

theorem gl4P_mono_hi {ta tb : Rat} (h37 : 3 / 7 ≤ ta) (hab : ta ≤ tb) : gl4P ta ≤ gl4P tb := by
  have h1 : 0 ≤ tb - ta := by grind
  have h2 : 0 ≤ 35 * (ta + tb) - 30 := by grind
  have h3 := Rat.mul_nonneg h1 h2
  rw [← gl4P_diff] at h3
  grind

theorem gl4P_anti_lo {ta tb : Rat} (h37 : tb ≤ 3 / 7) (hab : ta ≤ tb) :
    gl4P tb ≤ gl4P ta := by
  have h1 : 0 ≤ tb - ta := by grind
  have h2 : 0 ≤ -(35 * (ta + tb) - 30) := by grind
  have h3 := Rat.mul_nonneg h1 h2
  have h4 : (tb - ta) * -(35 * (ta + tb) - 30) = -(gl4P tb - gl4P ta) := by rw [gl4P_diff]; grind
  rw [h4] at h3
  grind

/-- Larger-root branch (`k x² ≥ 3/7`): `b64 M E` is the RN-even value of the unique root. -/
def RNquartHi (k : Rat) (M : Nat) (E : Int) : Prop :=
  2 ^ 52 < M ∧ M < 2 ^ 53 ∧ 3 / 7 ≤ k * (rnLo M E * rnLo M E) ∧
  gl4P (k * (rnLo M E * rnLo M E)) < 0 ∧ 0 < gl4P (k * (rnHi M E * rnHi M E))

/-- Smaller-root branch (`k x² ≤ 3/7`). -/
def RNquartLo (k : Rat) (M : Nat) (E : Int) : Prop :=
  2 ^ 52 < M ∧ M < 2 ^ 53 ∧ k * (rnHi M E * rnHi M E) ≤ 3 / 7 ∧
  0 < gl4P (k * (rnLo M E * rnLo M E)) ∧ gl4P (k * (rnHi M E * rnHi M E)) < 0

instance (k : Rat) (M : Nat) (E : Int) : Decidable (RNquartHi k M E) := by
  unfold RNquartHi; exact inferInstance
instance (k : Rat) (M : Nat) (E : Int) : Decidable (RNquartLo k M E) := by
  unfold RNquartLo; exact inferInstance

theorem kmul_mono {k a b : Rat} (hk : 0 ≤ k) (ha : 0 ≤ a) (h : a ≤ b) : k * (a * a) ≤ k * (b * b) :=
  Rat.mul_le_mul_of_nonneg_left (sq_le_sq_of_le ha h) hk

theorem rnLo_nonneg (M : Nat) (E : Int) : 0 ≤ rnLo M E :=
  Rat.mul_nonneg (nat_cast_nonneg_rat _) (rat_pow2_nonneg _)

theorem rnLo_le_rnHi (M : Nat) (E : Int) : rnLo M E ≤ rnHi M E := by
  unfold rnLo rnHi
  exact rat_mul_le_mul_of_nonneg_right (nat_le_rat_le (by omega)) (rat_pow2_nonneg _)

/-- Semantics of `RNquartHi`: on the branch `k x² ≥ 3/7`, `gl4P(k x²) < 0` for `x ≤ rnLo` and
    `> 0` for `x ≥ rnHi`; so the branch root lies in `(rnLo, rnHi)` and rounds to `b64 M E`. -/
theorem RNquartHi_sound {k : Rat} {M : Nat} {E : Int} (hk : 0 ≤ k) (h : RNquartHi k M E)
    (x : Rat) (hx : 0 ≤ x) (hbr : 3 / 7 ≤ k * (x * x)) :
    (x ≤ rnLo M E → gl4P (k * (x * x)) < 0) ∧ (rnHi M E ≤ x → 0 < gl4P (k * (x * x))) := by
  obtain ⟨_, _, hlo37, hlo, hhi⟩ := h
  refine ⟨fun hle => rat_lt_of_le_of_lt (gl4P_mono_hi hbr (kmul_mono hk hx hle)) hlo, fun hge => ?_⟩
  have hhi37 : 3 / 7 ≤ k * (rnHi M E * rnHi M E) :=
    Rat.le_trans hlo37 (kmul_mono hk (rnLo_nonneg M E) (rnLo_le_rnHi M E))
  exact rat_lt_of_lt_of_le hhi (gl4P_mono_hi hhi37 (kmul_mono hk (rnHi_nonneg M E) hge))

/-- Semantics of `RNquartLo` (branch `k x² ≤ 3/7`, `gl4P` decreasing in `t`). -/
theorem RNquartLo_sound {k : Rat} {M : Nat} {E : Int} (hk : 0 ≤ k) (h : RNquartLo k M E)
    (x : Rat) (hx : 0 ≤ x) (hbr : k * (x * x) ≤ 3 / 7) :
    (x ≤ rnLo M E → 0 < gl4P (k * (x * x))) ∧ (rnHi M E ≤ x → gl4P (k * (x * x)) < 0) := by
  obtain ⟨_, _, hhi37, hlo, hhi⟩ := h
  refine ⟨fun hle => ?_, fun hge => ?_⟩
  · have hlo37' : k * (rnLo M E * rnLo M E) ≤ 3 / 7 :=
      Rat.le_trans (kmul_mono hk (rnLo_nonneg M E) (rnLo_le_rnHi M E)) hhi37
    exact rat_lt_of_lt_of_le hlo (gl4P_anti_lo hlo37' (kmul_mono hk hx hle))
  · have hhi0 := rnHi_nonneg M E
    exact rat_lt_of_le_of_lt (gl4P_anti_lo hbr (kmul_mono hk hhi0 hge)) hhi

/-! ### Landed 2v literal instances (all decided by the Lean kernel on exact rationals).
`C12_X` (1x2v) and `C22_X` (2x2v) parse to the SAME binary64 for every shared name. -/

/-- `C0 = 1/sqrt(2)` (the per-velocity-dimension `phi_0` normalisation = `M_dd` sqrt(2) factor). -/
theorem lit_C0_rn : RNsqrt (1 / 2) 6369051672525773 (-53) := by decide +kernel
theorem lit_C1_rn : RNsqrt (3 / 2) 5515760546423086 (-52) := by decide +kernel
theorem lit_C2_rn : RNsqrt (5 / 2) 7120816245988179 (-52) := by decide +kernel
theorem lit_SQRT3_rn : RNsqrt 3 7800463371553962 (-52) := by decide +kernel
theorem lit_SQRT5_rn : RNsqrt 5 5035177455121576 (-51) := by decide +kernel
theorem lit_SQRT15_rn : RNsqrt 15 8721183177395930 (-51) := by decide +kernel
theorem lit_TWO_INV_SQRT5_rn : RNsqrt (4 / 5) 8056283928194521 (-53) := by decide +kernel
/-- 2v `DH_LIN = sqrt(3)/2` (NOT the 3v `sqrt(3)/(2 sqrt 2)`). -/
theorem lit_DH_LIN_2v_rn : RNsqrt (3 / 4) 7800463371553962 (-53) := by decide +kernel
/-- 2v `DH_QUAD = 3 sqrt(5)/2` (NOT the 3v `3 sqrt(5)/(2 sqrt 2)`). -/
theorem lit_DH_QUAD_2v_rn : RNsqrt (45 / 4) 7552766182682364 (-51) := by decide +kernel
theorem lit_MV_01_rn : RNsqrt (15 / 4) 8721183177395930 (-52) := by decide +kernel
theorem lit_M1D_C1_rn : RNsqrt (2 / 5) 5696652996790543 (-53) := by decide +kernel
theorem lit_M1D_C2_rn : RNsqrt (10 / 49) 8138075709700776 (-54) := by decide +kernel
/-- 2x2v `X_1d` entries `INV_SQRT3 = int phi0 xi phi1` and `TWO_INV_SQRT15 = int phi1 xi phi2`. -/
theorem lit_INV_SQRT3_rn : RNsqrt (1 / 3) 5200308914369308 (-53) := by decide +kernel
/-- FINDING (non-blocking): the landed `C22_TWO_INV_SQRT15 = 0.51639777949432220593` is NOT
    the correctly-rounded binary64 of `2/sqrt15`: `2/sqrt15` lies strictly between the literal
    `b64 M E` and its successor `b64 (M+1) E` (1-ULP faithful), and RN-even(2/sqrt15) is
    `b64 (M+1) E` (`M = 4651297694611162`): the literal is exactly 1 ULP low (0.503 ulp). -/
theorem lit_TWO_INV_SQRT15_one_ulp_low :
    b64 4651297694611162 (-53) * b64 4651297694611162 (-53) < 4 / 15 ∧
    4 / 15 < b64 4651297694611163 (-53) * b64 4651297694611163 (-53) ∧
    RNsqrt (4 / 15) 4651297694611163 (-53) ∧ ¬ RNsqrt (4 / 15) 4651297694611162 (-53) := by
  decide +kernel
/-- 2x2v GL4 abscissae `C22_GL4_AX{0,1}` (roots of `P4`, `t = x²`, `k = 1`). -/
theorem lit_GL4_AX0_rn : RNquartHi 1 7756426344020357 (-53) := by decide +kernel
theorem lit_GL4_AX1_rn : RNquartLo 1 6124554004807164 (-54) := by decide +kernel
/-- ed46f931f FIXED `C12_D1_GL4_0 = (3 sqrt5 / 2) x_0`: `t = (4/45) D1² = x_0²`, larger root. -/
theorem lit_D1_GL4_0_fixed_rn : RNquartHi (4 / 45) 6503961212887383 (-51) := by decide +kernel
/-- ed46f931f FIXED `C12_D1_GL4_1 = (3 sqrt5 / 2) x_1` (smaller root). -/
theorem lit_D1_GL4_1_fixed_rn : RNquartLo (4 / 45) 5135594657481522 (-52) := by decide +kernel
/-- The PRE-fix (83e337fd8) literals are NOT correctly rounded: the root lies strictly above
    `rnHi` of the old literal (`gl4P < 0` there on the increasing branch / `> 0` on the
    decreasing branch), and the fixed literal is exactly `436832` resp. `2590815` ulps away. -/
theorem lit_D1_GL4_old_wrong :
    (3 / 7 ≤ (4 / 45 : Rat) * (rnHi 6503961212450551 (-51) * rnHi 6503961212450551 (-51)) ∧
      gl4P ((4 / 45 : Rat) * (rnHi 6503961212450551 (-51) * rnHi 6503961212450551 (-51))) < 0 ∧
      6503961212887383 - 6503961212450551 = 436832) ∧
    ((4 / 45 : Rat) * (rnHi 5135594654890707 (-52) * rnHi 5135594654890707 (-52)) ≤ 3 / 7 ∧
      0 < gl4P ((4 / 45 : Rat) * (rnHi 5135594654890707 (-52) * rnHi 5135594654890707 (-52))) ∧
      5135594657481522 - 5135594654890707 = 2590815) := by decide +kernel

/-! ### Exact 2v algebra over ANY commutative ring (non-vacuous: realised by ℝ)

1D orthonormal Legendre on `[-1,1]`: `phi0 = c0`, `phi1 = c1 xi`, `phi2 = c2 (3 xi² - 1)/2`
with `c0² = 1/2`, `c1² = 3/2`, `c2² = 5/2`.  The 2v Hamiltonian mode `h1` multiplies
`phi1(xi_x) phi0(xi_y)`, whose `xi_x`-derivative is `c1 c0` (`= DH_LIN_2v`); `h4` multiplies
`phi2(xi_x) phi0(xi_y)` with derivative `3 c2 c0 xi_x` (`DH_QUAD_2v = 3 c2 c0`).  In 3v an
extra `phi0 = c0 = 1/sqrt 2` factor appears: `DH_3v = DH_2v * c0`, i.e. `DH_2v = sqrt 2 * DH_3v`. -/
theorem dh_2v_exact_and_sqrt2_scaling {α : Type} [Lean.Grind.CommRing α] (c0 c1 c2 : α)
    (h0 : 2 * (c0 * c0) = 1) (h1 : 2 * (c1 * c1) = 3) (h2 : 2 * (c2 * c2) = 5) :
    4 * ((c1 * c0) * (c1 * c0)) = 3 ∧
    4 * ((3 * c2 * c0) * (3 * c2 * c0)) = 45 ∧
    8 * ((c1 * c0 * c0) * (c1 * c0 * c0)) = 3 ∧
    8 * ((3 * c2 * c0 * c0) * (3 * c2 * c0 * c0)) = 45 ∧
    (c1 * c0) * (c1 * c0) = 2 * ((c1 * c0 * c0) * (c1 * c0 * c0)) ∧
    (3 * c2 * c0) * (3 * c2 * c0) = 2 * ((3 * c2 * c0 * c0) * (3 * c2 * c0 * c0)) := by
  refine ⟨by grind, by grind, by grind, by grind, by grind, by grind⟩

/-- `X_1d` entries: `X01 = int phi0 xi phi1 = (2/3) c0 c1` has `3 X01² = 1` (`= 1/sqrt3`,
    `C22_INV_SQRT3`), `X12 = int phi1 xi phi2 = (4/15) c1 c2` has `15 X12² = 4` (`= 2/sqrt15`,
    `C22_TWO_INV_SQRT15`), using `int xi² = 2/3` and `int xi²(3xi²-1)/2 = 4/15`; cleared of
    denominators: `3 (2 c0 c1)² = 9` and `15 (4 c1 c2)² = 900`.  Also `MV_01² · 3 = DH_QUAD²`
    with `MV_01 = sqrt15/2` (`4·MV_01² = 15`). -/
theorem mv_and_x1d_exact {α : Type} [Lean.Grind.CommRing α] (c0 c1 c2 m : α)
    (h0 : 2 * (c0 * c0) = 1) (h1 : 2 * (c1 * c1) = 3) (h2 : 2 * (c2 * c2) = 5)
    (hm : 4 * (m * m) = 15) :
    3 * ((2 * (c0 * c1)) * (2 * (c0 * c1))) = 9 ∧
    15 * ((4 * (c1 * c2)) * (4 * (c1 * c2))) = 900 ∧
    4 * (3 * (m * m)) = 4 * ((3 * c2 * c0) * (3 * c2 * c0)) := by
  refine ⟨by grind, by grind, by grind⟩


/-! ## Section L5/L6: Landed 1x2v & 2x2v Pure-Modal `E_vol + Bz_vol` Instances

Leaf conventions (index spaces are disjoint; constants chosen per case live at `≥ 1000`):
* `vIn12 i`: 1x2v hot-path input, `c12_in_vol_band` (`0` or `2^-120 ≤ |x| < 2^121`, binary64 ⇒
  grid `2^-172`), guarded at `dg_vlasov_colless_1x2v_p2_cu.cu:1343-1346,1630-1640`.
* `vIn22 i`: 2x2v hot-path input, `c22_in_safe_band` (`±200`, grid `2^-252`), `:2021-2034`.
* `vInM i`: 2x2v modal `E/B` coefficient, `c22_in_modal_safe_band` (`±205`), via `eb_band_ok`.
* `kC x`: binary64 literal constant in `[2^-2, 2^2]` (grid `2^-54`); `kV i`: case-selected one.
* `zeroE`: the exact `0.0` accumulator (band chosen so it never tightens a `min`). -/

def zeroE : FExpr := .cst 0 5000 5000 (-5000)
def vIn12 (i : Nat) : FExpr := .var i (-120) (-172) 121
def vIn22 (i : Nat) : FExpr := .var i (-200) (-252) 201
def vInM (i : Nat) : FExpr := .var i (-205) (-257) 206
def kC (x : Rat) : FExpr := .cst x (-2) (-54) 2
def kV (i : Nat) : FExpr := .var i (-2) (-54) 2
/-- 1x2v `jvx_inv = 1.0 / jvx` (correctly rounded; `jvx ∈ c12_in_vol_band_nz`, `jvx > 0`). -/
def jInv12 (i j : Nat) : FExpr := .rin i 1 j (-121) (-173) 121
/-- 2x2v `jvx_inv` (correctly rounded; guarded by `c22_in_safe_band_nz(jvx_inv)`). -/
def jInv22 (i j : Nat) : FExpr := .rin i 1 j (-200) (-252) 201
/-- 2x2v shared-memory `C_E`/`C_Bz` entry (`gkyl_vc_p2_build_cg_8x8_lane`), see `cg_entry_*`. -/
def cPre (i j : Nat) : FExpr := .rin i 3 j (-311) (-311) 213

abbrev K_C0 : Rat := b64 6369051672525773 (-53)
abbrev K_M1D_C1 : Rat := b64 5696652996790543 (-53)
abbrev K_M1D_C2 : Rat := b64 8138075709700776 (-54)
abbrev K_DH_LIN : Rat := b64 7800463371553962 (-53)
abbrev K_DH_QUAD : Rat := b64 7552766182682364 (-51)
abbrev K_SQRT3 : Rat := b64 7800463371553962 (-52)
abbrev K_SQRT5 : Rat := b64 5035177455121576 (-51)
abbrev K_SQRT15 : Rat := b64 8721183177395930 (-51)
abbrev K_TWO_INV_SQRT5 : Rat := b64 8056283928194521 (-53)
abbrev K_TWO : Rat := b64 4503599627370496 (-51)

/-! ### 1x2v -/

/-- `c12_build_m3(g0,g1,g2)` entry `j` of `[m00,m01,m02,m11,m12,m22]` (`:566-575`). -/
def m3 (g0 g1 g2 : FExpr) : Nat → FExpr
  | 0 => .mul (kC K_C0) g0
  | 1 => .mul (kC K_C0) g1
  | 2 => .mul (kC K_C0) g2
  | 3 => .fma (kC K_M1D_C1) g2 (.mul (kC K_C0) g0)
  | 4 => .mul (kC K_M1D_C1) g1
  | _ => .fma (kC K_M1D_C2) g2 (.mul (kC K_C0) g0)

/-- `c12_sym3_idx` (`:590-596`). -/
def sym3 (a b : Nat) : Nat :=
  if min a b = 0 then max a b else if min a b = 1 then 2 + max a b else 5

def fmaOpt (p : Bool) (c f acc : FExpr) : FExpr := if p then .fma c f acc else acc

/-- `c12_e_vol_hot_mode<A>` (`:1085-1150`): for each present phase term (`p*`, i.e.
    `ro_phase_idx_1x2v[u][b] >= 0`) `sx = c12_fma(s_CEx[sym3(A,b)], fc[m], sx)`, then
    `s = c12_fma(cx * sc_ex, sx, s)` (if `ux >= 0`, flag `hx`), same for `y` (flag `hy`), with
    `sc_ex = rdx[1] * jvx_inv` (`:1646`).  Inputs: `E_x` modes `0..2`, `E_y` modes `3..5`,
    phase terms `20..25`, `rdx[1..2] = 40,41`, `1/jvx, 1/jvy = 43,44` (weights `45,46`),
    `cx, cy ∈ {sqrt3, sqrt15}` at `1000, 1001`.  Contribution to a zero accumulator. -/
def evol12 (A : Nat) (p0 p1 p2 q0 q1 q2 hx hy : Bool) : FExpr :=
  let CEx := m3 (vIn12 0) (vIn12 1) (vIn12 2)
  let CEy := m3 (vIn12 3) (vIn12 4) (vIn12 5)
  let sx := fmaOpt p2 (CEx (sym3 A 2)) (vIn12 22)
    (fmaOpt p1 (CEx (sym3 A 1)) (vIn12 21) (fmaOpt p0 (CEx (sym3 A 0)) (vIn12 20) zeroE))
  let sy := fmaOpt q2 (CEy (sym3 A 2)) (vIn12 25)
    (fmaOpt q1 (CEy (sym3 A 1)) (vIn12 24) (fmaOpt q0 (CEy (sym3 A 0)) (vIn12 23) zeroE))
  let cxs := FExpr.mul (kV 1000) (.mul (vIn12 40) (jInv12 43 45))
  let cys := FExpr.mul (kV 1001) (.mul (vIn12 41) (jInv12 44 46))
  if hx then (if hy then .fma cys sy (.fma0 cxs sx) else .fma0 cxs sx)
  else (if hy then .fma0 cys sy else zeroE)

/-- Full hot update `r += c12_e_vol_hot_mode<A>(...)` with prior accumulator `r = ρ 60`. -/
def evol12Upd (A : Nat) (p0 p1 p2 q0 q1 q2 hx hy : Bool) : FExpr :=
  .add (vIn12 60) (evol12 A p0 p1 p2 q0 q1 q2 hx hy)

/-- `c12_bvol_vel_hot(u, b, fc, H1, H2, H4, H5)` (`:634-687`), non-contracted mul/add; the
    phase value `f_ub(uu)` (`fc[m]` or the literal `0.0`) is input `100 + 10 b + uu`. -/
def bvol12 (u b : Nat) : FExpr :=
  let F := fun uu => vIn12 (100 + 10 * b + uu)
  let H1 := FExpr.mul (kC K_DH_LIN) (vIn12 51)
  let H2 := FExpr.mul (kC K_DH_LIN) (vIn12 52)
  let H4 := FExpr.mul (kC K_DH_QUAD) (vIn12 54)
  let H5 := FExpr.mul (kC K_DH_QUAD) (vIn12 55)
  let k := fun (c : Rat) (H : FExpr) => FExpr.mul (kC c) H
  match u with
  | 1 => .add (.mul (k K_SQRT3 H2) (F 0)) (.mul H5 (F 2))
  | 2 => .neg (.add (.mul (k K_SQRT3 H1) (F 0)) (.mul H4 (F 1)))
  | 3 =>
    let t0 := FExpr.add (.mul H5 (F 0)) (.neg (.mul H4 (F 0)))
    let t1 := FExpr.add (.mul (k K_SQRT3 H2) (F 2)) (.neg (.mul (k K_SQRT3 H1) (F 1)))
    let t2 := if b < 2 then FExpr.add (.mul (k K_TWO_INV_SQRT5 H5) (F 5))
      (.neg (.mul (k K_TWO_INV_SQRT5 H4) (F 4))) else zeroE
    .add (.add t0 t1) t2
  | 4 => .add (.mul (k K_SQRT15 H2) (F 1)) (.mul (k K_SQRT5 H5) (F 3))
  | 5 => .neg (.add (.mul (k K_SQRT15 H1) (F 2)) (.mul (k K_SQRT5 H4) (F 3)))
  | 6 =>
    let t0 := FExpr.add (.mul (k K_SQRT5 H5) (F 1)) (.neg (.mul (k K_TWO_INV_SQRT5 H4) (F 1)))
    let t1 := FExpr.mul (k K_SQRT15 H2) (F 3)
    let t2 := if b < 2 then FExpr.add (.mul (k K_TWO H5) (F 7)) (.neg (.mul (k K_SQRT3 H1) (F 4)))
      else zeroE
    .add (.add t0 t1) t2
  | 7 =>
    let t0 := FExpr.add (.mul (k K_TWO_INV_SQRT5 H5) (F 2)) (.neg (.mul (k K_SQRT5 H4) (F 2)))
    let t1 := FExpr.neg (.mul (k K_SQRT15 H1) (F 3))
    let t2 := if b < 2 then FExpr.add (.mul (k K_SQRT3 H2) (F 5)) (.neg (.mul (k K_TWO H4) (F 6)))
      else zeroE
    .add (.add t0 t1) t2
  | _ => zeroE

/-- `Bz_vol` hot contribution of velocity mode `u` to conf mode `A` (`:1656-1680`):
    `c12_fma(sc_bz, c12_fma(CBz[sym(A,2)], vb2, c12_fma(CBz[sym(A,1)], vb1, CBz[sym(A,0)]*vb0)), r)`
    with `sc_bz = rdx[1]*rdx[2]`, `CBz = c12_build_m3(Bz modes 6..8)`, `r = 0`. -/
def bz12Inner (A u : Nat) : FExpr :=
  let CB := m3 (vIn12 6) (vIn12 7) (vIn12 8)
  .fma (CB (sym3 A 2)) (bvol12 u 2) (.fma (CB (sym3 A 1)) (bvol12 u 1) (.mul (CB (sym3 A 0)) (bvol12 u 0)))
def bz12 (A u : Nat) : FExpr := .fma0 (.mul (vIn12 40) (vIn12 41)) (bz12Inner A u)
/-- Full hot update with prior accumulator `r = ρ 60`. -/
def bz12Upd (A u : Nat) : FExpr := .fma (.mul (vIn12 40) (vIn12 41)) (bz12Inner A u) (vIn12 60)

theorem evol12_depth : ∀ A, A < 3 → ∀ p0 p1 p2 q0 q1 q2 hx hy : Bool,
    (evol12Upd A p0 p1 p2 q0 q1 q2 hx hy).depth ≤ 13 := by decide
theorem evol12_safe : ∀ A, A < 3 → ∀ p0 p1 p2 q0 q1 q2 hx hy : Bool,
    (evol12 A p0 p1 p2 q0 q1 q2 hx hy).safe = true := by decide
theorem bz12_depth : ∀ A, A < 3 → ∀ u, u < 8 → (bz12Upd A u).depth ≤ 15 := by decide
theorem bz12_safe : ∀ A, A < 3 → ∀ u, u < 8 → (bz12 A u).safe = true := by decide
/-- Worst-case pre-rounding magnitude lower bound of the 1x2v `Bz_vol` contribution: `2^-918`. -/
theorem bz12_band_margin : ∀ A, A < 3 → ∀ u, u < 8 → -918 ≤ (bz12 A u).band.1 := by decide

theorem gamma_u64_13_cap : gamma u64 13 < 1444 / (10 ^ 18 : Nat) := by decide +kernel
theorem gamma_u64_15_cap : gamma u64 15 < 1666 / (10 ^ 18 : Nat) := by decide +kernel
theorem gamma_u64_21_cap : gamma u64 21 < 2332 / (10 ^ 18 : Nat) := by decide +kernel

/-- **1x2v `E_vol` hot path absolute error** (every `A`, every phase-term skip pattern, every
    contraction pattern, FAST or STRICT, any normal-range rounding): `≤ 1.444e-15 * mag`. -/
theorem evol12_err (A : Nat) (hA : A < 3) (p0 p1 p2 q0 q1 q2 hx hy : Bool) (ρ : Nat → Rat) (v : Rat)
    (h : Eval u64 (RU u64) ρ (evol12Upd A p0 p1 p2 q0 q1 q2 hx hy) v) :
    (v - (evol12Upd A p0 p1 p2 q0 q1 q2 hx hy).ex ρ).abs
      ≤ (1444 / (10 ^ 18 : Nat)) * (evol12Upd A p0 p1 p2 q0 q1 q2 hx hy).mag ρ :=
  eval_err_cap h (evol12_depth A hA p0 p1 p2 q0 q1 q2 hx hy) (by decide +kernel)
    (Rat.le_of_lt gamma_u64_13_cap)

/-- **1x2v `Bz_vol` hot path absolute error** (every `A`, `u`): `≤ 1.666e-15 * mag`. -/
theorem bz12_err (A : Nat) (hA : A < 3) (u : Nat) (hu : u < 8) (ρ : Nat → Rat) (v : Rat)
    (h : Eval u64 (RU u64) ρ (bz12Upd A u) v) :
    (v - (bz12Upd A u).ex ρ).abs ≤ (1666 / (10 ^ 18 : Nat)) * (bz12Upd A u).mag ρ :=
  eval_err_cap h (bz12_depth A hA u hu) (by decide +kernel) (Rat.le_of_lt gamma_u64_15_cap)

/-- **1x2v normal-range / subnormal immunity** (`E_vol` and `Bz_vol` contributions): with every
    leaf in its declared band, every RN-even evaluation (any contraction pattern) has ALL
    rounding arguments in the binary64 normal range (`RHW`) and lies in the computed band. -/
theorem evol12_normal (A : Nat) (hA : A < 3) (p0 p1 p2 q0 q1 q2 hx hy : Bool) (ρ : Nat → Rat)
    (v : Rat) (hl : (evol12 A p0 p1 p2 q0 q1 q2 hx hy).LeafOK ρ)
    (h : Eval u64 RN ρ (evol12 A p0 p1 p2 q0 q1 q2 hx hy) v) :
    Eval u64 RHW ρ (evol12 A p0 p1 p2 q0 q1 q2 hx hy) v :=
  (eval_band_hw h (evol12_safe A hA p0 p1 p2 q0 q1 q2 hx hy) hl).2

theorem bz12_normal (A : Nat) (hA : A < 3) (u : Nat) (hu : u < 8) (ρ : Nat → Rat) (v : Rat)
    (hl : (bz12 A u).LeafOK ρ) (h : Eval u64 RN ρ (bz12 A u) v) :
    Eval u64 RHW ρ (bz12 A u) v ∧ (v = 0 ∨ pow2 (-918) ≤ v.abs) := by
  have r := eval_band_hw h (bz12_safe A hA u hu) hl
  refine ⟨r.2, ?_⟩
  rcases r.1.1 with h0 | hx
  · exact Or.inl h0
  · exact Or.inr (Rat.le_trans (rat_pow2_mono (bz12_band_margin A hA u hu)) hx)

/-- `jvx_inv = rn64(1/jvx)` satisfies the `jInv12` pre-rounded-leaf band for every
    `jvx ∈ c12_in_vol_band_nz`, `jvx > 0` (discharges the `rin` leaf of `evol12`). -/
theorem recip_band12 {j : Rat} (hj : 0 < j) (hlo : pow2 (-120) ≤ j) (hhi : j ≤ pow2 121) :
    BandInv (-121) (-173) 121 (rn64 j⁻¹) := by
  have hjne : j ≠ 0 := fun h => by rw [h] at hj; exact (Rat.lt_irrefl (a := 0)) hj
  have hinv_pos : 0 < j⁻¹ := Rat.inv_pos.mpr hj
  have hinv_abs : (j⁻¹).abs = j⁻¹ := rat_abs_of_nonneg (Rat.le_of_lt hinv_pos)
  -- 2^-121 ≤ 1/j  ⇐  j ≤ 2^121
  have hl : pow2 (-121) ≤ j⁻¹ := by
    have h1 := Rat.mul_le_mul_of_nonneg_left hhi (Rat.mul_nonneg (rat_pow2_nonneg (-121))
      (Rat.le_of_lt hinv_pos))
    have e1 : pow2 (-121) * j⁻¹ * j = pow2 (-121) := by
      rw [Rat.mul_assoc, Rat.inv_mul_cancel _ hjne, Rat.mul_one]
    have e2 : pow2 (-121) * j⁻¹ * pow2 121 = j⁻¹ := by
      have : pow2 (-121) * pow2 121 = 1 := by decide +kernel
      calc pow2 (-121) * j⁻¹ * pow2 121 = (pow2 (-121) * pow2 121) * j⁻¹ := by grind
        _ = j⁻¹ := by rw [this, Rat.one_mul]
    rw [e1, e2] at h1; exact h1
  -- 1/j ≤ 2^120  ⇐  2^-120 ≤ j
  have hh : j⁻¹ ≤ pow2 120 := by
    have h1 := Rat.mul_le_mul_of_nonneg_left hlo (Rat.mul_nonneg (rat_pow2_nonneg 120)
      (Rat.le_of_lt hinv_pos))
    have e1 : pow2 120 * j⁻¹ * j = pow2 120 := by
      rw [Rat.mul_assoc, Rat.inv_mul_cancel _ hjne, Rat.mul_one]
    have e2 : pow2 120 * j⁻¹ * pow2 (-120) = j⁻¹ := by
      have : pow2 120 * pow2 (-120) = 1 := by decide +kernel
      calc pow2 120 * j⁻¹ * pow2 (-120) = (pow2 120 * pow2 (-120)) * j⁻¹ := by grind
        _ = j⁻¹ := by rw [this, Rat.one_mul]
    rw [e1, e2] at h1; exact h1
  have hr := rn64_preserves_band_and_grid (Or.inr (by rw [hinv_abs]; exact hl))
    (by rw [hinv_abs]; exact hh)
  exact ⟨hr.1, hr.2.1, hr.2.2⟩

/-! ### 2x2v

All 2x2v builders are parametrised by a DOMAIN `D` (leaf makers), instantiated at the LANDED
hot-path guard domain `D22` (`±200` / modal `±205`) and at the tight 1x2v-style volume domain
`D22t` (`±120`). -/

structure Dom where
  vin : Nat → FExpr          -- f, rdx, h inputs
  vm : Nat → FExpr           -- modal E/B coefficients
  jinv : Nat → Nat → FExpr   -- jvx_inv pre-rounded leaf
  cpre : Nat → Nat → FExpr   -- C_E/C_Bz shared-memory entry pre-rounded leaf

def D22 : Dom := ⟨vIn22, vInM, jInv22, cPre⟩
def vIn22t (i : Nat) : FExpr := .var i (-120) (-172) 121
def D22t : Dom := ⟨vIn22t, vIn22t, fun i j => .rin i 1 j (-120) (-172) 121,
  fun i j => .rin i 3 j (-226) (-226) 128⟩

/-- `gkyl_vc_p2_build_cg_8x8_lane` entry with `n ∈ {1,2,3}` terms (`val = c0*g[k0]`,
    `val += c1*g[k1]`, `val += c2*g[k2]`; `+=` may be contracted): coefficients `1100..1102`
    (table values `{0.3194.., 0.4, 0.4472.., 0.5}`), modal `g` inputs `300..302`. -/
def cgEntry (D : Dom) (n : Nat) : FExpr :=
  let t := fun (q : Nat) => FExpr.mul (kV (1100 + q)) (D.vm (300 + q))
  match n with
  | 1 => t 0
  | 2 => .add (t 0) (t 1)
  | _ => .add (.add (t 0) (t 1)) (t 2)

theorem cg_entry_depth : ∀ n, n < 4 → (cgEntry D22 n).depth ≤ 3 ∧ (cgEntry D22t n).depth ≤ 3 := by
  decide
theorem cg_entry_safe : ∀ n, n < 4 → (cgEntry D22 n).safe = true ∧ (cgEntry D22t n).safe = true := by
  decide
theorem cg_entry_band : ∀ n, n < 4 →
    (-311 ≤ (cgEntry D22 n).band.1 ∧ -311 ≤ (cgEntry D22 n).band.2.1 ∧ (cgEntry D22 n).band.2.2 ≤ 213) ∧
    (-226 ≤ (cgEntry D22t n).band.1 ∧ -226 ≤ (cgEntry D22t n).band.2.1 ∧ (cgEntry D22t n).band.2.2 ≤ 128) := by
  decide

/-- Discharges the landed `cPre` leaf: every RN-even evaluation of a CG entry is within
    `((1+u)^3-1)·mag` of its exact value, `|ex| ≤ mag`, lies in the `cPre` band
    `(-311, -311, 213)`, and all its own roundings are normal (`RHW`). -/
theorem cg_entry_pre (n : Nat) (hn : n < 4) (ρ : Nat → Rat) (v : Rat)
    (hl : (cgEntry D22 n).LeafOK ρ) (h : Eval u64 RN ρ (cgEntry D22 n) v) :
    (v - (cgEntry D22 n).ex ρ).abs ≤ ((1 + u64) ^ 3 - 1) * (cgEntry D22 n).mag ρ ∧
    ((cgEntry D22 n).ex ρ).abs ≤ (cgEntry D22 n).mag ρ ∧ BandInv (-311) (-311) 213 v ∧
    Eval u64 RHW ρ (cgEntry D22 n) v := by
  have hu : (0 : Rat) ≤ u64 := by decide +kernel
  have he := eval_err hu (eval_mono (fun _ _ hr => rn_imp_ru hr) h)
  have hb := eval_band_hw h (cg_entry_safe n hn).1 hl
  have hd := (cg_entry_depth n hn).1
  have hbd := (cg_entry_band n hn).1
  refine ⟨Rat.le_trans he.2 (rat_mul_le_mul_of_nonneg_right (pow_sub_one_mono hu hd)
    (S_nonneg he.1)), he.1, ?_, hb.2⟩
  exact bandInv_weaken hbd.1 hbd.2.1 hbd.2.2 hb.1

/-- Velocity-moment chain `acc = c22_fma(C[a][b], fc[base+b], acc)` over `b < n` from `0.0`
    (`:2042-2054`, `:2097-2111`); `C` entries are `cpre (400+cbase+b) (500+cbase+b)`. -/
def chain22 (D : Dom) (cbase fbase : Nat) : Nat → FExpr
  | 0 => zeroE
  | n + 1 => .fma (D.cpre (400 + cbase + n) (500 + cbase + n)) (D.vin (fbase + n))
      (chain22 D cbase fbase n)

/-- 2x2v `E_vol` hot contribution to `r[k]` (`:2036-2087`): `r[k] = c22_fma(sc*C, e, r[k])`,
    `sc_ex = rdx[2]*jvx_inv`, `C ∈ {sqrt3, sqrt15}`; for `r[3]`,`r[6]`,`r[7]` BOTH the `Ex` and
    the `Ey` pass accumulate (`dual = true`); chain lengths `nx, ny ≤ 8`. -/
def evol22 (D : Dom) (nx ny : Nat) (dual : Bool) : FExpr :=
  let ex := chain22 D 0 100 nx
  let ey := chain22 D 16 200 ny
  let sx := FExpr.mul (.mul (D.vin 40) (D.jinv 43 45)) (kV 1000)
  let sy := FExpr.mul (.mul (D.vin 41) (D.jinv 44 46)) (kV 1001)
  if dual then .fma sy ey (.fma0 sx ex) else .fma0 sx ex

/-- Full hot update with prior accumulator `r = ρ 60`. -/
def evol22Upd (D : Dom) (nx ny : Nat) (dual : Bool) : FExpr :=
  let ex := chain22 D 0 100 nx
  let ey := chain22 D 16 200 ny
  let sx := FExpr.mul (.mul (D.vin 40) (D.jinv 43 45)) (kV 1000)
  let sy := FExpr.mul (.mul (D.vin 41) (D.jinv 44 46)) (kV 1001)
  if dual then .fma sy ey (.fma sx ex (D.vin 60)) else .fma sx ex (D.vin 60)

/-- 2x2v `Bz_vol` hot contributions `X_k` (`:2088-2177`), `k = 1..7`, added by
    `r[k] = c22_add_rn(r[k], X_k)`; `bz[j] = chain22 (32+8j) (300+8j) (8 if j<4 else 4)`. -/
def bz22X (D : Dom) (k : Nat) : FExpr :=
  let bz := fun (j : Nat) => chain22 D (32 + 8 * j) (300 + 8 * j) (if j < 4 then 8 else 4)
  let h0x := FExpr.mul (kC K_DH_LIN) (D.vin 51)
  let h0y := FExpr.mul (kC K_DH_LIN) (D.vin 52)
  let h1x := FExpr.mul (kC K_DH_QUAD) (D.vin 54)
  let h1y := FExpr.mul (kC K_DH_QUAD) (D.vin 55)
  let c := fun (x : Rat) (H : FExpr) => FExpr.mul (kC x) H
  let cn := fun (x : Rat) (H : FExpr) => FExpr.mul (.neg (kC x)) H
  let sc := FExpr.mul (D.vin 40) (D.vin 41)
  let inner : FExpr := match k with
    | 1 => .add (.mul (c K_SQRT3 h0y) (bz 0)) (.mul h1y (bz 2))
    | 2 => .add (.mul (cn K_SQRT3 h0x) (bz 0)) (.mul (.neg h1x) (bz 1))
    | 3 =>
      let ty := FExpr.add (.mul (c K_SQRT3 h0y) (bz 2))
        (.mul h1y (.add (bz 0) (.mul (kC K_TWO_INV_SQRT5) (bz 5))))
      let tx := FExpr.add (.mul (c K_SQRT3 h0x) (bz 1))
        (.mul h1x (.add (bz 0) (.mul (kC K_TWO_INV_SQRT5) (bz 4))))
      .add ty (.neg tx)
    | 4 => .add (.mul (c K_SQRT15 h0y) (bz 1)) (.mul (c K_SQRT5 h1y) (bz 3))
    | 5 => .add (.mul (cn K_SQRT15 h0x) (bz 2)) (.mul (cn K_SQRT5 h1x) (bz 3))
    | 6 =>
      let ty := FExpr.add (.mul (c K_SQRT15 h0y) (bz 3))
        (.mul h1y (.add (.mul (kC K_SQRT5) (bz 1)) (.mul (kC K_TWO) (bz 7))))
      let tx := FExpr.add (.mul (c K_SQRT3 h0x) (bz 4)) (.mul (c K_TWO_INV_SQRT5 h1x) (bz 1))
      .add ty (.neg tx)
    | _ =>
      let ty := FExpr.add (.mul (c K_SQRT3 h0y) (bz 5)) (.mul (c K_TWO_INV_SQRT5 h1y) (bz 2))
      let tx := FExpr.add (.mul (c K_SQRT15 h0x) (bz 3))
        (.mul h1x (.add (.mul (kC K_SQRT5) (bz 2)) (.mul (kC K_TWO) (bz 6))))
      .add ty (.neg tx)
  .mul sc inner

def bz22Upd (D : Dom) (k : Nat) : FExpr := .add (D.vin 60) (bz22X D k)

theorem evol22_depth : ∀ nx, nx < 9 → ∀ ny, ny < 9 → ∀ dual : Bool,
    (evol22Upd D22 nx ny dual).depth ≤ 21 := by decide
theorem bz22_depth : ∀ k, k < 8 → (bz22Upd D22 k).depth ≤ 21 := by decide

/-- 2x2v `E_vol`, SINGLE-pass outputs (`r[1], r[2], r[4], r[5]`): normal-range certified on the
    FULL landed guard domain. -/
theorem evol22_single_safe_landed : ∀ nx, nx < 9 → (evol22 D22 nx 0 false).safe = true := by decide

/-- **FINDING (formal, non-blocking)**: on the LANDED guard domain the certificate does NOT
    close for the DUAL-pass `E_vol` outputs (`r[3], r[6], r[7]`: `Ex` then `Ey` into the same
    accumulator, post-cancellation grid `2^-1121`), nor for ANY `Bz_vol` contribution `X_k`
    (worst `sc_bz * inner` post-cancellation exponent `< -1022`): gradual underflow is not
    excluded there (CUDA FP64 has no FTZ, so results stay IEEE-correct, but the relative
    `u`-model error bounds above then need an additional absolute `2^-1075`-per-op term: proved
    in Section L8, `evol22_err_sub` / `bz22_err_sub` with `η = 2^-1074`). -/
theorem evol22_dual_landed_not_certified : ∀ nx, nx < 9 → 1 ≤ nx → ∀ ny, ny < 9 → 1 ≤ ny →
    (evol22 D22 nx ny true).safe = false := by decide
theorem bz22_landed_not_certified : ∀ k, k < 8 → 1 ≤ k → (bz22X D22 k).safe = false := by decide

/-- Tight `±120` domain (1x2v-style `vol_band`): ALL 2x2v `E_vol` (single and dual) and ALL
    `Bz_vol` contributions are normal-range certified. -/
theorem evol22_tight_safe : ∀ nx, nx < 9 → ∀ ny, ny < 9 → ∀ dual : Bool,
    (evol22 D22t nx ny dual).safe = true := by decide
theorem bz22_tight_safe : ∀ k, k < 8 → 1 ≤ k → (bz22X D22t k).safe = true := by decide

/-- **2x2v `E_vol` hot path absolute error** (all chain lengths, single/dual): `≤ 2.332e-15 * mag`
    for evaluations whose roundings obey the relative model `RU` (normal range; on the landed
    domain gradual underflow is not excluded: see `evol22_err_sub` for the `+ η` form). -/
theorem evol22_err (nx : Nat) (hx : nx < 9) (ny : Nat) (hy : ny < 9) (dual : Bool) (ρ : Nat → Rat)
    (v : Rat) (h : Eval u64 (RU u64) ρ (evol22Upd D22 nx ny dual) v) :
    (v - (evol22Upd D22 nx ny dual).ex ρ).abs
      ≤ (2332 / (10 ^ 18 : Nat)) * (evol22Upd D22 nx ny dual).mag ρ :=
  eval_err_cap h (evol22_depth nx hx ny hy dual) (by decide +kernel) (Rat.le_of_lt gamma_u64_21_cap)

/-- **2x2v `Bz_vol` hot path absolute error** (`k = 1..7`): `≤ 2.332e-15 * mag` under `RU`
    (normal-range roundings; see `bz22_err_sub` for the `+ η` subnormal-floor form). -/
theorem bz22_err (k : Nat) (hk : k < 8) (ρ : Nat → Rat) (v : Rat)
    (h : Eval u64 (RU u64) ρ (bz22Upd D22 k) v) :
    (v - (bz22Upd D22 k).ex ρ).abs ≤ (2332 / (10 ^ 18 : Nat)) * (bz22Upd D22 k).mag ρ :=
  eval_err_cap h (bz22_depth k hk) (by decide +kernel) (Rat.le_of_lt gamma_u64_21_cap)

theorem evol22_single_normal_landed (nx : Nat) (hx : nx < 9) (ρ : Nat → Rat) (v : Rat)
    (hl : (evol22 D22 nx 0 false).LeafOK ρ) (h : Eval u64 RN ρ (evol22 D22 nx 0 false) v) :
    Eval u64 RHW ρ (evol22 D22 nx 0 false) v :=
  (eval_band_hw h (evol22_single_safe_landed nx hx) hl).2

theorem evol22_tight_normal (nx : Nat) (hx : nx < 9) (ny : Nat) (hy : ny < 9) (dual : Bool)
    (ρ : Nat → Rat) (v : Rat) (hl : (evol22 D22t nx ny dual).LeafOK ρ)
    (h : Eval u64 RN ρ (evol22 D22t nx ny dual) v) : Eval u64 RHW ρ (evol22 D22t nx ny dual) v :=
  (eval_band_hw h (evol22_tight_safe nx hx ny hy dual) hl).2

theorem bz22_tight_normal (k : Nat) (hk : k < 8) (hk1 : 1 ≤ k) (ρ : Nat → Rat) (v : Rat)
    (hl : (bz22X D22t k).LeafOK ρ) (h : Eval u64 RN ρ (bz22X D22t k) v) :
    Eval u64 RHW ρ (bz22X D22t k) v :=
  (eval_band_hw h (bz22_tight_safe k hk hk1) hl).2


/-! ## Section L7: 2x2v `const_sign` Conservative CFL (`dg_vlasov_colless_2x2v_p2_cu.cu:578-609`)

Per GL4 node `j` (64 nodes = 32 lanes × {vt_lo, vt_hi}) with kernel inputs `e = E_nod[i]`,
`b = sgn_B * Bz_nod[i]`, `vm = v_t_mid`, `vl = v_t_lin`, `x = ±ax_vh`:
* exact face speed `Q_j = e + b (vm + x vl)`, condition weight `S_j = |e| + |b|(|vm| + |vl| ax)`;
* landed `a_j = c22_fma(b, c22_fma(x, vl, vm), e)`;
* landed `a_scale_j = fabs(e) + fabs(b) * (fabs(vm) + fabs(vl) * ax)` (any contraction);
* `margin_j = (32.0 * DBL_EPSILON) * a_scale_j = 2^-47 * a_scale_j` (one rounding);
* `amax_peak = max_j |a_j|`, `margin_max = max_j margin_j` (`fmax`/`__shfl_xor_sync`: exact);
* `amax_cfl = amax_peak + margin_max` (one rounding), used iff `rate_ok` and all lanes agree. -/

def aNode : FExpr :=
  .fma (.var 2 0 0 0) (.fma (.var 4 0 0 0) (.var 3 0 0 0) (.var 1 0 0 0)) (.var 0 0 0 0)
def aScale : FExpr :=
  .add (.var 10 0 0 0) (.mul (.var 11 0 0 0) (.add (.var 12 0 0 0) (.mul (.var 13 0 0 0) (.var 14 0 0 0))))

theorem aNode_depth : aNode.depth ≤ 4 := by decide
theorem aScale_depth : aScale.depth ≤ 4 := by decide

abbrev uu : Rat := 1 / 9007199254740992
abbrev c4 : Rat := 445 / 1000000000000000000
theorem u64_eq_uu : u64 = uu := by decide +kernel

/-- Landed node speed error: `|a_j - Q_j| ≤ γ_4 S_j < 4.45e-16 S_j` (FAST or STRICT). -/
theorem aNode_err (ρ : Nat → Rat) (v : Rat) (h : Eval u64 (RU u64) ρ aNode v) :
    (v - (ρ 2 * (ρ 4 * ρ 3 + ρ 1) + ρ 0)).abs
      ≤ c4 * ((ρ 2).abs * ((ρ 4).abs * (ρ 3).abs + (ρ 1).abs) + (ρ 0).abs) :=
  eval_err_cap h aNode_depth (by decide +kernel) (Rat.le_of_lt gamma_u64_4_cap)

/-- Landed `a_scale` never undershoots: `a_scale_fl ≥ (1 - γ_4) S` (all inputs `≥ 0`). -/
theorem aScale_lower (ρ : Nat → Rat) (h10 : 0 ≤ ρ 10) (h11 : 0 ≤ ρ 11) (h12 : 0 ≤ ρ 12)
    (h13 : 0 ≤ ρ 13) (h14 : 0 ≤ ρ 14) (v : Rat) (h : Eval u64 (RU u64) ρ aScale v) :
    (1 - c4) * (ρ 10 + ρ 11 * (ρ 12 + ρ 13 * ρ 14)) ≤ v := by
  have he := eval_err_cap h aScale_depth (by decide +kernel) (Rat.le_of_lt gamma_u64_4_cap)
  have hm : aScale.mag ρ = ρ 10 + ρ 11 * (ρ 12 + ρ 13 * ρ 14) := by
    simp only [aScale, FExpr.mag]
    rw [rat_abs_of_nonneg h10, rat_abs_of_nonneg h11, rat_abs_of_nonneg h12,
      rat_abs_of_nonneg h13, rat_abs_of_nonneg h14]
  have hx : aScale.ex ρ = ρ 10 + ρ 11 * (ρ 12 + ρ 13 * ρ 14) := rfl
  rw [hm, hx] at he
  have hl := (rat_abs_le_iff.mp he).1
  grind

/-- One rounding `m = fl(2^-47 * a)` of a nonnegative `a ≥ (1-γ4) S` gives `m ≥ 63 u S`. -/
theorem margin_lower {S asc m : Rat} (hS : 0 ≤ S) (hasc : (1 - c4) * S ≤ asc)
    (hm : (m - pow2 (-47) * asc).abs ≤ u64 * (pow2 (-47) * asc).abs) : 63 * uu * S ≤ m := by
  have hp : pow2 (-47) = 64 * uu := by decide +kernel
  rw [hp, u64_eq_uu] at hm
  have hasc0 : 0 ≤ asc := Rat.le_trans (Rat.mul_nonneg (by decide +kernel) hS) hasc
  have hX : 0 ≤ 64 * uu * asc := Rat.mul_nonneg (by decide +kernel) hasc0
  rw [rat_abs_of_nonneg hX] at hm
  have hl := (rat_abs_le_iff.mp hm).1
  have h2 := Rat.mul_le_mul_of_nonneg_left hasc (by decide +kernel : (0 : Rat) ≤ 64 * uu * (1 - uu))
  have hk : 63 * uu ≤ 64 * uu * (1 - uu) * (1 - c4) := by decide +kernel
  have h3 := rat_mul_le_mul_of_nonneg_right hk hS
  grind

/-- **Sign preservation**: if a lane accepts `const_sign = +1` (`a_j ≥ margin_j`), the EXACT
    node speed is strictly positive with margin: `Q_j ≥ 58 u S_j` (symmetric for `-1`). -/
theorem const_sign_node_sign {Q a S m : Rat} (hS : 0 ≤ S) (herr : (a - Q).abs ≤ c4 * S)
    (hm : 63 * uu * S ≤ m) :
    (m ≤ a → 58 * uu * S ≤ Q) ∧ (a ≤ -m → Q ≤ -(58 * uu * S)) := by
  have hb := rat_abs_le_iff.mp herr
  have hc : c4 ≤ 5 * uu := by decide +kernel
  have h5 := rat_mul_le_mul_of_nonneg_right hc hS
  constructor
  · intro ha; grind
  · intro ha; grind

/-- **Conservative CFL (per node)**: for every GL4 node `j`, `amax_peak + margin_max` exceeds the
    EXACT `|Q_j|` by at least `58 u S_j`, and the rounded `amax_cfl` is `≥ |Q_j|`. -/
theorem const_sign_cfl_node {Q a S m P Mx A : Rat} (hS : 0 ≤ S) (hQS : Q.abs ≤ S)
    (herr : (a - Q).abs ≤ c4 * S) (hm : 63 * uu * S ≤ m) (hP : a.abs ≤ P) (hMx : m ≤ Mx)
    (hA : (A - (P + Mx)).abs ≤ u64 * (P + Mx).abs) :
    Q.abs + 58 * uu * S ≤ P + Mx ∧ Q.abs ≤ A := by
  have hc : c4 ≤ 5 * uu := by decide +kernel
  have h5 := rat_mul_le_mul_of_nonneg_right hc hS
  have hQa : Q.abs ≤ a.abs + c4 * S := by
    have h1 := rat_abs_sub_le Q a 0
    have e1 : Q - 0 = Q := by grind
    have e2 : a - 0 = a := by grind
    rw [e1, e2] at h1
    have e3 : (Q - a).abs = (a - Q).abs := by
      have : Q - a = -(a - Q) := by grind
      rw [this, rat_abs_neg]
    rw [e3] at h1
    grind
  have hsum : Q.abs + 58 * uu * S ≤ P + Mx := by grind
  refine ⟨hsum, ?_⟩
  have hnn : 0 ≤ P + Mx := Rat.le_trans (Rat.add_nonneg Rat.abs_nonneg
    (Rat.mul_nonneg (by decide +kernel) hS)) hsum
  rw [rat_abs_of_nonneg hnn, u64_eq_uu] at hA
  have hl := (rat_abs_le_iff.mp hA).1
  -- A ≥ (1-u)(P+Mx) ≥ (1-u)(|Q| + 58uS) ≥ |Q| + (57 - 58u) u S ≥ |Q|
  have h1 := Rat.mul_le_mul_of_nonneg_left hsum (by decide +kernel : (0 : Rat) ≤ 1 - uu)
  have h2 := Rat.mul_le_mul_of_nonneg_left hQS (by decide +kernel : (0 : Rat) ≤ uu)
  have h3 := Rat.mul_nonneg (by decide +kernel : (0 : Rat) ≤ 57 * uu - 58 * uu * uu) hS
  grind

/-- **Bounded overestimate**: with `rate_ok` (`margin_max ≤ r * amax_peak`, `r ≤ 1.001e-12`
    covering the rounded `1e-12 * amax_peak`) and the peak attained at node `k`,
    `amax_cfl ≤ (1 + 2e-12) * Q_max` for any `Q_max ≥ |Q_k|`. -/
theorem const_sign_cfl_overestimate {Qk ak Sk mk P Mx A Qmax : Rat} (hS : 0 ≤ Sk)
    (herr : (ak - Qk).abs ≤ c4 * Sk) (hm : 63 * uu * Sk ≤ mk) (hPk : P = ak.abs) (hMx : mk ≤ Mx)
    (hrate : Mx ≤ (1001 / 1000000000000000) * P) (hQmax : Qk.abs ≤ Qmax)
    (hA : (A - (P + Mx)).abs ≤ u64 * (P + Mx).abs) :
    A ≤ (1 + 2 / 1000000000000) * Qmax := by
  have hP0 : 0 ≤ P := by rw [hPk]; exact Rat.abs_nonneg
  have hMx0 : 0 ≤ Mx := Rat.le_trans (Rat.le_trans (Rat.mul_nonneg (by decide +kernel) hS) hm) hMx
  have hnn : 0 ≤ P + Mx := Rat.add_nonneg hP0 hMx0
  rw [rat_abs_of_nonneg hnn, u64_eq_uu] at hA
  have hu := (rat_abs_le_iff.mp hA).2
  have haQ : ak.abs ≤ Qk.abs + c4 * Sk := by
    have h1 := rat_abs_sub_le ak Qk 0
    have e1 : ak - 0 = ak := by grind
    have e2 : Qk - 0 = Qk := by grind
    rw [e1, e2] at h1
    grind
  -- c4 * Sk ≤ (c4 / (63 uu)) * Mx ≤ K * P with K = c4 * 1.001e-12 / (63 uu)
  have hSk : c4 * Sk ≤ (c4 / (63 * uu)) * Mx := by
    have h1 := Rat.mul_le_mul_of_nonneg_left (Rat.le_trans hm hMx)
      (by decide +kernel : (0 : Rat) ≤ c4 / (63 * uu))
    have e : c4 / (63 * uu) * (63 * uu * Sk) = c4 * Sk := by
      have : c4 / (63 * uu) * (63 * uu) = c4 := by decide +kernel
      calc c4 / (63 * uu) * (63 * uu * Sk) = (c4 / (63 * uu) * (63 * uu)) * Sk := by grind
        _ = c4 * Sk := by rw [this]
    rw [e] at h1; exact h1
  have hMxP := Rat.mul_le_mul_of_nonneg_left hrate (by decide +kernel : (0 : Rat) ≤ c4 / (63 * uu))
  have hk : (1 + uu) * (1 + 1001 / 1000000000000000)
      ≤ (1 + 2 / 1000000000000) * (1 - c4 / (63 * uu) * (1001 / 1000000000000000)) := by
    decide +kernel
  have hkP := rat_mul_le_mul_of_nonneg_right hk hP0
  have hQ1 : P - (c4 / (63 * uu)) * ((1001 / 1000000000000000) * P) ≤ Qmax := by grind
  have hQ2 := Rat.mul_le_mul_of_nonneg_left hQ1 (by decide +kernel : (0 : Rat) ≤ 1 + 2 / 1000000000000)
  have hA2 : A ≤ (1 + uu) * (1 + 1001 / 1000000000000000) * P := by
    have h1 := Rat.mul_le_mul_of_nonneg_left
      ((Rat.add_le_add_left (c := P)).mpr hrate) (by decide +kernel : (0 : Rat) ≤ 1 + uu)
    grind
  grind

/-- **End-to-end `const_sign` theorem from the landed evaluations**: for every GL4 node with
    landed `a_j` (`aNode`), landed `a_scale_j` (`aScale` on `|e|,|b|,|vm|,|vl|,ax`), one-rounding
    `margin_j`, any `amax_peak ≥ |a_j|`, `margin_max ≥ margin_j` and rounded `amax_cfl`:
    (1) `amax_peak + margin_max ≥ |Q_j| + 58 u S_j` and `amax_cfl ≥ |Q_j|` (never under-estimates
    the exact speed, hence `amax_cfl ≥ Q_max`); (2) a `+1` lane vote implies `Q_j ≥ 58 u S_j`, a
    `-1` vote `Q_j ≤ -58 u S_j` (the upwind side chosen by `const_sign` is exact). -/
theorem const_sign_cfl_end_to_end (ρ : Nat → Rat)
    (h10 : ρ 10 = (ρ 0).abs) (h11 : ρ 11 = (ρ 2).abs) (h12 : ρ 12 = (ρ 1).abs)
    (h13 : ρ 13 = (ρ 3).abs) (h14 : ρ 14 = (ρ 4).abs)
    (a asc m P Mx A : Rat) (ha : Eval u64 (RU u64) ρ aNode a) (hs : Eval u64 (RU u64) ρ aScale asc)
    (hm : (m - pow2 (-47) * asc).abs ≤ u64 * (pow2 (-47) * asc).abs)
    (hP : a.abs ≤ P) (hMx : m ≤ Mx) (hA : (A - (P + Mx)).abs ≤ u64 * (P + Mx).abs) :
    ((ρ 2 * (ρ 4 * ρ 3 + ρ 1) + ρ 0).abs
        + 58 * uu * ((ρ 2).abs * ((ρ 4).abs * (ρ 3).abs + (ρ 1).abs) + (ρ 0).abs) ≤ P + Mx ∧
      (ρ 2 * (ρ 4 * ρ 3 + ρ 1) + ρ 0).abs ≤ A) ∧
    (m ≤ a → 58 * uu * ((ρ 2).abs * ((ρ 4).abs * (ρ 3).abs + (ρ 1).abs) + (ρ 0).abs)
        ≤ ρ 2 * (ρ 4 * ρ 3 + ρ 1) + ρ 0) ∧
    (a ≤ -m → ρ 2 * (ρ 4 * ρ 3 + ρ 1) + ρ 0
        ≤ -(58 * uu * ((ρ 2).abs * ((ρ 4).abs * (ρ 3).abs + (ρ 1).abs) + (ρ 0).abs))) := by
  have hu : (0 : Rat) ≤ u64 := by decide +kernel
  have he := eval_err hu ha
  have hQS : (ρ 2 * (ρ 4 * ρ 3 + ρ 1) + ρ 0).abs
      ≤ (ρ 2).abs * ((ρ 4).abs * (ρ 3).abs + (ρ 1).abs) + (ρ 0).abs := he.1
  have hS : 0 ≤ (ρ 2).abs * ((ρ 4).abs * (ρ 3).abs + (ρ 1).abs) + (ρ 0).abs := S_nonneg hQS
  have herr := aNode_err ρ a ha
  have hsc := aScale_lower ρ (by rw [h10]; exact Rat.abs_nonneg) (by rw [h11]; exact Rat.abs_nonneg)
    (by rw [h12]; exact Rat.abs_nonneg) (by rw [h13]; exact Rat.abs_nonneg)
    (by rw [h14]; exact Rat.abs_nonneg) asc hs
  have hSeq : ρ 10 + ρ 11 * (ρ 12 + ρ 13 * ρ 14)
      = (ρ 2).abs * ((ρ 4).abs * (ρ 3).abs + (ρ 1).abs) + (ρ 0).abs := by
    rw [h10, h11, h12, h13, h14]; grind
  rw [hSeq] at hsc
  have hmS := margin_lower hS hsc hm
  exact ⟨const_sign_cfl_node hS hQS herr hmS hP hMx hA, const_sign_node_sign hS herr hmS⟩

/-- **Mixed-sign faces (in-band GL4 fallback, `dg_vlasov_colless_2x2v_p2_cu.cu`)**: the fallback
    takes `amax_cfl = fl(amax_lane + margin_max)` with the same per-lane `margin_j =
    fl(2^-47 * a_scale_j)`, `amax_lane = max_j |a_j|` and `margin_max = max_j margin_j` (exact
    `fmax`/shuffles), and no sign vote. For every GL4 node `amax_lane + margin_max` exceeds the
    EXACT `|Q_j|` by `58 u S_j`, and the rounded `amax_cfl ≥ |Q_j|`: the mixed-sign CFL rate never
    under-estimates the exact peak speed, in every contraction pattern (the margin covers the
    `γ_4 S_j` by which FMA and strict node speeds may differ from the exact one). -/
theorem mixed_sign_cfl_end_to_end (ρ : Nat → Rat)
    (h10 : ρ 10 = (ρ 0).abs) (h11 : ρ 11 = (ρ 2).abs) (h12 : ρ 12 = (ρ 1).abs)
    (h13 : ρ 13 = (ρ 3).abs) (h14 : ρ 14 = (ρ 4).abs)
    (a asc m P Mx A : Rat) (ha : Eval u64 (RU u64) ρ aNode a) (hs : Eval u64 (RU u64) ρ aScale asc)
    (hm : (m - pow2 (-47) * asc).abs ≤ u64 * (pow2 (-47) * asc).abs)
    (hP : a.abs ≤ P) (hMx : m ≤ Mx) (hA : (A - (P + Mx)).abs ≤ u64 * (P + Mx).abs) :
    (ρ 2 * (ρ 4 * ρ 3 + ρ 1) + ρ 0).abs
        + 58 * uu * ((ρ 2).abs * ((ρ 4).abs * (ρ 3).abs + (ρ 1).abs) + (ρ 0).abs) ≤ P + Mx ∧
      (ρ 2 * (ρ 4 * ρ 3 + ρ 1) + ρ 0).abs ≤ A :=
  (const_sign_cfl_end_to_end ρ h10 h11 h12 h13 h14 a asc m P Mx A ha hs hm hP hMx hA).1

/-! ## Section L8: Subnormal Floor `+ η` (`η = 2^-1074`) for the 2x2v Fast Path

On the LANDED guard domain the dual-pass `E_vol` and every `Bz_vol` contribution are not
certified normal-range (`evol22_dual_landed_not_certified`, `bz22_landed_not_certified`):
gradual underflow can occur (recorded example `X1 = 8.289046e-317`, `receipt_x1_subnormal`).
A hardware rounding there need not satisfy the relative model `RU` (`subnormal_breaks_RU`), so
`evol22_err` / `bz22_err`, stated under `RU`, cover only the evaluations whose roundings stay
normal. Every bounded-exponent IEEE-754 binary64 RN rounding without overflow satisfies
`RUE u η`: `|v - z| ≤ u |z| + η` (normal results: `ru_imp_rue`; subnormal results, RN on the grid
`2^-1074 ℤ`: `subnormal_grid_rue`, `subnormal_grid_round_exists`). Under `RUE` every expression,
in every contraction pattern, obeys `|v - ex e| ≤ ((1+u)^depth - 1) mag e + absH e`
(`eval_err_sub`), `absH` being the explicit propagation of one `η` per rounding through the
tree; the 2x2v instances are `evol22_err_sub` and `bz22_err_sub`. -/

/-- `η = 2^-1074` (the binary64 subnormal spacing; RN to the subnormal grid errs ≤ `η / 2`). -/
abbrev eta : Rat := pow2 (-1074)

/-- Standard model with gradual underflow: `|v - z| ≤ u |z| + η`. -/
def RUE (u η : Rat) (z v : Rat) : Prop := (v - z).abs ≤ u * z.abs + η

/-- Absolute part of the product of two computed factors (see `prod_composedH`). -/
def prodH (u Ha Hb Ma Mb : Rat) (da db : Nat) : Rat :=
  Ha * ((1 + u) ^ db * Mb + Hb) + (1 + u) ^ da * Ma * Hb

namespace FExpr

/-- Absolute (underflow) part of the rounding-error bound: one `η` per rounding, propagated
    through products by the bound `(1+u)^depth * mag + absH` of the other computed factor and
    through every later rounding by `(1 + u)`. -/
def absH (u η : Rat) (ρ : Nat → Rat) : FExpr → Rat
  | var _ _ _ _ => 0
  | cst _ _ _ _ => 0
  | rin _ _ _ _ _ _ => 0
  | neg a => absH u η ρ a
  | mul a b => (1 + u) * prodH u (absH u η ρ a) (absH u η ρ b) (a.mag ρ) (b.mag ρ) a.depth b.depth + η
  | add a b => (1 + u) * (absH u η ρ a + absH u η ρ b) + η
  | fma a b c =>
    (1 + u) * ((1 + u) * prodH u (absH u η ρ a) (absH u η ρ b) (a.mag ρ) (b.mag ρ) a.depth b.depth
      + η + c.absH u η ρ) + η
  | fma0 a b =>
    (1 + u) * ((1 + u) * prodH u (absH u η ρ a) (absH u η ρ b) (a.mag ρ) (b.mag ρ) a.depth b.depth
      + η) + η

end FExpr

/-- Normal-range roundings (the relative model) satisfy the underflow model. -/
theorem ru_imp_rue {u η z v : Rat} (hη : 0 ≤ η) (h : RU u z v) : RUE u η z v := by
  unfold RU at h; unfold RUE; grind

/-- A subnormal result: a value within `2^-1075` of `z` (RN on the subnormal grid) satisfies
    the underflow model, for any `u ≥ 0`. -/
theorem subnormal_grid_rue {u z v : Rat} (hu : 0 ≤ u) (h : (v - z).abs ≤ pow2 (-1075)) :
    RUE u eta z v := by
  unfold RUE
  have h1 : pow2 (-1075) ≤ eta := by decide +kernel
  have h2 : 0 ≤ u * z.abs := Rat.mul_nonneg hu Rat.abs_nonneg
  grind

/-- Cancellation of a positive factor on the right. -/
theorem rat_le_of_mul_le_mul_right_pos {a b c : Rat} (h : a * c ≤ b * c) (hc : 0 < c) : a ≤ b := by
  refine Classical.byContradiction fun hn => ?_
  have hlt : b < a := by grind
  have := Rat.mul_lt_mul_of_pos_left hlt hc
  rw [Rat.mul_comm c b, Rat.mul_comm c a] at this
  grind

/-- Non-vacuity of the subnormal case: every `z` has a point of the subnormal grid
    `2^-1074 ℤ` within `2^-1075` (the nearest one), so `RUE` is met by a grid rounding. -/
theorem subnormal_grid_round_exists (z : Rat) :
    ∃ n : Int, ((n : Rat) * eta - z).abs ≤ pow2 (-1075) := by
  refine ⟨(z * pow2 1074 + 1 / 2).floor, ?_⟩
  have hs : 0 < pow2 1074 := rat_pow2_pos 1074
  have he : eta * pow2 1074 = 1 := by decide +kernel
  have hh : pow2 (-1075) * pow2 1074 = 1 / 2 := by decide +kernel
  have hfl := Rat.floor_le (z * pow2 1074 + 1 / 2)
  have hlt := Rat.lt_floor_add_one (z * pow2 1074 + 1 / 2)
  have hc : (((z * pow2 1074 + 1 / 2).floor + 1 : Int) : Rat)
      = (((z * pow2 1074 + 1 / 2).floor : Int) : Rat) + 1 := by push_cast; rfl
  rw [hc] at hlt
  generalize (((z * pow2 1074 + 1 / 2).floor : Int) : Rat) = N at hfl hlt ⊢
  have h1 : (N * eta - z) * pow2 1074 = N - z * pow2 1074 := by
    have : N * eta * pow2 1074 = N := by rw [Rat.mul_assoc, he, Rat.mul_one]
    grind
  have hlo : N * eta - z ≤ pow2 (-1075) := by
    have h2 : (N * eta - z) * pow2 1074 ≤ pow2 (-1075) * pow2 1074 := by rw [h1, hh]; grind
    exact rat_le_of_mul_le_mul_right_pos h2 hs
  have hhi : -(pow2 (-1075)) ≤ N * eta - z := by
    have h2 : -(pow2 (-1075)) * pow2 1074 ≤ (N * eta - z) * pow2 1074 := by
      rw [h1, Rat.neg_mul, hh]; grind
    exact rat_le_of_mul_le_mul_right_pos h2 hs
  exact rat_abs_le_iff.mpr ⟨hhi, hlo⟩

/-- The `η` term is necessary: `z = 3 * 2^-1076` (subnormal) has no point of the binary64
    subnormal grid within `u64 * |z|` (its neighbours `0` and `2^-1074` are at least `2^-1076`
    away), so no hardware rounding of `z` satisfies `RU`, while its RN value `2^-1074` satisfies
    `RUE`. -/
theorem subnormal_breaks_RU :
    (∀ n : Int, ¬ RU u64 (3 * pow2 (-1076)) ((n : Rat) * eta)) ∧
      RUE u64 eta (3 * pow2 (-1076)) eta := by
  refine ⟨fun n hn => ?_, ?_⟩
  · unfold RU at hn
    have hz : (3 * pow2 (-1076)).abs = 3 * pow2 (-1076) :=
      rat_abs_of_nonneg (Rat.mul_nonneg (by decide) (rat_pow2_nonneg _))
    rw [hz] at hn
    have hb := rat_abs_le_iff.mp hn
    have hs : 0 < pow2 1076 := rat_pow2_pos 1076
    have he : eta * pow2 1076 = 4 := by decide +kernel
    have hz4 : 3 * pow2 (-1076) * pow2 1076 = 3 := by decide +kernel
    have hu4 : u64 * (3 * pow2 (-1076)) * pow2 1076 = 3 * u64 := by decide +kernel
    have hlo := rat_mul_le_mul_of_nonneg_right hb.1 (Rat.le_of_lt hs)
    have hhi := rat_mul_le_mul_of_nonneg_right hb.2 (Rat.le_of_lt hs)
    have e1 : ((n : Rat) * eta - 3 * pow2 (-1076)) * pow2 1076 = 4 * (n : Rat) - 3 := by
      have : (n : Rat) * eta * pow2 1076 = 4 * (n : Rat) := by
        rw [Rat.mul_assoc, he, Rat.mul_comm]
      grind
    have e2 : -(u64 * (3 * pow2 (-1076))) * pow2 1076 = -(3 * u64) := by rw [Rat.neg_mul, hu4]
    rw [e1, e2] at hlo
    rw [e1, hu4] at hhi
    have hu : 3 * u64 < 1 := by decide +kernel
    have h1 : ((4 * n - 3 : Int) : Rat) < 1 := by push_cast; grind
    have h2 : ((-1 : Int) : Rat) < ((4 * n - 3 : Int) : Rat) := by push_cast; grind
    have h1' : (4 * n - 3 : Int) < 1 := by exact_mod_cast h1
    have h2' : -1 < (4 * n - 3 : Int) := by exact_mod_cast h2
    omega
  · apply subnormal_grid_rue (by decide +kernel)
    have : eta - 3 * pow2 (-1076) = pow2 (-1076) := by decide +kernel
    rw [this, rat_abs_of_nonneg (rat_pow2_nonneg _)]
    decide +kernel

/-- The recorded 2x2v value (`receipts/subnormal.txt`: `X1 = 8.289046e-317`, as printed) is
    subnormal (`0 < X1 < 2^-1022`), and its relative rounding term `u64 * X1` is below the
    subnormal rounding error `2^-1075`: the relative model alone cannot bound it. -/
theorem receipt_x1_subnormal :
    (0 : Rat) < 8289046 / (10 ^ 323 : Nat) ∧ (8289046 / (10 ^ 323 : Nat) : Rat) < pow2 (-1022) ∧
      u64 * (8289046 / (10 ^ 323 : Nat)) < pow2 (-1075) := by
  refine ⟨?_, ?_, ?_⟩ <;> decide +kernel

theorem prodH_nonneg {u Ha Hb Ma Mb : Rat} {da db : Nat} (hu : 0 ≤ u)
    (ha : 0 ≤ Ha) (hb : 0 ≤ Hb) (hMa : 0 ≤ Ma) (hMb : 0 ≤ Mb) : 0 ≤ prodH u Ha Hb Ma Mb da db := by
  unfold prodH
  have h1u : 0 ≤ 1 + u := by grind
  exact Rat.add_nonneg
    (Rat.mul_nonneg ha (Rat.add_nonneg (Rat.mul_nonneg (rat_pow_nonneg h1u db) hMb) hb))
    (Rat.mul_nonneg (Rat.mul_nonneg (rat_pow_nonneg h1u da) hMa) hb)

/-- `X ≤ (1 + u) X + η` for `X, u, η ≥ 0`. -/
theorem le_one_add_mul_add {u η X : Rat} (hu : 0 ≤ u) (hη : 0 ≤ η) (hX : 0 ≤ X) :
    X ≤ (1 + u) * X + η := by
  have := Rat.mul_nonneg hu hX
  grind

/-- `|xh| ≤ (1+u)^a S + H` from a relative-plus-absolute error. -/
theorem abs_le_of_errH {u : Rat} {xh x S H : Rat} {a : Nat}
    (hx : x.abs ≤ S) (hxe : (xh - x).abs ≤ ((1 + u) ^ a - 1) * S + H) :
    xh.abs ≤ (1 + u) ^ a * S + H := by
  have hrew : xh = x + (xh - x) := by grind
  rw [hrew]
  have htr := Rat.le_trans (rat_abs_add_le x (xh - x)) (rat_add_le_add hx hxe)
  have halg : S + (((1 + u) ^ a - 1) * S + H) = (1 + u) ^ a * S + H := by grind
  rwa [halg] at htr

theorem prod_composedH {u : Rat} {xh x Sx Hx yh y Sy Hy : Rat} {a b : Nat}
    (hx : x.abs ≤ Sx) (hy : y.abs ≤ Sy)
    (hxe : (xh - x).abs ≤ ((1 + u) ^ a - 1) * Sx + Hx)
    (hye : (yh - y).abs ≤ ((1 + u) ^ b - 1) * Sy + Hy) :
    (xh * yh - x * y).abs ≤ ((1 + u) ^ (a + b) - 1) * (Sx * Sy) + prodH u Hx Hy Sx Sy a b := by
  have hy_abs := abs_le_of_errH hy hye
  have hsplit : xh * yh - x * y = (xh - x) * yh + x * (yh - y) := by grind
  rw [hsplit]
  have htr := rat_abs_add_le ((xh - x) * yh) (x * (yh - y))
  rw [rat_abs_mul, rat_abs_mul] at htr
  have ht1 : (xh - x).abs * yh.abs ≤ (((1 + u) ^ a - 1) * Sx + Hx) * ((1 + u) ^ b * Sy + Hy) :=
    rat_mul_le_mul_nonneg Rat.abs_nonneg Rat.abs_nonneg hxe hy_abs
  have ht2 : x.abs * (yh - y).abs ≤ Sx * (((1 + u) ^ b - 1) * Sy + Hy) :=
    rat_mul_le_mul_nonneg Rat.abs_nonneg Rat.abs_nonneg hx hye
  have hcomb := Rat.le_trans htr (rat_add_le_add ht1 ht2)
  have hpa : (1 + u) ^ (a + b) = (1 + u) ^ a * (1 + u) ^ b := rat_pow_add_nat (1 + u) a b
  have halg : (((1 + u) ^ a - 1) * Sx + Hx) * ((1 + u) ^ b * Sy + Hy)
        + Sx * (((1 + u) ^ b - 1) * Sy + Hy)
      = ((1 + u) ^ (a + b) - 1) * (Sx * Sy) + prodH u Hx Hy Sx Sy a b := by
    unfold prodH; rw [hpa]; grind
  rwa [halg] at hcomb

theorem sum_composedH {u : Rat} (hu : 0 ≤ u) {xh x Sx Hx yh y Sy Hy : Rat} {a b m : Nat}
    (ha : a ≤ m) (hb : b ≤ m)
    (hxe : (xh - x).abs ≤ ((1 + u) ^ a - 1) * Sx + Hx)
    (hye : (yh - y).abs ≤ ((1 + u) ^ b - 1) * Sy + Hy)
    (hSx : 0 ≤ Sx) (hSy : 0 ≤ Sy) :
    (xh + yh - (x + y)).abs ≤ ((1 + u) ^ m - 1) * (Sx + Sy) + (Hx + Hy) := by
  have hx_m := rat_mul_le_mul_of_nonneg_right (pow_sub_one_mono hu ha) hSx
  have hy_m := rat_mul_le_mul_of_nonneg_right (pow_sub_one_mono hu hb) hSy
  have hrew : xh + yh - (x + y) = (xh - x) + (yh - y) := by grind
  rw [hrew]
  have htr := Rat.le_trans (rat_abs_add_le (xh - x) (yh - y)) (rat_add_le_add hxe hye)
  grind

theorem round_composedH {u η : Rat} (hu : 0 ≤ u) {zh z S H r : Rat} {m : Nat}
    (hz : z.abs ≤ S) (hze : (zh - z).abs ≤ ((1 + u) ^ m - 1) * S + H)
    (hr : RUE u η zh r) :
    (r - z).abs ≤ ((1 + u) ^ (m + 1) - 1) * S + ((1 + u) * H + η) := by
  unfold RUE at hr
  have hzh := abs_le_of_errH hz hze
  have h1 := rat_abs_sub_le r zh z
  have h2 : (r - zh).abs ≤ u * ((1 + u) ^ m * S + H) + η :=
    Rat.le_trans hr ((Rat.add_le_add_right (c := η)).mpr (Rat.mul_le_mul_of_nonneg_left hzh hu))
  have htot := Rat.le_trans h1 (rat_add_le_add h2 hze)
  have halg : u * ((1 + u) ^ m * S + H) + η + (((1 + u) ^ m - 1) * S + H)
      = ((1 + u) ^ (m + 1) - 1) * S + ((1 + u) * H + η) := by
    rw [Rat.pow_succ]; grind
  rwa [halg] at htot

/-- Weakening of an error bound to a larger depth and a larger absolute part. -/
theorem err_weakenH {u : Rat} (hu : 0 ≤ u) {e S H H' : Rat} {m m' : Nat} (hm : m ≤ m')
    (hS : 0 ≤ S) (hH : H ≤ H') (h : e ≤ ((1 + u) ^ m - 1) * S + H) :
    e ≤ ((1 + u) ^ m' - 1) * S + H' := by
  have := rat_mul_le_mul_of_nonneg_right (pow_sub_one_mono hu hm) hS
  grind

/-- The absolute part of a contracted (single-rounding) `x * y + c` is at most that of the
    split evaluation (product rounded first). -/
theorem absH_contract_le {u η Hp Hc : Rat} (hu : 0 ≤ u) (hη : 0 ≤ η) (hHp : 0 ≤ Hp) :
    (1 + u) * (Hp + Hc) + η ≤ (1 + u) * ((1 + u) * Hp + η + Hc) + η := by
  have h1 := le_one_add_mul_add hu hη hHp
  have h2 : Hp + Hc ≤ (1 + u) * Hp + η + Hc := by grind
  have h3 := Rat.mul_le_mul_of_nonneg_left h2 (by grind : (0 : Rat) ≤ 1 + u)
  grind

/-- **Generic rounding-error theorem with the subnormal floor** (any contraction pattern, any
    expression tree): every evaluation whose roundings obey `RUE u η` satisfies
    `|v - ex e| ≤ ((1+u)^depth(e) - 1) * mag(e) + absH(e)`, with `absH(e) ≥ 0`. -/
theorem eval_err_sub {u η : Rat} (hu : 0 ≤ u) (hη : 0 ≤ η) {ρ : Nat → Rat} {e : FExpr} {v : Rat}
    (h : Eval u (RUE u η) ρ e v) :
    (e.ex ρ).abs ≤ e.mag ρ ∧ 0 ≤ e.absH u η ρ ∧
      (v - e.ex ρ).abs ≤ ((1 + u) ^ e.depth - 1) * e.mag ρ + e.absH u η ρ := by
  have h1u : (0 : Rat) ≤ 1 + u := by grind
  induction h with
  | var i lo g h =>
    refine ⟨Rat.le_refl, Rat.le_refl, ?_⟩
    have := leaf_err u (ρ i); simp only [FExpr.absH, FExpr.ex, FExpr.mag, FExpr.depth]; grind
  | cst x lo g h =>
    refine ⟨Rat.le_refl, Rat.le_refl, ?_⟩
    have := leaf_err u x; simp only [FExpr.absH, FExpr.ex, FExpr.mag, FExpr.depth]; grind
  | rin herr hm _ =>
    refine ⟨hm, Rat.le_refl, ?_⟩
    simp only [FExpr.absH, FExpr.depth, FExpr.mag, FExpr.ex]; grind
  | @neg a va _ ih =>
    simp only [FExpr.ex, FExpr.mag, FExpr.depth, FExpr.absH]
    refine ⟨by rw [rat_abs_neg]; exact ih.1, ih.2.1, ?_⟩
    have h1 : -va - -a.ex ρ = -(va - a.ex ρ) := by grind
    rw [h1, rat_abs_neg]; exact ih.2.2
  | @mul a b va vb v _ _ hr iha ihb =>
    simp only [FExpr.ex, FExpr.mag, FExpr.depth, FExpr.absH]
    have hp := prod_composedH iha.1 ihb.1 iha.2.2 ihb.2.2
    have hab := abs_mul_le iha.1 ihb.1
    have hHp := prodH_nonneg (da := a.depth) (db := b.depth) hu iha.2.1 ihb.2.1
      (S_nonneg iha.1) (S_nonneg ihb.1)
    exact ⟨hab, Rat.add_nonneg (Rat.mul_nonneg h1u hHp) hη, round_composedH hu hab hp hr⟩
  | @add a b va vb v _ _ hr iha ihb =>
    simp only [FExpr.ex, FExpr.mag, FExpr.depth, FExpr.absH]
    have hs := sum_composedH hu (Nat.le_max_left a.depth b.depth) (Nat.le_max_right a.depth b.depth)
      iha.2.2 ihb.2.2 (S_nonneg iha.1) (S_nonneg ihb.1)
    have hab := abs_add_le2 iha.1 ihb.1
    exact ⟨hab, Rat.add_nonneg (Rat.mul_nonneg h1u (Rat.add_nonneg iha.2.1 ihb.2.1)) hη,
      round_composedH hu hab hs hr⟩
  | @addc a b c va vb vc v _ _ _ hr iha ihb ihc =>
    simp only [FExpr.ex, FExpr.mag, FExpr.depth, FExpr.absH]
    have hp := prod_composedH iha.1 ihb.1 iha.2.2 ihb.2.2
    have hHp := prodH_nonneg (da := a.depth) (db := b.depth) hu iha.2.1 ihb.2.1
      (S_nonneg iha.1) (S_nonneg ihb.1)
    have hm1 : a.depth + b.depth ≤ max (a.depth + b.depth + 1) c.depth :=
      Nat.le_trans (Nat.le_succ _) (Nat.le_max_left _ _)
    have hs := sum_composedH hu hm1 (Nat.le_max_right _ _) hp ihc.2.2
      (Rat.mul_nonneg (S_nonneg iha.1) (S_nonneg ihb.1)) (S_nonneg ihc.1)
    have hab := abs_add_le2 (abs_mul_le iha.1 ihb.1) ihc.1
    refine ⟨hab, ?_, ?_⟩
    · exact Rat.add_nonneg (Rat.mul_nonneg h1u
        (Rat.add_nonneg (Rat.add_nonneg (Rat.mul_nonneg h1u hHp) hη) ihc.2.1)) hη
    · exact err_weakenH hu (Nat.le_refl _) (S_nonneg hab) (absH_contract_le hu hη hHp)
        (round_composedH hu hab hs hr)
  | @addc' a b c va vb vc v _ _ _ hr ihc iha ihb =>
    simp only [FExpr.ex, FExpr.mag, FExpr.depth, FExpr.absH]
    have hp := prod_composedH iha.1 ihb.1 iha.2.2 ihb.2.2
    have hHp := prodH_nonneg (da := a.depth) (db := b.depth) hu iha.2.1 ihb.2.1
      (S_nonneg iha.1) (S_nonneg ihb.1)
    have hm1 : a.depth + b.depth ≤ max c.depth (a.depth + b.depth + 1) :=
      Nat.le_trans (Nat.le_succ _) (Nat.le_max_right _ _)
    have hs := sum_composedH hu (Nat.le_max_left _ _) hm1 ihc.2.2 hp
      (S_nonneg ihc.1) (Rat.mul_nonneg (S_nonneg iha.1) (S_nonneg ihb.1))
    have hab := abs_add_le2 ihc.1 (abs_mul_le iha.1 ihb.1)
    have hle : (1 + u) * (c.absH u η ρ + prodH u (a.absH u η ρ) (b.absH u η ρ) (a.mag ρ) (b.mag ρ)
          a.depth b.depth) + η
        ≤ (1 + u) * (c.absH u η ρ + ((1 + u) * prodH u (a.absH u η ρ) (b.absH u η ρ) (a.mag ρ)
          (b.mag ρ) a.depth b.depth + η)) + η := by
      have h1 := le_one_add_mul_add hu hη hHp
      have h2 := Rat.mul_le_mul_of_nonneg_left
        ((Rat.add_le_add_left (c := c.absH u η ρ)).mpr h1) h1u
      grind
    refine ⟨hab, ?_, ?_⟩
    · exact Rat.add_nonneg (Rat.mul_nonneg h1u
        (Rat.add_nonneg ihc.2.1 (Rat.add_nonneg (Rat.mul_nonneg h1u hHp) hη))) hη
    · exact err_weakenH hu (Nat.le_refl _) (S_nonneg hab) hle (round_composedH hu hab hs hr)
  | @fmaF a b c va vb vc v _ _ _ hr iha ihb ihc =>
    simp only [FExpr.ex, FExpr.mag, FExpr.depth, FExpr.absH]
    have hp := prod_composedH iha.1 ihb.1 iha.2.2 ihb.2.2
    have hHp := prodH_nonneg (da := a.depth) (db := b.depth) hu iha.2.1 ihb.2.1
      (S_nonneg iha.1) (S_nonneg ihb.1)
    have hm1 : a.depth + b.depth ≤ max (a.depth + b.depth + 1) c.depth :=
      Nat.le_trans (Nat.le_succ _) (Nat.le_max_left _ _)
    have hs := sum_composedH hu hm1 (Nat.le_max_right _ _) hp ihc.2.2
      (Rat.mul_nonneg (S_nonneg iha.1) (S_nonneg ihb.1)) (S_nonneg ihc.1)
    have hab := abs_add_le2 (abs_mul_le iha.1 ihb.1) ihc.1
    refine ⟨hab, ?_, ?_⟩
    · exact Rat.add_nonneg (Rat.mul_nonneg h1u
        (Rat.add_nonneg (Rat.add_nonneg (Rat.mul_nonneg h1u hHp) hη) ihc.2.1)) hη
    · exact err_weakenH hu (Nat.le_refl _) (S_nonneg hab) (absH_contract_le hu hη hHp)
        (round_composedH hu hab hs hr)
  | @fmaS a b c va vb vc w v _ _ _ hw hr iha ihb ihc =>
    simp only [FExpr.ex, FExpr.mag, FExpr.depth, FExpr.absH]
    have hp := prod_composedH iha.1 ihb.1 iha.2.2 ihb.2.2
    have hHp := prodH_nonneg (da := a.depth) (db := b.depth) hu iha.2.1 ihb.2.1
      (S_nonneg iha.1) (S_nonneg ihb.1)
    have hwe := round_composedH hu (abs_mul_le iha.1 ihb.1) hp hw
    have hs := sum_composedH hu (Nat.le_max_left _ _) (Nat.le_max_right _ _) hwe ihc.2.2
      (Rat.mul_nonneg (S_nonneg iha.1) (S_nonneg ihb.1)) (S_nonneg ihc.1)
    have hab := abs_add_le2 (abs_mul_le iha.1 ihb.1) ihc.1
    refine ⟨hab, ?_, round_composedH hu hab hs hr⟩
    exact Rat.add_nonneg (Rat.mul_nonneg h1u
      (Rat.add_nonneg (Rat.add_nonneg (Rat.mul_nonneg h1u hHp) hη) ihc.2.1)) hη
  | @fma0F a b va vb v _ _ hr iha ihb =>
    simp only [FExpr.ex, FExpr.mag, FExpr.depth, FExpr.absH]
    have hp := prod_composedH iha.1 ihb.1 iha.2.2 ihb.2.2
    have hHp := prodH_nonneg (da := a.depth) (db := b.depth) hu iha.2.1 ihb.2.1
      (S_nonneg iha.1) (S_nonneg ihb.1)
    have hp0 : (va * vb + 0 - a.ex ρ * b.ex ρ).abs
        ≤ ((1 + u) ^ (a.depth + b.depth) - 1) * (a.mag ρ * b.mag ρ)
          + prodH u (a.absH u η ρ) (b.absH u η ρ) (a.mag ρ) (b.mag ρ) a.depth b.depth := by
      rw [Rat.add_zero]; exact hp
    have hab := abs_mul_le iha.1 ihb.1
    have h1 := round_composedH hu hab hp0 hr
    have hX := Rat.add_nonneg (Rat.mul_nonneg h1u hHp) hη
    refine ⟨hab, Rat.add_nonneg (Rat.mul_nonneg h1u hX) hη, ?_⟩
    exact err_weakenH hu (by omega) (S_nonneg hab) (le_one_add_mul_add hu hη hX) h1
  | @fma0S a b va vb w v _ _ hw hr iha ihb =>
    simp only [FExpr.ex, FExpr.mag, FExpr.depth, FExpr.absH]
    have hp := prod_composedH iha.1 ihb.1 iha.2.2 ihb.2.2
    have hHp := prodH_nonneg (da := a.depth) (db := b.depth) hu iha.2.1 ihb.2.1
      (S_nonneg iha.1) (S_nonneg ihb.1)
    have hab := abs_mul_le iha.1 ihb.1
    have hwe := round_composedH hu hab hp hw
    have hw0 : (w + 0 - a.ex ρ * b.ex ρ).abs
        ≤ ((1 + u) ^ (a.depth + b.depth + 1) - 1) * (a.mag ρ * b.mag ρ)
          + ((1 + u) * prodH u (a.absH u η ρ) (b.absH u η ρ) (a.mag ρ) (b.mag ρ) a.depth b.depth
            + η) := by
      rw [Rat.add_zero]; exact hwe
    have hX := Rat.add_nonneg (Rat.mul_nonneg h1u hHp) hη
    exact ⟨hab, Rat.add_nonneg (Rat.mul_nonneg h1u hX) hη, round_composedH hu hab hw0 hr⟩

/-- Capped form at `u = u64`, `η = eta`: `|v - ex e| ≤ cap * mag e + absH e`. -/
theorem eval_err_sub_cap {ρ : Nat → Rat} {e : FExpr} {v : Rat} {D : Nat} {cap : Rat}
    (h : Eval u64 (RUE u64 eta) ρ e v) (hD : e.depth ≤ D) (hDu : (D : Rat) * u64 < 1)
    (hcap : gamma u64 D ≤ cap) :
    (v - e.ex ρ).abs ≤ cap * e.mag ρ + e.absH u64 eta ρ := by
  have hu : (0 : Rat) ≤ u64 := by decide +kernel
  have hη : (0 : Rat) ≤ eta := rat_pow2_nonneg _
  have he := eval_err_sub hu hη h
  have hmono := pow_sub_one_mono hu hD
  have hg := one_add_pow_sub_one_le_gamma hu D hDu
  have hc := Rat.le_trans (Rat.le_trans hmono hg) hcap
  have := rat_mul_le_mul_of_nonneg_right hc (S_nonneg he.1)
  grind

/-- **2x2v `E_vol` hot path with the subnormal floor** (all chain lengths, single/dual, LANDED
    domain, gradual underflow allowed): `≤ 2.332e-15 * mag + absH` (`absH`: one `η = 2^-1074` per
    rounding, propagated). -/
theorem evol22_err_sub (nx : Nat) (hx : nx < 9) (ny : Nat) (hy : ny < 9) (dual : Bool)
    (ρ : Nat → Rat) (v : Rat) (h : Eval u64 (RUE u64 eta) ρ (evol22Upd D22 nx ny dual) v) :
    (v - (evol22Upd D22 nx ny dual).ex ρ).abs
      ≤ (2332 / (10 ^ 18 : Nat)) * (evol22Upd D22 nx ny dual).mag ρ
        + (evol22Upd D22 nx ny dual).absH u64 eta ρ :=
  eval_err_sub_cap h (evol22_depth nx hx ny hy dual) (by decide +kernel)
    (Rat.le_of_lt gamma_u64_21_cap)

/-- **2x2v `Bz_vol` hot path with the subnormal floor** (`k = 1..7`, LANDED domain). -/
theorem bz22_err_sub (k : Nat) (hk : k < 8) (ρ : Nat → Rat) (v : Rat)
    (h : Eval u64 (RUE u64 eta) ρ (bz22Upd D22 k) v) :
    (v - (bz22Upd D22 k).ex ρ).abs
      ≤ (2332 / (10 ^ 18 : Nat)) * (bz22Upd D22 k).mag ρ + (bz22Upd D22 k).absH u64 eta ρ :=
  eval_err_sub_cap h (bz22_depth k hk) (by decide +kernel) (Rat.le_of_lt gamma_u64_21_cap)

/-- The relative model is the special case: an all-normal evaluation is an `RUE` evaluation. -/
theorem eval_ru_imp_rue {ρ : Nat → Rat} {e : FExpr} {v : Rat} (h : Eval u64 (RU u64) ρ e v) :
    Eval u64 (RUE u64 eta) ρ e v :=
  eval_mono (fun _ _ hr => ru_imp_rue (rat_pow2_nonneg _) hr) h

end GkeyllVlasovLowdRounding

/-! ## Axiom Audit: every theorem (MUST be ⊆ {propext, Classical.choice, Quot.sound}) -/
#print axioms GkeyllVlasovLowdRounding.rat_add_le_add
#print axioms GkeyllVlasovLowdRounding.rat_lt_of_le_of_lt
#print axioms GkeyllVlasovLowdRounding.rat_lt_of_lt_of_le
#print axioms GkeyllVlasovLowdRounding.rat_lt_trans
#print axioms GkeyllVlasovLowdRounding.rat_div_pos
#print axioms GkeyllVlasovLowdRounding.rat_mul_inv
#print axioms GkeyllVlasovLowdRounding.rat_nat_cast_add
#print axioms GkeyllVlasovLowdRounding.rat_nat_cast_mul
#print axioms GkeyllVlasovLowdRounding.nat_le_rat_le
#print axioms GkeyllVlasovLowdRounding.nat_lt_rat_lt
#print axioms GkeyllVlasovLowdRounding.rat_neg_nonneg_of_nonpos
#print axioms GkeyllVlasovLowdRounding.rat_nonpos_of_not_nonneg
#print axioms GkeyllVlasovLowdRounding.rat_le_abs_self
#print axioms GkeyllVlasovLowdRounding.rat_neg_le_abs_self
#print axioms GkeyllVlasovLowdRounding.rat_abs_le_iff
#print axioms GkeyllVlasovLowdRounding.rat_abs_add_le
#print axioms GkeyllVlasovLowdRounding.rat_abs_of_nonneg
#print axioms GkeyllVlasovLowdRounding.rat_abs_of_nonpos
#print axioms GkeyllVlasovLowdRounding.rat_abs_mul
#print axioms GkeyllVlasovLowdRounding.rat_abs_neg
#print axioms GkeyllVlasovLowdRounding.rat_abs_sub_le
#print axioms GkeyllVlasovLowdRounding.nat_cast_succ_rat
#print axioms GkeyllVlasovLowdRounding.nat_cast_nonneg_rat
#print axioms GkeyllVlasovLowdRounding.nat_cast_pos_rat
#print axioms GkeyllVlasovLowdRounding.nat_cast_le_succ_rat
#print axioms GkeyllVlasovLowdRounding.rat_pow2_pos
#print axioms GkeyllVlasovLowdRounding.rat_pow2_nonneg
#print axioms GkeyllVlasovLowdRounding.rat_pow2_ne_zero
#print axioms GkeyllVlasovLowdRounding.rat_pow2_neg
#print axioms GkeyllVlasovLowdRounding.rat_pow2_neg_mul
#print axioms GkeyllVlasovLowdRounding.rat_pow2_add_nat
#print axioms GkeyllVlasovLowdRounding.rat_pow2_sub_nat
#print axioms GkeyllVlasovLowdRounding.rat_pow2_add
#print axioms GkeyllVlasovLowdRounding.rat_pow2_mono
#print axioms GkeyllVlasovLowdRounding.rat_mul_le_mul_of_nonneg_right
#print axioms GkeyllVlasovLowdRounding.rat_mul_le_mul_nonneg
#print axioms GkeyllVlasovLowdRounding.rat_pow_nonneg
#print axioms GkeyllVlasovLowdRounding.rat_one_le_pow_one_add
#print axioms GkeyllVlasovLowdRounding.rat_pow_one_add_mono
#print axioms GkeyllVlasovLowdRounding.rat_pow_add_nat
#print axioms GkeyllVlasovLowdRounding.rat_eq_num_div_den
#print axioms GkeyllVlasovLowdRounding.rat_num_pos_of_pos
#print axioms GkeyllVlasovLowdRounding.rat_pos_eq_natAbs_div_den
#print axioms GkeyllVlasovLowdRounding.binExp_spec
#print axioms GkeyllVlasovLowdRounding.roundHalfEvenNat_err
#print axioms GkeyllVlasovLowdRounding.rn64Pos_err_le_u64
#print axioms GkeyllVlasovLowdRounding.rn64_err_le_u64
#print axioms GkeyllVlasovLowdRounding.rn64Pos_exact_on_bin64
#print axioms GkeyllVlasovLowdRounding.rn64_exact_on_bin64
#print axioms GkeyllVlasovLowdRounding.ieee754_rn64_fma_one_exact
#print axioms GkeyllVlasovLowdRounding.ieee754_rn64_fma_ne_separate_witness
#print axioms GkeyllVlasovLowdRounding.pow_one_add_mul_one_sub_le_one
#print axioms GkeyllVlasovLowdRounding.one_add_pow_sub_one_le_gamma
#print axioms GkeyllVlasovLowdRounding.flMul_composed_err
#print axioms GkeyllVlasovLowdRounding.flAdd_composed_err
#print axioms GkeyllVlasovLowdRounding.exact_operand_err
#print axioms GkeyllVlasovLowdRounding.absDotSum_foldl_eq
#print axioms GkeyllVlasovLowdRounding.absDotSum_eq
#print axioms GkeyllVlasovLowdRounding.absTermsSum_nonneg
#print axioms GkeyllVlasovLowdRounding.absDotSum_nonneg
#print axioms GkeyllVlasovLowdRounding.absTermsSum_cons
#print axioms GkeyllVlasovLowdRounding.absDotSum_cons_ge
#print axioms GkeyllVlasovLowdRounding.fma_step_err
#print axioms GkeyllVlasovLowdRounding.strict_step_err
#print axioms GkeyllVlasovLowdRounding.gpu_fma_chain_exact_bound
#print axioms GkeyllVlasovLowdRounding.gpu_fma_dot_abs_bound
#print axioms GkeyllVlasovLowdRounding.gpu_strict_chain_sharp_bound
#print axioms GkeyllVlasovLowdRounding.gpu_strict_dot_abs_bound
#print axioms GkeyllVlasovLowdRounding.gamma_u64_3_cap
#print axioms GkeyllVlasovLowdRounding.gamma_u64_4_cap
#print axioms GkeyllVlasovLowdRounding.gamma_u64_8_cap
#print axioms GkeyllVlasovLowdRounding.gamma_u64_9_cap
#print axioms GkeyllVlasovLowdRounding.gamma_u64_16_cap
#print axioms GkeyllVlasovLowdRounding.gamma_u64_17_cap
#print axioms GkeyllVlasovLowdRounding.dyadicGrid_add
#print axioms GkeyllVlasovLowdRounding.rat_int_cast_neg_nat
#print axioms GkeyllVlasovLowdRounding.dyadicGrid_nonzero_ge
#print axioms GkeyllVlasovLowdRounding.rn64_preserves_band_and_grid
#print axioms GkeyllVlasovLowdRounding.rn64_mul_band
#print axioms GkeyllVlasovLowdRounding.rn64_add_grid_band
#print axioms GkeyllVlasovLowdRounding.safe_normal_of_band
#print axioms GkeyllVlasovLowdRounding.grid_relax
#print axioms GkeyllVlasovLowdRounding.dyadicGrid_zero
#print axioms GkeyllVlasovLowdRounding.dyadicGrid_mul
#print axioms GkeyllVlasovLowdRounding.dyadicGrid_neg
#print axioms GkeyllVlasovLowdRounding.int_pos_of_mul_pow2_pos
#print axioms GkeyllVlasovLowdRounding.rat_int_cast_nat
#print axioms GkeyllVlasovLowdRounding.rn64Pos_grid
#print axioms GkeyllVlasovLowdRounding.rn64_grid
#print axioms GkeyllVlasovLowdRounding.rat_abs_zero
#print axioms GkeyllVlasovLowdRounding.bandInv_zero
#print axioms GkeyllVlasovLowdRounding.bandInv_weaken
#print axioms GkeyllVlasovLowdRounding.bandInv_neg
#print axioms GkeyllVlasovLowdRounding.bandInv_prod
#print axioms GkeyllVlasovLowdRounding.pow2_add_self_le
#print axioms GkeyllVlasovLowdRounding.bandInv_sum
#print axioms GkeyllVlasovLowdRounding.bandInv_round
#print axioms GkeyllVlasovLowdRounding.normalZ_of_band
#print axioms GkeyllVlasovLowdRounding.eval_mono
#print axioms GkeyllVlasovLowdRounding.rn_imp_ru
#print axioms GkeyllVlasovLowdRounding.pow_sub_one_nonneg
#print axioms GkeyllVlasovLowdRounding.pow_sub_one_mono
#print axioms GkeyllVlasovLowdRounding.abs_le_of_err
#print axioms GkeyllVlasovLowdRounding.prod_composed
#print axioms GkeyllVlasovLowdRounding.sum_composed
#print axioms GkeyllVlasovLowdRounding.round_composed
#print axioms GkeyllVlasovLowdRounding.abs_mul_le
#print axioms GkeyllVlasovLowdRounding.abs_add_le2
#print axioms GkeyllVlasovLowdRounding.S_nonneg
#print axioms GkeyllVlasovLowdRounding.leaf_err
#print axioms GkeyllVlasovLowdRounding.eval_err
#print axioms GkeyllVlasovLowdRounding.eval_err_cap
#print axioms GkeyllVlasovLowdRounding.eval_band_hw
#print axioms GkeyllVlasovLowdRounding.eval_normal_result
#print axioms GkeyllVlasovLowdRounding.sq_le_sq_of_le
#print axioms GkeyllVlasovLowdRounding.rnHi_nonneg
#print axioms GkeyllVlasovLowdRounding.RNsqrt_sound
#print axioms GkeyllVlasovLowdRounding.gl4P_diff
#print axioms GkeyllVlasovLowdRounding.gl4P_mono_hi
#print axioms GkeyllVlasovLowdRounding.gl4P_anti_lo
#print axioms GkeyllVlasovLowdRounding.kmul_mono
#print axioms GkeyllVlasovLowdRounding.rnLo_nonneg
#print axioms GkeyllVlasovLowdRounding.rnLo_le_rnHi
#print axioms GkeyllVlasovLowdRounding.RNquartHi_sound
#print axioms GkeyllVlasovLowdRounding.RNquartLo_sound
#print axioms GkeyllVlasovLowdRounding.lit_C0_rn
#print axioms GkeyllVlasovLowdRounding.lit_C1_rn
#print axioms GkeyllVlasovLowdRounding.lit_C2_rn
#print axioms GkeyllVlasovLowdRounding.lit_SQRT3_rn
#print axioms GkeyllVlasovLowdRounding.lit_SQRT5_rn
#print axioms GkeyllVlasovLowdRounding.lit_SQRT15_rn
#print axioms GkeyllVlasovLowdRounding.lit_TWO_INV_SQRT5_rn
#print axioms GkeyllVlasovLowdRounding.lit_DH_LIN_2v_rn
#print axioms GkeyllVlasovLowdRounding.lit_DH_QUAD_2v_rn
#print axioms GkeyllVlasovLowdRounding.lit_MV_01_rn
#print axioms GkeyllVlasovLowdRounding.lit_M1D_C1_rn
#print axioms GkeyllVlasovLowdRounding.lit_M1D_C2_rn
#print axioms GkeyllVlasovLowdRounding.lit_INV_SQRT3_rn
#print axioms GkeyllVlasovLowdRounding.lit_TWO_INV_SQRT15_one_ulp_low
#print axioms GkeyllVlasovLowdRounding.lit_GL4_AX0_rn
#print axioms GkeyllVlasovLowdRounding.lit_GL4_AX1_rn
#print axioms GkeyllVlasovLowdRounding.lit_D1_GL4_0_fixed_rn
#print axioms GkeyllVlasovLowdRounding.lit_D1_GL4_1_fixed_rn
#print axioms GkeyllVlasovLowdRounding.lit_D1_GL4_old_wrong
#print axioms GkeyllVlasovLowdRounding.dh_2v_exact_and_sqrt2_scaling
#print axioms GkeyllVlasovLowdRounding.mv_and_x1d_exact
#print axioms GkeyllVlasovLowdRounding.evol12_depth
#print axioms GkeyllVlasovLowdRounding.evol12_safe
#print axioms GkeyllVlasovLowdRounding.bz12_depth
#print axioms GkeyllVlasovLowdRounding.bz12_safe
#print axioms GkeyllVlasovLowdRounding.bz12_band_margin
#print axioms GkeyllVlasovLowdRounding.gamma_u64_13_cap
#print axioms GkeyllVlasovLowdRounding.gamma_u64_15_cap
#print axioms GkeyllVlasovLowdRounding.gamma_u64_21_cap
#print axioms GkeyllVlasovLowdRounding.evol12_err
#print axioms GkeyllVlasovLowdRounding.bz12_err
#print axioms GkeyllVlasovLowdRounding.evol12_normal
#print axioms GkeyllVlasovLowdRounding.bz12_normal
#print axioms GkeyllVlasovLowdRounding.recip_band12
#print axioms GkeyllVlasovLowdRounding.cg_entry_depth
#print axioms GkeyllVlasovLowdRounding.cg_entry_safe
#print axioms GkeyllVlasovLowdRounding.cg_entry_band
#print axioms GkeyllVlasovLowdRounding.cg_entry_pre
#print axioms GkeyllVlasovLowdRounding.evol22_depth
#print axioms GkeyllVlasovLowdRounding.bz22_depth
#print axioms GkeyllVlasovLowdRounding.evol22_single_safe_landed
#print axioms GkeyllVlasovLowdRounding.evol22_dual_landed_not_certified
#print axioms GkeyllVlasovLowdRounding.bz22_landed_not_certified
#print axioms GkeyllVlasovLowdRounding.evol22_tight_safe
#print axioms GkeyllVlasovLowdRounding.bz22_tight_safe
#print axioms GkeyllVlasovLowdRounding.evol22_err
#print axioms GkeyllVlasovLowdRounding.bz22_err
#print axioms GkeyllVlasovLowdRounding.evol22_single_normal_landed
#print axioms GkeyllVlasovLowdRounding.evol22_tight_normal
#print axioms GkeyllVlasovLowdRounding.bz22_tight_normal
#print axioms GkeyllVlasovLowdRounding.aNode_depth
#print axioms GkeyllVlasovLowdRounding.aScale_depth
#print axioms GkeyllVlasovLowdRounding.u64_eq_uu
#print axioms GkeyllVlasovLowdRounding.aNode_err
#print axioms GkeyllVlasovLowdRounding.aScale_lower
#print axioms GkeyllVlasovLowdRounding.margin_lower
#print axioms GkeyllVlasovLowdRounding.const_sign_node_sign
#print axioms GkeyllVlasovLowdRounding.const_sign_cfl_node
#print axioms GkeyllVlasovLowdRounding.const_sign_cfl_overestimate
#print axioms GkeyllVlasovLowdRounding.const_sign_cfl_end_to_end
#print axioms GkeyllVlasovLowdRounding.mixed_sign_cfl_end_to_end
#print axioms GkeyllVlasovLowdRounding.ru_imp_rue
#print axioms GkeyllVlasovLowdRounding.rat_le_of_mul_le_mul_right_pos
#print axioms GkeyllVlasovLowdRounding.subnormal_grid_rue
#print axioms GkeyllVlasovLowdRounding.subnormal_grid_round_exists
#print axioms GkeyllVlasovLowdRounding.subnormal_breaks_RU
#print axioms GkeyllVlasovLowdRounding.receipt_x1_subnormal
#print axioms GkeyllVlasovLowdRounding.prodH_nonneg
#print axioms GkeyllVlasovLowdRounding.le_one_add_mul_add
#print axioms GkeyllVlasovLowdRounding.abs_le_of_errH
#print axioms GkeyllVlasovLowdRounding.prod_composedH
#print axioms GkeyllVlasovLowdRounding.sum_composedH
#print axioms GkeyllVlasovLowdRounding.round_composedH
#print axioms GkeyllVlasovLowdRounding.err_weakenH
#print axioms GkeyllVlasovLowdRounding.absH_contract_le
#print axioms GkeyllVlasovLowdRounding.eval_err_sub
#print axioms GkeyllVlasovLowdRounding.eval_err_sub_cap
#print axioms GkeyllVlasovLowdRounding.evol22_err_sub
#print axioms GkeyllVlasovLowdRounding.bz22_err_sub
#print axioms GkeyllVlasovLowdRounding.eval_ru_imp_rue
