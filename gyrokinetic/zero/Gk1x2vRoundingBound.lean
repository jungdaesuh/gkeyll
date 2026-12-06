/-
  Gk1x2vRoundingBound.lean  --  pure Lean 4 core (`Init` only, no Mathlib, no `sorry`).

  Audit of opt/m37-gk-1x2v @ 5472cbd67:
    gyrokinetic/zero/fem_parproj_1x_cu.cu      (Thomas + Sherman-Morrison, pivot/SM guards)
    gyrokinetic/zero/dg_updater_lbo_gyrokinetic_1x2v_cu.cu (GL2 2-lane Walsh-Hadamard butterfly)
    core/ker/bin_op/binop_div_set_1d_ser_p1.c + gkyl_mat_scalar_lu_priv.h (corner guard, 2x2 LU)

  Floating point is handled with the standard binary64 model: every rounded operation
  r^ = r (1 + d), |d| <= u, u = 2^-53, stated as two-sided hypotheses on the computed values
  (normal range: all quantities here are O(1), far from under/overflow).
-/

namespace Gk1x2v

/-! ## 0. binary64 unit roundoff -/

/-- u = 2^-53 (round-to-nearest binary64). -/
def u : Rat := 1 / 9007199254740992

theorem u_pos : 0 < u := by unfold u; grind
theorem u_small : u ≤ 1 / 1000000000000 := by unfold u; grind

/-! ## 0b. The irrational constants, as compiled

No rational squares to 1/2 or 3, so statements about 1/sqrt2 and sqrt3 are made over
rational intervals of width eps = 2^-50 around them, and every such hypothesis is
witnessed by the exact rational value of the binary64 literal the kernels compile
(`*_in_interval` below): the hypotheses are satisfiable, never vacuous. -/

/-- eps = 2^-50 (about 8.9e-16: a few ulp of the constants below). -/
def eps : Rat := 1 / 1125899906842624

/-- 7.0710678118654757e-01 (binop_mul_1d_ser_p1) = LBO_INV_SQRT2
(dg_updater_lbo_gyrokinetic_1x2v_cu.cu): the binary64 nearest 1/sqrt2. -/
def k_inv_sqrt2 : Rat := 6369051672525773 / 9007199254740992

/-- 0.7071067811865475 of the corner guard of binop_div_set_1d_ser_p1 (one ulp below). -/
def k_guard : Rat := 1592262918131443 / 2251799813685248

/-- 1.224744871391589 (sqrt(3/2)) of the corner guard of binop_div_set_1d_ser_p1. -/
def c_guard : Rat := 2757880273211543 / 2251799813685248

/-- The guard k g0 -+ c g1 >= 0 is g0 -+ s g1 >= 0 with s = c / k (about sqrt3). -/
def s_guard : Rat := c_guard / k_guard

/-- LBO_SQRT3 (dg_updater_lbo_gyrokinetic_1x2v_cu.cu): the binary64 nearest sqrt3. -/
def s_sqrt3 : Rat := 3900231685776981 / 2251799813685248

theorem eps_pos : 0 < eps := by unfold eps; grind
theorem eps_le_two : eps ≤ 2 := by unfold eps; grind

/-- Non-vacuity witness: the compiled 1/sqrt2 is within eps of it, 2 k^2 in [1 - eps, 1 + eps]. -/
theorem k_inv_sqrt2_in_interval :
    0 < k_inv_sqrt2 ∧ 1 - eps ≤ 2 * k_inv_sqrt2 * k_inv_sqrt2 ∧
      2 * k_inv_sqrt2 * k_inv_sqrt2 ≤ 1 + eps := by
  unfold k_inv_sqrt2 eps; refine ⟨?_, ?_, ?_⟩ <;> decide +kernel

theorem k_guard_in_interval :
    0 < k_guard ∧ 1 - eps ≤ 2 * k_guard * k_guard ∧ 2 * k_guard * k_guard ≤ 1 + eps := by
  unfold k_guard eps; refine ⟨?_, ?_, ?_⟩ <;> decide +kernel

/-- Non-vacuity witness: the compiled sqrt3, s^2 in [3 - eps, 3 + eps]. -/
theorem s_sqrt3_in_interval :
    0 < s_sqrt3 ∧ 3 - eps ≤ s_sqrt3 * s_sqrt3 ∧ s_sqrt3 * s_sqrt3 ≤ 3 + eps := by
  unfold s_sqrt3 eps; refine ⟨?_, ?_, ?_⟩ <;> decide +kernel

/-- Non-vacuity witness: the ratio of the guard constants, s^2 in [3 - eps, 3 + eps]. -/
theorem s_guard_in_interval :
    0 < s_guard ∧ 3 - eps ≤ s_guard * s_guard ∧ s_guard * s_guard ≤ 3 + eps := by
  unfold s_guard c_guard k_guard eps; refine ⟨?_, ?_, ?_⟩ <;> decide +kernel

/-- The guard as coded (k g0 - c g1 >= 0, k > 0) is the guard g0 - s g1 >= 0 on s = c / k. -/
theorem guard_as_coded (k c g0 g1 : Rat) (hk : 0 < k) (hg : 0 ≤ k * g0 - c * g1) :
    0 ≤ g0 - (c / k) * g1 := by
  have hk0 : k ≠ 0 := by grind
  have hc : k * (c / k) = c := by grind
  have e : k * g0 - c * g1 = k * (g0 - (c / k) * g1) := by
    have : k * (g0 - (c / k) * g1) = k * g0 - (k * (c / k)) * g1 := by grind
    rw [this, hc]
  rw [e] at hg
  refine Classical.byContradiction fun hneg => ?_
  have hlt : g0 - (c / k) * g1 < 0 := by grind
  have := Rat.mul_lt_mul_of_pos_left hlt hk
  grind

/-! ## 1. Exact Thomas pivots of the 1x ser p1 FEM mass matrix (every N)

The unweighted lhs stencils `fem_parproj_lhs_stencil_noweight_1x_ser_p1_*` assemble
interior diagonal 2/3 + 2/3 = 4/3 and off-diagonals 1/3 (ends: 2/3, Dirichlet rows: [1, 0]).
Thomas: p_{i+1} = 4/3 - (1/3)(1/3)/p_i.  Writing p_i = a_i / b_i gives the integer recurrence
a' = 12 a - b, b' = 9 a, which keeps everything linear (omega). -/

def piv (a0 b0 : Int) : Nat → Int × Int
  | 0 => (a0, b0)
  | n + 1 => ((12 * (piv a0 b0 n).1 - (piv a0 b0 n).2), 9 * (piv a0 b0 n).1)

/-- Invariant: 0 < a, 0 < b, b <= 2a  (p >= 1/2)  and 3a <= 8b  (p <= 8/3). -/
def PivInv (p : Int × Int) : Prop := 0 < p.1 ∧ 0 < p.2 ∧ p.2 ≤ 2 * p.1 ∧ 3 * p.1 ≤ 8 * p.2

theorem piv_inv (a0 b0 : Int) (h0 : PivInv (a0, b0)) : ∀ n, PivInv (piv a0 b0 n) := by
  intro n
  induction n with
  | zero => simpa [piv] using h0
  | succ n ih =>
    unfold PivInv at *
    simp only [piv]
    obtain ⟨h1, h2, h3, h4⟩ := ih
    omega

/-- The integer recurrence is the Thomas pivot recurrence p' = 4/3 - (1/9)/p. -/
theorem piv_is_thomas (a b : Int) (ha : a ≠ 0) :
    ((12 * a - b : Int) : Rat) / ((9 * a : Int) : Rat) = 4 / 3 - (1 / 9) * ((b : Rat) / (a : Rat)) := by
  have ha' : (a : Rat) ≠ 0 := by
    intro h; apply ha; exact_mod_cast h
  push_cast
  grind

/-- Starting pivots of the three landed cases (fem_parproj_1x_cu.cu:386-401):
NONE (diag0 = 2/3), DIRICHLET (row 0 = [1,0] so p1 = 4/3), PERIODIC after the
Sherman-Morrison shift diag0 - gamma = 4/3 + 4/3 = 8/3. -/
theorem start_none : PivInv (2, 3) := by unfold PivInv; omega
theorem start_dirichlet : PivInv (4, 3) := by unfold PivInv; omega
theorem start_periodic_shifted : PivInv (8, 3) := by unfold PivInv; omega

/-- Every pivot is >= 1/2 (so the landed guard |piv| > 1e-12 * rowmax, rowmax <= 4/3, never
falls back) and every multiplier m = (1/3)/p = b/(3a) <= 2/3 < 1 (no element growth). -/
theorem pivots_bounded (a0 b0 : Int) (h0 : PivInv (a0, b0)) (n : Nat) :
    let p := piv a0 b0 n
    (1 : Rat) / 2 ≤ (p.1 : Rat) / (p.2 : Rat) ∧ (p.2 : Rat) / (3 * (p.1 : Rat)) ≤ 2 / 3 := by
  intro p
  obtain ⟨h1, h2, h3, _⟩ := piv_inv a0 b0 h0 n
  have hb : (0 : Rat) < (p.2 : Rat) := by exact_mod_cast h2
  have ha : (0 : Rat) < (p.1 : Rat) := by exact_mod_cast h1
  have h3' : (p.2 : Rat) ≤ 2 * (p.1 : Rat) := by exact_mod_cast h3
  constructor
  · have hb0 : (p.2 : Rat) ≠ 0 := by grind
    have : (p.1 : Rat) / (p.2 : Rat) - 1 / 2 = (2 * (p.1 : Rat) - (p.2 : Rat)) * (1 / (2 * (p.2 : Rat))) := by
      grind
    have hpos : 0 ≤ (2 * (p.1 : Rat) - (p.2 : Rat)) * (1 / (2 * (p.2 : Rat))) := by
      apply Rat.mul_nonneg
      · grind
      · have : (0 : Rat) < 2 * (p.2 : Rat) := by grind
        have hi : 0 < (2 * (p.2 : Rat))⁻¹ := Rat.inv_pos.mpr this
        rw [Rat.div_def]; grind
    grind
  · have ha0 : (p.1 : Rat) ≠ 0 := by grind
    have : 2 / 3 - (p.2 : Rat) / (3 * (p.1 : Rat)) = (2 * (p.1 : Rat) - (p.2 : Rat)) * (1 / (3 * (p.1 : Rat))) := by
      grind
    have hpos : 0 ≤ (2 * (p.1 : Rat) - (p.2 : Rat)) * (1 / (3 * (p.1 : Rat))) := by
      apply Rat.mul_nonneg
      · grind
      · have : (0 : Rat) < 3 * (p.1 : Rat) := by grind
        have hi : 0 < (3 * (p.1 : Rat))⁻¹ := Rat.inv_pos.mpr this
        rw [Rat.div_def]; grind
    grind

/-- The landed relative pivot guard (fem_parproj_1x_cu.cu:387,396) passes with a margin of
more than 11 orders of magnitude: 1/2 > 1e-12 * 4/3. -/
theorem guard_margin : (1 : Rat) / 1000000000000 * (4 / 3) < 1 / 2 := by grind

/-- Last pivots. NONE: diag 2/3  -> (6a - b)/(9a) >= 4/9.  PERIODIC-shifted T: diag 17/12
(= 4/3 - c_bot * c_top / gamma with gamma = -4/3) -> (51a - 4b)/(36a) >= 43/36. -/
theorem last_pivot_none (p : Int × Int) (h : PivInv p) : 4 * (9 * p.1) ≤ 9 * (6 * p.1 - p.2) := by
  unfold PivInv at h; omega
theorem last_pivot_periodic (p : Int × Int) (h : PivInv p) : 43 * (36 * p.1) ≤ 36 * (51 * p.1 - 4 * p.2) := by
  unfold PivInv at h; omega

/-- Sherman-Morrison shift exactly as landed (fem_parproj_1x_cu.cu:375-380) for the periodic
mass matrix: gamma = -diag0, sm_vlast = c_top/gamma, diag0' = diag0 - gamma,
diag_{n-1}' = diag_{n-1} - c_bot * sm_vlast. -/
theorem sm_shift :
    let d : Rat := 4 / 3; let c : Rat := 1 / 3
    let gamma := -d; let vlast := c / gamma
    d - gamma = 8 / 3 ∧ vlast = -1 / 4 ∧ d - c * vlast = 17 / 12 := by
  intro d c gamma vlast
  refine ⟨?_, ?_, ?_⟩ <;> (simp only [d, c, gamma, vlast]; grind)

/-! ## 2. Rounded (binary64) Thomas recurrence: the computed pivots never trip the guard

One computed Thomas step (fem_parproj_1x_cu.cu:393-401): m = fl(sub * inv_piv), piv' =
fl(diag - fl(m * sup)).  With the standard model and the actual rounded stencil entries
d^ in [1.333, 1.334], s^ in [0.333, 0.334] (0.3333333333333333 + 0 etc.), if the previous
computed pivot is in [1/2, 8/3] then so is the next one and the multiplier is <= 0.67. -/

theorem rounded_step (dh sh ph m t ph' : Rat)
    (hd : 1333 / 1000 ≤ dh ∧ dh ≤ 1334 / 1000) (hs : 333 / 1000 ≤ sh ∧ sh ≤ 334 / 1000)
    (hp : 1 / 2 ≤ ph ∧ ph ≤ 8 / 3)
    -- m^ = (s^/p^)(1+d1):   (1-u) s^ <= m^ p^ <= (1+u) s^,  m^ >= 0
    (hm0 : 0 ≤ m) (hm : (1 - u) * sh ≤ m * ph ∧ m * ph ≤ (1 + u) * sh)
    -- t^ = (m^ s^)(1+d2)
    (ht : (1 - u) * (m * sh) ≤ t ∧ t ≤ (1 + u) * (m * sh))
    -- piv'^ = (d^ - t^)(1+d3)
    (hq : (1 - u) * (dh - t) ≤ ph' ∧ ph' ≤ (1 + u) * (dh - t)) :
    1 / 2 ≤ ph' ∧ ph' ≤ 8 / 3 ∧ m ≤ 67 / 100 := by
  unfold u at hm ht hq
  -- m (p - 1/2) >= 0  =>  m/2 <= m p <= (1+u) s^ <= 0.335
  have h1 : 0 ≤ m * (ph - 1 / 2) := Rat.mul_nonneg hm0 (by grind)
  have hmle : m ≤ 67 / 100 := by grind
  -- m s^ <= 0.334 m and m s^ >= 0
  have h2 : m * sh ≤ m * (334 / 1000) := Rat.mul_le_mul_of_nonneg_left hs.2 hm0
  have h3 : 0 ≤ m * sh := Rat.mul_nonneg hm0 (by grind)
  refine ⟨by grind, by grind, hmle⟩

/-- Induction: any computed pivot sequence obeying the binary64 model at every step stays in
[1/2, 8/3]; hence the landed guards (|piv| > 1e-12 rowmax, isfinite) never reject the SPD
mass matrix and all multipliers stay <= 0.67 < 1 (backward-stable LU without pivoting). -/
theorem rounded_pivots_never_trip
    (dh sh : Rat) (hd : 1333 / 1000 ≤ dh ∧ dh ≤ 1334 / 1000) (hs : 333 / 1000 ≤ sh ∧ sh ≤ 334 / 1000)
    (p m t : Nat → Rat) (hp0 : 1 / 2 ≤ p 0 ∧ p 0 ≤ 8 / 3)
    (hstep : ∀ i, 0 ≤ m i ∧ ((1 - u) * sh ≤ m i * p i ∧ m i * p i ≤ (1 + u) * sh) ∧
      ((1 - u) * (m i * sh) ≤ t i ∧ t i ≤ (1 + u) * (m i * sh)) ∧
      ((1 - u) * (dh - t i) ≤ p (i + 1) ∧ p (i + 1) ≤ (1 + u) * (dh - t i))) :
    ∀ n, (1 / 2 ≤ p n ∧ p n ≤ 8 / 3) ∧ (1 : Rat) / 1000000000000 * (4 / 3) < p n := by
  intro n
  have key : ∀ n, 1 / 2 ≤ p n ∧ p n ≤ 8 / 3 := by
    intro n
    induction n with
    | zero => exact hp0
    | succ k ih =>
      obtain ⟨a, b, c, d⟩ := hstep k
      obtain ⟨r1, r2, _⟩ := rounded_step dh sh (p k) (m k) (t k) (p (k + 1)) hd hs ih a b c d
      exact ⟨r1, r2⟩
  obtain ⟨k1, k2⟩ := key n
  exact ⟨⟨k1, k2⟩, by grind⟩

/-! ## 3. GL2 2-lane Walsh-Hadamard butterfly (lbo_wht_fwd2 / lbo_wht_inv2)

Forward (lane 0, 1): c0 - c1, c0 + c1 (= sqrt2 * value at -+1/sqrt3, the 1/sqrt2 is folded
into the conf node values); inverse 0.5 (f0 + f1), 0.5 (f1 - f0).  In binary64 the 0.5 scaling is
exact (power of two), so the round trip only rounds the two sums. -/

def fwd (c0 c1 : Rat) : Rat × Rat := (c0 - c1, c0 + c1)
def inv2 (f0 f1 : Rat) : Rat × Rat := ((f0 + f1) / 2, (f1 - f0) / 2)

theorem wht_roundtrip (c0 c1 : Rat) : inv2 (fwd c0 c1).1 (fwd c0 c1).2 = (c0, c1) := by
  simp only [fwd, inv2, Prod.mk.injEq]; constructor <;> grind

/-- Nodal product + inverse WHT == stock weak product binop_mul_1d_ser_p1
(out0 = k (a0 g0 + a1 g1), out1 = k (a0 g1 + a1 g0), k = 1/sqrt2), with the landed scaling:
conf node value X_q = k (a0 -+ a1), phase node value s_f = g0 -+ g1. -/
theorem gl2_weak_product (k a0 a1 g0 g1 : Rat) :
    let r0 := k * (a0 - a1) * (g0 - g1); let r1 := k * (a0 + a1) * (g0 + g1)
    inv2 r0 r1 = (k * (a1 * g1 + a0 * g0), k * (a0 * g1 + a1 * g0)) := by
  intro r0 r1
  simp only [inv2, r0, r1, Prod.mk.injEq]; constructor <;> grind

/-- Projection-interpolation: the P1 weak product of two P1 conf fields (stock facDiffMu
= 2m * P1(bmag_inv * nuVtSq), weak-product constant kw) evaluated at the GL2 nodes (nodal
constant kn) differs from the pointwise product of the node values (landed s_conf[3] =
2m bi_q nuvt_q) by exactly kn (kw - kn) (b0 -+ b1)(n0 -+ n1): no hypothesis on the constants. -/
theorem gl2_interpolates_weak_product_gen (kw kn b0 b1 n0 n1 : Rat) :
    let p0 := kw * (b1 * n1 + b0 * n0); let p1 := kw * (b0 * n1 + b1 * n0)
    kn * (p0 - p1) - (kn * (b0 - b1)) * (kn * (n0 - n1)) = kn * (kw - kn) * ((b0 - b1) * (n0 - n1)) ∧
    kn * (p0 + p1) - (kn * (b0 + b1)) * (kn * (n0 + n1)) = kn * (kw - kn) * ((b0 + b1) * (n0 + n1)) := by
  intro p0 p1
  constructor <;> (simp only [p0, p1]; grind)

/-- The weak product and the nodal values use the same binary64 constant (kw = kn = k, as
7.0710678118654757e-01 = LBO_INV_SQRT2 = k_inv_sqrt2), so including BOTH bmag_inv modes
[0, 1] is exact for that constant, whatever its distance to 1/sqrt2. -/
theorem gl2_interpolates_weak_product (k b0 b1 n0 n1 : Rat) :
    let p0 := k * (b1 * n1 + b0 * n0); let p1 := k * (b0 * n1 + b1 * n0)
    k * (p0 - p1) = (k * (b0 - b1)) * (k * (n0 - n1)) ∧
    k * (p0 + p1) = (k * (b0 + b1)) * (k * (n0 + n1)) := by
  intro p0 p1
  obtain ⟨h1, h2⟩ := gl2_interpolates_weak_product_gen k k b0 b1 n0 n1
  constructor <;> grind

/-- With k in the rational interval 2 k^2 in [1 - eps, 1 + eps] (k = 1/sqrt2 to eps), the
nodal value of the weak product, k (p0 -+ p1), is the exact-arithmetic value d / 2,
d = (b0 -+ b1)(n0 -+ n1), up to the relative error eps: 2 x - d = (2 k^2 - 1) d, so
(2 x - d)^2 <= eps^2 d^2. -/
theorem gl2_nodal_product_near_half (k b0 b1 n0 n1 : Rat)
    (hk : 1 - eps ≤ 2 * k * k ∧ 2 * k * k ≤ 1 + eps) :
    let d := (b0 - b1) * (n0 - n1); let x := k * (k * (b1 * n1 + b0 * n0) - k * (b0 * n1 + b1 * n0))
    2 * x - d = (2 * k * k - 1) * d ∧ (2 * x - d) * (2 * x - d) ≤ eps * eps * (d * d) := by
  intro d x
  have hid : 2 * x - d = (2 * k * k - 1) * d := by simp only [x, d]; grind
  refine ⟨hid, ?_⟩
  rw [hid]
  have ht : (2 * k * k - 1) * (2 * k * k - 1) ≤ eps * eps := by
    have h1 : 0 ≤ eps - (2 * k * k - 1) := by grind
    have h2 : 0 ≤ eps + (2 * k * k - 1) := by grind
    have := Rat.mul_nonneg h1 h2
    grind
  have hdd : 0 ≤ d * d := by
    by_cases hd : 0 ≤ d
    · exact Rat.mul_nonneg hd hd
    · have hd' : 0 ≤ -d := by grind
      have := Rat.mul_nonneg hd' hd'
      grind
  have := Rat.mul_le_mul_of_nonneg_right ht hdd
  grind

/-- Non-vacuity witness of gl2_nodal_product_near_half: the compiled constant satisfies it. -/
theorem gl2_nodal_product_near_half_witness :
    ∃ k : Rat, 1 - eps ≤ 2 * k * k ∧ 2 * k * k ≤ 1 + eps :=
  ⟨k_inv_sqrt2, k_inv_sqrt2_in_interval.2⟩

/-- Negative control: dropping bmag_inv mode 1 (b1 := 0) is NOT the weak product in general. -/
theorem dropping_bmag_inv_mode1_wrong :
    ¬ (∀ k b0 b1 n0 n1 : Rat, k * (b1 * n1 + b0 * n0) = k * (b0 * n0)) := by
  intro h
  have := h 1 0 1 0 1
  grind

/-! ## 4. 1d_ser_p1 corner-guard weak division (binop_div_set_1d_ser_p1) + 2x2 LU

Guard: both corner values of g are >= 0, coded k g0 -+ c g1 >= 0 (k = 0.7071067811865475,
c = 1.224744871391589), that is (guard_as_coded, k > 0) g0 - s g1 >= 0 and g0 + s g1 >= 0
with s = c / k = s_guard. No rational s has s^2 = 3: the statements hold for every s with
s^2 >= 3 - e (any 0 <= e <= 2), and s_guard_in_interval witnesses e = eps for the compiled
constants. The guard is modelled as evaluated exactly on the compiled constants. The 2x2
matrix is A = k [[g0, g1], [g1, g0]]. -/

theorem sqrt3_ge_one (e s : Rat) (he : e ≤ 2) (hs : 3 - e ≤ s * s) (hs0 : 0 < s) : 1 ≤ s := by
  refine Classical.byContradiction fun hlt => ?_
  have hlt' : s < 1 := by grind
  have := Rat.mul_le_mul_of_nonneg_left (Rat.le_of_lt hlt') (Rat.le_of_lt hs0)
  grind

theorem corner_guard_det (e s g0 g1 : Rat) (he0 : 0 ≤ e) (he : e ≤ 2) (hs : 3 - e ≤ s * s)
    (hlo : 0 ≤ g0 - s * g1) (hhi : 0 ≤ g0 + s * g1) :
    (3 - e) * (g1 * g1) ≤ g0 * g0 ∧ (2 - e) * (g0 * g0) ≤ 3 * (g0 * g0 - g1 * g1) := by
  have hp := Rat.mul_nonneg hlo hhi
  have ep : (g0 - s * g1) * (g0 + s * g1) = g0 * g0 - (s * s) * (g1 * g1) := by grind
  rw [ep] at hp
  have hgg : 0 ≤ g1 * g1 := by
    by_cases hg : 0 ≤ g1
    · exact Rat.mul_nonneg hg hg
    · have hg' : 0 ≤ -g1 := by grind
      have := Rat.mul_nonneg hg' hg'
      grind
  have hss := Rat.mul_le_mul_of_nonneg_right hs hgg
  have h1 : (3 - e) * (g1 * g1) ≤ g0 * g0 := by grind
  refine ⟨h1, ?_⟩
  -- (1 + e) g0^2 >= (1 + e)(3 - e) g1^2 = 3 g1^2 + e (2 - e) g1^2 >= 3 g1^2.
  have h1e : 0 ≤ 1 + e := by grind
  have h2 := Rat.mul_le_mul_of_nonneg_left h1 h1e
  have h3 : 0 ≤ e * (2 - e) * (g1 * g1) :=
    Rat.mul_nonneg (Rat.mul_nonneg he0 (by grind)) hgg
  have ex : (1 + e) * ((3 - e) * (g1 * g1)) = 3 * (g1 * g1) + e * (2 - e) * (g1 * g1) := by grind
  grind

/-- Under the guard no row exchange happens (|A10| <= |A00|, pivot = A00 = k g0). -/
theorem corner_guard_no_swap (e s g0 g1 : Rat) (he : e ≤ 2) (hs : 3 - e ≤ s * s) (hs0 : 0 < s)
    (hlo : 0 ≤ g0 - s * g1) (hhi : 0 ≤ g0 + s * g1) : g1 ≤ g0 ∧ -g1 ≤ g0 := by
  have h1 := sqrt3_ge_one e s he hs hs0
  by_cases hg : 0 ≤ g1
  · have := Rat.mul_le_mul_of_nonneg_left h1 hg
    constructor <;> grind
  · have hg' : 0 ≤ -g1 := by grind
    have := Rat.mul_le_mul_of_nonneg_left h1 hg'
    constructor <;> grind

/-- The elimination pivot p2 = k (g0^2 - g1^2) / g0 is >= ((2 - e)/3) k g0: no growth, well
conditioned (e = eps for the compiled constants: >= 0.6666 k g0). -/
theorem corner_guard_pivot (e k s g0 g1 p2 : Rat) (hk : 0 < k) (he0 : 0 ≤ e) (he : e ≤ 2)
    (hs : 3 - e ≤ s * s) (hlo : 0 ≤ g0 - s * g1) (hhi : 0 ≤ g0 + s * g1)
    -- second LU pivot: p2 * (k g0) = (k g0)(k g0) - (k g1)(k g1)
    (hp2 : p2 * (k * g0) = (k * g0) * (k * g0) - (k * g1) * (k * g1)) :
    (2 - e) * ((k * g0) * (k * g0)) ≤ 3 * (p2 * (k * g0)) := by
  obtain ⟨_, h2⟩ := corner_guard_det e s g0 g1 he0 he hs hlo hhi
  have hkk : 0 ≤ k * k := Rat.mul_nonneg (Rat.le_of_lt hk) (Rat.le_of_lt hk)
  have := Rat.mul_le_mul_of_nonneg_left h2 hkk
  rw [hp2]
  have e1 : (k * g0) * (k * g0) = (k * k) * (g0 * g0) := by grind
  have e2 : (k * g1) * (k * g1) = (k * k) * (g1 * g1) := by grind
  rw [e1, e2]
  grind

/-- Non-vacuity witness of the corner-guard statements: the compiled constants (e = eps,
s = s_guard, k = k_guard) with a nonconstant g (g0 = 1, g1 = 1/2) and its LU pivot satisfy
every hypothesis of corner_guard_det, corner_guard_no_swap and corner_guard_pivot. -/
theorem corner_guard_witness :
    ∃ e s k g0 g1 p2 : Rat, 0 ≤ e ∧ e ≤ 2 ∧ 3 - e ≤ s * s ∧ 0 < s ∧ 0 < k ∧ g1 ≠ 0 ∧
      0 ≤ g0 - s * g1 ∧ 0 ≤ g0 + s * g1 ∧
      p2 * (k * g0) = (k * g0) * (k * g0) - (k * g1) * (k * g1) := by
  refine ⟨eps, s_guard, k_guard, 1, 1 / 2, k_guard * (1 - 1 / 4), ?_⟩
  unfold eps s_guard c_guard k_guard
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> decide +kernel

/-- Exact 2x2 model of mat_scalar_lu_solve<2,3> (gkyl_mat_scalar_lu_priv.h): partial pivoting
(strictly larger |a10| swaps; ties keep row 0), zero pivot -> return b with info = k+1. -/
def rabs (x : Rat) : Rat := if x < 0 then -x else x

def lu2 (a00 a10 a01 a11 b0 b1 : Rat) : (Rat × Rat) × Nat :=
  if a00 = 0 ∧ a10 = 0 then ((b0, b1), 1)              -- mag == 0 at step 0
  else if rabs a10 > rabs a00 then                       -- strict: ties keep row 0
    -- rows exchanged: pivot row (a10, a11 | b1), eliminated row (a00, a01 | b0)
    if a01 - (a00 / a10) * a11 = 0 then ((b0, b1), 2)   -- mag == 0 at step 1
    else
      let z1 := (b0 - (a00 / a10) * b1) / (a01 - (a00 / a10) * a11)
      (((b1 - a11 * z1) / a10, z1), 0)
  else
    if a11 - (a10 / a00) * a01 = 0 then ((b0, b1), 2)
    else
      let z1 := (b1 - (a10 / a00) * b0) / (a11 - (a10 / a00) * a01)
      (((b0 - a01 * z1) / a00, z1), 0)

theorem rabs_eq_zero (x : Rat) : rabs x = 0 ↔ x = 0 := by
  unfold rabs; split <;> grind

theorem rabs_nonneg (x : Rat) : 0 ≤ rabs x := by
  unfold rabs; split <;> grind

/-- When the LU succeeds (info = 0) it solves A x = b exactly (exact arithmetic). -/
theorem lu2_solves (a00 a10 a01 a11 b0 b1 : Rat) (h : (lu2 a00 a10 a01 a11 b0 b1).2 = 0) :
    a00 * (lu2 a00 a10 a01 a11 b0 b1).1.1 + a01 * (lu2 a00 a10 a01 a11 b0 b1).1.2 = b0 ∧
    a10 * (lu2 a00 a10 a01 a11 b0 b1).1.1 + a11 * (lu2 a00 a10 a01 a11 b0 b1).1.2 = b1 := by
  by_cases hz : a00 = 0 ∧ a10 = 0
  · simp [lu2, hz] at h
  · by_cases hsw : rabs a10 > rabs a00
    · have hp : a10 ≠ 0 := by
        intro h0
        have := rabs_nonneg a00
        rw [(rabs_eq_zero a10).mpr h0] at hsw
        grind
      by_cases hu : a01 - (a00 / a10) * a11 = 0
      · simp [lu2, hz, hsw, hu] at h
      · simp only [lu2, hz, hsw, hu, if_false, if_true]
        constructor <;> grind
    · have hp : a00 ≠ 0 := by
        intro h0
        apply hz
        refine ⟨h0, ?_⟩
        have h1 : rabs a10 ≤ rabs a00 := by grind
        rw [(rabs_eq_zero a00).mpr h0] at h1
        have h2 := rabs_nonneg a10
        exact (rabs_eq_zero a10).mp (by grind)
      by_cases hu : a11 - (a10 / a00) * a01 = 0
      · simp [lu2, hz, hsw, hu] at h
      · simp only [lu2, hz, hsw, hu, if_false]
        constructor <;> grind

/-- Zero first column -> info = 1 and the unsolved right side is returned (the documented
fallback that mat_scalar_lu shares bit-for-bit with mat_warp_lu). -/
theorem lu2_zero_column (a01 a11 b0 b1 : Rat) : lu2 0 0 a01 a11 b0 b1 = ((b0, b1), 1) := by
  simp [lu2]

/-- Corner-negativity fallback (avgg = true): A = k g0 I, rhs = (f0, 0); with g0 > 0 the LU
succeeds and returns the cell-average quotient (f0 / (k g0), 0). -/
theorem fallback_cell_average (k g0 f0 : Rat) (hk : 0 < k) (hg : 0 < g0) :
    (lu2 (k * g0) 0 0 (k * g0) f0 0).2 = 0 ∧
    (lu2 (k * g0) 0 0 (k * g0) f0 0).1 = (f0 / (k * g0), 0) := by
  have hkg : 0 < k * g0 := Rat.mul_pos hk hg
  have hne : k * g0 ≠ 0 := by grind
  have hn : ¬ (rabs 0 > rabs (k * g0)) := by
    have := rabs_nonneg (k * g0)
    unfold rabs; grind
  have hz : ¬ (k * g0 = 0 ∧ (0 : Rat) = 0) := by grind
  have hu : ¬ (k * g0 - (0 / (k * g0)) * 0 = 0) := by grind
  unfold lu2
  rw [if_neg hz, if_neg hn, if_neg hu]
  refine ⟨rfl, ?_⟩
  apply Prod.ext
  · show (f0 - 0 * ((0 - 0 / (k * g0) * f0) / (k * g0 - 0 / (k * g0) * 0))) / (k * g0) = f0 / (k * g0)
    grind
  · show (0 - 0 / (k * g0) * f0) / (k * g0 - 0 / (k * g0) * 0) = 0
    grind

end Gk1x2v

-- Axiom audit (must list only propext, Classical.choice, Quot.sound; never sorryAx).
#print axioms Gk1x2v.piv_inv
#print axioms Gk1x2v.piv_is_thomas
#print axioms Gk1x2v.pivots_bounded
#print axioms Gk1x2v.guard_margin
#print axioms Gk1x2v.last_pivot_none
#print axioms Gk1x2v.last_pivot_periodic
#print axioms Gk1x2v.sm_shift
#print axioms Gk1x2v.rounded_step
#print axioms Gk1x2v.rounded_pivots_never_trip
#print axioms Gk1x2v.wht_roundtrip
#print axioms Gk1x2v.gl2_weak_product
#print axioms Gk1x2v.gl2_interpolates_weak_product_gen
#print axioms Gk1x2v.gl2_interpolates_weak_product
#print axioms Gk1x2v.gl2_nodal_product_near_half
#print axioms Gk1x2v.gl2_nodal_product_near_half_witness
#print axioms Gk1x2v.k_inv_sqrt2_in_interval
#print axioms Gk1x2v.k_guard_in_interval
#print axioms Gk1x2v.s_sqrt3_in_interval
#print axioms Gk1x2v.s_guard_in_interval
#print axioms Gk1x2v.guard_as_coded
#print axioms Gk1x2v.sqrt3_ge_one
#print axioms Gk1x2v.dropping_bmag_inv_mode1_wrong
#print axioms Gk1x2v.corner_guard_det
#print axioms Gk1x2v.corner_guard_no_swap
#print axioms Gk1x2v.corner_guard_pivot
#print axioms Gk1x2v.corner_guard_witness
#print axioms Gk1x2v.lu2_solves
#print axioms Gk1x2v.lu2_zero_column
#print axioms Gk1x2v.fallback_cell_average
