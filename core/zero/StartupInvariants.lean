/-
  StartupInvariants.lean -- pure Lean 4 core (`Init` only, no Mathlib, no `sorry`).

  Machine-checked index invariants of three startup/restart optimizations:

  WS2  `core/zero/array_rio.c` (`rio_runs_init`, `rio_sink_run`): a sub-array read is done as
       runs of `ncells` contiguous cells instead of cell by cell, ONLY when the innermost
       direction has stride 1 in BOTH the file and the memory layout (the guard of
       `rio_runs_init`; `rioLin` is the unit-inner-stride layout, `rioLinS` the general one).
       Runs of distinct outer indices never overlap (when the stride of the outer direction
       is at least the run length), and merging an outer direction into the run (only when
       its stride equals `ncells` in BOTH layouts, the `spans` test) is a bijection
       `(i, j) <-> i * ncells + j` between cells and run offsets, identical in both layouts,
       so every cell is read exactly once into its own place. Without the guard a run on a
       strided target writes elements between the target cells (`ws2_run_strided_clobbers`);
       with it, a strided target is read cell by cell (`ncells = 1`), a scatter that writes
       exactly the target cells and leaves every other element untouched
       (`ws2_scatter_inside`, `ws2_scatter_outside`, `ws2_strided_scatter_1d`).

  WS4  `gyrokinetic/zero/fem_poisson_perp.c` (`fem_poisson_perp_planes_share_pattern`,
       `fem_poisson_perp_csr_val_idx_ho_new`): when every plane has the (row, col) nonzero
       pattern of plane 0 (equal sizes and entry-by-entry equal, as checked), the CSR value
       index of plane p computed from plane 0's search shifted by `p * nnz0` equals the one a
       search of plane p gives, and the plane blocks `[p * nnz0, (p+1) * nnz0)` are disjoint.

  WS5  `core/zero/proj_on_basis.c` (`gkyl_proj_on_basis_advance`): the batched projection
       `coeff = wbasis^T * fun` (column-major, columns `c * num_ret_vals + n`) puts, at
       `coeff[c * ncoeff + n * num_basis + k]`, exactly the legacy per-cell quadrature
       `sum_imu (w[imu] * b_k(imu)) * f_n(imu)` of `gkyl_proj_on_basis_quad` (exact
       arithmetic over `Rat`; with `wbasis[k * Q + imu] = w[imu] * b_k(imu)` formed once).

  Axiom audit at the end: only `propext`, `Classical.choice`, `Quot.sound`; never `sorryAx`.
-/

namespace StartupInvariants

/-! ## Shared arithmetic: the run/plane index map `(i, j) ↦ i * n + j`. -/

/-- Division of a block offset recovers the outer index. -/
theorem blk_div (n i j : Nat) (hj : j < n) : (i * n + j) / n = i := by
  have hn : 0 < n := Nat.lt_of_le_of_lt (Nat.zero_le j) hj
  rw [Nat.add_comm, Nat.add_mul_div_right j i hn, Nat.div_eq_of_lt hj, Nat.zero_add]

/-- Remainder of a block offset recovers the inner index. -/
theorem blk_mod (n i j : Nat) (hj : j < n) : (i * n + j) % n = j := by
  rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hj]

/-- Injectivity: distinct (outer, inner) pairs have distinct offsets. -/
theorem blk_injective (n i₁ j₁ i₂ j₂ : Nat) (h₁ : j₁ < n) (h₂ : j₂ < n)
    (h : i₁ * n + j₁ = i₂ * n + j₂) : i₁ = i₂ ∧ j₁ = j₂ := by
  refine ⟨?_, ?_⟩
  · rw [← blk_div n i₁ j₁ h₁, ← blk_div n i₂ j₂ h₂, h]
  · rw [← blk_mod n i₁ j₁ h₁, ← blk_mod n i₂ j₂ h₂, h]

/-- Range: an offset of a block lies in `[0, m * n)`. -/
theorem blk_lt (m n i j : Nat) (hi : i < m) (hj : j < n) : i * n + j < m * n := by
  have h1 : i * n + j < i * n + n := Nat.add_lt_add_left hj _
  have h2 : i * n + n = (i + 1) * n := (Nat.succ_mul i n).symm
  have h3 : (i + 1) * n ≤ m * n := Nat.mul_le_mul_right n hi
  omega

/-- Surjectivity: every offset in `[0, m * n)` is the offset of a unique cell. -/
theorem blk_surjective (m n q : Nat) (hq : q < m * n) :
    q / n < m ∧ q % n < n ∧ q / n * n + q % n = q := by
  have hn : 0 < n := by
    cases n with
    | zero => rw [Nat.mul_zero] at hq; exact absurd hq (Nat.not_lt_zero q)
    | succ k => exact Nat.succ_pos k
  refine ⟨(Nat.div_lt_iff_lt_mul hn).2 hq, Nat.mod_lt q hn, ?_⟩
  rw [Nat.mul_comm]
  exact Nat.div_add_mod q n

/-! ## WS2: `array_rio` skip-iter runs. -/

/-- Linear index of cell `(i, j)` (outer index `i`, inner offset `j`) of a box at `base`
    in a layout whose outer direction has stride `S` (`rio_stride`). -/
def rioLin (base S i j : Nat) : Nat := base + i * S + j

/-- Runs of distinct outer indices do not overlap when the run length `n` is at most the
    outer stride `S` (the general, unmerged case: `ncells = shape` of the last direction). -/
theorem ws2_runs_disjoint (base S n i₁ j₁ i₂ j₂ : Nat) (hS : n ≤ S) (h₁ : j₁ < n)
    (h₂ : j₂ < n) (hne : i₁ ≠ i₂) : rioLin base S i₁ j₁ ≠ rioLin base S i₂ j₂ := by
  unfold rioLin
  intro h
  rcases Nat.lt_or_gt_of_ne hne with hlt | hlt
  · have hm : (i₁ + 1) * S ≤ i₂ * S := Nat.mul_le_mul_right S hlt
    rw [Nat.succ_mul] at hm
    omega
  · have hm : (i₂ + 1) * S ≤ i₁ * S := Nat.mul_le_mul_right S hlt
    rw [Nat.succ_mul] at hm
    omega

/-- Within a run, the cells are distinct (the run is read once, in order). -/
theorem ws2_run_cells_distinct (base S i j₁ j₂ : Nat) (h : rioLin base S i j₁ = rioLin base S i j₂) :
    j₁ = j₂ := by
  unfold rioLin at h
  omega

/-- The `spans` merge: with the outer stride equal to `ncells` in the file (`Sf`) and in
    memory (`Sm`), cell `(i, j)` is at the SAME run offset `i * ncells + j` past the run base
    in both layouts. -/
theorem ws2_merge_same_offset (fb mb ncells i j : Nat) :
    rioLin fb ncells i j - fb = rioLin mb ncells i j - mb := by
  unfold rioLin
  omega

/-- The merged run of `shape * ncells` cells is a bijection with the cells of the merged
    directions: every offset `q` of the run is exactly one cell `(q / ncells, q % ncells)`,
    and every cell of the box has an offset in the run. -/
theorem ws2_merge_bijection (shape ncells : Nat) :
    (∀ i j, i < shape → j < ncells →
      i * ncells + j < shape * ncells ∧ (i * ncells + j) / ncells = i ∧
        (i * ncells + j) % ncells = j) ∧
    (∀ q, q < shape * ncells →
      q / ncells < shape ∧ q % ncells < ncells ∧ q / ncells * ncells + q % ncells = q) := by
  refine ⟨fun i j hi hj => ⟨blk_lt shape ncells i j hi hj, blk_div ncells i j hj,
    blk_mod ncells i j hj⟩, fun q hq => blk_surjective shape ncells q hq⟩

/-- Merging is associative with the loop of `rio_runs_init`: merging direction `d-1`
    (shape `s₁`) into a run that already merged direction `d` (shape `s₀`, inner `n`)
    gives the offset of the single merge of `s₁ * s₀` blocks of `n`. -/
theorem ws2_merge_twice (n s₀ i₁ i₀ j : Nat) :
    i₁ * (s₀ * n) + (i₀ * n + j) = (i₁ * s₀ + i₀) * n + j := by
  rw [Nat.add_mul, Nat.mul_assoc, Nat.add_assoc]

/-- Applying a run copy (`rio_sink_run`: `dst[mb + q] := src[fb + q]` for `q < len`) gives,
    on the cells of a merged run, the value the per-cell loop copied. -/
def runCopy {α : Type} (src dst : Nat → α) (fb mb len : Nat) (a : Nat) : α :=
  if mb ≤ a ∧ a < mb + len then src (fb + (a - mb)) else dst a

theorem ws2_run_copy_cellwise {α : Type} (src dst : Nat → α) (fb mb shape ncells i j : Nat)
    (hi : i < shape) (hj : j < ncells) :
    runCopy src dst fb mb (shape * ncells) (rioLin mb ncells i j) =
      src (rioLin fb ncells i j) := by
  have hlt := blk_lt shape ncells i j hi hj
  unfold runCopy rioLin
  have hc : mb ≤ mb + i * ncells + j ∧ mb + i * ncells + j < mb + shape * ncells := by omega
  rw [if_pos hc]
  congr 1
  omega

/-- Outside the run, the destination is untouched. -/
theorem ws2_run_copy_outside {α : Type} (src dst : Nat → α) (fb mb len a : Nat)
    (h : a < mb ∨ mb + len ≤ a) : runCopy src dst fb mb len a = dst a := by
  unfold runCopy
  rw [if_neg]
  omega

/-! ### WS2: the unit-inner-stride precondition and the strided scatter. -/

/-- Linear index of cell `(i, j)` in a layout whose outer direction has stride `S` and whose
    innermost direction has stride `T` (`rio_stride` of the last direction; a range deflated
    from a parent keeps the parent strides, so `T` may exceed 1). -/
def rioLinS (base S T i j : Nat) : Nat := base + i * S + j * T

/-- The run model `rioLin` is the strided layout with the precondition `T = 1`. -/
theorem ws2_rioLin_unit_stride (base S T i j : Nat) (hT : T = 1) :
    rioLinS base S T i j = rioLin base S i j := by
  subst hT
  unfold rioLinS rioLin
  omega

/-- The run length `rio_runs_init` uses: the innermost shape only when the innermost stride
    is 1 in both layouts, otherwise single cells. -/
def rioRunLen (Tf Tm shape : Nat) : Nat := if Tf = 1 ∧ Tm = 1 then shape else 1

/-- Under the guard (unit inner strides in both layouts), the run copy of `rio_sink_run`
    puts the value of every file cell of the run at the memory address of the same cell. -/
theorem ws2_run_copy_cellwise_guarded {α : Type} (src dst : Nat → α)
    (fb mb Tf Tm shape ncells i j : Nat) (hTf : Tf = 1) (hTm : Tm = 1)
    (hi : i < shape) (hj : j < ncells) :
    runCopy src dst fb mb (shape * ncells) (rioLinS mb ncells Tm i j) =
      src (rioLinS fb ncells Tf i j) := by
  rw [ws2_rioLin_unit_stride mb ncells Tm i j hTm, ws2_rioLin_unit_stride fb ncells Tf i j hTf]
  exact ws2_run_copy_cellwise src dst fb mb shape ncells i j hi hj

/-- Necessity of the guard (the reviewed failure): a run of `n >= 2` cells copied as if
    contiguous into a target of innermost stride `T >= 2` writes the element right after the
    first target cell, which is no cell of the target row: a neighbor outside the slice. -/
theorem ws2_run_strided_clobbers (mb T n : Nat) (hT : 2 ≤ T) (hn : 2 ≤ n) :
    (mb ≤ mb + 1 ∧ mb + 1 < mb + n) ∧ ∀ j, mb + 1 ≠ mb + j * T := by
  refine ⟨by omega, fun j h => ?_⟩
  have h1 : j * T = 1 := by omega
  cases j with
  | zero => rw [Nat.zero_mul] at h1; omega
  | succ k =>
    have : T ≤ (k + 1) * T := Nat.le_mul_of_pos_left T (Nat.succ_pos k)
    omega

/-- One step of the cell-by-cell read: cell `c` of the target is read from file address
    `faddr c` into memory address `addr c` (`gkyl_range_idx` of the target). -/
def scatterStep {α : Type} (src : Nat → α) (addr faddr : Nat → Nat) (m : Nat → α) (c : Nat) :
    Nat → α :=
  fun a => if a = addr c then src (faddr c) else m a

/-- The cell-by-cell read of the cells `cells` of the target (the `ncells = 1` runs). -/
def scatter {α : Type} (src dst : Nat → α) (addr faddr : Nat → Nat) (cells : List Nat) :
    Nat → α :=
  cells.foldl (scatterStep src addr faddr) dst

/-- An element that is the address of no target cell is never written: the scatter writes
    strictly inside the target and never touches a neighbor outside it. -/
theorem ws2_scatter_outside {α : Type} (src dst : Nat → α) (addr faddr : Nat → Nat)
    (cells : List Nat) (a : Nat) (h : ∀ c, c ∈ cells → addr c ≠ a) :
    scatter src dst addr faddr cells a = dst a := by
  unfold scatter
  induction cells generalizing dst with
  | nil => rfl
  | cons c cs ih =>
    simp only [List.foldl]
    rw [ih (scatterStep src addr faddr dst c) (fun c' hc' => h c' (List.mem_cons_of_mem c hc'))]
    unfold scatterStep
    have hne : a ≠ addr c := fun he => h c List.mem_cons_self he.symm
    rw [if_neg hne]

/-- Every element written is the address of a target cell (contrapositive form). -/
theorem ws2_scatter_written_in_target {α : Type} (src dst : Nat → α) (addr faddr : Nat → Nat)
    (cells : List Nat) (a : Nat) (h : scatter src dst addr faddr cells a ≠ dst a) :
    ∃ c, c ∈ cells ∧ addr c = a := by
  refine Classical.byContradiction fun hno => ?_
  apply h
  apply ws2_scatter_outside
  intro c hc he
  exact hno ⟨c, hc, he⟩

/-- When distinct target cells have distinct addresses (the target layout is injective), every
    target cell ends up holding its own file value. -/
theorem ws2_scatter_inside {α : Type} (src dst : Nat → α) (addr faddr : Nat → Nat)
    (cells : List Nat) (hinj : ∀ x y, x ∈ cells → y ∈ cells → addr x = addr y → x = y)
    (c : Nat) (hc : c ∈ cells) :
    scatter src dst addr faddr cells (addr c) = src (faddr c) := by
  unfold scatter
  induction cells generalizing dst with
  | nil => exact absurd hc List.not_mem_nil
  | cons c' cs ih =>
    simp only [List.foldl]
    have hinj' : ∀ x y, x ∈ cs → y ∈ cs → addr x = addr y → x = y := fun x y hx hy =>
      hinj x y (List.mem_cons_of_mem c' hx) (List.mem_cons_of_mem c' hy)
    by_cases hcs : c ∈ cs
    · exact ih (scatterStep src addr faddr dst c') hinj' hcs
    · have hcc : c = c' := by
        rcases List.mem_cons.mp hc with h | h
        · exact h
        · exact absurd h hcs
      subst hcc
      have hout : ∀ x, x ∈ cs → addr x ≠ addr c := fun x hx he =>
        hcs (hinj x c (List.mem_cons_of_mem c hx) List.mem_cons_self he ▸ hx)
      have := ws2_scatter_outside src (scatterStep src addr faddr dst c) addr faddr cs (addr c) hout
      unfold scatter at this
      rw [this]
      unfold scatterStep
      rw [if_pos rfl]

/-- The 1D strided target of the review (`stride.c`): `n` cells at `base + j * T`, `T >= 1`,
    read from file cells `fb + j`. Every target cell gets its file value, and every other
    element (in particular the `T - 1` neighbors between two target cells) keeps its value. -/
theorem ws2_strided_scatter_1d {α : Type} (src dst : Nat → α) (base fb T n : Nat) (hT : 1 ≤ T) :
    (∀ j, j < n →
      scatter src dst (fun j => base + j * T) (fun j => fb + j) (List.range n) (base + j * T) =
        src (fb + j)) ∧
    (∀ a, (∀ j, j < n → a ≠ base + j * T) →
      scatter src dst (fun j => base + j * T) (fun j => fb + j) (List.range n) a = dst a) := by
  have hinj : ∀ x y, x ∈ List.range n → y ∈ List.range n →
      base + x * T = base + y * T → x = y := by
    intro x y _ _ h
    have hxy : x * T = y * T := by omega
    exact Nat.eq_of_mul_eq_mul_right (by omega) hxy
  refine ⟨fun j hj => ?_, fun a ha => ?_⟩
  · exact ws2_scatter_inside src dst (fun j => base + j * T) (fun j => fb + j) (List.range n)
      hinj j (List.mem_range.mpr hj)
  · apply ws2_scatter_outside
    intro c hc he
    exact ha c (List.mem_range.mp hc) he.symm

/-- Instance check (the reviewed case: 4 cells, stride 3, base 1, file values 10..13): the
    neighbor at address 2 (between the first two target cells) keeps its sentinel. -/
theorem ws2_stride3_example :
    scatter (fun a => (a : Int) + 10) (fun _ => -1) (fun j => 1 + j * 3) (fun j => j) (List.range 4) 2 =
      -1 ∧
    scatter (fun a => (a : Int) + 10) (fun _ => -1) (fun j => 1 + j * 3) (fun j => j) (List.range 4) 4 =
      11 := by
  decide

/-! ## WS4: `fem_poisson_perp` plane-0 CSR row-pointer shift. -/

/-- The pattern check of `fem_poisson_perp_planes_share_pattern` (equal sizes and equal
    (row, col) at every iteration position) implies the patterns are equal. -/
theorem ws4_pattern_eq (l₀ lp : List (Nat × Nat)) (hlen : lp.length = l₀.length)
    (hpt : ∀ m (h₀ : m < l₀.length) (hp : m < lp.length), lp[m] = l₀[m]) : lp = l₀ :=
  List.ext_getElem hlen (fun m hp h₀ => hpt m h₀ hp)

/-- CSR value index of a stencil entry of plane `p`: `paridx * nnz + off`. -/
def csrIdx (p nnz : Nat) (off : Int) : Int := (p : Int) * (nnz : Int) + off

/-- Shift invariant: for ANY position function of the nonzero pattern (the sorted binary
    search of `fem_poisson_perp_nonzero_pos` reads only (row, col)), the shared path's
    `p * nnz0 + pos(plane 0)` equals the per-plane search `p * nnz_p + pos(plane p)`,
    including the `-1` (absent entry) case. -/
theorem ws4_shift_invariant (pos : List (Nat × Nat) → Nat → Nat → Int)
    (l₀ lp : List (Nat × Nat)) (hlen : lp.length = l₀.length)
    (hpt : ∀ m (h₀ : m < l₀.length) (hp : m < lp.length), lp[m] = l₀[m]) (p r c : Nat) :
    csrIdx p lp.length (pos lp r c) = csrIdx p l₀.length (pos l₀ r c) := by
  rw [ws4_pattern_eq l₀ lp hlen hpt]

/-- The value blocks of distinct planes are disjoint: a found position `off < nnz0` of
    plane `p₁` never aliases one of plane `p₂ ≠ p₁`. -/
theorem ws4_plane_blocks_disjoint (nnz p₁ p₂ o₁ o₂ : Nat) (h₁ : o₁ < nnz) (h₂ : o₂ < nnz)
    (hne : p₁ ≠ p₂) : p₁ * nnz + o₁ ≠ p₂ * nnz + o₂ := by
  intro h
  exact hne (blk_injective nnz p₁ o₁ p₂ o₂ h₁ h₂ h).1

/-- And they stay inside the batched values of `num_planes` planes. -/
theorem ws4_plane_block_bound (nnz np p o : Nat) (hp : p < np) (ho : o < nnz) :
    p * nnz + o < np * nnz :=
  blk_lt np nnz p o hp ho

/-- The integer CSR index of a found entry equals the natural-number block offset. -/
theorem ws4_csr_found (p nnz o : Nat) : csrIdx p nnz (o : Int) = ((p * nnz + o : Nat) : Int) := by
  unfold csrIdx
  simp [Int.natCast_add, Int.natCast_mul]

/-! ## WS5: `proj_on_basis` batched contraction. -/

/-- `∑_{i < n} f i` over `Rat`. -/
def sumTo (f : Nat → Rat) : Nat → Rat
  | 0 => 0
  | n + 1 => sumTo f n + f n

theorem sumTo_congr (f g : Nat → Rat) (n : Nat) (h : ∀ i, i < n → f i = g i) :
    sumTo f n = sumTo g n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumTo]
    rw [ih (fun i hi => h i (Nat.lt_succ_of_lt hi)), h n (Nat.lt_succ_self n)]

/-- Legacy per-cell quadrature (`gkyl_proj_on_basis_quad`), coefficient `k` of component
    `n`: `∑_imu weights[imu] * basis_at_ords[k + NB * imu] * fun_at_ords[n + R * imu]`
    with `fun_at_ords` of cell `c` given by `f c` (node-major, `R = num_ret_vals`). -/
def legacyQuad (Q NB R : Nat) (w : Nat → Rat) (bao : Nat → Rat) (f : Nat → Nat → Rat)
    (c n k : Nat) : Rat :=
  sumTo (fun imu => w imu * bao (k + NB * imu) * f c (n + R * imu)) Q

/-- `wbasis[k * Q + imu] = weights[imu] * basis_at_ords[k + NB * imu]` (formed in `inew`). -/
def wbasis (Q NB : Nat) (w : Nat → Rat) (bao : Nat → Rat) (a : Nat) : Rat :=
  w (a % Q) * bao (a / Q + NB * (a % Q))

/-- Batched `fun` buffer: `fun_c[n * Q + i]` at `fun[c * R * Q + n * Q + i]`, column-major
    `Q x (R * ncells)`, filled with the same evaluations `f c (n + R * i)`. -/
def batchFun (Q R : Nat) (f : Nat → Nat → Rat) (a : Nat) : Rat :=
  f (a / Q / R) (a / Q % R + R * (a % Q))

/-- `coeff = wbasis^T * fun`, column-major `NB x (R * ncells)`:
    `coeff[col * NB + k] = ∑_imu wbasis[k * Q + imu] * fun[col * Q + imu]`. -/
def batchCoeff (Q NB R : Nat) (w bao : Nat → Rat) (f : Nat → Nat → Rat) (a : Nat) : Rat :=
  sumTo (fun imu => wbasis Q NB w bao ((a % NB) * Q + imu) * batchFun Q R f ((a / NB) * Q + imu)) Q

/-- The memcpy offset of `gkyl_proj_on_basis_advance`: component `n`, coefficient `k` of
    cell `c` is at `c * ncoeff + n * NB + k = (c * R + n) * NB + k`. -/
theorem ws5_offset (NB R c n k : Nat) : c * (R * NB) + n * NB + k = (c * R + n) * NB + k := by
  rw [Nat.add_mul, Nat.mul_assoc]

/-- Batched contraction exactness: the coefficient the batched path copies to `arr` equals
    the legacy per-cell quadrature, for every cell, component and basis function. -/
theorem ws5_batched_exact (Q NB R : Nat) (w bao : Nat → Rat) (f : Nat → Nat → Rat)
    (c n k : Nat) (hR : n < R) (hk : k < NB) :
    batchCoeff Q NB R w bao f (c * (R * NB) + n * NB + k) = legacyQuad Q NB R w bao f c n k := by
  unfold batchCoeff legacyQuad
  rw [ws5_offset]
  have hmod : ((c * R + n) * NB + k) % NB = k := blk_mod NB (c * R + n) k hk
  have hdiv : ((c * R + n) * NB + k) / NB = c * R + n := blk_div NB (c * R + n) k hk
  rw [hmod, hdiv]
  apply sumTo_congr
  intro imu himu
  unfold wbasis batchFun
  have e1 : (k * Q + imu) % Q = imu := blk_mod Q k imu himu
  have e2 : (k * Q + imu) / Q = k := blk_div Q k imu himu
  have e3 : ((c * R + n) * Q + imu) % Q = imu := blk_mod Q (c * R + n) imu himu
  have e4 : ((c * R + n) * Q + imu) / Q = c * R + n := blk_div Q (c * R + n) imu himu
  have e5 : (c * R + n) / R = c := blk_div R c n hR
  have e6 : (c * R + n) % R = n := blk_mod R c n hR
  rw [e1, e2, e4, e3, e5, e6]

/-- The leading `nwrite = min(ncoeff, ncomp)` components written per cell are exactly the
    leading legacy coefficients: every index below `nwrite` is some `(n, k)` with
    `n < R`, `k < NB`. -/
theorem ws5_nwrite_cover (NB R ncomp m : Nat) (hm : m < min (R * NB) ncomp) :
    m / NB < R ∧ m % NB < NB ∧ m / NB * NB + m % NB = m :=
  blk_surjective R NB m (Nat.lt_of_lt_of_le hm (Nat.min_le_left _ _))

/-- Distinct cells of one batch write disjoint destinations in `coeff`. -/
theorem ws5_cells_disjoint (ncoeff c₁ c₂ m₁ m₂ : Nat) (h₁ : m₁ < ncoeff) (h₂ : m₂ < ncoeff)
    (hne : c₁ ≠ c₂) : c₁ * ncoeff + m₁ ≠ c₂ * ncoeff + m₂ :=
  ws4_plane_blocks_disjoint ncoeff c₁ c₂ m₁ m₂ h₁ h₂ hne

/-- Instance check: the theorem applies to a concrete batch (Q = 2, NB = 2, R = 2,
    cell 1, component 1, coefficient 1, i.e. `coeff[7]`). -/
theorem ws5_example :
    batchCoeff 2 2 2 (fun i => if i = 0 then 1 else 3) (fun a => (a : Rat) + 1)
      (fun c a => (c : Rat) * 10 + a) (1 * (2 * 2) + 1 * 2 + 1) =
    legacyQuad 2 2 2 (fun i => if i = 0 then 1 else 3) (fun a => (a : Rat) + 1)
      (fun c a => (c : Rat) * 10 + a) 1 1 1 :=
  ws5_batched_exact 2 2 2 _ _ _ 1 1 1 (by decide) (by decide)

end StartupInvariants

-- Axiom audit (must list only propext, Classical.choice, Quot.sound; never sorryAx).
#print axioms StartupInvariants.blk_div
#print axioms StartupInvariants.blk_mod
#print axioms StartupInvariants.blk_injective
#print axioms StartupInvariants.blk_lt
#print axioms StartupInvariants.blk_surjective
#print axioms StartupInvariants.ws2_runs_disjoint
#print axioms StartupInvariants.ws2_run_cells_distinct
#print axioms StartupInvariants.ws2_merge_same_offset
#print axioms StartupInvariants.ws2_merge_bijection
#print axioms StartupInvariants.ws2_merge_twice
#print axioms StartupInvariants.ws2_run_copy_cellwise
#print axioms StartupInvariants.ws2_run_copy_outside
#print axioms StartupInvariants.ws2_rioLin_unit_stride
#print axioms StartupInvariants.ws2_run_copy_cellwise_guarded
#print axioms StartupInvariants.ws2_run_strided_clobbers
#print axioms StartupInvariants.ws2_scatter_outside
#print axioms StartupInvariants.ws2_scatter_written_in_target
#print axioms StartupInvariants.ws2_scatter_inside
#print axioms StartupInvariants.ws2_strided_scatter_1d
#print axioms StartupInvariants.ws2_stride3_example
#print axioms StartupInvariants.ws4_pattern_eq
#print axioms StartupInvariants.ws4_shift_invariant
#print axioms StartupInvariants.ws4_plane_blocks_disjoint
#print axioms StartupInvariants.ws4_plane_block_bound
#print axioms StartupInvariants.ws4_csr_found
#print axioms StartupInvariants.sumTo_congr
#print axioms StartupInvariants.ws5_offset
#print axioms StartupInvariants.ws5_batched_exact
#print axioms StartupInvariants.ws5_nwrite_cover
#print axioms StartupInvariants.ws5_cells_disjoint
#print axioms StartupInvariants.ws5_example
