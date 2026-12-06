// Wave-4 Unit W4-B GPU parity tests for the non-RDC Vlasov fast paths.
//
//  * gkyl_vlasov_cross_prim_moms_bgk (vlasov/zero/vlasov_cross_prim_moms_bgk_cu.cu): the GPU
//    advance dispatches directly to one __global__ kernel per (basis type, cdim, vdim,
//    poly_order), with the generated cross-moment kernels inlined in that translation unit (no
//    device function pointers). It must reproduce the host advance for serendipity 1x1v/1x2v/
//    1x3v/2x2v/2x3v/3x3v and for the 1x3v tensor p2 basis, keep ghost cells bit-exact, and be a
//    no-op for an empty configuration range.
//  * gkyl_dg_calc_em_vars: the bvar advance (B_i B_j -> b_i b_j -> b_i and its surface
//    expansions) and div(b)/max(|b_i|) run through dg_calc_em_vars_fast_cu.cu for serendipity
//    1x p1/p2, 2x p1, 3x p1 and tensor 2x p2. The GPU result must match the host result
//    (rel_l2 < 1e-12), the activation flag up->use_fast_cu must be true, ghost cells must stay
//    bit-exact and an empty range must be a no-op.
//
// The inputs are physical (|B|^2 > 0, positive masses/densities/temperatures, finite parameters);
// the arrays hold pseudo-random modal coefficients in [-1,1] with a smooth, well conditioned
// magnetic field. Comparisons are relative L2 norms over the interior range.
#include <acutest.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_calc_em_vars.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
#include <gkyl_vlasov_cross_prim_moms_bgk.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_eqn.h>
#include <gkyl_wv_maxwell.h>

// The struct definition is needed to check the positive activation flag up->use_fast_cu. The
// kernel tables and choose_* helpers of the private header are skipped: this test TU must not
// instantiate device function pointer tables.
#define GKYL_DG_CALC_EM_VARS_NO_KERN_TABLES
#include <gkyl_dg_calc_em_vars_priv.h>

#ifdef GKYL_HAVE_CUDA
#include <cuda_runtime.h>

// Defined in vlasov/zero/vlasov_cross_prim_moms_bgk_cu.cu (non-RDC fast path).
extern bool gkyl_vlasov_cross_prim_moms_bgk_fast_supported(
  int cdim, int vdim, int poly_order, enum gkyl_basis_type b_type
);
#endif

// ---------------------------------------------------------------------------------------------
// Small deterministic RNG and array helpers.
// ---------------------------------------------------------------------------------------------
static uint64_t
xs64(uint64_t *state)
{
  uint64_t x = *state;
  x ^= x << 13;
  x ^= x >> 7;
  x ^= x << 17;
  *state = x;
  return x;
}

// Deterministic pseudo-random double in [-1, 1).
static double
rand_sym(uint64_t *state)
{
  return 2.0 * ((double)(xs64(state) >> 11) * (1.0 / 9007199254740992.0)) - 1.0;
}

// Fill every component of every cell of `rng` with base + a pseudo-random value in [-1,1).
static void
fill_rand(struct gkyl_array *arr, const struct gkyl_range *rng, long nc, uint64_t *state,
  double base)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, rng);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(rng, iter.idx);
    double *d = gkyl_array_fetch(arr, loc);
    for (long k = 0; k < nc; ++k) {
      d[k] = base + rand_sym(state);
    }
  }
}

#ifdef GKYL_HAVE_CUDA
// Relative L2 difference of two host arrays over `rng`.
static double
rel_l2(const struct gkyl_array *ref, const struct gkyl_array *tst, const struct gkyl_range *rng,
  long nc)
{
  double num = 0.0, den = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, rng);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(rng, iter.idx);
    const double *r = gkyl_array_cfetch(ref, loc);
    const double *t = gkyl_array_cfetch(tst, loc);
    for (long k = 0; k < nc; ++k) {
      double d = t[k] - r[k];
      num += d * d;
      den += r[k] * r[k];
    }
  }
  return sqrt(num) / (sqrt(den) + 1e-300);
}

// True if every ghost cell of `arr` (cells of ext outside loc) still holds `sentinel`.
static bool
ghosts_untouched(
  const struct gkyl_array *arr, const struct gkyl_range *ext, const struct gkyl_range *loc,
  long nc, double sentinel)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, ext);
  while (gkyl_range_iter_next(&iter)) {
    if (gkyl_range_contains_idx(loc, iter.idx)) {
      continue;
    }
    long idx = gkyl_range_idx(ext, iter.idx);
    const double *d = gkyl_array_cfetch(arr, idx);
    for (long k = 0; k < nc; ++k) {
      if (d[k] != sentinel) {
        return false;
      }
    }
  }
  return true;
}

// Compare integer arrays over `rng`.
static bool
int_arrays_equal(
  const struct gkyl_array *a, const struct gkyl_array *b, const struct gkyl_range *rng, long nc)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, rng);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(rng, iter.idx);
    const int *da = gkyl_array_cfetch(a, loc);
    const int *db = gkyl_array_cfetch(b, loc);
    for (long k = 0; k < nc; ++k) {
      if (da[k] != db[k]) {
        return false;
      }
    }
  }
  return true;
}
#endif

// True if every cell of `ext` holds `sentinel` (i.e. the array was not touched at all).
static bool
array_all_value(const struct gkyl_array *arr, const struct gkyl_range *ext, long nc,
  double sentinel)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, ext);
  while (gkyl_range_iter_next(&iter)) {
    long idx = gkyl_range_idx(ext, iter.idx);
    const double *d = gkyl_array_cfetch(arr, idx);
    for (long k = 0; k < nc; ++k) {
      if (d[k] != sentinel) {
        return false;
      }
    }
  }
  return true;
}

// Zero-volume sub-range of `ext` (upper[0] below lower[0]).
static void
empty_range(struct gkyl_range *rng, const struct gkyl_range *ext)
{
  int lo[GKYL_MAX_DIM], hi[GKYL_MAX_DIM];
  for (int d = 0; d < ext->ndim; ++d) {
    lo[d] = ext->lower[d];
    hi[d] = ext->upper[d];
  }
  hi[0] = lo[0] - 1;
  gkyl_sub_range_init(rng, ext, lo, hi);
}

static void
make_grid(struct gkyl_rect_grid *grid, struct gkyl_range *local, struct gkyl_range *local_ext,
  int cdim, int cells_per_dim)
{
  int cells[GKYL_MAX_DIM], nghost[GKYL_MAX_DIM];
  double xlo[GKYL_MAX_DIM], xup[GKYL_MAX_DIM];
  for (int d = 0; d < cdim; ++d) {
    cells[d] = cells_per_dim;
    nghost[d] = 1;
    xlo[d] = 0.0;
    xup[d] = 1.0;
  }
  gkyl_rect_grid_init(grid, cdim, xlo, xup, cells);
  gkyl_create_grid_ranges(grid, nghost, local_ext, local);
}

// ---------------------------------------------------------------------------------------------
// Cross BGK primitive moments: GPU vs CPU parity.
// ---------------------------------------------------------------------------------------------
static void
cross_bgk_case(int cdim, int vdim, int poly_order, bool tensor_phase)
{
  struct gkyl_basis cbasis, pbasis;
  if (tensor_phase) {
    gkyl_cart_modal_tensor(&cbasis, cdim, poly_order);
    gkyl_cart_modal_tensor(&pbasis, cdim + vdim, poly_order);
  } else {
    gkyl_cart_modal_serendip(&cbasis, cdim, poly_order);
    gkyl_cart_modal_serendip(&pbasis, cdim + vdim, poly_order);
  }

  // prim_moms layout: n (nc modes), u (vdim*nc), vtsq (nc).
  const long nc = cbasis.num_basis;
  const long ncomp = (vdim + 2) * nc;

  struct gkyl_rect_grid grid;
  struct gkyl_range local, local_ext, empty;
  make_grid(&grid, &local, &local_ext, cdim, 3);
  empty_range(&empty, &local_ext);
  TEST_CHECK(empty.volume == 0);

  struct gkyl_array *self_ho = gkyl_array_new(GKYL_DOUBLE, ncomp, local_ext.volume);
  struct gkyl_array *other_ho = gkyl_array_new(GKYL_DOUBLE, ncomp, local_ext.volume);
  struct gkyl_array *ref_ho = gkyl_array_new(GKYL_DOUBLE, ncomp, local_ext.volume);
  struct gkyl_array *tst_ho = gkyl_array_new(GKYL_DOUBLE, ncomp, local_ext.volume);

  const double sentinel = 1.2345678901234e+5;
  gkyl_array_clear(ref_ho, sentinel);
  gkyl_array_clear(tst_ho, sentinel);

  uint64_t st = 0x9e3779b97f4a7c15ULL + (uint64_t)(cdim * 100 + vdim * 10 + poly_order);
  // Physical inputs: positive densities and temperatures, finite bulk velocities.
  fill_rand(self_ho, &local, nc, &st, 1.0); // n
  fill_rand(self_ho, &local, nc, &st, 0.0); // u (overwritten below)
  fill_rand(other_ho, &local, nc, &st, 1.0);
  // Re-fill in the actual layout to keep n and vtsq positive.
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local, iter.idx);
    double *fs = gkyl_array_fetch(self_ho, loc);
    double *fo = gkyl_array_fetch(other_ho, loc);
    for (long k = 0; k < nc; ++k) {
      fs[k] = 1.0 + 0.1 * rand_sym(&st);                    // n_self
      fo[k] = 0.8 + 0.1 * rand_sym(&st);                    // n_other
      for (int v = 0; v < vdim; ++v) {
        fs[(1 + v) * nc + k] = 0.2 * rand_sym(&st);         // u_self
        fo[(1 + v) * nc + k] = 0.2 * rand_sym(&st);         // u_other
      }
      fs[(1 + vdim) * nc + k] = 1.0 + 0.1 * rand_sym(&st);  // vtsq_self
      fo[(1 + vdim) * nc + k] = 1.0 + 0.1 * rand_sym(&st);  // vtsq_other
    }
  }

  const double delta_sr = 0.25, betap1 = 1.5, m_self = 1.0, m_other = 3.0;

  struct gkyl_vlasov_cross_prim_moms_bgk *up_ho =
    gkyl_vlasov_cross_prim_moms_bgk_new(&pbasis, &cbasis, false);
  gkyl_vlasov_cross_prim_moms_bgk_advance(
    up_ho, &local, delta_sr, betap1, m_self, self_ho, m_other, other_ho, ref_ho);

  // Empty configuration range must be a no-op.
  struct gkyl_array *noop_ho = gkyl_array_new(GKYL_DOUBLE, ncomp, local_ext.volume);
  gkyl_array_clear(noop_ho, sentinel);
  gkyl_vlasov_cross_prim_moms_bgk_advance(
    up_ho, &empty, delta_sr, betap1, m_self, self_ho, m_other, other_ho, noop_ho);
  TEST_CHECK(array_all_value(noop_ho, &local_ext, ncomp, sentinel));
  gkyl_array_release(noop_ho);

  gkyl_vlasov_cross_prim_moms_bgk_release(up_ho);

#ifdef GKYL_HAVE_CUDA
  // Positive activation: the direct-dispatch GPU path must cover this basis.
  TEST_CHECK(gkyl_vlasov_cross_prim_moms_bgk_fast_supported(
    cdim, vdim, poly_order, tensor_phase ? GKYL_BASIS_MODAL_TENSOR :
                                           GKYL_BASIS_MODAL_SERENDIPITY));

  struct gkyl_array *self_cu = gkyl_array_cu_dev_new(GKYL_DOUBLE, ncomp, local_ext.volume);
  struct gkyl_array *other_cu = gkyl_array_cu_dev_new(GKYL_DOUBLE, ncomp, local_ext.volume);
  struct gkyl_array *out_cu = gkyl_array_cu_dev_new(GKYL_DOUBLE, ncomp, local_ext.volume);
  gkyl_array_copy(self_cu, self_ho);
  gkyl_array_copy(other_cu, other_ho);
  gkyl_array_clear(out_cu, sentinel);

  struct gkyl_vlasov_cross_prim_moms_bgk *up_cu =
    gkyl_vlasov_cross_prim_moms_bgk_new(&pbasis, &cbasis, true);
  gkyl_vlasov_cross_prim_moms_bgk_advance(
    up_cu, &local, delta_sr, betap1, m_self, self_cu, m_other, other_cu, out_cu);
  gkyl_array_copy(tst_ho, out_cu);

  double err = rel_l2(ref_ho, tst_ho, &local, ncomp);
  TEST_CHECK(err < 1e-12);
  TEST_MSG("cross_bgk %dx%dx p%d tensor=%d: rel_l2=%.3e", cdim, vdim, poly_order,
    (int)tensor_phase, err);
  TEST_CHECK(ghosts_untouched(tst_ho, &local_ext, &local, ncomp, sentinel));

  // Empty configuration range must be a no-op on the GPU too.
  gkyl_array_clear(out_cu, sentinel);
  gkyl_vlasov_cross_prim_moms_bgk_advance(
    up_cu, &empty, delta_sr, betap1, m_self, self_cu, m_other, other_cu, out_cu);
  gkyl_array_copy(tst_ho, out_cu);
  TEST_CHECK(array_all_value(tst_ho, &local_ext, ncomp, sentinel));

  gkyl_vlasov_cross_prim_moms_bgk_release(up_cu);
  gkyl_array_release(self_cu);
  gkyl_array_release(other_cu);
  gkyl_array_release(out_cu);
#endif

  gkyl_array_release(self_ho);
  gkyl_array_release(other_ho);
  gkyl_array_release(ref_ho);
  gkyl_array_release(tst_ho);
}

// ---------------------------------------------------------------------------------------------
// EM variables (bvar advance + div_b): GPU vs CPU parity + positive activation.
// ---------------------------------------------------------------------------------------------
static void
em_vars_case_range(int cdim, int poly_order, bool tensor_basis, bool use_subrange)
{
  struct gkyl_basis cbasis;
  if (tensor_basis) {
    gkyl_cart_modal_tensor(&cbasis, cdim, poly_order);
  } else {
    gkyl_cart_modal_serendip(&cbasis, cdim, poly_order);
  }

  struct gkyl_rect_grid grid;
  struct gkyl_range local, local_ext, empty;
  make_grid(&grid, &local, &local_ext, cdim, (cdim == 3) ? 3 : 4);
  empty_range(&empty, &local_ext);
  const struct gkyl_range *adv_rng = use_subrange ? &local : &local_ext;

  const long nc = cbasis.num_basis;
  const long nbasis_surf = nc / (poly_order + 1);
  const long ncomp_em = 8 * nc;
  const long ncomp_bvar = 9 * nc;
  const long ncomp_bsurf = 2 * cdim * 4 * nbasis_surf;
  const long ncomp_maxb = 2 * cdim * nbasis_surf;
  const long ncomp_divb = nc;
  const double sentinel = 7.75;

  struct gkyl_array *em_ho = gkyl_array_new(GKYL_DOUBLE, ncomp_em, local_ext.volume);
  gkyl_array_clear(em_ho, 0.0);
  uint64_t st = 0xfeedface01234567ull ^ ((uint64_t)cdim << 16) ^ ((uint64_t)poly_order << 8) ^
                (uint64_t)tensor_basis;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local_ext, iter.idx);
    double *em = gkyl_array_fetch(em_ho, loc);
    for (int comp = 0; comp < 8; ++comp) {
      for (long k = 0; k < nc; ++k) {
        double base = 0.0;
        if (k == 0) {
          if (comp == 3) base = 2.0;      // Bx cell-average > 0
          else if (comp == 4) base = 1.2; // By
          else if (comp == 5) base = 0.9; // Bz
        }
        em[comp * nc + k] = base + 0.05 * rand_sym(&st);
      }
    }
  }

  struct gkyl_array *avg_ho = gkyl_array_new(GKYL_INT, 1, local_ext.volume);
  struct gkyl_array *bvar_ho = gkyl_array_new(GKYL_DOUBLE, ncomp_bvar, local_ext.volume);
  struct gkyl_array *bsurf_ho = gkyl_array_new(GKYL_DOUBLE, ncomp_bsurf, local_ext.volume);
  struct gkyl_array *maxb_ho = gkyl_array_new(GKYL_DOUBLE, ncomp_maxb, local_ext.volume);
  struct gkyl_array *divb_ho = gkyl_array_new(GKYL_DOUBLE, ncomp_divb, local_ext.volume);
  memset(avg_ho->data, 0, avg_ho->size * avg_ho->esznc);
  gkyl_array_clear(bvar_ho, sentinel);
  gkyl_array_clear(bsurf_ho, sentinel);
  gkyl_array_clear(maxb_ho, sentinel);
  gkyl_array_clear(divb_ho, 0.0);

  struct gkyl_wv_eqn *maxwell_ho = gkyl_wv_maxwell_new(1.0, 0.0, 0.0, false);
  struct gkyl_wave_geom *geom_ho = gkyl_wave_geom_new(&grid, &local_ext, 0, 0, false);
  struct gkyl_dg_calc_em_vars *up_ho = gkyl_dg_calc_em_vars_new(
    &grid, &cbasis, adv_rng, maxwell_ho, geom_ho, 0.0, false, false);
  gkyl_dg_calc_em_vars_advance(up_ho, em_ho, avg_ho, bvar_ho, bsurf_ho);
  if (!use_subrange) {
    gkyl_dg_calc_em_vars_div_b(up_ho, &local, bsurf_ho, bvar_ho, maxb_ho, divb_ho);
  }

#ifdef GKYL_HAVE_CUDA
  struct gkyl_array *em_cu = gkyl_array_cu_dev_new(GKYL_DOUBLE, ncomp_em, local_ext.volume);
  struct gkyl_array *avg_cu = gkyl_array_cu_dev_new(GKYL_INT, 1, local_ext.volume);
  struct gkyl_array *bvar_cu = gkyl_array_cu_dev_new(GKYL_DOUBLE, ncomp_bvar, local_ext.volume);
  struct gkyl_array *bsurf_cu = gkyl_array_cu_dev_new(GKYL_DOUBLE, ncomp_bsurf, local_ext.volume);
  struct gkyl_array *maxb_cu = gkyl_array_cu_dev_new(GKYL_DOUBLE, ncomp_maxb, local_ext.volume);
  struct gkyl_array *divb_cu = gkyl_array_cu_dev_new(GKYL_DOUBLE, ncomp_divb, local_ext.volume);
  gkyl_array_copy(em_cu, em_ho);
  gkyl_array_copy(avg_cu, avg_ho);
  gkyl_array_clear(bvar_cu, sentinel);
  gkyl_array_clear(bsurf_cu, sentinel);
  gkyl_array_clear(maxb_cu, sentinel);
  gkyl_array_clear(divb_cu, 0.0);

  struct gkyl_wv_eqn *maxwell_cu = gkyl_wv_maxwell_new(1.0, 0.0, 0.0, true);
  struct gkyl_wave_geom *geom_cu = gkyl_wave_geom_new(&grid, &local_ext, 0, 0, true);
  struct gkyl_dg_calc_em_vars *up_cu = gkyl_dg_calc_em_vars_new(
    &grid, &cbasis, adv_rng, maxwell_cu, geom_cu, 0.0, false, true);

  // Positive fast-path activation gate.
  TEST_CHECK(up_cu->use_fast_cu == true);
  TEST_MSG("em_vars %dx p%d tensor=%d sub=%d did not activate fast path", cdim, poly_order,
    (int)tensor_basis, (int)use_subrange);

  gkyl_dg_calc_em_vars_advance(up_cu, em_cu, avg_cu, bvar_cu, bsurf_cu);
  if (!use_subrange) {
    gkyl_dg_calc_em_vars_div_b(up_cu, &local, bsurf_cu, bvar_cu, maxb_cu, divb_cu);
  }

  struct gkyl_array *avg_tst = gkyl_array_new(GKYL_INT, 1, local_ext.volume);
  struct gkyl_array *bvar_tst = gkyl_array_new(GKYL_DOUBLE, ncomp_bvar, local_ext.volume);
  struct gkyl_array *bsurf_tst = gkyl_array_new(GKYL_DOUBLE, ncomp_bsurf, local_ext.volume);
  struct gkyl_array *maxb_tst = gkyl_array_new(GKYL_DOUBLE, ncomp_maxb, local_ext.volume);
  struct gkyl_array *divb_tst = gkyl_array_new(GKYL_DOUBLE, ncomp_divb, local_ext.volume);
  gkyl_array_copy(avg_tst, avg_cu);
  gkyl_array_copy(bvar_tst, bvar_cu);
  gkyl_array_copy(bsurf_tst, bsurf_cu);
  gkyl_array_copy(maxb_tst, maxb_cu);
  gkyl_array_copy(divb_tst, divb_cu);

  TEST_CHECK(int_arrays_equal(avg_ho, avg_tst, adv_rng, 1));
  double err_bvar = rel_l2(bvar_ho, bvar_tst, adv_rng, ncomp_bvar);
  double err_bsurf = rel_l2(bsurf_ho, bsurf_tst, adv_rng, ncomp_bsurf);
  TEST_CHECK(err_bvar < 1e-12);
  TEST_MSG("em_vars %dx p%d tensor=%d sub=%d bvar rel_l2=%.3e", cdim, poly_order,
    (int)tensor_basis, (int)use_subrange, err_bvar);
  TEST_CHECK(err_bsurf < 1e-12);
  TEST_MSG("em_vars %dx p%d tensor=%d sub=%d bsurf rel_l2=%.3e", cdim, poly_order,
    (int)tensor_basis, (int)use_subrange, err_bsurf);
  if (use_subrange) {
    TEST_CHECK(ghosts_untouched(bvar_tst, &local_ext, &local, ncomp_bvar, sentinel));
    TEST_CHECK(ghosts_untouched(bsurf_tst, &local_ext, &local, ncomp_bsurf, sentinel));
  } else {
    double err_maxb = rel_l2(maxb_ho, maxb_tst, &local, ncomp_maxb);
    double err_divb = rel_l2(divb_ho, divb_tst, &local, ncomp_divb);
    TEST_CHECK(err_maxb < 1e-12);
    TEST_MSG("em_vars %dx p%d tensor=%d maxb rel_l2=%.3e", cdim, poly_order, (int)tensor_basis, err_maxb);
    TEST_CHECK(err_divb < 1e-12);
    TEST_MSG("em_vars %dx p%d tensor=%d divb rel_l2=%.3e", cdim, poly_order, (int)tensor_basis, err_divb);
    TEST_CHECK(ghosts_untouched(maxb_tst, &local_ext, &local, ncomp_maxb, sentinel));
  }

  // Empty range must be a no-op for div_b on GPU.
  gkyl_array_clear(maxb_cu, sentinel);
  gkyl_array_clear(divb_cu, sentinel);
  gkyl_dg_calc_em_vars_div_b(up_cu, &empty, bsurf_cu, bvar_cu, maxb_cu, divb_cu);
  gkyl_array_copy(maxb_tst, maxb_cu);
  gkyl_array_copy(divb_tst, divb_cu);
  TEST_CHECK(array_all_value(maxb_tst, &local_ext, ncomp_maxb, sentinel));
  TEST_CHECK(array_all_value(divb_tst, &local_ext, ncomp_divb, sentinel));

  gkyl_array_release(divb_tst);
  gkyl_array_release(maxb_tst);
  gkyl_array_release(bsurf_tst);
  gkyl_array_release(bvar_tst);
  gkyl_array_release(avg_tst);
  gkyl_dg_calc_em_vars_release(up_cu);
  gkyl_wave_geom_release(geom_cu);
  gkyl_wv_eqn_release(maxwell_cu);
  gkyl_array_release(divb_cu);
  gkyl_array_release(maxb_cu);
  gkyl_array_release(bsurf_cu);
  gkyl_array_release(bvar_cu);
  gkyl_array_release(avg_cu);
  gkyl_array_release(em_cu);
#endif

  gkyl_dg_calc_em_vars_release(up_ho);
  gkyl_wave_geom_release(geom_ho);
  gkyl_wv_eqn_release(maxwell_ho);
  gkyl_array_release(divb_ho);
  gkyl_array_release(maxb_ho);
  gkyl_array_release(bsurf_ho);
  gkyl_array_release(bvar_ho);
  gkyl_array_release(avg_ho);
  gkyl_array_release(em_ho);
}

static void
test_cross_bgk_wave4(void)
{
  cross_bgk_case(1, 1, 1, false);
  cross_bgk_case(1, 2, 1, false);
  cross_bgk_case(1, 3, 1, false);
  cross_bgk_case(1, 3, 2, false);
  cross_bgk_case(2, 2, 1, false);
  cross_bgk_case(2, 3, 2, false);
  cross_bgk_case(3, 3, 1, false);
  cross_bgk_case(1, 3, 2, true);
}

static void
em_vars_case(int cdim, int poly_order, bool tensor_basis)
{
  em_vars_case_range(cdim, poly_order, tensor_basis, false);
}

static void
test_em_vars_wave4(void)
{
  em_vars_case(1, 1, false);
  em_vars_case(1, 2, false);
  em_vars_case(2, 1, false);
  em_vars_case(2, 1, true);
  em_vars_case(2, 2, true);
  em_vars_case(3, 1, false);
  em_vars_case(3, 1, true);
  // Parent-backed sub-range check (mem_range = &local inside local_ext):
  // verifies compact temp_var indexing never overruns mem_range->volume.
  em_vars_case_range(1, 1, false, true);
  em_vars_case_range(3, 1, false, true);
}

TEST_LIST = {
  {"cross_bgk_wave4", test_cross_bgk_wave4},
  {"em_vars_wave4", test_em_vars_wave4},
  {NULL, NULL}
};
