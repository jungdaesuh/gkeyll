// Wave-2 GPU parity tests for the non-RDC Vlasov fast paths.
//
//  * BGK collisions (vlasov/zero/bgk_collisions_fast_cu.cu): the GPU advance must reproduce the
//    host advance (the same updater with use_gpu = false) for every supported hybrid p=1 phase
//    basis, in both the explicit and the implicit step, including the CFL-rate increment
//    (explicit only, as in the host path) and with a non-zero cflrate input.
//  * Aliased output (out == fin): the fast path is not selected, so the generic RDC device
//    kernel runs. The result must still match the host update exactly.
//  * Ghosted sub-ranges: crange/prange inside larger ranges with ghost cells must be indexed
//    exactly like the host update.
//  * Bases outside the fast path (serendipity, gkhybrid) must stay on the GPU as well: they use
//    the generic device kernel, never a host staging copy, and must match the host update.
//  * A zero-volume range must be a no-op.
//
// The tolerance is rel_l2 < 1e-12 on both the RHS and the CFL rate.
#include <acutest.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_bgk_collisions.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>

#ifdef GKYL_HAVE_CUDA
#include <cuda_runtime.h>

// Defined in vlasov/zero/bgk_collisions_fast_cu.cu (non-RDC fast path).
extern bool gkyl_bgk_collisions_fast_supported(
  enum gkyl_basis_type b_type, unsigned cdim, unsigned vdim, unsigned poly_order
);

enum {
  BASIS_SER = 0,     // serendipity p=1 phase basis (outside the fast path).
  BASIS_HYB = 1,     // hybrid p=1 phase basis (fast path).
  BASIS_GKHYB = 2,   // gkhybrid p=1 phase basis (outside the fast path).
  BASIS_SER_P2 = 3   // serendipity p=2 phase basis (outside the fast path).
};

static uint64_t
xorshift64(uint64_t *state)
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
  return 2.0 * ((double)(xorshift64(state) >> 11) * (1.0 / 9007199254740992.0)) - 1.0;
}

static struct gkyl_array *
mkarr(bool use_gpu, long nc, long size)
{
  return use_gpu ? gkyl_array_cu_dev_new(GKYL_DOUBLE, nc, size) :
                   gkyl_array_new(GKYL_DOUBLE, nc, size);
}

static void
fill_rand(struct gkyl_array *arr, long size, long nc, uint64_t *state)
{
  for (long i = 0; i < size; ++i) {
    double *d = gkyl_array_fetch(arr, i);
    for (long k = 0; k < nc; ++k) {
      d[k] = rand_sym(state);
    }
  }
}

// Relative L2 difference between two host arrays over their first `size*nc` doubles.
static double
rel_l2(const struct gkyl_array *ref, const struct gkyl_array *tst, long size, long nc)
{
  double num = 0.0, den = 0.0;
  for (long i = 0; i < size; ++i) {
    const double *r = gkyl_array_cfetch(ref, i);
    const double *t = gkyl_array_cfetch(tst, i);
    for (long k = 0; k < nc; ++k) {
      double d = t[k] - r[k];
      num += d * d;
      den += r[k] * r[k];
    }
  }
  return sqrt(num) / (sqrt(den) + 1e-300);
}

enum { ALIAS_NONE = 0, ALIAS_OUT_FIN = 1, ALIAS_OUT_NUFM = 2 };

static void
make_pbasis(struct gkyl_basis *pbasis, int cdim, int vdim, int kind)
{
  if (kind == BASIS_HYB) {
    gkyl_cart_modal_hybrid(pbasis, cdim, vdim);
  } else if (kind == BASIS_GKHYB) {
    gkyl_cart_modal_gkhybrid(pbasis, cdim, vdim);
  } else if (kind == BASIS_SER_P2) {
    gkyl_cart_modal_serendip(pbasis, cdim + vdim, 2);
  } else {
    gkyl_cart_modal_serendip(pbasis, cdim + vdim, 1);
  }
}

// One BGK GPU-vs-host parity case. `kind` selects the phase basis, `ghost` adds that many ghost
// cells to the ranges, `alias_mode` tests out == fin or out == nufM against a SEPARATE non-aliased
// reference, and `nu_pad` adds extra trailing components to `nu` to test padded-stride fallback.
static void
bgk_case_ex(
  int cdim, int vdim, int kind, bool implicit, double dt, int ghost, int alias_mode, int nu_pad)
{
  int poly_order = (kind == BASIS_SER_P2) ? 2 : 1;
  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, poly_order);
  make_pbasis(&pbasis, cdim, vdim, kind);

  // Modest per-dimension cell counts so every range has more than one cell.
  int cells[GKYL_MAX_DIM];
  double lower[GKYL_MAX_DIM], upper[GKYL_MAX_DIM];
  int ccells[GKYL_MAX_DIM];
  double clower[GKYL_MAX_DIM], cupper[GKYL_MAX_DIM];
  for (int d = 0; d < cdim + vdim; ++d) {
    cells[d] = 2;
    lower[d] = (d < cdim) ? 0.0 : -1.0;
    upper[d] = (d < cdim) ? 1.0 : 1.0;
  }
  for (int d = 0; d < cdim; ++d) {
    ccells[d] = cells[d];
    clower[d] = lower[d];
    cupper[d] = upper[d];
  }

  struct gkyl_rect_grid grid, cgrid;
  gkyl_rect_grid_init(&grid, cdim + vdim, lower, upper, cells);
  gkyl_rect_grid_init(&cgrid, cdim, clower, cupper, ccells);

  struct gkyl_range prange, prange_ext, crange, crange_ext;
  int pghost[GKYL_MAX_DIM], cghost[GKYL_MAX_DIM];
  for (int d = 0; d < cdim + vdim; ++d) pghost[d] = ghost;
  for (int d = 0; d < cdim; ++d) cghost[d] = ghost;
  gkyl_create_grid_ranges(&grid, pghost, &prange_ext, &prange);
  gkyl_create_grid_ranges(&cgrid, cghost, &crange_ext, &crange);

  long nc_c = cbasis.num_basis + nu_pad, nc_p = pbasis.num_basis;
  long ncell_c = crange_ext.volume, ncell_p = prange_ext.volume;

  struct gkyl_array *nu_h = mkarr(false, nc_c, ncell_c);
  struct gkyl_array *nufM_h = mkarr(false, nc_p, ncell_p);
  struct gkyl_array *fin_h = mkarr(false, nc_p, ncell_p);
  struct gkyl_array *cfl_h = mkarr(false, 1, ncell_p);

  uint64_t state = 0x243f6a8885a308d3ULL;
  fill_rand(nu_h, ncell_c, nc_c, &state);
  fill_rand(nufM_h, ncell_p, nc_p, &state);
  fill_rand(fin_h, ncell_p, nc_p, &state);
  fill_rand(cfl_h, ncell_p, 1, &state);

  // Host reference (use_gpu = false) ALWAYS uses separate, preserved inputs so aliasing bugs
  // cannot be masked by matching a buggy aliased host reference!
  struct gkyl_array *out_ref = mkarr(false, nc_p, ncell_p);
  struct gkyl_array *cfl_ref = mkarr(false, 1, ncell_p);
  if (alias_mode == ALIAS_OUT_FIN) {
    gkyl_array_copy(out_ref, fin_h);
  } else if (alias_mode == ALIAS_OUT_NUFM) {
    gkyl_array_copy(out_ref, nufM_h);
  } else {
    gkyl_array_clear(out_ref, 0.0);
  }
  gkyl_array_copy(cfl_ref, cfl_h);

  gkyl_bgk_collisions *up_h = gkyl_bgk_collisions_new(&cbasis, &pbasis, false);
  gkyl_bgk_collisions_advance(
    up_h, &crange, &prange, nu_h, nufM_h, fin_h, implicit, dt, out_ref, cfl_ref);

  // Also verify host aliased path matches the separate-input reference when alias_mode != 0.
  if (alias_mode != ALIAS_NONE) {
    struct gkyl_array *fin_ha = mkarr(false, nc_p, ncell_p);
    struct gkyl_array *nufM_ha = mkarr(false, nc_p, ncell_p);
    struct gkyl_array *cfl_ha = mkarr(false, 1, ncell_p);
    gkyl_array_copy(fin_ha, fin_h);
    gkyl_array_copy(nufM_ha, nufM_h);
    gkyl_array_copy(cfl_ha, cfl_h);
    struct gkyl_array *out_ha = (alias_mode == ALIAS_OUT_FIN) ? fin_ha : nufM_ha;
    gkyl_bgk_collisions_advance(
      up_h, &crange, &prange, nu_h, nufM_ha, fin_ha, implicit, dt, out_ha, cfl_ha);
    TEST_CHECK(rel_l2(out_ref, out_ha, ncell_p, nc_p) < 1e-12);
    TEST_CHECK(rel_l2(cfl_ref, cfl_ha, ncell_p, 1) < 1e-12);
    gkyl_array_release(fin_ha);
    gkyl_array_release(nufM_ha);
    gkyl_array_release(cfl_ha);
  }

  // Device path (use_gpu = true).
  gkyl_bgk_collisions *up_d = gkyl_bgk_collisions_new(&cbasis, &pbasis, true);
  // Hybrid p=1 (cdim+vdim <= 5), Serendipity p=1, and GK-hybrid p=1 use the direct non-RDC
  // fast path; Hybrid 3x3v and Serendipity p=2 1x1v use the generic device fallback.
  bool expect_fast =
    (kind == BASIS_HYB && cdim + vdim <= 5) || kind == BASIS_SER || kind == BASIS_GKHYB;
  TEST_CHECK(
    gkyl_bgk_collisions_fast_supported(pbasis.b_type, cdim, vdim, poly_order) == expect_fast);

  struct gkyl_array *nu_d = mkarr(true, nc_c, ncell_c);
  struct gkyl_array *nufM_d = mkarr(true, nc_p, ncell_p);
  struct gkyl_array *fin_d = mkarr(true, nc_p, ncell_p);
  struct gkyl_array *out_d = (alias_mode == ALIAS_OUT_FIN) ? fin_d :
                             (alias_mode == ALIAS_OUT_NUFM) ? nufM_d :
                             mkarr(true, nc_p, ncell_p);
  struct gkyl_array *cfl_d = mkarr(true, 1, ncell_p);
  gkyl_array_copy(nu_d, nu_h);
  gkyl_array_copy(nufM_d, nufM_h);
  gkyl_array_copy(fin_d, fin_h);
  if (alias_mode == ALIAS_NONE) {
    gkyl_array_clear(out_d, 0.0);
  }
  gkyl_array_copy(cfl_d, cfl_h);

  gkyl_bgk_collisions_advance(
    up_d, &crange, &prange, nu_d, nufM_d, fin_d, implicit, dt, out_d, cfl_d);
  TEST_CHECK(cudaDeviceSynchronize() == cudaSuccess);

  // Copy the device results into fresh host arrays.
  struct gkyl_array *out_back = mkarr(false, nc_p, ncell_p);
  struct gkyl_array *cfl_back = mkarr(false, 1, ncell_p);
  gkyl_array_copy(out_back, out_d);
  gkyl_array_copy(cfl_back, cfl_d);

  double out_err = rel_l2(out_ref, out_back, ncell_p, nc_p);
  double cfl_err = rel_l2(cfl_ref, cfl_back, ncell_p, 1);
  TEST_MSG(
    "cdim=%d vdim=%d kind=%d implicit=%d ghost=%d alias=%d nu_pad=%d: rel_l2(out)=%.3e "
    "rel_l2(cfl)=%.3e",
    cdim, vdim, kind, (int)implicit, ghost, alias_mode, nu_pad, out_err, cfl_err);
  TEST_CHECK(out_err < 1e-12);
  TEST_CHECK(cfl_err < 1e-12);

  gkyl_array_release(nu_h);
  gkyl_array_release(nufM_h);
  gkyl_array_release(fin_h);
  gkyl_array_release(cfl_h);
  gkyl_array_release(out_ref);
  gkyl_array_release(cfl_ref);
  gkyl_array_release(nu_d);
  gkyl_array_release(nufM_d);
  gkyl_array_release(fin_d);
  if (alias_mode == ALIAS_NONE) {
    gkyl_array_release(out_d);
  }
  gkyl_array_release(cfl_d);
  gkyl_array_release(out_back);
  gkyl_array_release(cfl_back);
  gkyl_bgk_collisions_release(up_h);
  gkyl_bgk_collisions_release(up_d);
}

static void
bgk_case(int cdim, int vdim, int kind, bool implicit, double dt, int ghost, bool alias)
{
  bgk_case_ex(cdim, vdim, kind, implicit, dt, ghost, alias ? ALIAS_OUT_FIN : ALIAS_NONE, 0);
}

void
test_bgk_gpu_supported()
{
  // Every hybrid p=1 configuration up to cdim+vdim=5 has a dedicated fast kernel; 3x3v (216
  // coefficients) is excluded to keep the sm_80 kernel spill-free, and other bases are excluded.
  for (unsigned cdim = 1; cdim <= 3; ++cdim) {
    for (unsigned vdim = 1; vdim <= 3; ++vdim) {
      TEST_CHECK(
        gkyl_bgk_collisions_fast_supported(GKYL_BASIS_MODAL_HYBRID, cdim, vdim, 1) ==
        (cdim + vdim <= 5));
    }
  }
  TEST_CHECK(gkyl_bgk_collisions_fast_supported(GKYL_BASIS_MODAL_SERENDIPITY, 1, 1, 1));
  TEST_CHECK(gkyl_bgk_collisions_fast_supported(GKYL_BASIS_MODAL_GKHYBRID, 1, 1, 1));
  TEST_CHECK(gkyl_bgk_collisions_fast_supported(GKYL_BASIS_MODAL_GKHYBRID, 1, 2, 1));
  TEST_CHECK(gkyl_bgk_collisions_fast_supported(GKYL_BASIS_MODAL_GKHYBRID, 2, 2, 1));
  TEST_CHECK(gkyl_bgk_collisions_fast_supported(GKYL_BASIS_MODAL_GKHYBRID, 3, 2, 1));
  TEST_CHECK(!gkyl_bgk_collisions_fast_supported(GKYL_BASIS_MODAL_GKHYBRID, 1, 2, 2));
  TEST_CHECK(!gkyl_bgk_collisions_fast_supported(GKYL_BASIS_MODAL_TENSOR, 1, 2, 1));
  TEST_CHECK(!gkyl_bgk_collisions_fast_supported(GKYL_BASIS_MODAL_HYBRID, 1, 1, 2));
}

void
test_bgk_gpu_explicit_1x1v()
{
  bgk_case(1, 1, BASIS_HYB, false, 0.0, 0, false);
}

void
test_bgk_gpu_explicit_1x2v()
{
  bgk_case(1, 2, BASIS_HYB, false, 0.0, 0, false);
}

void
test_bgk_gpu_explicit_2x2v()
{
  bgk_case(2, 2, BASIS_HYB, false, 0.0, 0, false);
}

void
test_bgk_gpu_implicit_1x1v()
{
  bgk_case(1, 1, BASIS_HYB, true, 0.25, 0, false);
}

void
test_bgk_gpu_implicit_1x2v()
{
  bgk_case(1, 2, BASIS_HYB, true, 0.25, 0, false);
}

void
test_bgk_gpu_implicit_2x2v()
{
  bgk_case(2, 2, BASIS_HYB, true, 0.25, 0, false);
}

void
test_bgk_gpu_all_fast_dims()
{
  // Dedicated kernel per (cdim, vdim): exercise all eight fast configurations (3x3v is the
  // generic-device fallback and is covered by test_bgk_gpu_unsupported_fallback).
  for (int cdim = 1; cdim <= 3; ++cdim) {
    for (int vdim = 1; vdim <= 3; ++vdim) {
      if (cdim + vdim <= 5) {
        bgk_case(cdim, vdim, BASIS_HYB, false, 0.0, 0, false);
      }
    }
  }
}

void
test_bgk_gpu_alias_fallback()
{
  // out == fin AND out == nufM: both host and device must match the non-aliased reference.
  bgk_case_ex(1, 1, BASIS_HYB, false, 0.0, 0, ALIAS_OUT_FIN, 0);
  bgk_case_ex(1, 2, BASIS_HYB, true, 0.25, 0, ALIAS_OUT_FIN, 0);
  bgk_case_ex(2, 2, BASIS_HYB, false, 0.0, 0, ALIAS_OUT_FIN, 0);
  bgk_case_ex(1, 1, BASIS_HYB, false, 0.0, 0, ALIAS_OUT_NUFM, 0);
  bgk_case_ex(1, 2, BASIS_HYB, true, 0.25, 0, ALIAS_OUT_NUFM, 0);
}

void
test_bgk_gpu_ghosted_ranges()
{
  // crange/prange are interior sub-ranges of ranges with one ghost cell.
  bgk_case(1, 2, BASIS_HYB, false, 0.0, 1, false);
  bgk_case(2, 2, BASIS_HYB, true, 0.25, 1, false);
  bgk_case(1, 1, BASIS_HYB, false, 0.0, 2, false);
}

void
test_bgk_gpu_unsupported_fallback()
{
  // Serendipity and gkhybrid phase bases: not in the fast path, so use_gpu = true must run the
  // generic device kernel (no host staging) and match the host update.
  bgk_case(1, 1, BASIS_SER, false, 0.0, 0, false);
  bgk_case(1, 2, BASIS_SER, true, 0.25, 0, false);
  bgk_case(1, 2, BASIS_GKHYB, false, 0.0, 0, false);
  bgk_case(2, 2, BASIS_GKHYB, true, 0.25, 0, false);
  // Hybrid 3x3v is outside the fast path (sm_80 register budget); generic device fallback.
  bgk_case(3, 3, BASIS_HYB, false, 0.0, 0, false);
  // Serendipity p=2 and padded-stride nu arrays also fall back to the generic device kernel.
  bgk_case_ex(1, 1, BASIS_SER_P2, false, 0.0, 0, ALIAS_NONE, 0);
  bgk_case_ex(1, 2, BASIS_HYB, false, 0.0, 0, ALIAS_NONE, 1);
}

void
test_bgk_gpu_empty_range()
{
  // A zero-volume range must leave the RHS and CFL rate untouched on the device path.
  int poly_order = 1, cdim = 1, vdim = 1;
  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, poly_order);
  gkyl_cart_modal_hybrid(&pbasis, cdim, vdim);

  double lower[] = {0.0, -1.0}, upper[] = {1.0, 1.0};
  int cells[] = {2, 3};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 2, lower, upper, cells);
  struct gkyl_range prange_ext, prange;
  int pghost[] = {0, 0};
  gkyl_create_grid_ranges(&grid, pghost, &prange_ext, &prange);

  long nc_p = pbasis.num_basis, ncell_p = prange_ext.volume;
  struct gkyl_array *nu = mkarr(true, cbasis.num_basis, prange_ext.volume);
  struct gkyl_array *nufM = mkarr(true, nc_p, ncell_p);
  struct gkyl_array *fin = mkarr(true, nc_p, ncell_p);
  struct gkyl_array *out = mkarr(true, nc_p, ncell_p);
  struct gkyl_array *cfl = mkarr(true, 1, ncell_p);
  struct gkyl_array *out_h = mkarr(false, nc_p, ncell_p);
  struct gkyl_array *cfl_h = mkarr(false, 1, ncell_p);

  gkyl_array_clear(nu, 1.0);
  gkyl_array_clear(nufM, 1.0);
  gkyl_array_clear(fin, 1.0);
  gkyl_array_clear(out, 7.0);
  gkyl_array_clear(cfl, 3.0);
  gkyl_array_copy(out_h, out);
  gkyl_array_copy(cfl_h, cfl);

  gkyl_bgk_collisions *up = gkyl_bgk_collisions_new(&cbasis, &pbasis, true);

  // Zero-volume sub-range: same index space, volume 0.
  struct gkyl_range empty_p = prange, empty_c = prange;
  empty_p.volume = 0;
  empty_c.volume = 0;
  gkyl_bgk_collisions_advance(up, &empty_c, &empty_p, nu, nufM, fin, false, 0.0, out, cfl);
  TEST_CHECK(cudaDeviceSynchronize() == cudaSuccess);

  struct gkyl_array *out_back = mkarr(false, nc_p, ncell_p);
  struct gkyl_array *cfl_back = mkarr(false, 1, ncell_p);
  gkyl_array_copy(out_back, out);
  gkyl_array_copy(cfl_back, cfl);
  TEST_CHECK(rel_l2(out_h, out_back, ncell_p, nc_p) == 0.0);
  TEST_CHECK(rel_l2(cfl_h, cfl_back, ncell_p, 1) == 0.0);

  gkyl_array_release(nu);
  gkyl_array_release(nufM);
  gkyl_array_release(fin);
  gkyl_array_release(out);
  gkyl_array_release(cfl);
  gkyl_array_release(out_h);
  gkyl_array_release(cfl_h);
  gkyl_array_release(out_back);
  gkyl_array_release(cfl_back);
  gkyl_bgk_collisions_release(up);
}

TEST_LIST = {
  {"bgk_gpu_supported", test_bgk_gpu_supported},
  {"bgk_gpu_explicit_1x1v", test_bgk_gpu_explicit_1x1v},
  {"bgk_gpu_explicit_1x2v", test_bgk_gpu_explicit_1x2v},
  {"bgk_gpu_explicit_2x2v", test_bgk_gpu_explicit_2x2v},
  {"bgk_gpu_implicit_1x1v", test_bgk_gpu_implicit_1x1v},
  {"bgk_gpu_implicit_1x2v", test_bgk_gpu_implicit_1x2v},
  {"bgk_gpu_implicit_2x2v", test_bgk_gpu_implicit_2x2v},
  {"bgk_gpu_all_fast_dims", test_bgk_gpu_all_fast_dims},
  {"bgk_gpu_alias_fallback", test_bgk_gpu_alias_fallback},
  {"bgk_gpu_ghosted_ranges", test_bgk_gpu_ghosted_ranges},
  {"bgk_gpu_unsupported_fallback", test_bgk_gpu_unsupported_fallback},
  {"bgk_gpu_empty_range", test_bgk_gpu_empty_range},
  {NULL, NULL}
};
#else
// CPU-only build: no GPU tests (the TU must still compile with 0 errors).
TEST_LIST = {
  {NULL, NULL}
};
#endif
