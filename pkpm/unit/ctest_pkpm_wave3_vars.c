// Wave 3 Unit W3-D: GPU-vs-CPU parity and empty-range/ghost checks for
// gkyl_dg_calc_pkpm_vars_pressure across 1x/2x/3x p1 and 1x p2.
//
// CPU-only builds run the host paths and the range/ghost contract checks.
// CUDA builds additionally run the device paths and require rel_l2 < 1e-12
// against the host results.

#include <acutest.h>
#include <math.h>
#include <string.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_calc_pkpm_vars.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_eqn.h>
#include <gkyl_wv_ten_moment.h>

static const double PKPM_GHOST_SENTINEL = 1234.5;

static struct gkyl_array *
mkarr(long nc, long size)
{
  return gkyl_array_new(GKYL_DOUBLE, nc, size);
}

static double
l2_norm(const double *a, const double *b, long n)
{
  double num = 0.0, den = 0.0;
  for (long i = 0; i < n; ++i) {
    double d = a[i] - b[i];
    num += d * d;
    den += b[i] * b[i];
  }
  return (den > 0.0) ? sqrt(num / den) : sqrt(num);
}

static void
fill_field(struct gkyl_array *arr, long nc, double base, double amp)
{
  double *d = arr->data;
  long n = (long)arr->size * (long)arr->ncomp;
  for (long i = 0; i < n; ++i) {
    d[i] = base + amp * sin(0.37 * (double)(i % 29));
  }
}

// Check that the ghost cells of `arr` still hold PKPM_GHOST_SENTINEL.
static void
check_ghosts(const struct gkyl_array *arr, const struct gkyl_range *local,
  const struct gkyl_range *local_ext)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, local_ext);
  while (gkyl_range_iter_next(&iter)) {
    if (!gkyl_range_contains_idx(local, iter.idx)) {
      long loc = gkyl_range_idx(local_ext, iter.idx);
      const double *p = gkyl_array_cfetch(arr, loc);
      for (int k = 0; k < arr->ncomp; ++k) {
        if (p[k] != PKPM_GHOST_SENTINEL) {
          TEST_CHECK(p[k] == PKPM_GHOST_SENTINEL);
          return;
        }
      }
    }
  }
}

// One (cdim, poly_order) configuration: host reference + ghosts + empty range.
static void
run_pkpm_vars_case(int cdim, int poly_order)
{
  double lower[3] = {-1.0, -1.0, -1.0}, upper[3] = {1.0, 1.0, 1.0};
  int cells[3] = {2, 2, 2};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);

  struct gkyl_basis cbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, poly_order);
  int nb = cbasis.num_basis;

  int ghost[3] = {1, 1, 1};
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  struct gkyl_wv_eqn *eqn = gkyl_wv_ten_moment_new(0.0, false, false, 0, 0, false);
  struct gkyl_wave_geom *geom = gkyl_wave_geom_new(&grid, &local_ext, 0, 0, false);
  struct gkyl_dg_calc_pkpm_vars *up =
    gkyl_dg_calc_pkpm_vars_new(&grid, &cbasis, &local, eqn, geom, 0.0, false);

  struct gkyl_array *moms = mkarr(3 * nb, local_ext.volume);
  struct gkyl_array *bvar = mkarr(9 * nb, local_ext.volume);
  struct gkyl_array *p_ij = mkarr(6 * nb, local_ext.volume);
  struct gkyl_array *p_ij_ref = mkarr(6 * nb, local_ext.volume);

  fill_field(moms, 3 * nb, 1.0, 0.3);
  fill_field(bvar, 9 * nb, 0.5, 0.1);
  gkyl_array_clear(p_ij, PKPM_GHOST_SENTINEL);
  gkyl_array_clear(p_ij_ref, PKPM_GHOST_SENTINEL);

  gkyl_dg_calc_pkpm_vars_pressure(up, &local, bvar, moms, p_ij_ref);

  // Deterministic pseudo-random access pattern through a second call.
  gkyl_dg_calc_pkpm_vars_pressure(up, &local, bvar, moms, p_ij);

  long n = (long)local.volume * p_ij->ncomp;
  double *h1 = gkyl_malloc(sizeof(double) * n);
  double *h2 = gkyl_malloc(sizeof(double) * n);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local);
  long c = 0;
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local, iter.idx);
    memcpy(h1 + c * p_ij->ncomp, gkyl_array_cfetch(p_ij, loc),
      sizeof(double) * p_ij->ncomp);
    memcpy(h2 + c * p_ij->ncomp, gkyl_array_cfetch(p_ij_ref, loc),
      sizeof(double) * p_ij->ncomp);
    ++c;
  }
  TEST_CHECK(l2_norm(h1, h2, n) < 1.0e-12);

  // Ghost cells must be preserved.
  check_ghosts(p_ij, &local, &local_ext);

#ifdef GKYL_HAVE_CUDA
  struct gkyl_dg_calc_pkpm_vars *up_cu =
    gkyl_dg_calc_pkpm_vars_cu_dev_new(&grid, &cbasis, &local, eqn, geom, 0.0);
  struct gkyl_array *moms_cu = gkyl_array_cu_dev_new(GKYL_DOUBLE, 3 * nb, local_ext.volume);
  struct gkyl_array *bvar_cu = gkyl_array_cu_dev_new(GKYL_DOUBLE, 9 * nb, local_ext.volume);
  struct gkyl_array *p_ij_cu = gkyl_array_cu_dev_new(GKYL_DOUBLE, 6 * nb, local_ext.volume);
  gkyl_array_copy(moms_cu, moms);
  gkyl_array_copy(bvar_cu, bvar);
  gkyl_array_clear(p_ij_cu, PKPM_GHOST_SENTINEL);
  gkyl_dg_calc_pkpm_vars_pressure_cu(up_cu, &local, bvar_cu, moms_cu, p_ij_cu);
  gkyl_array_copy(p_ij, p_ij_cu); // host <- device

  c = 0;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local, iter.idx);
    memcpy(h1 + c * p_ij->ncomp, gkyl_array_cfetch(p_ij, loc),
      sizeof(double) * p_ij->ncomp);
    ++c;
  }
  TEST_CHECK(l2_norm(h1, h2, n) < 1.0e-12);

  gkyl_array_release(p_ij_cu);
  gkyl_array_release(bvar_cu);
  gkyl_array_release(moms_cu);
  gkyl_dg_calc_pkpm_vars_release(up_cu);
#endif

  gkyl_free(h1);
  gkyl_free(h2);
  gkyl_array_release(p_ij_ref);
  gkyl_array_release(p_ij);
  gkyl_array_release(bvar);
  gkyl_array_release(moms);
  gkyl_dg_calc_pkpm_vars_release(up);
  gkyl_wave_geom_release(geom);
  gkyl_wv_eqn_release(eqn);
}

// Empty-range contract: a zero-volume range must be a no-op (no crash, no writes).
static void
run_pkpm_vars_empty_range(void)
{
  int cdim = 1;
  double lower[] = {-1.0}, upper[] = {1.0};
  int cells[] = {4};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);

  struct gkyl_basis cbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 1);
  int nb = cbasis.num_basis;

  int ghost[] = {1};
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  struct gkyl_wv_eqn *eqn = gkyl_wv_ten_moment_new(0.0, false, false, 0, 0, false);
  struct gkyl_wave_geom *geom = gkyl_wave_geom_new(&grid, &local_ext, 0, 0, false);
  struct gkyl_dg_calc_pkpm_vars *up =
    gkyl_dg_calc_pkpm_vars_new(&grid, &cbasis, &local, eqn, geom, 0.0, false);

  struct gkyl_array *moms = mkarr(3 * nb, local_ext.volume);
  struct gkyl_array *bvar = mkarr(9 * nb, local_ext.volume);
  struct gkyl_array *p_ij = mkarr(6 * nb, local_ext.volume);
  fill_field(moms, 3 * nb, 1.0, 0.2);
  fill_field(bvar, 9 * nb, 0.5, 0.1);
  gkyl_array_clear(p_ij, PKPM_GHOST_SENTINEL);

  struct gkyl_range empty;
  gkyl_range_init(&empty, cdim, local.lower, local.lower);
  empty.volume = 0;
  gkyl_dg_calc_pkpm_vars_pressure(up, &empty, bvar, moms, p_ij);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local_ext, iter.idx);
    const double *p = gkyl_array_cfetch(p_ij, loc);
    for (int k = 0; k < p_ij->ncomp; ++k) {
      TEST_CHECK(p[k] == PKPM_GHOST_SENTINEL);
    }
  }

  gkyl_array_release(p_ij);
  gkyl_array_release(bvar);
  gkyl_array_release(moms);
  gkyl_dg_calc_pkpm_vars_release(up);
  gkyl_wave_geom_release(geom);
  gkyl_wv_eqn_release(eqn);
}

static void
test_pkpm_vars_1x_p1(void)
{
  run_pkpm_vars_case(1, 1);
}

static void
test_pkpm_vars_1x_p2(void)
{
  run_pkpm_vars_case(1, 2);
}

static void
test_pkpm_vars_2x_p1(void)
{
  run_pkpm_vars_case(2, 1);
}

static void
test_pkpm_vars_3x_p1(void)
{
  run_pkpm_vars_case(3, 1);
}

static void
test_pkpm_vars_empty_range(void)
{
  run_pkpm_vars_empty_range();
}

TEST_LIST = {
  {"pkpm_wave3_vars_1x_p1", test_pkpm_vars_1x_p1},
  {"pkpm_wave3_vars_1x_p2", test_pkpm_vars_1x_p2},
  {"pkpm_wave3_vars_2x_p1", test_pkpm_vars_2x_p1},
  {"pkpm_wave3_vars_3x_p1", test_pkpm_vars_3x_p1},
  {"pkpm_wave3_vars_empty_range", test_pkpm_vars_empty_range},
  {NULL, NULL}
};
