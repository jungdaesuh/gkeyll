// Wave 6-B PKPM limiter and I/O non-RDC (-rdc=false) fast-path unit test.
//
// Links directly against libg0pkpm (no weak symbols):
//   * CPU-only builds verify the empty-range sentinel no-op contract with zero
//     CUDA-only symbol references.
//   * CUDA builds verify positive/negative activation predicates
//     (gkyl_dg_calc_pkpm_vars_limiter_has_fast_cu,
//     gkyl_dg_calc_pkpm_vars_io_has_fast_cu, and up->use_fast_limiter_cu),
//     GPU-vs-CPU parity (rel_l2 < 1e-12) with physically valid states and
//     non-trivial characteristic slope limiting across 1x ser p1/p2, 1x tensor
//     p2, 2x ser p1, and 3x ser p1, and empty-range sentinel preservation on
//     both fast-path and fallback bases.

#include <acutest.h>
#include <math.h>
#include <string.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_calc_pkpm_vars.h>
#include <gkyl_dg_calc_pkpm_vars_priv.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_eqn.h>
#include <gkyl_wv_ten_moment.h>

static struct gkyl_array *
mkarr_host(long ncomp, long size)
{
  return gkyl_array_new(GKYL_DOUBLE, ncomp, size);
}

static void
make_conf_ranges(
  int cdim, struct gkyl_rect_grid *grid, struct gkyl_range *local, struct gkyl_range *local_ext
)
{
  double lo[3] = {-1.0, -1.0, -1.0};
  double up[3] = {1.0, 1.0, 1.0};
  int cells[3] = {6, 4, 3};
  int ghost[3] = {2, 2, 2};
  gkyl_rect_grid_init(grid, cdim, lo, up, cells);
  gkyl_create_grid_ranges(grid, ghost, local_ext, local);
}

static void
make_empty_range(struct gkyl_range *out, const struct gkyl_range *parent)
{
  int lo[GKYL_MAX_DIM], up[GKYL_MAX_DIM];
  for (int d = 0; d < parent->ndim; ++d) {
    lo[d] = parent->lower[d];
    up[d] = parent->upper[d];
  }
  up[0] = lo[0] - 1;
  gkyl_sub_range_init(out, parent, lo, up);
  out->nblocks = 0;
  out->nthreads = 0;
  TEST_CHECK(out->volume == 0);
}

static double
array_l2(const struct gkyl_array *a, const struct gkyl_range *rng)
{
  double norm = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, rng);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(rng, iter.idx);
    const double *pa = (const double *)gkyl_array_cfetch(a, loc);
    for (long k = 0; k < a->ncomp; ++k) {
      norm += pa[k] * pa[k];
    }
  }
  return sqrt(norm);
}

static double
rel_l2(const struct gkyl_array *a, const struct gkyl_array *b, const struct gkyl_range *rng)
{
  double err = 0.0, norm = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, rng);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(rng, iter.idx);
    const double *pa = (const double *)gkyl_array_cfetch(a, loc);
    const double *pb = (const double *)gkyl_array_cfetch(b, loc);
    for (long k = 0; k < a->ncomp; ++k) {
      double d = pa[k] - pb[k];
      err += d * d;
      norm += pb[k] * pb[k];
    }
  }
  return norm > 0.0 ? sqrt(err / norm) : sqrt(err);
}

static void
check_sentinel_all(const struct gkyl_array *a, const struct gkyl_range *rng, double sentinel)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, rng);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(rng, iter.idx);
    const double *p = (const double *)gkyl_array_cfetch(a, loc);
    for (long k = 0; k < a->ncomp; ++k) {
      TEST_CHECK(p[k] == sentinel);
    }
  }
}

// Initialize physically valid PKPM fields (strictly positive density and
// diagonally dominant positive-definite pressure tensor so ten-moment wave
// speeds remain real and finite) with deliberately steep momentum slopes so
// characteristic limiting actively modifies fluid slopes in every direction.
static void
fill_pkpm_physical(
  int cdim, int nb, const struct gkyl_range *ext_rng, struct gkyl_array *moms,
  struct gkyl_array *pij, struct gkyl_array *fluid, struct gkyl_array *prim,
  struct gkyl_array *accel
)
{
  double cell_scale = pow(2.0, 0.5 * (double)cdim);
  gkyl_array_clear(moms, 0.0);
  gkyl_array_clear(pij, 0.0);
  gkyl_array_clear(fluid, 0.0);
  gkyl_array_clear(prim, 0.0);
  gkyl_array_clear(accel, 0.0);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, ext_rng);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(ext_rng, iter.idx);
    double ph = 0.7 * (double)iter.idx[0];
    if (cdim > 1) ph += 1.1 * (double)iter.idx[1];
    if (cdim > 2) ph += 1.3 * (double)iter.idx[2];

    double rho0 = 1.6 + 0.25 * sin(ph);
    double ppar0 = 2.4 + 0.20 * cos(ph);
    double pperp0 = 1.9 + 0.15 * sin(0.5 * ph);

    double ux0 = 0.25 * cos(ph);
    double uy0 = -0.18 * sin(0.8 * ph);
    double uz0 = 0.12 * cos(1.2 * ph);

    double *m = (double *)gkyl_array_fetch(moms, loc);
    double *p = (double *)gkyl_array_fetch(pij, loc);
    double *fl = (double *)gkyl_array_fetch(fluid, loc);
    double *pr = (double *)gkyl_array_fetch(prim, loc);
    double *ac = (double *)gkyl_array_fetch(accel, loc);

    // Cell averages (scaled by 2^(cdim/2) for orthonormal DG basis psi_0).
    m[0 * nb] = rho0 * cell_scale;
    m[1 * nb] = ppar0 * cell_scale;
    m[2 * nb] = pperp0 * cell_scale;

    p[0 * nb] = (2.6 + 0.2 * cos(ph)) * cell_scale; // Pxx
    p[1 * nb] = (0.04 * sin(ph)) * cell_scale;      // Pxy
    p[2 * nb] = (-0.03 * cos(ph)) * cell_scale;     // Pxz
    p[3 * nb] = (2.3 + 0.15 * sin(ph)) * cell_scale; // Pyy
    p[4 * nb] = (0.02 * cos(0.7 * ph)) * cell_scale; // Pyz
    p[5 * nb] = (2.1 + 0.18 * cos(0.9 * ph)) * cell_scale; // Pzz

    fl[0 * nb] = (rho0 * ux0) * cell_scale;
    fl[1 * nb] = (rho0 * uy0) * cell_scale;
    fl[2 * nb] = (rho0 * uz0) * cell_scale;

    pr[0 * nb] = ux0 * cell_scale;
    pr[1 * nb] = uy0 * cell_scale;
    pr[2 * nb] = uz0 * cell_scale;
    pr[3 * nb] = (0.3 * sin(ph)) * cell_scale;
    pr[4 * nb] = (pperp0 / rho0) * cell_scale;
    pr[5 * nb] = (rho0 / pperp0) * cell_scale;

    ac[0 * nb] = (0.2 * cos(ph)) * cell_scale;
    ac[1 * nb] = (-0.15 * sin(ph)) * cell_scale;
    ac[2 * nb] = (0.1 * sin(1.1 * ph)) * cell_scale;
    ac[3 * nb] = (0.08 * cos(0.6 * ph)) * cell_scale;

    // Higher modes: modest smooth slopes in rho/p_ij/prim/accel, and steep
    // oscillatory slopes in fluid momentum so minmod limiting triggers.
    double sign = ((iter.idx[0] + (cdim > 1 ? iter.idx[1] : 0) + (cdim > 2 ? iter.idx[2] : 0)) & 1)
                    ? 1.0
                    : -1.0;
    for (int k = 1; k < nb; ++k) {
      double s = 0.03 / (double)(k + 1);
      m[0 * nb + k] = s * (0.4 + 0.1 * cos(ph + (double)k));
      m[1 * nb + k] = s * 0.5;
      m[2 * nb + k] = s * 0.4;

      p[0 * nb + k] = s * 0.6;
      p[1 * nb + k] = s * 0.05;
      p[2 * nb + k] = -s * 0.04;
      p[3 * nb + k] = s * 0.5;
      p[4 * nb + k] = s * 0.03;
      p[5 * nb + k] = s * 0.55;

      // Steep momentum slopes to force active characteristic limiting.
      fl[0 * nb + k] = sign * (1.2 + 0.2 * (double)k);
      fl[1 * nb + k] = -sign * (0.9 + 0.15 * (double)k);
      fl[2 * nb + k] = sign * (0.7 + 0.1 * (double)k);

      pr[0 * nb + k] = s * (0.3 * sin(ph + (double)k));
      pr[1 * nb + k] = -s * (0.25 * cos(ph + (double)k));
      pr[2 * nb + k] = s * (0.2 * sin(0.5 * ph + (double)k));
      pr[3 * nb + k] = s * 0.15;
      pr[4 * nb + k] = s * 0.1;
      pr[5 * nb + k] = -s * 0.08;

      ac[0 * nb + k] = s * 0.12;
      ac[1 * nb + k] = -s * 0.09;
      ac[2 * nb + k] = s * 0.07;
      ac[3 * nb + k] = s * 0.05;
    }
  }
}

// CPU-only test: empty-range sentinel no-op contract without any CUDA symbols.
void
test_pkpm_limiter_io_cpu_empty_range(void)
{
  struct gkyl_rect_grid grid;
  struct gkyl_range local, local_ext, empty;
  make_conf_ranges(1, &grid, &local, &local_ext);
  make_empty_range(&empty, &local);

  struct gkyl_basis cbasis;
  gkyl_cart_modal_serendip(&cbasis, 1, 1);
  int nb = cbasis.num_basis;

  struct gkyl_wv_eqn *eqn = gkyl_wv_ten_moment_new(0.0, false, false, 0, 0, false);
  struct gkyl_wave_geom *geom = gkyl_wave_geom_new(&grid, &local_ext, 0, 0, false);
  struct gkyl_dg_calc_pkpm_vars *up =
    gkyl_dg_calc_pkpm_vars_new(&grid, &cbasis, &local, eqn, geom, 0.0, false);

  struct gkyl_array *moms = mkarr_host(3 * nb, local_ext.volume);
  struct gkyl_array *pij = mkarr_host(6 * nb, local_ext.volume);
  struct gkyl_array *fluid = mkarr_host(3 * nb, local_ext.volume);
  struct gkyl_array *prim = mkarr_host(6 * nb, local_ext.volume);
  struct gkyl_array *accel = mkarr_host(4 * nb, local_ext.volume);
  struct gkyl_array *fluid_io = mkarr_host(10 * nb, local_ext.volume);
  struct gkyl_array *vars_io = mkarr_host(8 * nb, local_ext.volume);
  fill_pkpm_physical(1, nb, &local_ext, moms, pij, fluid, prim, accel);
  gkyl_array_clear(fluid, 1.0);
  gkyl_array_clear(fluid_io, 1.0);
  gkyl_array_clear(vars_io, 1.0);

  gkyl_dg_calc_pkpm_vars_limiter(up, &empty, prim, moms, pij, fluid);
  gkyl_dg_calc_pkpm_vars_io(up, &empty, moms, fluid, pij, prim, accel, fluid_io, vars_io);
  check_sentinel_all(fluid, &local, 1.0);
  check_sentinel_all(fluid_io, &local, 1.0);
  check_sentinel_all(vars_io, &local, 1.0);

  gkyl_array_release(vars_io);
  gkyl_array_release(fluid_io);
  gkyl_array_release(accel);
  gkyl_array_release(prim);
  gkyl_array_release(fluid);
  gkyl_array_release(pij);
  gkyl_array_release(moms);
  gkyl_dg_calc_pkpm_vars_release(up);
  gkyl_wave_geom_release(geom);
  gkyl_wv_eqn_release(eqn);
}

#ifdef GKYL_HAVE_CUDA

void
test_pkpm_w6b_predicates(void)
{
  // Limiter positive cases.
  TEST_CHECK(gkyl_dg_calc_pkpm_vars_limiter_has_fast_cu(GKYL_BASIS_MODAL_SERENDIPITY, 1, 1));
  TEST_CHECK(gkyl_dg_calc_pkpm_vars_limiter_has_fast_cu(GKYL_BASIS_MODAL_SERENDIPITY, 1, 2));
  TEST_CHECK(gkyl_dg_calc_pkpm_vars_limiter_has_fast_cu(GKYL_BASIS_MODAL_SERENDIPITY, 2, 1));
  TEST_CHECK(gkyl_dg_calc_pkpm_vars_limiter_has_fast_cu(GKYL_BASIS_MODAL_SERENDIPITY, 3, 1));
  TEST_CHECK(gkyl_dg_calc_pkpm_vars_limiter_has_fast_cu(GKYL_BASIS_MODAL_TENSOR, 1, 1));
  TEST_CHECK(gkyl_dg_calc_pkpm_vars_limiter_has_fast_cu(GKYL_BASIS_MODAL_TENSOR, 1, 2));
  TEST_CHECK(gkyl_dg_calc_pkpm_vars_limiter_has_fast_cu(GKYL_BASIS_MODAL_TENSOR, 2, 1));
  TEST_CHECK(gkyl_dg_calc_pkpm_vars_limiter_has_fast_cu(GKYL_BASIS_MODAL_TENSOR, 3, 1));

  // Limiter negative cases.
  TEST_CHECK(!gkyl_dg_calc_pkpm_vars_limiter_has_fast_cu(GKYL_BASIS_MODAL_SERENDIPITY, 1, 3));
  TEST_CHECK(!gkyl_dg_calc_pkpm_vars_limiter_has_fast_cu(GKYL_BASIS_MODAL_SERENDIPITY, 2, 2));
  TEST_CHECK(!gkyl_dg_calc_pkpm_vars_limiter_has_fast_cu(GKYL_BASIS_MODAL_TENSOR, 2, 2));
  TEST_CHECK(!gkyl_dg_calc_pkpm_vars_limiter_has_fast_cu(GKYL_BASIS_MODAL_SERENDIPITY, 4, 1));

  // I/O positive cases.
  TEST_CHECK(gkyl_dg_calc_pkpm_vars_io_has_fast_cu(GKYL_BASIS_MODAL_SERENDIPITY, 1, 1));
  TEST_CHECK(gkyl_dg_calc_pkpm_vars_io_has_fast_cu(GKYL_BASIS_MODAL_SERENDIPITY, 1, 2));
  TEST_CHECK(gkyl_dg_calc_pkpm_vars_io_has_fast_cu(GKYL_BASIS_MODAL_SERENDIPITY, 2, 1));
  TEST_CHECK(gkyl_dg_calc_pkpm_vars_io_has_fast_cu(GKYL_BASIS_MODAL_SERENDIPITY, 3, 1));
  TEST_CHECK(gkyl_dg_calc_pkpm_vars_io_has_fast_cu(GKYL_BASIS_MODAL_TENSOR, 1, 2));
  TEST_CHECK(gkyl_dg_calc_pkpm_vars_io_has_fast_cu(GKYL_BASIS_MODAL_TENSOR, 2, 1));

  // I/O negative cases.
  TEST_CHECK(!gkyl_dg_calc_pkpm_vars_io_has_fast_cu(GKYL_BASIS_MODAL_SERENDIPITY, 1, 3));
  TEST_CHECK(!gkyl_dg_calc_pkpm_vars_io_has_fast_cu(GKYL_BASIS_MODAL_SERENDIPITY, 2, 2));
  TEST_CHECK(!gkyl_dg_calc_pkpm_vars_io_has_fast_cu(GKYL_BASIS_MODAL_TENSOR, 2, 2));
  TEST_CHECK(!gkyl_dg_calc_pkpm_vars_io_has_fast_cu(GKYL_BASIS_MODAL_SERENDIPITY, 4, 1));
}

static void
run_pkpm_limiter_io_parity(int cdim, int poly_order, enum gkyl_basis_type b_type)
{
  struct gkyl_rect_grid grid;
  struct gkyl_range local, local_ext, empty;
  make_conf_ranges(cdim, &grid, &local, &local_ext);
  make_empty_range(&empty, &local);

  struct gkyl_basis cbasis;
  if (b_type == GKYL_BASIS_MODAL_SERENDIPITY) {
    gkyl_cart_modal_serendip(&cbasis, cdim, poly_order);
  } else {
    gkyl_cart_modal_tensor(&cbasis, cdim, poly_order);
  }
  int nb = cbasis.num_basis;

  TEST_CHECK(gkyl_dg_calc_pkpm_vars_limiter_has_fast_cu(b_type, cdim, poly_order));
  TEST_CHECK(gkyl_dg_calc_pkpm_vars_io_has_fast_cu(b_type, cdim, poly_order));

  struct gkyl_wv_eqn *eqn_h = gkyl_wv_ten_moment_new(0.0, false, false, 0, 0, false);
  struct gkyl_wv_eqn *eqn_d = gkyl_wv_ten_moment_new(0.0, false, false, 0, 0, true);
  struct gkyl_wave_geom *geom_h = gkyl_wave_geom_new(&grid, &local_ext, 0, 0, false);
  struct gkyl_wave_geom *geom_d = gkyl_wave_geom_new(&grid, &local_ext, 0, 0, true);

  struct gkyl_dg_calc_pkpm_vars *up_h =
    gkyl_dg_calc_pkpm_vars_new(&grid, &cbasis, &local, eqn_h, geom_h, 0.0, false);
  struct gkyl_dg_calc_pkpm_vars *up_d =
    gkyl_dg_calc_pkpm_vars_cu_dev_new(&grid, &cbasis, &local, eqn_d, geom_d, 0.0);
  TEST_CHECK(up_d->use_fast_limiter_cu == true);

  struct gkyl_array *moms_h = mkarr_host(3 * nb, local_ext.volume);
  struct gkyl_array *pij_h = mkarr_host(6 * nb, local_ext.volume);
  struct gkyl_array *fluid_init = mkarr_host(3 * nb, local_ext.volume);
  struct gkyl_array *fluid_h = mkarr_host(3 * nb, local_ext.volume);
  struct gkyl_array *prim_h = mkarr_host(6 * nb, local_ext.volume);
  struct gkyl_array *accel_h = mkarr_host(4 * nb, local_ext.volume);
  struct gkyl_array *fluidio_h = mkarr_host(10 * nb, local_ext.volume);
  struct gkyl_array *varsio_h = mkarr_host(8 * nb, local_ext.volume);

  fill_pkpm_physical(cdim, nb, &local_ext, moms_h, pij_h, fluid_init, prim_h, accel_h);
  gkyl_array_copy(fluid_h, fluid_init);
  gkyl_array_clear(fluidio_h, 0.0);
  gkyl_array_clear(varsio_h, 0.0);

  struct gkyl_array *moms_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, 3 * nb, local_ext.volume);
  struct gkyl_array *pij_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, 6 * nb, local_ext.volume);
  struct gkyl_array *fluid_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, 3 * nb, local_ext.volume);
  struct gkyl_array *prim_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, 6 * nb, local_ext.volume);
  struct gkyl_array *accel_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, 4 * nb, local_ext.volume);
  struct gkyl_array *fluidio_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, 10 * nb, local_ext.volume);
  struct gkyl_array *varsio_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, 8 * nb, local_ext.volume);
  gkyl_array_copy(moms_d, moms_h);
  gkyl_array_copy(pij_d, pij_h);
  gkyl_array_copy(fluid_d, fluid_init);
  gkyl_array_copy(prim_d, prim_h);
  gkyl_array_copy(accel_d, accel_h);
  gkyl_array_clear(fluidio_d, 0.0);
  gkyl_array_clear(varsio_d, 0.0);

  gkyl_dg_calc_pkpm_vars_limiter(up_h, &local, prim_h, moms_h, pij_h, fluid_h);
  gkyl_dg_calc_pkpm_vars_limiter(up_d, &local, prim_d, moms_d, pij_d, fluid_d);
  gkyl_dg_calc_pkpm_vars_io(
    up_h, &local, moms_h, fluid_h, pij_h, prim_h, accel_h, fluidio_h, varsio_h
  );
  gkyl_dg_calc_pkpm_vars_io(
    up_d, &local, moms_d, fluid_d, pij_d, prim_d, accel_d, fluidio_d, varsio_d
  );

  // Confirm the slope limiter actually modified the input slopes (non-vacuous).
  double lim_delta = rel_l2(fluid_h, fluid_init, &local);
  TEST_CHECK(lim_delta > 1e-4);
  TEST_MSG("pkpm %dx p=%d type=%d limiter delta=%.3e", cdim, poly_order, (int)b_type, lim_delta);

  struct gkyl_array *fluid_g = mkarr_host(3 * nb, local_ext.volume);
  struct gkyl_array *fluidio_g = mkarr_host(10 * nb, local_ext.volume);
  struct gkyl_array *varsio_g = mkarr_host(8 * nb, local_ext.volume);
  gkyl_array_copy(fluid_g, fluid_d);
  gkyl_array_copy(fluidio_g, fluidio_d);
  gkyl_array_copy(varsio_g, varsio_d);

  TEST_CHECK(array_l2(fluid_h, &local) > 0.0);
  TEST_CHECK(array_l2(fluidio_h, &local) > 0.0);
  TEST_CHECK(array_l2(varsio_h, &local) > 0.0);
  double e_fl = rel_l2(fluid_g, fluid_h, &local);
  double e_fio = rel_l2(fluidio_g, fluidio_h, &local);
  double e_vio = rel_l2(varsio_g, varsio_h, &local);
  TEST_CHECK(e_fl < 1e-12);
  TEST_CHECK(e_fio < 1e-12);
  TEST_CHECK(e_vio < 1e-12);
  TEST_MSG("pkpm %dx p=%d type=%d rel_l2: fluid=%.3e fluid_io=%.3e vars_io=%.3e", cdim, poly_order,
           (int)b_type, e_fl, e_fio, e_vio);

  // Empty-range sentinel check: outputs must remain untouched at 1.0.
  gkyl_array_clear(fluid_d, 1.0);
  gkyl_array_clear(fluidio_d, 1.0);
  gkyl_array_clear(varsio_d, 1.0);
  gkyl_dg_calc_pkpm_vars_limiter(up_d, &empty, prim_d, moms_d, pij_d, fluid_d);
  gkyl_dg_calc_pkpm_vars_io(
    up_d, &empty, moms_d, fluid_d, pij_d, prim_d, accel_d, fluidio_d, varsio_d
  );
  gkyl_array_copy(fluid_g, fluid_d);
  gkyl_array_copy(fluidio_g, fluidio_d);
  gkyl_array_copy(varsio_g, varsio_d);
  check_sentinel_all(fluid_g, &local, 1.0);
  check_sentinel_all(fluidio_g, &local, 1.0);
  check_sentinel_all(varsio_g, &local, 1.0);

  gkyl_array_release(varsio_g);
  gkyl_array_release(fluidio_g);
  gkyl_array_release(fluid_g);
  gkyl_array_release(varsio_d);
  gkyl_array_release(fluidio_d);
  gkyl_array_release(accel_d);
  gkyl_array_release(prim_d);
  gkyl_array_release(fluid_d);
  gkyl_array_release(pij_d);
  gkyl_array_release(moms_d);
  gkyl_array_release(varsio_h);
  gkyl_array_release(fluidio_h);
  gkyl_array_release(accel_h);
  gkyl_array_release(prim_h);
  gkyl_array_release(fluid_h);
  gkyl_array_release(fluid_init);
  gkyl_array_release(pij_h);
  gkyl_array_release(moms_h);
  gkyl_dg_calc_pkpm_vars_release(up_d);
  gkyl_dg_calc_pkpm_vars_release(up_h);
  gkyl_wave_geom_release(geom_d);
  gkyl_wave_geom_release(geom_h);
  gkyl_wv_eqn_release(eqn_d);
  gkyl_wv_eqn_release(eqn_h);
}

void
test_pkpm_limiter_io_1x_ser_p1(void)
{
  run_pkpm_limiter_io_parity(1, 1, GKYL_BASIS_MODAL_SERENDIPITY);
}

void
test_pkpm_limiter_io_1x_ser_p2(void)
{
  run_pkpm_limiter_io_parity(1, 2, GKYL_BASIS_MODAL_SERENDIPITY);
}

void
test_pkpm_limiter_io_1x_tensor_p2(void)
{
  run_pkpm_limiter_io_parity(1, 2, GKYL_BASIS_MODAL_TENSOR);
}

void
test_pkpm_limiter_io_2x_ser_p1(void)
{
  run_pkpm_limiter_io_parity(2, 1, GKYL_BASIS_MODAL_SERENDIPITY);
}

void
test_pkpm_limiter_io_3x_ser_p1(void)
{
  run_pkpm_limiter_io_parity(3, 1, GKYL_BASIS_MODAL_SERENDIPITY);
}

// Unsupported basis (2x tensor p=2): fast path must report false, and empty
// ranges must return cleanly without launching fallback <<<0, 0>>>.
void
test_pkpm_fallback_empty_range(void)
{
  struct gkyl_rect_grid grid;
  struct gkyl_range local, local_ext, empty;
  make_conf_ranges(2, &grid, &local, &local_ext);
  make_empty_range(&empty, &local);

  struct gkyl_basis cbasis;
  gkyl_cart_modal_tensor(&cbasis, 2, 2);
  int nb = cbasis.num_basis;

  TEST_CHECK(!gkyl_dg_calc_pkpm_vars_limiter_has_fast_cu(GKYL_BASIS_MODAL_TENSOR, 2, 2));
  TEST_CHECK(!gkyl_dg_calc_pkpm_vars_io_has_fast_cu(GKYL_BASIS_MODAL_TENSOR, 2, 2));

  struct gkyl_wv_eqn *eqn_d = gkyl_wv_ten_moment_new(0.0, false, false, 0, 0, true);
  struct gkyl_wave_geom *geom_d = gkyl_wave_geom_new(&grid, &local_ext, 0, 0, true);
  struct gkyl_dg_calc_pkpm_vars *up_d =
    gkyl_dg_calc_pkpm_vars_cu_dev_new(&grid, &cbasis, &local, eqn_d, geom_d, 0.0);
  TEST_CHECK(up_d->use_fast_limiter_cu == false);

  struct gkyl_array *moms_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, 3 * nb, local_ext.volume);
  struct gkyl_array *pij_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, 6 * nb, local_ext.volume);
  struct gkyl_array *fluid_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, 3 * nb, local_ext.volume);
  struct gkyl_array *prim_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, 6 * nb, local_ext.volume);
  struct gkyl_array *accel_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, 4 * nb, local_ext.volume);
  struct gkyl_array *fluidio_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, 10 * nb, local_ext.volume);
  struct gkyl_array *varsio_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, 8 * nb, local_ext.volume);
  gkyl_array_clear(moms_d, 0.0);
  gkyl_array_clear(pij_d, 0.0);
  gkyl_array_clear(prim_d, 0.0);
  gkyl_array_clear(accel_d, 0.0);
  gkyl_array_clear(fluid_d, 1.0);
  gkyl_array_clear(fluidio_d, 1.0);
  gkyl_array_clear(varsio_d, 1.0);

  gkyl_dg_calc_pkpm_vars_limiter(up_d, &empty, prim_d, moms_d, pij_d, fluid_d);
  gkyl_dg_calc_pkpm_vars_io(
    up_d, &empty, moms_d, fluid_d, pij_d, prim_d, accel_d, fluidio_d, varsio_d
  );

  struct gkyl_array *fluid_g = mkarr_host(3 * nb, local_ext.volume);
  struct gkyl_array *fluidio_g = mkarr_host(10 * nb, local_ext.volume);
  struct gkyl_array *varsio_g = mkarr_host(8 * nb, local_ext.volume);
  gkyl_array_copy(fluid_g, fluid_d);
  gkyl_array_copy(fluidio_g, fluidio_d);
  gkyl_array_copy(varsio_g, varsio_d);
  check_sentinel_all(fluid_g, &local, 1.0);
  check_sentinel_all(fluidio_g, &local, 1.0);
  check_sentinel_all(varsio_g, &local, 1.0);

  gkyl_array_release(varsio_g);
  gkyl_array_release(fluidio_g);
  gkyl_array_release(fluid_g);
  gkyl_array_release(varsio_d);
  gkyl_array_release(fluidio_d);
  gkyl_array_release(accel_d);
  gkyl_array_release(prim_d);
  gkyl_array_release(fluid_d);
  gkyl_array_release(pij_d);
  gkyl_array_release(moms_d);
  gkyl_dg_calc_pkpm_vars_release(up_d);
  gkyl_wave_geom_release(geom_d);
  gkyl_wv_eqn_release(eqn_d);
}

#endif // GKYL_HAVE_CUDA

TEST_LIST = {
  {"pkpm_limiter_io_cpu_empty_range", test_pkpm_limiter_io_cpu_empty_range},
#ifdef GKYL_HAVE_CUDA
  {"pkpm_w6b_predicates", test_pkpm_w6b_predicates},
  {"pkpm_limiter_io_1x_ser_p1", test_pkpm_limiter_io_1x_ser_p1},
  {"pkpm_limiter_io_1x_ser_p2", test_pkpm_limiter_io_1x_ser_p2},
  {"pkpm_limiter_io_1x_tensor_p2", test_pkpm_limiter_io_1x_tensor_p2},
  {"pkpm_limiter_io_2x_ser_p1", test_pkpm_limiter_io_2x_ser_p1},
  {"pkpm_limiter_io_3x_ser_p1", test_pkpm_limiter_io_3x_ser_p1},
  {"pkpm_fallback_empty_range", test_pkpm_fallback_empty_range},
#endif
  {NULL, NULL}
};
