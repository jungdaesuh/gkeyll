// Wave 4 Unit W4-D: positive-activation, GPU-vs-CPU parity, ghost-preservation
// and empty-range checks for the zero-stack PKPM limiter and PKPM fluid-EM
// coupling fast paths.
//
// CPU-only builds exercise the host paths and the range/ghost contract. CUDA
// builds additionally run the device paths, require rel_l2 < 1e-12 against the
// host results, and assert that the direct-dispatch fast paths are active.

#include <acutest.h>
#include <math.h>
#include <string.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_calc_pkpm_em_coupling.h>
#include <gkyl_dg_calc_pkpm_em_coupling_priv.h>
#include <gkyl_dg_calc_pkpm_vars.h>
#include <gkyl_dg_calc_pkpm_vars_priv.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_eqn.h>
#include <gkyl_wv_ten_moment.h>

static const double W4_GHOST_SENTINEL = 1234.5;

static struct gkyl_array *
mkarr(long nc, long size)
{
  return gkyl_array_new(GKYL_DOUBLE, nc, size);
}

#ifdef GKYL_HAVE_CUDA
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
#endif

// Fill every cell (including ghosts) with a deterministic, smooth field.
static void
fill_all(struct gkyl_array *arr, double base, double amp)
{
  double *d = arr->data;
  long n = (long)arr->size * (long)arr->ncomp;
  for (long i = 0; i < n; ++i) {
    d[i] = base + amp * sin(0.37 * (double)(i % 29));
  }
}

static void
set_ghost_sentinel(
  struct gkyl_array *arr, const struct gkyl_range *local, const struct gkyl_range *local_ext
)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, local_ext);
  while (gkyl_range_iter_next(&iter)) {
    if (!gkyl_range_contains_idx(local, iter.idx)) {
      long loc = gkyl_range_idx(local_ext, iter.idx);
      double *d = gkyl_array_fetch(arr, loc);
      for (int k = 0; k < arr->ncomp; ++k) {
        d[k] = W4_GHOST_SENTINEL;
      }
    }
  }
}

static void
check_ghost_sentinel(
  const struct gkyl_array *arr, const struct gkyl_range *local,
  const struct gkyl_range *local_ext
)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, local_ext);
  while (gkyl_range_iter_next(&iter)) {
    if (!gkyl_range_contains_idx(local, iter.idx)) {
      long loc = gkyl_range_idx(local_ext, iter.idx);
      const double *d = gkyl_array_cfetch(arr, loc);
      for (int k = 0; k < arr->ncomp; ++k) {
        TEST_CHECK(d[k] == W4_GHOST_SENTINEL);
      }
    }
  }
}

// Pack the values of the local cells (not the ghosts) into a host buffer.
static void
check_all_sentinel(const struct gkyl_array *arr, const struct gkyl_range *local_ext)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, local_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(local_ext, iter.idx);
    const double *d = gkyl_array_cfetch(arr, loc);
    for (int k = 0; k < arr->ncomp; ++k) {
      TEST_CHECK(d[k] == W4_GHOST_SENTINEL);
    }
  }
}

static void
pack_local(
  const struct gkyl_array *arr, const struct gkyl_range *local, double *out
)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, local);
  long c = 0;
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(local, iter.idx);
    memcpy(out + c * arr->ncomp, gkyl_array_cfetch(arr, loc), sizeof(double) * arr->ncomp);
    ++c;
  }
}

static void
run_limiter_case(int cdim, int poly_order)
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

  struct gkyl_array *prim = mkarr(3 * nb, local_ext.volume);
  struct gkyl_array *moms = mkarr(3 * nb, local_ext.volume);
  struct gkyl_array *p_ij = mkarr(6 * nb, local_ext.volume);
  struct gkyl_array *fluid_ref = mkarr(3 * nb, local_ext.volume);
  struct gkyl_array *fluid = mkarr(3 * nb, local_ext.volume);
  struct gkyl_array *fluid_empty = mkarr(3 * nb, local_ext.volume);

  fill_all(prim, 0.15, 0.05);
  fill_all(moms, 1.25, 0.15);
  fill_all(p_ij, 0.85, 0.10);
  fill_all(fluid_ref, 0.2, 0.1);
  fill_all(fluid, 0.2, 0.1);
  gkyl_array_clear(fluid_empty, W4_GHOST_SENTINEL);

  // Ghost values of the read-only inputs are distinctive but positive, so the
  // stencil stays in the physical domain.
  set_ghost_sentinel(prim, &local, &local_ext);
  set_ghost_sentinel(moms, &local, &local_ext);
  set_ghost_sentinel(p_ij, &local, &local_ext);

  gkyl_dg_calc_pkpm_vars_limiter(up, &local, prim, moms, p_ij, fluid_ref);

  long n = (long)local.volume * fluid->ncomp;
  double *h_ref = gkyl_malloc(sizeof(double) * n);
  double *h_out = gkyl_malloc(sizeof(double) * n);
  pack_local(fluid_ref, &local, h_ref);

  // Read-only inputs must be untouched by the limiter.
  check_ghost_sentinel(prim, &local, &local_ext);
  check_ghost_sentinel(moms, &local, &local_ext);
  check_ghost_sentinel(p_ij, &local, &local_ext);

  int elo[3], eup[3];
  for (int d = 0; d < cdim; ++d) {
    elo[d] = local.lower[d];
    eup[d] = local.upper[d];
  }
  eup[0] = elo[0] - 1;
  struct gkyl_range empty;
  gkyl_sub_range_init(&empty, &local_ext, elo, eup);
  empty.nblocks = 0;
  empty.nthreads = 0;
  TEST_CHECK(empty.volume == 0);

#ifdef GKYL_HAVE_CUDA
  struct gkyl_wv_eqn *eqn_cu = gkyl_wv_ten_moment_new(0.0, false, false, 0, 0, true);
  struct gkyl_wave_geom *geom_cu = gkyl_wave_geom_new(&grid, &local_ext, 0, 0, true);
  struct gkyl_dg_calc_pkpm_vars *up_cu =
    gkyl_dg_calc_pkpm_vars_cu_dev_new(&grid, &cbasis, &local, eqn_cu, geom_cu, 0.0);
  TEST_CHECK(up_cu->use_fast_limiter_cu == true);

  struct gkyl_array *prim_cu = gkyl_array_cu_dev_new(GKYL_DOUBLE, 3 * nb, local_ext.volume);
  struct gkyl_array *moms_cu = gkyl_array_cu_dev_new(GKYL_DOUBLE, 3 * nb, local_ext.volume);
  struct gkyl_array *p_ij_cu = gkyl_array_cu_dev_new(GKYL_DOUBLE, 6 * nb, local_ext.volume);
  struct gkyl_array *fluid_cu = gkyl_array_cu_dev_new(GKYL_DOUBLE, 3 * nb, local_ext.volume);
  gkyl_array_copy(prim_cu, prim);
  gkyl_array_copy(moms_cu, moms);
  gkyl_array_copy(p_ij_cu, p_ij);
  gkyl_array_copy(fluid_cu, fluid);

  gkyl_dg_calc_pkpm_vars_limiter_cu(up_cu, &local, prim_cu, moms_cu, p_ij_cu, fluid_cu);
  gkyl_array_copy(fluid, fluid_cu); // device -> host
  pack_local(fluid, &local, h_out);
  TEST_CHECK(l2_norm(h_out, h_ref, n) < 1.0e-12);
  // Ghost cells of fluid (read by the stencil, never written) must match CPU exactly.
  {
    struct gkyl_range_iter giter;
    gkyl_range_iter_init(&giter, &local_ext);
    while (gkyl_range_iter_next(&giter)) {
      if (gkyl_range_contains_idx(&local, giter.idx))
        continue;
      long loc = gkyl_range_idx(&local_ext, giter.idx);
      const double *dg = gkyl_array_cfetch(fluid, loc);
      const double *dr = gkyl_array_cfetch(fluid_ref, loc);
      for (long k = 0; k < (long)fluid->ncomp; ++k) {
        TEST_CHECK(dg[k] == dr[k]);
      }
    }
  }

  // Empty range must be a no-op on both paths.
  gkyl_array_clear(fluid_cu, W4_GHOST_SENTINEL);
  gkyl_dg_calc_pkpm_vars_limiter_cu(up_cu, &empty, prim_cu, moms_cu, p_ij_cu, fluid_cu);
  gkyl_array_copy(fluid, fluid_cu);
  check_all_sentinel(fluid, &local_ext);

  gkyl_array_release(fluid_cu);
  gkyl_array_release(p_ij_cu);
  gkyl_array_release(moms_cu);
  gkyl_array_release(prim_cu);
  gkyl_dg_calc_pkpm_vars_release(up_cu);
  gkyl_wave_geom_release(geom_cu);
  gkyl_wv_eqn_release(eqn_cu);
#endif

  gkyl_dg_calc_pkpm_vars_limiter(up, &empty, prim, moms, p_ij, fluid_empty);
  check_all_sentinel(fluid_empty, &local_ext);

  gkyl_free(h_out);
  gkyl_free(h_ref);
  gkyl_array_release(fluid_empty);
  gkyl_array_release(fluid);
  gkyl_array_release(fluid_ref);
  gkyl_array_release(p_ij);
  gkyl_array_release(moms);
  gkyl_array_release(prim);
  gkyl_dg_calc_pkpm_vars_release(up);
  gkyl_wave_geom_release(geom);
  gkyl_wv_eqn_release(eqn);
}

static void
run_em_coupling_case(int cdim, int poly_order, int num_species, bool field_static)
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

  double qbym[GKYL_MAX_SPECIES] = {0.0};
  qbym[0] = -1.3;
  qbym[1] = 0.8;
  double epsilon0 = 1.4;
  double dt = 0.03;

  struct gkyl_dg_calc_pkpm_em_coupling *up =
    gkyl_dg_calc_pkpm_em_coupling_new(
      &cbasis, &local, num_species, qbym, epsilon0, field_static, false
    );

  struct gkyl_array *app_accel[GKYL_MAX_SPECIES] = {0};
  struct gkyl_array *moms[GKYL_MAX_SPECIES] = {0};
  struct gkyl_array *u[GKYL_MAX_SPECIES] = {0};
  struct gkyl_array *euler_ref[GKYL_MAX_SPECIES] = {0};
  struct gkyl_array *euler[GKYL_MAX_SPECIES] = {0};
  struct gkyl_array *euler_empty[GKYL_MAX_SPECIES] = {0};

  for (int s = 0; s < num_species; ++s) {
    app_accel[s] = mkarr(3 * nb, local_ext.volume);
    moms[s] = mkarr(3 * nb, local_ext.volume);
    u[s] = mkarr(3 * nb, local_ext.volume);
    euler_ref[s] = mkarr(3 * nb, local_ext.volume);
    euler[s] = mkarr(3 * nb, local_ext.volume);
    euler_empty[s] = mkarr(3 * nb, local_ext.volume);

    fill_all(app_accel[s], 0.02, 0.01);
    fill_all(moms[s], 1.1 + 0.1 * s, 0.12);
    fill_all(u[s], 0.05 * (s + 1), 0.03);
    fill_all(euler_ref[s], 0.2, 0.1);
    fill_all(euler[s], 0.2, 0.1);
    gkyl_array_clear(euler_empty[s], W4_GHOST_SENTINEL);

    set_ghost_sentinel(app_accel[s], &local, &local_ext);
    set_ghost_sentinel(moms[s], &local, &local_ext);
    set_ghost_sentinel(u[s], &local, &local_ext);
  }

  struct gkyl_array *ext_em = mkarr(6 * nb, local_ext.volume);
  struct gkyl_array *app_current = mkarr(3 * nb, local_ext.volume);
  struct gkyl_array *em_ref = mkarr(6 * nb, local_ext.volume);
  struct gkyl_array *em = mkarr(6 * nb, local_ext.volume);
  struct gkyl_array *em_empty = mkarr(6 * nb, local_ext.volume);
  fill_all(ext_em, 0.05, 0.03);
  fill_all(app_current, 0.02, 0.01);
  fill_all(em_ref, 0.15, 0.05);
  fill_all(em, 0.15, 0.05);
  gkyl_array_clear(em_empty, W4_GHOST_SENTINEL);
  set_ghost_sentinel(ext_em, &local, &local_ext);
  set_ghost_sentinel(app_current, &local, &local_ext);
  set_ghost_sentinel(em_ref, &local, &local_ext);
  set_ghost_sentinel(em, &local, &local_ext);

  const struct gkyl_array *app_accel_c[GKYL_MAX_SPECIES] = {0};
  const struct gkyl_array *moms_c[GKYL_MAX_SPECIES] = {0};
  const struct gkyl_array *u_c[GKYL_MAX_SPECIES] = {0};
  for (int s = 0; s < num_species; ++s) {
    app_accel_c[s] = app_accel[s];
    moms_c[s] = moms[s];
    u_c[s] = u[s];
  }

  gkyl_dg_calc_pkpm_em_coupling_advance(
    up, dt, app_accel_c, ext_em, app_current, moms_c, u_c, euler_ref, em_ref
  );

  long n_euler = (long)local.volume * euler_ref[0]->ncomp;
  long n_em = (long)local.volume * em_ref->ncomp;
  double *h_ref_euler = gkyl_malloc(sizeof(double) * n_euler);
  double *h_out_euler = gkyl_malloc(sizeof(double) * n_euler);
  double *h_ref_em = gkyl_malloc(sizeof(double) * n_em);
  double *h_out_em = gkyl_malloc(sizeof(double) * n_em);
  pack_local(euler_ref[0], &local, h_ref_euler);
  pack_local(em_ref, &local, h_ref_em);

  // Read-only input ghosts must survive the host update.
  check_ghost_sentinel(ext_em, &local, &local_ext);
  check_ghost_sentinel(app_current, &local, &local_ext);
  for (int s = 0; s < num_species; ++s) {
    check_ghost_sentinel(app_accel[s], &local, &local_ext);
    check_ghost_sentinel(moms[s], &local, &local_ext);
    check_ghost_sentinel(u[s], &local, &local_ext);
  }

#ifdef GKYL_HAVE_CUDA
  struct gkyl_dg_calc_pkpm_em_coupling *up_cu =
    gkyl_dg_calc_pkpm_em_coupling_cu_dev_new(
      &cbasis, &local, num_species, qbym, epsilon0, field_static
    );
  TEST_CHECK(up_cu->use_fast_cu == true);

  struct gkyl_array *app_accel_cu[GKYL_MAX_SPECIES] = {0};
  struct gkyl_array *moms_cu[GKYL_MAX_SPECIES] = {0};
  struct gkyl_array *u_cu[GKYL_MAX_SPECIES] = {0};
  struct gkyl_array *euler_cu[GKYL_MAX_SPECIES] = {0};
  struct gkyl_array *euler_host[GKYL_MAX_SPECIES] = {0};
  const struct gkyl_array *app_accel_cu_c[GKYL_MAX_SPECIES] = {0};
  const struct gkyl_array *moms_cu_c[GKYL_MAX_SPECIES] = {0};
  const struct gkyl_array *u_cu_c[GKYL_MAX_SPECIES] = {0};
  for (int s = 0; s < num_species; ++s) {
    app_accel_cu[s] = gkyl_array_cu_dev_new(GKYL_DOUBLE, 3 * nb, local_ext.volume);
    moms_cu[s] = gkyl_array_cu_dev_new(GKYL_DOUBLE, 3 * nb, local_ext.volume);
    u_cu[s] = gkyl_array_cu_dev_new(GKYL_DOUBLE, 3 * nb, local_ext.volume);
    euler_cu[s] = gkyl_array_cu_dev_new(GKYL_DOUBLE, 3 * nb, local_ext.volume);
    euler_host[s] = mkarr(3 * nb, local_ext.volume);
    gkyl_array_copy(app_accel_cu[s], app_accel[s]);
    gkyl_array_copy(moms_cu[s], moms[s]);
    gkyl_array_copy(u_cu[s], u[s]);
    gkyl_array_clear(euler_cu[s], W4_GHOST_SENTINEL);
    app_accel_cu_c[s] = app_accel_cu[s];
    moms_cu_c[s] = moms_cu[s];
    u_cu_c[s] = u_cu[s];
  }

  struct gkyl_array *ext_em_cu = gkyl_array_cu_dev_new(GKYL_DOUBLE, 6 * nb, local_ext.volume);
  struct gkyl_array *app_current_cu = gkyl_array_cu_dev_new(GKYL_DOUBLE, 3 * nb, local_ext.volume);
  struct gkyl_array *em_cu = gkyl_array_cu_dev_new(GKYL_DOUBLE, 6 * nb, local_ext.volume);
  struct gkyl_array *em_host = mkarr(6 * nb, local_ext.volume);
  gkyl_array_copy(ext_em_cu, ext_em);
  gkyl_array_copy(app_current_cu, app_current);
  gkyl_array_copy(em_cu, em);

  gkyl_dg_calc_pkpm_em_coupling_advance_cu(
    up_cu, dt, app_accel_cu_c, ext_em_cu, app_current_cu, moms_cu_c, u_cu_c, euler_cu, em_cu
  );

  for (int s = 0; s < num_species; ++s) {
    gkyl_array_copy(euler_host[s], euler_cu[s]);
    pack_local(euler_ref[s], &local, h_ref_euler);
    pack_local(euler_host[s], &local, h_out_euler);
    TEST_CHECK(l2_norm(h_out_euler, h_ref_euler, n_euler) < 1.0e-12);
    TEST_MSG("em_coupling %dx p%d ns=%d static=%d species=%d euler rel_l2 failed",
      cdim, poly_order, num_species, (int)field_static, s);
  }
  gkyl_array_copy(em_host, em_cu);
  pack_local(em_host, &local, h_out_em);
  TEST_CHECK(l2_norm(h_out_em, h_ref_em, n_em) < 1.0e-12);

  // Ghost cells of the outputs must be preserved.
  for (int s = 0; s < num_species; ++s) {
    check_ghost_sentinel(euler_host[s], &local, &local_ext);
  }
  check_ghost_sentinel(em_host, &local, &local_ext);

  // Empty range must be a no-op: snapshot the last results and rerun.
  double *h_snap_em = gkyl_malloc(sizeof(double) * n_em);
  pack_local(em_host, &local, h_snap_em);
  double *h_snap_euler[GKYL_MAX_SPECIES] = {0};
  for (int s = 0; s < num_species; ++s) {
    h_snap_euler[s] = gkyl_malloc(sizeof(double) * n_euler);
    pack_local(euler_host[s], &local, h_snap_euler[s]);
  }

  int elo[3], eup[3];
  for (int d = 0; d < cdim; ++d) {
    elo[d] = local.lower[d];
    eup[d] = local.upper[d];
  }
  eup[0] = elo[0] - 1;
  struct gkyl_range saved_mem = up_cu->mem_range;
  gkyl_sub_range_init(&up_cu->mem_range, &local_ext, elo, eup);
  up_cu->mem_range.nblocks = 0;
  up_cu->mem_range.nthreads = 0;
  TEST_CHECK(up_cu->mem_range.volume == 0);
  gkyl_dg_calc_pkpm_em_coupling_advance_cu(
    up_cu, dt, app_accel_cu_c, ext_em_cu, app_current_cu, moms_cu_c, u_cu_c, euler_cu, em_cu
  );
  up_cu->mem_range = saved_mem;
  for (int s = 0; s < num_species; ++s) {
    gkyl_array_copy(euler_host[s], euler_cu[s]);
    pack_local(euler_host[s], &local, h_out_euler);
    TEST_CHECK(l2_norm(h_out_euler, h_snap_euler[s], n_euler) == 0.0);
  }
  gkyl_array_copy(em_host, em_cu);
  pack_local(em_host, &local, h_out_em);
  TEST_CHECK(l2_norm(h_out_em, h_snap_em, n_em) == 0.0);

  for (int s = 0; s < num_species; ++s) {
    gkyl_free(h_snap_euler[s]);
  }
  gkyl_free(h_snap_em);
  gkyl_array_release(em_host);
  gkyl_array_release(em_cu);
  gkyl_array_release(app_current_cu);
  gkyl_array_release(ext_em_cu);
  for (int s = 0; s < num_species; ++s) {
    gkyl_array_release(euler_host[s]);
    gkyl_array_release(euler_cu[s]);
    gkyl_array_release(u_cu[s]);
    gkyl_array_release(moms_cu[s]);
    gkyl_array_release(app_accel_cu[s]);
  }
  gkyl_dg_calc_pkpm_em_coupling_release(up_cu);
#endif

  // Host empty-range no-op with sentinel-filled outputs.
  up->mem_range.volume = 0;
  gkyl_dg_calc_pkpm_em_coupling_advance(
    up, dt, app_accel_c, ext_em, app_current, moms_c, u_c, euler_empty, em_empty
  );
  for (int s = 0; s < num_species; ++s) {
    check_all_sentinel(euler_empty[s], &local_ext);
  }
  check_all_sentinel(em_empty, &local_ext);

  gkyl_free(h_out_em);
  gkyl_free(h_ref_em);
  gkyl_free(h_out_euler);
  gkyl_free(h_ref_euler);
  gkyl_array_release(em_empty);
  gkyl_array_release(em);
  gkyl_array_release(em_ref);
  gkyl_array_release(app_current);
  gkyl_array_release(ext_em);
  for (int s = 0; s < num_species; ++s) {
    gkyl_array_release(euler_empty[s]);
    gkyl_array_release(euler[s]);
    gkyl_array_release(euler_ref[s]);
    gkyl_array_release(u[s]);
    gkyl_array_release(moms[s]);
    gkyl_array_release(app_accel[s]);
  }
  gkyl_dg_calc_pkpm_em_coupling_release(up);
}

static void
test_limiter_1x_p1(void)
{
  run_limiter_case(1, 1);
}

static void
test_limiter_1x_p2(void)
{
  run_limiter_case(1, 2);
}

static void
test_limiter_2x_p1(void)
{
  run_limiter_case(2, 1);
}

static void
test_limiter_3x_p1(void)
{
  run_limiter_case(3, 1);
}

static void
test_em_coupling_1x_p1_one_fluid(void)
{
  run_em_coupling_case(1, 1, 1, false);
}

static void
test_em_coupling_1x_p1_two_fluids(void)
{
  run_em_coupling_case(1, 1, 2, false);
}

static void
test_em_coupling_1x_p2_one_fluid(void)
{
  run_em_coupling_case(1, 2, 1, false);
}

static void
test_em_coupling_1x_p2_two_fluids(void)
{
  run_em_coupling_case(1, 2, 2, false);
}

static void
test_em_coupling_2x_p1_one_fluid(void)
{
  run_em_coupling_case(2, 1, 1, false);
}

static void
test_em_coupling_2x_p1_two_fluids(void)
{
  run_em_coupling_case(2, 1, 2, false);
}

static void
test_em_coupling_3x_p1_one_fluid(void)
{
  run_em_coupling_case(3, 1, 1, false);
}

static void
test_em_coupling_3x_p1_two_fluids(void)
{
  run_em_coupling_case(3, 1, 2, false);
}

static void
test_em_coupling_3x_p1_two_fluids_static(void)
{
  run_em_coupling_case(3, 1, 2, true);
}

TEST_LIST = {
  {"pkpm_wave4_limiter_1x_p1", test_limiter_1x_p1},
  {"pkpm_wave4_limiter_1x_p2", test_limiter_1x_p2},
  {"pkpm_wave4_limiter_2x_p1", test_limiter_2x_p1},
  {"pkpm_wave4_limiter_3x_p1", test_limiter_3x_p1},
  {"pkpm_wave4_em_1x_p1_one_fluid", test_em_coupling_1x_p1_one_fluid},
  {"pkpm_wave4_em_1x_p1_two_fluids", test_em_coupling_1x_p1_two_fluids},
  {"pkpm_wave4_em_1x_p2_one_fluid", test_em_coupling_1x_p2_one_fluid},
  {"pkpm_wave4_em_1x_p2_two_fluids", test_em_coupling_1x_p2_two_fluids},
  {"pkpm_wave4_em_2x_p1_one_fluid", test_em_coupling_2x_p1_one_fluid},
  {"pkpm_wave4_em_2x_p1_two_fluids", test_em_coupling_2x_p1_two_fluids},
  {"pkpm_wave4_em_3x_p1_one_fluid", test_em_coupling_3x_p1_one_fluid},
  {"pkpm_wave4_em_3x_p1_two_fluids", test_em_coupling_3x_p1_two_fluids},
  {"pkpm_wave4_em_3x_p1_two_fluids_static", test_em_coupling_3x_p1_two_fluids_static},
  {NULL, NULL}
};
