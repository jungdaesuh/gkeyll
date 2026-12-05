// Wave 5-D unit test: zero-stack non-RDC fast paths for fluid-EM coupling,
// fluid vars (including 3x p1 WHT inverse), cross-BGK primitive moments, and
// FEM Poisson solution transfer (1x/2x across all periodicity combinations).

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_calc_fluid_em_coupling.h>
#include <gkyl_dg_calc_fluid_em_coupling_priv.h>
#include <gkyl_dg_calc_fluid_vars.h>
#include <gkyl_dg_calc_fluid_vars_priv.h>
#include <gkyl_fem_poisson.h>
#include <gkyl_fem_poisson_priv.h>
#include <gkyl_prim_bgk_cross_calc.h>
#include <gkyl_prim_bgk_cross_calc_priv.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_euler.h>

#define CHECK(cond)                                                                            \
  do {                                                                                         \
    if (!(cond)) {                                                                             \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                          \
      return 1;                                                                                \
    }                                                                                          \
  } while (0)

static double
rel_l2_rng(const struct gkyl_array *a, const struct gkyl_array *b, const struct gkyl_range *rng)
{
  double err = 0.0, norm = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, rng);
  while (gkyl_range_iter_next(&iter)) {
    long idx = gkyl_range_idx(rng, iter.idx);
    const double *pa = gkyl_array_cfetch(a, idx);
    const double *pb = gkyl_array_cfetch(b, idx);
    for (size_t k = 0; k < a->ncomp; ++k) {
      double d = pa[k] - pb[k];
      err += d * d;
      norm += pb[k] * pb[k];
    }
  }
  return norm > 0.0 ? sqrt(err / norm) : sqrt(err);
}

#ifdef GKYL_HAVE_CUDA
static int
check_em_coupling_dispatch(void)
{
  CHECK(gkyl_dg_calc_fluid_em_coupling_has_fast_cu(1, 1, 1));
  CHECK(gkyl_dg_calc_fluid_em_coupling_has_fast_cu(1, 1, 2));
  CHECK(gkyl_dg_calc_fluid_em_coupling_has_fast_cu(1, 2, 2));
  CHECK(gkyl_dg_calc_fluid_em_coupling_has_fast_cu(2, 1, 2));
  CHECK(gkyl_dg_calc_fluid_em_coupling_has_fast_cu(3, 1, 1));
  CHECK(!gkyl_dg_calc_fluid_em_coupling_has_fast_cu(3, 1, 2));
  CHECK(!gkyl_dg_calc_fluid_em_coupling_has_fast_cu(1, 3, 1));
  CHECK(!gkyl_dg_calc_fluid_em_coupling_has_fast_cu(2, 2, 1));
  CHECK(!gkyl_dg_calc_fluid_em_coupling_has_fast_cu(4, 1, 1));
  CHECK(!gkyl_dg_calc_fluid_em_coupling_has_fast_cu(1, 1, 3));
  return 0;
}

static int
check_fluid_vars_dispatch(void)
{
  CHECK(gkyl_dg_calc_fluid_vars_has_fast_cu(1, 1));
  CHECK(gkyl_dg_calc_fluid_vars_has_fast_cu(1, 2));
  CHECK(gkyl_dg_calc_fluid_vars_has_fast_cu(2, 1));
  CHECK(gkyl_dg_calc_fluid_vars_has_fast_cu(3, 1));
  CHECK(!gkyl_dg_calc_fluid_vars_has_fast_cu(2, 2));
  CHECK(!gkyl_dg_calc_fluid_vars_has_fast_cu(3, 2));
  CHECK(!gkyl_dg_calc_fluid_vars_has_fast_cu(1, 3));
  CHECK(!gkyl_dg_calc_fluid_vars_has_fast_cu(0, 1));
  return 0;
}

static int
check_prim_bgk_dispatch(void)
{
  CHECK(gkyl_prim_bgk_cross_calc_has_fast_cu(1, 1, GKYL_BASIS_MODAL_SERENDIPITY));
  CHECK(gkyl_prim_bgk_cross_calc_has_fast_cu(1, 2, GKYL_BASIS_MODAL_SERENDIPITY));
  CHECK(gkyl_prim_bgk_cross_calc_has_fast_cu(2, 1, GKYL_BASIS_MODAL_SERENDIPITY));
  CHECK(gkyl_prim_bgk_cross_calc_has_fast_cu(2, 2, GKYL_BASIS_MODAL_SERENDIPITY));
  CHECK(gkyl_prim_bgk_cross_calc_has_fast_cu(3, 1, GKYL_BASIS_MODAL_SERENDIPITY));
  CHECK(!gkyl_prim_bgk_cross_calc_has_fast_cu(3, 2, GKYL_BASIS_MODAL_SERENDIPITY));
  CHECK(!gkyl_prim_bgk_cross_calc_has_fast_cu(1, 1, GKYL_BASIS_MODAL_TENSOR));
  CHECK(!gkyl_prim_bgk_cross_calc_has_fast_cu(4, 1, GKYL_BASIS_MODAL_SERENDIPITY));
  return 0;
}

static int
check_fem_poisson_dispatch(void)
{
  CHECK(gkyl_fem_poisson_has_fast_sol_cu(1, 1, GKYL_BASIS_MODAL_SERENDIPITY));
  CHECK(gkyl_fem_poisson_has_fast_sol_cu(2, 1, GKYL_BASIS_MODAL_SERENDIPITY));
  CHECK(!gkyl_fem_poisson_has_fast_sol_cu(2, 2, GKYL_BASIS_MODAL_SERENDIPITY));
  CHECK(!gkyl_fem_poisson_has_fast_sol_cu(3, 1, GKYL_BASIS_MODAL_SERENDIPITY));
  CHECK(!gkyl_fem_poisson_has_fast_sol_cu(1, 1, GKYL_BASIS_MODAL_TENSOR));
  return 0;
}

static int
check_empty_ranges(void)
{
  struct gkyl_dg_calc_fluid_em_coupling up;
  memset(&up, 0, sizeof(up));
  up.mem_range.volume = 0;
  up.cdim = 1;
  up.poly_order = 1;
  up.b_type = GKYL_BASIS_MODAL_SERENDIPITY;
  up.num_fluids = 2;

  struct gkyl_array *a = gkyl_array_new(GKYL_DOUBLE, 1, 1);
  struct gkyl_array *b = gkyl_array_new(GKYL_DOUBLE, 1, 1);
  const struct gkyl_array *in[GKYL_MAX_SPECIES] = {a, a};
  struct gkyl_array *out[GKYL_MAX_SPECIES] = {b, b};

  CHECK(gkyl_dg_calc_fluid_em_coupling_set_fast_cu(&up, 1.0, in, a, a, out, b));
  CHECK(gkyl_dg_calc_fluid_em_coupling_copy_fast_cu(&up, out, b));

  struct gkyl_dg_calc_fluid_vars vup;
  memset(&vup, 0, sizeof(vup));
  vup.cdim = 1;
  vup.poly_order = 1;
  vup.b_type = GKYL_BASIS_MODAL_SERENDIPITY;
  CHECK(gkyl_dg_calc_fluid_vars_set_fast_cu(&vup, a, b, a, b));
  CHECK(gkyl_dg_calc_fluid_vars_copy_fast_cu(&vup, a, b));

  struct gkyl_range empty;
  memset(&empty, 0, sizeof(empty));
  empty.volume = 0;
  CHECK(gkyl_dg_calc_fluid_vars_pressure_fast_cu(&vup, &empty, a, a, b, b));
  CHECK(gkyl_dg_calc_fluid_vars_ke_fast_cu(&vup, &empty, a, a, b));
  CHECK(gkyl_dg_calc_fluid_vars_source_fast_cu(&vup, &empty, a, a, b));
  CHECK(gkyl_dg_calc_fluid_vars_limiter_fast_cu(&vup, &empty, a));

  struct gkyl_basis basis;
  memset(&basis, 0, sizeof(basis));
  basis.ndim = 1;
  basis.poly_order = 1;
  basis.b_type = GKYL_BASIS_MODAL_SERENDIPITY;
  CHECK(gkyl_prim_bgk_cross_calc_advance_fast_cu(basis, 2, a, 1.0, a, 1.0, a, &empty, b));

  gkyl_array_release(a);
  gkyl_array_release(b);
  return 0;
}

static int
check_prim_bgk_parity(void)
{
  struct gkyl_basis cbasis;
  gkyl_cart_modal_serendip(&cbasis, 1, 1);
  struct gkyl_range range;
  gkyl_range_init(&range, 1, (int[]){1}, (int[]){8});

  struct gkyl_array *m0d = gkyl_array_new(GKYL_DOUBLE, cbasis.num_basis, range.volume);
  struct gkyl_array *self = gkyl_array_new(GKYL_DOUBLE, 3 * cbasis.num_basis, range.volume);
  struct gkyl_array *other = gkyl_array_new(GKYL_DOUBLE, 3 * cbasis.num_basis, range.volume);
  struct gkyl_array *out_cpu = gkyl_array_new(GKYL_DOUBLE, 3 * cbasis.num_basis, range.volume);
  struct gkyl_array *out_gpu = gkyl_array_new(GKYL_DOUBLE, 3 * cbasis.num_basis, range.volume);

  for (int i = 0; i < range.volume; ++i) {
    double *d = gkyl_array_fetch(m0d, i);
    for (int k = 0; k < cbasis.num_basis; ++k) {
      d[k] = 0.1 + 0.01 * (k + 1) * (i + 1);
    }
    double *s = gkyl_array_fetch(self, i);
    double *o = gkyl_array_fetch(other, i);
    for (int k = 0; k < 3 * cbasis.num_basis; ++k) {
      s[k] = 0.2 + 0.001 * (1 + k) * (1 + i);
      o[k] = 0.3 - 0.002 * (1 + k) * (1 + i);
    }
  }

  gkyl_prim_bgk_cross_calc_advance(cbasis, 3, m0d, 1.0, self, 2.0, other, &range, out_cpu);

  struct gkyl_array *self_cu = gkyl_array_cu_dev_new(GKYL_DOUBLE, 3 * cbasis.num_basis, range.volume);
  struct gkyl_array *other_cu = gkyl_array_cu_dev_new(GKYL_DOUBLE, 3 * cbasis.num_basis, range.volume);
  struct gkyl_array *m0d_cu = gkyl_array_cu_dev_new(GKYL_DOUBLE, cbasis.num_basis, range.volume);
  struct gkyl_array *out_cu = gkyl_array_cu_dev_new(GKYL_DOUBLE, 3 * cbasis.num_basis, range.volume);
  gkyl_array_copy(self_cu, self);
  gkyl_array_copy(other_cu, other);
  gkyl_array_copy(m0d_cu, m0d);
  gkyl_array_clear(out_cu, 0.0);

  gkyl_prim_bgk_cross_calc_advance_cu(cbasis, 3, m0d_cu, 1.0, self_cu, 2.0, other_cu, &range, out_cu);
  gkyl_array_copy(out_gpu, out_cu);
  CHECK(rel_l2_rng(out_gpu, out_cpu, &range) < 1e-12);

  gkyl_array_release(m0d);
  gkyl_array_release(self);
  gkyl_array_release(other);
  gkyl_array_release(out_cpu);
  gkyl_array_release(out_gpu);
  gkyl_array_release(self_cu);
  gkyl_array_release(other_cu);
  gkyl_array_release(m0d_cu);
  gkyl_array_release(out_cu);
  return 0;
}

static int
check_fluid_vars_parity_one(int cdim, int poly_order)
{
  double lo[3] = {0.0, 0.0, 0.0}, hi[3] = {1.0, 1.0, 1.0};
  int cells[3] = {3, 3, 3}, ghost[3] = {1, 1, 1};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lo, hi, cells);
  struct gkyl_range rng, rng_ext;
  gkyl_create_grid_ranges(&grid, ghost, &rng_ext, &rng);

  struct gkyl_basis cb;
  gkyl_cart_modal_serendip(&cb, cdim, poly_order);
  const int nc = cb.num_basis;
  const int nsurf = nc / (poly_order + 1);

  struct gkyl_wv_eqn *wv_h = gkyl_wv_euler_new(5.0 / 3.0, false);
  struct gkyl_wv_eqn *wv_d = gkyl_wv_euler_new(5.0 / 3.0, true);
  struct gkyl_wave_geom *wg_h = gkyl_wave_geom_new(&grid, &rng_ext, 0, 0, false);
  struct gkyl_wave_geom *wg_d = gkyl_wave_geom_new(&grid, &rng_ext, 0, 0, true);

  gkyl_dg_calc_fluid_vars *up_h = gkyl_dg_calc_fluid_vars_new(wv_h, wg_h, &cb, &rng, 0.0, false);
  gkyl_dg_calc_fluid_vars *up_d = gkyl_dg_calc_fluid_vars_new(wv_d, wg_d, &cb, &rng, 0.0, true);

  struct gkyl_array *fl_h = gkyl_array_new(GKYL_DOUBLE, 5 * nc, rng_ext.volume);
  struct gkyl_array *acc_h = gkyl_array_new(GKYL_DOUBLE, 3 * nc, rng_ext.volume);
  gkyl_array_clear(fl_h, 0.0);
  gkyl_array_clear(acc_h, 0.0);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &rng_ext);
  long c = 0;
  double sc = pow(2.0, 0.5 * cdim);
  while (gkyl_range_iter_next(&iter)) {
    long idx = gkyl_range_idx(&rng_ext, iter.idx);
    double *fl = gkyl_array_fetch(fl_h, idx);
    double *ac = gkyl_array_fetch(acc_h, idx);
    fl[0] = (2.0 + 0.07 * (c % 5)) * sc;
    fl[nc] = (0.3 + 0.02 * (c % 3)) * sc;
    fl[2 * nc] = (-0.2 + 0.01 * (c % 4)) * sc;
    fl[3 * nc] = (0.1 + 0.03 * (c % 5)) * sc;
    fl[4 * nc] = (4.5 + 0.09 * (c % 7)) * sc;
    for (int k = 1; k < nc; ++k) {
      fl[k] = 0.02 * k * ((c % 2) ? 1.0 : -1.0);
      fl[nc + k] = 0.01 * k;
      fl[2 * nc + k] = -0.01 * k;
      fl[3 * nc + k] = 0.005 * k;
      fl[4 * nc + k] = 0.03 * k;
    }
    for (int k = 0; k < 3 * nc; ++k) {
      ac[k] = 0.05 * sin(0.3 * (double)(c + k + 1));
    }
    c++;
  }

  struct gkyl_array *fl_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, 5 * nc, rng_ext.volume);
  struct gkyl_array *acc_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, 3 * nc, rng_ext.volume);
  gkyl_array_copy(fl_d, fl_h);
  gkyl_array_copy(acc_d, acc_h);

  struct gkyl_array *cavg_h = gkyl_array_new(GKYL_INT, 1, rng_ext.volume);
  struct gkyl_array *cavg_d = gkyl_array_cu_dev_new(GKYL_INT, 1, rng_ext.volume);
  struct gkyl_array *u_h = gkyl_array_new(GKYL_DOUBLE, 3 * nc, rng_ext.volume);
  struct gkyl_array *u_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, 3 * nc, rng_ext.volume);
  struct gkyl_array *u_g = gkyl_array_new(GKYL_DOUBLE, 3 * nc, rng_ext.volume);
  struct gkyl_array *us_h = gkyl_array_new(GKYL_DOUBLE, 2 * cdim * 3 * nsurf, rng_ext.volume);
  struct gkyl_array *us_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, 2 * cdim * 3 * nsurf, rng_ext.volume);
  struct gkyl_array *us_g = gkyl_array_new(GKYL_DOUBLE, 2 * cdim * 3 * nsurf, rng_ext.volume);
  struct gkyl_array *p_h = gkyl_array_new(GKYL_DOUBLE, nc, rng_ext.volume);
  struct gkyl_array *p_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, nc, rng_ext.volume);
  struct gkyl_array *p_g = gkyl_array_new(GKYL_DOUBLE, nc, rng_ext.volume);
  struct gkyl_array *ps_h = gkyl_array_new(GKYL_DOUBLE, 2 * cdim * nsurf, rng_ext.volume);
  struct gkyl_array *ps_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, 2 * cdim * nsurf, rng_ext.volume);
  struct gkyl_array *ke_h = gkyl_array_new(GKYL_DOUBLE, nc, rng_ext.volume);
  struct gkyl_array *ke_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, nc, rng_ext.volume);
  struct gkyl_array *ke_g = gkyl_array_new(GKYL_DOUBLE, nc, rng_ext.volume);
  struct gkyl_array *rhs_h = gkyl_array_new(GKYL_DOUBLE, 5 * nc, rng_ext.volume);
  struct gkyl_array *rhs_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, 5 * nc, rng_ext.volume);
  struct gkyl_array *rhs_g = gkyl_array_new(GKYL_DOUBLE, 5 * nc, rng_ext.volume);

  gkyl_array_clear(u_h, 0.0);
  gkyl_array_clear(u_d, 0.0);
  gkyl_array_clear(us_h, 0.0);
  gkyl_array_clear(us_d, 0.0);
  gkyl_array_clear(p_h, 0.0);
  gkyl_array_clear(p_d, 0.0);
  gkyl_array_clear(ps_h, 0.0);
  gkyl_array_clear(ps_d, 0.0);
  gkyl_array_clear(ke_h, 0.0);
  gkyl_array_clear(ke_d, 0.0);
  gkyl_array_clear(rhs_h, 0.0);
  gkyl_array_clear(rhs_d, 0.0);

  gkyl_dg_calc_fluid_vars_advance(up_h, fl_h, cavg_h, u_h, us_h);
  gkyl_dg_calc_fluid_vars_advance(up_d, fl_d, cavg_d, u_d, us_d);
  CHECK(up_d->fast_cu_used);

  gkyl_dg_calc_fluid_vars_pressure(up_h, &rng, fl_h, u_h, p_h, ps_h);
  gkyl_dg_calc_fluid_vars_pressure(up_d, &rng, fl_d, u_d, p_d, ps_d);
  gkyl_dg_calc_fluid_vars_ke(up_h, &rng, fl_h, u_h, ke_h);
  gkyl_dg_calc_fluid_vars_ke(up_d, &rng, fl_d, u_d, ke_d);
  gkyl_dg_calc_fluid_vars_source(up_h, &rng, acc_h, fl_h, rhs_h);
  gkyl_dg_calc_fluid_vars_source(up_d, &rng, acc_d, fl_d, rhs_d);

  gkyl_array_copy(u_g, u_d);
  gkyl_array_copy(us_g, us_d);
  gkyl_array_copy(p_g, p_d);
  gkyl_array_copy(ke_g, ke_d);
  gkyl_array_copy(rhs_g, rhs_d);

  CHECK(rel_l2_rng(u_g, u_h, &rng) < 1e-12);
  CHECK(rel_l2_rng(us_g, us_h, &rng) < 1e-12);
  CHECK(rel_l2_rng(p_g, p_h, &rng) < 1e-12);
  CHECK(rel_l2_rng(ke_g, ke_h, &rng) < 1e-12);
  CHECK(rel_l2_rng(rhs_g, rhs_h, &rng) < 1e-12);

  // R2-03 regression: 3x ser p1 ill-conditioned density [1, 0.95, 0, ...] with rhoux = [sqrt(8), 0, ...]
  // must match stock CPU to tight floating-point parity (< 1e-14).
  if (cdim == 3 && poly_order == 1) {
    gkyl_array_clear(fl_h, 0.0);
    struct gkyl_range_iter it2;
    gkyl_range_iter_init(&it2, &rng_ext);
    while (gkyl_range_iter_next(&it2)) {
      double *fl = gkyl_array_fetch(fl_h, gkyl_range_idx(&rng_ext, it2.idx));
      fl[0] = 1.0;
      fl[1] = 0.95;
      fl[nc] = sqrt(8.0);
      fl[4 * nc] = 4.0;
    }
    gkyl_array_copy(fl_d, fl_h);
    gkyl_array_clear(u_h, 0.0);
    gkyl_array_clear(u_d, 0.0);
    gkyl_array_clear(us_h, 0.0);
    gkyl_array_clear(us_d, 0.0);
    gkyl_dg_calc_fluid_vars_advance(up_h, fl_h, cavg_h, u_h, us_h);
    gkyl_dg_calc_fluid_vars_advance(up_d, fl_d, cavg_d, u_d, us_d);
    CHECK(up_d->fast_cu_used);
    gkyl_array_copy(u_g, u_d);
    double r203_err = rel_l2_rng(u_g, u_h, &rng);
    if (r203_err >= 1e-14) {
      fprintf(stderr, "R2-03 fluid 3x p1 ill-conditioned rel_l2=%.3e\n", r203_err);
    }
    CHECK(r203_err < 1e-14);
  }

  gkyl_dg_calc_fluid_vars_release(up_h);
  gkyl_dg_calc_fluid_vars_release(up_d);
  gkyl_wave_geom_release(wg_h);
  gkyl_wave_geom_release(wg_d);
  gkyl_wv_eqn_release(wv_h);
  gkyl_wv_eqn_release(wv_d);
  struct gkyl_array *all[] = {fl_h, acc_h, fl_d, acc_d, cavg_h, cavg_d, u_h, u_d, u_g, us_h, us_d,
                              us_g, p_h,   p_d,  p_g,   ps_h,   ps_d,   ke_h, ke_d, ke_g, rhs_h,
                              rhs_d, rhs_g};
  for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); ++i) {
    gkyl_array_release(all[i]);
  }
  return 0;
}

static int
check_fluid_em_coupling_parity_one(int cdim, int poly_order, int nf)
{
  double lo[3] = {0.0, 0.0, 0.0}, hi[3] = {1.0, 1.0, 1.0};
  int cells[3] = {3, 3, 3}, ghost[3] = {1, 1, 1};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lo, hi, cells);
  struct gkyl_range rng, rng_ext;
  gkyl_create_grid_ranges(&grid, ghost, &rng_ext, &rng);

  struct gkyl_basis cb;
  gkyl_cart_modal_serendip(&cb, cdim, poly_order);
  const int nc = cb.num_basis;

  double qbym[GKYL_MAX_SPECIES] = {-1.0, 0.5};
  gkyl_dg_calc_fluid_em_coupling *up_h =
    gkyl_dg_calc_fluid_em_coupling_new(&cb, &rng, nf, qbym, 1.0, false);
  gkyl_dg_calc_fluid_em_coupling *up_d =
    gkyl_dg_calc_fluid_em_coupling_new(&cb, &rng, nf, qbym, 1.0, true);

  struct gkyl_array *fl_h[GKYL_MAX_SPECIES] = {0}, *fl_d[GKYL_MAX_SPECIES] = {0};
  const struct gkyl_array *acc_h[GKYL_MAX_SPECIES] = {0}, *acc_d[GKYL_MAX_SPECIES] = {0};
  struct gkyl_array *acc_own_h[GKYL_MAX_SPECIES] = {0}, *acc_own_d[GKYL_MAX_SPECIES] = {0};
  for (int s = 0; s < nf; ++s) {
    fl_h[s] = gkyl_array_new(GKYL_DOUBLE, 5 * nc, rng_ext.volume);
    fl_d[s] = gkyl_array_cu_dev_new(GKYL_DOUBLE, 5 * nc, rng_ext.volume);
    acc_own_h[s] = gkyl_array_new(GKYL_DOUBLE, 3 * nc, rng_ext.volume);
    acc_own_d[s] = gkyl_array_cu_dev_new(GKYL_DOUBLE, 3 * nc, rng_ext.volume);
    for (size_t i = 0; i < fl_h[s]->size * fl_h[s]->ncomp; ++i) {
      ((double *)fl_h[s]->data)[i] = 1.0 + 0.1 * (s + 1) + 0.03 * sin(0.2 * (double)(i + 1));
    }
    for (size_t i = 0; i < acc_own_h[s]->size * acc_own_h[s]->ncomp; ++i) {
      ((double *)acc_own_h[s]->data)[i] = 0.02 * cos(0.3 * (double)(i + s + 1));
    }
    gkyl_array_copy(fl_d[s], fl_h[s]);
    gkyl_array_copy(acc_own_d[s], acc_own_h[s]);
    acc_h[s] = acc_own_h[s];
    acc_d[s] = acc_own_d[s];
  }
  struct gkyl_array *ext_h = gkyl_array_new(GKYL_DOUBLE, 6 * nc, rng_ext.volume);
  struct gkyl_array *ext_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, 6 * nc, rng_ext.volume);
  struct gkyl_array *cur_h = gkyl_array_new(GKYL_DOUBLE, 3 * nc, rng_ext.volume);
  struct gkyl_array *cur_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, 3 * nc, rng_ext.volume);
  struct gkyl_array *em_h = gkyl_array_new(GKYL_DOUBLE, 8 * nc, rng_ext.volume);
  struct gkyl_array *em_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, 8 * nc, rng_ext.volume);
  for (size_t i = 0; i < ext_h->size * ext_h->ncomp; ++i) {
    ((double *)ext_h->data)[i] = 0.04 * sin(0.4 * (double)(i + 1));
  }
  for (size_t i = 0; i < cur_h->size * cur_h->ncomp; ++i) {
    ((double *)cur_h->data)[i] = 0.01 * cos(0.5 * (double)(i + 1));
  }
  for (size_t i = 0; i < em_h->size * em_h->ncomp; ++i) {
    ((double *)em_h->data)[i] = 0.2 + 0.05 * sin(0.17 * (double)(i + 1));
  }
  gkyl_array_copy(ext_d, ext_h);
  gkyl_array_copy(cur_d, cur_h);
  gkyl_array_copy(em_d, em_h);

  gkyl_dg_calc_fluid_em_coupling_advance(up_h, 0.05, acc_h, ext_h, cur_h, fl_h, em_h);
  gkyl_dg_calc_fluid_em_coupling_advance(up_d, 0.05, acc_d, ext_d, cur_d, fl_d, em_d);
  CHECK(up_d->fast_cu_used);

  struct gkyl_array *em_g = gkyl_array_new(GKYL_DOUBLE, 8 * nc, rng_ext.volume);
  gkyl_array_copy(em_g, em_d);
  CHECK(rel_l2_rng(em_g, em_h, &rng) < 1e-12);
  for (int s = 0; s < nf; ++s) {
    struct gkyl_array *fg = gkyl_array_new(GKYL_DOUBLE, 5 * nc, rng_ext.volume);
    gkyl_array_copy(fg, fl_d[s]);
    CHECK(rel_l2_rng(fg, fl_h[s], &rng) < 1e-12);
    gkyl_array_release(fg);
  }

  gkyl_dg_calc_fluid_em_coupling_release(up_h);
  gkyl_dg_calc_fluid_em_coupling_release(up_d);
  for (int s = 0; s < nf; ++s) {
    gkyl_array_release(fl_h[s]);
    gkyl_array_release(fl_d[s]);
    gkyl_array_release(acc_own_h[s]);
    gkyl_array_release(acc_own_d[s]);
  }
  gkyl_array_release(ext_h);
  gkyl_array_release(ext_d);
  gkyl_array_release(cur_h);
  gkyl_array_release(cur_d);
  gkyl_array_release(em_h);
  gkyl_array_release(em_d);
  gkyl_array_release(em_g);
  return 0;
}

static int
check_fem_poisson_parity_one(int ndim, bool per_x, bool per_y)
{
  double lo[2] = {0.0, 0.0}, hi[2] = {2.0 * M_PI, 2.0 * M_PI};
  int cells[2] = {6, 5}, ghost[2] = {1, 1};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, ndim, lo, hi, cells);
  struct gkyl_range rng, rng_ext;
  gkyl_create_grid_ranges(&grid, ghost, &rng_ext, &rng);

  struct gkyl_basis cb;
  gkyl_cart_modal_serendip(&cb, ndim, 1);

  struct gkyl_poisson_bc bcs;
  memset(&bcs, 0, sizeof(bcs));
  bcs.lo_type[0] = per_x ? GKYL_POISSON_PERIODIC : GKYL_POISSON_DIRICHLET;
  bcs.up_type[0] = per_x ? GKYL_POISSON_PERIODIC : GKYL_POISSON_DIRICHLET;
  bcs.lo_value[0].v[0] = 0.1;
  bcs.up_value[0].v[0] = -0.2;
  if (ndim == 2) {
    bcs.lo_type[1] = per_y ? GKYL_POISSON_PERIODIC : GKYL_POISSON_DIRICHLET;
    bcs.up_type[1] = per_y ? GKYL_POISSON_PERIODIC : GKYL_POISSON_DIRICHLET;
    bcs.lo_value[1].v[0] = 0.05;
    bcs.up_value[1].v[0] = -0.15;
  }

  struct gkyl_array *eps_h = gkyl_array_new(GKYL_DOUBLE, cb.num_basis, rng_ext.volume);
  struct gkyl_array *eps_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, cb.num_basis, rng_ext.volume);
  gkyl_array_clear(eps_h, 0.0);
  double eps0 = pow(2.0, 0.5 * ndim);
  for (size_t i = 0; i < eps_h->size; ++i) {
    ((double *)gkyl_array_fetch(eps_h, i))[0] = eps0;
  }
  gkyl_array_copy(eps_d, eps_h);

  gkyl_fem_poisson *up_h = gkyl_fem_poisson_new(&rng, &grid, cb, &bcs, 0, eps_h, 0, true, false);
  gkyl_fem_poisson *up_d = gkyl_fem_poisson_new(&rng, &grid, cb, &bcs, 0, eps_d, 0, true, true);

  struct gkyl_array *rho_h = gkyl_array_new(GKYL_DOUBLE, cb.num_basis, rng_ext.volume);
  struct gkyl_array *rho_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, cb.num_basis, rng_ext.volume);
  gkyl_array_clear(rho_h, 0.0);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &rng);
  long c = 0;
  while (gkyl_range_iter_next(&iter)) {
    long idx = gkyl_range_idx(&rng, iter.idx);
    double *r = gkyl_array_fetch(rho_h, idx);
    for (int k = 0; k < cb.num_basis; ++k) {
      r[k] = sin(0.7 * (double)(c + 1) + 0.5 * (double)k);
    }
    c++;
  }
  gkyl_array_copy(rho_d, rho_h);

  struct gkyl_array *phi_h = gkyl_array_new(GKYL_DOUBLE, cb.num_basis, rng_ext.volume);
  struct gkyl_array *phi_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, cb.num_basis, rng_ext.volume);
  struct gkyl_array *phi_g = gkyl_array_new(GKYL_DOUBLE, cb.num_basis, rng_ext.volume);
  gkyl_array_clear(phi_h, 0.0);
  gkyl_array_clear(phi_d, 0.0);

  gkyl_fem_poisson_set_rhs(up_h, rho_h, 0);
  gkyl_fem_poisson_solve(up_h, phi_h);
  gkyl_fem_poisson_set_rhs(up_d, rho_d, 0);
  gkyl_fem_poisson_solve(up_d, phi_d);
  gkyl_array_copy(phi_g, phi_d);

  double err = rel_l2_rng(phi_g, phi_h, &rng);
  if (err >= 1e-12) {
    fprintf(stderr, "fem_poisson %dx per=(%d,%d) rel_l2=%.3e\n", ndim, per_x, per_y, err);
  }
  CHECK(err < 1e-12);

  gkyl_fem_poisson_release(up_h);
  gkyl_fem_poisson_release(up_d);
  gkyl_array_release(eps_h);
  gkyl_array_release(eps_d);
  gkyl_array_release(rho_h);
  gkyl_array_release(rho_d);
  gkyl_array_release(phi_h);
  gkyl_array_release(phi_d);
  gkyl_array_release(phi_g);
  return 0;
}
#endif

// Regression for R3-05: 64-bit FEM Poisson node counts & l2g (46341^2 > INT_MAX) and
// non-unit solve_range origins (lower={2}, upper={4} in 1x; lower={2,2}, upper={4,5} in 2x).
static int
check_fem_poisson_64bit_and_nonunit(bool use_gpu)
{
  // 1. 64-bit node count and local-to-global overflow regression (46341^2 = 2147488281 > INT_MAX).
  int big_cells[2] = {46341, 46341};
  bool per2[2] = {true, true};
  long nglob = gkyl_fem_poisson_global_num_nodes(
    2, 1, GKYL_BASIS_MODAL_SERENDIPITY, big_cells, per2
  );
  CHECK(nglob == 2147488281L);
  int idx_last[2] = {46340, 46340};
  long gidx[4] = {0};
  fem_poisson_local_to_global_2x_ser_p1_upx_periodicx_upy_periodicy(big_cells, idx_last, gidx);
  CHECK(gidx[0] == 2147488280L);
  CHECK(gidx[1] == 46340L);
  CHECK(gidx[2] == 2147441940L);
  CHECK(gidx[3] == 0L);

  // 2. Non-unit solve_range (lower=2..upper=4 in 1x periodic, lower={2,2}..upper={4,5} in 2x periodic).
  for (int ndim = 1; ndim <= 2; ++ndim) {
    double lo[2] = {0.0, 0.0}, hi[2] = {2.0 * M_PI, 2.0 * M_PI};
    int cells_ref[2] = {3, 4};
    int cells_big[2] = {6, 7};
    int ghost[2] = {1, 1};
    struct gkyl_rect_grid grid_ref, grid_big;
    gkyl_rect_grid_init(&grid_ref, ndim, lo, hi, cells_ref);
    gkyl_rect_grid_init(&grid_big, ndim, lo, hi, cells_big);

    struct gkyl_range rng_ref, rng_ref_ext, rng_big, rng_big_ext, sub_rng;
    gkyl_create_grid_ranges(&grid_ref, ghost, &rng_ref_ext, &rng_ref);
    gkyl_create_grid_ranges(&grid_big, ghost, &rng_big_ext, &rng_big);
    int slo[2] = {2, 2}, shi[2] = {4, 5};
    gkyl_sub_range_init(&sub_rng, &rng_big_ext, slo, shi);

    struct gkyl_basis cb;
    gkyl_cart_modal_serendip(&cb, ndim, 1);

    struct gkyl_poisson_bc bcs = {0};
    for (int d = 0; d < ndim; ++d) {
      bcs.lo_type[d] = GKYL_POISSON_PERIODIC;
      bcs.up_type[d] = GKYL_POISSON_PERIODIC;
    }

    struct gkyl_array *eps_ref = gkyl_array_new(GKYL_DOUBLE, cb.num_basis, rng_ref_ext.volume);
    struct gkyl_array *eps_sub = gkyl_array_new(GKYL_DOUBLE, cb.num_basis, rng_big_ext.volume);
    gkyl_array_clear(eps_ref, 0.0);
    gkyl_array_clear(eps_sub, 0.0);
    double eps0 = pow(2.0, 0.5 * ndim);
    for (size_t i = 0; i < eps_ref->size; ++i) {
      ((double *)gkyl_array_fetch(eps_ref, i))[0] = eps0;
    }
    for (size_t i = 0; i < eps_sub->size; ++i) {
      ((double *)gkyl_array_fetch(eps_sub, i))[0] = eps0;
    }

    struct gkyl_array *rho_ref = gkyl_array_new(GKYL_DOUBLE, cb.num_basis, rng_ref_ext.volume);
    struct gkyl_array *rho_sub = gkyl_array_new(GKYL_DOUBLE, cb.num_basis, rng_big_ext.volume);
    gkyl_array_clear(rho_ref, 0.0);
    gkyl_array_clear(rho_sub, 0.0);
    struct gkyl_range_iter it;
    gkyl_range_iter_init(&it, &rng_ref);
    while (gkyl_range_iter_next(&it)) {
      int idx_s[2] = {it.idx[0] + 1, it.idx[1] + 1};
      long lref = gkyl_range_idx(&rng_ref, it.idx);
      long lsub = gkyl_range_idx(&sub_rng, idx_s);
      double *pr = gkyl_array_fetch(rho_ref, lref);
      double *ps = gkyl_array_fetch(rho_sub, lsub);
      double val = sin(2.0 * M_PI * (it.idx[0] - 0.5) / 3.0) +
                   (ndim == 2 ? 0.5 * cos(2.0 * M_PI * (it.idx[1] - 0.5) / 4.0) : 0.0);
      pr[0] = val;
      ps[0] = val;
    }

    // Solve reference (lower=1) on CPU.
    struct gkyl_rect_grid grid_sub_dx;
    double hi_sub[2] = {3.0 * grid_big.dx[0], 4.0 * grid_big.dx[1]};
    gkyl_rect_grid_init(&grid_sub_dx, ndim, lo, hi_sub, cells_ref);
    gkyl_fem_poisson *up_ref = gkyl_fem_poisson_new(
      &rng_ref, &grid_sub_dx, cb, &bcs, NULL, eps_ref, NULL, true, false
    );
    struct gkyl_array *phi_ref = gkyl_array_new(GKYL_DOUBLE, cb.num_basis, rng_ref_ext.volume);
    gkyl_array_clear(phi_ref, 0.0);
    gkyl_fem_poisson_set_rhs(up_ref, rho_ref, NULL);
    gkyl_fem_poisson_solve(up_ref, phi_ref);

    // Solve non-unit sub_rng (lower=2) on CPU or GPU.
    struct gkyl_array *phi_sub_h = gkyl_array_new(GKYL_DOUBLE, cb.num_basis, rng_big_ext.volume);
    gkyl_array_clear(phi_sub_h, 0.0);
#ifdef GKYL_HAVE_CUDA
    if (use_gpu) {
      struct gkyl_array *eps_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, cb.num_basis, rng_big_ext.volume);
      struct gkyl_array *rho_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, cb.num_basis, rng_big_ext.volume);
      struct gkyl_array *phi_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, cb.num_basis, rng_big_ext.volume);
      gkyl_array_copy(eps_d, eps_sub);
      gkyl_array_copy(rho_d, rho_sub);
      gkyl_array_clear(phi_d, 0.0);
      gkyl_fem_poisson *up_sub = gkyl_fem_poisson_new(
        &sub_rng, &grid_big, cb, &bcs, NULL, eps_d, NULL, true, true
      );
      gkyl_fem_poisson_set_rhs(up_sub, rho_d, NULL);
      gkyl_fem_poisson_solve(up_sub, phi_d);
      gkyl_array_copy(phi_sub_h, phi_d);
      gkyl_fem_poisson_release(up_sub);
      gkyl_array_release(eps_d);
      gkyl_array_release(rho_d);
      gkyl_array_release(phi_d);
    } else
#endif
    {
      (void)use_gpu;
      gkyl_fem_poisson *up_sub = gkyl_fem_poisson_new(
        &sub_rng, &grid_big, cb, &bcs, NULL, eps_sub, NULL, true, false
      );
      gkyl_fem_poisson_set_rhs(up_sub, rho_sub, NULL);
      gkyl_fem_poisson_solve(up_sub, phi_sub_h);
      gkyl_fem_poisson_release(up_sub);
    }

    double num = 0.0, den = 0.0;
    gkyl_range_iter_init(&it, &rng_ref);
    while (gkyl_range_iter_next(&it)) {
      int idx_s[2] = {it.idx[0] + 1, it.idx[1] + 1};
      const double *pr = gkyl_array_cfetch(phi_ref, gkyl_range_idx(&rng_ref, it.idx));
      const double *ps = gkyl_array_cfetch(phi_sub_h, gkyl_range_idx(&sub_rng, idx_s));
      for (int k = 0; k < cb.num_basis; ++k) {
        double d = ps[k] - pr[k];
        num += d * d;
        den += pr[k] * pr[k];
      }
    }
    double err = den > 0.0 ? sqrt(num / den) : sqrt(num);
    if (err >= 1e-12) {
      fprintf(stderr, "fem_poisson nonunit %dx gpu=%d rel_l2=%.3e\n", ndim, (int)use_gpu, err);
    }
    CHECK(err < 1e-12);

    gkyl_fem_poisson_release(up_ref);
    gkyl_array_release(eps_ref);
    gkyl_array_release(eps_sub);
    gkyl_array_release(rho_ref);
    gkyl_array_release(rho_sub);
    gkyl_array_release(phi_ref);
    gkyl_array_release(phi_sub_h);
  }
  return 0;
}

// Regression for R4-01: singleton non-periodic axes must enforce BOTH lower and upper BCs
// across 1D p=1/p=2, 1D Dirichlet+Neumann, and 2D (singleton x, singleton y, and 1x3 / 3x1)
// on both CPU and GPU.
static int
check_fem_poisson_singleton_bcs(bool use_gpu)
{
  // 1. 1D p=1 singleton: Dirichlet lo=1, up=9, eps=1, rho=0 -> phi(x) = 1 + 8*(x-x0)/dx.
  for (int po = 1; po <= 2; ++po) {
    struct gkyl_rect_grid grid;
    double lo[1] = {0.0}, hi[1] = {1.0};
    int cells[1] = {1}, ghost[1] = {1};
    gkyl_rect_grid_init(&grid, 1, lo, hi, cells);
    struct gkyl_range rng, rng_ext;
    gkyl_create_grid_ranges(&grid, ghost, &rng_ext, &rng);
    struct gkyl_basis cb;
    gkyl_cart_modal_serendip(&cb, 1, po);

    struct gkyl_poisson_bc bcs;
    memset(&bcs, 0, sizeof(bcs));
    bcs.lo_type[0] = GKYL_POISSON_DIRICHLET;
    bcs.up_type[0] = GKYL_POISSON_DIRICHLET;
    bcs.lo_value[0].v[0] = 1.0;
    bcs.up_value[0].v[0] = 9.0;

    struct gkyl_array *eps = gkyl_array_new(GKYL_DOUBLE, cb.num_basis, rng_ext.volume);
    struct gkyl_array *rho = gkyl_array_new(GKYL_DOUBLE, cb.num_basis, rng_ext.volume);
    struct gkyl_array *phi_h = gkyl_array_new(GKYL_DOUBLE, cb.num_basis, rng_ext.volume);
    gkyl_array_clear(eps, 0.0);
    gkyl_array_clear(rho, 0.0);
    gkyl_array_clear(phi_h, 0.0);
    ((double *)gkyl_array_fetch(eps, gkyl_range_idx(&rng, (int[]){1})))[0] = sqrt(2.0);

#ifdef GKYL_HAVE_CUDA
    if (use_gpu) {
      struct gkyl_array *eps_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, cb.num_basis, rng_ext.volume);
      struct gkyl_array *rho_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, cb.num_basis, rng_ext.volume);
      struct gkyl_array *phi_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, cb.num_basis, rng_ext.volume);
      gkyl_array_copy(eps_d, eps);
      gkyl_array_copy(rho_d, rho);
      gkyl_array_clear(phi_d, 0.0);
      gkyl_fem_poisson *up =
        gkyl_fem_poisson_new(&rng, &grid, cb, &bcs, NULL, eps_d, NULL, true, true);
      gkyl_fem_poisson_set_rhs(up, rho_d, NULL);
      gkyl_fem_poisson_solve(up, phi_d);
      gkyl_array_copy(phi_h, phi_d);
      gkyl_fem_poisson_release(up);
      gkyl_array_release(eps_d);
      gkyl_array_release(rho_d);
      gkyl_array_release(phi_d);
    } else
#endif
    {
      (void)use_gpu;
      gkyl_fem_poisson *up =
        gkyl_fem_poisson_new(&rng, &grid, cb, &bcs, NULL, eps, NULL, true, false);
      gkyl_fem_poisson_set_rhs(up, rho, NULL);
      gkyl_fem_poisson_solve(up, phi_h);
      gkyl_fem_poisson_release(up);
    }

    const double *p = gkyl_array_cfetch(phi_h, gkyl_range_idx(&rng, (int[]){1}));
    double xl[1] = {-1.0}, xm[1] = {0.0}, xu[1] = {1.0};
    double v_lo = cb.eval_expand(xl, p);
    double v_mid = cb.eval_expand(xm, p);
    double v_up = cb.eval_expand(xu, p);
    if (fabs(v_lo - 1.0) >= 1e-12 || fabs(v_mid - 5.0) >= 1e-12 || fabs(v_up - 9.0) >= 1e-12) {
      fprintf(
        stderr, "fem_poisson singleton 1x p%d gpu=%d got (%.12f, %.12f, %.12f)\n", po,
        (int)use_gpu, v_lo, v_mid, v_up
      );
    }
    CHECK(fabs(v_lo - 1.0) < 1e-12);
    CHECK(fabs(v_mid - 5.0) < 1e-12);
    CHECK(fabs(v_up - 9.0) < 1e-12);

    gkyl_array_release(eps);
    gkyl_array_release(rho);
    gkyl_array_release(phi_h);
  }

  // 2. 1D p=1 singleton: Dirichlet lo=2.0, Neumann up bcVals[5]=3.0 (eps=1, rho=0).
  //    In Gkeyll's consteps Neumann stencil, 0.5*(phi_up - phi_lo) = bcVals[5] -> phi_up = 2 + 2*3 = 8.0
  //    (whereas ignoring the upper BC yields phi_up = 2.0).
  {
    struct gkyl_rect_grid grid;
    double lo[1] = {0.0}, hi[1] = {1.0};
    int cells[1] = {1}, ghost[1] = {1};
    gkyl_rect_grid_init(&grid, 1, lo, hi, cells);
    struct gkyl_range rng, rng_ext;
    gkyl_create_grid_ranges(&grid, ghost, &rng_ext, &rng);
    struct gkyl_basis cb;
    gkyl_cart_modal_serendip(&cb, 1, 1);

    struct gkyl_poisson_bc bcs;
    memset(&bcs, 0, sizeof(bcs));
    bcs.lo_type[0] = GKYL_POISSON_DIRICHLET;
    bcs.up_type[0] = GKYL_POISSON_NEUMANN;
    bcs.lo_value[0].v[0] = 2.0;
    bcs.up_value[0].v[0] = 3.0;

    struct gkyl_array *eps = gkyl_array_new(GKYL_DOUBLE, cb.num_basis, rng_ext.volume);
    struct gkyl_array *rho = gkyl_array_new(GKYL_DOUBLE, cb.num_basis, rng_ext.volume);
    struct gkyl_array *phi_h = gkyl_array_new(GKYL_DOUBLE, cb.num_basis, rng_ext.volume);
    gkyl_array_clear(eps, 0.0);
    gkyl_array_clear(rho, 0.0);
    gkyl_array_clear(phi_h, 0.0);
    ((double *)gkyl_array_fetch(eps, gkyl_range_idx(&rng, (int[]){1})))[0] = sqrt(2.0);

#ifdef GKYL_HAVE_CUDA
    if (use_gpu) {
      struct gkyl_array *eps_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, cb.num_basis, rng_ext.volume);
      struct gkyl_array *rho_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, cb.num_basis, rng_ext.volume);
      struct gkyl_array *phi_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, cb.num_basis, rng_ext.volume);
      gkyl_array_copy(eps_d, eps);
      gkyl_array_copy(rho_d, rho);
      gkyl_array_clear(phi_d, 0.0);
      gkyl_fem_poisson *up =
        gkyl_fem_poisson_new(&rng, &grid, cb, &bcs, NULL, eps_d, NULL, true, true);
      gkyl_fem_poisson_set_rhs(up, rho_d, NULL);
      gkyl_fem_poisson_solve(up, phi_d);
      gkyl_array_copy(phi_h, phi_d);
      gkyl_fem_poisson_release(up);
      gkyl_array_release(eps_d);
      gkyl_array_release(rho_d);
      gkyl_array_release(phi_d);
    } else
#endif
    {
      gkyl_fem_poisson *up =
        gkyl_fem_poisson_new(&rng, &grid, cb, &bcs, NULL, eps, NULL, true, false);
      gkyl_fem_poisson_set_rhs(up, rho, NULL);
      gkyl_fem_poisson_solve(up, phi_h);
      gkyl_fem_poisson_release(up);
    }

    const double *p = gkyl_array_cfetch(phi_h, gkyl_range_idx(&rng, (int[]){1}));
    double xl[1] = {-1.0}, xu[1] = {1.0};
    double v_lo = cb.eval_expand(xl, p);
    double v_up = cb.eval_expand(xu, p);
    CHECK(fabs(v_lo - 2.0) < 1e-12);
    CHECK(fabs(v_up - 8.0) < 1e-12);

    gkyl_array_release(eps);
    gkyl_array_release(rho);
    gkyl_array_release(phi_h);
  }

  // 3. 2D p=1 singleton cases:
  //    (a) 1x1 x=Dirichlet(1,9), y=Periodic
  //    (b) 1x1 x=Periodic, y=Dirichlet(2,6)
  //    (c) 1x3 x=Dirichlet(1,9), y=Dirichlet(5,5) or y=Periodic
  struct {
    int nx, ny;
    bool per_x, per_y;
    double lo_val, up_val;
  } cases2d[3] = {
    {1, 1, false, true, 1.0, 9.0},
    {1, 1, true, false, 2.0, 6.0},
    {1, 3, false, true, 1.0, 9.0},
  };
  for (int ci = 0; ci < 3; ++ci) {
    struct gkyl_rect_grid grid;
    double lo[2] = {0.0, 0.0}, hi[2] = {1.0, 1.0};
    int cells[2] = {cases2d[ci].nx, cases2d[ci].ny}, ghost[2] = {1, 1};
    gkyl_rect_grid_init(&grid, 2, lo, hi, cells);
    struct gkyl_range rng, rng_ext;
    gkyl_create_grid_ranges(&grid, ghost, &rng_ext, &rng);
    struct gkyl_basis cb;
    gkyl_cart_modal_serendip(&cb, 2, 1);

    struct gkyl_poisson_bc bcs;
    memset(&bcs, 0, sizeof(bcs));
    if (cases2d[ci].per_x) {
      bcs.lo_type[0] = GKYL_POISSON_PERIODIC;
      bcs.up_type[0] = GKYL_POISSON_PERIODIC;
    } else {
      bcs.lo_type[0] = GKYL_POISSON_DIRICHLET;
      bcs.up_type[0] = GKYL_POISSON_DIRICHLET;
      bcs.lo_value[0].v[0] = cases2d[ci].lo_val;
      bcs.up_value[0].v[0] = cases2d[ci].up_val;
    }
    if (cases2d[ci].per_y) {
      bcs.lo_type[1] = GKYL_POISSON_PERIODIC;
      bcs.up_type[1] = GKYL_POISSON_PERIODIC;
    } else {
      bcs.lo_type[1] = GKYL_POISSON_DIRICHLET;
      bcs.up_type[1] = GKYL_POISSON_DIRICHLET;
      bcs.lo_value[1].v[0] = cases2d[ci].lo_val;
      bcs.up_value[1].v[0] = cases2d[ci].up_val;
    }

    struct gkyl_array *eps = gkyl_array_new(GKYL_DOUBLE, cb.num_basis, rng_ext.volume);
    struct gkyl_array *rho = gkyl_array_new(GKYL_DOUBLE, cb.num_basis, rng_ext.volume);
    struct gkyl_array *phi_h = gkyl_array_new(GKYL_DOUBLE, cb.num_basis, rng_ext.volume);
    gkyl_array_clear(eps, 0.0);
    gkyl_array_clear(rho, 0.0);
    gkyl_array_clear(phi_h, 0.0);
    struct gkyl_range_iter it;
    gkyl_range_iter_init(&it, &rng);
    while (gkyl_range_iter_next(&it)) {
      ((double *)gkyl_array_fetch(eps, gkyl_range_idx(&rng, it.idx)))[0] = 2.0;
    }

#ifdef GKYL_HAVE_CUDA
    if (use_gpu) {
      struct gkyl_array *eps_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, cb.num_basis, rng_ext.volume);
      struct gkyl_array *rho_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, cb.num_basis, rng_ext.volume);
      struct gkyl_array *phi_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, cb.num_basis, rng_ext.volume);
      gkyl_array_copy(eps_d, eps);
      gkyl_array_copy(rho_d, rho);
      gkyl_array_clear(phi_d, 0.0);
      gkyl_fem_poisson *up =
        gkyl_fem_poisson_new(&rng, &grid, cb, &bcs, NULL, eps_d, NULL, true, true);
      gkyl_fem_poisson_set_rhs(up, rho_d, NULL);
      gkyl_fem_poisson_solve(up, phi_d);
      gkyl_array_copy(phi_h, phi_d);
      gkyl_fem_poisson_release(up);
      gkyl_array_release(eps_d);
      gkyl_array_release(rho_d);
      gkyl_array_release(phi_d);
    } else
#endif
    {
      gkyl_fem_poisson *up =
        gkyl_fem_poisson_new(&rng, &grid, cb, &bcs, NULL, eps, NULL, true, false);
      gkyl_fem_poisson_set_rhs(up, rho, NULL);
      gkyl_fem_poisson_solve(up, phi_h);
      gkyl_fem_poisson_release(up);
    }

    gkyl_range_iter_init(&it, &rng);
    while (gkyl_range_iter_next(&it)) {
      const double *p = gkyl_array_cfetch(phi_h, gkyl_range_idx(&rng, it.idx));
      double p_lo[2] = {cases2d[ci].per_x ? 0.0 : -1.0, cases2d[ci].per_y ? 0.0 : -1.0};
      double p_up[2] = {cases2d[ci].per_x ? 0.0 : 1.0, cases2d[ci].per_y ? 0.0 : 1.0};
      double v_lo = cb.eval_expand(p_lo, p);
      double v_up = cb.eval_expand(p_up, p);
      CHECK(fabs(v_lo - cases2d[ci].lo_val) < 1e-12);
      CHECK(fabs(v_up - cases2d[ci].up_val) < 1e-12);
    }

    gkyl_array_release(eps);
    gkyl_array_release(rho);
    gkyl_array_release(phi_h);
  }
  return 0;
}

int
main(int argc, char **argv)
{
  (void)argc;
  (void)argv;
  int fail = 0;
  fail += check_fem_poisson_64bit_and_nonunit(false);
  fail += check_fem_poisson_singleton_bcs(false);
#ifdef GKYL_HAVE_CUDA
  fail += check_fem_poisson_64bit_and_nonunit(true);
  fail += check_fem_poisson_singleton_bcs(true);
  fail += check_em_coupling_dispatch();
  fail += check_fluid_vars_dispatch();
  fail += check_prim_bgk_dispatch();
  fail += check_fem_poisson_dispatch();
  fail += check_empty_ranges();
  fail += check_prim_bgk_parity();
  fail += check_fluid_vars_parity_one(1, 1);
  fail += check_fluid_vars_parity_one(1, 2);
  fail += check_fluid_vars_parity_one(2, 1);
  fail += check_fluid_vars_parity_one(3, 1);
  fail += check_fluid_em_coupling_parity_one(1, 1, 1);
  fail += check_fluid_em_coupling_parity_one(1, 1, 2);
  fail += check_fluid_em_coupling_parity_one(1, 2, 2);
  fail += check_fluid_em_coupling_parity_one(2, 1, 2);
  fail += check_fluid_em_coupling_parity_one(3, 1, 1);
  fail += check_fem_poisson_parity_one(1, false, false);
  fail += check_fem_poisson_parity_one(1, true, false);
  fail += check_fem_poisson_parity_one(2, false, false);
  fail += check_fem_poisson_parity_one(2, true, false);
  fail += check_fem_poisson_parity_one(2, false, true);
  fail += check_fem_poisson_parity_one(2, true, true);
#else
  // CPU-only smoke check (no CUDA-only symbol references).
  struct gkyl_basis cb;
  gkyl_cart_modal_serendip(&cb, 1, 1);
  CHECK(cb.num_basis == 2);
  printf("CUDA parity/dispatch checks skipped (CPU-only build)\n");
#endif
  if (fail == 0) {
    printf("PASS: wave5 fluid/poisson fast-path checks\n");
  }
  return fail;
}
