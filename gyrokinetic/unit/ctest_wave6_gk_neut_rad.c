// Wave 6 lane W6-C: fast-path activation, GPU/CPU parity and empty-range
// no-op tests for the gyrokinetic neutral, radiation, atomic and cross-BGK
// modules (gk_neut_rad_bgk_fast_cu.cu and positivity_shift_gyrokinetic_fast_cu.cu).
//
// Every test body that touches CUDA is guarded by GKYL_HAVE_CUDA, so a CPU-only
// build references none of the CUDA-only symbols.

#include <acutest.h>

#include <math.h>
#include <string.h>

#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_calc_gk_rad_vars.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_dg_iz.h>
#include <gkyl_dg_rad_gyrokinetic_drag.h>
#include <gkyl_dg_recomb.h>
#include <gkyl_gk_geometry.h>
#include <gkyl_gk_geometry_mapc2p.h>
#include <gkyl_position_map.h>
#include <gkyl_proj_on_basis.h>
#include <gkyl_gk_neut_fluid_prim_vars.h>
#include <gkyl_velocity_map.h>
#include <gkyl_gyrokinetic_cross_prim_moms_bgk.h>
#include <gkyl_positivity_shift_gyrokinetic.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>

#ifdef GKYL_HAVE_CUDA

#include <gkyl_alloc_flags_priv.h>
#include <gkyl_hyper_dg.h>
#include <gkyl_hyper_dg_priv.h>

// The private headers each define a file-scope cv_index and two of them pull
// the guard-less read_adas.h; rename those so one test TU can include them all.
#define cv_index gkyl_w6c_test_cross_cv_index
#include <gkyl_gyrokinetic_cross_prim_moms_bgk_priv.h>
#undef cv_index

#define cv_index gkyl_w6c_test_rad_vars_cv_index
#include <gkyl_dg_calc_gk_rad_vars_priv.h>
#undef cv_index

#include <gkyl_gk_neut_fluid_prim_vars_priv.h>

#define cv_index gkyl_w6c_test_rad_drag_cv_index
#include <gkyl_dg_rad_gyrokinetic_drag_priv.h>
#undef cv_index
#undef CK

#include <gkyl_dg_recomb_priv.h>
#define adas_field w6c_test_adas_field
#define array_from_numpy w6c_test_array_from_numpy
#define minmax_from_numpy w6c_test_minmax_from_numpy
#define read_adas_field_iz w6c_test_read_adas_field_iz
#define read_adas_field_recomb w6c_test_read_adas_field_recomb
#include <gkyl_dg_iz_priv.h>
#undef adas_field
#undef array_from_numpy
#undef minmax_from_numpy
#undef read_adas_field_iz
#undef read_adas_field_recomb

#include <gkyl_positivity_shift_gyrokinetic_priv.h>
#include <gkyl_velocity_map.h>

// Exported by the library but not declared in the public header.
void gkyl_gk_neut_fluid_prim_vars_flow_energy_advance(
  struct gkyl_gk_neut_fluid_prim_vars *up, const struct gkyl_array *moms, struct gkyl_array *out,
  int out_coff
);

static struct gkyl_array *
mkarr(bool on_gpu, long nc, long size)
{
  return on_gpu ? gkyl_array_cu_dev_new(GKYL_DOUBLE, nc, size) :
                  gkyl_array_new(GKYL_DOUBLE, nc, size);
}

static double
rel_l2(const struct gkyl_array *a, const struct gkyl_array *b, const struct gkyl_range *rng)
{
  double num = 0.0, den = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, rng);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(rng, iter.idx);
    const double *da = (const double *)gkyl_array_cfetch(a, loc);
    const double *db = (const double *)gkyl_array_cfetch(b, loc);
    for (size_t k = 0; k < a->ncomp; ++k) {
      double diff = da[k] - db[k];
      num += diff * diff;
      den += da[k] * da[k];
    }
  }
  return den > 0.0 ? sqrt(num / den) : sqrt(num);
}

static bool
array_identical(const struct gkyl_array *a, const struct gkyl_array *b)
{
  return a->ncomp == b->ncomp && a->size == b->size &&
         memcmp(a->data, b->data, a->size * a->esznc) == 0;
}

static struct gkyl_array *
mk_pattern(bool on_gpu, long nc, long size, double seed)
{
  struct gkyl_array *host = mkarr(false, nc, size);
  for (long i = 0; i < size; ++i) {
    double *d = (double *)gkyl_array_fetch(host, i);
    for (long k = 0; k < nc; ++k) {
      d[k] = seed + 0.125 * (double)((i + 1) * (k + 3));
    }
  }
  struct gkyl_array *out = on_gpu ? mkarr(true, nc, size) : gkyl_array_acquire(host);
  gkyl_array_copy(out, host);
  gkyl_array_release(host);
  return out;
}

// ---------------------------------------------------------------------------
// Activation predicates.
// ---------------------------------------------------------------------------

static void
test_predicates(void)
{
  // Cross-BGK: serendipity p1, 1x1v/1x2v/2x2v/3x2v; p2 and tensor are stock.
  TEST_CHECK(gkyl_gyrokinetic_cross_prim_moms_bgk_has_fast_cu(
    GKYL_BASIS_MODAL_SERENDIPITY, 1, 1, 1));
  TEST_CHECK(gkyl_gyrokinetic_cross_prim_moms_bgk_has_fast_cu(
    GKYL_BASIS_MODAL_SERENDIPITY, 1, 2, 1));
  TEST_CHECK(gkyl_gyrokinetic_cross_prim_moms_bgk_has_fast_cu(
    GKYL_BASIS_MODAL_SERENDIPITY, 2, 2, 1));
  TEST_CHECK(gkyl_gyrokinetic_cross_prim_moms_bgk_has_fast_cu(
    GKYL_BASIS_MODAL_SERENDIPITY, 3, 2, 1));
  TEST_CHECK(!gkyl_gyrokinetic_cross_prim_moms_bgk_has_fast_cu(
    GKYL_BASIS_MODAL_SERENDIPITY, 2, 2, 2));
  TEST_CHECK(!gkyl_gyrokinetic_cross_prim_moms_bgk_has_fast_cu(
    GKYL_BASIS_MODAL_TENSOR, 2, 2, 1));
  TEST_CHECK(!gkyl_gyrokinetic_cross_prim_moms_bgk_has_fast_cu(
    GKYL_BASIS_MODAL_SERENDIPITY, 4, 2, 1));

  // Neutral-fluid primitive variables: ser p1 in 1x/2x/3x and 1x p2.
  TEST_CHECK(gkyl_gk_neut_fluid_prim_vars_has_fast_cu(
    GKYL_BASIS_MODAL_SERENDIPITY, 1, 1));
  TEST_CHECK(gkyl_gk_neut_fluid_prim_vars_has_fast_cu(
    GKYL_BASIS_MODAL_SERENDIPITY, 1, 2));
  TEST_CHECK(gkyl_gk_neut_fluid_prim_vars_has_fast_cu(
    GKYL_BASIS_MODAL_SERENDIPITY, 2, 1));
  TEST_CHECK(gkyl_gk_neut_fluid_prim_vars_has_fast_cu(
    GKYL_BASIS_MODAL_SERENDIPITY, 3, 1));
  TEST_CHECK(!gkyl_gk_neut_fluid_prim_vars_has_fast_cu(
    GKYL_BASIS_MODAL_SERENDIPITY, 2, 2));
  TEST_CHECK(!gkyl_gk_neut_fluid_prim_vars_has_fast_cu(
    GKYL_BASIS_MODAL_SERENDIPITY, 4, 1));
  TEST_CHECK(!gkyl_gk_neut_fluid_prim_vars_has_fast_cu(
    GKYL_BASIS_MODAL_TENSOR, 2, 1));

  // Radiation drag coefficient variables: 1x2v/2x2v/3x2v ser p1.
  TEST_CHECK(gkyl_dg_calc_gk_rad_vars_has_fast_cu(
    GKYL_BASIS_MODAL_GKHYBRID, 1, 3, 1));
  TEST_CHECK(gkyl_dg_calc_gk_rad_vars_has_fast_cu(
    GKYL_BASIS_MODAL_SERENDIPITY, 1, 3, 1));
  TEST_CHECK(gkyl_dg_calc_gk_rad_vars_has_fast_cu(
    GKYL_BASIS_MODAL_SERENDIPITY, 2, 4, 1));
  TEST_CHECK(gkyl_dg_calc_gk_rad_vars_has_fast_cu(
    GKYL_BASIS_MODAL_SERENDIPITY, 3, 5, 1));
  TEST_CHECK(!gkyl_dg_calc_gk_rad_vars_has_fast_cu(
    GKYL_BASIS_MODAL_SERENDIPITY, 2, 4, 2));
  TEST_CHECK(!gkyl_dg_calc_gk_rad_vars_has_fast_cu(
    GKYL_BASIS_MODAL_SERENDIPITY, 2, 3, 1));
  TEST_CHECK(!gkyl_dg_calc_gk_rad_vars_has_fast_cu(
    GKYL_BASIS_MODAL_TENSOR, 2, 4, 1));

  // Ionization / recombination: basis-agnostic in cdim/order only.
  TEST_CHECK(gkyl_dg_iz_has_fast_cu(1, 1));
  TEST_CHECK(gkyl_dg_iz_has_fast_cu(2, 2));
  TEST_CHECK(gkyl_dg_iz_has_fast_cu(3, 1));
  TEST_CHECK(!gkyl_dg_iz_has_fast_cu(0, 1));
  TEST_CHECK(!gkyl_dg_iz_has_fast_cu(4, 1));
  TEST_CHECK(!gkyl_dg_iz_has_fast_cu(2, 0));
  TEST_CHECK(gkyl_dg_recomb_has_fast_cu(1, 2));
  TEST_CHECK(gkyl_dg_recomb_has_fast_cu(3, 1));
  TEST_CHECK(!gkyl_dg_recomb_has_fast_cu(2, 3));
  TEST_CHECK(!gkyl_dg_recomb_has_fast_cu(0, 1));

  // Radiation drag equation object: identify a device equation with the
  // required basis/order and a velocity map.
  {
    struct dg_rad_gyrokinetic_drag fake = {0};
    fake.cdim = 2;
    fake.pdim = 4;
    fake.poly_order = 1;
    fake.b_type = GKYL_BASIS_MODAL_SERENDIPITY;
    fake.vel_map = (const struct gkyl_velocity_map *)&fake;
    fake.auxfields.nvnu_surf = (const struct gkyl_array *)&fake;
    fake.auxfields.nvnu = (const struct gkyl_array *)&fake;
    fake.auxfields.nvsqnu_surf = (const struct gkyl_array *)&fake;
    fake.auxfields.nvsqnu = (const struct gkyl_array *)&fake;
    fake.eqn.ref_count.free = gkyl_rad_gyrokinetic_free;
    fake.eqn.flags = 0;
    GKYL_SET_CU_ALLOC(fake.eqn.flags);
    TEST_CHECK(gkyl_dg_rad_gyrokinetic_drag_has_fast_cu(&fake.eqn));
    TEST_CHECK(!gkyl_dg_rad_gyrokinetic_drag_has_fast_cu(NULL));

    fake.poly_order = 2;
    TEST_CHECK(!gkyl_dg_rad_gyrokinetic_drag_has_fast_cu(&fake.eqn));
    fake.poly_order = 1;
    fake.cdim = 4;
    fake.pdim = 6;
    TEST_CHECK(!gkyl_dg_rad_gyrokinetic_drag_has_fast_cu(&fake.eqn));
    fake.eqn.flags = 0;
    TEST_CHECK(!gkyl_dg_rad_gyrokinetic_drag_has_fast_cu(&fake.eqn));
  }

  // Positivity shift: 2x2v/3x2v gkhyb p1 shift-only only.
  {
    struct gkyl_basis cbasis, pbasis;
    gkyl_cart_modal_serendip(&cbasis, 2, 1);
    gkyl_cart_modal_gkhybrid(&pbasis, 2, 2);
    struct gkyl_positivity_shift_gyrokinetic fake = {0};
    fake.cbasis = cbasis;
    fake.pbasis = pbasis;
    fake.shift_type = GKYL_POSITIVITY_SHIFT_TYPE_SHIFT_ONLY;
    TEST_CHECK(gkyl_positivity_shift_gyrokinetic_has_fast_cu(&fake));
    TEST_CHECK(!gkyl_positivity_shift_gyrokinetic_has_fast_cu(NULL));

    fake.shift_type = GKYL_POSITIVITY_SHIFT_TYPE_MRS_LIMITER;
    TEST_CHECK(!gkyl_positivity_shift_gyrokinetic_has_fast_cu(&fake));
    fake.shift_type = GKYL_POSITIVITY_SHIFT_TYPE_SHIFT_ONLY;

    struct gkyl_basis c3, p3;
    gkyl_cart_modal_serendip(&c3, 3, 1);
    gkyl_cart_modal_gkhybrid(&p3, 3, 2);
    fake.cbasis = c3;
    fake.pbasis = p3;
    TEST_CHECK(gkyl_positivity_shift_gyrokinetic_has_fast_cu(&fake));

    // 1x2v has its own dedicated fast path, not this 2x2v/3x2v one.
    struct gkyl_basis c1, p1b;
    gkyl_cart_modal_serendip(&c1, 1, 1);
    gkyl_cart_modal_gkhybrid(&p1b, 1, 2);
    fake.cbasis = c1;
    fake.pbasis = p1b;
    TEST_CHECK(!gkyl_positivity_shift_gyrokinetic_has_fast_cu(&fake));

    // A tensor velocity basis is not gkhyb.
    struct gkyl_basis pt;
    gkyl_cart_modal_serendip(&pt, 4, 1);
    fake.cbasis = cbasis;
    fake.pbasis = pt;
    TEST_CHECK(!gkyl_positivity_shift_gyrokinetic_has_fast_cu(&fake));
  }
}

// ---------------------------------------------------------------------------
// Cross-BGK parity.
// ---------------------------------------------------------------------------

static void
test_cross_bgk_one(int cdim, int vdim)
{
  int ndim = cdim + vdim;
  double lower[GKYL_MAX_DIM], upper[GKYL_MAX_DIM];
  int cells[GKYL_MAX_DIM], ghost[GKYL_MAX_DIM];
  for (int d = 0; d < ndim; ++d) {
    lower[d] = -0.5;
    upper[d] = 0.5;
    cells[d] = d < cdim ? 3 : 2;
    ghost[d] = d < cdim ? 1 : 0;
  }

  struct gkyl_rect_grid grid, conf_grid;
  gkyl_rect_grid_init(&grid, ndim, lower, upper, cells);
  gkyl_rect_grid_init(&conf_grid, cdim, lower, upper, cells);

  struct gkyl_range conf, conf_ext;
  gkyl_create_grid_ranges(&conf_grid, ghost, &conf_ext, &conf);

  struct gkyl_basis pbasis, cbasis;
  gkyl_cart_modal_gkhybrid(&pbasis, cdim, vdim);
  gkyl_cart_modal_serendip(&cbasis, cdim, 1);

  const int nb = cbasis.num_basis;
  const double fac = pow(sqrt(2.0), cdim);

  struct gkyl_array *self_ho = mkarr(false, 3 * nb, conf_ext.volume);
  struct gkyl_array *other_ho = mkarr(false, 3 * nb, conf_ext.volume);
  struct gkyl_array *out_ho = mkarr(false, 3 * nb, conf_ext.volume);
  gkyl_array_clear(self_ho, 0.0);
  gkyl_array_clear(other_ho, 0.0);
  gkyl_array_clear(out_ho, 0.0);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &conf_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&conf_ext, iter.idx);
    double *s = (double *)gkyl_array_fetch(self_ho, loc);
    double *o = (double *)gkyl_array_fetch(other_ho, loc);
    for (int c = 0; c < 3; ++c) {
      for (int k = 0; k < nb; ++k) {
        double base = (c == 0) ? 2.0 : ((c == 1) ? 0.4 : 1.5);
        s[c * nb + k] = (k == 0) ? base * fac : 0.03 * base / (k + 1);
        double obase = (c == 0) ? 1.7 : ((c == 1) ? -0.3 : 1.2);
        o[c * nb + k] = (k == 0) ? obase * fac : -0.02 * obase / (k + 2);
      }
    }
  }

  struct gkyl_array *self_dev = mkarr(true, 3 * nb, conf_ext.volume);
  struct gkyl_array *other_dev = mkarr(true, 3 * nb, conf_ext.volume);
  struct gkyl_array *out_dev = mkarr(true, 3 * nb, conf_ext.volume);
  gkyl_array_copy(self_dev, self_ho);
  gkyl_array_copy(other_dev, other_ho);
  gkyl_array_clear(out_dev, 0.0);

  gkyl_gyrokinetic_cross_prim_moms_bgk *up_ho =
    gkyl_gyrokinetic_cross_prim_moms_bgk_new(&pbasis, &cbasis, false);
  gkyl_gyrokinetic_cross_prim_moms_bgk *up_dev =
    gkyl_gyrokinetic_cross_prim_moms_bgk_new(&pbasis, &cbasis, true);

  TEST_CHECK(gkyl_gyrokinetic_cross_prim_moms_bgk_has_fast_cu(
    GKYL_BASIS_MODAL_SERENDIPITY, cdim, vdim, 1));

  gkyl_gyrokinetic_cross_prim_moms_bgk_advance(
    up_ho, &conf, 0.8, 1.1, 1.0, self_ho, 2.5, other_ho, out_ho
  );
  gkyl_gyrokinetic_cross_prim_moms_bgk_advance(
    up_dev, &conf, 0.8, 1.1, 1.0, self_dev, 2.5, other_dev, out_dev
  );

  struct gkyl_array *out_cmp = mkarr(false, 3 * nb, conf_ext.volume);
  gkyl_array_copy(out_cmp, out_dev);
  double err = rel_l2(out_ho, out_cmp, &conf);
  TEST_CHECK(err < 1e-12);
  TEST_MSG("cross-bgk %dx%dv rel_l2=%.3e", cdim, vdim, err);

  gkyl_array_release(self_ho);
  gkyl_array_release(other_ho);
  gkyl_array_release(out_ho);
  gkyl_array_release(self_dev);
  gkyl_array_release(other_dev);
  gkyl_array_release(out_dev);
  gkyl_array_release(out_cmp);
  gkyl_gyrokinetic_cross_prim_moms_bgk_release(up_ho);
  gkyl_gyrokinetic_cross_prim_moms_bgk_release(up_dev);
}

static void
test_cross_bgk_parity(void)
{
  test_cross_bgk_one(1, 1);
  test_cross_bgk_one(1, 2);
  test_cross_bgk_one(2, 2);
  test_cross_bgk_one(3, 2);
}

// ---------------------------------------------------------------------------
// Neutral-fluid primitive-variable parity.
// ---------------------------------------------------------------------------

static void
test_nf_combo(int cdim, int poly_order, bool integrated)
{
  double lower[GKYL_MAX_DIM], upper[GKYL_MAX_DIM];
  int cells[GKYL_MAX_DIM], ghost[GKYL_MAX_DIM];
  for (int d = 0; d < cdim; ++d) {
    lower[d] = 0.0;
    upper[d] = 1.0;
    cells[d] = d == 0 ? 3 : 2;
    ghost[d] = 1;
  }
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_range conf, conf_ext;
  gkyl_create_grid_ranges(&grid, ghost, &conf_ext, &conf);

  struct gkyl_basis cbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, poly_order);
  const int nb = cbasis.num_basis;
  const double fac = pow(sqrt(2.0), cdim);

  struct gkyl_array *moms = mkarr(false, 5 * nb, conf_ext.volume);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &conf_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&conf_ext, iter.idx);
    double *m = (double *)gkyl_array_fetch(moms, loc);
    const double base[5] = {2.0, 0.6, -0.4, 0.3, 3.5};
    for (int c = 0; c < 5; ++c) {
      for (int k = 0; k < nb; ++k) {
        m[c * nb + k] = (k == 0) ? base[c] * fac : 0.02 * base[c] / (k + 1);
      }
    }
  }

  const double gas_gamma = 5.0 / 3.0;
  const double mass = 2.0;
  const int ops[] = {
    GKYL_GK_NEUT_FLUID_PRIM_VARS_UDRIFT,
    GKYL_GK_NEUT_FLUID_PRIM_VARS_PRESSURE,
    GKYL_GK_NEUT_FLUID_PRIM_VARS_TEMP,
    GKYL_GK_NEUT_FLUID_PRIM_VARS_UDRIFT_PRESSURE,
    GKYL_GK_NEUT_FLUID_PRIM_VARS_UDRIFT_TEMP,
    GKYL_GK_NEUT_FLUID_PRIM_VARS_LTE,
    GKYL_GK_NEUT_FLUID_PRIM_VARS_FLOW_ENERGY,
    GKYL_GK_NEUT_FLUID_PRIM_VARS_MASS_MOMENTUM_FLOW_THERMAL_ENERGY,
  };
  const int fields[] = {3, 1, 1, 4, 4, 5, 1, 6};

  for (int oi = 0; oi < 8; ++oi) {
    // Upstream generated Maxima kernels gk_neut_fluid_prim_vars_{temp,udrift_temp}_1x_ser_p2.c
    // emit an all-zero A_temp matrix, so LU factorization asserts singular on both CPU and GPU.
    if (poly_order == 2 &&
        (ops[oi] == GKYL_GK_NEUT_FLUID_PRIM_VARS_TEMP ||
         ops[oi] == GKYL_GK_NEUT_FLUID_PRIM_VARS_UDRIFT_TEMP ||
         ops[oi] == GKYL_GK_NEUT_FLUID_PRIM_VARS_LTE)) {
      continue;
    }
    const int out_ncomp = integrated ? fields[oi] : fields[oi] * nb;
    struct gkyl_gk_neut_fluid_prim_vars *up_ho =
      gkyl_gk_neut_fluid_prim_vars_new(
        gas_gamma, mass, &cbasis, &grid, &conf, ops[oi], integrated, false
      );
    struct gkyl_gk_neut_fluid_prim_vars *up_dev =
      gkyl_gk_neut_fluid_prim_vars_new(
        gas_gamma, mass, &cbasis, &grid, &conf, ops[oi], integrated, true
      );
    struct gkyl_array *out_ho = mkarr(false, out_ncomp, conf_ext.volume);
    struct gkyl_array *out_dev = mkarr(true, out_ncomp, conf_ext.volume);
    struct gkyl_array *moms_dev = mkarr(true, 5 * nb, conf_ext.volume);
    gkyl_array_clear(out_ho, 0.0);
    gkyl_array_clear(out_dev, 0.0);
    gkyl_array_copy(moms_dev, moms);

    switch (ops[oi]) {
      case GKYL_GK_NEUT_FLUID_PRIM_VARS_UDRIFT:
        gkyl_gk_neut_fluid_prim_vars_udrift_advance(up_ho, moms, out_ho, 0);
        gkyl_gk_neut_fluid_prim_vars_udrift_advance(up_dev, moms_dev, out_dev, 0);
        break;
      case GKYL_GK_NEUT_FLUID_PRIM_VARS_PRESSURE:
        gkyl_gk_neut_fluid_prim_vars_pressure_advance(up_ho, moms, out_ho, 0);
        gkyl_gk_neut_fluid_prim_vars_pressure_advance(up_dev, moms_dev, out_dev, 0);
        break;
      case GKYL_GK_NEUT_FLUID_PRIM_VARS_TEMP:
        gkyl_gk_neut_fluid_prim_vars_temp_advance(up_ho, moms, out_ho, 0);
        gkyl_gk_neut_fluid_prim_vars_temp_advance(up_dev, moms_dev, out_dev, 0);
        break;
      case GKYL_GK_NEUT_FLUID_PRIM_VARS_UDRIFT_PRESSURE:
        gkyl_gk_neut_fluid_prim_vars_udrift_pressure_advance(up_ho, moms, out_ho, 0);
        gkyl_gk_neut_fluid_prim_vars_udrift_pressure_advance(up_dev, moms_dev, out_dev, 0);
        break;
      case GKYL_GK_NEUT_FLUID_PRIM_VARS_UDRIFT_TEMP:
        gkyl_gk_neut_fluid_prim_vars_udrift_temp_advance(up_ho, moms, out_ho, 0);
        gkyl_gk_neut_fluid_prim_vars_udrift_temp_advance(up_dev, moms_dev, out_dev, 0);
        break;
      case GKYL_GK_NEUT_FLUID_PRIM_VARS_LTE:
        gkyl_gk_neut_fluid_prim_vars_lte_advance(up_ho, moms, out_ho, 0);
        gkyl_gk_neut_fluid_prim_vars_lte_advance(up_dev, moms_dev, out_dev, 0);
        break;
      case GKYL_GK_NEUT_FLUID_PRIM_VARS_FLOW_ENERGY:
        gkyl_gk_neut_fluid_prim_vars_flow_energy_advance(up_ho, moms, out_ho, 0);
        gkyl_gk_neut_fluid_prim_vars_flow_energy_advance(up_dev, moms_dev, out_dev, 0);
        break;
      default:
        gkyl_gk_neut_fluid_prim_vars_mass_momentum_flow_thermal_energy_advance(
          up_ho, moms, out_ho, 0
        );
        gkyl_gk_neut_fluid_prim_vars_mass_momentum_flow_thermal_energy_advance(
          up_dev, moms_dev, out_dev, 0
        );
        break;
    }

    struct gkyl_array *out_cmp = mkarr(false, out_ncomp, conf_ext.volume);
    gkyl_array_copy(out_cmp, out_dev);
    double err = rel_l2(out_ho, out_cmp, &conf);
    TEST_CHECK(err < 1e-12);
    TEST_MSG(
      "nf %dx p%d integrated=%d op=%d rel_l2=%.3e", cdim, poly_order, (int)integrated, ops[oi],
      err
    );

    gkyl_array_release(moms_dev);
    gkyl_array_release(out_ho);
    gkyl_array_release(out_dev);
    gkyl_array_release(out_cmp);
    gkyl_gk_neut_fluid_prim_vars_release(up_ho);
    gkyl_gk_neut_fluid_prim_vars_release(up_dev);
  }

  gkyl_array_release(moms);
}

static void
test_nf_parity(void)
{
  test_nf_combo(1, 1, false);
  test_nf_combo(1, 2, false);
  test_nf_combo(2, 1, false);
  test_nf_combo(3, 1, false);
  test_nf_combo(1, 1, true);
  test_nf_combo(2, 1, true);
}

// ---------------------------------------------------------------------------
// Radiation drag coefficient parity.
// ---------------------------------------------------------------------------

static void
test_rad_nu_one(int cdim)
{
  int pdim = cdim + 2;
  int cells[GKYL_MAX_DIM], ghost[GKYL_MAX_DIM] = {0};
  double lower[GKYL_MAX_DIM], upper[GKYL_MAX_DIM];
  for (int d = 0; d < pdim; ++d) {
    cells[d] = 2;
    ghost[d] = d < cdim ? 1 : 0;
    lower[d] = d == cdim ? -1.2 : 0.2;
    upper[d] = d == cdim ? 1.7 : 1.8;
  }

  struct gkyl_rect_grid grid, cgrid, vgrid;
  gkyl_rect_grid_init(&grid, pdim, lower, upper, cells);
  gkyl_rect_grid_init(&cgrid, cdim, lower, upper, cells);
  gkyl_rect_grid_init(&vgrid, 2, lower + cdim, upper + cdim, cells + cdim);

  struct gkyl_range phase, phase_ext, conf, conf_ext, vel, vel_ext;
  gkyl_create_grid_ranges(&grid, ghost, &phase_ext, &phase);
  gkyl_create_grid_ranges(&cgrid, ghost, &conf_ext, &conf);
  gkyl_create_grid_ranges(&vgrid, (int[]){0, 0}, &vel_ext, &vel);

  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 1);
  gkyl_cart_modal_gkhybrid(&pbasis, cdim, 2);

  struct gkyl_gk_geometry_inp geom_in = {
    .geometry_id = GKYL_GEOMETRY_MAPC2P,
    .grid = cgrid,
    .basis = cbasis,
    .local = conf,
    .local_ext = conf_ext,
    .global = conf,
    .global_ext = conf_ext,
  };
  struct gk_geometry *geom_ho = gkyl_gk_geometry_new(NULL, &geom_in, false);
  struct gk_geometry *geom_dev = gkyl_gk_geometry_new(geom_ho, &geom_in, true);

  struct gkyl_array *bmag = mkarr(false, cbasis.num_basis, conf_ext.volume);
  for (long cell = 0; cell < conf_ext.volume; ++cell) {
    double *coeff = (double *)gkyl_array_fetch(bmag, cell);
    coeff[0] = 2.4 + 0.001 * cell;
    for (int k = 1; k < cbasis.num_basis; ++k) {
      coeff[k] = 0.01 / k;
    }
  }
  gkyl_array_copy(geom_ho->geo_int.bmag, bmag);
  gkyl_array_copy(geom_dev->geo_int.bmag, bmag);

  struct gkyl_mapc2p_inp c2p_in = {0};
  struct gkyl_velocity_map *map_ho =
    gkyl_velocity_map_new(c2p_in, grid, vgrid, phase, phase_ext, vel, vel_ext, false);
  struct gkyl_velocity_map *map_dev =
    gkyl_velocity_map_new(c2p_in, grid, vgrid, phase, phase_ext, vel, vel_ext, true);

  struct gkyl_dg_calc_gk_rad_vars *up_ho =
    gkyl_dg_calc_gk_rad_vars_new(&grid, &cbasis, &pbasis, -1.7, 2.3, geom_ho, map_ho, false);
  struct gkyl_dg_calc_gk_rad_vars *up_dev =
    gkyl_dg_calc_gk_rad_vars_new(&grid, &cbasis, &pbasis, -1.7, 2.3, geom_dev, map_dev, true);

  const int nc = cdim == 3 ? cbasis.num_basis / 2 : cbasis.num_basis;
  const int ncomp[4] = {2 * nc, 6 * nc, 3 * nc, 6 * nc};
  struct gkyl_array *out_ho[4], *out_dev[4], *out_cmp[4];
  for (int f = 0; f < 4; ++f) {
    out_ho[f] = mkarr(false, ncomp[f], phase_ext.volume);
    out_dev[f] = mkarr(true, ncomp[f], phase_ext.volume);
    out_cmp[f] = mkarr(false, ncomp[f], phase_ext.volume);
    gkyl_array_clear(out_ho[f], 0.0);
    gkyl_array_clear(out_dev[f], 0.0);
  }

  gkyl_dg_calc_gk_rad_vars_nu_advance(
    up_ho, &conf, &phase, 0.57, 1.2, 2.1, 0.7, 1.3, out_ho[0], out_ho[1], out_ho[2], out_ho[3]
  );
  gkyl_dg_calc_gk_rad_vars_nu_advance(
    up_dev, &conf, &phase, 0.57, 1.2, 2.1, 0.7, 1.3, out_dev[0], out_dev[1], out_dev[2],
    out_dev[3]
  );

  for (int f = 0; f < 4; ++f) {
    gkyl_array_copy(out_cmp[f], out_dev[f]);
    double err = rel_l2(out_ho[f], out_cmp[f], &phase);
    TEST_CHECK(err < 1e-12);
    TEST_MSG("rad nu %dx2v field=%d rel_l2=%.3e", cdim, f, err);
  }

  for (int f = 0; f < 4; ++f) {
    gkyl_array_release(out_ho[f]);
    gkyl_array_release(out_dev[f]);
    gkyl_array_release(out_cmp[f]);
  }
  gkyl_array_release(bmag);
  gkyl_dg_calc_gk_rad_vars_release(up_ho);
  gkyl_dg_calc_gk_rad_vars_release(up_dev);
  gkyl_velocity_map_release(map_ho);
  gkyl_velocity_map_release(map_dev);
  gkyl_gk_geometry_release(geom_ho);
  gkyl_gk_geometry_release(geom_dev);
}

static void
test_rad_nI_nu_one(int cdim)
{
  const int pdim = cdim + 2, num_dens = 3;
  int cells[GKYL_MAX_DIM], ghost[GKYL_MAX_DIM] = {0};
  double lower[GKYL_MAX_DIM], upper[GKYL_MAX_DIM];
  for (int d = 0; d < pdim; ++d) {
    cells[d] = d == 0 ? 6 : 2;
    ghost[d] = d < cdim ? 1 : 0;
    lower[d] = 0.0;
    upper[d] = cells[d];
  }

  struct gkyl_rect_grid grid, conf_grid;
  gkyl_rect_grid_init(&grid, pdim, lower, upper, cells);
  gkyl_rect_grid_init(&conf_grid, cdim, lower, upper, cells);

  struct gkyl_range phase, phase_ext, conf, conf_ext;
  gkyl_create_grid_ranges(&grid, ghost, &phase_ext, &phase);
  gkyl_create_grid_ranges(&conf_grid, ghost, &conf_ext, &conf);

  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 1);
  gkyl_cart_modal_gkhybrid(&pbasis, cdim, 2);

  struct gk_geometry geom = {0};
  struct gkyl_velocity_map vmap = {0};
  geom.ref_count = gkyl_ref_count_init(NULL);
  vmap.ref_count = gkyl_ref_count_init(NULL);

  struct gkyl_dg_calc_gk_rad_vars *up_ho =
    gkyl_dg_calc_gk_rad_vars_new(&grid, &cbasis, &pbasis, -1.0, 1.0, &geom, &vmap, false);
  struct gkyl_dg_calc_gk_rad_vars *up_dev =
    gkyl_dg_calc_gk_rad_vars_new(&grid, &cbasis, &pbasis, -1.0, 1.0, &geom, &vmap, true);

  struct gkyl_array *field_ho[3];
  for (int f = 0; f < 3; ++f) {
    field_ho[f] = mkarr(false, cbasis.num_basis, conf_ext.volume);
    gkyl_array_clear(field_ho[f], 0.0);
  }
  const double densities[] = {1.0, 4.0, 9.0};
  const double cutoffs[] = {0.5, 1.0, 1.5};
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &conf);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&conf, iter.idx);
    int fit = (iter.idx[0] - 1) % num_dens;
    double *ne = (double *)gkyl_array_fetch(field_ho[0], loc);
    double *nI = (double *)gkyl_array_fetch(field_ho[1], loc);
    double *vtsq = (double *)gkyl_array_fetch(field_ho[2], loc);
    ne[0] = (densities[fit] + 0.1) * pow(2.0, cdim / 2.0);
    for (int k = 0; k < cbasis.num_basis; ++k) {
      nI[k] = (0.2 + 0.01 * loc) / (k + 1);
    }
    vtsq[0] = cutoffs[fit] + (iter.idx[0] <= 3 ? 0.25 : (fit == 0 ? 0.0 : -0.25));
  }

  struct gkyl_array *field_dev[3];
  for (int f = 0; f < 3; ++f) {
    field_dev[f] = mkarr(true, cbasis.num_basis, conf_ext.volume);
    gkyl_array_copy(field_dev[f], field_ho[f]);
  }

  struct gkyl_array *ne_rad_ho = mkarr(false, 1, num_dens);
  struct gkyl_array *cutoff_ho = mkarr(false, 1, num_dens);
  for (int fit = 0; fit < num_dens; ++fit) {
    ((double *)gkyl_array_fetch(ne_rad_ho, fit))[0] = densities[fit];
    ((double *)gkyl_array_fetch(cutoff_ho, fit))[0] = cutoffs[fit];
  }
  struct gkyl_array *ne_rad_dev = mkarr(true, 1, num_dens);
  struct gkyl_array *cutoff_dev = mkarr(true, 1, num_dens);
  gkyl_array_copy(ne_rad_dev, ne_rad_ho);
  gkyl_array_copy(cutoff_dev, cutoff_ho);

  int ncomp[] = {2 * cbasis.num_basis, pbasis.num_basis, 3 * cbasis.num_basis,
                 pbasis.num_basis};
  struct gkyl_gk_rad_drag *drag_ho[4], *drag_dev[4];
  struct gkyl_array *out_ho[4], *out_dev[4], *out_cmp[4];
  for (int f = 0; f < 4; ++f) {
    int drag_ncomp = cdim == 3 ? ncomp[f] / 2 : ncomp[f];
    drag_ho[f] = gkyl_dg_calc_gk_rad_vars_drag_new(1, &num_dens, drag_ncomp, phase_ext.volume, false);
    drag_dev[f] = gkyl_dg_calc_gk_rad_vars_drag_new(1, &num_dens, drag_ncomp, phase_ext.volume, true);
    out_ho[f] = mkarr(false, ncomp[f], phase_ext.volume);
    out_dev[f] = mkarr(true, ncomp[f], phase_ext.volume);
    out_cmp[f] = mkarr(false, ncomp[f], phase_ext.volume);
    gkyl_array_clear(out_ho[f], 0.75 + f);
    gkyl_array_clear(out_dev[f], 0.75 + f);
    for (int fit = 0; fit < num_dens; ++fit) {
      struct gkyl_array *src = mkarr(false, drag_ncomp, phase_ext.volume);
      for (long loc = 0; loc < phase_ext.volume; ++loc) {
        double *coeff = (double *)gkyl_array_fetch(src, loc);
        for (int k = 0; k < drag_ncomp; ++k) {
          coeff[k] = 0.01 * (1 + f) * (1 + fit) + 0.001 * k + 0.0001 * loc;
        }
      }
      gkyl_array_copy(drag_ho[f]->data[fit].arr, src);
      gkyl_array_copy(drag_dev[f]->data[fit].arr, src);
      gkyl_array_release(src);
    }
  }

  gkyl_dg_calc_gk_rad_vars_nI_nu_advance(
    up_ho, &conf, &phase, drag_ho[0], drag_ho[1], drag_ho[2], drag_ho[3], ne_rad_ho, field_ho[0],
    field_ho[1], out_ho[0], out_ho[1], out_ho[2], out_ho[3], cutoff_ho, field_ho[2]
  );
  gkyl_dg_calc_gk_rad_vars_nI_nu_advance(
    up_dev, &conf, &phase, drag_dev[0], drag_dev[1], drag_dev[2], drag_dev[3], ne_rad_dev,
    field_dev[0], field_dev[1], out_dev[0], out_dev[1], out_dev[2], out_dev[3], cutoff_dev,
    field_dev[2]
  );

  for (int f = 0; f < 4; ++f) {
    gkyl_array_copy(out_cmp[f], out_dev[f]);
    double err = rel_l2(out_ho[f], out_cmp[f], &phase);
    TEST_CHECK(err < 1e-12);
    TEST_MSG("rad nI_nu %dx2v field=%d rel_l2=%.3e", cdim, f, err);
  }

  for (int f = 0; f < 4; ++f) {
    gkyl_array_release(out_ho[f]);
    gkyl_array_release(out_dev[f]);
    gkyl_array_release(out_cmp[f]);
    gkyl_dg_calc_gk_rad_vars_drag_release(drag_ho[f], 1, false);
    gkyl_dg_calc_gk_rad_vars_drag_release(drag_dev[f], 1, true);
  }
  for (int f = 0; f < 3; ++f) {
    gkyl_array_release(field_ho[f]);
    gkyl_array_release(field_dev[f]);
  }
  gkyl_array_release(ne_rad_ho);
  gkyl_array_release(cutoff_ho);
  gkyl_array_release(ne_rad_dev);
  gkyl_array_release(cutoff_dev);
  gkyl_dg_calc_gk_rad_vars_release(up_ho);
  gkyl_dg_calc_gk_rad_vars_release(up_dev);
}

static void
test_rad_vars_parity(void)
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    test_rad_nu_one(cdim);
    test_rad_nI_nu_one(cdim);
  }
}

// ---------------------------------------------------------------------------
// Ionization / recombination parity.
// ---------------------------------------------------------------------------

static void
test_iz_recomb_one(int cdim, int poly_order)
{
  int cells[GKYL_MAX_DIM], ghost[GKYL_MAX_DIM];
  double lower[GKYL_MAX_DIM], upper[GKYL_MAX_DIM];
  for (int d = 0; d < cdim; ++d) {
    cells[d] = 3;
    ghost[d] = 0;
    lower[d] = 0.0;
    upper[d] = 1.0;
  }
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_range conf, conf_ext;
  gkyl_create_grid_ranges(&grid, ghost, &conf_ext, &conf);

  struct gkyl_basis cbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, poly_order);
  const int nb = cbasis.num_basis;
  const double fac = pow(sqrt(2.0), cdim);
  const double elem_charge = 1.602176634e-19;
  const double mass_elc = 9.1093837015e-31;

  struct gkyl_array *moms_ho = mkarr(false, 3 * nb, conf_ext.volume);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &conf_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&conf_ext, iter.idx);
    double *m = (double *)gkyl_array_fetch(moms_ho, loc);
    for (int k = 0; k < nb; ++k) {
      m[0 * nb + k] = (k == 0 ? 1.0e19 * fac : 0.01 / (k + 1));
      m[1 * nb + k] = (k == 0 ? 0.0 : 0.002 / (k + 1));
      m[2 * nb + k] =
        (k == 0 ? 40.0 * elem_charge / mass_elc * fac : 0.5 * elem_charge / mass_elc / (k + 1));
    }
  }

  struct gkyl_array *moms_dev = mkarr(true, 3 * nb, conf_ext.volume);
  gkyl_array_copy(moms_dev, moms_ho);

  struct gkyl_dg_iz_inp iz_inp = {
    .cbasis = &cbasis,
    .conf_rng = &conf,
    .type_ion = GKYL_ION_H,
    .charge_state = 0,
    .type_self = GKYL_SELF_ELC,
  };
  struct gkyl_dg_iz *iz_ho = gkyl_dg_iz_new(&iz_inp, false);
  struct gkyl_dg_iz *iz_dev = gkyl_dg_iz_new(&iz_inp, true);

  struct gkyl_array *v1_ho = mkarr(false, nb, conf_ext.volume);
  struct gkyl_array *v2_ho = mkarr(false, nb, conf_ext.volume);
  struct gkyl_array *c_ho = mkarr(false, nb, conf_ext.volume);
  struct gkyl_array *v1_dev = mkarr(true, nb, conf_ext.volume);
  struct gkyl_array *v2_dev = mkarr(true, nb, conf_ext.volume);
  struct gkyl_array *c_dev = mkarr(true, nb, conf_ext.volume);
  struct gkyl_array *v1_cmp = mkarr(false, nb, conf_ext.volume);
  struct gkyl_array *v2_cmp = mkarr(false, nb, conf_ext.volume);
  struct gkyl_array *c_cmp = mkarr(false, nb, conf_ext.volume);
  gkyl_array_clear(v1_ho, 0.0);
  gkyl_array_clear(v2_ho, 0.0);
  gkyl_array_clear(c_ho, 0.0);
  gkyl_array_clear(v1_dev, 0.0);
  gkyl_array_clear(v2_dev, 0.0);
  gkyl_array_clear(c_dev, 0.0);

  gkyl_dg_iz_coll(iz_ho, moms_ho, v1_ho, v2_ho, c_ho, 0);
  gkyl_dg_iz_coll(iz_dev, moms_dev, v1_dev, v2_dev, c_dev, 0);

  gkyl_array_copy(v1_cmp, v1_dev);
  gkyl_array_copy(v2_cmp, v2_dev);
  gkyl_array_copy(c_cmp, c_dev);
  double e1 = rel_l2(v1_ho, v1_cmp, &conf);
  double e2 = rel_l2(v2_ho, v2_cmp, &conf);
  double e3 = rel_l2(c_ho, c_cmp, &conf);
  TEST_CHECK(e1 < 1e-12);
  TEST_CHECK(e2 < 1e-12);
  TEST_CHECK(e3 < 1e-12);
  TEST_MSG("iz %dx p%d rel_l2 vt1=%.3e vt2=%.3e coef=%.3e", cdim, poly_order, e1, e2, e3);

  // Recombination uses the same ADAS machinery on the same configuration grid.
  struct gkyl_basis pbasis;
  gkyl_cart_modal_gkhybrid(&pbasis, cdim, 2);
  struct gkyl_dg_recomb_inp rec_inp = {
    .grid = &grid,
    .cbasis = &cbasis,
    .pbasis = &pbasis,
    .conf_rng = &conf,
    .conf_rng_ext = &conf_ext,
    .phase_rng = &conf,
    .mass_self = mass_elc,
    .type_ion = GKYL_ION_H,
    .charge_state = 0,
    .type_self = GKYL_SELF_ELC,
  };
  struct gkyl_dg_recomb *rec_ho = gkyl_dg_recomb_new(&rec_inp, false);
  struct gkyl_dg_recomb *rec_dev = gkyl_dg_recomb_new(&rec_inp, true);

  struct gkyl_array *rc_ho = mkarr(false, nb, conf_ext.volume);
  struct gkyl_array *rc_dev = mkarr(true, nb, conf_ext.volume);
  struct gkyl_array *rc_cmp = mkarr(false, nb, conf_ext.volume);
  gkyl_array_clear(rc_ho, 0.0);
  gkyl_array_clear(rc_dev, 0.0);
  gkyl_dg_recomb_coll(rec_ho, moms_ho, rc_ho, 0);
  gkyl_dg_recomb_coll(rec_dev, moms_dev, rc_dev, 0);
  gkyl_array_copy(rc_cmp, rc_dev);
  double er = rel_l2(rc_ho, rc_cmp, &conf);
  TEST_CHECK(er < 1e-12);
  TEST_MSG("recomb %dx p%d rel_l2=%.3e", cdim, poly_order, er);

  gkyl_array_release(moms_ho);
  gkyl_array_release(moms_dev);
  gkyl_array_release(v1_ho);
  gkyl_array_release(v2_ho);
  gkyl_array_release(c_ho);
  gkyl_array_release(v1_dev);
  gkyl_array_release(v2_dev);
  gkyl_array_release(c_dev);
  gkyl_array_release(v1_cmp);
  gkyl_array_release(v2_cmp);
  gkyl_array_release(c_cmp);
  gkyl_array_release(rc_ho);
  gkyl_array_release(rc_dev);
  gkyl_array_release(rc_cmp);
  gkyl_dg_iz_release(iz_ho);
  gkyl_dg_iz_release(iz_dev);
  gkyl_dg_recomb_release(rec_ho);
  gkyl_dg_recomb_release(rec_dev);
}

static void
test_iz_recomb_parity(void)
{
  test_iz_recomb_one(1, 1);
  test_iz_recomb_one(1, 2);
  test_iz_recomb_one(2, 1);
  test_iz_recomb_one(2, 2);
  test_iz_recomb_one(3, 1);
  test_iz_recomb_one(3, 2);
}

// ---------------------------------------------------------------------------
// Positivity-shift parity (2x2v and 3x2v gkhyb p1 shift-only).
// ---------------------------------------------------------------------------

static void
eval_distf_neg(double t, const double *xn, double *restrict fout, void *ctx)
{
  const int cdim = *(const int *)ctx;
  double vpar = xn[cdim], mu = xn[cdim + 1];
  double x = xn[0];
  double vtsq = 2.75;
  double base = (1.0 / (2.0 * M_PI * vtsq)) * exp(-(vpar * vpar + 2.0 * mu) / (2.0 * vtsq));
  double mod = 1.0 + 0.15 * sin(2.0 * M_PI * x);
  fout[0] = base * mod;
  if (fabs(vpar) > 3.2 || mu > 20.0) {
    fout[0] = -0.25 / (2.0 * M_PI * vtsq);
  }
}

static void
eval_bfield_const(double t, const double *xn, double *restrict fout, void *ctx)
{
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = 1.0;
}

static void
eval_mapc2p(double t, const double *xn, double *restrict fout, void *ctx)
{
  (void)t;
  (void)ctx;
  fout[0] = xn[0];
  fout[1] = xn[1];
  fout[2] = xn[2];
}

static void
test_positivity_one(int cdim)
{
  int vdim = 2, ndim = cdim + vdim;
  double vpar_max = 6.0, mu_max = 36.0;
  double conf_lo[3] = {0.1, -0.5, -1.0};
  double conf_up[3] = {1.0, 0.5, 1.0};
  double lower[GKYL_MAX_DIM] = {0}, upper[GKYL_MAX_DIM] = {0};
  int cells[GKYL_MAX_DIM] = {0};
  for (int d = 0; d < cdim; ++d) {
    lower[d] = conf_lo[d];
    upper[d] = conf_up[d];
    cells[d] = 2;
  }
  lower[cdim] = -vpar_max;
  upper[cdim] = vpar_max;
  cells[cdim] = 4;
  lower[cdim + 1] = 0.0;
  upper[cdim + 1] = mu_max;
  cells[cdim + 1] = 4;

  struct gkyl_rect_grid grid, confGrid, velGrid;
  gkyl_rect_grid_init(&grid, ndim, lower, upper, cells);
  gkyl_rect_grid_init(&confGrid, cdim, lower, upper, cells);
  gkyl_rect_grid_init(&velGrid, vdim, &lower[cdim], &upper[cdim], &cells[cdim]);

  struct gkyl_basis basis, confBasis;
  gkyl_cart_modal_gkhybrid(&basis, cdim, vdim);
  gkyl_cart_modal_serendip(&confBasis, cdim, 1);

  int confGhost[GKYL_MAX_DIM] = {1, 1, 1};
  struct gkyl_range confLocal, confLocal_ext;
  gkyl_create_grid_ranges(&confGrid, confGhost, &confLocal_ext, &confLocal);
  int velGhost[2] = {0, 0};
  struct gkyl_range velLocal, velLocal_ext;
  gkyl_create_grid_ranges(&velGrid, velGhost, &velLocal_ext, &velLocal);
  int ghost[GKYL_MAX_DIM] = {0};
  for (int d = 0; d < cdim; ++d) {
    ghost[d] = 1;
  }
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  int this_cdim = cdim;
  struct gkyl_position_map *pmap = gkyl_position_map_null_new();
  struct gkyl_gk_geometry_inp geometry_input = {
    .geometry_id = GKYL_GEOMETRY_MAPC2P,
    .world = {0.0, 0.0, 0.0},
    .mapc2p = eval_mapc2p,
    .c2p_ctx = &this_cdim,
    .bfield_func = eval_bfield_const,
    .bfield_ctx = NULL,
    .basis = confBasis,
    .grid = confGrid,
    .local = confLocal,
    .local_ext = confLocal_ext,
    .global = confLocal,
    .global_ext = confLocal_ext,
    .position_map = pmap,
  };
  // For cdim < 3 the geometry lives on a 3D grid augmented with a thin alpha
  // direction, then deflates back to cdim. For cdim == 3, confGrid is already 3D.
  geometry_input.geo_grid =
    (cdim < 3) ? gkyl_gk_geometry_augment_grid(confGrid, geometry_input) : confGrid;
  gkyl_cart_modal_serendip(&geometry_input.geo_basis, 3, 1);
  int geo_ghost[3] = {1, 1, 1};
  gkyl_create_grid_ranges(
    &geometry_input.geo_grid, geo_ghost, &geometry_input.geo_global_ext,
    &geometry_input.geo_global
  );
  memcpy(&geometry_input.geo_local, &geometry_input.geo_global, sizeof(struct gkyl_range));
  memcpy(&geometry_input.geo_local_ext, &geometry_input.geo_global_ext,
         sizeof(struct gkyl_range));

  struct gk_geometry *gk_geom_3d = gkyl_gk_geometry_mapc2p_new(&geometry_input);
  struct gk_geometry *gk_geom_ho = (cdim < 3) ? gkyl_gk_geometry_deflate(gk_geom_3d, &geometry_input)
                                              : gkyl_gk_geometry_acquire(gk_geom_3d);
  gkyl_gk_geometry_release(gk_geom_3d);
  struct gk_geometry *gk_geom_dev = gkyl_gk_geometry_new(gk_geom_ho, &geometry_input, true);

  struct gkyl_mapc2p_inp c2p_in = {0};
  struct gkyl_velocity_map *gvm_ho =
    gkyl_velocity_map_new(c2p_in, grid, velGrid, local, local_ext, velLocal, velLocal_ext, false);
  struct gkyl_velocity_map *gvm_dev =
    gkyl_velocity_map_new(c2p_in, grid, velGrid, local, local_ext, velLocal, velLocal_ext, true);

  struct gkyl_array *distf_ho = mkarr(false, basis.num_basis, local_ext.volume);
  struct gkyl_array *distf_dev = mkarr(true, basis.num_basis, local_ext.volume);
  struct gkyl_array *distf_cmp = mkarr(false, basis.num_basis, local_ext.volume);
  struct gkyl_array *m0_ho = mkarr(false, confBasis.num_basis, confLocal_ext.volume);
  struct gkyl_array *m0_dev = mkarr(true, confBasis.num_basis, confLocal_ext.volume);
  struct gkyl_array *m0_cmp = mkarr(false, confBasis.num_basis, confLocal_ext.volume);
  struct gkyl_array *dm0_ho = mkarr(false, confBasis.num_basis, confLocal_ext.volume);
  struct gkyl_array *dm0_dev = mkarr(true, confBasis.num_basis, confLocal_ext.volume);
  struct gkyl_array *dm0_cmp = mkarr(false, confBasis.num_basis, confLocal_ext.volume);

  gkyl_proj_on_basis *proj_f = gkyl_proj_on_basis_new(
    &grid, &basis, 2, 1, eval_distf_neg, &this_cdim
  );
  gkyl_proj_on_basis_advance(proj_f, 0.0, &local, distf_ho);
  gkyl_proj_on_basis_release(proj_f);
  gkyl_array_copy(distf_dev, distf_ho);

  struct gkyl_positivity_shift_gyrokinetic *ps_ho = gkyl_positivity_shift_gyrokinetic_new(
    confBasis, basis, grid, 1.0, gk_geom_ho, gvm_ho, &confLocal_ext, false
  );
  struct gkyl_positivity_shift_gyrokinetic *ps_dev = gkyl_positivity_shift_gyrokinetic_new(
    confBasis, basis, grid, 1.0, gk_geom_dev, gvm_dev, &confLocal_ext, true
  );

  TEST_CHECK(gkyl_positivity_shift_gyrokinetic_has_fast_cu(ps_dev));

  gkyl_positivity_shift_gyrokinetic_advance(ps_ho, &confLocal, &local, distf_ho, m0_ho, dm0_ho);
  gkyl_positivity_shift_gyrokinetic_advance(ps_dev, &confLocal, &local, distf_dev, m0_dev, dm0_dev);

  gkyl_array_copy(distf_cmp, distf_dev);
  gkyl_array_copy(m0_cmp, m0_dev);
  gkyl_array_copy(dm0_cmp, dm0_dev);

  double ef = rel_l2(distf_ho, distf_cmp, &local);
  double em = rel_l2(m0_ho, m0_cmp, &confLocal);
  double ed = rel_l2(dm0_ho, dm0_cmp, &confLocal);
  TEST_CHECK(ef < 1e-12);
  TEST_CHECK(em < 1e-12);
  TEST_CHECK(ed < 1e-12);
  TEST_MSG("positivity %dx2v rel_l2 f=%.3e m0=%.3e dm0=%.3e", cdim, ef, em, ed);

  gkyl_array_release(distf_ho);
  gkyl_array_release(distf_dev);
  gkyl_array_release(distf_cmp);
  gkyl_array_release(m0_ho);
  gkyl_array_release(m0_dev);
  gkyl_array_release(m0_cmp);
  gkyl_array_release(dm0_ho);
  gkyl_array_release(dm0_dev);
  gkyl_array_release(dm0_cmp);
  gkyl_positivity_shift_gyrokinetic_release(ps_ho);
  gkyl_positivity_shift_gyrokinetic_release(ps_dev);
  gkyl_velocity_map_release(gvm_ho);
  gkyl_velocity_map_release(gvm_dev);
  gkyl_gk_geometry_release(gk_geom_ho);
  gkyl_gk_geometry_release(gk_geom_dev);
  gkyl_position_map_release(pmap);
}

static void
test_positivity_parity(void)
{
  test_positivity_one(2);
  test_positivity_one(3);
}

// ---------------------------------------------------------------------------
// Empty-range no-ops (sentinel buffers untouched).
// ---------------------------------------------------------------------------

static void
test_empty_ranges(void)
{
  struct gkyl_range empty;
  gkyl_range_init_from_shape(&empty, 1, (int[]){0});

  // Cross-BGK.
  {
    struct gkyl_basis cbasis;
    gkyl_cart_modal_serendip(&cbasis, 1, 1);
    struct gkyl_gyrokinetic_cross_prim_moms_bgk *up =
      gkyl_gyrokinetic_cross_prim_moms_bgk_cu_dev_new_with_vdim(&cbasis, 2);
    struct gkyl_array *self = mk_pattern(true, 3 * cbasis.num_basis, 3, 0.3);
    struct gkyl_array *other = mk_pattern(true, 3 * cbasis.num_basis, 3, 0.4);
    struct gkyl_array *out = mk_pattern(true, 3 * cbasis.num_basis, 3, 0.5);
    struct gkyl_array *before = mkarr(false, 3 * cbasis.num_basis, 3);
    struct gkyl_array *after = mkarr(false, 3 * cbasis.num_basis, 3);
    gkyl_array_copy(before, out);
    TEST_CHECK(gkyl_gyrokinetic_cross_prim_moms_bgk_advance_fast_cu(
      up, &empty, 0.5, 1.0, 1.0, self, 1.0, other, out));
    gkyl_array_copy(after, out);
    TEST_CHECK(array_identical(before, after));
    gkyl_array_release(self);
    gkyl_array_release(other);
    gkyl_array_release(out);
    gkyl_array_release(before);
    gkyl_array_release(after);
    gkyl_gyrokinetic_cross_prim_moms_bgk_release(up);
  }

  // Neutral-fluid primitive variables.
  {
    struct gkyl_basis cbasis;
    gkyl_cart_modal_serendip(&cbasis, 1, 1);
    struct gkyl_rect_grid grid;
    gkyl_rect_grid_init(&grid, 1, (double[]){0.0}, (double[]){1.0}, (int[]){2});
    struct gkyl_range rng, ext;
    gkyl_create_grid_ranges(&grid, (int[]){1}, &ext, &rng);
    struct gkyl_gk_neut_fluid_prim_vars *up = gkyl_gk_neut_fluid_prim_vars_new(
      1.4, 1.0, &cbasis, &grid, &rng, GKYL_GK_NEUT_FLUID_PRIM_VARS_UDRIFT, false, true
    );
    struct gkyl_array *moms = mk_pattern(true, 5 * cbasis.num_basis, ext.volume, 0.2);
    struct gkyl_array *out = mk_pattern(true, 3, ext.volume, 0.6);
    struct gkyl_array *before = mkarr(false, 3, ext.volume);
    struct gkyl_array *after = mkarr(false, 3, ext.volume);
    gkyl_array_copy(before, out);
    up->mem_range.volume = 0;
    TEST_CHECK(gkyl_gk_neut_fluid_prim_vars_udrift_advance_fast_cu(up, moms, out, 0));
    gkyl_array_copy(after, out);
    TEST_CHECK(array_identical(before, after));
    gkyl_array_release(moms);
    gkyl_array_release(out);
    gkyl_array_release(before);
    gkyl_array_release(after);
    gkyl_gk_neut_fluid_prim_vars_release(up);
  }

  // Radiation drag coefficient variables.
  {
    struct gkyl_basis cbasis, pbasis;
    gkyl_cart_modal_serendip(&cbasis, 1, 1);
    gkyl_cart_modal_gkhybrid(&pbasis, 1, 2);
    struct gkyl_rect_grid grid, cgrid, vgrid;
    gkyl_rect_grid_init(&grid, 3, (double[]){0, -1, 0}, (double[]){1, 1, 2}, (int[]){2, 2, 2});
    gkyl_rect_grid_init(&cgrid, 1, (double[]){0}, (double[]){1}, (int[]){2});
    gkyl_rect_grid_init(&vgrid, 2, (double[]){-1, 0}, (double[]){1, 2}, (int[]){2, 2});
    struct gkyl_range phase, phase_ext, conf, conf_ext, vel, vel_ext;
    gkyl_create_grid_ranges(&grid, (int[]){1, 0, 0}, &phase_ext, &phase);
    gkyl_create_grid_ranges(&cgrid, (int[]){1}, &conf_ext, &conf);
    gkyl_create_grid_ranges(&vgrid, (int[]){0, 0}, &vel_ext, &vel);
    struct gk_geometry geom = {0};
    struct gkyl_velocity_map vmap = {0};
    geom.ref_count = gkyl_ref_count_init(NULL);
    vmap.ref_count = gkyl_ref_count_init(NULL);
    struct gkyl_dg_calc_gk_rad_vars *up =
      gkyl_dg_calc_gk_rad_vars_new(&grid, &cbasis, &pbasis, -1.0, 1.0, &geom, &vmap, true);
    struct gkyl_array *vnu_surf = mk_pattern(true, 4, phase_ext.volume, 0.1);
    struct gkyl_array *vnu = mk_pattern(true, 12, phase_ext.volume, 0.2);
    struct gkyl_array *vsqnu_surf = mk_pattern(true, 6, phase_ext.volume, 0.3);
    struct gkyl_array *vsqnu = mk_pattern(true, 12, phase_ext.volume, 0.4);
    struct gkyl_array *before = mkarr(false, 12, phase_ext.volume);
    struct gkyl_array *after = mkarr(false, 12, phase_ext.volume);
    gkyl_array_copy(before, vnu);
    // Test each range independently empty and independently NULL through BOTH fast & _cu wrappers.
    TEST_CHECK(gkyl_dg_calc_gk_rad_vars_nu_advance_fast_cu(
      up, &conf, &empty, 0.5, 1.0, 1.0, 1.0, 1.0, vnu_surf, vnu, vsqnu_surf, vsqnu));
    TEST_CHECK(gkyl_dg_calc_gk_rad_vars_nu_advance_fast_cu(
      up, &empty, &phase, 0.5, 1.0, 1.0, 1.0, 1.0, vnu_surf, vnu, vsqnu_surf, vsqnu));
    TEST_CHECK(gkyl_dg_calc_gk_rad_vars_nu_advance_fast_cu(
      up, NULL, &phase, 0.5, 1.0, 1.0, 1.0, 1.0, vnu_surf, vnu, vsqnu_surf, vsqnu));
    TEST_CHECK(gkyl_dg_calc_gk_rad_vars_nu_advance_fast_cu(
      up, &conf, NULL, 0.5, 1.0, 1.0, 1.0, 1.0, vnu_surf, vnu, vsqnu_surf, vsqnu));
    gkyl_dg_calc_gk_rad_vars_nu_advance_cu(
      up, &empty, &phase, 0.5, 1.0, 1.0, 1.0, 1.0, vnu_surf, vnu, vsqnu_surf, vsqnu);
    gkyl_dg_calc_gk_rad_vars_nu_advance_cu(
      up, NULL, &phase, 0.5, 1.0, 1.0, 1.0, 1.0, vnu_surf, vnu, vsqnu_surf, vsqnu);
    gkyl_dg_calc_gk_rad_vars_nu_advance_cu(
      up, &conf, &empty, 0.5, 1.0, 1.0, 1.0, 1.0, vnu_surf, vnu, vsqnu_surf, vsqnu);
    gkyl_dg_calc_gk_rad_vars_nu_advance_cu(
      up, &conf, NULL, 0.5, 1.0, 1.0, 1.0, 1.0, vnu_surf, vnu, vsqnu_surf, vsqnu);
    TEST_CHECK(gkyl_dg_calc_gk_rad_vars_nI_nu_advance_fast_cu(
      up, &empty, &phase, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
      vnu_surf, vnu, vsqnu_surf, vsqnu, NULL, NULL));
    TEST_CHECK(gkyl_dg_calc_gk_rad_vars_nI_nu_advance_fast_cu(
      up, NULL, &phase, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
      vnu_surf, vnu, vsqnu_surf, vsqnu, NULL, NULL));
    TEST_CHECK(gkyl_dg_calc_gk_rad_vars_nI_nu_advance_fast_cu(
      up, &conf, &empty, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
      vnu_surf, vnu, vsqnu_surf, vsqnu, NULL, NULL));
    TEST_CHECK(gkyl_dg_calc_gk_rad_vars_nI_nu_advance_fast_cu(
      up, &conf, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
      vnu_surf, vnu, vsqnu_surf, vsqnu, NULL, NULL));
    gkyl_dg_calc_gk_rad_vars_nI_nu_advance_cu(
      up, &empty, &phase, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
      vnu_surf, vnu, vsqnu_surf, vsqnu, NULL, NULL);
    gkyl_dg_calc_gk_rad_vars_nI_nu_advance_cu(
      up, NULL, &phase, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
      vnu_surf, vnu, vsqnu_surf, vsqnu, NULL, NULL);
    gkyl_dg_calc_gk_rad_vars_nI_nu_advance_cu(
      up, &conf, &empty, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
      vnu_surf, vnu, vsqnu_surf, vsqnu, NULL, NULL);
    gkyl_dg_calc_gk_rad_vars_nI_nu_advance_cu(
      up, &conf, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
      vnu_surf, vnu, vsqnu_surf, vsqnu, NULL, NULL);
    gkyl_array_copy(after, vnu);
    TEST_CHECK(array_identical(before, after));
    gkyl_array_release(vnu_surf);
    gkyl_array_release(vnu);
    gkyl_array_release(vsqnu_surf);
    gkyl_array_release(vsqnu);
    gkyl_array_release(before);
    gkyl_array_release(after);
    gkyl_dg_calc_gk_rad_vars_release(up);
  }

  // Ionization / recombination: fake updaters with an empty conf range; the
  // launcher must return before touching any device data.
  {
    struct gkyl_dg_iz iz = {0};
    struct gkyl_range adas;
    gkyl_range_init_from_shape(&adas, 2, (int[]){2, 2});
    iz.cdim = 2;
    iz.poly_order = 1;
    iz.conf_rng = &empty;
    iz.adas_rng = adas;
    iz.ioniz_data = (struct gkyl_array *)&iz;
    struct gkyl_array *moms = mk_pattern(true, 8, 4, 0.2);
    struct gkyl_array *o1 = mk_pattern(true, 8, 4, 0.3);
    struct gkyl_array *o2 = mk_pattern(true, 8, 4, 0.4);
    struct gkyl_array *coef = mk_pattern(true, 8, 4, 0.5);
    struct gkyl_array *before = mkarr(false, 8, 4);
    struct gkyl_array *after = mkarr(false, 8, 4);
    gkyl_array_copy(before, coef);
    TEST_CHECK(gkyl_dg_iz_coll_fast_cu(&iz, moms, o1, o2, coef, NULL));
    gkyl_array_copy(after, coef);
    TEST_CHECK(array_identical(before, after));

    struct gkyl_dg_recomb rec = {0};
    rec.cdim = 2;
    rec.poly_order = 1;
    rec.conf_rng = &empty;
    rec.adas_rng = adas;
    rec.recomb_data = (struct gkyl_array *)&rec;
    struct gkyl_array *rcoef = mk_pattern(true, 8, 4, 0.6);
    gkyl_array_copy(before, rcoef);
    TEST_CHECK(gkyl_dg_recomb_coll_fast_cu(&rec, moms, rcoef, NULL));
    gkyl_array_copy(after, rcoef);
    TEST_CHECK(array_identical(before, after));

    gkyl_array_release(moms);
    gkyl_array_release(o1);
    gkyl_array_release(o2);
    gkyl_array_release(coef);
    gkyl_array_release(rcoef);
    gkyl_array_release(before);
    gkyl_array_release(after);
  }

  // Positivity shift: fake updater, empty conf/phase ranges.
  {
    struct gkyl_basis cbasis, pbasis;
    gkyl_cart_modal_serendip(&cbasis, 2, 1);
    gkyl_cart_modal_gkhybrid(&pbasis, 2, 2);
    struct gkyl_positivity_shift_gyrokinetic fake = {0};
    fake.cbasis = cbasis;
    fake.pbasis = pbasis;
    fake.shift_type = GKYL_POSITIVITY_SHIFT_TYPE_SHIFT_ONLY;
    struct gkyl_array *distf = mk_pattern(true, 24, 4, 0.2);
    struct gkyl_array *m0 = mk_pattern(true, 4, 4, 0.3);
    struct gkyl_array *dm0 = mk_pattern(true, 4, 4, 0.4);
    struct gkyl_array *before = mkarr(false, 24, 4);
    struct gkyl_array *after = mkarr(false, 24, 4);
    gkyl_array_copy(before, distf);
    struct gkyl_range non_empty;
    gkyl_range_init_from_shape(&non_empty, 2, (int[]){2, 2});
    TEST_CHECK(gkyl_positivity_shift_gyrokinetic_advance_fast_cu(
      &fake, &empty, &non_empty, distf, m0, dm0));
    TEST_CHECK(gkyl_positivity_shift_gyrokinetic_advance_fast_cu(
      &fake, NULL, &non_empty, distf, m0, dm0));
    TEST_CHECK(gkyl_positivity_shift_gyrokinetic_advance_fast_cu(
      &fake, &non_empty, &empty, distf, m0, dm0));
    TEST_CHECK(gkyl_positivity_shift_gyrokinetic_advance_fast_cu(
      &fake, &non_empty, NULL, distf, m0, dm0));
    gkyl_positivity_shift_gyrokinetic_advance_cu(&fake, &empty, &non_empty, distf, m0, dm0);
    gkyl_positivity_shift_gyrokinetic_advance_cu(&fake, NULL, &non_empty, distf, m0, dm0);
    gkyl_positivity_shift_gyrokinetic_advance_cu(&fake, &non_empty, &empty, distf, m0, dm0);
    gkyl_positivity_shift_gyrokinetic_advance_cu(&fake, &non_empty, NULL, distf, m0, dm0);
    gkyl_positivity_shift_gyrokinetic_quasineutrality_scale_cu(
      &fake, &empty, &non_empty, dm0, dm0, dm0, m0, distf);
    gkyl_positivity_shift_gyrokinetic_quasineutrality_scale_cu(
      &fake, NULL, &non_empty, dm0, dm0, dm0, m0, distf);
    gkyl_positivity_shift_gyrokinetic_quasineutrality_scale_cu(
      &fake, &non_empty, &empty, dm0, dm0, dm0, m0, distf);
    gkyl_positivity_shift_gyrokinetic_quasineutrality_scale_cu(
      &fake, &non_empty, NULL, dm0, dm0, dm0, m0, distf);
    gkyl_array_copy(after, distf);
    TEST_CHECK(array_identical(before, after));
    gkyl_array_release(distf);
    gkyl_array_release(m0);
    gkyl_array_release(dm0);
    gkyl_array_release(before);
    gkyl_array_release(after);
  }

  // Radiation drag hyper_dg callback: fake device equation, empty update range.
  {
    struct dg_rad_gyrokinetic_drag fake = {0};
    fake.cdim = 2;
    fake.pdim = 4;
    fake.poly_order = 1;
    fake.b_type = GKYL_BASIS_MODAL_SERENDIPITY;
    fake.vel_map = (const struct gkyl_velocity_map *)&fake;
    fake.auxfields.nvnu_surf = (const struct gkyl_array *)&fake;
    fake.auxfields.nvnu = (const struct gkyl_array *)&fake;
    fake.auxfields.nvsqnu_surf = (const struct gkyl_array *)&fake;
    fake.auxfields.nvsqnu = (const struct gkyl_array *)&fake;
    fake.eqn.ref_count.free = gkyl_rad_gyrokinetic_free;
    GKYL_SET_CU_ALLOC(fake.eqn.flags);

    struct gkyl_hyper_dg hdg = {0};
    hdg.equation = &fake.eqn;
    hdg.num_up_dirs = 2;
    hdg.update_dirs[0] = 2;
    hdg.update_dirs[1] = 3;
    hdg.zero_flux_flags[2] = hdg.zero_flux_flags[3] = 1;
    hdg.zero_flux_flags[6] = hdg.zero_flux_flags[7] = 1;
    hdg.update_vol_term = 1;

    struct gkyl_array *fIn = mk_pattern(true, 24, 4, 0.2);
    struct gkyl_array *cfl = mk_pattern(true, 1, 4, 0.3);
    struct gkyl_array *rhs = mk_pattern(true, 24, 4, 0.4);
    struct gkyl_array *before = mkarr(false, 24, 4);
    struct gkyl_array *after = mkarr(false, 24, 4);
    gkyl_array_copy(before, rhs);
    hdg.grid.lower[0] = 0.0;
    hdg.grid.upper[0] = 1.0;
    TEST_CHECK(gkyl_dg_rad_gyrokinetic_drag_try_fast_cu(&hdg, &empty, fIn, cfl, rhs));
    TEST_CHECK(gkyl_dg_rad_gyrokinetic_drag_try_fast_cu(&hdg, NULL, fIn, cfl, rhs));
    gkyl_array_copy(after, rhs);
    TEST_CHECK(array_identical(before, after));
    gkyl_array_release(fIn);
    gkyl_array_release(cfl);
    gkyl_array_release(rhs);
    gkyl_array_release(before);
    gkyl_array_release(after);
  }
}

static void
test_wave6_gk_neut_rad(void)
{
  test_predicates();
  test_cross_bgk_parity();
  test_nf_parity();
  test_rad_vars_parity();
  test_iz_recomb_parity();
  test_positivity_parity();
  test_empty_ranges();
}

#endif // GKYL_HAVE_CUDA

TEST_LIST = {
#ifdef GKYL_HAVE_CUDA
  {"wave6_gk_neut_rad", test_wave6_gk_neut_rad},
#endif
  {NULL, NULL},
};
