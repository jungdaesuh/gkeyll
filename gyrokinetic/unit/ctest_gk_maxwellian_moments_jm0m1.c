// Tests of gkyl_gk_maxwellian_moments_advance_with_jm0m1: the Maxwellian moments (n, u_par, T/m)
// computed from the J*M0 and J*M1 of a GKYL_F_MOMENT_M0M1M2 moment of f are bitwise those of
// gkyl_gk_maxwellian_moments_advance, which integrates f with the separate M0 and M1 kernels, on
// every cell of the extended configuration range (ghost cells included), with and without the
// division by the Jacobian, on uniform and mapped velocity grids. 3x2v p1 and 2x2v p2 on a sheared
// geometry with a random positive f, on the host (whose moment kernels the build compiles without
// value-changing FP optimizations), and with CUDA 3x2v p1 on the device, where the specialized
// moment kernel sums in a fixed order. The generic device moment kernel adds with atomics in no
// fixed order, so 2x2v p2 is not compared on the device.

#include <acutest.h>

#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_gk_geometry.h>
#include <gkyl_gk_geometry_mapc2p.h>
#include <gkyl_gk_maxwellian_moments.h>
#include <gkyl_mom_gyrokinetic.h>
#include <gkyl_position_map.h>
#include <gkyl_proj_on_basis.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_velocity_map.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

// Deterministic pseudorandom numbers (xorshift64*).
static uint64_t mmjm_rng = 0x9e3779b97f4a7c15ull;

static double
mmjm_rand(double lo, double hi)
{
  mmjm_rng ^= mmjm_rng >> 12;
  mmjm_rng ^= mmjm_rng << 25;
  mmjm_rng ^= mmjm_rng >> 27;
  uint64_t r = mmjm_rng * 0x2545f4914f6cdd1dull;
  return lo + (hi - lo) * (double)(r >> 11) * 0x1.0p-53;
}

// A sheared, toroidally curved geometry with a field of magnitude 1 + 0.1 x (as in
// ctest_mom_calc_gyrokinetic_3x2v).
static void
mmjm_mapc2p(double t, const double *xc, double *GKYL_RESTRICT xp, void *ctx)
{
  xp[0] = xc[0] * cos(0.5 * xc[2]);
  xp[1] = xc[0] * sin(0.5 * xc[2]);
  xp[2] = 0.2 * xc[0] - xc[1] + 0.1 * xc[2];
}

static void
mmjm_bfield(double t, const double *xc, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xc[0], phi = 0.5 * xc[2];
  double e3[3] = {-0.5 * x * sin(phi), 0.5 * x * cos(phi), 0.1};
  double e3_norm = sqrt(e3[0] * e3[0] + e3[1] * e3[1] + e3[2] * e3[2]);
  for (int i = 0; i < 3; ++i) {
    fout[i] = (1.0 + 0.1 * x) * e3[i] / e3_norm;
  }
}

// Nonuniform velocity grid: quadratic in vpar and mu.
static void
mmjm_vel_map(double t, const double *vc, double *GKYL_RESTRICT vp, void *ctx)
{
  vp[0] = (vc[0] < 0.0 ? -2.0 : 2.0) * vc[0] * vc[0];
  vp[1] = 1.5 * vc[1] * vc[1];
}

// Smooth non-separable sheared field magnitude and Jacobian for 2x p2 (gkyl_gk_geometry_mapc2p_new
// and gkyl_gk_geometry_deflate call gkyl_dg_inv_op_range, which has no p=2 serendipity kernel).
static void
mmjm_bmag_2x(double t, const double *xc, double *GKYL_RESTRICT fout, void *ctx)
{
  fout[0] = 1.0 + 0.1 * xc[0] + 0.05 * cos(0.7 * xc[0] + 0.9 * xc[1]);
}

static void
mmjm_jacobgeo_2x(double t, const double *xc, double *GKYL_RESTRICT fout, void *ctx)
{
  fout[0] = 1.2 + 0.15 * xc[0] - 0.08 * sin(0.6 * xc[0] - 0.8 * xc[1]);
}

static struct gkyl_array *
mmjm_mkarr(bool use_gpu, long ncomp, long size)
{
  return use_gpu ? gkyl_array_cu_dev_new(GKYL_DOUBLE, ncomp, size) :
                   gkyl_array_new(GKYL_DOUBLE, ncomp, size);
}

// True iff the two arrays (host or device) hold the same bytes.
static bool
mmjm_bitwise_equal(const struct gkyl_array *a, const struct gkyl_array *b)
{
  struct gkyl_array *a_ho = gkyl_array_new(GKYL_DOUBLE, a->ncomp, a->size);
  struct gkyl_array *b_ho = gkyl_array_new(GKYL_DOUBLE, b->ncomp, b->size);
  gkyl_array_copy(a_ho, a);
  gkyl_array_copy(b_ho, b);
  bool same = a->ncomp == b->ncomp && a->size == b->size &&
              memcmp(a_ho->data, b_ho->data, a->size * a->esznc) == 0;
  gkyl_array_release(a_ho);
  gkyl_array_release(b_ho);
  return same;
}

static void
test_jm0m1_case(int cdim, int poly_order, bool use_gpu, bool mapped_vel, bool divide_jacobgeo)
{
  const int vdim = 2, pdim = cdim + vdim;
  int cells_3x2v[] = {3, 4, 5, 6, 4};
  int ghost_3x2v[] = {1, 1, 1, 0, 0};
  double lower_3x2v[] = {0.5, -0.5, -1.0, -1.0, 0.0};
  double upper_3x2v[] = {1.0, 0.5, 1.0, 1.0, 1.0};

  int cells_2x2v[] = {3, 4, 8, 4};
  int ghost_2x2v[] = {1, 1, 0, 0};
  double lower_2x2v[] = {0.5, -1.0, -1.0, 0.0};
  double upper_2x2v[] = {1.0, 1.0, 1.0, 1.0};

  const int *cells = cdim == 3 ? cells_3x2v : cells_2x2v;
  const int *ghost = cdim == 3 ? ghost_3x2v : ghost_2x2v;
  const double *lower = cdim == 3 ? lower_3x2v : lower_2x2v;
  const double *upper = cdim == 3 ? upper_3x2v : upper_2x2v;
  const double mass = 0.7;

  struct gkyl_rect_grid conf_grid, phase_grid, vel_grid;
  struct gkyl_range conf_local, conf_local_ext, phase_local, phase_local_ext, vel_local,
    vel_local_ext;
  gkyl_rect_grid_init(&conf_grid, cdim, lower, upper, cells);
  gkyl_create_grid_ranges(&conf_grid, ghost, &conf_local_ext, &conf_local);
  gkyl_rect_grid_init(&phase_grid, pdim, lower, upper, cells);
  gkyl_create_grid_ranges(&phase_grid, ghost, &phase_local_ext, &phase_local);
  int vel_ghost[] = {0, 0};
  gkyl_rect_grid_init(&vel_grid, vdim, &lower[cdim], &upper[cdim], &cells[cdim]);
  gkyl_create_grid_ranges(&vel_grid, vel_ghost, &vel_local_ext, &vel_local);

  struct gkyl_basis conf_basis, phase_basis;
  gkyl_cart_modal_serendip(&conf_basis, cdim, poly_order);
  if (poly_order == 1) {
    gkyl_cart_modal_gkhybrid(&phase_basis, cdim, vdim);
  } else {
    gkyl_cart_modal_serendip(&phase_basis, pdim, poly_order);
  }

  struct gkyl_position_map *pmap = gkyl_position_map_null_new();
  struct gkyl_gk_geometry_inp geometry_inp = {
    .geometry_id = GKYL_GEOMETRY_MAPC2P,
    .world = {0.0, 0.0},
    .mapc2p = mmjm_mapc2p,
    .c2p_ctx = 0,
    .bfield_func = mmjm_bfield,
    .bfield_ctx = 0,
    .position_map = pmap,
    .grid = conf_grid,
    .local = conf_local,
    .local_ext = conf_local_ext,
    .global = conf_local,
    .global_ext = conf_local_ext,
    .basis = conf_basis,
  };
  struct gk_geometry *gk_geom_ho = 0;
  if (cdim == 3) {
    geometry_inp.geo_grid = conf_grid;
    geometry_inp.geo_local = conf_local;
    geometry_inp.geo_local_ext = conf_local_ext;
    geometry_inp.geo_global = conf_local;
    geometry_inp.geo_global_ext = conf_local_ext;
    geometry_inp.geo_basis = conf_basis;
    gk_geom_ho = gkyl_gk_geometry_mapc2p_new(&geometry_inp);
  } else {
    // gkyl_gk_geometry_mapc2p_new and gkyl_gk_geometry_deflate call gkyl_dg_inv_op_range, which
    // has no p=2 serendipity kernel; populate the 2x p2 fields moment calculation reads directly.
    gk_geom_ho = gkyl_gk_geometry_new(0, &geometry_inp, false);
    gkyl_proj_on_basis *proj_bmag =
      gkyl_proj_on_basis_new(&conf_grid, &conf_basis, poly_order + 1, 1, mmjm_bmag_2x, 0);
    gkyl_proj_on_basis *proj_jac =
      gkyl_proj_on_basis_new(&conf_grid, &conf_basis, poly_order + 1, 1, mmjm_jacobgeo_2x, 0);
    gkyl_proj_on_basis_advance(proj_bmag, 0.0, &conf_local_ext, gk_geom_ho->geo_corn.bmag);
    gkyl_proj_on_basis_advance(proj_bmag, 0.0, &conf_local_ext, gk_geom_ho->geo_int.bmag);
    gkyl_proj_on_basis_advance(proj_jac, 0.0, &conf_local_ext, gk_geom_ho->geo_int.jacobgeo);
    gkyl_proj_on_basis_release(proj_jac);
    gkyl_proj_on_basis_release(proj_bmag);
  }
  // On the host, gkyl_gk_geometry_new allocates a geometry without copying the host one's data:
  // use the host geometry itself.
  struct gk_geometry *gk_geom = use_gpu ? gkyl_gk_geometry_new(gk_geom_ho, &geometry_inp, true) :
                                          gkyl_gk_geometry_acquire(gk_geom_ho);

  struct gkyl_mapc2p_inp vel_c2p = {};
  if (mapped_vel) {
    vel_c2p.mapping = mmjm_vel_map;
  }
  struct gkyl_velocity_map *vel_map = gkyl_velocity_map_new(
    vel_c2p, phase_grid, vel_grid, phase_local, phase_local_ext, vel_local, vel_local_ext, use_gpu
  );

  // A random f (ghost cells included) with a dominant positive cell average, so that J*M0 is
  // positive and the weak divisions by it are well posed; the other coefficients are signed.
  struct gkyl_array *f_ho =
    gkyl_array_new(GKYL_DOUBLE, phase_basis.num_basis, phase_local_ext.volume);
  for (size_t i = 0; i < f_ho->size; ++i) {
    double *fc = gkyl_array_fetch(f_ho, i);
    fc[0] = mmjm_rand(1.0, 2.0);
    for (size_t k = 1; k < f_ho->ncomp; ++k) {
      fc[k] = mmjm_rand(-0.05, 0.05);
    }
  }
  struct gkyl_array *f = mmjm_mkarr(use_gpu, phase_basis.num_basis, phase_local_ext.volume);
  gkyl_array_copy(f, f_ho);

  // J*M0, J*M1, J*M2 of f with the combined kernel, as the LBO computes them.
  struct gkyl_mom_gyrokinetic *m012_calc = gkyl_mom_gyrokinetic_new(
    mass, 0.0, &conf_basis, &phase_basis, &phase_grid, vel_map, gk_geom, GKYL_F_MOMENT_M0M1M2,
    false, use_gpu
  );
  struct gkyl_array *jm012 = mmjm_mkarr(use_gpu, 3 * conf_basis.num_basis, conf_local_ext.volume);
  gkyl_mom_gyrokinetic_advance(m012_calc, &phase_local, &conf_local, NULL, f, jm012);

  struct gkyl_gk_maxwellian_moments_inp inp = {
    .phase_grid = &phase_grid,
    .conf_basis = &conf_basis,
    .phase_basis = &phase_basis,
    .conf_range = &conf_local,
    .conf_range_ext = &conf_local_ext,
    .gk_geom = gk_geom,
    .vel_map = vel_map,
    .mass = mass,
    .divide_jacobgeo = divide_jacobgeo,
    .use_gpu = use_gpu,
  };
  // One updater per path: the reference cannot leave in the reuse updater the J*M0 and J*M1 that
  // the reuse must copy from jm012.
  struct gkyl_gk_maxwellian_moments *mm_reuse = gkyl_gk_maxwellian_moments_inew(&inp);
  struct gkyl_gk_maxwellian_moments *mm_ref = gkyl_gk_maxwellian_moments_inew(&inp);

  // All outputs start from the same nonzero contents, so that a cell only one path writes shows
  // up as a difference.
  struct gkyl_array *moms_ref =
    mmjm_mkarr(use_gpu, 3 * conf_basis.num_basis, conf_local_ext.volume);
  struct gkyl_array *moms_reuse =
    mmjm_mkarr(use_gpu, 3 * conf_basis.num_basis, conf_local_ext.volume);
  struct gkyl_array *moms_other =
    mmjm_mkarr(use_gpu, 3 * conf_basis.num_basis, conf_local_ext.volume);
  gkyl_array_clear(moms_ref, 0.25);
  gkyl_array_clear(moms_reuse, 0.25);
  gkyl_array_clear(moms_other, 0.25);

  // The reuse updater first integrates another distribution (1.5 f), so it holds that J*M0 and
  // J*M1 when the reuse runs: a reuse that does not copy jm012 (or copies only part of it) keeps
  // them, and its density (or u_par, if only J*M1 is missing) is about 1.5 times the reference's.
  struct gkyl_array *f_other = mmjm_mkarr(use_gpu, phase_basis.num_basis, phase_local_ext.volume);
  gkyl_array_set(f_other, 1.5, f);
  gkyl_gk_maxwellian_moments_advance(mm_reuse, &phase_local, &conf_local, f_other, moms_other);

  gkyl_gk_maxwellian_moments_advance_with_jm0m1(
    mm_reuse, &phase_local, &conf_local, f, jm012, moms_reuse
  );
  gkyl_gk_maxwellian_moments_advance(mm_ref, &phase_local, &conf_local, f, moms_ref);
  TEST_CHECK(mmjm_bitwise_equal(moms_ref, moms_reuse));
  TEST_MSG(
    "cdim %d, p %d, use_gpu %d, mapped velocity %d, divide_jacobgeo %d", cdim, poly_order, use_gpu,
    mapped_vel, divide_jacobgeo
  );

  // Control: the moments depend on f, so the values the reuse updater held before the reuse
  // (those of 1.5 f) are not the result.
  TEST_CHECK(!mmjm_bitwise_equal(moms_other, moms_reuse));

  gkyl_array_release(f_other);
  gkyl_array_release(moms_other);
  gkyl_array_release(moms_reuse);
  gkyl_array_release(moms_ref);
  gkyl_gk_maxwellian_moments_release(mm_ref);
  gkyl_gk_maxwellian_moments_release(mm_reuse);
  gkyl_array_release(jm012);
  gkyl_mom_gyrokinetic_release(m012_calc);
  gkyl_array_release(f);
  gkyl_array_release(f_ho);
  gkyl_velocity_map_release(vel_map);
  gkyl_gk_geometry_release(gk_geom);
  gkyl_gk_geometry_release(gk_geom_ho);
  gkyl_position_map_release(pmap);
}

static void
test_3x2v_host(void)
{
  mmjm_rng = 0x9e3779b97f4a7c15ull;
  for (int mapped = 0; mapped < 2; ++mapped) {
    for (int div = 0; div < 2; ++div) {
      test_jm0m1_case(3, 1, false, mapped, div);
    }
  }
}

static void
test_2x2v_p2_host(void)
{
  mmjm_rng = 0x9e3779b97f4a7c15ull;
  for (int mapped = 0; mapped < 2; ++mapped) {
    for (int div = 0; div < 2; ++div) {
      test_jm0m1_case(2, 2, false, mapped, div);
    }
  }
}

#ifdef GKYL_HAVE_CUDA
static void
test_3x2v_device(void)
{
  mmjm_rng = 0x9e3779b97f4a7c15ull;
  for (int mapped = 0; mapped < 2; ++mapped) {
    for (int div = 0; div < 2; ++div) {
      test_jm0m1_case(3, 1, true, mapped, div);
    }
  }
}
#endif

TEST_LIST = {
  {"test_3x2v_host", test_3x2v_host},
  {"test_2x2v_p2_host", test_2x2v_p2_host},
#ifdef GKYL_HAVE_CUDA
  {"test_3x2v_device", test_3x2v_device},
#endif
  {NULL, NULL}
};
