// Wave 5 unit test: non-RDC fast paths for the gyrokinetic anomalous-diffusion hyper_dg update and
// boundary flux, and for the specialized 2x2v p1 Maxwellian projection. Positive activation probes,
// CPU-vs-GPU parity, empty-range no-ops and unsupported-configuration fallback.

#include <acutest.h>
#include <math.h>
#include <string.h>

#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_boundary_flux.h>
#include <gkyl_boundary_flux_priv.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_dg_geom.h>
#include <gkyl_dg_gyrokinetic.h>
#include <gkyl_dg_updater_gk_anomalous_diffusion.h>
#include <gkyl_dg_updater_gk_anomalous_diffusion_priv.h>
#include <gkyl_dg_updater_gyrokinetic.h>
#include <gkyl_fem_parproj.h>
#include <gkyl_fem_parproj_kernels.h>
#include <gkyl_gk_anomalous_diffusion.h>
#include <gkyl_gk_anomalous_diffusion_priv.h>
#include <gkyl_gk_bc_type.h>
#include <gkyl_gk_collisionless_flux.h>
#include <gkyl_gk_collisionless_fused_2x2v_priv.h>
#include <gkyl_gk_dg_geom.h>
#include <gkyl_gk_geometry.h>
#include <gkyl_gk_geometry_mapc2p.h>
#include <gkyl_gk_maxwellian_proj_on_basis.h>
#include <gkyl_gk_maxwellian_proj_on_basis_priv.h>
#include <gkyl_hyper_dg_priv.h>
#include <gkyl_mat.h>
#include <gkyl_position_map.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_velocity_map.h>

#ifdef GKYL_HAVE_CUDA
bool gkyl_gk_anomalous_diffusion_is_fast_cu(const struct gkyl_dg_eqn *eqn);
bool gkyl_gk_maxwellian_proj_on_basis_is_fast_cu(
  const struct gkyl_gk_maxwellian_proj_on_basis *up
);
bool gkyl_hyper_dg_is_fast_cu(const struct gkyl_hyper_dg *up);
bool gkyl_boundary_flux_is_fast_cu(const struct gkyl_boundary_flux *up);
struct gk_max_proj_2x2v;
struct gk_max_proj_2x2v *gk_max_proj_2x2v_cu_dev_new(
  const struct gkyl_gk_maxwellian_proj_on_basis_inp *inp, const struct gkyl_array *ordinates_ho,
  const struct gkyl_array *conf_ordinates_ho, const struct gkyl_array *conf_basis_at_ords_ho,
  const struct gkyl_mat *nodal_to_modal_ho
);
void gk_max_proj_2x2v_release(struct gk_max_proj_2x2v *proj);
#endif

static struct gkyl_array *
mkarr(bool use_gpu, long nc, long size)
{
  return use_gpu ? gkyl_array_cu_dev_new(GKYL_DOUBLE, nc, size) :
                   gkyl_array_new(GKYL_DOUBLE, nc, size);
}

static double
rel_l2_range(const struct gkyl_array *a, const struct gkyl_array *b, const struct gkyl_range *rng)
{
  double num = 0.0, den = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, rng);
  while (gkyl_range_iter_next(&iter)) {
    const long l = gkyl_range_idx(rng, iter.idx);
    const double *ad = (const double *)gkyl_array_cfetch(a, l);
    const double *bd = (const double *)gkyl_array_cfetch(b, l);
    for (size_t k = 0; k < a->ncomp; k++) {
      const double d = ad[k] - bd[k];
      num += d * d;
      den += bd[k] * bd[k];
    }
  }
  return sqrt(num) / (sqrt(den) > 0.0 ? sqrt(den) : 1.0);
}

static void
fill_det(struct gkyl_array *arr, double scale, double freq)
{
  double *d = (double *)arr->data;
  const long n = (long)(arr->ncomp * arr->size);
  for (long i = 0; i < n; i++) {
    d[i] = scale * (0.5 + 0.4 * sin(freq * (double)(i + 1)));
  }
}

// R2-06 / R2-07 / R2-09: 64-bit FEM parproj node-count/l2g + non-unit parallel range + singleton
// Dirichlet (CPU unconditionally; GPU parity when GKYL_HAVE_CUDA is enabled).
static void
test_fem_parproj_contracts(void)
{
  // R2-09: 64-bit arithmetic without signed 32-bit overflow.
  const int big_n = 1073741824; // 2^30
  TEST_CHECK(fem_parproj_num_nodes_global_2x_ser_p1_periodicy(big_n) == 2147483648L);
  TEST_CHECK(fem_parproj_num_nodes_global_2x_ser_p1_nonperiodicy(big_n) == 2147483650L);
  long gidx[4] = {0};
  fem_parproj_local_to_global_2x_ser_p1_iny_periodicy(big_n + 1, big_n, gidx);
  TEST_CHECK(gidx[0] == 2147483648L && gidx[1] == 2147483649L && gidx[2] == 2147483650L &&
             gidx[3] == 2147483651L);

  // R2-07: Singleton parallel cell (parnum_cells=1) with DIRICHLET_GHOST (lo=1.0, up=9.0, rho=0).
  {
    int cells1[1] = {1}, ghost1[1] = {1};
    double lo1[1] = {0.0}, hi1[1] = {1.0};
    struct gkyl_rect_grid grid1;
    gkyl_rect_grid_init(&grid1, 1, lo1, hi1, cells1);
    struct gkyl_range rng1, rng1_ext;
    gkyl_create_grid_ranges(&grid1, ghost1, &rng1_ext, &rng1);
    struct gkyl_basis b1;
    gkyl_cart_modal_serendip(&b1, 1, 1);

    struct gkyl_array *rhs_h = mkarr(false, b1.num_basis, rng1_ext.volume);
    struct gkyl_array *bc_h = mkarr(false, b1.num_basis, rng1_ext.volume);
    struct gkyl_array *phi_h = mkarr(false, b1.num_basis, rng1_ext.volume);
    gkyl_array_clear(rhs_h, 0.0);
    gkyl_array_clear(bc_h, 0.0);
    gkyl_array_clear(phi_h, 0.0);
    // Constant 1.0 in lower ghost (idx=0) and 9.0 in upper ghost (idx=2): modal c0 = val * sqrt(2).
    ((double *)gkyl_array_fetch(bc_h, gkyl_range_idx(&rng1_ext, (int[]){0})))[0] = 1.0 * sqrt(2.0);
    ((double *)gkyl_array_fetch(bc_h, gkyl_range_idx(&rng1_ext, (int[]){2})))[0] = 9.0 * sqrt(2.0);

    struct gkyl_fem_parproj *pp_h = gkyl_fem_parproj_new(
      &rng1, &grid1, &b1, GKYL_FEM_PARPROJ_DIRICHLET_GHOST, NULL, NULL, NULL, false
    );
    gkyl_fem_parproj_set_rhs(pp_h, rhs_h, bc_h);
    gkyl_fem_parproj_solve(pp_h, phi_h);
    const double *c_h = (const double *)gkyl_array_cfetch(phi_h, gkyl_range_idx(&rng1, (int[]){1}));
    const double v_lo_h = b1.eval_expand((double[]){-1.0}, c_h);
    const double v_up_h = b1.eval_expand((double[]){1.0}, c_h);
    TEST_CHECK(fabs(v_lo_h - 1.0) < 1e-12 && fabs(v_up_h - 9.0) < 1e-12);
    TEST_MSG("1x singleton Dirichlet CPU: lo=%.12g up=%.12g", v_lo_h, v_up_h);

#ifdef GKYL_HAVE_CUDA
    struct gkyl_array *rhs_d = mkarr(true, b1.num_basis, rng1_ext.volume);
    struct gkyl_array *bc_d = mkarr(true, b1.num_basis, rng1_ext.volume);
    struct gkyl_array *phi_d = mkarr(true, b1.num_basis, rng1_ext.volume);
    struct gkyl_array *phi_g = mkarr(false, b1.num_basis, rng1_ext.volume);
    gkyl_array_copy(rhs_d, rhs_h);
    gkyl_array_copy(bc_d, bc_h);
    gkyl_array_clear(phi_d, 0.0);
    struct gkyl_fem_parproj *pp_d = gkyl_fem_parproj_new(
      &rng1, &grid1, &b1, GKYL_FEM_PARPROJ_DIRICHLET_GHOST, NULL, NULL, NULL, true
    );
    gkyl_fem_parproj_set_rhs(pp_d, rhs_d, bc_d);
    gkyl_fem_parproj_solve(pp_d, phi_d);
    gkyl_array_copy(phi_g, phi_d);
    TEST_CHECK(rel_l2_range(phi_g, phi_h, &rng1) < 1e-12);
    gkyl_fem_parproj_release(pp_d);
    gkyl_array_release(rhs_d);
    gkyl_array_release(bc_d);
    gkyl_array_release(phi_d);
    gkyl_array_release(phi_g);
#endif
    gkyl_fem_parproj_release(pp_h);
    gkyl_array_release(rhs_h);
    gkyl_array_release(bc_h);
    gkyl_array_release(phi_h);
  }

  // R2-06 + R2-07 on 2x_ser_p1: non-unit parallel sub-range 2..4 (periodic & Dirichlet) AND
  // singleton parallel cell (parnum_cells=1, DIRICHLET_GHOST lo=1, up=9).
  {
    int cells2[2] = {3, 5}, ghost2[2] = {1, 1};
    double lo2[2] = {0.0, 0.0}, hi2[2] = {1.0, 1.0};
    struct gkyl_rect_grid grid2;
    gkyl_rect_grid_init(&grid2, 2, lo2, hi2, cells2);
    struct gkyl_range rng2, rng2_ext;
    gkyl_create_grid_ranges(&grid2, ghost2, &rng2_ext, &rng2);
    struct gkyl_basis b2;
    gkyl_cart_modal_serendip(&b2, 2, 1);

    // Non-unit sub-range y in [2, 4] (parnum_cells=3, lower[1]=2, upper[1]=4).
    struct gkyl_range sub_r;
    gkyl_sub_range_init(&sub_r, &rng2_ext, (int[]){1, 2}, (int[]){3, 4});
    struct gkyl_array *rhs_h = mkarr(false, b2.num_basis, rng2_ext.volume);
    struct gkyl_array *phi_h = mkarr(false, b2.num_basis, rng2_ext.volume);
    fill_det(rhs_h, 1.0, 0.29);
    gkyl_array_clear(phi_h, 0.0);
    struct gkyl_fem_parproj *pp_h =
      gkyl_fem_parproj_new(&sub_r, &grid2, &b2, GKYL_FEM_PARPROJ_PERIODIC, NULL, NULL, NULL, false);
    gkyl_fem_parproj_set_rhs(pp_h, rhs_h, NULL);
    gkyl_fem_parproj_solve(pp_h, phi_h);
#ifdef GKYL_HAVE_CUDA
    struct gkyl_array *rhs_d = mkarr(true, b2.num_basis, rng2_ext.volume);
    struct gkyl_array *phi_d = mkarr(true, b2.num_basis, rng2_ext.volume);
    struct gkyl_array *phi_g = mkarr(false, b2.num_basis, rng2_ext.volume);
    gkyl_array_copy(rhs_d, rhs_h);
    gkyl_array_clear(phi_d, 0.0);
    struct gkyl_fem_parproj *pp_d =
      gkyl_fem_parproj_new(&sub_r, &grid2, &b2, GKYL_FEM_PARPROJ_PERIODIC, NULL, NULL, NULL, true);
    gkyl_fem_parproj_set_rhs(pp_d, rhs_d, NULL);
    gkyl_fem_parproj_solve(pp_d, phi_d);
    gkyl_array_copy(phi_g, phi_d);
    const double err_sub = rel_l2_range(phi_g, phi_h, &sub_r);
    TEST_CHECK(err_sub < 1e-12);
    TEST_MSG("2x non-unit periodic [2..4] err=%.3e", err_sub);
    gkyl_fem_parproj_release(pp_d);
    gkyl_array_release(rhs_d);
    gkyl_array_release(phi_d);
    gkyl_array_release(phi_g);
#endif
    gkyl_fem_parproj_release(pp_h);

    // Singleton 2x DIRICHLET_GHOST at non-unit parallel index y=3 (lo ghost y=2 -> 1.0, up y=4 -> 9.0).
    struct gkyl_range sgl_r;
    gkyl_sub_range_init(&sgl_r, &rng2_ext, (int[]){1, 3}, (int[]){3, 3});
    struct gkyl_array *bc2_h = mkarr(false, b2.num_basis, rng2_ext.volume);
    gkyl_array_clear(rhs_h, 0.0);
    gkyl_array_clear(bc2_h, 0.0);
    gkyl_array_clear(phi_h, 0.0);
    for (int ix = 1; ix <= 3; ++ix) {
      ((double *)gkyl_array_fetch(bc2_h, gkyl_range_idx(&rng2_ext, (int[]){ix, 2})))[0] = 1.0 * 2.0;
      ((double *)gkyl_array_fetch(bc2_h, gkyl_range_idx(&rng2_ext, (int[]){ix, 4})))[0] = 9.0 * 2.0;
    }
    struct gkyl_fem_parproj *ps_h = gkyl_fem_parproj_new(
      &sgl_r, &grid2, &b2, GKYL_FEM_PARPROJ_DIRICHLET_GHOST, NULL, NULL, NULL, false
    );
    gkyl_fem_parproj_set_rhs(ps_h, rhs_h, bc2_h);
    gkyl_fem_parproj_solve(ps_h, phi_h);
    const double *c2 = (const double *)gkyl_array_cfetch(phi_h, gkyl_range_idx(&sgl_r, (int[]){2, 3}));
    TEST_CHECK(fabs(b2.eval_expand((double[]){0.0, -1.0}, c2) - 1.0) < 1e-12);
    TEST_CHECK(fabs(b2.eval_expand((double[]){0.0, 1.0}, c2) - 9.0) < 1e-12);
#ifdef GKYL_HAVE_CUDA
    struct gkyl_array *rhs2_d = mkarr(true, b2.num_basis, rng2_ext.volume);
    struct gkyl_array *bc2_d = mkarr(true, b2.num_basis, rng2_ext.volume);
    struct gkyl_array *phi2_d = mkarr(true, b2.num_basis, rng2_ext.volume);
    struct gkyl_array *phi2_g = mkarr(false, b2.num_basis, rng2_ext.volume);
    gkyl_array_copy(rhs2_d, rhs_h);
    gkyl_array_copy(bc2_d, bc2_h);
    gkyl_array_clear(phi2_d, 0.0);
    struct gkyl_fem_parproj *ps_d = gkyl_fem_parproj_new(
      &sgl_r, &grid2, &b2, GKYL_FEM_PARPROJ_DIRICHLET_GHOST, NULL, NULL, NULL, true
    );
    gkyl_fem_parproj_set_rhs(ps_d, rhs2_d, bc2_d);
    gkyl_fem_parproj_solve(ps_d, phi2_d);
    gkyl_array_copy(phi2_g, phi2_d);
    TEST_CHECK(rel_l2_range(phi2_g, phi_h, &sgl_r) < 1e-12);
    gkyl_fem_parproj_release(ps_d);
    gkyl_array_release(rhs2_d);
    gkyl_array_release(bc2_d);
    gkyl_array_release(phi2_d);
    gkyl_array_release(phi2_g);
#endif
    gkyl_fem_parproj_release(ps_h);
    gkyl_array_release(bc2_h);
    gkyl_array_release(rhs_h);
    gkyl_array_release(phi_h);
  }
}

#ifdef GKYL_HAVE_CUDA
// Anomalous-diffusion hyper_dg: positive activation, parity for the volume + local boundary
// surface terms, empty-range no-op and unsupported-object fallback.
static void
test_anom_diff_hyper_dg(void)
{
  int cells[4] = {4, 4, 4, 4};
  int ghost[4] = {1, 1, 0, 0};
  double lower[4] = {0.0, 0.0, -2.0, 0.0};
  double upper[4] = {1.0, 1.0, 2.0, 1.0};

  struct gkyl_rect_grid cgrid, pgrid;
  gkyl_rect_grid_init(&cgrid, 2, lower, upper, cells);
  gkyl_rect_grid_init(&pgrid, 4, lower, upper, cells);

  struct gkyl_range crng, crng_ext, prng, prng_ext;
  int cghost[2] = {1, 1};
  gkyl_create_grid_ranges(&cgrid, cghost, &crng_ext, &crng);
  gkyl_create_grid_ranges(&pgrid, ghost, &prng_ext, &prng);

  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, 2, 1);
  gkyl_cart_modal_gkhybrid(&pbasis, 2, 2);

  struct gkyl_array *nu_h = mkarr(false, cbasis.num_basis, crng_ext.volume);
  struct gkyl_array *nu_d = mkarr(true, cbasis.num_basis, crng_ext.volume);
  struct gkyl_array *jinv_h = mkarr(false, cbasis.num_basis, crng_ext.volume);
  struct gkyl_array *jinv_d = mkarr(true, cbasis.num_basis, crng_ext.volume);
  fill_det(nu_h, 0.7, 0.31);
  fill_det(jinv_h, 1.3, 0.17);
  gkyl_array_copy(nu_d, nu_h);
  gkyl_array_copy(jinv_d, jinv_h);

  struct gkyl_dg_updater_gk_anomalous_diffusion *up_h =
    gkyl_dg_updater_gk_anomalous_diffusion_new(
      &pgrid, &pbasis, &cbasis, &crng_ext, GKYL_BC_GK_SPECIES_COPY, GKYL_BC_GK_SPECIES_COPY,
      nu_h, jinv_h, false
    );
  struct gkyl_dg_updater_gk_anomalous_diffusion *up_d =
    gkyl_dg_updater_gk_anomalous_diffusion_new(
      &pgrid, &pbasis, &cbasis, &crng_ext, GKYL_BC_GK_SPECIES_COPY, GKYL_BC_GK_SPECIES_COPY,
      nu_d, jinv_d, true
    );

  TEST_CHECK(gkyl_gk_anomalous_diffusion_is_fast_cu(up_d->dgeqn));
  TEST_CHECK(gkyl_hyper_dg_is_fast_cu(up_d->hyperdg));
  TEST_CHECK(!gkyl_gk_anomalous_diffusion_is_fast_cu(up_h->dgeqn));

  struct gkyl_array *fin_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *fin_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *rhs_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *rhs_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *rhs_g = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *rhs_hold = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *cfl_h = mkarr(false, 1, prng_ext.volume);
  struct gkyl_array *cfl_d = mkarr(true, 1, prng_ext.volume);
  struct gkyl_array *cfl_g = mkarr(false, 1, prng_ext.volume);
  fill_det(fin_h, 2.0, 0.23);
  gkyl_array_copy(fin_d, fin_h);
  gkyl_array_clear(rhs_h, 0.0);
  gkyl_array_clear(rhs_d, 0.0);
  gkyl_array_clear(cfl_h, 0.0);
  gkyl_array_clear(cfl_d, 0.0);

  gkyl_dg_updater_gk_anomalous_diffusion_advance(up_h, &prng, fin_h, cfl_h, rhs_h);
  gkyl_dg_updater_gk_anomalous_diffusion_advance(up_d, &prng, fin_d, cfl_d, rhs_d);
  gkyl_array_copy(rhs_g, rhs_d);
  gkyl_array_copy(cfl_g, cfl_d);

  const double err_rhs = rel_l2_range(rhs_g, rhs_h, &prng);
  const double err_cfl = rel_l2_range(cfl_g, cfl_h, &prng);
  TEST_CHECK(err_rhs < 1e-12);
  TEST_CHECK(err_cfl < 1e-12);
  TEST_MSG("anom_diff hyper_dg rhs err=%.3e cfl err=%.3e", err_rhs, err_cfl);

  // Empty update range: clean no-op, output untouched.
  gkyl_array_copy(rhs_hold, rhs_d);
  struct gkyl_range empty = prng;
  empty.volume = 0;
  gkyl_dg_updater_gk_anomalous_diffusion_advance(up_d, &empty, fin_d, cfl_d, rhs_d);
  gkyl_array_copy(rhs_g, rhs_d);
  TEST_CHECK(rel_l2_range(rhs_g, rhs_hold, &prng_ext) == 0.0);

  // Unsupported object: the fast-path probe declines.
  struct gkyl_dg_eqn dummy;
  memset(&dummy, 0, sizeof(dummy));
  TEST_CHECK(!gkyl_gk_anomalous_diffusion_is_fast_cu(&dummy));
  TEST_CHECK(!gkyl_gk_anomalous_diffusion_is_fast_cu(NULL));

  gkyl_dg_updater_gk_anomalous_diffusion_release(up_h);
  gkyl_dg_updater_gk_anomalous_diffusion_release(up_d);
  gkyl_array_release(nu_h);
  gkyl_array_release(nu_d);
  gkyl_array_release(jinv_h);
  gkyl_array_release(jinv_d);
  gkyl_array_release(fin_h);
  gkyl_array_release(fin_d);
  gkyl_array_release(rhs_h);
  gkyl_array_release(rhs_d);
  gkyl_array_release(rhs_g);
  gkyl_array_release(rhs_hold);
  gkyl_array_release(cfl_h);
  gkyl_array_release(cfl_d);
  gkyl_array_release(cfl_g);
}

// Anomalous-diffusion boundary flux through the same non-RDC path.
static void
test_anom_diff_boundary_flux(void)
{
  int cells[4] = {4, 4, 4, 4};
  int ghost[4] = {1, 1, 0, 0};
  double lower[4] = {0.0, 0.0, -2.0, 0.0};
  double upper[4] = {1.0, 1.0, 2.0, 1.0};

  struct gkyl_rect_grid cgrid, pgrid;
  gkyl_rect_grid_init(&cgrid, 2, lower, upper, cells);
  gkyl_rect_grid_init(&pgrid, 4, lower, upper, cells);

  struct gkyl_range crng, crng_ext, prng, prng_ext;
  int cghost[2] = {1, 1};
  gkyl_create_grid_ranges(&cgrid, cghost, &crng_ext, &crng);
  gkyl_create_grid_ranges(&pgrid, ghost, &prng_ext, &prng);

  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, 2, 1);
  gkyl_cart_modal_gkhybrid(&pbasis, 2, 2);

  struct gkyl_array *nu_h = mkarr(false, cbasis.num_basis, crng_ext.volume);
  struct gkyl_array *nu_d = mkarr(true, cbasis.num_basis, crng_ext.volume);
  struct gkyl_array *jinv_h = mkarr(false, cbasis.num_basis, crng_ext.volume);
  struct gkyl_array *jinv_d = mkarr(true, cbasis.num_basis, crng_ext.volume);
  fill_det(nu_h, 0.6, 0.29);
  fill_det(jinv_h, 1.1, 0.19);
  gkyl_array_copy(nu_d, nu_h);
  gkyl_array_copy(jinv_d, jinv_h);

  struct gkyl_dg_eqn *eqn_h = gkyl_gk_anomalous_diffusion_new(
    &pbasis, &cbasis, &crng_ext, GKYL_BC_GK_SPECIES_COPY, GKYL_BC_GK_SPECIES_COPY, false
  );
  struct gkyl_dg_eqn *eqn_d = gkyl_gk_anomalous_diffusion_new(
    &pbasis, &cbasis, &crng_ext, GKYL_BC_GK_SPECIES_COPY, GKYL_BC_GK_SPECIES_COPY, true
  );
  gkyl_gk_anomalous_diffusion_set_auxfields(
    eqn_h, (struct gkyl_gk_anomalous_diffusion_auxfields){.nu = nu_h, .jacobgeo_inv = jinv_h}
  );
  gkyl_gk_anomalous_diffusion_set_auxfields(
    eqn_d, (struct gkyl_gk_anomalous_diffusion_auxfields){.nu = nu_d, .jacobgeo_inv = jinv_d}
  );

  int sghost[4] = {1, 1, 0, 0};
  struct gkyl_range skin_r, ghost_r;
  gkyl_skin_ghost_ranges(&skin_r, &ghost_r, 0, GKYL_LOWER_EDGE, &prng_ext, sghost);

  const struct gkyl_dg_eqn *eqns_h[] = {eqn_h};
  const struct gkyl_dg_eqn *eqns_d[] = {eqn_d};
  struct gkyl_boundary_flux *bf_h =
    gkyl_boundary_flux_new(0, GKYL_LOWER_EDGE, &pgrid, &skin_r, &ghost_r, 1, eqns_h, false);
  struct gkyl_boundary_flux *bf_d =
    gkyl_boundary_flux_new(0, GKYL_LOWER_EDGE, &pgrid, &skin_r, &ghost_r, 1, eqns_d, true);

  TEST_CHECK(gkyl_boundary_flux_is_fast_cu(bf_d));

  struct gkyl_array *fin_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *fin_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *out_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *out_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *out_g = mkarr(false, pbasis.num_basis, prng_ext.volume);
  fill_det(fin_h, 1.5, 0.37);
  gkyl_array_copy(fin_d, fin_h);
  gkyl_array_clear(out_h, 0.0);
  gkyl_array_clear(out_d, 0.0);

  gkyl_boundary_flux_advance(bf_h, fin_h, out_h);
  gkyl_boundary_flux_advance(bf_d, fin_d, out_d);
  gkyl_array_copy(out_g, out_d);

  const double err = rel_l2_range(out_g, out_h, &ghost_r);
  TEST_CHECK(err < 1e-12);
  TEST_MSG("anom_diff boundary_flux err=%.3e", err);

  gkyl_boundary_flux_release(bf_h);
  gkyl_boundary_flux_release(bf_d);
  gkyl_dg_eqn_release(eqn_h);
  gkyl_dg_eqn_release(eqn_d);
  gkyl_array_release(nu_h);
  gkyl_array_release(nu_d);
  gkyl_array_release(jinv_h);
  gkyl_array_release(jinv_d);
  gkyl_array_release(fin_h);
  gkyl_array_release(fin_d);
  gkyl_array_release(out_h);
  gkyl_array_release(out_d);
  gkyl_array_release(out_g);
}

static void
gk_mapc2p(double t, const double *xc, double *GKYL_RESTRICT xp, void *ctx)
{
  (void)t;
  (void)ctx;
  xp[0] = xc[0];
  xp[1] = xc[1];
  xp[2] = xc[2];
}

static void
gk_bfield_func(double t, const double *xc, double *GKYL_RESTRICT fout, void *ctx)
{
  (void)t;
  (void)xc;
  (void)ctx;
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = 1.0;
}

// Specialized 2x2v p1 Maxwellian projection: positive activation + CPU-vs-GPU parity, empty-range
// no-op and unsupported-basis fallback of the specialized constructor.
static void
test_maxwellian_proj_2x2v(void)
{
  const int cdim = 2, vdim = 2, pdim = cdim + vdim;
  int cells[5] = {3, 3, 3, 2, 1};
  int ghost[5] = {1, 1, 1, 0, 0};
  double lower[5] = {0.0, 0.0, -2.0, 0.0, 0.0};
  double upper[5] = {1.0, 1.0, 2.0, 1.0, 1.0};

  struct gkyl_rect_grid cgrid, pgrid, vgrid;
  gkyl_rect_grid_init(&cgrid, cdim, lower, upper, cells);
  gkyl_rect_grid_init(&pgrid, pdim, lower, upper, cells);
  gkyl_rect_grid_init(&vgrid, vdim, lower + cdim, upper + cdim, cells + cdim);

  int cghost[2] = {1, 1}, pghost[4] = {1, 1, 0, 0}, vghost[2] = {0, 0};
  struct gkyl_range crng, crng_ext, prng, prng_ext, vrng, vrng_ext;
  gkyl_create_grid_ranges(&cgrid, cghost, &crng_ext, &crng);
  gkyl_create_grid_ranges(&pgrid, pghost, &prng_ext, &prng);
  gkyl_create_grid_ranges(&vgrid, vghost, &vrng_ext, &vrng);

  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 1);
  gkyl_cart_modal_gkhybrid(&pbasis, cdim, vdim);

  struct gkyl_position_map *pmap = gkyl_position_map_null_new();
  struct gkyl_gk_geometry_inp geo_inp = {
    .geometry_id = GKYL_GEOMETRY_MAPC2P,
    .world = {0.0, 0.0, 0.0},
    .mapc2p = gk_mapc2p,
    .bfield_func = gk_bfield_func,
    .position_map = pmap,
    .grid = cgrid,
    .local = crng,
    .local_ext = crng_ext,
    .global = crng,
    .global_ext = crng_ext,
    .basis = cbasis,
  };
  int geo_ghost[3] = {1, 1, 1};
  geo_inp.geo_grid = gkyl_gk_geometry_augment_grid(cgrid, geo_inp);
  gkyl_create_grid_ranges(&geo_inp.geo_grid, geo_ghost, &geo_inp.geo_local_ext, &geo_inp.geo_local);
  geo_inp.geo_global = geo_inp.geo_local;
  geo_inp.geo_global_ext = geo_inp.geo_local_ext;
  gkyl_cart_modal_serendip(&geo_inp.geo_basis, 3, 1);
  struct gk_geometry *geo_3d = gkyl_gk_geometry_mapc2p_new(&geo_inp);
  struct gk_geometry *geo_h = gkyl_gk_geometry_deflate(geo_3d, &geo_inp);
  gkyl_gk_geometry_release(geo_3d);
  struct gk_geometry *geo_d = gkyl_gk_geometry_new(geo_h, &geo_inp, true);

  struct gkyl_mapc2p_inp c2p_in = {0};
  struct gkyl_velocity_map *gvm_h =
    gkyl_velocity_map_new(c2p_in, pgrid, vgrid, prng, prng_ext, vrng, vrng_ext, false);
  struct gkyl_velocity_map *gvm_d =
    gkyl_velocity_map_new(c2p_in, pgrid, vgrid, prng, prng_ext, vrng, vrng_ext, true);

  struct gkyl_gk_maxwellian_proj_on_basis_inp inp_h = {
    .phase_grid = &pgrid,
    .conf_basis = &cbasis,
    .phase_basis = &pbasis,
    .conf_range = &crng,
    .conf_range_ext = &crng_ext,
    .vel_range = &vrng,
    .gk_geom = geo_h,
    .vel_map = gvm_h,
    .quad_type = GKYL_GAUSS_QUAD,
    .mass = 1.0,
    .bimaxwellian = false,
    .divide_jacobgeo = false,
    .use_gpu = false,
  };
  struct gkyl_gk_maxwellian_proj_on_basis_inp inp_d = inp_h;
  inp_d.gk_geom = geo_d;
  inp_d.vel_map = gvm_d;
  inp_d.use_gpu = true;

  gkyl_gk_maxwellian_proj_on_basis *up_h = gkyl_gk_maxwellian_proj_on_basis_inew(&inp_h);
  gkyl_gk_maxwellian_proj_on_basis *up_d = gkyl_gk_maxwellian_proj_on_basis_inew(&inp_d);

  TEST_CHECK(gkyl_gk_maxwellian_proj_on_basis_is_fast_cu(up_d));
  TEST_CHECK(!gkyl_gk_maxwellian_proj_on_basis_is_fast_cu(up_h));

  const long nmom = 3L * cbasis.num_basis;
  struct gkyl_array *moms_h = mkarr(false, nmom, crng_ext.volume);
  struct gkyl_array *moms_d = mkarr(true, nmom, crng_ext.volume);
  fill_det(moms_h, 1.0, 0.13);
  // Keep densities and temperatures positive.
  double *md = (double *)moms_h->data;
  for (long c = 0; c < crng_ext.volume; c++) {
    for (long k = 0; k < nmom; k++) {
      const double s = (k >= 2L * cbasis.num_basis) ? 0.5 : 0.05;
      md[c * nmom + k] = s + 0.01 * sin(0.11 * (double)(c * nmom + k + 1));
    }
  }
  gkyl_array_copy(moms_d, moms_h);

  struct gkyl_array *f_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *f_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *f_g = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *f_hold = mkarr(false, pbasis.num_basis, prng_ext.volume);
  gkyl_array_clear(f_h, 0.0);
  gkyl_array_clear(f_d, 0.0);

  gkyl_gk_maxwellian_proj_on_basis_advance(up_h, &prng, &crng, moms_h, false, f_h);
  gkyl_gk_maxwellian_proj_on_basis_advance(up_d, &prng, &crng, moms_d, false, f_d);
  gkyl_array_copy(f_g, f_d);

  const double err = rel_l2_range(f_g, f_h, &prng);
  TEST_CHECK(err < 1e-12);
  TEST_MSG("2x2v maxwellian projection err=%.3e", err);

  gkyl_array_copy(f_hold, f_d);
  struct gkyl_range empty = prng;
  empty.volume = 0;
  gkyl_gk_maxwellian_proj_on_basis_advance(up_d, &empty, &crng, moms_d, false, f_d);
  gkyl_array_copy(f_g, f_d);
  TEST_CHECK(rel_l2_range(f_g, f_hold, &prng_ext) == 0.0);

  // R2-05: Genuine wrong-basis fallback test using valid host tables and a 24x24 matrix so the
  // basis check itself is the sole condition exercised (verified via positive control first).
  struct gkyl_mat *n2m_valid = gkyl_mat_new(24, 24, 0.0);
  struct gk_max_proj_2x2v *proj_ok = gk_max_proj_2x2v_cu_dev_new(
    &inp_d, up_h->ordinates, up_h->conf_ordinates, up_h->conf_basis_at_ords, n2m_valid
  );
  TEST_CHECK(proj_ok != NULL);
  gk_max_proj_2x2v_release(proj_ok);

  struct gkyl_basis wrong;
  gkyl_cart_modal_gkhybrid(&wrong, 3, vdim);
  struct gkyl_gk_maxwellian_proj_on_basis_inp inp_wrong = inp_d;
  inp_wrong.phase_basis = &wrong;
  TEST_CHECK(
    gk_max_proj_2x2v_cu_dev_new(
      &inp_wrong, up_h->ordinates, up_h->conf_ordinates, up_h->conf_basis_at_ords, n2m_valid
    ) == NULL
  );
  gkyl_mat_release(n2m_valid);

  gkyl_gk_maxwellian_proj_on_basis_release(up_h);
  gkyl_gk_maxwellian_proj_on_basis_release(up_d);
  gkyl_array_release(moms_h);
  gkyl_array_release(moms_d);
  gkyl_array_release(f_h);
  gkyl_array_release(f_d);
  gkyl_array_release(f_g);
  gkyl_array_release(f_hold);
  gkyl_velocity_map_release(gvm_h);
  gkyl_velocity_map_release(gvm_d);
  gkyl_gk_geometry_release(geo_h);
  gkyl_gk_geometry_release(geo_d);
  gkyl_position_map_release(pmap);
}

// Fused 2x2v p1 collisionless advance + boundary_flux for ES_NO_BY (and ES):
// positive support probe, GPU-vs-CPU RHS & CFL parity, and 4-edge bflux parity.
static void
test_collisionless_fused_2x2v_no_by(void)
{
  const int cdim = 2, vdim = 2, pdim = 4;
  int cells[4] = {4, 4, 4, 3};
  double lower[4] = {0.1, -1.0, -2.0, 0.0};
  double upper[4] = {1.1, 1.0, 2.0, 1.5};

  struct gkyl_rect_grid cgrid, pgrid, vgrid;
  gkyl_rect_grid_init(&cgrid, cdim, lower, upper, cells);
  gkyl_rect_grid_init(&pgrid, pdim, lower, upper, cells);
  gkyl_rect_grid_init(&vgrid, vdim, lower + cdim, upper + cdim, cells + cdim);

  int cghost[2] = {1, 1}, pghost[4] = {1, 1, 0, 0}, vghost[2] = {0, 0};
  struct gkyl_range crng, crng_ext, prng, prng_ext, vrng, vrng_ext;
  gkyl_create_grid_ranges(&cgrid, cghost, &crng_ext, &crng);
  gkyl_create_grid_ranges(&pgrid, pghost, &prng_ext, &prng);
  gkyl_create_grid_ranges(&vgrid, vghost, &vrng_ext, &vrng);

  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 1);
  gkyl_cart_modal_gkhybrid(&pbasis, cdim, vdim);

  enum gkyl_gyrokinetic_bc_type bctype_conf[2 * GKYL_MAX_CDIM] = {0};
  for (int d = 0; d < cdim; ++d) {
    bctype_conf[d] = GKYL_BC_GK_SPECIES_ABSORB;
    bctype_conf[GKYL_MAX_CDIM + d] = GKYL_BC_GK_SPECIES_ABSORB;
  }
  bool is_zf[2 * GKYL_MAX_DIM] = {false};
  is_zf[2] = true;
  is_zf[2 + 4] = true;
  TEST_CHECK(gkyl_gk_collisionless_fused_2x2v_supported(
    &cbasis, &pbasis, &prng, GKYL_GK_COLLISIONLESS_ES_NO_BY, bctype_conf, is_zf, false, true
  ));
  TEST_CHECK(gkyl_gk_collisionless_fused_2x2v_supported(
    &cbasis, &pbasis, &prng, GKYL_GK_COLLISIONLESS_ES, bctype_conf, is_zf, false, true
  ));
  TEST_CHECK(!gkyl_gk_collisionless_fused_2x2v_supported(
    &cbasis, &pbasis, &prng, GKYL_GK_COLLISIONLESS_EM, bctype_conf, is_zf, false, true
  ));

  struct gkyl_position_map *pmap = gkyl_position_map_null_new();
  struct gkyl_gk_geometry_inp geo_inp = {
    .geometry_id = GKYL_GEOMETRY_MAPC2P,
    .world = {0.0, 0.0, 0.0},
    .mapc2p = gk_mapc2p,
    .bfield_func = gk_bfield_func,
    .position_map = pmap,
    .grid = cgrid,
    .local = crng,
    .local_ext = crng_ext,
    .global = crng,
    .global_ext = crng_ext,
    .basis = cbasis,
  };
  int geo_ghost[3] = {1, 1, 1};
  geo_inp.geo_grid = gkyl_gk_geometry_augment_grid(cgrid, geo_inp);
  gkyl_create_grid_ranges(&geo_inp.geo_grid, geo_ghost, &geo_inp.geo_local_ext, &geo_inp.geo_local);
  geo_inp.geo_global = geo_inp.geo_local;
  geo_inp.geo_global_ext = geo_inp.geo_local_ext;
  gkyl_cart_modal_serendip(&geo_inp.geo_basis, 3, 1);
  struct gk_geometry *geo_3d = gkyl_gk_geometry_mapc2p_new(&geo_inp);
  struct gk_geometry *geo_h = gkyl_gk_geometry_deflate(geo_3d, &geo_inp);
  gkyl_gk_geometry_release(geo_3d);
  struct gk_geometry *geo_d = gkyl_gk_geometry_new(geo_h, &geo_inp, true);

  const struct gkyl_dg_geom_inp dg_geom_inp = {.grid = &cgrid, .range = &crng_ext, .nquad = 2};
  const struct gkyl_gk_dg_geom_inp gk_dg_geom_inp = {
    .grid = &cgrid, .range = &crng_ext, .nquad = 2
  };
  struct gkyl_dg_geom *dgg_h = gkyl_dg_geom_new(&dg_geom_inp);
  struct gkyl_gk_dg_geom *gkdgg_h = gkyl_gk_dg_geom_new(&gk_dg_geom_inp);
  gkyl_gk_dg_geom_populate_vol(dgg_h, gkdgg_h, geo_h);
  gkyl_gk_dg_geom_populate_surf(dgg_h, gkdgg_h, geo_h);
  struct gkyl_dg_geom *dgg_d = gkyl_dg_geom_new_from_host(&dg_geom_inp, dgg_h, true);
  struct gkyl_gk_dg_geom *gkdgg_d = gkyl_gk_dg_geom_new_from_host(&gk_dg_geom_inp, gkdgg_h, true);

  struct gkyl_mapc2p_inp c2p_in = {0};
  struct gkyl_velocity_map *gvm_h =
    gkyl_velocity_map_new(c2p_in, pgrid, vgrid, prng, prng_ext, vrng, vrng_ext, false);
  struct gkyl_velocity_map *gvm_d =
    gkyl_velocity_map_new(c2p_in, pgrid, vgrid, prng, prng_ext, vrng, vrng_ext, true);

  struct gkyl_array *phi_h = mkarr(false, cbasis.num_basis, crng_ext.volume);
  struct gkyl_array *phi_d = mkarr(true, cbasis.num_basis, crng_ext.volume);
  struct gkyl_array *fin_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *fin_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  fill_det(phi_h, 0.8, 0.23);
  fill_det(fin_h, 1.1, 0.19);
  gkyl_array_copy(phi_d, phi_h);
  gkyl_array_copy(fin_d, fin_h);

  // Stock 2x2v flux_surf holds 12 (x) + 12 (y) + 8 (vpar) = 32 components.
  struct gkyl_array *fsurf_h = mkarr(false, 32, prng_ext.volume);
  struct gkyl_array *rhs_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *cfl_h = mkarr(false, 1, prng_ext.volume);
  struct gkyl_array *rhs_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *cfl_d = mkarr(true, 1, prng_ext.volume);
  struct gkyl_array *rhs_g = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *cfl_g = mkarr(false, 1, prng_ext.volume);

  const double charge = -1.0, mass = 0.5;
  const enum gkyl_gk_collisionless_type types[2] = {
    GKYL_GK_COLLISIONLESS_ES_NO_BY, GKYL_GK_COLLISIONLESS_ES
  };
  for (int ti = 0; ti < 2; ++ti) {
    gkyl_array_clear(fsurf_h, 0.0);
    gkyl_array_clear(rhs_h, 0.0);
    gkyl_array_clear(cfl_h, 0.0);
    gkyl_array_clear(rhs_d, 0.0);
    gkyl_array_clear(cfl_d, 0.0);

    struct gkyl_gk_collisionless_flux *flux_h = gkyl_gk_collisionless_flux_new(
      &pgrid, &cbasis, &pbasis, charge, mass, types[ti], geo_h, dgg_h, gkdgg_h, gvm_h, bctype_conf,
      false
    );
    gkyl_gk_collisionless_flux_surf(
      flux_h, &crng, &prng, &crng_ext, &prng_ext, phi_h, fin_h, fsurf_h, cfl_h
    );
    struct gkyl_dg_gyrokinetic_auxfields aux_h = {
      .flux_surf = fsurf_h, .phi = phi_h, .apar = phi_h, .apardot = phi_h
    };
    struct gkyl_dg_updater_gyrokinetic *slvr_h = gkyl_dg_updater_gyrokinetic_new(
      &pgrid, &cbasis, &pbasis, &crng, &prng, is_zf, charge, mass, types[ti], geo_h, gvm_h, &aux_h,
      false
    );
    gkyl_dg_updater_gyrokinetic_advance(slvr_h, &prng, fin_h, cfl_h, rhs_h);

    struct gkyl_gk_collisionless_fused_2x2v_inp finp = {
      .phase_grid = pgrid,
      .conf_range = crng,
      .phase_range = prng,
      .conf_ext_range = crng_ext,
      .phase_ext_range = prng_ext,
      .charge = charge,
      .mass = mass,
      .scale_fac = 1.0,
      .collless_type = types[ti],
      .overwrite_rhs = true,
      .overwrite_cflrate = true,
      .gk_geom = geo_d,
      .dg_geom = dgg_d,
      .gk_dg_geom = gkdgg_d,
      .vel_map = gvm_d,
    };
    gkyl_gk_collisionless_fused_2x2v_advance_cu(&finp, phi_d, fin_d, cfl_d, rhs_d);
    gkyl_array_copy(rhs_g, rhs_d);
    gkyl_array_copy(cfl_g, cfl_d);

    const double err_r = rel_l2_range(rhs_g, rhs_h, &prng);
    const double err_c = rel_l2_range(cfl_g, cfl_h, &prng);
    TEST_CHECK(err_r < 1e-12);
    TEST_CHECK(err_c < 1e-12);
    TEST_MSG("fused 2x2v type=%d rhs_err=%.3e cfl_err=%.3e", (int)types[ti], err_r, err_c);

    // Check bflux on both conf directions and both edges for ES_NO_BY.
    if (types[ti] == GKYL_GK_COLLISIONLESS_ES_NO_BY) {
      struct gkyl_dg_eqn *eqn_h = gkyl_dg_updater_gyrokinetic_acquire_eqn(slvr_h);
      for (int dir = 0; dir < 2; ++dir) {
        struct gkyl_range skin_r, ghost_r;
        for (int e = 0; e < 2; ++e) {
          enum gkyl_edge_loc edge = (e == 0) ? GKYL_LOWER_EDGE : GKYL_UPPER_EDGE;
          gkyl_skin_ghost_ranges(&skin_r, &ghost_r, dir, edge, &prng_ext, pghost);
          struct gkyl_range ghost_nosub;
          gkyl_range_init(&ghost_nosub, pdim, ghost_r.lower, ghost_r.upper);

          const struct gkyl_dg_eqn *eqns[1] = {eqn_h};
          gkyl_boundary_flux *bf_h =
            gkyl_boundary_flux_new(dir, edge, &pgrid, &skin_r, &ghost_r, 1, eqns, false);
          gkyl_array_clear(rhs_h, 0.0);
          gkyl_array_clear(rhs_d, 0.0);
          gkyl_boundary_flux_advance(bf_h, fin_h, rhs_h);

          struct gkyl_gk_collisionless_fused_2x2v_bflux_inp binp = {
            .phase_grid = pgrid,
            .conf_range = crng,
            .conf_ext_range = crng_ext,
            .phase_ext_range = prng_ext,
            .skin_r = skin_r,
            .ghost_r = ghost_r,
            .ghost_nosub_r = ghost_nosub,
            .dir = dir,
            .edge = edge,
            .charge = charge,
            .mass = mass,
            .collless_type = types[ti],
            .overwrite_rhs = true,
            .fin_ghost_uses_nosub = false,
            .gk_geom = geo_d,
            .dg_geom = dgg_d,
            .gk_dg_geom = gkdgg_d,
            .vel_map = gvm_d,
          };
          gkyl_gk_collisionless_fused_2x2v_bflux_cu(&binp, phi_d, fin_d, fin_d, rhs_d, NULL);
          gkyl_array_copy(rhs_g, rhs_d);
          const double berr = rel_l2_range(rhs_g, rhs_h, &ghost_r);
          TEST_CHECK(berr < 1e-12);
          TEST_MSG("fused 2x2v ES_NO_BY bflux dir=%d edge=%d err=%.3e", dir, e, berr);
          gkyl_boundary_flux_release(bf_h);
        }
      }
      gkyl_dg_eqn_release(eqn_h);
    }

    gkyl_dg_updater_gyrokinetic_release(slvr_h);
    gkyl_gk_collisionless_flux_release(flux_h);
  }

  gkyl_array_release(phi_h);
  gkyl_array_release(phi_d);
  gkyl_array_release(fin_h);
  gkyl_array_release(fin_d);
  gkyl_array_release(fsurf_h);
  gkyl_array_release(rhs_h);
  gkyl_array_release(cfl_h);
  gkyl_array_release(rhs_d);
  gkyl_array_release(cfl_d);
  gkyl_array_release(rhs_g);
  gkyl_array_release(cfl_g);
  gkyl_velocity_map_release(gvm_h);
  gkyl_velocity_map_release(gvm_d);
  gkyl_dg_geom_release(dgg_h);
  gkyl_dg_geom_release(dgg_d);
  gkyl_gk_dg_geom_release(gkdgg_h);
  gkyl_gk_dg_geom_release(gkdgg_d);
  gkyl_gk_geometry_release(geo_h);
  gkyl_gk_geometry_release(geo_d);
  gkyl_position_map_release(pmap);
}
static void
test_cless_fused_2x2v_grid_limits(void)
{
  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, 2, 1);
  gkyl_cart_modal_gkhybrid(&pbasis, 2, 2);

  enum gkyl_gyrokinetic_bc_type bctype[2 * GKYL_MAX_CDIM];
  for (int i = 0; i < 2 * GKYL_MAX_CDIM; ++i) {
    bctype[i] = GKYL_BC_GK_SPECIES_PERIODIC;
  }
  bool zf_none[8] = {false};
  bool zf_asym_up[8] = {false, false, false, false, true, false, false, false};

  // Grid exceeding CUDA maxGridSize.y (65535): must be rejected for BOTH ES and ES_NO_BY.
  struct gkyl_range big_y;
  int lo4[4] = {1, 1, 1, 1}, hi_big_y[4] = {2, 65536, 2, 1};
  gkyl_range_init(&big_y, 4, lo4, hi_big_y);
  TEST_CHECK(!gkyl_gk_collisionless_fused_2x2v_supported(
    &cbasis, &pbasis, &big_y, GKYL_GK_COLLISIONLESS_ES, bctype, zf_none, false, true
  ));
  TEST_CHECK(!gkyl_gk_collisionless_fused_2x2v_supported(
    &cbasis, &pbasis, &big_y, GKYL_GK_COLLISIONLESS_ES_NO_BY, bctype, zf_none, false, true
  ));

  // Grid at exact CUDA maxGridSize.y (65535): accepted.
  struct gkyl_range ok_y;
  int hi_ok_y[4] = {2, 65535, 2, 1};
  gkyl_range_init(&ok_y, 4, lo4, hi_ok_y);
  TEST_CHECK(gkyl_gk_collisionless_fused_2x2v_supported(
    &cbasis, &pbasis, &ok_y, GKYL_GK_COLLISIONLESS_ES_NO_BY, bctype, zf_none, false, true
  ));

  // Grid exceeding CUDA maxGridSize.z (nvel_tiles > 65535): rejected.
  struct gkyl_range big_v;
  int hi_big_v[4] = {2, 2, 2048, 2049}; // 2048*2049 = 4,196,352 -> 65,568 tiles > 65535
  gkyl_range_init(&big_v, 4, lo4, hi_big_v);
  TEST_CHECK(!gkyl_gk_collisionless_fused_2x2v_supported(
    &cbasis, &pbasis, &big_v, GKYL_GK_COLLISIONLESS_ES_NO_BY, bctype, zf_none, false, true
  ));

  // Singleton conf x-cell with ONLY upper zero-flux: rejected (stock hyper_dg edge=-1 quirk).
  struct gkyl_range sing_x;
  int hi_sing_x[4] = {1, 2, 2, 1};
  gkyl_range_init(&sing_x, 4, lo4, hi_sing_x);
  TEST_CHECK(!gkyl_gk_collisionless_fused_2x2v_supported(
    &cbasis, &pbasis, &sing_x, GKYL_GK_COLLISIONLESS_ES_NO_BY, bctype, zf_asym_up, false, true
  ));
}

// Regression for R3-02: singleton x-cell with asymmetric BCs (FIXED_FUNC lower, ZERO_FLUX upper)
// must select edge = +1 (left neighbor) consistently across CPU hyper_dg and GPU fast path.
static void
test_anom_diff_singleton_asym_zf(void)
{
  int cells[4] = {1, 1, 1, 1};
  int ghost[4] = {1, 1, 0, 0};
  double lower[4] = {0.0, 0.0, 0.0, 0.0};
  double upper[4] = {1.0, 1.0, 1.0, 1.0};

  struct gkyl_rect_grid cgrid, pgrid;
  gkyl_rect_grid_init(&cgrid, 2, lower, upper, cells);
  gkyl_rect_grid_init(&pgrid, 4, lower, upper, cells);

  struct gkyl_range crng, crng_ext, prng, prng_ext;
  int cghost[2] = {1, 1};
  gkyl_create_grid_ranges(&cgrid, cghost, &crng_ext, &crng);
  gkyl_create_grid_ranges(&pgrid, ghost, &prng_ext, &prng);

  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, 2, 1);
  gkyl_cart_modal_gkhybrid(&pbasis, 2, 2);

  struct gkyl_array *nu_h = mkarr(false, cbasis.num_basis, crng_ext.volume);
  struct gkyl_array *nu_d = mkarr(true, cbasis.num_basis, crng_ext.volume);
  struct gkyl_array *jinv_h = mkarr(false, cbasis.num_basis, crng_ext.volume);
  struct gkyl_array *jinv_d = mkarr(true, cbasis.num_basis, crng_ext.volume);
  gkyl_array_clear(nu_h, 0.0);
  gkyl_array_clear(jinv_h, 0.0);
  for (long i = 0; i < crng_ext.volume; ++i) {
    ((double *)gkyl_array_fetch(nu_h, i))[0] = 2.0;
    ((double *)gkyl_array_fetch(jinv_h, i))[0] = 2.0;
  }
  gkyl_array_copy(nu_d, nu_h);
  gkyl_array_copy(jinv_d, jinv_h);

  struct gkyl_dg_updater_gk_anomalous_diffusion *up_h =
    gkyl_dg_updater_gk_anomalous_diffusion_new(
      &pgrid, &pbasis, &cbasis, &crng_ext, GKYL_BC_GK_SPECIES_FIXED_FUNC,
      GKYL_BC_GK_SPECIES_ZERO_FLUX, nu_h, jinv_h, false
    );
  struct gkyl_dg_updater_gk_anomalous_diffusion *up_d =
    gkyl_dg_updater_gk_anomalous_diffusion_new(
      &pgrid, &pbasis, &cbasis, &crng_ext, GKYL_BC_GK_SPECIES_FIXED_FUNC,
      GKYL_BC_GK_SPECIES_ZERO_FLUX, nu_d, jinv_d, true
    );
  TEST_CHECK(gkyl_hyper_dg_is_fast_cu(up_d->hyperdg));

  struct gkyl_array *fin_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *fin_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *rhs_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *rhs_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *rhs_g = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *cfl_h = mkarr(false, 1, prng_ext.volume);
  struct gkyl_array *cfl_d = mkarr(true, 1, prng_ext.volume);
  gkyl_array_clear(fin_h, 0.0);
  for (long i = 0; i < prng_ext.volume; ++i) {
    ((double *)gkyl_array_fetch(fin_h, i))[0] = 1.0;
  }
  int lo_idx[4] = {0, 1, 1, 1}, up_idx[4] = {2, 1, 1, 1};
  ((double *)gkyl_array_fetch(fin_h, gkyl_range_idx(&prng_ext, lo_idx)))[0] = 2.0;
  ((double *)gkyl_array_fetch(fin_h, gkyl_range_idx(&prng_ext, up_idx)))[0] = 4.0;
  gkyl_array_copy(fin_d, fin_h);
  gkyl_array_clear(rhs_h, 0.0);
  gkyl_array_clear(rhs_d, 0.0);
  gkyl_array_clear(cfl_h, 0.0);
  gkyl_array_clear(cfl_d, 0.0);

  gkyl_dg_updater_gk_anomalous_diffusion_advance(up_h, &prng, fin_h, cfl_h, rhs_h);
  gkyl_dg_updater_gk_anomalous_diffusion_advance(up_d, &prng, fin_d, cfl_d, rhs_d);
  gkyl_array_copy(rhs_g, rhs_d);

  const double err = rel_l2_range(rhs_g, rhs_h, &prng);
  TEST_CHECK(err < 1e-13);
  TEST_MSG("anom_diff singleton asym zf rel_l2=%.3e", err);

  gkyl_dg_updater_gk_anomalous_diffusion_release(up_h);
  gkyl_dg_updater_gk_anomalous_diffusion_release(up_d);

  // R3-M2 regression: 1-cell x-dim with dx = 2, unit nu & jacobgeo_inv (modal 2.0 in 2D),
  // fIn = (8, 1, 0, ...) across COPY/COPY (exact linear-mode cancellation: vol -3 + bnd +3 = 0),
  // ZERO_FLUX/ZERO_FLUX (linear mode = -3), COPY/ZERO_FLUX, and ZERO_FLUX/COPY on CPU,
  // fast GPU, AND stock GPU fallback (hyper_dg_cu), with nonzero initial rhs preserved.
  {
    double up2[4] = {2.0, 2.0, 2.0, 2.0};
    struct gkyl_rect_grid cgrid2, pgrid2;
    gkyl_rect_grid_init(&cgrid2, 2, lower, up2, cells);
    gkyl_rect_grid_init(&pgrid2, 4, lower, up2, cells);
    const struct {
      enum gkyl_gyrokinetic_bc_type bc_lo;
      enum gkyl_gyrokinetic_bc_type bc_up;
      bool check_exact;
      double expected_drhs1;
      const char *label;
    } bc_cases[4] = {
      {GKYL_BC_GK_SPECIES_COPY, GKYL_BC_GK_SPECIES_COPY, true, 0.0, "COPY/COPY"},
      {GKYL_BC_GK_SPECIES_ZERO_FLUX, GKYL_BC_GK_SPECIES_ZERO_FLUX, true, -3.0, "ZF/ZF"},
      {GKYL_BC_GK_SPECIES_COPY, GKYL_BC_GK_SPECIES_ZERO_FLUX, false, 0.0, "COPY/ZF"},
      {GKYL_BC_GK_SPECIES_ZERO_FLUX, GKYL_BC_GK_SPECIES_COPY, false, 0.0, "ZF/COPY"},
    };
    gkyl_array_clear(fin_h, 0.0);
    int c_idx[4] = {1, 1, 1, 1};
    long lin_c = gkyl_range_idx(&prng_ext, c_idx);
    double *fc = (double *)gkyl_array_fetch(fin_h, lin_c);
    fc[0] = 8.0;
    fc[1] = 1.0;
    // Put distinct nonzero values in ghost cells to verify zero ghost pollution.
    ((double *)gkyl_array_fetch(fin_h, gkyl_range_idx(&prng_ext, lo_idx)))[0] = 19.0;
    ((double *)gkyl_array_fetch(fin_h, gkyl_range_idx(&prng_ext, up_idx)))[0] = 31.0;
    gkyl_array_copy(fin_d, fin_h);

    struct gkyl_array *rhs_fb = mkarr(true, pbasis.num_basis, prng_ext.volume);
    const double init_rhs = 5.5;
    for (int ci = 0; ci < 4; ++ci) {
      struct gkyl_dg_updater_gk_anomalous_diffusion *uh =
        gkyl_dg_updater_gk_anomalous_diffusion_new(
          &pgrid2, &pbasis, &cbasis, &crng_ext, bc_cases[ci].bc_lo, bc_cases[ci].bc_up, nu_h,
          jinv_h, false
        );
      struct gkyl_dg_updater_gk_anomalous_diffusion *ud =
        gkyl_dg_updater_gk_anomalous_diffusion_new(
          &pgrid2, &pbasis, &cbasis, &crng_ext, bc_cases[ci].bc_lo, bc_cases[ci].bc_up, nu_d,
          jinv_d, true
        );
      TEST_CHECK(gkyl_hyper_dg_is_fast_cu(ud->hyperdg));

      gkyl_array_clear(rhs_h, init_rhs);
      gkyl_array_clear(rhs_d, init_rhs);
      gkyl_array_clear(rhs_fb, init_rhs);
      gkyl_array_clear(cfl_h, 0.0);
      gkyl_array_clear(cfl_d, 0.0);

      gkyl_dg_updater_gk_anomalous_diffusion_advance(uh, &prng, fin_h, cfl_h, rhs_h);
      gkyl_dg_updater_gk_anomalous_diffusion_advance(ud, &prng, fin_d, cfl_d, rhs_d);
      gkyl_array_copy(rhs_g, rhs_d);

      const double *rcpu = (const double *)gkyl_array_cfetch(rhs_h, lin_c);
      const double *rfast = (const double *)gkyl_array_cfetch(rhs_g, lin_c);
      if (bc_cases[ci].check_exact) {
        TEST_CHECK(fabs((rcpu[0] - init_rhs) - 0.0) < 1e-13);
        TEST_CHECK(fabs((rcpu[1] - init_rhs) - bc_cases[ci].expected_drhs1) < 1e-13);
        TEST_MSG("anom singleton CPU %s: drhs0=%.15g drhs1=%.15g exp=%.15g", bc_cases[ci].label,
          rcpu[0] - init_rhs, rcpu[1] - init_rhs, bc_cases[ci].expected_drhs1);
        TEST_CHECK(fabs((rfast[0] - init_rhs) - 0.0) < 1e-13);
        TEST_CHECK(fabs((rfast[1] - init_rhs) - bc_cases[ci].expected_drhs1) < 1e-13);
        TEST_MSG("anom singleton GPU-fast %s: drhs0=%.15g drhs1=%.15g exp=%.15g", bc_cases[ci].label,
          rfast[0] - init_rhs, rfast[1] - init_rhs, bc_cases[ci].expected_drhs1);
      }
      TEST_CHECK(rel_l2_range(rhs_g, rhs_h, &prng) < 1e-13);

      // Stock GPU hyper_dg_cu fallback parity.
      gkyl_hyper_dg_set_fast_cu(ud->hyperdg, NULL);
      gkyl_array_clear(cfl_d, 0.0);
      gkyl_dg_updater_gk_anomalous_diffusion_advance(ud, &prng, fin_d, cfl_d, rhs_fb);
      gkyl_array_copy(rhs_g, rhs_fb);
      const double *rfb = (const double *)gkyl_array_cfetch(rhs_g, lin_c);
      if (bc_cases[ci].check_exact) {
        TEST_CHECK(fabs((rfb[1] - init_rhs) - bc_cases[ci].expected_drhs1) < 1e-13);
      }
      TEST_CHECK(rel_l2_range(rhs_g, rhs_h, &prng) < 1e-13);

      gkyl_dg_updater_gk_anomalous_diffusion_release(uh);
      gkyl_dg_updater_gk_anomalous_diffusion_release(ud);
    }
    gkyl_array_release(rhs_fb);
  }

  gkyl_array_release(nu_h);
  gkyl_array_release(nu_d);
  gkyl_array_release(jinv_h);
  gkyl_array_release(jinv_d);
  gkyl_array_release(fin_h);
  gkyl_array_release(fin_d);
  gkyl_array_release(rhs_h);
  gkyl_array_release(rhs_d);
  gkyl_array_release(rhs_g);
  gkyl_array_release(cfl_h);
  gkyl_array_release(cfl_d);
}
// Regression for R4-03 & R4-04:
// 1. Generic (non-specialized 1x1v) GK Maxwellian projection on an empty phase range
//    must return cleanly before launch without issuing a 0-dim CUDA grid.
// 2. 64-bit launch rounding for parnum_cells=2,147,483,646 avoids signed int overflow.
static void
test_maxwellian_fallback_empty_and_parproj_width(void)
{
  TEST_CHECK(gkyl_cu_nblocks_capped(2147483646L, 128, INT_MAX) == 16777216);
  TEST_CHECK(gkyl_cu_nblocks_capped(2147483646L, 128, 65535) == 65535);

  const int cdim = 1, vdim = 1, pdim = 2;
  int cells[2] = {2, 2}, cghost[1] = {1}, pghost[2] = {1, 0}, vghost[1] = {0};
  double lower[2] = {0.0, -2.0}, upper[2] = {1.0, 2.0};
  struct gkyl_rect_grid cgrid, pgrid, vgrid;
  gkyl_rect_grid_init(&cgrid, cdim, lower, upper, cells);
  gkyl_rect_grid_init(&pgrid, pdim, lower, upper, cells);
  gkyl_rect_grid_init(&vgrid, vdim, lower + cdim, upper + cdim, cells + cdim);

  struct gkyl_range crng, crng_ext, prng, prng_ext, vrng, vrng_ext;
  gkyl_create_grid_ranges(&cgrid, cghost, &crng_ext, &crng);
  gkyl_create_grid_ranges(&pgrid, pghost, &prng_ext, &prng);
  gkyl_create_grid_ranges(&vgrid, vghost, &vrng_ext, &vrng);

  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 1);
  gkyl_cart_modal_gkhybrid(&pbasis, cdim, vdim);

  struct gkyl_position_map *pmap = gkyl_position_map_null_new();
  struct gkyl_gk_geometry_inp geo_inp = {
    .geometry_id = GKYL_GEOMETRY_MAPC2P,
    .world = {0.0, 0.0, 0.0},
    .mapc2p = gk_mapc2p,
    .bfield_func = gk_bfield_func,
    .position_map = pmap,
    .grid = cgrid,
    .local = crng,
    .local_ext = crng_ext,
    .global = crng,
    .global_ext = crng_ext,
    .basis = cbasis,
  };
  int geo_ghost[3] = {1, 1, 1};
  geo_inp.geo_grid = gkyl_gk_geometry_augment_grid(cgrid, geo_inp);
  gkyl_create_grid_ranges(&geo_inp.geo_grid, geo_ghost, &geo_inp.geo_local_ext, &geo_inp.geo_local);
  geo_inp.geo_global = geo_inp.geo_local;
  geo_inp.geo_global_ext = geo_inp.geo_local_ext;
  gkyl_cart_modal_serendip(&geo_inp.geo_basis, 3, 1);
  struct gk_geometry *geo_3d = gkyl_gk_geometry_mapc2p_new(&geo_inp);
  struct gk_geometry *geo_d = gkyl_gk_geometry_deflate(geo_3d, &geo_inp);
  gkyl_gk_geometry_release(geo_3d);
  struct gk_geometry *geo_cu = gkyl_gk_geometry_acquire(geo_d);
  struct gk_geometry *geo_dev = gkyl_gk_geometry_new(geo_cu, &geo_inp, true);
  gkyl_gk_geometry_release(geo_cu);
  gkyl_gk_geometry_release(geo_d);

  struct gkyl_mapc2p_inp c2p_in = {};
  struct gkyl_velocity_map *gvm_d =
    gkyl_velocity_map_new(c2p_in, pgrid, vgrid, prng, prng_ext, vrng, vrng_ext, true);

  struct gkyl_gk_maxwellian_proj_on_basis_inp pinp = {
    .phase_grid = &pgrid,
    .conf_basis = &cbasis,
    .phase_basis = &pbasis,
    .conf_range = &crng,
    .conf_range_ext = &crng_ext,
    .vel_range = &vrng,
    .gk_geom = geo_dev,
    .vel_map = gvm_d,
    .quad_type = GKYL_GAUSS_QUAD,
    .mass = 1.0,
    .bimaxwellian = false,
    .divide_jacobgeo = false,
    .use_gpu = true,
  };
  gkyl_gk_maxwellian_proj_on_basis *proj_d = gkyl_gk_maxwellian_proj_on_basis_inew(&pinp);
  // Confirm this takes the generic fallback path (NOT 1x2v/2x2v/3x2v specialized).
  TEST_CHECK(!gkyl_gk_maxwellian_proj_on_basis_is_fast_cu(proj_d));

  struct gkyl_range prng_empty;
  int elo[2] = {2, 1}, eup[2] = {1, 1};
  gkyl_sub_range_init(&prng_empty, &prng, elo, eup);
  TEST_CHECK(prng_empty.volume == 0);

  struct gkyl_array *moms_d = mkarr(true, 3 * cbasis.num_basis, crng_ext.volume);
  struct gkyl_array *fout_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *fout_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
  gkyl_array_clear(moms_d, 0.0);
  gkyl_array_clear(fout_d, 77.0);

  gkyl_gk_maxwellian_proj_on_basis_advance(proj_d, &prng_empty, &crng, moms_d, false, fout_d);
  gkyl_array_copy(fout_h, fout_d);
  for (long i = 0; i < prng_ext.volume; ++i) {
    const double *p = (const double *)gkyl_array_cfetch(fout_h, i);
    for (int k = 0; k < pbasis.num_basis; ++k) {
      TEST_CHECK(p[k] == 77.0);
    }
  }

  gkyl_gk_maxwellian_proj_on_basis_release(proj_d);
  gkyl_velocity_map_release(gvm_d);
  gkyl_gk_geometry_release(geo_dev);
  gkyl_position_map_release(pmap);
  gkyl_array_release(moms_d);
  gkyl_array_release(fout_d);
  gkyl_array_release(fout_h);
}
#endif

TEST_LIST = {
  {"fem_parproj_contracts", test_fem_parproj_contracts},
#ifdef GKYL_HAVE_CUDA
  {"anom_diff_hyper_dg", test_anom_diff_hyper_dg},
  {"anom_diff_boundary_flux", test_anom_diff_boundary_flux},
  {"anom_diff_singleton_asym_zf", test_anom_diff_singleton_asym_zf},
  {"maxwellian_proj_2x2v", test_maxwellian_proj_2x2v},
  {"collisionless_fused_2x2v_no_by", test_collisionless_fused_2x2v_no_by},
  {"cless_fused_2x2v_grid_limits", test_cless_fused_2x2v_grid_limits},
  {"maxwellian_fallback_empty_and_parproj_width", test_maxwellian_fallback_empty_and_parproj_width},
#endif
  {NULL, NULL},
};
