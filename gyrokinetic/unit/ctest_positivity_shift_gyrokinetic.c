#include <gkyl_array.h>
#include <gkyl_proj_on_basis.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_mom_gyrokinetic.h>
#include <gkyl_array_ops.h>
#include <gkyl_array_reduce.h>
#include <gkyl_gk_geometry.h>
#include <gkyl_gk_geometry_mapc2p.h>
#include <gkyl_velocity_map.h>
#include <gkyl_position_map.h>
#include <gkyl_positivity_shift_gyrokinetic.h>
#include <gkyl_positivity_shift_gyrokinetic_kernels.h>
#include <gkyl_positivity_shift_gyrokinetic_priv.h>
#include <gkyl_binop_cross_mul_gkhyb.h>
#include <gkyl_util.h>
#include <gkyl_array_rio.h>
#include <acutest.h>
#include <float.h>
#ifdef GKYL_HAVE_CUDA
#include <cuda_runtime.h>
#endif

// Allocate array (filled with zeros).
static struct gkyl_array *
mkarr(bool on_gpu, long nc, long size)
{
  struct gkyl_array *a;
  if (on_gpu) {
    a = gkyl_array_cu_dev_new(GKYL_DOUBLE, nc, size);
  } else {
    a = gkyl_array_new(GKYL_DOUBLE, nc, size);
  }
  return a;
}

struct test_ctx {
  double n0; // Density.
  double upar; // Parallel flow speed.
  double temp; // Temperature.
  double mass; // Species mass.
  double B0; // Magnetic field.
  int vdim; // Number of velocity space dimensions.
  double vpar_max; // Maximum vpar of the grid.
  double mu_max; // Maximum mu of the grid.
};

void
mapc2p(double t, const double *xc, double *GKYL_RESTRICT xp, void *ctx)
{
  xp[0] = xc[0];
  xp[1] = xc[1];
  xp[2] = xc[2];
}

void
eval_bfield_1x(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0];

  struct test_ctx *tctx = ctx;
  double B0 = tctx->B0;

  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = B0;
}

void
eval_bmag_1x(double t, const double *xn, double *restrict fout, void *ctx)
{
  struct test_ctx *tctx = ctx;
  fout[0] = tctx->B0;
}

void
eval_distf_1x2v(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0], vpar = xn[1], mu = xn[2];

  struct test_ctx *tctx = ctx;
  double B0 = tctx->B0;
  double mass = tctx->mass;
  double n0 = tctx->n0;
  double upar = tctx->upar;
  double vtsq = tctx->temp / mass;
  int vdim = tctx->vdim;

  fout[0] = (n0 / pow(2.0 * M_PI * vtsq, vdim / 2.0)) *
            exp(-(pow(vpar - upar, 2) + 2.0 * mu * B0 / mass) / (2.0 * vtsq));

  // Intentionally set some places to be negative.
  if (fabs(vpar) > 0.8 * tctx->vpar_max || mu > 0.8 * tctx->mu_max) {
    fout[0] = -0.2 * (n0 / pow(2.0 * M_PI * vtsq, vdim / 2.0));
  }
}

void
test_1x2v(int poly_order, bool use_gpu)
{
  int cdim = 1;
  double vpar_max = 6.0;
  double mu_max = 36.0;
  double lower[] = {0.1, -vpar_max, 0.0}, upper[] = {1.0, vpar_max, mu_max};
  int cells[] = {2, 12, 8};

  int ndim = sizeof(cells) / sizeof(cells[0]);
  int vdim = ndim - cdim;

  struct test_ctx proj_ctx = {
    .n0 = 1.0, // Density.
    .upar = 0, // Parallel flow speed.
    .temp = 2.75, // Temperature.
    .mass = 1.0, // Species mass.
    .B0 = 1.0, // Magnetic field.
    .vdim = vdim, // Number of velocity space dimensions.
    .vpar_max = vpar_max, // Maximum vpar of the grid.
    .mu_max = mu_max, // Maximum mu of the grid.
  };

  double confLower[cdim], confUpper[cdim];
  int confCells[cdim];
  for (int d = 0; d < cdim; d++) {
    confLower[d] = lower[d];
    confUpper[d] = upper[d];
    confCells[d] = cells[d];
  }
  double velLower[vdim], velUpper[vdim];
  int velCells[vdim];
  for (int d = 0; d < vdim; d++) {
    velLower[d] = lower[cdim + d];
    velUpper[d] = upper[cdim + d];
    velCells[d] = cells[cdim + d];
  }

  // Grids.
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, ndim, lower, upper, cells);
  struct gkyl_rect_grid confGrid;
  gkyl_rect_grid_init(&confGrid, cdim, confLower, confUpper, confCells);
  struct gkyl_rect_grid velGrid;
  gkyl_rect_grid_init(&velGrid, vdim, velLower, velUpper, velCells);

  // Basis functions.
  struct gkyl_basis basis, confBasis;
  if (poly_order == 1) {
    gkyl_cart_modal_gkhybrid(&basis, cdim, vdim);
  } else {
    gkyl_cart_modal_serendip(&basis, ndim, poly_order);
  }
  gkyl_cart_modal_serendip(&confBasis, cdim, poly_order);

  // Ranges
  int confGhost[GKYL_MAX_CDIM] = {1};
  struct gkyl_range confLocal, confLocal_ext; // local, local-ext conf-space ranges
  gkyl_create_grid_ranges(&confGrid, confGhost, &confLocal_ext, &confLocal);

  int velGhost[3] = {0};
  struct gkyl_range velLocal, velLocal_ext; // local, local-ext vel-space ranges
  gkyl_create_grid_ranges(&velGrid, velGhost, &velLocal_ext, &velLocal);

  int ghost[GKYL_MAX_DIM] = {0};
  for (int d = 0; d < cdim; d++) {
    ghost[d] = confGhost[d];
  }
  struct gkyl_range local, local_ext; // local, local-ext phase-space ranges
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  // Create bmag arrays.
  struct gkyl_array *bmag_ho, *bmag;
  bmag = mkarr(use_gpu, confBasis.num_basis, confLocal_ext.volume);
  bmag_ho = bmag;
  if (use_gpu) {
    bmag_ho = mkarr(false, bmag->ncomp, bmag->size);
  }
  gkyl_proj_on_basis *proj_bmag =
    gkyl_proj_on_basis_new(&confGrid, &confBasis, poly_order + 1, 1, eval_bmag_1x, &proj_ctx);
  gkyl_proj_on_basis_advance(proj_bmag, 0.0, &confLocal, bmag_ho);
  gkyl_array_copy(bmag, bmag_ho);

  // Create distribution function arrays.
  struct gkyl_array *distf_ho, *distf;
  distf = mkarr(use_gpu, basis.num_basis, local_ext.volume);
  distf_ho = distf;
  if (use_gpu) {
    distf_ho = mkarr(false, distf->ncomp, distf->size);
  }
  gkyl_proj_on_basis *proj_distf =
    gkyl_proj_on_basis_new(&grid, &basis, poly_order + 1, 1, eval_distf_1x2v, &proj_ctx);
  gkyl_proj_on_basis_advance(proj_distf, 0.0, &local, distf_ho);
  gkyl_array_copy(distf, distf_ho);

  struct gkyl_position_map *pmap = gkyl_position_map_null_new();

  // Initialize geometry
  struct gkyl_gk_geometry_inp geometry_input = {
    .geometry_id = GKYL_GEOMETRY_MAPC2P,
    .world = {0.0},
    .mapc2p = mapc2p,
    .c2p_ctx = 0,
    .bfield_func = eval_bfield_1x,
    .bfield_ctx = &proj_ctx,
    .basis = confBasis,
    .grid = confGrid,
    .local = confLocal,
    .local_ext = confLocal_ext,
    .global = confLocal,
    .global_ext = confLocal_ext,
    .position_map = pmap,
  };
  int geo_ghost[3] = {1, 1, 1};
  geometry_input.geo_grid = gkyl_gk_geometry_augment_grid(confGrid, geometry_input);
  gkyl_cart_modal_serendip(&geometry_input.geo_basis, 3, poly_order);
  gkyl_create_grid_ranges(
    &geometry_input.geo_grid, geo_ghost, &geometry_input.geo_global_ext, &geometry_input.geo_global
  );
  memcpy(&geometry_input.geo_local, &geometry_input.geo_global, sizeof(struct gkyl_range));
  memcpy(&geometry_input.geo_local_ext, &geometry_input.geo_global_ext, sizeof(struct gkyl_range));
  // Deflate geometry.
  struct gk_geometry *gk_geom_3d = gkyl_gk_geometry_mapc2p_new(&geometry_input);
  struct gk_geometry *gk_geom = gkyl_gk_geometry_deflate(gk_geom_3d, &geometry_input);
  gkyl_gk_geometry_release(gk_geom_3d);
  // If we are on the gpu, copy from host.
  if (use_gpu) {
    struct gk_geometry *gk_geom_dev = gkyl_gk_geometry_new(gk_geom, &geometry_input, use_gpu);
    gkyl_gk_geometry_release(gk_geom);
    gk_geom = gkyl_gk_geometry_acquire(gk_geom_dev);
    gkyl_gk_geometry_release(gk_geom_dev);
  }

  // Velocity space mapping.
  struct gkyl_mapc2p_inp c2p_in = {};
  struct gkyl_velocity_map *gvm =
    gkyl_velocity_map_new(c2p_in, grid, velGrid, local, local_ext, velLocal, velLocal_ext, use_gpu);

  // Compute the integrated moments of the original f.
  struct gkyl_mom_gyrokinetic *int_mom_up = gkyl_mom_gyrokinetic_new(
    proj_ctx.mass, 0, &confBasis, &basis, &grid, gvm, gk_geom, GKYL_F_MOMENT_M0M1M2PARM2PERP, true,
    use_gpu
  );

  int num_mom = gkyl_mom_gyrokinetic_num_mom(int_mom_up);
  struct gkyl_array *intmom_grid = mkarr(use_gpu, num_mom, confLocal_ext.volume);
  double *red_intmom;
  red_intmom = gkyl_calloc_hodev(use_gpu, 2 + vdim, sizeof(double));

  gkyl_mom_gyrokinetic_advance(int_mom_up, &local, &confLocal, NULL, distf, intmom_grid);
  gkyl_array_reduce_range(red_intmom, intmom_grid, GKYL_SUM, &confLocal);
  double intmom_pre[2 + vdim];
  if (use_gpu) {
    gkyl_cu_memcpy(intmom_pre, red_intmom, sizeof(double[2 + vdim]), GKYL_CU_MEMCPY_D2H);
  } else {
    memcpy(intmom_pre, red_intmom, sizeof(double[2 + vdim]));
  }

  //  printf("\nintmom_pre = %16.14e %16.14e %16.14e %16.14e\n",intmom_pre[0],intmom_pre[1],intmom_pre[2],intmom_pre[3]);
  //  // Write distribution function to file.
  //  char fname0[1024];
  //  sprintf(fname0, "ctest_positivity_shift_gyrokinetic_1x2v_p%d_pre.gkyl", poly_order);
  //  gkyl_grid_sub_array_write(&grid, &local, NULL, distf, fname0);

  // Run the positivity shift. First time it sets ffloor in the pos_shift updater.
  struct gkyl_array *m0 = mkarr(use_gpu, confBasis.num_basis, confLocal_ext.volume);
  struct gkyl_array *ps_delta_m0 = mkarr(use_gpu, confBasis.num_basis, confLocal_ext.volume);
  struct gkyl_array *deltaf;
  deltaf = mkarr(use_gpu, basis.num_basis, local_ext.volume);
  gkyl_array_set(deltaf, -1.0, distf);

  struct gkyl_positivity_shift_gyrokinetic *pos_shift = gkyl_positivity_shift_gyrokinetic_new(
    confBasis, basis, grid, proj_ctx.mass, gk_geom, gvm, &confLocal_ext, use_gpu
  );
  gkyl_positivity_shift_gyrokinetic_advance(pos_shift, &confLocal, &local, distf, m0, ps_delta_m0);

  // Project distf and apply the positivity shift again (using new ffloor).
  gkyl_proj_on_basis_advance(proj_distf, 0.0, &local, distf_ho);
  gkyl_array_copy(distf, distf_ho);
  gkyl_positivity_shift_gyrokinetic_advance(pos_shift, &confLocal, &local, distf, m0, ps_delta_m0);

  // Compute delta f:
  gkyl_array_accumulate(deltaf, 1.0, distf);

  // Compute the integrated moments after the positivity shift.
  gkyl_mom_gyrokinetic_advance(int_mom_up, &local, &confLocal, NULL, distf, intmom_grid);
  gkyl_array_reduce_range(red_intmom, intmom_grid, GKYL_SUM, &confLocal);
  double intmom_post[2 + vdim];
  if (use_gpu) {
    gkyl_cu_memcpy(intmom_post, red_intmom, sizeof(double[2 + vdim]), GKYL_CU_MEMCPY_D2H);
  } else {
    memcpy(intmom_post, red_intmom, sizeof(double[2 + vdim]));
  }

  // Compute the integrated moments of the shift.
  struct gkyl_array *ps_intmom_grid = mkarr(use_gpu, num_mom, confLocal_ext.volume);
  gkyl_mom_gyrokinetic_advance(int_mom_up, &local, &confLocal, NULL, deltaf, ps_intmom_grid);
  gkyl_array_reduce_range(red_intmom, ps_intmom_grid, GKYL_SUM, &confLocal);
  double intmom_shift[2 + vdim];
  if (use_gpu) {
    gkyl_cu_memcpy(intmom_shift, red_intmom, sizeof(double[2 + vdim]), GKYL_CU_MEMCPY_D2H);
  } else {
    memcpy(intmom_shift, red_intmom, sizeof(double[2 + vdim]));
  }

  //  printf("intmom_post = %16.14e %16.14e %16.14e %16.14e\n",intmom_post[0],intmom_post[1],intmom_post[2],intmom_post[3]);
  //  printf("intmom_shift = %16.14e %16.14e %16.14e %16.14e\n",intmom_shift[0],intmom_shift[1],intmom_shift[2],intmom_shift[3]);
  //  // Write distribution function to file.
  //  char fname1[1024];
  //  sprintf(fname1, "ctest_positivity_shift_gyrokinetic_1x2v_p%d_post.gkyl", poly_order);
  //  gkyl_grid_sub_array_write(&grid, &local, NULL, distf, fname1);

  // Check the integrated moments.
  TEST_CHECK(gkyl_compare(intmom_shift[0], 9.13090909090910e+00, 1e-10));
  TEST_MSG(
    "intmom_shift[0]: produced: %.14e | expected: %.14e", intmom_shift[0], 9.13090909090910e+00
  );
  TEST_CHECK(gkyl_compare(intmom_shift[1], 8.61055942680578e-16, 1e-10));
  TEST_MSG(
    "intmom_shift[1]: produced: %.14e | expected: %.14e", intmom_shift[1], 8.61055942680578e-16
  );
  TEST_CHECK(gkyl_compare(intmom_shift[2], 1.79770909090909e+02, 1e-10));
  TEST_MSG(
    "intmom_shift[2]: produced: %.14e | expected: %.14e", intmom_shift[2], 1.79770909090909e+02
  );
  TEST_CHECK(gkyl_compare(intmom_shift[3], 4.58457166783993e+02, 1e-10));
  TEST_MSG(
    "intmom_shift[3]: produced: %.14e | expected: %.14e", intmom_shift[3], 4.58457166783993e+02
  );

  gkyl_array_release(bmag);
  gkyl_array_release(distf);
  gkyl_array_release(deltaf);
  gkyl_array_release(intmom_grid);
  gkyl_array_release(ps_intmom_grid);
  gkyl_array_release(ps_delta_m0);
  gkyl_array_release(m0);
  if (use_gpu) {
    gkyl_array_release(bmag_ho);
    gkyl_array_release(distf_ho);
  }
  gkyl_free_hodev(use_gpu, red_intmom);
  gkyl_proj_on_basis_release(proj_bmag);
  gkyl_proj_on_basis_release(proj_distf);
  gkyl_mom_gyrokinetic_release(int_mom_up);
  gkyl_positivity_shift_gyrokinetic_release(pos_shift);
  gkyl_gk_geometry_release(gk_geom);
  gkyl_velocity_map_release(gvm);
  gkyl_position_map_release(pmap);
}

// Map whose conf-space Jacobian J = 2x(1+z/2) varies along x and z. Along x: in a 1x simulation
// the geometry is computed on a thin 3x cell around x = world[0] and deflated, and the deflated
// jacobtot_inv is then not the weak inverse of the deflated jacobtot (their product exceeds 1 at
// the z Gauss nodes by the variance of J across the x cell). Along z: multiplying by jacobtot
// changes the shape of f in a cell, not only its density.
void
mapc2p_xsq_zlin(double t, const double *xc, double *GKYL_RESTRICT xp, void *ctx)
{
  xp[0] = xc[0] * xc[0] * (1.0 + 0.5 * xc[2]);
  xp[1] = xc[1];
  xp[2] = xc[2];
}

void
eval_distf_positive_1x2v(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0], vpar = xn[1], mu = xn[2];
  struct test_ctx *tctx = ctx;
  // Smooth and bounded in [1, 2] (times a constant), so no check node is negative.
  fout[0] = tctx->n0 * (1.5 + 0.25 * cos(2.0 * x) + 0.25 * sin(0.3 * vpar + 0.05 * mu));
}

void
eval_distf_cutoff_1x2v(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0], vpar = xn[1], mu = xn[2];
  struct test_ctx *tctx = ctx;
  double vtsq = tctx->temp / tctx->mass;
  // Maxwellian truncated to zero inside a velocity cell: the projection undershoots to negative
  // values at some check nodes there while every cell average stays non-negative.
  fout[0] = (tctx->n0 / (2.0 * M_PI * vtsq)) *
            exp(-(pow(vpar - tctx->upar, 2) + 2.0 * mu * tctx->B0 / tctx->mass) / (2.0 * vtsq));
  if (fabs(vpar) > 0.58 * tctx->vpar_max) {
    fout[0] = 0.0;
  }
}

// Number of particles (integrated M0) of distf.
static double
int_m0(
  struct gkyl_mom_gyrokinetic *int_mom_up, const struct gkyl_range *local,
  const struct gkyl_range *conf_local, const struct gkyl_array *distf,
  struct gkyl_array *intmom_grid, double *red_intmom, int num_mom, bool use_gpu
)
{
  gkyl_mom_gyrokinetic_advance(int_mom_up, local, conf_local, NULL, distf, intmom_grid);
  gkyl_array_reduce_range(red_intmom, intmom_grid, GKYL_SUM, conf_local);
  double intmom[num_mom];
  if (use_gpu) {
    gkyl_cu_memcpy(intmom, red_intmom, sizeof(double[num_mom]), GKYL_CU_MEMCPY_D2H);
  } else {
    memcpy(intmom, red_intmom, sizeof(double[num_mom]));
  }
  return intmom[0];
}

// The shift must conserve particles in a deflated 1x geometry: cells that need no shift must be
// left unchanged (they used to be scaled by the jacobtot_inv/jacobtot round trip), and the
// cells that are shifted are rescaled to their old density. A shifted cell must also keep the
// shape J_tot*shift(f/(J_tot*J_vel))*J_vel, computed here independently with the host kernels;
// the density rescale hides errors in that shape from the particle-number check.
void
test_1x2v_deflated_conservation(bool use_gpu)
{
  int poly_order = 1;
  int cdim = 1, vdim = 2;
  double vpar_max = 6.0;
  double mu_max = 36.0;
  double lower[] = {0.1, -vpar_max, 0.0}, upper[] = {1.0, vpar_max, mu_max};
  int cells[] = {4, 12, 8};
  int ndim = cdim + vdim;

  struct test_ctx proj_ctx = {
    .n0 = 1.0,
    .upar = 0,
    .temp = 2.75,
    .mass = 1.0,
    .B0 = 1.0,
    .vdim = vdim,
    .vpar_max = vpar_max,
    .mu_max = mu_max,
  };

  struct gkyl_rect_grid grid, confGrid, velGrid;
  gkyl_rect_grid_init(&grid, ndim, lower, upper, cells);
  gkyl_rect_grid_init(&confGrid, cdim, lower, upper, cells);
  gkyl_rect_grid_init(&velGrid, vdim, &lower[cdim], &upper[cdim], &cells[cdim]);

  struct gkyl_basis basis, confBasis;
  gkyl_cart_modal_gkhybrid(&basis, cdim, vdim);
  gkyl_cart_modal_serendip(&confBasis, cdim, poly_order);

  int confGhost[GKYL_MAX_CDIM] = {1};
  struct gkyl_range confLocal, confLocal_ext;
  gkyl_create_grid_ranges(&confGrid, confGhost, &confLocal_ext, &confLocal);
  int velGhost[3] = {0};
  struct gkyl_range velLocal, velLocal_ext;
  gkyl_create_grid_ranges(&velGrid, velGhost, &velLocal_ext, &velLocal);
  int ghost[GKYL_MAX_DIM] = {confGhost[0], 0, 0};
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  // Geometry: 3x cell of half width 0.1*x0 in x around x0 = 1e-4, deflated to 1x.
  struct gkyl_position_map *pmap = gkyl_position_map_null_new();
  struct gkyl_gk_geometry_inp geometry_input = {
    .geometry_id = GKYL_GEOMETRY_MAPC2P,
    .world = {1.0e-4, 0.0},
    .mapc2p = mapc2p_xsq_zlin,
    .c2p_ctx = 0,
    .bfield_func = eval_bfield_1x,
    .bfield_ctx = &proj_ctx,
    .basis = confBasis,
    .grid = confGrid,
    .local = confLocal,
    .local_ext = confLocal_ext,
    .global = confLocal,
    .global_ext = confLocal_ext,
    .position_map = pmap,
  };
  int geo_ghost[3] = {1, 1, 1};
  geometry_input.geo_grid = gkyl_gk_geometry_augment_grid(confGrid, geometry_input);
  gkyl_cart_modal_serendip(&geometry_input.geo_basis, 3, poly_order);
  gkyl_create_grid_ranges(
    &geometry_input.geo_grid, geo_ghost, &geometry_input.geo_global_ext, &geometry_input.geo_global
  );
  memcpy(&geometry_input.geo_local, &geometry_input.geo_global, sizeof(struct gkyl_range));
  memcpy(&geometry_input.geo_local_ext, &geometry_input.geo_global_ext, sizeof(struct gkyl_range));
  struct gk_geometry *gk_geom_3d = gkyl_gk_geometry_mapc2p_new(&geometry_input);
  struct gk_geometry *gk_geom = gkyl_gk_geometry_deflate(gk_geom_3d, &geometry_input);
  gkyl_gk_geometry_release(gk_geom_3d);

  // The deflated jacobtot_inv is the weak inverse of jacobtot (gk_geometry.c), and for p1 that
  // makes the jacobtot_inv/jacobtot round trip the identity to roundoff. Scale jacobtot_inv by
  // 1+1e-3 so that a shift that rewrote the cells it does not shift would rescale them visibly.
  gkyl_array_scale(gk_geom->geo_int.jacobtot_inv, 1.0 + 1.0e-3);

  // The setup must exercise the defect: P(jacobtot * jacobtot_inv) differs from 1.
  struct gkyl_range_iter citer;
  gkyl_range_iter_init(&citer, &confLocal);
  double roundtrip_excess_min = DBL_MAX;
  while (gkyl_range_iter_next(&citer)) {
    long cidx = gkyl_range_idx(&confLocal, citer.idx);
    const double *jt = gkyl_array_cfetch(gk_geom->geo_int.jacobtot, cidx);
    const double *jti = gkyl_array_cfetch(gk_geom->geo_int.jacobtot_inv, cidx);
    roundtrip_excess_min =
      fmin(roundtrip_excess_min, 0.5 * (jt[0] * jti[0] + jt[1] * jti[1]) - 1.0);
  }
  TEST_CHECK(roundtrip_excess_min > 1e-4);
  TEST_MSG("min over cells of P(jacobtot*jacobtot_inv)_0/sqrt(2) - 1: %.6e", roundtrip_excess_min);

  // Host copies of the Jacobians for the reference shape of shifted cells.
  struct gkyl_array *jacobtot_ho = mkarr(false, confBasis.num_basis, confLocal_ext.volume);
  struct gkyl_array *jacobtot_inv_ho = mkarr(false, confBasis.num_basis, confLocal_ext.volume);
  gkyl_array_copy(jacobtot_ho, gk_geom->geo_int.jacobtot);
  gkyl_array_copy(jacobtot_inv_ho, gk_geom->geo_int.jacobtot_inv);

  if (use_gpu) {
    struct gk_geometry *gk_geom_dev = gkyl_gk_geometry_new(gk_geom, &geometry_input, use_gpu);
    gkyl_gk_geometry_release(gk_geom);
    gk_geom = gkyl_gk_geometry_acquire(gk_geom_dev);
    gkyl_gk_geometry_release(gk_geom_dev);
  }

  struct gkyl_mapc2p_inp c2p_in = {};
  struct gkyl_velocity_map *gvm =
    gkyl_velocity_map_new(c2p_in, grid, velGrid, local, local_ext, velLocal, velLocal_ext, use_gpu);
  struct gkyl_array *jacobvel_ho = mkarr(false, gvm->jacobvel->ncomp, gvm->jacobvel->size);
  gkyl_array_copy(jacobvel_ho, gvm->jacobvel);

  struct gkyl_mom_gyrokinetic *int_mom_up = gkyl_mom_gyrokinetic_new(
    proj_ctx.mass, 0, &confBasis, &basis, &grid, gvm, gk_geom, GKYL_F_MOMENT_M0M1M2PARM2PERP, true,
    use_gpu
  );
  int num_mom = gkyl_mom_gyrokinetic_num_mom(int_mom_up);
  struct gkyl_array *intmom_grid = mkarr(use_gpu, num_mom, confLocal_ext.volume);
  double *red_intmom = use_gpu ? gkyl_cu_malloc(sizeof(double[num_mom])) :
                                 gkyl_malloc(sizeof(double[num_mom]));

  struct gkyl_array *distf = mkarr(use_gpu, basis.num_basis, local_ext.volume);
  struct gkyl_array *distf_ho = use_gpu ? mkarr(false, distf->ncomp, distf->size) : distf;
  struct gkyl_array *distf_pre_ho = mkarr(false, distf->ncomp, distf->size);
  struct gkyl_array *m0 = mkarr(use_gpu, confBasis.num_basis, confLocal_ext.volume);
  struct gkyl_array *ps_delta_m0 = mkarr(use_gpu, confBasis.num_basis, confLocal_ext.volume);

  struct gkyl_positivity_shift_gyrokinetic *pos_shift = gkyl_positivity_shift_gyrokinetic_new(
    confBasis, basis, grid, proj_ctx.mass, gk_geom, gvm, &confLocal_ext, use_gpu
  );

  void (*eval_distf[2])(double, const double *, double *, void *) = {
    eval_distf_positive_1x2v, eval_distf_cutoff_1x2v
  };
  for (int case_idx = 0; case_idx < 2; case_idx++) {
    gkyl_proj_on_basis *proj_distf =
      gkyl_proj_on_basis_new(&grid, &basis, poly_order + 1, 1, eval_distf[case_idx], &proj_ctx);
    gkyl_proj_on_basis_advance(proj_distf, 0.0, &local, distf_ho);
    gkyl_proj_on_basis_release(proj_distf);
    gkyl_array_copy(distf_pre_ho, distf_ho);
    gkyl_array_copy(distf, distf_ho);

    double num_pre =
      int_m0(int_mom_up, &local, &confLocal, distf, intmom_grid, red_intmom, num_mom, use_gpu);
    gkyl_positivity_shift_gyrokinetic_advance(pos_shift, &confLocal, &local, distf, m0, ps_delta_m0);
    double num_post =
      int_m0(int_mom_up, &local, &confLocal, distf, intmom_grid, red_intmom, num_mom, use_gpu);
    gkyl_array_copy(distf_ho, distf);

    // Count the phase-space cells the shift changed, and measure how far each changed cell is
    // from a scalar multiple (the density rescale) of the reference shape
    // fref = J_tot*shift(f/(J_tot*J_vel))*J_vel.
    long num_changed = 0, num_unshifted_changed = 0;
    double shape_err_max = 0.0;
    struct gkyl_range_iter piter;
    gkyl_range_iter_init(&piter, &local);
    while (gkyl_range_iter_next(&piter)) {
      long pidx = gkyl_range_idx(&local, piter.idx);
      const double *fpre = gkyl_array_cfetch(distf_pre_ho, pidx);
      const double *fpost = gkyl_array_cfetch(distf_ho, pidx);
      bool changed = false;
      for (int k = 0; k < basis.num_basis; k++) {
        changed = changed || (fpre[k] != fpost[k]);
      }
      if (!changed) {
        continue;
      }
      num_changed += 1;

      long cidx = gkyl_range_idx(&confLocal, piter.idx);
      const double *jacobtot_c = gkyl_array_cfetch(jacobtot_ho, cidx);
      const double *jacobtot_inv_c = gkyl_array_cfetch(jacobtot_inv_ho, cidx);
      const double *jacobvel_c = gkyl_array_cfetch(jacobvel_ho, pidx);
      double fdiv[basis.num_basis], fref[basis.num_basis];
      binop_cross_mul_1x2v_gkhyb_p1(jacobtot_inv_c, fpre, fdiv);
      for (int k = 0; k < basis.num_basis; k++) {
        fdiv[k] /= jacobvel_c[0];
      }
      // The floor is 0: the updater's floor factor is 0.
      bool shifted = positivity_shift_gyrokinetic_shift_only_1x2v_ser_p1(0.0, fdiv);
      num_unshifted_changed += shifted ? 0 : 1;
      binop_cross_mul_1x2v_gkhyb_p1(jacobtot_c, fdiv, fref);
      for (int k = 0; k < basis.num_basis; k++) {
        fref[k] *= jacobvel_c[0];
      }

      // Least-squares scale factor, then the largest residual relative to max |fref_k|.
      double dot_post_ref = 0.0, dot_ref_ref = 0.0, fref_max = 0.0;
      for (int k = 0; k < basis.num_basis; k++) {
        dot_post_ref += fpost[k] * fref[k];
        dot_ref_ref += fref[k] * fref[k];
        fref_max = fmax(fref_max, fabs(fref[k]));
      }
      double scale = dot_post_ref / dot_ref_ref;
      for (int k = 0; k < basis.num_basis; k++) {
        shape_err_max = fmax(shape_err_max, fabs(fpost[k] - scale * fref[k]) / fref_max);
      }
    }

    // Every changed cell had a negative check node, and kept the reference shape.
    TEST_CHECK(num_unshifted_changed == 0);
    TEST_MSG("case %d: %ld changed cells need no shift", case_idx, num_unshifted_changed);
    TEST_CHECK(shape_err_max < 1e-12);
    TEST_MSG("case %d: max relative shape error of changed cells %.3e", case_idx, shape_err_max);

    if (case_idx == 0) {
      // Nowhere negative: the shift must leave f bit-for-bit unchanged.
      TEST_CHECK(num_changed == 0);
      TEST_MSG("positive f: %ld of %ld cells changed", num_changed, local.volume);
    } else {
      // Some cells need a shift; the total particle number must be kept.
      TEST_CHECK(num_changed > 0 && num_changed < local.volume);
      TEST_MSG("cutoff f: %ld of %ld cells changed", num_changed, local.volume);
    }
    TEST_CHECK(gkyl_compare(num_post, num_pre, 1e-13));
    TEST_MSG(
      "case %d: number before %.16e after %.16e, relative change %.3e", case_idx, num_pre, num_post,
      num_post / num_pre - 1.0
    );
  }

  gkyl_positivity_shift_gyrokinetic_release(pos_shift);
  gkyl_array_release(ps_delta_m0);
  gkyl_array_release(m0);
  gkyl_array_release(distf_pre_ho);
  gkyl_array_release(jacobvel_ho);
  gkyl_array_release(jacobtot_inv_ho);
  gkyl_array_release(jacobtot_ho);
  if (use_gpu) {
    gkyl_array_release(distf_ho);
    gkyl_cu_free(red_intmom);
  } else {
    gkyl_free(red_intmom);
  }
  gkyl_array_release(distf);
  gkyl_array_release(intmom_grid);
  gkyl_mom_gyrokinetic_release(int_mom_up);
  gkyl_velocity_map_release(gvm);
  gkyl_gk_geometry_release(gk_geom);
  gkyl_position_map_release(pmap);
}

// Positive Maxwellian (no shift needed).
void
eval_distf_1x2v_pos(double t, const double *xn, double *restrict fout, void *ctx)
{
  double vpar = xn[1], mu = xn[2];
  struct test_ctx *tctx = ctx;
  double vtsq = tctx->temp / tctx->mass;
  fout[0] = (tctx->n0 / pow(2.0 * M_PI * vtsq, tctx->vdim / 2.0)) *
            exp(-(pow(vpar - tctx->upar, 2) + 2.0 * mu * tctx->B0 / tctx->mass) / (2.0 * vtsq));
}

// Number of components of a and b (indexed as rng) that differ on the cells of rng
// inside (in = true) or outside (in = false) of sub.
static long
num_diff_cells(
  const struct gkyl_array *a, const struct gkyl_array *b, const struct gkyl_range *rng,
  const struct gkyl_range *sub, bool in
)
{
  long n = 0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, rng);
  while (gkyl_range_iter_next(&iter)) {
    if (gkyl_range_contains_idx(sub, iter.idx) != in) {
      continue;
    }
    long loc = gkyl_range_idx(rng, iter.idx);
    const double *da = gkyl_array_cfetch(a, loc), *db = gkyl_array_cfetch(b, loc);
    for (int k = 0; k < a->ncomp; ++k) {
      n += da[k] != db[k];
    }
  }
  return n;
}

// Positivity shift of a phase-space range covering only part of the velocity map (both
// shift types): only the cells of the range are read and written (cells outside it are
// left bit for bit, the negative ones included), and the density is that of the range: for
// a positive f (no shift) the M0 moment of f on the range. On the GPU (the 1x2v p1 fast
// path) the results are those of the host updater.
void
test_1x2v_vel_subrange(bool use_gpu)
{
  int poly_order = 1, cdim = 1, vdim = 2, ndim = 3;
  double vpar_max = 6.0, mu_max = 36.0;
  double lower[] = {0.1, -vpar_max, 0.0}, upper[] = {1.0, vpar_max, mu_max};
  int cells[] = {2, 12, 8};
  struct test_ctx proj_ctx = {
    .n0 = 1.0,
    .upar = 0,
    .temp = 2.75,
    .mass = 1.0,
    .B0 = 1.0,
    .vdim = vdim,
    .vpar_max = vpar_max,
    .mu_max = mu_max,
  };

  struct gkyl_rect_grid grid, confGrid, velGrid;
  gkyl_rect_grid_init(&grid, ndim, lower, upper, cells);
  gkyl_rect_grid_init(&confGrid, cdim, lower, upper, cells);
  gkyl_rect_grid_init(&velGrid, vdim, &lower[cdim], &upper[cdim], &cells[cdim]);

  struct gkyl_basis basis, confBasis;
  gkyl_cart_modal_gkhybrid(&basis, cdim, vdim);
  gkyl_cart_modal_serendip(&confBasis, cdim, poly_order);

  int confGhost[GKYL_MAX_CDIM] = {1};
  struct gkyl_range confLocal, confLocal_ext;
  gkyl_create_grid_ranges(&confGrid, confGhost, &confLocal_ext, &confLocal);
  int velGhost[3] = {0};
  struct gkyl_range velLocal, velLocal_ext;
  gkyl_create_grid_ranges(&velGrid, velGhost, &velLocal_ext, &velLocal);
  int ghost[GKYL_MAX_DIM] = {1, 0, 0};
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  // Part of the velocity map: vpar cells 1..6 of 12 and mu cells 3..8 of 8, holding
  // negative cells inside (vpar cell 1, mu cells 7-8) and outside (vpar cell 12) the range.
  struct gkyl_range sub;
  gkyl_sub_range_init(&sub, &local, (int[]){1, 1, 3}, (int[]){2, 6, 8});

  struct gkyl_position_map *pmap = gkyl_position_map_null_new();
  struct gkyl_gk_geometry_inp geometry_input = {
    .geometry_id = GKYL_GEOMETRY_MAPC2P,
    .world = {0.0},
    .mapc2p = mapc2p,
    .c2p_ctx = 0,
    .bfield_func = eval_bfield_1x,
    .bfield_ctx = &proj_ctx,
    .basis = confBasis,
    .grid = confGrid,
    .local = confLocal,
    .local_ext = confLocal_ext,
    .global = confLocal,
    .global_ext = confLocal_ext,
    .position_map = pmap,
  };
  int geo_ghost[3] = {1, 1, 1};
  geometry_input.geo_grid = gkyl_gk_geometry_augment_grid(confGrid, geometry_input);
  gkyl_cart_modal_serendip(&geometry_input.geo_basis, 3, poly_order);
  gkyl_create_grid_ranges(
    &geometry_input.geo_grid, geo_ghost, &geometry_input.geo_global_ext, &geometry_input.geo_global
  );
  memcpy(&geometry_input.geo_local, &geometry_input.geo_global, sizeof(struct gkyl_range));
  memcpy(&geometry_input.geo_local_ext, &geometry_input.geo_global_ext, sizeof(struct gkyl_range));
  struct gk_geometry *gk_geom_3d = gkyl_gk_geometry_mapc2p_new(&geometry_input);
  struct gk_geometry *gk_geom_ho = gkyl_gk_geometry_deflate(gk_geom_3d, &geometry_input);
  gkyl_gk_geometry_release(gk_geom_3d);
  struct gk_geometry *gk_geom_dev =
    use_gpu ? gkyl_gk_geometry_new(gk_geom_ho, &geometry_input, true) : 0;

  struct gkyl_mapc2p_inp c2p_in = {};
  struct gkyl_velocity_map *gvm_ho =
    gkyl_velocity_map_new(c2p_in, grid, velGrid, local, local_ext, velLocal, velLocal_ext, false);
  struct gkyl_velocity_map *gvm_dev =
    use_gpu ?
      gkyl_velocity_map_new(c2p_in, grid, velGrid, local, local_ext, velLocal, velLocal_ext, true) :
      0;

  // Stock density of the range: the M0 moment of f on it.
  struct gkyl_mom_gyrokinetic *m0_up = gkyl_mom_gyrokinetic_new(
    proj_ctx.mass, 0.0, &confBasis, &basis, &grid, gvm_ho, gk_geom_ho, GKYL_F_MOMENT_M0, false,
    false
  );

  struct gkyl_array *f_init = mkarr(false, basis.num_basis, local_ext.volume);
  struct gkyl_array *f_ho = mkarr(false, basis.num_basis, local_ext.volume);
  struct gkyl_array *f_cmp = mkarr(false, basis.num_basis, local_ext.volume);
  struct gkyl_array *m0_ref = mkarr(false, confBasis.num_basis, confLocal_ext.volume);
  struct gkyl_array *m0_ho = mkarr(false, confBasis.num_basis, confLocal_ext.volume);
  struct gkyl_array *dm0_ho = mkarr(false, confBasis.num_basis, confLocal_ext.volume);
  struct gkyl_array *m0_cmp = mkarr(false, confBasis.num_basis, confLocal_ext.volume);
  struct gkyl_array *dm0_cmp = mkarr(false, confBasis.num_basis, confLocal_ext.volume);
  struct gkyl_array *f_dev = 0, *m0_dev = 0, *dm0_dev = 0;
  if (use_gpu) {
    f_dev = mkarr(true, basis.num_basis, local_ext.volume);
    m0_dev = mkarr(true, confBasis.num_basis, confLocal_ext.volume);
    dm0_dev = mkarr(true, confBasis.num_basis, confLocal_ext.volume);
  }

  enum gkyl_positivity_shift_type types[] = {
    GKYL_POSITIVITY_SHIFT_TYPE_SHIFT_ONLY, GKYL_POSITIVITY_SHIFT_TYPE_MRS_LIMITER
  };
  for (int t = 0; t < 2; ++t) {
    // The updaters (the shift type is not an input: set it, and the host kernel, here).
    struct gkyl_positivity_shift_gyrokinetic *ps_ho = gkyl_positivity_shift_gyrokinetic_new(
      confBasis, basis, grid, proj_ctx.mass, gk_geom_ho, gvm_ho, &confLocal_ext, false
    );
    ps_ho->shift_type = types[t];
    pos_shift_gk_choose_shift_kernel(ps_ho->kernels, confBasis, basis, types[t], false);
    struct gkyl_positivity_shift_gyrokinetic *ps_dev = 0;
    if (use_gpu) {
      ps_dev = gkyl_positivity_shift_gyrokinetic_new(
        confBasis, basis, grid, proj_ctx.mass, gk_geom_dev, gvm_dev, &confLocal_ext, true
      );
      ps_dev->shift_type = types[t];
    }

    for (int positive = 1; positive >= 0; --positive) {
      gkyl_proj_on_basis *proj = gkyl_proj_on_basis_new(
        &grid, &basis, poly_order + 1, 1, positive ? eval_distf_1x2v_pos : eval_distf_1x2v,
        &proj_ctx
      );
      gkyl_proj_on_basis_advance(proj, 0.0, &local, f_init);
      gkyl_proj_on_basis_release(proj);
      gkyl_mom_gyrokinetic_advance(m0_up, &sub, &confLocal, NULL, f_init, m0_ref);

      gkyl_array_copy(f_ho, f_init);
      gkyl_positivity_shift_gyrokinetic_advance(ps_ho, &confLocal, &sub, f_ho, m0_ho, dm0_ho);

      // Cells outside the range are untouched; inside, only a negative f is shifted.
      TEST_CHECK(num_diff_cells(f_ho, f_init, &local_ext, &sub, false) == 0);
      TEST_MSG("type %d positive %d: host changed cells outside the range", t, positive);
      long changed_in = num_diff_cells(f_ho, f_init, &local_ext, &sub, true);
      TEST_CHECK(positive ? changed_in == 0 : changed_in > 0);
      TEST_MSG("type %d positive %d: host changed %ld inside", t, positive, changed_in);

      struct gkyl_range_iter citer;
      gkyl_range_iter_init(&citer, &confLocal);
      while (gkyl_range_iter_next(&citer)) {
        long loc = gkyl_range_idx(&confLocal, citer.idx);
        const double *mr = gkyl_array_cfetch(m0_ref, loc), *mh = gkyl_array_cfetch(m0_ho, loc);
        for (int k = 0; positive && k < confBasis.num_basis; ++k) {
          TEST_CHECK(gkyl_compare(mr[k], mh[k], 1e-13));
          TEST_MSG("type %d: host m0[%d] %.17g, stock %.17g", t, k, mh[k], mr[k]);
        }
      }

      if (use_gpu) {
        gkyl_array_copy(f_dev, f_init);
        gkyl_positivity_shift_gyrokinetic_advance(ps_dev, &confLocal, &sub, f_dev, m0_dev, dm0_dev);
        gkyl_array_copy(f_cmp, f_dev);
        gkyl_array_copy(m0_cmp, m0_dev);
        gkyl_array_copy(dm0_cmp, dm0_dev);

        TEST_CHECK(num_diff_cells(f_cmp, f_init, &local_ext, &sub, false) == 0);
        TEST_MSG("type %d positive %d: device changed cells outside the range", t, positive);

        struct gkyl_range_iter piter;
        gkyl_range_iter_init(&piter, &sub);
        while (gkyl_range_iter_next(&piter)) {
          long loc = gkyl_range_idx(&sub, piter.idx);
          const double *h = gkyl_array_cfetch(f_ho, loc), *d = gkyl_array_cfetch(f_cmp, loc);
          double scale = 0.0;
          for (int k = 0; k < basis.num_basis; ++k) {
            scale = fmax(scale, fabs(h[k]));
          }
          for (int k = 0; k < basis.num_basis; ++k) {
            TEST_CHECK(fabs(h[k] - d[k]) <= 1e-12 * fmax(1.0, scale));
          }
        }
        gkyl_range_iter_init(&citer, &confLocal);
        while (gkyl_range_iter_next(&citer)) {
          long loc = gkyl_range_idx(&confLocal, citer.idx);
          const double *mh = gkyl_array_cfetch(m0_ho, loc), *md = gkyl_array_cfetch(m0_cmp, loc);
          const double *dh = gkyl_array_cfetch(dm0_ho, loc), *dd = gkyl_array_cfetch(dm0_cmp, loc);
          const double *mr = gkyl_array_cfetch(m0_ref, loc);
          for (int k = 0; k < confBasis.num_basis; ++k) {
            TEST_CHECK(gkyl_compare(mh[k], md[k], 1e-11) && gkyl_compare(dh[k], dd[k], 1e-11));
            TEST_MSG(
              "type %d positive %d: m0[%d] host %.17g device %.17g, delta_m0 host %.17g device "
              "%.17g",
              t, positive, k, mh[k], md[k], dh[k], dd[k]
            );
            if (positive) {
              TEST_CHECK(gkyl_compare(mr[k], md[k], 1e-12));
              TEST_MSG("type %d: device m0[%d] %.17g, stock %.17g", t, k, md[k], mr[k]);
            }
          }
        }
      }
    }

    gkyl_positivity_shift_gyrokinetic_release(ps_ho);
    if (use_gpu) {
      gkyl_positivity_shift_gyrokinetic_release(ps_dev);
    }
  }

  if (use_gpu) {
    gkyl_array_release(dm0_dev);
    gkyl_array_release(m0_dev);
    gkyl_array_release(f_dev);
    gkyl_velocity_map_release(gvm_dev);
    gkyl_gk_geometry_release(gk_geom_dev);
  }
  gkyl_array_release(dm0_cmp);
  gkyl_array_release(m0_cmp);
  gkyl_array_release(dm0_ho);
  gkyl_array_release(m0_ho);
  gkyl_array_release(m0_ref);
  gkyl_array_release(f_cmp);
  gkyl_array_release(f_ho);
  gkyl_array_release(f_init);
  gkyl_mom_gyrokinetic_release(m0_up);
  gkyl_velocity_map_release(gvm_ho);
  gkyl_gk_geometry_release(gk_geom_ho);
  gkyl_position_map_release(pmap);
}

void
test_positivity_shift_1x2v_vel_subrange_ho()
{
  test_1x2v_vel_subrange(false);
}

void
test_positivity_shift_1x2v_vel_subrange_dev()
{
  test_1x2v_vel_subrange(true);
}

void
test_positivity_shift_1x2v_ho()
{
  test_1x2v(1, false);
}

void
test_positivity_shift_1x2v_dev()
{
  test_1x2v(1, true);
}

void
test_positivity_shift_1x2v_deflated_conservation_ho()
{
  test_1x2v_deflated_conservation(false);
}

void
test_positivity_shift_1x2v_deflated_conservation_dev()
{
  test_1x2v_deflated_conservation(true);
}

#ifdef GKYL_HAVE_CUDA
static void
eval_distf_3x2v_pos_test(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0], y = xn[1], z = xn[2], vpar = xn[3], mu = xn[4];
  struct test_ctx *tctx = ctx;
  double vtsq = tctx->temp / tctx->mass;
  double base = (tctx->n0 / (2.0 * M_PI * vtsq)) *
                exp(-(pow(vpar - tctx->upar, 2) + 2.0 * mu * tctx->B0 / tctx->mass) / (2.0 * vtsq));
  double mod = 1.0 + 0.15 * sin(2.0 * M_PI * x) + 0.1 * cos(2.0 * M_PI * y) + 0.1 * sin(z);
  fout[0] = base * mod;
  if (fabs(vpar) > 0.65 * tctx->vpar_max || mu > 0.7 * tctx->mu_max) {
    fout[0] = -0.25 * (tctx->n0 / (2.0 * M_PI * vtsq));
  }
}

void
test_positivity_shift_3x2v_stack_dev()
{
  size_t stack_before = 0, stack_after = 0;
  TEST_CHECK(cudaDeviceGetLimit(&stack_before, cudaLimitStackSize) == cudaSuccess);

  int poly_order = 1;
  int cdim = 3, vdim = 2;
  int ndim = cdim + vdim;
  double vpar_max = 6.0, mu_max = 36.0;
  double lower[] = {0.1, -0.5, -1.0, -vpar_max, 0.0};
  double upper[] = {1.0, 0.5, 1.0, vpar_max, mu_max};
  int cells[] = {2, 2, 2, 4, 4};

  struct test_ctx proj_ctx = {
    .n0 = 1.0,
    .upar = 0.0,
    .temp = 2.75,
    .mass = 1.0,
    .B0 = 1.0,
    .vdim = vdim,
    .vpar_max = vpar_max,
    .mu_max = mu_max,
  };

  struct gkyl_rect_grid grid, confGrid, velGrid;
  gkyl_rect_grid_init(&grid, ndim, lower, upper, cells);
  gkyl_rect_grid_init(&confGrid, cdim, lower, upper, cells);
  gkyl_rect_grid_init(&velGrid, vdim, &lower[cdim], &upper[cdim], &cells[cdim]);

  struct gkyl_basis basis, confBasis;
  gkyl_cart_modal_gkhybrid(&basis, cdim, vdim);
  gkyl_cart_modal_serendip(&confBasis, cdim, poly_order);

  int confGhost[3] = {1, 1, 1};
  struct gkyl_range confLocal, confLocal_ext;
  gkyl_create_grid_ranges(&confGrid, confGhost, &confLocal_ext, &confLocal);
  int velGhost[2] = {0, 0};
  struct gkyl_range velLocal, velLocal_ext;
  gkyl_create_grid_ranges(&velGrid, velGhost, &velLocal_ext, &velLocal);
  int ghost[5] = {1, 1, 1, 0, 0};
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  struct gkyl_position_map *pmap = gkyl_position_map_null_new();
  struct gkyl_gk_geometry_inp geometry_input = {
    .geometry_id = GKYL_GEOMETRY_MAPC2P,
    .world = {0.0},
    .mapc2p = mapc2p,
    .c2p_ctx = 0,
    .bfield_func = eval_bfield_1x,
    .bfield_ctx = &proj_ctx,
    .basis = confBasis,
    .grid = confGrid,
    .local = confLocal,
    .local_ext = confLocal_ext,
    .global = confLocal,
    .global_ext = confLocal_ext,
    .position_map = pmap,
  };
  geometry_input.geo_grid = confGrid;
  geometry_input.geo_basis = confBasis;
  geometry_input.geo_global = confLocal;
  geometry_input.geo_global_ext = confLocal_ext;
  geometry_input.geo_local = confLocal;
  geometry_input.geo_local_ext = confLocal_ext;

  struct gk_geometry *gk_geom_ho = gkyl_gk_geometry_mapc2p_new(&geometry_input);
  struct gk_geometry *gk_geom_dev = gkyl_gk_geometry_new(gk_geom_ho, &geometry_input, true);

  struct gkyl_mapc2p_inp c2p_in = {};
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

  gkyl_proj_on_basis *proj_f =
    gkyl_proj_on_basis_new(&grid, &basis, poly_order + 1, 1, eval_distf_3x2v_pos_test, &proj_ctx);
  gkyl_proj_on_basis_advance(proj_f, 0.0, &local, distf_ho);
  gkyl_proj_on_basis_release(proj_f);
  gkyl_array_copy(distf_dev, distf_ho);

  struct gkyl_positivity_shift_gyrokinetic *ps_ho = gkyl_positivity_shift_gyrokinetic_new(
    confBasis, basis, grid, proj_ctx.mass, gk_geom_ho, gvm_ho, &confLocal_ext, false
  );
  struct gkyl_positivity_shift_gyrokinetic *ps_dev = gkyl_positivity_shift_gyrokinetic_new(
    confBasis, basis, grid, proj_ctx.mass, gk_geom_dev, gvm_dev, &confLocal_ext, true
  );

  gkyl_positivity_shift_gyrokinetic_advance(ps_ho, &confLocal, &local, distf_ho, m0_ho, dm0_ho);
  gkyl_positivity_shift_gyrokinetic_advance(ps_dev, &confLocal, &local, distf_dev, m0_dev, dm0_dev);
  gkyl_array_copy(distf_cmp, distf_dev);
  gkyl_array_copy(m0_cmp, m0_dev);
  gkyl_array_copy(dm0_cmp, dm0_dev);

  struct gkyl_range_iter piter;
  gkyl_range_iter_init(&piter, &local);
  while (gkyl_range_iter_next(&piter)) {
    long idx = gkyl_range_idx(&local, piter.idx);
    const double *h = gkyl_array_cfetch(distf_ho, idx);
    const double *d = gkyl_array_cfetch(distf_cmp, idx);
    double cell_scale = 0.0;
    for (int k = 0; k < basis.num_basis; ++k) {
      cell_scale = fmax(cell_scale, fabs(h[k]));
    }
    double tol = 1e-12 * fmax(1.0, cell_scale);
    for (int k = 0; k < basis.num_basis; ++k) {
      TEST_CHECK(fabs(h[k] - d[k]) <= tol);
      TEST_MSG(
        "advance idx=%ld k=%d ho=%.16e dev=%.16e diff=%.3e tol=%.3e", idx, k, h[k], d[k],
        h[k] - d[k], tol
      );
    }
  }

  struct gkyl_range_iter citer;
  gkyl_range_iter_init(&citer, &confLocal);
  while (gkyl_range_iter_next(&citer)) {
    long idx = gkyl_range_idx(&confLocal, citer.idx);
    const double *mh = gkyl_array_cfetch(m0_ho, idx);
    const double *md = gkyl_array_cfetch(m0_cmp, idx);
    const double *dh = gkyl_array_cfetch(dm0_ho, idx);
    const double *dd = gkyl_array_cfetch(dm0_cmp, idx);
    for (int k = 0; k < confBasis.num_basis; ++k) {
      TEST_CHECK(gkyl_compare(mh[k], md[k], 1e-11));
      TEST_CHECK(gkyl_compare(dh[k], dd[k], 1e-11));
    }
  }

  // Also test quasineutrality_scale parity in 3x2v.
  struct gkyl_array *dm0s_ho = mkarr(false, confBasis.num_basis, confLocal_ext.volume);
  struct gkyl_array *dm0s_dev = mkarr(true, confBasis.num_basis, confLocal_ext.volume);
  struct gkyl_array *dm0r_ho = mkarr(false, confBasis.num_basis, confLocal_ext.volume);
  struct gkyl_array *dm0r_dev = mkarr(true, confBasis.num_basis, confLocal_ext.volume);
  gkyl_range_iter_init(&citer, &confLocal);
  while (gkyl_range_iter_next(&citer)) {
    long idx = gkyl_range_idx(&confLocal, citer.idx);
    double *ds = gkyl_array_fetch(dm0s_ho, idx);
    double *dr = gkyl_array_fetch(dm0r_ho, idx);
    for (int k = 0; k < confBasis.num_basis; ++k) {
      ds[k] = (k == 0) ? 0.2 : 0.01 * (k + 1);
      dr[k] = (k == 0) ? 0.35 : 0.015 * (k + 1);
    }
  }
  gkyl_array_copy(dm0s_dev, dm0s_ho);
  gkyl_array_copy(dm0r_dev, dm0r_ho);

  gkyl_positivity_shift_gyrokinetic_quasineutrality_scale(
    ps_ho, &confLocal, &local, dm0s_ho, dm0s_ho, dm0r_ho, m0_ho, distf_ho
  );
  gkyl_positivity_shift_gyrokinetic_quasineutrality_scale(
    ps_dev, &confLocal, &local, dm0s_dev, dm0s_dev, dm0r_dev, m0_dev, distf_dev
  );
  gkyl_array_copy(distf_cmp, distf_dev);

  gkyl_range_iter_init(&piter, &local);
  while (gkyl_range_iter_next(&piter)) {
    long idx = gkyl_range_idx(&local, piter.idx);
    const double *h = gkyl_array_cfetch(distf_ho, idx);
    const double *d = gkyl_array_cfetch(distf_cmp, idx);
    double cell_scale = 0.0;
    for (int k = 0; k < basis.num_basis; ++k) {
      cell_scale = fmax(cell_scale, fabs(h[k]));
    }
    double tol = 1e-12 * fmax(1.0, cell_scale);
    for (int k = 0; k < basis.num_basis; ++k) {
      TEST_CHECK(fabs(h[k] - d[k]) <= tol);
      TEST_MSG(
        "qn_scale idx=%ld k=%d ho=%.16e dev=%.16e diff=%.3e tol=%.3e", idx, k, h[k], d[k],
        h[k] - d[k], tol
      );
    }
  }

  TEST_CHECK(cudaDeviceSynchronize() == cudaSuccess);
  TEST_CHECK(cudaDeviceGetLimit(&stack_after, cudaLimitStackSize) == cudaSuccess);
  TEST_CHECK(stack_after <= stack_before);
  TEST_MSG(
    "positivity_shift_gk 3x2v p1 stack grew: before=%zu after=%zu", stack_before, stack_after
  );

  gkyl_array_release(dm0r_dev);
  gkyl_array_release(dm0r_ho);
  gkyl_array_release(dm0s_dev);
  gkyl_array_release(dm0s_ho);
  gkyl_positivity_shift_gyrokinetic_release(ps_dev);
  gkyl_positivity_shift_gyrokinetic_release(ps_ho);
  gkyl_array_release(dm0_cmp);
  gkyl_array_release(dm0_dev);
  gkyl_array_release(dm0_ho);
  gkyl_array_release(m0_cmp);
  gkyl_array_release(m0_dev);
  gkyl_array_release(m0_ho);
  gkyl_array_release(distf_cmp);
  gkyl_array_release(distf_dev);
  gkyl_array_release(distf_ho);
  gkyl_velocity_map_release(gvm_dev);
  gkyl_velocity_map_release(gvm_ho);
  gkyl_gk_geometry_release(gk_geom_dev);
  gkyl_gk_geometry_release(gk_geom_ho);
  gkyl_position_map_release(pmap);
}
#endif

TEST_LIST = {
  {"test_positivity_shift_1x2v_ho", test_positivity_shift_1x2v_ho},
  {"test_positivity_shift_1x2v_deflated_conservation_ho",
   test_positivity_shift_1x2v_deflated_conservation_ho},
  {"test_positivity_shift_1x2v_vel_subrange_ho", test_positivity_shift_1x2v_vel_subrange_ho},
#ifdef GKYL_HAVE_CUDA
  {"test_positivity_shift_1x2v_vel_subrange_dev", test_positivity_shift_1x2v_vel_subrange_dev},
  {"test_positivity_shift_1x2v_dev", test_positivity_shift_1x2v_dev},
  {"test_positivity_shift_1x2v_deflated_conservation_dev",
   test_positivity_shift_1x2v_deflated_conservation_dev},
  {"test_positivity_shift_3x2v_stack_dev", test_positivity_shift_3x2v_stack_dev},
#endif
  {NULL, NULL}
};
