// Wave 5 unit test: non-RDC fast paths of hyper_dg (Maxwell), ghost_surf_calc and boundary_flux
// (both positive GK 1x2v/2x2v activation+parity and non-GK fallback).

#include <acutest.h>
#include <math.h>
#include <string.h>

#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_boundary_flux.h>
#include <gkyl_boundary_flux_priv.h>
#include <gkyl_dg_advection.h>
#include <gkyl_dg_gyrokinetic.h>
#include <gkyl_dg_maxwell.h>
#include <gkyl_ghost_surf_calc.h>
#include <gkyl_ghost_surf_calc_priv.h>
#include <gkyl_gk_geometry.h>
#include <gkyl_gk_geometry_mapc2p.h>
#include <gkyl_hyper_dg.h>
#include <gkyl_hyper_dg_priv.h>
#include <gkyl_position_map.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_velocity_map.h>
#include <gkyl_vlasov_position_map.h>

#ifdef GKYL_HAVE_CUDA
bool gkyl_hyper_dg_is_fast_cu(const struct gkyl_hyper_dg *up);
void gkyl_hyper_dg_set_update_vol_cu(struct gkyl_hyper_dg *up, int update_vol_term);
bool gkyl_boundary_flux_is_fast_cu(const struct gkyl_boundary_flux *up);
bool gkyl_boundary_flux_try_eqn_fast_cu(
  const struct gkyl_boundary_flux *up, int eqn_idx, const struct gkyl_array *fIn,
  struct gkyl_array *fluxOut
);
bool gkyl_ghost_surf_calc_is_fast_cu(const struct gkyl_ghost_surf_calc *gcalc);
bool gkyl_ghost_surf_calc_try_fast_cu(
  const struct gkyl_ghost_surf_calc *gcalc, const struct gkyl_range *phase_rng,
  const struct gkyl_array *fIn, struct gkyl_array *rhs
);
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
    long l = gkyl_range_idx(rng, iter.idx);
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

static double
rel_l2(const struct gkyl_array *a, const struct gkyl_array *b)
{
  double num = 0.0, den = 0.0;
  const double *ad = (const double *)a->data, *bd = (const double *)b->data;
  long n = (long)(a->ncomp * a->size);
  for (long i = 0; i < n; i++) {
    const double d = ad[i] - bd[i];
    num += d * d;
    den += bd[i] * bd[i];
  }
  return sqrt(num) / (sqrt(den) > 0.0 ? sqrt(den) : 1.0);
}

// Build a Maxwell eqn on a uniform grid with an identity position map.
static struct gkyl_dg_eqn *
maxwell_eqn(
  const struct gkyl_rect_grid *grid, const struct gkyl_basis *cbasis, struct gkyl_range *crange,
  struct gkyl_range *crange_ext, struct gkyl_vlasov_position_map **pos_map, bool use_gpu
)
{
  const int ghost[3] = {1, 1, 1};
  gkyl_create_grid_ranges(grid, ghost, crange_ext, crange);
  struct gkyl_vlasov_position_map_inp inp_pmap[GKYL_MAX_CDIM] = {0};
  *pos_map = gkyl_vlasov_position_map_new(grid, crange, crange_ext, cbasis, inp_pmap, use_gpu);
  struct gkyl_dg_maxwell_inp inp = {
    .cbasis = cbasis,
    .crange = crange,
    .jacob_pos = (*pos_map)->jacob_pos,
    .field_id = GKYL_FIELD_E_B,
    .lightSpeed = 1.0,
    .elcErrorSpeedFactor = 0.0,
    .mgnErrorSpeedFactor = 0.0,
    .use_gpu = use_gpu,
  };
  return gkyl_dg_maxwell_inew(&inp);
}

static void
test_hyper_dg_maxwell_cpu_smoke(void)
{
  int cells[1] = {4};
  double lower[1] = {0.0}, upper[1] = {1.0};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 1, lower, upper, cells);

  struct gkyl_basis cbasis;
  gkyl_cart_modal_serendip(&cbasis, 1, 1);
  const long ncomp = 8L * cbasis.num_basis;

  struct gkyl_range crange, crange_ext;
  struct gkyl_vlasov_position_map *pmap = 0;
  struct gkyl_dg_eqn *eqn = maxwell_eqn(&grid, &cbasis, &crange, &crange_ext, &pmap, false);

  int up_dirs[GKYL_MAX_DIM] = {0}, zero_flux[2 * GKYL_MAX_DIM] = {0};
  struct gkyl_hyper_dg *up =
    gkyl_hyper_dg_new(&grid, &cbasis, eqn, 1, up_dirs, zero_flux, 1, false);
  struct gkyl_array *fin = mkarr(false, ncomp, crange_ext.volume);
  struct gkyl_array *rhs = mkarr(false, ncomp, crange_ext.volume);
  struct gkyl_array *cfl = mkarr(false, 1, crange_ext.volume);
  gkyl_array_clear(fin, 0.5);
  gkyl_array_clear(rhs, 0.0);
  gkyl_array_clear(cfl, 0.0);
  gkyl_hyper_dg_advance(up, &crange, fin, cfl, rhs);
  TEST_CHECK(crange.volume == 4);

  gkyl_hyper_dg_release(up);
  gkyl_dg_eqn_release(eqn);
  gkyl_vlasov_position_map_release(pmap);
  gkyl_array_release(fin);
  gkyl_array_release(rhs);
  gkyl_array_release(cfl);
}

#ifdef GKYL_HAVE_CUDA
// CPU vs GPU hyper_dg parity, fast-path activation, and set_update_vol_cu(0).
static void
test_hyper_dg_maxwell(int cdim, int poly_order, int update_vol)
{
  int cells[3] = {4, 4, 4};
  double lower[3] = {0.0, 0.0, 0.0}, upper[3] = {1.0, 1.0, 1.0};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);

  struct gkyl_basis cbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, poly_order);
  const long ncomp = 8L * cbasis.num_basis;

  struct gkyl_range crange, crange_ext;
  struct gkyl_vlasov_position_map *pmap_cpu = 0, *pmap_gpu = 0;
  struct gkyl_dg_eqn *eqn_cpu =
    maxwell_eqn(&grid, &cbasis, &crange, &crange_ext, &pmap_cpu, false);
  struct gkyl_dg_eqn *eqn_gpu =
    maxwell_eqn(&grid, &cbasis, &crange, &crange_ext, &pmap_gpu, true);

  int up_dirs[GKYL_MAX_DIM] = {0, 1, 2};
  int zero_flux[2 * GKYL_MAX_DIM] = {0};
  struct gkyl_hyper_dg *up_cpu =
    gkyl_hyper_dg_new(&grid, &cbasis, eqn_cpu, cdim, up_dirs, zero_flux, update_vol, false);
  struct gkyl_hyper_dg *up_gpu =
    gkyl_hyper_dg_new(&grid, &cbasis, eqn_gpu, cdim, up_dirs, zero_flux, update_vol, true);

  TEST_CHECK(gkyl_hyper_dg_is_fast_cu(up_gpu));

  struct gkyl_array *fin = mkarr(false, ncomp, crange_ext.volume);
  struct gkyl_array *fin_gpu = mkarr(true, ncomp, crange_ext.volume);
  struct gkyl_array *rhs_cpu = mkarr(false, ncomp, crange_ext.volume);
  struct gkyl_array *rhs_gpu = mkarr(true, ncomp, crange_ext.volume);
  struct gkyl_array *cfl_cpu = mkarr(false, 1, crange_ext.volume);
  struct gkyl_array *cfl_gpu = mkarr(true, 1, crange_ext.volume);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &crange_ext);
  long l = 0;
  while (gkyl_range_iter_next(&iter)) {
    long idx = gkyl_range_idx(&crange_ext, iter.idx);
    double *fd = (double *)gkyl_array_fetch(fin, idx);
    for (long k = 0; k < ncomp; k++) {
      fd[k] = 0.5 + 0.25 * sin(0.7 * (l + 1) + 1.3 * k);
    }
    l++;
  }
  gkyl_array_copy(fin_gpu, fin);
  gkyl_array_clear(rhs_cpu, 0.0);
  gkyl_array_clear(rhs_gpu, 0.0);
  gkyl_array_clear(cfl_cpu, 0.0);
  gkyl_array_clear(cfl_gpu, 0.0);

  gkyl_hyper_dg_advance(up_cpu, &crange, fin, cfl_cpu, rhs_cpu);
  gkyl_hyper_dg_advance(up_gpu, &crange, fin_gpu, cfl_gpu, rhs_gpu);

  struct gkyl_array *rhs_ref = mkarr(false, ncomp, crange_ext.volume);
  struct gkyl_array *cfl_ref = mkarr(false, 1, crange_ext.volume);
  gkyl_array_copy(rhs_ref, rhs_gpu);
  gkyl_array_copy(cfl_ref, cfl_gpu);

  double err_rhs = rel_l2(rhs_ref, rhs_cpu);
  double err_cfl = rel_l2(cfl_ref, cfl_cpu);
  TEST_CHECK(err_rhs < 1e-12);
  TEST_MSG("hyper_dg maxwell %dx p%d rhs rel_l2=%.3e", cdim, poly_order, err_rhs);
  TEST_CHECK(err_cfl < 1e-12);
  TEST_MSG("hyper_dg maxwell %dx p%d cfl rel_l2=%.3e", cdim, poly_order, err_cfl);

  // set_update_vol_cu(0) must be honored by the fast path.
  struct gkyl_hyper_dg *up_cpu0 =
    gkyl_hyper_dg_new(&grid, &cbasis, eqn_cpu, cdim, up_dirs, zero_flux, 0, false);
  gkyl_array_clear(rhs_cpu, 0.0);
  gkyl_array_clear(cfl_cpu, 0.0);
  gkyl_hyper_dg_advance(up_cpu0, &crange, fin, cfl_cpu, rhs_cpu);

  gkyl_hyper_dg_set_update_vol_cu(up_gpu, 0);
  gkyl_array_clear(rhs_gpu, 0.0);
  gkyl_array_clear(cfl_gpu, 0.0);
  gkyl_hyper_dg_advance(up_gpu, &crange, fin_gpu, cfl_gpu, rhs_gpu);
  gkyl_array_copy(rhs_ref, rhs_gpu);
  TEST_CHECK(rel_l2(rhs_ref, rhs_cpu) < 1e-12);

  // Empty update range: clean no-op.
  int lo[GKYL_MAX_DIM] = {2, 2, 2}, up_idx[GKYL_MAX_DIM] = {1, 1, 1};
  struct gkyl_range empty;
  gkyl_sub_range_init(&empty, &crange, lo, up_idx);
  TEST_CHECK(empty.volume == 0);
  gkyl_array_clear(rhs_gpu, 0.0);
  gkyl_hyper_dg_advance(up_gpu, &empty, fin_gpu, cfl_gpu, rhs_gpu);
  gkyl_array_copy(rhs_ref, rhs_gpu);
  double maxv = 0.0;
  for (size_t i = 0; i < rhs_ref->ncomp * rhs_ref->size; i++) {
    maxv = fmax(maxv, fabs(((double *)rhs_ref->data)[i]));
  }
  TEST_CHECK(maxv == 0.0);

  gkyl_hyper_dg_release(up_cpu);
  gkyl_hyper_dg_release(up_cpu0);
  gkyl_hyper_dg_release(up_gpu);
  gkyl_dg_eqn_release(eqn_cpu);
  gkyl_dg_eqn_release(eqn_gpu);
  gkyl_vlasov_position_map_release(pmap_cpu);
  gkyl_vlasov_position_map_release(pmap_gpu);
  gkyl_array_release(fin);
  gkyl_array_release(fin_gpu);
  gkyl_array_release(rhs_cpu);
  gkyl_array_release(rhs_gpu);
  gkyl_array_release(rhs_ref);
  gkyl_array_release(cfl_cpu);
  gkyl_array_release(cfl_gpu);
  gkyl_array_release(cfl_ref);
}

static void
test_hyper_dg_maxwell_1x(void)
{
  test_hyper_dg_maxwell(1, 1, 1);
  test_hyper_dg_maxwell(1, 2, 1);
}

static void
test_hyper_dg_maxwell_2x(void)
{
  test_hyper_dg_maxwell(2, 1, 1);
  test_hyper_dg_maxwell(3, 1, 1);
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

// Positive GK boundary_flux activation + CPU-vs-GPU parity for 1x2v and 2x2v gkhyb p1.
static void
check_gk_boundary_flux(int cdim, int dir, enum gkyl_edge_loc edge)
{
  const int vdim = 2;
  const int pdim = cdim + vdim;
  int cells[5] = {4, 4, 4, 4, 4};
  int ghost[5] = {1, 1, 1, 0, 0};
  double lower[5] = {0.0, 0.0, 0.0, -2.0, 0.0};
  double upper[5] = {1.0, 1.0, 1.0, 2.0, 1.0};
  for (int d = 0; d < cdim; ++d) {
    ghost[d] = 1;
    cells[d] = 3;
    lower[d] = 0.0;
    upper[d] = 1.0;
  }
  ghost[cdim] = 0;
  ghost[cdim + 1] = 0;
  cells[cdim] = 3;
  cells[cdim + 1] = 2;
  lower[cdim] = -2.0;
  upper[cdim] = 2.0;
  lower[cdim + 1] = 0.0;
  upper[cdim + 1] = 1.0;

  struct gkyl_rect_grid cgrid, pgrid, vgrid;
  gkyl_rect_grid_init(&cgrid, cdim, lower, upper, cells);
  gkyl_rect_grid_init(&pgrid, pdim, lower, upper, cells);
  gkyl_rect_grid_init(&vgrid, vdim, lower + cdim, upper + cdim, cells + cdim);

  struct gkyl_range crng, crng_ext, prng, prng_ext, vrng, vrng_ext;
  gkyl_create_grid_ranges(&cgrid, ghost, &crng_ext, &crng);
  gkyl_create_grid_ranges(&pgrid, ghost, &prng_ext, &prng);
  int vghost[2] = {0, 0};
  gkyl_create_grid_ranges(&vgrid, vghost, &vrng_ext, &vrng);

  struct gkyl_basis cbasis, pbasis, surf_basis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 1);
  gkyl_cart_modal_gkhybrid(&pbasis, cdim, vdim);
  gkyl_cart_modal_gkhybrid(&surf_basis, cdim - 1, vdim);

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

  struct gkyl_dg_eqn *eqn_h = gkyl_dg_gyrokinetic_new(
    &cbasis, &pbasis, &crng, &prng, 1.0, 1.0, GKYL_GK_COLLISIONLESS_ES, geo_h, gvm_h, false
  );
  struct gkyl_dg_eqn *eqn_d = gkyl_dg_gyrokinetic_new(
    &cbasis, &pbasis, &crng, &prng, 1.0, 1.0, GKYL_GK_COLLISIONLESS_ES, geo_d, gvm_d, true
  );

  // Surface flux array: cdim * surf_basis.num_basis per cell.
  long ncomp_fs = (long)cdim * surf_basis.num_basis;
  struct gkyl_array *fs_h = mkarr(false, ncomp_fs, prng_ext.volume);
  struct gkyl_array *fs_d = mkarr(true, ncomp_fs, prng_ext.volume);
  struct gkyl_array *phi_h = mkarr(false, cbasis.num_basis, crng_ext.volume);
  struct gkyl_array *phi_d = mkarr(true, cbasis.num_basis, crng_ext.volume);
  gkyl_array_clear(phi_h, 0.0);
  gkyl_array_clear(phi_d, 0.0);
  for (size_t i = 0; i < fs_h->size * fs_h->ncomp; ++i) {
    ((double *)fs_h->data)[i] = 0.25 * sin(0.31 * (double)(i + 1)) + 0.1 * cos(0.17 * (double)i);
  }
  gkyl_array_copy(fs_d, fs_h);

  gkyl_gyrokinetic_set_auxfields(
    eqn_h, (struct gkyl_dg_gyrokinetic_auxfields){
             .flux_surf = fs_h, .phi = phi_h, .apar = phi_h, .apardot = phi_h
           }
  );
  gkyl_gyrokinetic_set_auxfields(
    eqn_d, (struct gkyl_dg_gyrokinetic_auxfields){
             .flux_surf = fs_d, .phi = phi_d, .apar = phi_d, .apardot = phi_d
           }
  );

  struct gkyl_range skin_r, ghost_r;
  gkyl_skin_ghost_ranges(&skin_r, &ghost_r, dir, edge, &prng_ext, ghost);

  const struct gkyl_dg_eqn *eqns_h[] = {eqn_h};
  const struct gkyl_dg_eqn *eqns_d[] = {eqn_d};
  struct gkyl_boundary_flux *bf_h =
    gkyl_boundary_flux_new(dir, edge, &pgrid, &skin_r, &ghost_r, 1, eqns_h, false);
  struct gkyl_boundary_flux *bf_d =
    gkyl_boundary_flux_new(dir, edge, &pgrid, &skin_r, &ghost_r, 1, eqns_d, true);

  // Must select the self-contained non-RDC fast path.
  TEST_CHECK(gkyl_boundary_flux_is_fast_cu(bf_d));

  struct gkyl_array *fin_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *fin_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *out_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *out_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *out_g = mkarr(false, pbasis.num_basis, prng_ext.volume);
  gkyl_array_clear(fin_h, 1.0);
  gkyl_array_copy(fin_d, fin_h);
  gkyl_array_clear(out_h, 0.0);
  gkyl_array_clear(out_d, 0.0);

  gkyl_boundary_flux_advance(bf_h, fin_h, out_h);
  gkyl_boundary_flux_advance(bf_d, fin_d, out_d);
  gkyl_array_copy(out_g, out_d);

  double err = rel_l2_range(out_g, out_h, &ghost_r);
  TEST_CHECK(err < 1e-12);
  TEST_MSG("gk boundary_flux %dx2v dir=%d edge=%d err=%.3e", cdim, dir, (int)edge, err);

  gkyl_boundary_flux_release(bf_h);
  gkyl_boundary_flux_release(bf_d);
  gkyl_dg_eqn_release(eqn_h);
  gkyl_dg_eqn_release(eqn_d);
  gkyl_velocity_map_release(gvm_h);
  gkyl_velocity_map_release(gvm_d);
  gkyl_gk_geometry_release(geo_h);
  gkyl_gk_geometry_release(geo_d);
  gkyl_position_map_release(pmap);
  gkyl_array_release(fs_h);
  gkyl_array_release(fs_d);
  gkyl_array_release(phi_h);
  gkyl_array_release(phi_d);
  gkyl_array_release(fin_h);
  gkyl_array_release(fin_d);
  gkyl_array_release(out_h);
  gkyl_array_release(out_d);
  gkyl_array_release(out_g);
}

static void
test_boundary_flux_gk_fast(void)
{
  check_gk_boundary_flux(1, 0, GKYL_LOWER_EDGE);
  check_gk_boundary_flux(1, 0, GKYL_UPPER_EDGE);
  check_gk_boundary_flux(2, 0, GKYL_LOWER_EDGE);
  check_gk_boundary_flux(2, 1, GKYL_LOWER_EDGE);
  check_gk_boundary_flux(2, 1, GKYL_UPPER_EDGE);
}

// A Maxwell equation is not a gyrokinetic equation: boundary_flux must decline and use fallback.
static void
test_boundary_flux_fallback(void)
{
  int cells[2] = {4, 4};
  double lower[2] = {0.0, 0.0}, upper[2] = {1.0, 1.0};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 2, lower, upper, cells);

  struct gkyl_basis cbasis;
  gkyl_cart_modal_serendip(&cbasis, 2, 1);
  const long ncomp = 8L * cbasis.num_basis;
  struct gkyl_range crange, crange_ext;
  struct gkyl_vlasov_position_map *pmap = 0;
  struct gkyl_dg_eqn *eqn = maxwell_eqn(&grid, &cbasis, &crange, &crange_ext, &pmap, true);

  int ghost_lo[2] = {1, 1}, ghost_up[2] = {1, 1};
  struct gkyl_range ghost_r;
  gkyl_sub_range_init(&ghost_r, &crange_ext, ghost_lo, ghost_up);
  int skin_lo[2] = {2, 1}, skin_up[2] = {2, 1};
  struct gkyl_range skin_r;
  gkyl_sub_range_init(&skin_r, &crange_ext, skin_lo, skin_up);

  struct gkyl_boundary_flux *bflux = gkyl_boundary_flux_new(
    0, GKYL_LOWER_EDGE, &grid, &skin_r, &ghost_r, 1, (const struct gkyl_dg_eqn **)&eqn, true
  );
  TEST_CHECK(!gkyl_boundary_flux_is_fast_cu(bflux));

  struct gkyl_array *fin = mkarr(true, ncomp, crange_ext.volume);
  struct gkyl_array *flux = mkarr(true, ncomp, crange_ext.volume);
  gkyl_array_clear(fin, 0.0);
  gkyl_array_clear(flux, 0.0);
  TEST_CHECK(!gkyl_boundary_flux_try_eqn_fast_cu(bflux, 0, fin, flux));

  gkyl_boundary_flux_release(bflux);
  gkyl_dg_eqn_release(eqn);
  gkyl_vlasov_position_map_release(pmap);
  gkyl_array_release(fin);
  gkyl_array_release(flux);
}

// The Maxwell ghost-surface update is an exact no-op and is served by the fast path.
static void
test_ghost_surf_maxwell(void)
{
  int cells[2] = {4, 4};
  double lower[2] = {0.0, 0.0}, upper[2] = {1.0, 1.0};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 2, lower, upper, cells);

  struct gkyl_basis cbasis;
  gkyl_cart_modal_serendip(&cbasis, 2, 1);
  const long ncomp = 8L * cbasis.num_basis;
  struct gkyl_range crange, crange_ext;
  struct gkyl_vlasov_position_map *pmap = 0;
  struct gkyl_dg_eqn *eqn = maxwell_eqn(&grid, &cbasis, &crange, &crange_ext, &pmap, true);

  struct gkyl_ghost_surf_calc *gcalc = gkyl_ghost_surf_calc_new(&grid, eqn, 2, true);
  TEST_CHECK(gkyl_ghost_surf_calc_is_fast_cu(gcalc));

  struct gkyl_array *fin = mkarr(true, ncomp, crange_ext.volume);
  struct gkyl_array *rhs = mkarr(true, ncomp, crange_ext.volume);
  gkyl_array_clear(fin, 1.0);
  gkyl_array_clear(rhs, 0.0);
  TEST_CHECK(gkyl_ghost_surf_calc_try_fast_cu(gcalc, &crange, fin, rhs));

  gkyl_ghost_surf_calc_release(gcalc);
  gkyl_dg_eqn_release(eqn);
  gkyl_vlasov_position_map_release(pmap);
  gkyl_array_release(fin);
  gkyl_array_release(rhs);
}
#endif

TEST_LIST = {
  {"hyper_dg_maxwell_cpu_smoke", test_hyper_dg_maxwell_cpu_smoke},
#ifdef GKYL_HAVE_CUDA
  {"hyper_dg_maxwell_1x", test_hyper_dg_maxwell_1x},
  {"hyper_dg_maxwell_2x", test_hyper_dg_maxwell_2x},
  {"boundary_flux_gk_fast", test_boundary_flux_gk_fast},
  {"boundary_flux_fallback", test_boundary_flux_fallback},
  {"ghost_surf_maxwell", test_ghost_surf_maxwell},
#endif
  {0, 0},
};
