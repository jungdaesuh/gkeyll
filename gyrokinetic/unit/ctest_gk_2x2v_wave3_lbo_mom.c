// Parity and positive fast-path activation tests for the Wave 3 2x2v p1
// gyrokinetic LBO, moment and LBO boundary-correction device kernels:
//   - dg_updater_lbo_gyrokinetic_2x2v_cu.cu  (identity and non-uniform vel_map)
//   - mom_calc_gyrokinetic_2x2v_cu.cu        (all supported moment types)
//   - mom_calc_bcorr_gyrokinetic_2x2v_cu.cu  (all four velocity edges)
// Each device fast path is checked to be actually selected (positive activation
// gate) and compared against the host path on the same inputs: rel_l2 < 1e-12
// on the LBO RHS and cflrate, the moments, and the boundary corrections, with
// ghost cells preserved bit for bit and an empty update range a no-op.

#include <acutest.h>

#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_lbo_gyrokinetic_diff.h>
#include <gkyl_dg_lbo_gyrokinetic_drag.h>
#include <gkyl_dg_updater_lbo_gyrokinetic.h>
#include <gkyl_dg_updater_lbo_gyrokinetic_2x2v_priv.h>
#include <gkyl_dg_updater_lbo_gyrokinetic_priv.h>
#include <gkyl_gk_geometry.h>
#include <gkyl_gk_geometry_mapc2p.h>
#include <gkyl_mom_bcorr_lbo_gyrokinetic.h>
#include <gkyl_mom_calc_bcorr.h>
#include <gkyl_mom_calc_bcorr_priv.h>
#include <gkyl_mom_calc_gyrokinetic_2x2v.h>
#include <gkyl_mom_gyrokinetic.h>
#include <gkyl_mom_gyrokinetic_priv.h>
#include <gkyl_position_map.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
#include <gkyl_velocity_map.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#ifdef GKYL_HAVE_CUDA

static uint64_t gk2w3_rng = 0x243f6a8885a308d3ull;

static double
gk2w3_rand(double lo, double hi)
{
  gk2w3_rng ^= gk2w3_rng >> 12;
  gk2w3_rng ^= gk2w3_rng << 25;
  gk2w3_rng ^= gk2w3_rng >> 27;
  uint64_t r = gk2w3_rng * 0x2545f4914f6cdd1dull;
  return lo + (hi - lo) * (double)(r >> 11) * 0x1.0p-53;
}

static struct gkyl_array *
gk2w3_random_array(long ncomp, long size, double lo, double hi)
{
  struct gkyl_array *arr = gkyl_array_new(GKYL_DOUBLE, ncomp, size);
  double *d = arr->data;
  for (long i = 0; i < ncomp * size; ++i) {
    d[i] = gk2w3_rand(lo, hi);
  }
  return arr;
}

static struct gkyl_array *
gk2w3_to_dev(const struct gkyl_array *ho)
{
  struct gkyl_array *dev = gkyl_array_cu_dev_new(GKYL_DOUBLE, ho->ncomp, ho->size);
  gkyl_array_copy(dev, ho);
  return dev;
}

static struct gkyl_array *
gk2w3_to_ho(const struct gkyl_array *arr)
{
  struct gkyl_array *ho = gkyl_array_new(GKYL_DOUBLE, arr->ncomp, arr->size);
  gkyl_array_copy(ho, arr);
  return ho;
}

static bool
gk2w3_is_finite(double x)
{
  uint64_t bits;
  memcpy(&bits, &x, sizeof(bits));
  return ((bits >> 52) & 0x7ff) != 0x7ff;
}

static double
gk2w3_rel_l2(const struct gkyl_array *spec, const struct gkyl_array *ref)
{
  struct gkyl_array *sh = gk2w3_to_ho(spec), *rh = gk2w3_to_ho(ref);
  const double *sd = sh->data, *rd = rh->data;
  double d_scale = 0.0, d_ssq = 0.0, r_scale = 0.0, r_ssq = 0.0;
  bool finite = true;
  for (long i = 0; i < sh->ncomp * sh->size; ++i) {
    double diff = sd[i] - rd[i];
    finite = finite && gk2w3_is_finite(sd[i]) && gk2w3_is_finite(rd[i]) && gk2w3_is_finite(diff);
    double ad = fabs(diff), ar = fabs(rd[i]);
    if (ad > 0.0) {
      if (d_scale < ad) {
        double t = d_scale / ad;
        d_ssq = 1.0 + d_ssq * t * t;
        d_scale = ad;
      } else {
        double t = ad / d_scale;
        d_ssq += t * t;
      }
    }
    if (ar > 0.0) {
      if (r_scale < ar) {
        double t = r_scale / ar;
        r_ssq = 1.0 + r_ssq * t * t;
        r_scale = ar;
      } else {
        double t = ar / r_scale;
        r_ssq += t * t;
      }
    }
  }
  gkyl_array_release(sh);
  gkyl_array_release(rh);
  if (!finite) {
    return DBL_MAX;
  }
  if (r_scale == 0.0) {
    return d_scale == 0.0 ? 0.0 : DBL_MAX;
  }
  return (d_scale / r_scale) * sqrt(d_ssq / r_ssq);
}

static void
gk2w3_mapc2p(double t, const double *xc, double *GKYL_RESTRICT xp, void *ctx)
{
  xp[0] = xc[0];
  xp[1] = xc[1];
  xp[2] = xc[2];
}

static void
gk2w3_bfield(double t, const double *xc, double *GKYL_RESTRICT fout, void *ctx)
{
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = 1.0 + 0.1 * xc[0] + 0.05 * xc[1];
}

static void
gk2w3_vel_map_quad(double t, const double *vc, double *GKYL_RESTRICT vp, void *ctx)
{
  vp[0] = (vc[0] < 0.0 ? -2.0 : 2.0) * vc[0] * vc[0];
  vp[1] = 1.5 * vc[1] * vc[1];
}

struct gk2w3_ctx {
  struct gkyl_rect_grid conf_grid, phase_grid, vel_grid;
  struct gkyl_range conf_local, conf_local_ext, phase_local, phase_local_ext, vel_local,
    vel_local_ext;
  struct gkyl_basis conf_basis, phase_basis;
  struct gkyl_position_map *pmap;
  struct gk_geometry *gk_geom_ho, *gk_geom;
  struct gkyl_velocity_map *vel_map_ho, *vel_map;
};

static void
gk2w3_ctx_init(struct gk2w3_ctx *ctx, int nx, int ny, int nvpar, int nmu, bool mapped_vel)
{
  int cells[] = {nx, ny, nvpar, nmu};
  int ghost[] = {1, 1, 0, 0};
  int vghost[] = {0, 0};
  double lower[] = {0.5, -0.5, -1.0, 0.0};
  double upper[] = {1.0, 0.5, 1.0, 1.0};

  gkyl_rect_grid_init(&ctx->conf_grid, 2, lower, upper, cells);
  gkyl_create_grid_ranges(&ctx->conf_grid, ghost, &ctx->conf_local_ext, &ctx->conf_local);
  gkyl_rect_grid_init(&ctx->phase_grid, 4, lower, upper, cells);
  gkyl_create_grid_ranges(&ctx->phase_grid, ghost, &ctx->phase_local_ext, &ctx->phase_local);
  gkyl_rect_grid_init(&ctx->vel_grid, 2, &lower[2], &upper[2], &cells[2]);
  gkyl_create_grid_ranges(&ctx->vel_grid, vghost, &ctx->vel_local_ext, &ctx->vel_local);

  gkyl_cart_modal_serendip(&ctx->conf_basis, 2, 1);
  gkyl_cart_modal_gkhybrid(&ctx->phase_basis, 2, 2);

  ctx->pmap = gkyl_position_map_null_new();
  struct gkyl_gk_geometry_inp g_inp = {
    .geometry_id = GKYL_GEOMETRY_MAPC2P,
    .world = {0.0, 0.0, 0.0},
    .mapc2p = gk2w3_mapc2p,
    .bfield_func = gk2w3_bfield,
    .position_map = ctx->pmap,
    .grid = ctx->conf_grid,
    .local = ctx->conf_local,
    .local_ext = ctx->conf_local_ext,
    .global = ctx->conf_local,
    .global_ext = ctx->conf_local_ext,
    .basis = ctx->conf_basis,
  };
  // For cdim < 3 the geometry lives on a 3D grid augmented with a thin direction.
  g_inp.geo_grid = gkyl_gk_geometry_augment_grid(ctx->conf_grid, g_inp);
  gkyl_cart_modal_serendip(&g_inp.geo_basis, 3, 1);
  int geo_ghost[] = {1, 1, 1};
  gkyl_create_grid_ranges(&g_inp.geo_grid, geo_ghost, &g_inp.geo_global_ext, &g_inp.geo_global);
  memcpy(&g_inp.geo_local, &g_inp.geo_global, sizeof(struct gkyl_range));
  memcpy(&g_inp.geo_local_ext, &g_inp.geo_global_ext, sizeof(struct gkyl_range));
  struct gk_geometry *gk_geom_3d = gkyl_gk_geometry_mapc2p_new(&g_inp);
  ctx->gk_geom_ho = gkyl_gk_geometry_deflate(gk_geom_3d, &g_inp);
  gkyl_gk_geometry_release(gk_geom_3d);
  ctx->gk_geom = gkyl_gk_geometry_new(ctx->gk_geom_ho, &g_inp, true);

  struct gkyl_mapc2p_inp v_c2p = {};
  if (mapped_vel) {
    v_c2p.mapping = gk2w3_vel_map_quad;
  }
  ctx->vel_map_ho = gkyl_velocity_map_new(
    v_c2p, ctx->phase_grid, ctx->vel_grid, ctx->phase_local, ctx->phase_local_ext,
    ctx->vel_local, ctx->vel_local_ext, false
  );
  ctx->vel_map = gkyl_velocity_map_new(
    v_c2p, ctx->phase_grid, ctx->vel_grid, ctx->phase_local, ctx->phase_local_ext,
    ctx->vel_local, ctx->vel_local_ext, true
  );
}

static void
gk2w3_ctx_release(struct gk2w3_ctx *ctx)
{
  gkyl_velocity_map_release(ctx->vel_map);
  gkyl_velocity_map_release(ctx->vel_map_ho);
  gkyl_gk_geometry_release(ctx->gk_geom);
  gkyl_gk_geometry_release(ctx->gk_geom_ho);
  gkyl_position_map_release(ctx->pmap);
}

// ---------------------------------------------------------------------------
// LBO 2x2v p1
// ---------------------------------------------------------------------------

static void
gk2w3_run_lbo_dims(int nx, int ny, int nvpar, int nmu, bool mapped_vel)
{
  struct gk2w3_ctx ctx;
  gk2w3_ctx_init(&ctx, nx, ny, nvpar, nmu, mapped_vel);
  const long pvol = ctx.phase_local_ext.volume, cvol = ctx.conf_local_ext.volume;

  struct gkyl_array *fin_ho = gk2w3_random_array(24, pvol, -1.0, 1.0);
  struct gkyl_array *rhs0_ho = gk2w3_random_array(24, pvol, -1.0, 1.0);
  struct gkyl_array *cfl0_ho = gk2w3_random_array(1, pvol, 0.0, 1.0);
  struct gkyl_array *ns_ho[2], *np_ho[2], *m2_ho[2];
  for (int term = 0; term < 2; ++term) {
    ns_ho[term] = gk2w3_random_array(4, cvol, 0.5, 1.5);
    np_ho[term] = gk2w3_random_array(8, cvol, 0.2, 0.5);
    m2_ho[term] = gk2w3_random_array(4, cvol, 0.5, 1.5);
  }

  // Positive activation gate: the 2x2v selector must accept this basis.
  struct dg_updater_lbo_gyrokinetic_3x2v_inp probe_inp;
  struct gkyl_dg_lbo_gyrokinetic_drag_auxfields drag_aux_ho = {
    .nuSum = ns_ho[0], .nuPrimMomsSum = np_ho[0], .m2self = m2_ho[0]
  };
  struct gkyl_dg_lbo_gyrokinetic_diff_auxfields diff_aux_ho = {
    .nuSum = ns_ho[1], .nuPrimMomsSum = np_ho[1], .m2self = m2_ho[1]
  };
  dg_updater_lbo_gyrokinetic_advance_t sel = gkyl_dg_updater_lbo_gyrokinetic_2x2v_select_cu(
    &ctx.conf_basis, &ctx.phase_basis, &ctx.conf_local, &drag_aux_ho, &diff_aux_ho, 0.5,
    ctx.gk_geom_ho, ctx.vel_map_ho, &probe_inp
  );
  TEST_CHECK(sel != NULL);
  TEST_MSG("2x2v LBO fast path not selected");

  struct gkyl_array *fin = gk2w3_to_dev(fin_ho);
  struct gkyl_array *ns[2], *np[2], *m2[2];
  for (int term = 0; term < 2; ++term) {
    ns[term] = gk2w3_to_dev(ns_ho[term]);
    np[term] = gk2w3_to_dev(np_ho[term]);
    m2[term] = gk2w3_to_dev(m2_ho[term]);
  }
  struct gkyl_dg_lbo_gyrokinetic_drag_auxfields drag_aux = {
    .nuSum = ns[0], .nuPrimMomsSum = np[0], .m2self = m2[0]
  };
  struct gkyl_dg_lbo_gyrokinetic_diff_auxfields diff_aux = {
    .nuSum = ns[1], .nuPrimMomsSum = np[1], .m2self = m2[1]
  };

  struct gkyl_dg_updater_collisions *lbo = gkyl_dg_updater_lbo_gyrokinetic_new(
    &ctx.phase_grid, &ctx.conf_basis, &ctx.phase_basis, &ctx.conf_local, &drag_aux, &diff_aux,
    0.5, ctx.gk_geom, ctx.vel_map, true
  );
  struct gkyl_array *rhs_gpu = gk2w3_to_dev(rhs0_ho);
  struct gkyl_array *cfl_gpu = gk2w3_to_dev(cfl0_ho);
  gkyl_dg_updater_lbo_gyrokinetic_advance(lbo, &ctx.phase_local, fin, cfl_gpu, rhs_gpu);
  checkCuda(cudaGetLastError());
  checkCuda(cudaDeviceSynchronize());

  struct gkyl_dg_updater_collisions *lbo_ho = gkyl_dg_updater_lbo_gyrokinetic_new(
    &ctx.phase_grid, &ctx.conf_basis, &ctx.phase_basis, &ctx.conf_local, &drag_aux_ho,
    &diff_aux_ho, 0.5, ctx.gk_geom_ho, ctx.vel_map_ho, false
  );
  struct gkyl_array *rhs_ho = gkyl_array_new(GKYL_DOUBLE, 24, pvol);
  struct gkyl_array *cfl_ho = gkyl_array_new(GKYL_DOUBLE, 1, pvol);
  gkyl_array_copy(rhs_ho, rhs0_ho);
  gkyl_array_copy(cfl_ho, cfl0_ho);
  gkyl_dg_updater_lbo_gyrokinetic_advance(lbo_ho, &ctx.phase_local, fin_ho, cfl_ho, rhs_ho);

  double rel_rhs = gk2w3_rel_l2(rhs_gpu, rhs_ho);
  double rel_cfl = gk2w3_rel_l2(cfl_gpu, cfl_ho);
  TEST_CHECK(rel_rhs < 1e-12);
  TEST_MSG("2x2v LBO rhs rel_l2=%g mapped=%d", rel_rhs, mapped_vel);
  TEST_CHECK(rel_cfl < 1e-12);
  TEST_MSG("2x2v LBO cfl rel_l2=%g mapped=%d", rel_cfl, mapped_vel);

  // Empty update range is a no-op, bit for bit.
  struct gkyl_array *rhs_save = gkyl_array_new(GKYL_DOUBLE, 24, pvol);
  struct gkyl_array *cfl_save = gkyl_array_new(GKYL_DOUBLE, 1, pvol);
  gkyl_array_copy(rhs_save, rhs_gpu);
  gkyl_array_copy(cfl_save, cfl_gpu);
  int elo[GKYL_MAX_DIM], eup[GKYL_MAX_DIM];
  for (int d = 0; d < 4; ++d) {
    elo[d] = ctx.phase_local.lower[d];
    eup[d] = ctx.phase_local.upper[d];
  }
  eup[2] = elo[2] - 1;
  struct gkyl_range empty_rng;
  gkyl_range_init(&empty_rng, 4, elo, eup);
  gkyl_dg_updater_lbo_gyrokinetic_advance(lbo, &empty_rng, fin, cfl_gpu, rhs_gpu);
  checkCuda(cudaGetLastError());
  checkCuda(cudaDeviceSynchronize());
  TEST_CHECK(gk2w3_rel_l2(rhs_gpu, rhs_save) == 0.0);
  TEST_MSG("2x2v LBO empty range changed rhs");
  TEST_CHECK(gk2w3_rel_l2(cfl_gpu, cfl_save) == 0.0);
  TEST_MSG("2x2v LBO empty range changed cflrate");

  gkyl_array_release(cfl_save);
  gkyl_array_release(rhs_save);
  gkyl_array_release(cfl_ho);
  gkyl_array_release(rhs_ho);
  gkyl_dg_updater_lbo_gyrokinetic_release(lbo_ho);
  gkyl_array_release(cfl_gpu);
  gkyl_array_release(rhs_gpu);
  gkyl_dg_updater_lbo_gyrokinetic_release(lbo);
  for (int term = 0; term < 2; ++term) {
    gkyl_array_release(m2[term]);
    gkyl_array_release(np[term]);
    gkyl_array_release(ns[term]);
    gkyl_array_release(m2_ho[term]);
    gkyl_array_release(np_ho[term]);
    gkyl_array_release(ns_ho[term]);
  }
  gkyl_array_release(cfl0_ho);
  gkyl_array_release(rhs0_ho);
  gkyl_array_release(fin_ho);
  gkyl_array_release(fin);
  gk2w3_ctx_release(&ctx);
}

static void
test_lbo_2x2v_identity(void)
{
  gk2w3_rng = 0x1111111111111111ull;
  gk2w3_run_lbo_dims(4, 3, 6, 5, false);
}

static void
test_lbo_2x2v_mapped(void)
{
  gk2w3_rng = 0x2222222222222222ull;
  gk2w3_run_lbo_dims(4, 3, 6, 5, true);
}

static void
test_lbo_2x2v_multitile_identity(void)
{
  // nvpar=37 (> 2*TV_CHUNK=32) and nmu=19 (> 2*TMU=16) exercise chunk preload
  // (r_begin-1), mu-halo staging (need_mu_halo), and partial trailing tiles.
  gk2w3_rng = 0x3333333333333333ull;
  gk2w3_run_lbo_dims(2, 2, 37, 19, false);
}

static void
test_lbo_2x2v_multitile_mapped(void)
{
  gk2w3_rng = 0x4444444444444444ull;
  gk2w3_run_lbo_dims(2, 2, 37, 19, true);
}

// ---------------------------------------------------------------------------
// Moments 2x2v p1
// ---------------------------------------------------------------------------

static void
gk2w3_run_mom(enum gkyl_distribution_moments mom_type, bool is_integrated, const char *label)
{
  struct gk2w3_ctx ctx;
  gk2w3_ctx_init(&ctx, 3, 3, 6, 5, false);
  const long pvol = ctx.phase_local_ext.volume, cvol = ctx.conf_local_ext.volume;

  struct gkyl_array *fin_ho = gk2w3_random_array(24, pvol, -1.0, 1.0);
  struct gkyl_array *phi_ho = gk2w3_random_array(4, cvol, -0.2, 0.2);

  struct gkyl_mom_gyrokinetic *up_gpu = gkyl_mom_gyrokinetic_new(
    0.5, 1.0, &ctx.conf_basis, &ctx.phase_basis, &ctx.phase_grid, ctx.vel_map, ctx.gk_geom,
    mom_type, is_integrated, true
  );
  struct gkyl_mom_gyrokinetic *up_ho = gkyl_mom_gyrokinetic_new(
    0.5, 1.0, &ctx.conf_basis, &ctx.phase_basis, &ctx.phase_grid, ctx.vel_map_ho, ctx.gk_geom_ho,
    mom_type, is_integrated, false
  );
  TEST_CHECK(up_gpu->calc_2x2v != NULL);
  TEST_MSG("%s: 2x2v moment fast path not selected", label);

  const int num_mom = gkyl_mom_gyrokinetic_num_mom(up_ho);
  const long ncomp = is_integrated ? num_mom : (long)num_mom * ctx.conf_basis.num_basis;
  struct gkyl_array *m0_ho = gk2w3_random_array(ncomp, cvol, 0.0, 1.0);
  struct gkyl_array *m_gpu = gk2w3_to_dev(m0_ho);
  struct gkyl_array *m_ho = gkyl_array_new(GKYL_DOUBLE, ncomp, cvol);
  gkyl_array_copy(m_ho, m0_ho);

  struct gkyl_array *phi = gk2w3_to_dev(phi_ho);
  struct gkyl_array *fin = gk2w3_to_dev(fin_ho);
  gkyl_mom_gyrokinetic_advance(up_gpu, &ctx.phase_local, &ctx.conf_local, phi, fin, m_gpu);
  checkCuda(cudaGetLastError());
  checkCuda(cudaDeviceSynchronize());
  gkyl_mom_gyrokinetic_advance(up_ho, &ctx.phase_local, &ctx.conf_local, phi_ho, fin_ho, m_ho);

  double rel = gk2w3_rel_l2(m_gpu, m_ho);
  TEST_CHECK(rel < 1e-12);
  TEST_MSG("%s: moment rel_l2=%g", label, rel);

  gkyl_mom_gyrokinetic_release(up_ho);
  gkyl_mom_gyrokinetic_release(up_gpu);
  gkyl_array_release(fin);
  gkyl_array_release(phi);
  gkyl_array_release(m0_ho);
  gkyl_array_release(m_ho);
  gkyl_array_release(m_gpu);
  gkyl_array_release(phi_ho);
  gkyl_array_release(fin_ho);
  gk2w3_ctx_release(&ctx);
}

static void
test_moments_2x2v(void)
{
  gk2w3_rng = 0x3333333333333333ull;
  gk2w3_run_mom(GKYL_F_MOMENT_M0, false, "M0");
  gk2w3_run_mom(GKYL_F_MOMENT_M1, false, "M1");
  gk2w3_run_mom(GKYL_F_MOMENT_M2, false, "M2");
  gk2w3_run_mom(GKYL_F_MOMENT_M2PAR, false, "M2PAR");
  gk2w3_run_mom(GKYL_F_MOMENT_M2PERP, false, "M2PERP");
  gk2w3_run_mom(GKYL_F_MOMENT_M0M1M2, false, "ThreeMoments");
  gk2w3_run_mom(GKYL_F_MOMENT_M0M1M2M3, false, "FourMoments");
  gk2w3_run_mom(GKYL_F_MOMENT_HAMILTONIAN, false, "HamiltonianMoments");
  gk2w3_run_mom(GKYL_F_MOMENT_M0, true, "M0_int");
  gk2w3_run_mom(GKYL_F_MOMENT_M2, true, "M2_int");
}

// ---------------------------------------------------------------------------
// LBO boundary corrections 2x2v p1
// ---------------------------------------------------------------------------

static void
test_bcorr_2x2v(void)
{
  gk2w3_rng = 0x4444444444444444ull;
  struct gk2w3_ctx ctx;
  gk2w3_ctx_init(&ctx, 3, 3, 6, 5, false);
  const long pvol = ctx.phase_local_ext.volume, cvol = ctx.conf_local_ext.volume;

  struct gkyl_array *fin_ho = gk2w3_random_array(24, pvol, -1.0, 1.0);

  struct gkyl_mom_calc_bcorr *bc_gpu = gkyl_mom_calc_bcorr_lbo_gyrokinetic_new(
    &ctx.phase_grid, &ctx.conf_basis, &ctx.phase_basis, 0.5, ctx.vel_map, true
  );
  struct gkyl_mom_calc_bcorr *bc_ho = gkyl_mom_calc_bcorr_lbo_gyrokinetic_new(
    &ctx.phase_grid, &ctx.conf_basis, &ctx.phase_basis, 0.5, ctx.vel_map_ho, false
  );
  // Positive activation gate: the 2x2v specialized edge launch is installed.
  TEST_CHECK(bc_gpu->edge_advance_cu != NULL);
  TEST_MSG("2x2v LBO bcorr fast path not selected");

  const long ncomp = 2L * ctx.conf_basis.num_basis;
  struct gkyl_array *m0_ho = gk2w3_random_array(ncomp, cvol, 0.0, 1.0);
  struct gkyl_array *m_gpu = gk2w3_to_dev(m0_ho);
  struct gkyl_array *m_ho = gkyl_array_new(GKYL_DOUBLE, ncomp, cvol);
  gkyl_array_copy(m_ho, m0_ho);

  struct gkyl_array *fin = gk2w3_to_dev(fin_ho);
  gkyl_mom_calc_bcorr_advance(bc_gpu, &ctx.phase_local, &ctx.conf_local, fin, m_gpu);
  checkCuda(cudaGetLastError());
  checkCuda(cudaDeviceSynchronize());
  gkyl_mom_calc_bcorr_advance(bc_ho, &ctx.phase_local, &ctx.conf_local, fin_ho, m_ho);

  double rel = gk2w3_rel_l2(m_gpu, m_ho);
  TEST_CHECK(rel < 1e-12);
  TEST_MSG("2x2v LBO bcorr rel_l2=%g", rel);

  gkyl_array_release(fin);
  gkyl_array_release(m_ho);
  gkyl_array_release(m_gpu);
  gkyl_array_release(m0_ho);
  gkyl_mom_calc_bcorr_release(bc_ho);
  gkyl_mom_calc_bcorr_release(bc_gpu);
  gkyl_array_release(fin_ho);
  gk2w3_ctx_release(&ctx);
}

#else

static void
test_cpu_stub(void)
{
  TEST_CHECK(true);
}

#endif

TEST_LIST = {
#ifdef GKYL_HAVE_CUDA
  {"lbo_2x2v_identity", test_lbo_2x2v_identity},
  {"lbo_2x2v_mapped", test_lbo_2x2v_mapped},
  {"lbo_2x2v_multitile_identity", test_lbo_2x2v_multitile_identity},
  {"lbo_2x2v_multitile_mapped", test_lbo_2x2v_multitile_mapped},
  {"moments_2x2v", test_moments_2x2v},
  {"bcorr_2x2v", test_bcorr_2x2v},
#else
  {"cpu_stub", test_cpu_stub},
#endif
  {NULL, NULL}
};
