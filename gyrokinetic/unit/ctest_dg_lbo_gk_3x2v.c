// Standalone unit tests for the specialized 3x2v p1 gyrokinetic LBO device kernel
// (dg_updater_lbo_gyrokinetic_3x2v_cu.cu), verifying parity against both the generic device
// hyper-DG passes and the host updater across:
//   - multi-chunk/multi-tile/partial velocity grid shapes (2x2, 5x3, 17x11, 19x25),
//   - identity (<MAP=0>) and steep non-uniform (<MAP=1>) velocity maps,
//   - non-axisymmetric bmag_inv arrays (verifying exact [0, 1, 3, 5] mode masking),
//   - independent drag/diff admission matrix, -0.0 cflrate normalization, NaN/0 guard,
//     and exact drag_surfvpar alpha == 0.0 upwind ties,
//   - degenerate 1-cell velocity dimensions (nvpar == 1, nmu == 1) hyper-DG fallback,
//   - empty update range (volume == 0, zero launches, outputs unchanged bit for bit).

#include <acutest.h>

#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_lbo_gyrokinetic_diff.h>
#include <gkyl_dg_lbo_gyrokinetic_drag.h>
#include <gkyl_dg_updater_lbo_gyrokinetic.h>
#include <gkyl_dg_updater_lbo_gyrokinetic_priv.h>
#include <gkyl_gk_geometry.h>
#include <gkyl_gk_geometry_mapc2p.h>
#include <gkyl_hyper_dg.h>
#include <gkyl_position_map.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_velocity_map.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#ifdef GKYL_HAVE_CUDA

static uint64_t lbo3x2v_rng = 0x243f6a8885a308d3ull;

static double
lbo3x2v_rand(double lo, double hi)
{
  lbo3x2v_rng ^= lbo3x2v_rng >> 12;
  lbo3x2v_rng ^= lbo3x2v_rng << 25;
  lbo3x2v_rng ^= lbo3x2v_rng >> 27;
  uint64_t r = lbo3x2v_rng * 0x2545f4914f6cdd1dull;
  return lo + (hi - lo) * (double)(r >> 11) * 0x1.0p-53;
}

static struct gkyl_array *
lbo3x2v_random_array(long ncomp, long size, double lo, double hi)
{
  struct gkyl_array *arr = gkyl_array_new(GKYL_DOUBLE, ncomp, size);
  double *d = arr->data;
  for (long i = 0; i < ncomp * size; ++i) {
    d[i] = lbo3x2v_rand(lo, hi);
  }
  return arr;
}

static struct gkyl_array *
lbo3x2v_to_dev(const struct gkyl_array *ho)
{
  struct gkyl_array *dev = gkyl_array_cu_dev_new(GKYL_DOUBLE, ho->ncomp, ho->size);
  gkyl_array_copy(dev, ho);
  return dev;
}

static struct gkyl_array *
lbo3x2v_to_ho(const struct gkyl_array *arr)
{
  struct gkyl_array *ho = gkyl_array_new(GKYL_DOUBLE, arr->ncomp, arr->size);
  gkyl_array_copy(ho, arr);
  return ho;
}

static bool
lbo3x2v_is_finite(double x)
{
  uint64_t bits;
  memcpy(&bits, &x, sizeof(bits));
  return ((bits >> 52) & 0x7ff) != 0x7ff;
}

static long
lbo3x2v_bit_diffs(const struct gkyl_array *a, const struct gkyl_array *b)
{
  struct gkyl_array *ah = lbo3x2v_to_ho(a), *bh = lbo3x2v_to_ho(b);
  const double *ad = ah->data, *bd = bh->data;
  long ndiff = 0;
  for (long i = 0; i < ah->ncomp * ah->size; ++i) {
    ndiff += memcmp(&ad[i], &bd[i], sizeof(double)) != 0;
  }
  gkyl_array_release(ah);
  gkyl_array_release(bh);
  return ndiff;
}

static double
lbo3x2v_rel_l2(const struct gkyl_array *spec, const struct gkyl_array *ref, long *zero_mismatch_out)
{
  struct gkyl_array *sh = lbo3x2v_to_ho(spec), *rh = lbo3x2v_to_ho(ref);
  const double *sd = sh->data, *rd = rh->data;
  double d_scale = 0.0, d_ssq = 0.0, r_scale = 0.0, r_ssq = 0.0;
  bool finite = true;
  long zm = 0;
  for (long i = 0; i < sh->ncomp * sh->size; ++i) {
    double diff = sd[i] - rd[i];
    finite = finite && lbo3x2v_is_finite(sd[i]) && lbo3x2v_is_finite(rd[i]) &&
             lbo3x2v_is_finite(diff);
    zm += (sd[i] == 0.0) != (rd[i] == 0.0);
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
  if (zero_mismatch_out) {
    *zero_mismatch_out = zm;
  }
  if (!finite) {
    return DBL_MAX;
  }
  if (r_scale == 0.0) {
    return d_scale == 0.0 ? 0.0 : DBL_MAX;
  }
  return (d_scale / r_scale) * sqrt(d_ssq / r_ssq);
}

static void
lbo3x2v_mapc2p(double t, const double *xc, double *GKYL_RESTRICT xp, void *ctx)
{
  xp[0] = xc[0] * cos(0.5 * xc[2]);
  xp[1] = xc[0] * sin(0.5 * xc[2]);
  xp[2] = 0.2 * xc[0] - xc[1] + 0.1 * xc[2];
}

static void
lbo3x2v_bfield(double t, const double *xc, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xc[0], phi = 0.5 * xc[2];
  double e3[3] = {-0.5 * x * sin(phi), 0.5 * x * cos(phi), 0.1};
  double norm = sqrt(e3[0] * e3[0] + e3[1] * e3[1] + e3[2] * e3[2]);
  for (int i = 0; i < 3; ++i) {
    fout[i] = (1.0 + 0.15 * x) * e3[i] / norm;
  }
}

// Steep non-uniform velocity mapping (cubic in vpar, quadratic in mu) creating strong
// cell-width ratios across adjacent velocity cells (stresses <MAP=1> recovery weights).
static void
lbo3x2v_vel_map_steep(double t, const double *vc, double *GKYL_RESTRICT vp, void *ctx)
{
  double s = vc[0];
  vp[0] = 0.25 * s + 1.75 * s * s * s;
  vp[1] = 0.1 * vc[1] + 1.4 * vc[1] * vc[1];
}

struct lbo3x2v_ctx {
  struct gkyl_rect_grid conf_grid, phase_grid, vel_grid;
  struct gkyl_range conf_local, conf_local_ext, phase_local, phase_local_ext, vel_local,
    vel_local_ext;
  struct gkyl_basis conf_basis, phase_basis;
  struct gkyl_position_map *pmap;
  struct gk_geometry *gk_geom_ho, *gk_geom;
  struct gkyl_velocity_map *vel_map_ho, *vel_map;
};

static void
lbo3x2v_ctx_init(
  struct lbo3x2v_ctx *ctx, int nx, int ny, int nz, int nvpar, int nmu, bool mapped_vel
)
{
  int cells[] = {nx, ny, nz, nvpar, nmu};
  int ghost[] = {1, 1, 1, 0, 0};
  int vghost[] = {0, 0};
  double lower[] = {0.5, -0.5, -1.0, -1.0, 0.0};
  double upper[] = {1.0, 0.5, 1.0, 1.0, 1.0};

  gkyl_rect_grid_init(&ctx->conf_grid, 3, lower, upper, cells);
  gkyl_create_grid_ranges(&ctx->conf_grid, ghost, &ctx->conf_local_ext, &ctx->conf_local);
  gkyl_rect_grid_init(&ctx->phase_grid, 5, lower, upper, cells);
  gkyl_create_grid_ranges(&ctx->phase_grid, ghost, &ctx->phase_local_ext, &ctx->phase_local);
  gkyl_rect_grid_init(&ctx->vel_grid, 2, &lower[3], &upper[3], &cells[3]);
  gkyl_create_grid_ranges(&ctx->vel_grid, vghost, &ctx->vel_local_ext, &ctx->vel_local);

  gkyl_cart_modal_serendip(&ctx->conf_basis, 3, 1);
  gkyl_cart_modal_gkhybrid(&ctx->phase_basis, 3, 2);

  ctx->pmap = gkyl_position_map_null_new();
  struct gkyl_gk_geometry_inp g_inp = {
    .geometry_id = GKYL_GEOMETRY_MAPC2P,
    .world = {0.0, 0.0},
    .mapc2p = lbo3x2v_mapc2p,
    .bfield_func = lbo3x2v_bfield,
    .position_map = ctx->pmap,
    .grid = ctx->conf_grid,
    .local = ctx->conf_local,
    .local_ext = ctx->conf_local_ext,
    .global = ctx->conf_local,
    .global_ext = ctx->conf_local_ext,
    .basis = ctx->conf_basis,
    .geo_grid = ctx->conf_grid,
    .geo_local = ctx->conf_local,
    .geo_local_ext = ctx->conf_local_ext,
    .geo_global = ctx->conf_local,
    .geo_global_ext = ctx->conf_local_ext,
    .geo_basis = ctx->conf_basis,
  };
  ctx->gk_geom_ho = gkyl_gk_geometry_mapc2p_new(&g_inp);
  ctx->gk_geom = gkyl_gk_geometry_new(ctx->gk_geom_ho, &g_inp, true);

  struct gkyl_mapc2p_inp v_c2p = {};
  if (mapped_vel) {
    v_c2p.mapping = lbo3x2v_vel_map_steep;
  }
  ctx->vel_map_ho = gkyl_velocity_map_new(
    v_c2p, ctx->phase_grid, ctx->vel_grid, ctx->phase_local, ctx->phase_local_ext, ctx->vel_local,
    ctx->vel_local_ext, false
  );
  ctx->vel_map = gkyl_velocity_map_new(
    v_c2p, ctx->phase_grid, ctx->vel_grid, ctx->phase_local, ctx->phase_local_ext, ctx->vel_local,
    ctx->vel_local_ext, true
  );
}

static void
lbo3x2v_ctx_release(struct lbo3x2v_ctx *ctx)
{
  gkyl_velocity_map_release(ctx->vel_map);
  gkyl_velocity_map_release(ctx->vel_map_ho);
  gkyl_gk_geometry_release(ctx->gk_geom);
  gkyl_gk_geometry_release(ctx->gk_geom_ho);
  gkyl_position_map_release(ctx->pmap);
}

static void
run_lbo_parity_case(
  const char *label, int nx, int ny, int nz, int nvpar, int nmu, bool mapped_vel,
  bool nonaxi_bmag_inv, bool edge_admit_and_ties
)
{
  lbo3x2v_rng = 0x243f6a8885a308d3ull ^ ((uint64_t)nvpar << 16) ^ ((uint64_t)nmu << 8) ^
                (uint64_t)mapped_vel;
  struct lbo3x2v_ctx ctx;
  lbo3x2v_ctx_init(&ctx, nx, ny, nz, nvpar, nmu, mapped_vel);

  if (nonaxi_bmag_inv) {
    // Inject O(10) noise into non-axisymmetric modes [2, 4, 6, 7] of bmag_inv on host & device.
    for (long c = 0; c < ctx.conf_local_ext.volume; ++c) {
      double *b = gkyl_array_fetch(ctx.gk_geom_ho->geo_corn.bmag_inv, c);
      b[2] = lbo3x2v_rand(-10.0, 10.0);
      b[4] = lbo3x2v_rand(-10.0, 10.0);
      b[6] = lbo3x2v_rand(-10.0, 10.0);
      b[7] = lbo3x2v_rand(-10.0, 10.0);
    }
    gkyl_array_copy(ctx.gk_geom->geo_corn.bmag_inv, ctx.gk_geom_ho->geo_corn.bmag_inv);
  }

  const double mass = 0.75;
  const int nc = ctx.conf_basis.num_basis;
  const long cvol = ctx.conf_local_ext.volume;
  const long pvol = ctx.phase_local_ext.volume;

  struct gkyl_array *nu_sum_ho[2], *nu_prim_ho[2], *m2_ho[2];
  for (int term = 0; term < 2; ++term) {
    nu_sum_ho[term] = lbo3x2v_random_array(nc, cvol, -0.1, 0.1);
    nu_prim_ho[term] = lbo3x2v_random_array(2 * nc, cvol, -0.1, 0.1);
    m2_ho[term] = lbo3x2v_random_array(nc, cvol, -0.1, 0.1);
    for (long c = 0; c < cvol; ++c) {
      double *ns = gkyl_array_fetch(nu_sum_ho[term], c);
      double *np = gkyl_array_fetch(nu_prim_ho[term], c);
      double *m2 = gkyl_array_fetch(m2_ho[term], c);
      ns[0] = lbo3x2v_rand(0.4, 1.6);
      np[0] = lbo3x2v_rand(-0.35, 0.35) * ns[0];
      np[nc] = lbo3x2v_rand(0.15, 0.65) * ns[0];
      m2[0] = lbo3x2v_rand(0.4, 1.6);

      if (edge_admit_and_ties) {
        long mod = c % 8;
        if (mod == 0) {
          // Neither drag nor diff admitted (negative temperature).
          np[nc] = -0.25;
        } else if (mod == 1) {
          // Drag only admitted; diff fails m2self <= 0.
          if (term == 1) {
            m2[0] = 0.0;
          }
        } else if (mod == 2) {
          // Diff only admitted; drag fails |nuU/nu| >= vpar_max.
          if (term == 0) {
            np[0] = 100.0 * ns[0];
          }
        } else if (mod == 3) {
          // Neither admitted: nuSum == 0.0 (div-by-zero -> Inf, fabs(Inf) < vpar_max is false).
          ns[0] = 0.0;
        } else if (mod == 4) {
          // Neither admitted: NaN in nuPrimMomsSum[0] (drag) and nuVtSq (diff).
          if (term == 0) {
            np[0] = NAN;
          } else {
            np[nc] = NAN;
          }
        } else if (mod == 5 && term == 0) {
          // Exact drag_surfvpar alpha == 0.0 upwind tie on interior cell (r_lo + 1, m_lo).
          // Set uniform conf nu and nuU so all 8 GL2 conf nodes hit al == 0.0 exactly.
          for (int k = 1; k < nc; ++k) {
            ns[k] = 0.0;
            np[k] = 0.0;
          }
          int vidx_i[GKYL_MAX_DIM] = {
            ctx.vel_local.lower[0] + (nvpar > 1 ? 1 : 0), ctx.vel_local.lower[1]
          };
          const double *vm =
            gkyl_array_cfetch(ctx.vel_map_ho->vmap, gkyl_range_idx(&ctx.vel_local, vidx_i));
          const double sqrt2 = 1.414213562373095048801688724209698079;
          const double sqrt6 = 2.449489742783178098197284074705891392;
          np[0] = 0.5 * (sqrt2 * vm[0] - sqrt6 * vm[1]) * ns[0];
        }
      } else {
        if ((c + term) % 5 == 0) {
          np[nc] = -0.1;
        }
        if ((c + 2 * term) % 7 == 3) {
          m2[0] = -1.0;
        }
      }
    }
  }

  struct gkyl_array *fin_ho = lbo3x2v_random_array(48, pvol, -1.0, 1.0);
  struct gkyl_array *rhs0_ho = lbo3x2v_random_array(48, pvol, -1.0, 1.0);
  struct gkyl_array *cfl0_ho = lbo3x2v_random_array(1, pvol, 0.0, 1.0);
  if (edge_admit_and_ties) {
    // Seed -0.0 in every cell to verify exact IEEE -0.0 + 0.0 -> +0.0 normalization on unadmitted cells.
    double *cd = cfl0_ho->data;
    for (long i = 0; i < pvol; ++i) {
      if ((i & 1) == 0) {
        cd[i] = -0.0;
      }
    }
  }

  struct gkyl_array *nu_sum[2], *nu_prim[2], *m2[2];
  for (int term = 0; term < 2; ++term) {
    nu_sum[term] = lbo3x2v_to_dev(nu_sum_ho[term]);
    nu_prim[term] = lbo3x2v_to_dev(nu_prim_ho[term]);
    m2[term] = lbo3x2v_to_dev(m2_ho[term]);
  }
  struct gkyl_array *fin = lbo3x2v_to_dev(fin_ho);

  struct gkyl_dg_lbo_gyrokinetic_drag_auxfields drag_aux = {
    .nuSum = nu_sum[0],
    .nuPrimMomsSum = nu_prim[0],
    .m2self = m2[0],
  };
  struct gkyl_dg_lbo_gyrokinetic_diff_auxfields diff_aux = {
    .nuSum = nu_sum[1],
    .nuPrimMomsSum = nu_prim[1],
    .m2self = m2[1],
  };

  struct gkyl_dg_updater_collisions *lbo = gkyl_dg_updater_lbo_gyrokinetic_new(
    &ctx.phase_grid, &ctx.conf_basis, &ctx.phase_basis, &ctx.conf_local, &drag_aux, &diff_aux, mass,
    ctx.gk_geom, ctx.vel_map, true
  );
  struct gkyl_array *rhs_spec = lbo3x2v_to_dev(rhs0_ho);
  struct gkyl_array *cfl_spec = lbo3x2v_to_dev(cfl0_ho);
  gkyl_dg_updater_lbo_gyrokinetic_advance(lbo, &ctx.phase_local, fin, cfl_spec, rhs_spec);
  checkCuda(cudaGetLastError());
  checkCuda(cudaDeviceSynchronize());

  // Reference 1: generic device hyper-DG passes (drag then diff).
  struct gkyl_dg_eqn *drag = gkyl_dg_lbo_gyrokinetic_drag_new(
    &ctx.conf_basis, &ctx.phase_basis, &ctx.conf_local, &ctx.phase_grid, mass, ctx.gk_geom,
    ctx.vel_map, true
  );
  gkyl_lbo_gyrokinetic_drag_set_auxfields(drag, drag_aux);
  struct gkyl_dg_eqn *diff = gkyl_dg_lbo_gyrokinetic_diff_new(
    &ctx.conf_basis, &ctx.phase_basis, &ctx.conf_local, &ctx.phase_grid, mass, ctx.gk_geom,
    ctx.vel_map, true
  );
  gkyl_lbo_gyrokinetic_diff_set_auxfields(diff, diff_aux);
  int up_dirs[GKYL_MAX_DIM] = {3, 4};
  int zf[2 * GKYL_MAX_DIM] = {0};
  zf[3] = zf[4] = zf[8] = zf[9] = 1;
  struct gkyl_hyper_dg *hdg_drag =
    gkyl_hyper_dg_new(&ctx.phase_grid, &ctx.phase_basis, drag, 2, up_dirs, zf, 1, true);
  struct gkyl_hyper_dg *hdg_diff =
    gkyl_hyper_dg_new(&ctx.phase_grid, &ctx.phase_basis, diff, 2, up_dirs, zf, 1, true);
  struct gkyl_array *rhs_gen = lbo3x2v_to_dev(rhs0_ho);
  struct gkyl_array *cfl_gen = lbo3x2v_to_dev(cfl0_ho);
  gkyl_hyper_dg_advance(hdg_drag, &ctx.phase_local, fin, cfl_gen, rhs_gen);
  gkyl_hyper_dg_advance(hdg_diff, &ctx.phase_local, fin, cfl_gen, rhs_gen);
  checkCuda(cudaGetLastError());
  checkCuda(cudaDeviceSynchronize());

  long zm = 0;
  double rel_dev = lbo3x2v_rel_l2(rhs_spec, rhs_gen, &zm);
  long cfl_diffs = lbo3x2v_bit_diffs(cfl_spec, cfl_gen);
  TEST_CHECK(rel_dev < 1e-12);
  TEST_MSG("%s: device rel_l2=%g (>= 1e-12)", label, rel_dev);
  TEST_CHECK(zm == 0);
  TEST_MSG("%s: zero_mismatch=%ld", label, zm);
  TEST_CHECK(cfl_diffs == 0);
  TEST_MSG("%s: cfl_diffs=%ld (expected 0 bit diffs)", label, cfl_diffs);

  // Reference 2: host updater (skip for degenerate 1-cell fallback already identical to device hyper-DG).
  if (nvpar >= 2 && nmu >= 2) {
    struct gkyl_dg_lbo_gyrokinetic_drag_auxfields drag_aux_ho = {
      .nuSum = nu_sum_ho[0],
      .nuPrimMomsSum = nu_prim_ho[0],
      .m2self = m2_ho[0],
    };
    struct gkyl_dg_lbo_gyrokinetic_diff_auxfields diff_aux_ho = {
      .nuSum = nu_sum_ho[1],
      .nuPrimMomsSum = nu_prim_ho[1],
      .m2self = m2_ho[1],
    };
    struct gkyl_dg_updater_collisions *lbo_ho = gkyl_dg_updater_lbo_gyrokinetic_new(
      &ctx.phase_grid, &ctx.conf_basis, &ctx.phase_basis, &ctx.conf_local, &drag_aux_ho,
      &diff_aux_ho, mass, ctx.gk_geom_ho, ctx.vel_map_ho, false
    );
    struct gkyl_array *rhs_ho = gkyl_array_new(GKYL_DOUBLE, 48, pvol);
    struct gkyl_array *cfl_ho = gkyl_array_new(GKYL_DOUBLE, 1, pvol);
    gkyl_array_copy(rhs_ho, rhs0_ho);
    gkyl_array_copy(cfl_ho, cfl0_ho);
    gkyl_dg_updater_lbo_gyrokinetic_advance(lbo_ho, &ctx.phase_local, fin_ho, cfl_ho, rhs_ho);

    double rel_ho = lbo3x2v_rel_l2(rhs_spec, rhs_ho, 0);
    double rel_cfl_ho = lbo3x2v_rel_l2(cfl_spec, cfl_ho, 0);
    TEST_CHECK(rel_ho < 1e-12);
    TEST_MSG("%s: host rel_l2=%g", label, rel_ho);
    TEST_CHECK(rel_cfl_ho < 1e-12);
    TEST_MSG("%s: host cfl rel_l2=%g", label, rel_cfl_ho);

    gkyl_dg_updater_lbo_gyrokinetic_release(lbo_ho);
    gkyl_array_release(cfl_ho);
    gkyl_array_release(rhs_ho);
  }

  gkyl_hyper_dg_release(hdg_diff);
  gkyl_hyper_dg_release(hdg_drag);
  gkyl_dg_eqn_release(diff);
  gkyl_dg_eqn_release(drag);
  gkyl_dg_updater_lbo_gyrokinetic_release(lbo);
  gkyl_array_release(cfl_gen);
  gkyl_array_release(rhs_gen);
  gkyl_array_release(cfl_spec);
  gkyl_array_release(rhs_spec);
  gkyl_array_release(fin);
  for (int term = 0; term < 2; ++term) {
    gkyl_array_release(m2[term]);
    gkyl_array_release(nu_prim[term]);
    gkyl_array_release(nu_sum[term]);
    gkyl_array_release(m2_ho[term]);
    gkyl_array_release(nu_prim_ho[term]);
    gkyl_array_release(nu_sum_ho[term]);
  }
  gkyl_array_release(cfl0_ho);
  gkyl_array_release(rhs0_ho);
  gkyl_array_release(fin_ho);
  lbo3x2v_ctx_release(&ctx);
}

static void
test_lbo_tile_shapes_identity(void)
{
  run_lbo_parity_case("id_2x2", 2, 2, 2, 2, 2, false, false, false);
  run_lbo_parity_case("id_5x3", 2, 3, 2, 5, 3, false, false, false);
  run_lbo_parity_case("id_17x11", 2, 2, 2, 17, 11, false, false, false);
  run_lbo_parity_case("id_19x25", 2, 2, 2, 19, 25, false, false, false);
}

static void
test_lbo_tile_shapes_mapped(void)
{
  run_lbo_parity_case("map_2x2", 2, 2, 2, 2, 2, true, false, false);
  run_lbo_parity_case("map_5x3", 2, 3, 2, 5, 3, true, false, false);
  run_lbo_parity_case("map_17x11", 2, 2, 2, 17, 11, true, false, false);
  run_lbo_parity_case("map_19x25", 2, 2, 2, 19, 25, true, false, false);
}

static void
test_lbo_nonaxisymmetric_bmag_inv(void)
{
  run_lbo_parity_case("nonaxi_id", 2, 3, 2, 6, 4, false, true, false);
  run_lbo_parity_case("nonaxi_map", 2, 3, 2, 6, 4, true, true, false);
}

static void
test_lbo_admission_and_ties(void)
{
  run_lbo_parity_case("admit_ties_id", 3, 3, 2, 6, 4, false, false, true);
  run_lbo_parity_case("admit_ties_map", 3, 3, 2, 6, 4, true, false, true);
}

static void
test_lbo_degenerate_1cell_fallback(void)
{
  // A 1-cell velocity subrange inside a 4x4 velocity grid keeps hyper_dg's boundary_surf(edge=-1)
  // neighbor idxc[dir]+1 strictly in-bounds while triggering our nvpar<2 || nmu<2 fallback.
  for (int m = 0; m < 2; ++m) {
    for (int axis = 0; axis < 2; ++axis) {
      struct lbo3x2v_ctx ctx;
      lbo3x2v_ctx_init(&ctx, 2, 2, 2, 4, 4, m != 0);

      int lower[GKYL_MAX_DIM], upper[GKYL_MAX_DIM];
      for (int d = 0; d < 5; ++d) {
        lower[d] = ctx.phase_local.lower[d];
        upper[d] = ctx.phase_local.upper[d];
      }
      if (axis == 0) {
        upper[3] = lower[3]; // nvpar == 1
      } else {
        upper[4] = lower[4]; // nmu == 1
      }
      struct gkyl_range sub_rng;
      gkyl_sub_range_init(&sub_rng, &ctx.phase_local_ext, lower, upper);

      const long cvol = ctx.conf_local_ext.volume, pvol = ctx.phase_local_ext.volume;
      struct gkyl_array *fin_ho = lbo3x2v_random_array(48, pvol, -1.0, 1.0);
      struct gkyl_array *rhs0_ho = lbo3x2v_random_array(48, pvol, -1.0, 1.0);
      struct gkyl_array *cfl0_ho = lbo3x2v_random_array(1, pvol, 0.0, 1.0);
      struct gkyl_array *ns_ho = lbo3x2v_random_array(8, cvol, 0.5, 1.5);
      struct gkyl_array *np_ho = lbo3x2v_random_array(16, cvol, 0.2, 0.5);
      struct gkyl_array *m2_ho = lbo3x2v_random_array(8, cvol, 0.5, 1.5);

      struct gkyl_array *fin = lbo3x2v_to_dev(fin_ho);
      struct gkyl_array *ns = lbo3x2v_to_dev(ns_ho);
      struct gkyl_array *np = lbo3x2v_to_dev(np_ho);
      struct gkyl_array *m2 = lbo3x2v_to_dev(m2_ho);
      struct gkyl_array *rhs_spec = lbo3x2v_to_dev(rhs0_ho);
      struct gkyl_array *cfl_spec = lbo3x2v_to_dev(cfl0_ho);
      struct gkyl_array *rhs_gen = lbo3x2v_to_dev(rhs0_ho);
      struct gkyl_array *cfl_gen = lbo3x2v_to_dev(cfl0_ho);

      struct gkyl_dg_lbo_gyrokinetic_drag_auxfields drag_aux = {ns, np, m2};
      struct gkyl_dg_lbo_gyrokinetic_diff_auxfields diff_aux = {ns, np, m2};
      struct gkyl_dg_updater_collisions *lbo = gkyl_dg_updater_lbo_gyrokinetic_new(
        &ctx.phase_grid, &ctx.conf_basis, &ctx.phase_basis, &ctx.conf_local, &drag_aux, &diff_aux,
        0.5, ctx.gk_geom, ctx.vel_map, true
      );
      gkyl_dg_updater_lbo_gyrokinetic_advance(lbo, &sub_rng, fin, cfl_spec, rhs_spec);

      struct gkyl_dg_eqn *drag = gkyl_dg_lbo_gyrokinetic_drag_new(
        &ctx.conf_basis, &ctx.phase_basis, &ctx.conf_local, &ctx.phase_grid, 0.5, ctx.gk_geom,
        ctx.vel_map, true
      );
      gkyl_lbo_gyrokinetic_drag_set_auxfields(drag, drag_aux);
      struct gkyl_dg_eqn *diff = gkyl_dg_lbo_gyrokinetic_diff_new(
        &ctx.conf_basis, &ctx.phase_basis, &ctx.conf_local, &ctx.phase_grid, 0.5, ctx.gk_geom,
        ctx.vel_map, true
      );
      gkyl_lbo_gyrokinetic_diff_set_auxfields(diff, diff_aux);
      int up_dirs[GKYL_MAX_DIM] = {3, 4};
      int zf[2 * GKYL_MAX_DIM] = {0};
      zf[3] = zf[4] = zf[8] = zf[9] = 1;
      struct gkyl_hyper_dg *hdg_drag =
        gkyl_hyper_dg_new(&ctx.phase_grid, &ctx.phase_basis, drag, 2, up_dirs, zf, 1, true);
      struct gkyl_hyper_dg *hdg_diff =
        gkyl_hyper_dg_new(&ctx.phase_grid, &ctx.phase_basis, diff, 2, up_dirs, zf, 1, true);
      gkyl_hyper_dg_advance(hdg_drag, &sub_rng, fin, cfl_gen, rhs_gen);
      gkyl_hyper_dg_advance(hdg_diff, &sub_rng, fin, cfl_gen, rhs_gen);
      checkCuda(cudaGetLastError());
      checkCuda(cudaDeviceSynchronize());

      TEST_CHECK(lbo3x2v_bit_diffs(rhs_spec, rhs_gen) == 0);
      TEST_CHECK(lbo3x2v_bit_diffs(cfl_spec, cfl_gen) == 0);

      gkyl_hyper_dg_release(hdg_diff);
      gkyl_hyper_dg_release(hdg_drag);
      gkyl_dg_eqn_release(diff);
      gkyl_dg_eqn_release(drag);
      gkyl_dg_updater_lbo_gyrokinetic_release(lbo);
      gkyl_array_release(cfl_gen);
      gkyl_array_release(rhs_gen);
      gkyl_array_release(cfl_spec);
      gkyl_array_release(rhs_spec);
      gkyl_array_release(m2);
      gkyl_array_release(np);
      gkyl_array_release(ns);
      gkyl_array_release(fin);
      gkyl_array_release(m2_ho);
      gkyl_array_release(np_ho);
      gkyl_array_release(ns_ho);
      gkyl_array_release(cfl0_ho);
      gkyl_array_release(rhs0_ho);
      gkyl_array_release(fin_ho);
      lbo3x2v_ctx_release(&ctx);
    }
  }
}

static void
test_lbo_empty_range(void)
{
  for (int m = 0; m < 2; ++m) {
    struct lbo3x2v_ctx ctx;
    lbo3x2v_ctx_init(&ctx, 2, 2, 2, 4, 4, m != 0);
    int lower[GKYL_MAX_DIM], upper[GKYL_MAX_DIM];
    for (int d = 0; d < 5; ++d) {
      lower[d] = upper[d] = ctx.phase_local.lower[d];
    }
    lower[0] = upper[0] + 1;
    struct gkyl_range empty;
    gkyl_sub_range_init(&empty, &ctx.phase_local_ext, lower, upper);
    TEST_CHECK(empty.volume == 0);

    const long cvol = ctx.conf_local_ext.volume, pvol = ctx.phase_local_ext.volume;
    struct gkyl_array *fin_ho = lbo3x2v_random_array(48, pvol, -1.0, 1.0);
    struct gkyl_array *rhs0_ho = lbo3x2v_random_array(48, pvol, -1.0, 1.0);
    struct gkyl_array *cfl0_ho = lbo3x2v_random_array(1, pvol, 0.0, 1.0);
    struct gkyl_array *ns_ho = lbo3x2v_random_array(8, cvol, 0.5, 1.5);
    struct gkyl_array *np_ho = lbo3x2v_random_array(16, cvol, 0.2, 0.5);
    struct gkyl_array *m2_ho = lbo3x2v_random_array(8, cvol, 0.5, 1.5);

    struct gkyl_array *fin = lbo3x2v_to_dev(fin_ho);
    struct gkyl_array *rhs = lbo3x2v_to_dev(rhs0_ho);
    struct gkyl_array *cfl = lbo3x2v_to_dev(cfl0_ho);
    struct gkyl_array *ns = lbo3x2v_to_dev(ns_ho);
    struct gkyl_array *np = lbo3x2v_to_dev(np_ho);
    struct gkyl_array *m2 = lbo3x2v_to_dev(m2_ho);

    struct gkyl_dg_lbo_gyrokinetic_drag_auxfields drag_aux = {ns, np, m2};
    struct gkyl_dg_lbo_gyrokinetic_diff_auxfields diff_aux = {ns, np, m2};
    struct gkyl_dg_updater_collisions *lbo = gkyl_dg_updater_lbo_gyrokinetic_new(
      &ctx.phase_grid, &ctx.conf_basis, &ctx.phase_basis, &ctx.conf_local, &drag_aux, &diff_aux,
      0.5, ctx.gk_geom, ctx.vel_map, true
    );
    gkyl_dg_updater_lbo_gyrokinetic_advance(lbo, &empty, fin, cfl, rhs);
    TEST_CHECK(cudaGetLastError() == cudaSuccess);
    checkCuda(cudaDeviceSynchronize());
    TEST_CHECK(lbo3x2v_bit_diffs(rhs, rhs0_ho) == 0);
    TEST_CHECK(lbo3x2v_bit_diffs(cfl, cfl0_ho) == 0);

    gkyl_dg_updater_lbo_gyrokinetic_release(lbo);
    gkyl_array_release(m2);
    gkyl_array_release(np);
    gkyl_array_release(ns);
    gkyl_array_release(cfl);
    gkyl_array_release(rhs);
    gkyl_array_release(fin);
    gkyl_array_release(m2_ho);
    gkyl_array_release(np_ho);
    gkyl_array_release(ns_ho);
    gkyl_array_release(cfl0_ho);
    gkyl_array_release(rhs0_ho);
    gkyl_array_release(fin_ho);
    lbo3x2v_ctx_release(&ctx);
  }
}

static void
test_lbo_shifted_subrange(void)
{
  // Simulates an MPI rank with shifted non-1 lower[] bounds in all 5 dimensions.
  for (int m = 0; m < 2; ++m) {
    struct lbo3x2v_ctx ctx;
    lbo3x2v_ctx_init(&ctx, 5, 6, 5, 9, 7, m != 0);

    int clo[GKYL_MAX_DIM] = {2, 3, 2};
    int cup[GKYL_MAX_DIM] = {4, 5, 4};
    struct gkyl_range csub;
    gkyl_sub_range_init(&csub, &ctx.conf_local_ext, clo, cup);

    int plo[GKYL_MAX_DIM] = {2, 3, 2, 3, 2};
    int pup[GKYL_MAX_DIM] = {4, 5, 4, 8, 6};
    struct gkyl_range psub;
    gkyl_sub_range_init(&psub, &ctx.phase_local_ext, plo, pup);

    const long cvol = ctx.conf_local_ext.volume, pvol = ctx.phase_local_ext.volume;
    struct gkyl_array *fin_ho = lbo3x2v_random_array(48, pvol, -1.0, 1.0);
    struct gkyl_array *rhs0_ho = lbo3x2v_random_array(48, pvol, -1.0, 1.0);
    struct gkyl_array *cfl0_ho = lbo3x2v_random_array(1, pvol, 0.0, 1.0);
    struct gkyl_array *ns_ho = lbo3x2v_random_array(8, cvol, -0.1, 0.1);
    struct gkyl_array *np_ho = lbo3x2v_random_array(16, cvol, -0.1, 0.1);
    struct gkyl_array *m2_ho = lbo3x2v_random_array(8, cvol, -0.1, 0.1);
    for (long c = 0; c < cvol; ++c) {
      double *ns = gkyl_array_fetch(ns_ho, c);
      double *np = gkyl_array_fetch(np_ho, c);
      double *m2 = gkyl_array_fetch(m2_ho, c);
      ns[0] = lbo3x2v_rand(0.4, 1.4);
      np[0] = lbo3x2v_rand(-0.3, 0.3) * ns[0];
      np[8] = lbo3x2v_rand(0.15, 0.55) * ns[0];
      m2[0] = lbo3x2v_rand(0.4, 1.4);
    }

    struct gkyl_array *fin = lbo3x2v_to_dev(fin_ho);
    struct gkyl_array *ns = lbo3x2v_to_dev(ns_ho);
    struct gkyl_array *np = lbo3x2v_to_dev(np_ho);
    struct gkyl_array *m2 = lbo3x2v_to_dev(m2_ho);
    struct gkyl_array *rhs_spec = lbo3x2v_to_dev(rhs0_ho);
    struct gkyl_array *cfl_spec = lbo3x2v_to_dev(cfl0_ho);
    struct gkyl_array *rhs_gen = lbo3x2v_to_dev(rhs0_ho);
    struct gkyl_array *cfl_gen = lbo3x2v_to_dev(cfl0_ho);

    struct gkyl_dg_lbo_gyrokinetic_drag_auxfields drag_aux = {ns, np, m2};
    struct gkyl_dg_lbo_gyrokinetic_diff_auxfields diff_aux = {ns, np, m2};
    struct gkyl_dg_updater_collisions *lbo = gkyl_dg_updater_lbo_gyrokinetic_new(
      &ctx.phase_grid, &ctx.conf_basis, &ctx.phase_basis, &csub, &drag_aux, &diff_aux, 0.75,
      ctx.gk_geom, ctx.vel_map, true
    );
    gkyl_dg_updater_lbo_gyrokinetic_advance(lbo, &psub, fin, cfl_spec, rhs_spec);

    struct gkyl_dg_eqn *drag = gkyl_dg_lbo_gyrokinetic_drag_new(
      &ctx.conf_basis, &ctx.phase_basis, &csub, &ctx.phase_grid, 0.75, ctx.gk_geom, ctx.vel_map,
      true
    );
    gkyl_lbo_gyrokinetic_drag_set_auxfields(drag, drag_aux);
    struct gkyl_dg_eqn *diff = gkyl_dg_lbo_gyrokinetic_diff_new(
      &ctx.conf_basis, &ctx.phase_basis, &csub, &ctx.phase_grid, 0.75, ctx.gk_geom, ctx.vel_map,
      true
    );
    gkyl_lbo_gyrokinetic_diff_set_auxfields(diff, diff_aux);
    int up_dirs[GKYL_MAX_DIM] = {3, 4};
    int zf[2 * GKYL_MAX_DIM] = {0};
    zf[3] = zf[4] = zf[8] = zf[9] = 1;
    struct gkyl_hyper_dg *hdg_drag =
      gkyl_hyper_dg_new(&ctx.phase_grid, &ctx.phase_basis, drag, 2, up_dirs, zf, 1, true);
    struct gkyl_hyper_dg *hdg_diff =
      gkyl_hyper_dg_new(&ctx.phase_grid, &ctx.phase_basis, diff, 2, up_dirs, zf, 1, true);
    gkyl_hyper_dg_advance(hdg_drag, &psub, fin, cfl_gen, rhs_gen);
    gkyl_hyper_dg_advance(hdg_diff, &psub, fin, cfl_gen, rhs_gen);
    checkCuda(cudaGetLastError());
    checkCuda(cudaDeviceSynchronize());

    long zm = 0;
    double rel_dev = lbo3x2v_rel_l2(rhs_spec, rhs_gen, &zm);
    long cfl_diffs = lbo3x2v_bit_diffs(cfl_spec, cfl_gen);
    TEST_CHECK(rel_dev < 1e-12);
    TEST_MSG("shifted_subrange map=%d: rel_l2=%g", m, rel_dev);
    TEST_CHECK(zm == 0);
    TEST_CHECK(cfl_diffs == 0);
    TEST_MSG("shifted_subrange map=%d: cfl_diffs=%ld", m, cfl_diffs);

    gkyl_hyper_dg_release(hdg_diff);
    gkyl_hyper_dg_release(hdg_drag);
    gkyl_dg_eqn_release(diff);
    gkyl_dg_eqn_release(drag);
    gkyl_dg_updater_lbo_gyrokinetic_release(lbo);
    gkyl_array_release(cfl_gen);
    gkyl_array_release(rhs_gen);
    gkyl_array_release(cfl_spec);
    gkyl_array_release(rhs_spec);
    gkyl_array_release(m2);
    gkyl_array_release(np);
    gkyl_array_release(ns);
    gkyl_array_release(fin);
    gkyl_array_release(m2_ho);
    gkyl_array_release(np_ho);
    gkyl_array_release(ns_ho);
    gkyl_array_release(cfl0_ho);
    gkyl_array_release(rhs0_ho);
    gkyl_array_release(fin_ho);
    lbo3x2v_ctx_release(&ctx);
  }
}

#endif

TEST_LIST = {
#ifdef GKYL_HAVE_CUDA
  {"lbo_tile_shapes_identity", test_lbo_tile_shapes_identity},
  {"lbo_tile_shapes_mapped", test_lbo_tile_shapes_mapped},
  {"lbo_nonaxisymmetric_bmag_inv", test_lbo_nonaxisymmetric_bmag_inv},
  {"lbo_admission_and_ties", test_lbo_admission_and_ties},
  {"lbo_degenerate_1cell_fallback", test_lbo_degenerate_1cell_fallback},
  {"lbo_empty_range", test_lbo_empty_range},
  {"lbo_shifted_subrange", test_lbo_shifted_subrange},
#endif
  {NULL, NULL}
};
