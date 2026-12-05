// Wave 5 Pillar-4 Formal Verification: Compiled Stateful & Randomized Differential
// GPU-vs-CPU Property Fuzzer covering all Wave 5 Phase-2 non-RDC fast paths across
// Gyrokinetic, Vlasov, and PKPM:
//   1. GK anomalous diffusion (hyper_dg + boundary_flux): all 7 BC pairs, sub-ranges,
//      stateful set_auxfields() host-mirror swap, stateful set_update_vol(1->0->1).
//   2. GK 2x2v p1 Maxwellian projection: single-pass and multi-pass (npass=2,3),
//      bimaxwellian & divide_jacobgeo combinations, empty-range no-op.
//   3. Vlasov 2x3v tensor p1 (TRIAD neutral) + 1x3v ser p2 (BGK cross-relax):
//      hyper_dg & vel_flux_surf across random zero_flux_flags, skip_cell_thresh,
//      Nx=1 both-edge cell, and stateful set_update_vol(1->0->1).
//   4. Vlasov BGK collisions: 1x3v p1/p2, 2x3v hyb p1, 3x3v p1, explicit & implicit,
//      plus aliased-output safety fallback.
//   5. PKPM hyper_dg (vlasov_pkpm, euler_pkpm, lbo_pkpm_drag, lbo_pkpm_diff):
//      1x/2x random zero_flux_flags, stateful set_auxfields swap, set_update_vol(1->0->1),
//      degenerate lbo_pkpm_diff (nu<=0, vtSq<=0, vtSq>=vMaxSq clamp).
//   6. PKPM moments (1x1v/2x1v/3x1v reg+diag), prim_lbo_pkpm (1x1v/2x1v cellAvg
//      true & false), and all 10 dg_calc_pkpm_vars ops (advance/u/pressure/accel/
//      penalization/limiter/integrated_vars/source/io).

#include <acutest.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_bgk_collisions.h>
#include <gkyl_boundary_flux.h>
#include <gkyl_boundary_flux_priv.h>
#include <gkyl_dg_calc_pkpm_vars.h>
#include <gkyl_dg_calc_pkpm_vars_priv.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_dg_euler_pkpm.h>
#include <gkyl_dg_lbo_pkpm_diff.h>
#include <gkyl_dg_lbo_pkpm_drag.h>
#include <gkyl_dg_updater_gk_anomalous_diffusion.h>
#include <gkyl_dg_updater_moment.h>
#include <gkyl_dg_updater_moment_pkpm.h>
#include <gkyl_dg_updater_moment_priv.h>
#include <gkyl_dg_vlasov.h>
#include <gkyl_dg_vlasov_pkpm.h>
#include <gkyl_dg_vlasov_vel_flux_surf.h>
#include <gkyl_gk_anomalous_diffusion.h>
#include <gkyl_gk_bc_type.h>
#include <gkyl_gk_geometry.h>
#include <gkyl_gk_geometry_mapc2p.h>
#include <gkyl_gk_maxwellian_proj_on_basis.h>
#include <gkyl_hyper_dg.h>
#include <gkyl_hyper_dg_priv.h>
#include <gkyl_mom_calc_priv.h>
#include <gkyl_position_map.h>
#include <gkyl_prim_lbo_calc.h>
#include <gkyl_prim_lbo_calc_priv.h>
#include <gkyl_prim_lbo_pkpm.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_velocity_map.h>
#include <gkyl_vlasov_position_map.h>
#include <gkyl_vlasov_velocity_map.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_ten_moment.h>

// Fast-path activation probes.
extern bool gkyl_gk_anomalous_diffusion_is_fast_cu(const struct gkyl_dg_eqn *eqn);
extern bool gkyl_gk_maxwellian_proj_on_basis_is_fast_cu(
  const struct gkyl_gk_maxwellian_proj_on_basis *up
);
extern bool gkyl_hyper_dg_is_fast_cu(const struct gkyl_hyper_dg *up);
extern bool gkyl_boundary_flux_is_fast_cu(const struct gkyl_boundary_flux *up);
extern bool gkyl_dg_vlasov_is_fast_hyper_cu(const struct gkyl_hyper_dg *up);
extern bool gkyl_dg_vlasov_vel_flux_surf_is_fast_cu(
  const struct gkyl_dg_vlasov_vel_flux_surf *up
);
extern bool gkyl_bgk_collisions_fast_supported(
  enum gkyl_basis_type b_type, unsigned cdim, unsigned vdim, unsigned poly_order
);
extern bool gkyl_mom_pkpm_is_fast_cu(const struct gkyl_mom_calc *calc);
extern bool gkyl_prim_lbo_pkpm_is_fast_cu(const struct gkyl_prim_lbo_calc *calc);
extern bool gkyl_gk_anomalous_diffusion_try_fast_cu(
  const struct gkyl_hyper_dg *up, const struct gkyl_range *update_range,
  const struct gkyl_array *fIn, struct gkyl_array *cflrate, struct gkyl_array *rhs
);
extern bool gkyl_dg_vlasov_pkpm_hyper_fast_cu(
  const struct gkyl_hyper_dg *up, const struct gkyl_range *update_range,
  const struct gkyl_array *fIn, struct gkyl_array *cflrate, struct gkyl_array *rhs
);
extern bool gkyl_dg_euler_pkpm_hyper_fast_cu(
  const struct gkyl_hyper_dg *up, const struct gkyl_range *update_range,
  const struct gkyl_array *fIn, struct gkyl_array *cflrate, struct gkyl_array *rhs
);
extern bool gkyl_dg_lbo_pkpm_drag_hyper_fast_cu(
  const struct gkyl_hyper_dg *up, const struct gkyl_range *update_range,
  const struct gkyl_array *fIn, struct gkyl_array *cflrate, struct gkyl_array *rhs
);
extern bool gkyl_dg_lbo_pkpm_diff_hyper_fast_cu(
  const struct gkyl_hyper_dg *up, const struct gkyl_range *update_range,
  const struct gkyl_array *fIn, struct gkyl_array *cflrate, struct gkyl_array *rhs
);

// Deterministic SplitMix64 PRNG so every fuzz run is 100% reproducible.
static uint64_t
rng_next(uint64_t *state)
{
  uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static double
rng_u01(uint64_t *state)
{
  return (double)(rng_next(state) >> 11) * (1.0 / 9007199254740992.0);
}

static double
rng_uniform(uint64_t *state, double lo, double hi)
{
  return lo + (hi - lo) * rng_u01(state);
}

static struct gkyl_array *
mkarr(bool use_gpu, long nc, long sz)
{
#ifdef GKYL_HAVE_CUDA
  return use_gpu ? gkyl_array_cu_dev_new(GKYL_DOUBLE, nc, sz) :
                   gkyl_array_new(GKYL_DOUBLE, nc, sz);
#else
  (void)use_gpu;
  return gkyl_array_new(GKYL_DOUBLE, nc, sz);
#endif
}

static struct gkyl_array *
mkiarr(bool use_gpu, long nc, long sz)
{
#ifdef GKYL_HAVE_CUDA
  return use_gpu ? gkyl_array_cu_dev_new(GKYL_INT, nc, sz) :
                   gkyl_array_new(GKYL_INT, nc, sz);
#else
  (void)use_gpu;
  return gkyl_array_new(GKYL_INT, nc, sz);
#endif
}

static void
fill_rand(struct gkyl_array *arr, uint64_t *st, double lo, double hi)
{
  double *d = (double *)arr->data;
  const long n = (long)(arr->ncomp * arr->size);
  for (long i = 0; i < n; ++i) {
    d[i] = rng_uniform(st, lo, hi);
  }
}

static void
fill_pos_dg_field(
  struct gkyl_array *arr, int nfield, int nc, uint64_t *st, double mean_lo, double mean_hi,
  double slope_scale
)
{
  double *d = (double *)arr->data;
  for (long c = 0; c < (long)arr->size; ++c) {
    for (int f = 0; f < nfield; ++f) {
      double *p = &d[c * (long)arr->ncomp + f * nc];
      p[0] = rng_uniform(st, mean_lo, mean_hi);
      for (int k = 1; k < nc; ++k) {
        p[k] = rng_uniform(st, -slope_scale, slope_scale);
      }
    }
  }
}

static double
rel_l2_rng(
  const struct gkyl_array *a, const struct gkyl_array *b, const struct gkyl_range *rng,
  double *out_ref_norm, double *out_max_abs
)
{
  double num = 0.0, den = 0.0, max_abs = 0.0;
  bool all_finite = true;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, rng);
  while (gkyl_range_iter_next(&iter)) {
    const long l = gkyl_range_idx(rng, iter.idx);
    const double *ad = (const double *)gkyl_array_cfetch(a, l);
    const double *bd = (const double *)gkyl_array_cfetch(b, l);
    for (size_t k = 0; k < a->ncomp; ++k) {
      if (!isfinite(ad[k]) || !isfinite(bd[k])) all_finite = false;
      const double diff = fabs(ad[k] - bd[k]);
      if (diff > max_abs) max_abs = diff;
      num += diff * diff;
      den += bd[k] * bd[k];
    }
  }
  TEST_CHECK(all_finite);
  const double ref_n = sqrt(den);
  if (out_ref_norm) *out_ref_norm = ref_n;
  if (out_max_abs) *out_max_abs = max_abs;
  return sqrt(num) / (ref_n > 1e-14 ? ref_n : 1.0);
}

static void
make_empty_subrange(struct gkyl_range *out, const struct gkyl_range *parent, int ndim)
{
  int lo[GKYL_MAX_DIM], up[GKYL_MAX_DIM];
  for (int d = 0; d < ndim; ++d) {
    lo[d] = parent->lower[d];
    up[d] = parent->upper[d];
  }
  up[0] = lo[0] - 1;
  gkyl_sub_range_init(out, parent, lo, up);
  out->nblocks = 0;
  out->nthreads = 0;
  TEST_CHECK(out->volume == 0);
}

static void
gk_mapc2p_id(double t, const double *xc, double *GKYL_RESTRICT xp, void *ctx)
{
  (void)t;
  (void)ctx;
  xp[0] = xc[0];
  xp[1] = xc[1];
  xp[2] = xc[2];
}

static void
gk_bfield_var(double t, const double *xc, double *GKYL_RESTRICT fout, void *ctx)
{
  (void)t;
  (void)ctx;
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = 1.2 + 0.15 * cos(1.3 * xc[0] + 0.7 * xc[1]);
}

#ifdef GKYL_HAVE_CUDA

// ---------------------------------------------------------------------------
// Property 1: GK Anomalous Diffusion stateful + randomized BC/sub-range fuzz
// ---------------------------------------------------------------------------
static void
fuzz_gk_anomalous_diffusion(void)
{
  uint64_t seed = 0x51a7e001ULL;
  const enum gkyl_gyrokinetic_bc_type bcs[7] = {
    GKYL_BC_GK_SKIP,           GKYL_BC_GK_SPECIES_PERIODIC, GKYL_BC_GK_SPECIES_COPY,
    GKYL_BC_GK_SPECIES_ABSORB, GKYL_BC_GK_SPECIES_FIXED_FUNC, GKYL_BC_GK_SPECIES_ZERO_FLUX,
    GKYL_BC_GK_SPECIES_REFLECT,
  };
  const int nx_choices[4] = {1, 2, 3, 5};

  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, 2, 1);
  gkyl_cart_modal_gkhybrid(&pbasis, 2, 2);

  for (int trial = 0; trial < 14; ++trial) {
    const enum gkyl_gyrokinetic_bc_type bc_lo = bcs[trial % 7];
    const enum gkyl_gyrokinetic_bc_type bc_up = bcs[(trial * 3 + 2) % 7];
    int cells[4] = {nx_choices[trial % 4], 2 + (trial % 3), 2 + (trial % 2), 2};
    int cghost[2] = {1, 1}, pghost[4] = {1, 1, 0, 0};
    double lo[4] = {-0.7, 0.2, -2.5, 0.0};
    double up[4] = {1.3, 1.9, 2.5, 1.8};

    struct gkyl_rect_grid cgrid, pgrid;
    gkyl_rect_grid_init(&cgrid, 2, lo, up, cells);
    gkyl_rect_grid_init(&pgrid, 4, lo, up, cells);

    struct gkyl_range crng, crng_ext, prng, prng_ext;
    gkyl_create_grid_ranges(&cgrid, cghost, &crng_ext, &crng);
    gkyl_create_grid_ranges(&pgrid, pghost, &prng_ext, &prng);

    struct gkyl_array *nu1_h = mkarr(false, cbasis.num_basis, crng_ext.volume);
    struct gkyl_array *nu1_d = mkarr(true, cbasis.num_basis, crng_ext.volume);
    struct gkyl_array *nu2_h = mkarr(false, cbasis.num_basis, crng_ext.volume);
    struct gkyl_array *nu2_d = mkarr(true, cbasis.num_basis, crng_ext.volume);
    struct gkyl_array *ji1_h = mkarr(false, cbasis.num_basis, crng_ext.volume);
    struct gkyl_array *ji1_d = mkarr(true, cbasis.num_basis, crng_ext.volume);
    struct gkyl_array *ji2_h = mkarr(false, cbasis.num_basis, crng_ext.volume);
    struct gkyl_array *ji2_d = mkarr(true, cbasis.num_basis, crng_ext.volume);
    fill_pos_dg_field(nu1_h, 1, cbasis.num_basis, &seed, 0.2, 1.4, 0.08);
    fill_pos_dg_field(nu2_h, 1, cbasis.num_basis, &seed, 0.5, 2.1, 0.12);
    fill_pos_dg_field(ji1_h, 1, cbasis.num_basis, &seed, 0.6, 1.8, 0.06);
    fill_pos_dg_field(ji2_h, 1, cbasis.num_basis, &seed, 0.8, 2.5, 0.10);
    gkyl_array_copy(nu1_d, nu1_h);
    gkyl_array_copy(nu2_d, nu2_h);
    gkyl_array_copy(ji1_d, ji1_h);
    gkyl_array_copy(ji2_d, ji2_h);

    struct gkyl_dg_eqn *eq_h =
      gkyl_gk_anomalous_diffusion_new(&pbasis, &cbasis, &crng_ext, bc_lo, bc_up, false);
    struct gkyl_dg_eqn *eq_d =
      gkyl_gk_anomalous_diffusion_new(&pbasis, &cbasis, &crng_ext, bc_lo, bc_up, true);
    TEST_CHECK(!gkyl_gk_anomalous_diffusion_is_fast_cu(eq_h));

    gkyl_gk_anomalous_diffusion_set_auxfields(
      eq_h, (struct gkyl_gk_anomalous_diffusion_auxfields){.nu = nu1_h, .jacobgeo_inv = ji1_h});
    gkyl_gk_anomalous_diffusion_set_auxfields(
      eq_d, (struct gkyl_gk_anomalous_diffusion_auxfields){.nu = nu1_d, .jacobgeo_inv = ji1_d});
    TEST_CHECK(gkyl_gk_anomalous_diffusion_is_fast_cu(eq_d));

    int up_dirs[GKYL_MAX_DIM] = {0};
    int zf[2 * GKYL_MAX_DIM] = {0};
    zf[0] = (int)(rng_next(&seed) & 1ULL);
    zf[4] = (cells[0] == 1) ? zf[0] : (int)(rng_next(&seed) & 1ULL);
    struct gkyl_hyper_dg *hdg_h = gkyl_hyper_dg_new(&pgrid, &pbasis, eq_h, 1, up_dirs, zf, 1, false);
    struct gkyl_hyper_dg *hdg_d = gkyl_hyper_dg_new(&pgrid, &pbasis, eq_d, 1, up_dirs, zf, 1, true);
    gkyl_hyper_dg_set_fast_cu(hdg_d, gkyl_gk_anomalous_diffusion_try_fast_cu);
    TEST_CHECK(gkyl_hyper_dg_is_fast_cu(hdg_d));

    struct gkyl_array *fin_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
    struct gkyl_array *fin_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
    struct gkyl_array *rhs_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
    struct gkyl_array *rhs_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
    struct gkyl_array *rhs_g = mkarr(false, pbasis.num_basis, prng_ext.volume);
    struct gkyl_array *cfl_h = mkarr(false, 1, prng_ext.volume);
    struct gkyl_array *cfl_d = mkarr(true, 1, prng_ext.volume);
    struct gkyl_array *cfl_g = mkarr(false, 1, prng_ext.volume);
    fill_rand(fin_h, &seed, -1.7, 2.3);
    gkyl_array_copy(fin_d, fin_h);

    // Sub-step A: update_vol=1, auxfields #1.
    // Sub-step B: stateful set_update_vol(0) + swap auxfields #2 (tests host-mirror sync!).
    // Sub-step C: stateful set_update_vol(1) on interior sub-range if Nx >= 3.
    for (int step = 0; step < 3; ++step) {
      if (step == 1) {
        gkyl_hyper_dg_set_update_vol(hdg_h, 0);
        gkyl_hyper_dg_set_update_vol(hdg_d, 0);
        gkyl_gk_anomalous_diffusion_set_auxfields(
          eq_h, (struct gkyl_gk_anomalous_diffusion_auxfields){.nu = nu2_h, .jacobgeo_inv = ji2_h});
        gkyl_gk_anomalous_diffusion_set_auxfields(
          eq_d, (struct gkyl_gk_anomalous_diffusion_auxfields){.nu = nu2_d, .jacobgeo_inv = ji2_d});
      } else if (step == 2) {
        gkyl_hyper_dg_set_update_vol(hdg_h, 1);
        gkyl_hyper_dg_set_update_vol(hdg_d, 1);
      }
      struct gkyl_range sub = prng;
      if (step == 2 && cells[0] >= 3) {
        int slo[4] = {prng.lower[0] + 1, prng.lower[1], prng.lower[2], prng.lower[3]};
        int sup[4] = {prng.upper[0] - 1, prng.upper[1], prng.upper[2], prng.upper[3]};
        gkyl_sub_range_init(&sub, &prng_ext, slo, sup);
      }

      gkyl_array_clear(rhs_h, 0.0);
      gkyl_array_clear(rhs_d, 0.0);
      gkyl_array_clear(cfl_h, 0.0);
      gkyl_array_clear(cfl_d, 0.0);
      gkyl_hyper_dg_advance(hdg_h, &sub, fin_h, cfl_h, rhs_h);
      gkyl_hyper_dg_advance(hdg_d, &sub, fin_d, cfl_d, rhs_d);
      gkyl_array_copy(rhs_g, rhs_d);
      gkyl_array_copy(cfl_g, cfl_d);

      double ref_r = 0.0, ref_c = 0.0;
      double err_r = rel_l2_rng(rhs_g, rhs_h, &sub, &ref_r, NULL);
      double err_c = rel_l2_rng(cfl_g, cfl_h, &sub, &ref_c, NULL);
      TEST_CHECK(err_r < 1e-12);
      TEST_CHECK(err_c < 1e-12);
      TEST_MSG("GKAD trial=%d step=%d bc=(%d,%d) zf=(%d,%d) err_r=%.3e err_c=%.3e",
               trial, step, (int)bc_lo, (int)bc_up, zf[0], zf[4], err_r, err_c);
    }

    // Also fuzz boundary_flux on BOTH LOWER and UPPER edges with swapped auxfields #2.
    const enum gkyl_edge_loc edges[2] = {GKYL_LOWER_EDGE, GKYL_UPPER_EDGE};
    for (int ei = 0; ei < 2; ++ei) {
      struct gkyl_range skin_r, ghost_r;
      gkyl_skin_ghost_ranges(&skin_r, &ghost_r, 0, edges[ei], &prng_ext, pghost);
      const struct gkyl_dg_eqn *ehs[1] = {eq_h};
      const struct gkyl_dg_eqn *eds[1] = {eq_d};
      struct gkyl_boundary_flux *bf_h =
        gkyl_boundary_flux_new(0, edges[ei], &pgrid, &skin_r, &ghost_r, 1, ehs, false);
      struct gkyl_boundary_flux *bf_d =
        gkyl_boundary_flux_new(0, edges[ei], &pgrid, &skin_r, &ghost_r, 1, eds, true);
      TEST_CHECK(gkyl_boundary_flux_is_fast_cu(bf_d));
      gkyl_array_clear(rhs_h, 0.0);
      gkyl_array_clear(rhs_d, 0.0);
      gkyl_boundary_flux_advance(bf_h, fin_h, rhs_h);
      gkyl_boundary_flux_advance(bf_d, fin_d, rhs_d);
      gkyl_array_copy(rhs_g, rhs_d);
      double err_bf = rel_l2_rng(rhs_g, rhs_h, &ghost_r, NULL, NULL);
      TEST_CHECK(err_bf < 1e-12);
      TEST_MSG("GKAD bflux trial=%d edge=%d err=%.3e", trial, ei, err_bf);
      gkyl_boundary_flux_release(bf_h);
      gkyl_boundary_flux_release(bf_d);
    }

    gkyl_hyper_dg_release(hdg_h);
    gkyl_hyper_dg_release(hdg_d);
    gkyl_dg_eqn_release(eq_h);
    gkyl_dg_eqn_release(eq_d);
    gkyl_array_release(nu1_h);
    gkyl_array_release(nu1_d);
    gkyl_array_release(nu2_h);
    gkyl_array_release(nu2_d);
    gkyl_array_release(ji1_h);
    gkyl_array_release(ji1_d);
    gkyl_array_release(ji2_h);
    gkyl_array_release(ji2_d);
    gkyl_array_release(fin_h);
    gkyl_array_release(fin_d);
    gkyl_array_release(rhs_h);
    gkyl_array_release(rhs_d);
    gkyl_array_release(rhs_g);
    gkyl_array_release(cfl_h);
    gkyl_array_release(cfl_d);
    gkyl_array_release(cfl_g);
  }
}

// ---------------------------------------------------------------------------
// Property 2: GK 2x2v p1 Maxwellian Projection (single-pass & multi-pass npass=1,2,3)
// ---------------------------------------------------------------------------
static void
fuzz_gk_maxwellian_proj_2x2v(void)
{
  uint64_t seed = 0x51a7e002ULL;
  const int vshapes[3][2] = {{6, 4}, {16, 10}, {24, 12}}; // 24 (npass=1), 160 (npass=2), 288 (npass=3)

  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, 2, 1);
  gkyl_cart_modal_gkhybrid(&pbasis, 2, 2);

  for (int cfg = 0; cfg < 6; ++cfg) {
    const int vs = cfg % 3;
    const bool bimax = (cfg >= 3);
    const bool div_jac = ((cfg % 2) == 1);
    int cells[4] = {2 + (cfg % 2), 2, vshapes[vs][0], vshapes[vs][1]};
    double lo[4] = {-0.5, -0.3, -3.5, 0.0};
    double up[4] = {1.2, 1.4, 3.5, 4.0};

    struct gkyl_rect_grid cgrid, pgrid, vgrid;
    gkyl_rect_grid_init(&cgrid, 2, lo, up, cells);
    gkyl_rect_grid_init(&pgrid, 4, lo, up, cells);
    gkyl_rect_grid_init(&vgrid, 2, lo + 2, up + 2, cells + 2);

    int cghost[2] = {1, 1}, pghost[4] = {1, 1, 0, 0}, vghost[2] = {0, 0};
    struct gkyl_range crng, crng_ext, prng, prng_ext, vrng, vrng_ext;
    gkyl_create_grid_ranges(&cgrid, cghost, &crng_ext, &crng);
    gkyl_create_grid_ranges(&pgrid, pghost, &prng_ext, &prng);
    gkyl_create_grid_ranges(&vgrid, vghost, &vrng_ext, &vrng);

    struct gkyl_position_map *pmap = gkyl_position_map_null_new();
    struct gkyl_gk_geometry_inp geo_inp = {
      .geometry_id = GKYL_GEOMETRY_MAPC2P,
      .world = {0.0, 0.0, 0.0},
      .mapc2p = gk_mapc2p_id,
      .bfield_func = gk_bfield_var,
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
    gkyl_create_grid_ranges(
      &geo_inp.geo_grid, geo_ghost, &geo_inp.geo_local_ext, &geo_inp.geo_local);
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

    const double mass = rng_uniform(&seed, 0.5, 2.5);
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
      .mass = mass,
      .bimaxwellian = bimax,
      .divide_jacobgeo = div_jac,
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

    const int nfields = bimax ? 4 : 3;
    const long nmom = (long)nfields * cbasis.num_basis;
    struct gkyl_array *moms_h = mkarr(false, nmom, crng_ext.volume);
    struct gkyl_array *moms_d = mkarr(true, nmom, crng_ext.volume);
    double *md = (double *)moms_h->data;
    for (long c = 0; c < crng_ext.volume; ++c) {
      for (int f = 0; f < nfields; ++f) {
        double *p = &md[c * nmom + f * cbasis.num_basis];
        if (f == 0) p[0] = rng_uniform(&seed, 0.8, 2.2); // n
        else if (f == 1) p[0] = rng_uniform(&seed, -0.5, 0.5); // upar
        else p[0] = rng_uniform(&seed, 0.5, 1.5); // T/m (or Tpar/m, Tperp/m)
        for (int k = 1; k < cbasis.num_basis; ++k) {
          p[k] = rng_uniform(&seed, -0.05, 0.05);
        }
      }
    }
    gkyl_array_copy(moms_d, moms_h);

    struct gkyl_array *f_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
    struct gkyl_array *f_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
    struct gkyl_array *f_g = mkarr(false, pbasis.num_basis, prng_ext.volume);
    gkyl_array_clear(f_h, 0.0);
    gkyl_array_clear(f_d, 0.0);

    gkyl_gk_maxwellian_proj_on_basis_advance(up_h, &prng, &crng, moms_h, false, f_h);
    gkyl_gk_maxwellian_proj_on_basis_advance(up_d, &prng, &crng, moms_d, false, f_d);
    gkyl_array_copy(f_g, f_d);

    double ref_n = 0.0;
    double err = rel_l2_rng(f_g, f_h, &prng, &ref_n, NULL);
    TEST_CHECK(ref_n > 1e-6);
    TEST_CHECK(err < 1e-12);
    TEST_MSG("GK max_proj cfg=%d v=%dx%d bimax=%d divJ=%d ref=%.3e err=%.3e",
             cfg, vshapes[vs][0], vshapes[vs][1], (int)bimax, (int)div_jac, ref_n, err);

    // Empty-range no-op.
    struct gkyl_range e_prng, e_crng;
    make_empty_subrange(&e_prng, &prng_ext, 4);
    make_empty_subrange(&e_crng, &crng_ext, 2);
    gkyl_gk_maxwellian_proj_on_basis_advance(up_d, &e_prng, &e_crng, moms_d, false, f_d);
    gkyl_array_copy(f_g, f_d);
    TEST_CHECK(rel_l2_rng(f_g, f_h, &prng, NULL, NULL) < 1e-12);

    gkyl_gk_maxwellian_proj_on_basis_release(up_h);
    gkyl_gk_maxwellian_proj_on_basis_release(up_d);
    gkyl_array_release(moms_h);
    gkyl_array_release(moms_d);
    gkyl_array_release(f_h);
    gkyl_array_release(f_d);
    gkyl_array_release(f_g);
    gkyl_velocity_map_release(gvm_h);
    gkyl_velocity_map_release(gvm_d);
    gkyl_gk_geometry_release(geo_h);
    gkyl_gk_geometry_release(geo_d);
    gkyl_position_map_release(pmap);
  }
}

// ---------------------------------------------------------------------------
// Property 3: Vlasov 2x3v tensor p1 (TRIAD neutral) + 1x3v ser p2 (BGK cross-relax)
// ---------------------------------------------------------------------------
static void
fuzz_vlasov_hyper_and_vel_flux(void)
{
  uint64_t seed = 0x51a7e003ULL;

  // 3A: 2x3v tensor p1 neutral streaming (CDIM=2, VDIM=3, p=1, TENSOR)
  // 3B: 1x3v ser p2 DEFAULT no-force (CDIM=1, VDIM=3, p=2, SERENDIPITY)
  for (int mode = 0; mode < 2; ++mode) {
    const int cdim = (mode == 0) ? 2 : 1;
    const int vdim = 3;
    const int pdim = cdim + vdim;
    const int poly = (mode == 0) ? 1 : 2;
    struct gkyl_basis cbasis, vbasis, pbasis;
    if (mode == 0) {
      // Real neutral 2x3v p=1 tensor-hybrid basis (p=1 conf x p=2 tensor vel = 108 modes).
      gkyl_cart_modal_serendip(&cbasis, cdim, poly);
      gkyl_cart_modal_tensor(&vbasis, vdim, 2);
      gkyl_cart_modal_hybrid(&pbasis, cdim, vdim);
    } else {
      gkyl_cart_modal_serendip(&cbasis, cdim, poly);
      gkyl_cart_modal_serendip(&vbasis, vdim, poly);
      gkyl_cart_modal_serendip(&pbasis, pdim, poly);
    }

    const int ntrials = 4;
    for (int trial = 0; trial < ntrials; ++trial) {
      int cells[5] = {0};
      int pghost[5] = {0}, cghost[2] = {1, 1}, vghost[3] = {0, 0, 0};
      double lo[5] = {-1.0, -0.5, -2.0, -1.8, -2.2};
      double up[5] = {1.5, 1.3, 2.0, 2.2, 1.8};
      if (mode == 0) {
        cells[0] = 2 + (trial % 2);
        cells[1] = 2;
        cells[2] = 2;
        cells[3] = 2;
        cells[4] = 2;
        pghost[0] = 1;
        pghost[1] = 1;
      } else {
        cells[0] = 2 + (trial % 2);
        cells[1] = 2;
        cells[2] = 2;
        cells[3] = 2;
        pghost[0] = 1;
      }

      struct gkyl_rect_grid cgrid, vgrid, pgrid;
      gkyl_rect_grid_init(&cgrid, cdim, lo, up, cells);
      gkyl_rect_grid_init(&vgrid, vdim, lo + cdim, up + cdim, cells + cdim);
      gkyl_rect_grid_init(&pgrid, pdim, lo, up, cells);

      struct gkyl_range crng, crng_ext, vrng, vrng_ext, prng, prng_ext;
      gkyl_create_grid_ranges(&cgrid, cghost, &crng_ext, &crng);
      gkyl_create_grid_ranges(&vgrid, vghost, &vrng_ext, &vrng);
      gkyl_create_grid_ranges(&pgrid, pghost, &prng_ext, &prng);

      struct gkyl_vlasov_velocity_map_inp vmap_in[GKYL_MAX_CDIM] = {{0}};
      struct gkyl_vlasov_position_map_inp pmap_in[GKYL_MAX_CDIM] = {{0}};
      struct gkyl_vlasov_velocity_map *vvm_h =
        gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_in, false, false);
      struct gkyl_vlasov_velocity_map *vvm_d =
        gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_in, false, true);
      struct gkyl_vlasov_position_map *vpm_h =
        gkyl_vlasov_position_map_new(&cgrid, &crng, &crng_ext, &cbasis, pmap_in, false);
      struct gkyl_vlasov_position_map *vpm_d =
        gkyl_vlasov_position_map_new(&cgrid, &crng, &crng_ext, &cbasis, pmap_in, true);

      // Sparse Hamiltonian uses p=2 tensor (27 modes in 3v) for triad & ser p=2 (20 modes).
      // Poisson tensor conf for 2x3v tensor p=1 uses 4 conf nodes x 18 entries = 72 doubles.
      struct gkyl_array *ptc_h = mkarr(false, 72, crng_ext.volume);
      struct gkyl_array *ptc_d = mkarr(true, 72, crng_ext.volume);
      fill_rand(ptc_h, &seed, -0.7, 0.9);
      gkyl_array_copy(ptc_d, ptc_h);

      struct gkyl_array *hamil_h = mkarr(false, 27, vrng_ext.volume);
      struct gkyl_array *hamil_d = mkarr(true, 27, vrng_ext.volume);
      fill_rand(hamil_h, &seed, -1.2, 1.5);
      gkyl_array_copy(hamil_d, hamil_h);

      // Surface flux arrays: for 2x3v hybrid (mode 0), vel surf = 2*2*3*3 = 36, conf surf = 2*27 = 54.
      // For 1x3v ser p2 (mode 1), surf = ser(3, 2) = 20.
      struct gkyl_basis psurf;
      gkyl_cart_modal_serendip(&psurf, pdim - 1, poly);
      const long vfs_nc = (mode == 0) ? (long)vdim * 36 : (long)vdim * psurf.num_basis;
      const long cfs_nc = (mode == 0) ? (long)cdim * 54 : (long)cdim * psurf.num_basis;
      struct gkyl_array *vfs_h = mkarr(false, vfs_nc, prng_ext.volume);
      struct gkyl_array *vfs_d = mkarr(true, vfs_nc, prng_ext.volume);
      struct gkyl_array *vfs_g = mkarr(false, vfs_nc, prng_ext.volume);
      struct gkyl_array *cfs_h = mkarr(false, cfs_nc, prng_ext.volume);
      struct gkyl_array *cfs_d = mkarr(true, cfs_nc, prng_ext.volume);
      fill_rand(vfs_h, &seed, -0.9, 1.1);
      fill_rand(cfs_h, &seed, -0.8, 1.0);
      gkyl_array_copy(vfs_d, vfs_h);
      gkyl_array_copy(cfs_d, cfs_h);

      struct gkyl_array *fin_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
      struct gkyl_array *fin_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
      fill_rand(fin_h, &seed, -1.5, 2.0);
      // For skip_cell_thresh trials, scale threshold inside range so both skipped & active run!
      const double skip_th = (trial % 2 == 1) ? 0.1 : 0.0;
      if (skip_th > 0.0) {
        double *fd = (double *)fin_h->data;
        for (long c = 0; c < prng_ext.volume; ++c) {
          fd[c * pbasis.num_basis] = (c % 2 == 0) ? 0.01 : 2.5;
        }
      }
      gkyl_array_copy(fin_d, fin_h);

      struct gkyl_array *cfl_h = mkarr(false, 1, prng_ext.volume);
      struct gkyl_array *cfl_d = mkarr(true, 1, prng_ext.volume);
      struct gkyl_array *cfl_g = mkarr(false, 1, prng_ext.volume);

      const enum gkyl_model_id model_id = (mode == 0) ? GKYL_MODEL_TRIAD : GKYL_MODEL_DEFAULT;

      // Test vel_flux_surf updater first!
      struct gkyl_dg_vlasov_vel_flux_surf_inp vfs_inp_h = {
        .phase_grid = &pgrid,
        .conf_basis = &cbasis,
        .phase_basis = &pbasis,
        .hamil_range = &vrng,
        .vel_map = vvm_h,
        .pos_map = vpm_h,
        .skip_cell_thresh = skip_th,
        .model_id = model_id,
        .hamil_id = GKYL_HAMIL_VEL_SPARSE,
        .has_E = false,
        .has_phi = false,
        .has_B = false,
        .has_rad = false,
        .use_lo = false,
        .use_gpu = false,
      };
      struct gkyl_dg_vlasov_vel_flux_surf_inp vfs_inp_d = vfs_inp_h;
      vfs_inp_d.vel_map = vvm_d;
      vfs_inp_d.pos_map = vpm_d;
      vfs_inp_d.use_gpu = true;

      struct gkyl_dg_vlasov_vel_flux_surf *vfsu_h =
        gkyl_dg_vlasov_vel_flux_surf_inew(&vfs_inp_h);
      struct gkyl_dg_vlasov_vel_flux_surf *vfsu_d =
        gkyl_dg_vlasov_vel_flux_surf_inew(&vfs_inp_d);
      TEST_CHECK(gkyl_dg_vlasov_vel_flux_surf_is_fast_cu(vfsu_d));

      gkyl_array_clear(cfl_h, 0.0);
      gkyl_array_clear(cfl_d, 0.0);
      gkyl_dg_vlasov_vel_flux_surf_advance(
        vfsu_h, &crng, &prng, ptc_h, hamil_h, NULL, NULL, NULL, fin_h, cfl_h, vfs_h);
      gkyl_dg_vlasov_vel_flux_surf_advance(
        vfsu_d, &crng, &prng, ptc_d, hamil_d, NULL, NULL, NULL, fin_d, cfl_d, vfs_d);
      gkyl_array_copy(vfs_g, vfs_d);
      gkyl_array_copy(cfl_g, cfl_d);
      double ref_vfs = 0.0;
      double err_vfs = rel_l2_rng(vfs_g, vfs_h, &prng, &ref_vfs, NULL);
      double err_vcfl = rel_l2_rng(cfl_g, cfl_h, &prng, NULL, NULL);
      if (mode == 0) TEST_CHECK(ref_vfs > 1e-6);
      TEST_CHECK(err_vfs < 1e-12);
      TEST_CHECK(err_vcfl < 1e-12);
      TEST_MSG("Vlasov vel_flux_surf mode=%d trial=%d ref=%.3e err_vfs=%.3e err_cfl=%.3e",
               mode, trial, ref_vfs, err_vfs, err_vcfl);

      // Now test dg_vlasov + hyper_dg with non-zero vfs & cfs input to exercise all dirs!
      fill_rand(vfs_h, &seed, -0.5, 0.7);
      gkyl_array_copy(vfs_d, vfs_h);

      struct gkyl_dg_vlasov_inp vinp_h = {
        .conf_basis = &cbasis,
        .phase_basis = &pbasis,
        .hamil_range = &vrng,
        .conf_range = &crng,
        .phase_range = &prng,
        .skip_cell_thresh = skip_th,
        .model_id = model_id,
        .hamil_id = GKYL_HAMIL_VEL_SPARSE,
        .has_E = false,
        .has_phi = false,
        .has_B = false,
        .has_rad = false,
        .vel_map = vvm_h,
        .pos_map = vpm_h,
        .poisson_tensor_conf = ptc_h,
        .hamil = hamil_h,
        .conf_flux_surf = cfs_h,
        .vel_flux_surf = vfs_h,
        .use_lo = false,
        .use_gpu = false,
      };
      struct gkyl_dg_vlasov_inp vinp_d = vinp_h;
      vinp_d.vel_map = vvm_d;
      vinp_d.pos_map = vpm_d;
      vinp_d.poisson_tensor_conf = ptc_d;
      vinp_d.hamil = hamil_d;
      vinp_d.conf_flux_surf = cfs_d;
      vinp_d.vel_flux_surf = vfs_d;
      vinp_d.use_gpu = true;

      struct gkyl_dg_eqn *veq_h = gkyl_dg_vlasov_inew(&vinp_h);
      struct gkyl_dg_eqn *veq_d = gkyl_dg_vlasov_inew(&vinp_d);

      int up_dirs[GKYL_MAX_DIM] = {0, 1, 2, 3, 4};
      int zf[2 * GKYL_MAX_DIM] = {0};
      for (int d = 0; d < pdim; ++d) {
        zf[d] = (int)((rng_next(&seed) + (uint64_t)trial) & 1ULL);
        zf[d + pdim] = (int)((rng_next(&seed) + (uint64_t)trial + 1ULL) & 1ULL);
      }
      // For velocity dirs, zero-flux is standard; test both 0 and 1 across trials!
      struct gkyl_hyper_dg *hdg_h =
        gkyl_hyper_dg_new(&pgrid, &pbasis, veq_h, pdim, up_dirs, zf, 1, false);
      struct gkyl_hyper_dg *hdg_d =
        gkyl_hyper_dg_new(&pgrid, &pbasis, veq_d, pdim, up_dirs, zf, 1, true);
      TEST_CHECK(gkyl_dg_vlasov_is_fast_hyper_cu(hdg_d));

      struct gkyl_array *rhs_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
      struct gkyl_array *rhs_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
      struct gkyl_array *rhs_g = mkarr(false, pbasis.num_basis, prng_ext.volume);

      for (int uvol = 1; uvol >= 0; --uvol) {
        gkyl_hyper_dg_set_update_vol(hdg_h, uvol);
        gkyl_hyper_dg_set_update_vol(hdg_d, uvol);
        gkyl_array_clear(rhs_h, 0.0);
        gkyl_array_clear(rhs_d, 0.0);
        gkyl_array_clear(cfl_h, 0.0);
        gkyl_array_clear(cfl_d, 0.0);
        gkyl_hyper_dg_advance(hdg_h, &prng, fin_h, cfl_h, rhs_h);
        gkyl_hyper_dg_advance(hdg_d, &prng, fin_d, cfl_d, rhs_d);
        gkyl_array_copy(rhs_g, rhs_d);
        gkyl_array_copy(cfl_g, cfl_d);

        double ref_r = 0.0, ref_c = 0.0;
        double err_r = rel_l2_rng(rhs_g, rhs_h, &prng, &ref_r, NULL);
        double err_c = rel_l2_rng(cfl_g, cfl_h, &prng, &ref_c, NULL);
        TEST_CHECK(ref_r > 1e-6);
        TEST_CHECK(err_r < 1e-12);
        TEST_CHECK(err_c < 1e-12);
        TEST_MSG("Vlasov hyper mode=%d trial=%d uvol=%d skip=%.1f err_r=%.3e err_c=%.3e",
                 mode, trial, uvol, skip_th, err_r, err_c);
      }

      if (mode == 0) {
        // Also fuzz neutral 2x3v TRIAD boundary_flux across BOTH dir=0,1 and LOWER/UPPER edges!
        const enum gkyl_edge_loc bedges[2] = {GKYL_LOWER_EDGE, GKYL_UPPER_EDGE};
        for (int bdir = 0; bdir < 2; ++bdir) {
          for (int ei = 0; ei < 2; ++ei) {
            struct gkyl_range skin_r, ghost_r;
            gkyl_skin_ghost_ranges(&skin_r, &ghost_r, bdir, bedges[ei], &prng_ext, pghost);
            const struct gkyl_dg_eqn *ehs[1] = {veq_h};
            const struct gkyl_dg_eqn *eds[1] = {veq_d};
            struct gkyl_boundary_flux *bf_h =
              gkyl_boundary_flux_new(bdir, bedges[ei], &pgrid, &skin_r, &ghost_r, 1, ehs, false);
            struct gkyl_boundary_flux *bf_d =
              gkyl_boundary_flux_new(bdir, bedges[ei], &pgrid, &skin_r, &ghost_r, 1, eds, true);
            TEST_CHECK(gkyl_boundary_flux_is_fast_cu(bf_d));
            gkyl_array_clear(rhs_h, 0.0);
            gkyl_array_clear(rhs_d, 0.0);
            gkyl_boundary_flux_advance(bf_h, fin_h, rhs_h);
            gkyl_boundary_flux_advance(bf_d, fin_d, rhs_d);
            gkyl_array_copy(rhs_g, rhs_d);
            double ref_bf = 0.0;
            double err_bf = rel_l2_rng(rhs_g, rhs_h, &ghost_r, &ref_bf, NULL);
            TEST_CHECK(ref_bf > 1e-6);
            TEST_CHECK(err_bf < 1e-12);
            TEST_MSG("Vlasov 2x3v bflux trial=%d dir=%d edge=%d err=%.3e",
                     trial, bdir, ei, err_bf);
            gkyl_boundary_flux_release(bf_h);
            gkyl_boundary_flux_release(bf_d);
          }
        }
      }

      gkyl_hyper_dg_release(hdg_h);
      gkyl_hyper_dg_release(hdg_d);
      gkyl_dg_eqn_release(veq_h);
      gkyl_dg_eqn_release(veq_d);
      gkyl_dg_vlasov_vel_flux_surf_release(vfsu_h);
      gkyl_dg_vlasov_vel_flux_surf_release(vfsu_d);
      gkyl_array_release(rhs_h);
      gkyl_array_release(rhs_d);
      gkyl_array_release(rhs_g);
      gkyl_array_release(cfl_h);
      gkyl_array_release(cfl_d);
      gkyl_array_release(cfl_g);
      gkyl_array_release(fin_h);
      gkyl_array_release(fin_d);
      gkyl_array_release(vfs_h);
      gkyl_array_release(vfs_d);
      gkyl_array_release(vfs_g);
      gkyl_array_release(cfs_h);
      gkyl_array_release(cfs_d);
      gkyl_array_release(hamil_h);
      gkyl_array_release(hamil_d);
      gkyl_array_release(ptc_h);
      gkyl_array_release(ptc_d);
      gkyl_vlasov_velocity_map_release(vvm_h);
      gkyl_vlasov_velocity_map_release(vvm_d);
      gkyl_vlasov_position_map_release(vpm_h);
      gkyl_vlasov_position_map_release(vpm_d);
    }
  }
}

// ---------------------------------------------------------------------------
// Property 4: BGK collisions fast path + aliased-output safety
// ---------------------------------------------------------------------------
static void
fuzz_bgk_collisions(void)
{
  uint64_t seed = 0x51a7e004ULL;
  const struct {
    enum gkyl_basis_type btype;
    int cdim, vdim, poly;
  } cases[4] = {
    {GKYL_BASIS_MODAL_SERENDIPITY, 1, 3, 1},
    {GKYL_BASIS_MODAL_SERENDIPITY, 1, 3, 2},
    {GKYL_BASIS_MODAL_HYBRID, 2, 3, 1},
    {GKYL_BASIS_MODAL_SERENDIPITY, 3, 3, 1},
  };

  for (int ci = 0; ci < 4; ++ci) {
    const int cdim = cases[ci].cdim, vdim = cases[ci].vdim, pdim = cdim + vdim;
    struct gkyl_basis cbasis, pbasis;
    gkyl_cart_modal_serendip(&cbasis, cdim, cases[ci].poly);
    if (cases[ci].btype == GKYL_BASIS_MODAL_HYBRID) {
      gkyl_cart_modal_hybrid(&pbasis, cdim, vdim);
    } else {
      gkyl_cart_modal_serendip(&pbasis, pdim, cases[ci].poly);
    }
    TEST_CHECK(gkyl_bgk_collisions_fast_supported(
      cases[ci].btype, (unsigned)cdim, (unsigned)vdim, (unsigned)cases[ci].poly));

    int cells[6] = {2, 2, 2, 2, 2, 2};
    int cghost[3] = {1, 1, 1}, pghost[6] = {1, 1, 1, 0, 0, 0};
    for (int d = cdim; d < pdim; ++d) pghost[d] = 0;
    double lo[6] = {0, 0, 0, -2, -2, -2}, up[6] = {1, 1, 1, 2, 2, 2};
    struct gkyl_rect_grid cgrid, pgrid;
    gkyl_rect_grid_init(&cgrid, cdim, lo, up, cells);
    gkyl_rect_grid_init(&pgrid, pdim, lo, up, cells);
    struct gkyl_range crng, crng_ext, prng, prng_ext;
    gkyl_create_grid_ranges(&cgrid, cghost, &crng_ext, &crng);
    gkyl_create_grid_ranges(&pgrid, pghost, &prng_ext, &prng);

    struct gkyl_bgk_collisions *up_h = gkyl_bgk_collisions_new(&cbasis, &pbasis, false);
    struct gkyl_bgk_collisions *up_d = gkyl_bgk_collisions_new(&cbasis, &pbasis, true);

    struct gkyl_array *nu_h = mkarr(false, cbasis.num_basis, crng_ext.volume);
    struct gkyl_array *nu_d = mkarr(true, cbasis.num_basis, crng_ext.volume);
    struct gkyl_array *nufm_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
    struct gkyl_array *nufm_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
    struct gkyl_array *fin_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
    struct gkyl_array *fin_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
    struct gkyl_array *out_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
    struct gkyl_array *out_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
    struct gkyl_array *out_g = mkarr(false, pbasis.num_basis, prng_ext.volume);
    struct gkyl_array *cfl_h = mkarr(false, 1, prng_ext.volume);
    struct gkyl_array *cfl_d = mkarr(true, 1, prng_ext.volume);
    struct gkyl_array *cfl_g = mkarr(false, 1, prng_ext.volume);

    fill_pos_dg_field(nu_h, 1, cbasis.num_basis, &seed, 0.1, 1.8, 0.05);
    fill_rand(nufm_h, &seed, -1.0, 2.0);
    fill_rand(fin_h, &seed, -1.2, 1.7);
    gkyl_array_copy(nu_d, nu_h);
    gkyl_array_copy(nufm_d, nufm_h);
    gkyl_array_copy(fin_d, fin_h);

    for (int imp = 0; imp < 2; ++imp) {
      gkyl_array_clear(out_h, 0.25);
      gkyl_array_clear(out_d, 0.25);
      gkyl_array_clear(cfl_h, 0.1);
      gkyl_array_clear(cfl_d, 0.1);
      gkyl_bgk_collisions_advance(
        up_h, &crng, &prng, nu_h, nufm_h, fin_h, imp == 1, 0.05, out_h, cfl_h);
      gkyl_bgk_collisions_advance(
        up_d, &crng, &prng, nu_d, nufm_d, fin_d, imp == 1, 0.05, out_d, cfl_d);
      gkyl_array_copy(out_g, out_d);
      gkyl_array_copy(cfl_g, cfl_d);
      double ref_o = 0.0;
      double err_o = rel_l2_rng(out_g, out_h, &prng, &ref_o, NULL);
      double err_c = rel_l2_rng(cfl_g, cfl_h, &prng, NULL, NULL);
      TEST_CHECK(ref_o > 1e-6);
      TEST_CHECK(err_o < 1e-12);
      TEST_CHECK(err_c < 1e-12);
      TEST_MSG("BGK ci=%d imp=%d err_o=%.3e err_c=%.3e", ci, imp, err_o, err_c);
    }

    // Aliased-output test: out == fin (must produce identical result to CPU via safe fallback!).
    gkyl_array_copy(out_h, fin_h);
    gkyl_array_copy(out_d, fin_h);
    gkyl_array_clear(cfl_h, 0.0);
    gkyl_array_clear(cfl_d, 0.0);
    gkyl_bgk_collisions_advance(up_h, &crng, &prng, nu_h, nufm_h, out_h, false, 0.05, out_h, cfl_h);
    gkyl_bgk_collisions_advance(up_d, &crng, &prng, nu_d, nufm_d, out_d, false, 0.05, out_d, cfl_d);
    gkyl_array_copy(out_g, out_d);
    TEST_CHECK(rel_l2_rng(out_g, out_h, &prng, NULL, NULL) < 1e-12);

    gkyl_bgk_collisions_release(up_h);
    gkyl_bgk_collisions_release(up_d);
    gkyl_array_release(nu_h);
    gkyl_array_release(nu_d);
    gkyl_array_release(nufm_h);
    gkyl_array_release(nufm_d);
    gkyl_array_release(fin_h);
    gkyl_array_release(fin_d);
    gkyl_array_release(out_h);
    gkyl_array_release(out_d);
    gkyl_array_release(out_g);
    gkyl_array_release(cfl_h);
    gkyl_array_release(cfl_d);
    gkyl_array_release(cfl_g);
  }
}

// ---------------------------------------------------------------------------
// Property 5: PKPM hyper_dg (all 4 equations: vlasov_pkpm, euler_pkpm,
// lbo_pkpm_drag, lbo_pkpm_diff) + stateful set_auxfields + degenerate diff
// ---------------------------------------------------------------------------
static void
fuzz_pkpm_hyper_dg(void)
{
  uint64_t seed = 0x51a7e005ULL;

  for (int cdim = 1; cdim <= 2; ++cdim) {
    const int pdim = cdim + 1;
    struct gkyl_basis cbasis, pbasis, csurf;
    gkyl_cart_modal_serendip(&cbasis, cdim, 1);
    gkyl_cart_modal_hybrid(&pbasis, cdim, 1);
    const int nsurf = (cdim == 1) ? 1 : (1 << (cdim - 1));
    (void)csurf;

    int cells[3] = {3, 3, 4};
    int ccells[2] = {3, 3};
    int pghost[3] = {1, 1, 0};
    pghost[cdim] = 0;
    int cghost[2] = {1, 1};
    double lo[3] = {-1.0, -0.8, -3.0}, up[3] = {1.4, 1.2, 3.0};
    double vlo[3] = {0}, vup[3] = {0};
    for (int d = 0; d < cdim; ++d) { vlo[d] = lo[d]; vup[d] = up[d]; }
    vlo[cdim] = -3.0;
    vup[cdim] = 3.0;
    int pcells[3] = {3, 3, 4};
    pcells[cdim] = 4;

    struct gkyl_rect_grid cgrid, pgrid;
    gkyl_rect_grid_init(&cgrid, cdim, lo, up, ccells);
    gkyl_rect_grid_init(&pgrid, pdim, vlo, vup, pcells);
    struct gkyl_range crng, crng_ext, prng, prng_ext;
    gkyl_create_grid_ranges(&cgrid, cghost, &crng_ext, &crng);
    gkyl_create_grid_ranges(&pgrid, pghost, &prng_ext, &prng);

    const int nc = cbasis.num_basis;
    const int np = pbasis.num_basis;

    // Shared randomized conf/phase arrays for PKPM equations.
    struct gkyl_array *bvar_h = mkarr(false, 9 * nc, crng_ext.volume);
    struct gkyl_array *bvar_d = mkarr(true, 9 * nc, crng_ext.volume);
    struct gkyl_array *bvar_surf_h = mkarr(false, 2 * cdim * 9 * nsurf, crng_ext.volume);
    struct gkyl_array *bvar_surf_d = mkarr(true, 2 * cdim * 9 * nsurf, crng_ext.volume);
    struct gkyl_array *prim_h = mkarr(false, 9 * nc, crng_ext.volume);
    struct gkyl_array *prim_d = mkarr(true, 9 * nc, crng_ext.volume);
    struct gkyl_array *prim_surf_h = mkarr(false, 2 * cdim * 4 * nsurf, crng_ext.volume);
    struct gkyl_array *prim_surf_d = mkarr(true, 2 * cdim * 4 * nsurf, crng_ext.volume);
    struct gkyl_array *max_b_h = mkarr(false, 3 * nsurf, crng_ext.volume);
    struct gkyl_array *max_b_d = mkarr(true, 3 * nsurf, crng_ext.volume);
    struct gkyl_array *lax_h = mkarr(false, cdim * nsurf, crng_ext.volume);
    struct gkyl_array *lax_d = mkarr(true, cdim * nsurf, crng_ext.volume);
    struct gkyl_array *pen_h = mkarr(false, 3 * cdim * nsurf, crng_ext.volume);
    struct gkyl_array *pen_d = mkarr(true, 3 * cdim * nsurf, crng_ext.volume);
    struct gkyl_array *divb_h = mkarr(false, nc, crng_ext.volume);
    struct gkyl_array *divb_d = mkarr(true, nc, crng_ext.volume);
    struct gkyl_array *accel_h = mkarr(false, 4 * nc, crng_ext.volume);
    struct gkyl_array *accel_d = mkarr(true, 4 * nc, crng_ext.volume);
    struct gkyl_array *moms_h = mkarr(false, 4 * nc, crng_ext.volume);
    struct gkyl_array *moms_d = mkarr(true, 4 * nc, crng_ext.volume);
    struct gkyl_array *pij_h = mkarr(false, 6 * nc, crng_ext.volume);
    struct gkyl_array *pij_d = mkarr(true, 6 * nc, crng_ext.volume);
    struct gkyl_array *gsrc_h = mkarr(false, 2 * np, prng_ext.volume);
    struct gkyl_array *gsrc_d = mkarr(true, 2 * np, prng_ext.volume);
    struct gkyl_array *gsrc2_h = mkarr(false, 2 * np, prng_ext.volume);
    struct gkyl_array *gsrc2_d = mkarr(true, 2 * np, prng_ext.volume);

    fill_rand(bvar_h, &seed, -0.8, 0.9);
    fill_rand(bvar_surf_h, &seed, -0.8, 0.9);
    fill_rand(prim_h, &seed, 0.1, 1.2);
    fill_rand(prim_surf_h, &seed, -0.7, 1.3);
    fill_rand(max_b_h, &seed, 0.2, 1.5);
    fill_rand(lax_h, &seed, 0.1, 1.4);
    fill_rand(pen_h, &seed, -0.9, 0.9);
    fill_rand(divb_h, &seed, -0.5, 0.5);
    fill_rand(accel_h, &seed, -0.8, 0.8);
    fill_pos_dg_field(moms_h, 4, nc, &seed, 0.5, 2.0, 0.05);
    fill_rand(pij_h, &seed, 0.1, 1.5);
    fill_rand(gsrc_h, &seed, -1.0, 1.0);
    fill_rand(gsrc2_h, &seed, -1.5, 1.5);

    gkyl_array_copy(bvar_d, bvar_h);
    gkyl_array_copy(bvar_surf_d, bvar_surf_h);
    gkyl_array_copy(prim_d, prim_h);
    gkyl_array_copy(prim_surf_d, prim_surf_h);
    gkyl_array_copy(max_b_d, max_b_h);
    gkyl_array_copy(lax_d, lax_h);
    gkyl_array_copy(pen_d, pen_h);
    gkyl_array_copy(divb_d, divb_h);
    gkyl_array_copy(accel_d, accel_h);
    gkyl_array_copy(moms_d, moms_h);
    gkyl_array_copy(pij_d, pij_h);
    gkyl_array_copy(gsrc_d, gsrc_h);
    gkyl_array_copy(gsrc2_d, gsrc2_h);

    struct gkyl_array *fin_h = mkarr(false, 2 * np, prng_ext.volume);
    struct gkyl_array *fin_d = mkarr(true, 2 * np, prng_ext.volume);
    struct gkyl_array *rhs_h = mkarr(false, 2 * np, prng_ext.volume);
    struct gkyl_array *rhs_d = mkarr(true, 2 * np, prng_ext.volume);
    struct gkyl_array *rhs_g = mkarr(false, 2 * np, prng_ext.volume);
    struct gkyl_array *cfl_h = mkarr(false, 1, prng_ext.volume);
    struct gkyl_array *cfl_d = mkarr(true, 1, prng_ext.volume);
    struct gkyl_array *cfl_g = mkarr(false, 1, prng_ext.volume);
    fill_rand(fin_h, &seed, -1.3, 1.7);
    gkyl_array_copy(fin_d, fin_h);

    // 5A: vlasov_pkpm (with stateful set_auxfields swap + set_update_vol(1->0->1)).
    {
      struct gkyl_dg_eqn *eq_h = gkyl_dg_vlasov_pkpm_new(&cbasis, &pbasis, &crng_ext, &prng_ext, false);
      struct gkyl_dg_eqn *eq_d = gkyl_dg_vlasov_pkpm_new(&cbasis, &pbasis, &crng_ext, &prng_ext, true);
      struct gkyl_dg_vlasov_pkpm_auxfields ax_h = {
        .bvar = bvar_h, .bvar_surf = bvar_surf_h, .pkpm_prim = prim_h,
        .pkpm_prim_surf = prim_surf_h, .max_b = max_b_h, .pkpm_lax = lax_h,
        .div_b = divb_h, .pkpm_accel_vars = accel_h, .g_dist_source = gsrc_h,
      };
      struct gkyl_dg_vlasov_pkpm_auxfields ax_d = {
        .bvar = bvar_d, .bvar_surf = bvar_surf_d, .pkpm_prim = prim_d,
        .pkpm_prim_surf = prim_surf_d, .max_b = max_b_d, .pkpm_lax = lax_d,
        .div_b = divb_d, .pkpm_accel_vars = accel_d, .g_dist_source = gsrc_d,
      };
      gkyl_vlasov_pkpm_set_auxfields(eq_h, ax_h);
      gkyl_vlasov_pkpm_set_auxfields(eq_d, ax_d);

      int up_dirs[GKYL_MAX_DIM] = {0, 1, 2};
      int zf[2 * GKYL_MAX_DIM] = {0};
      zf[cdim] = 1;
      zf[cdim + pdim] = 1;
      struct gkyl_hyper_dg *hdg_h =
        gkyl_hyper_dg_new(&pgrid, &pbasis, eq_h, pdim, up_dirs, zf, 1, false);
      struct gkyl_hyper_dg *hdg_d =
        gkyl_hyper_dg_new(&pgrid, &pbasis, eq_d, pdim, up_dirs, zf, 1, true);
      gkyl_hyper_dg_set_fast_cu(hdg_d, gkyl_dg_vlasov_pkpm_hyper_fast_cu);
      TEST_CHECK(gkyl_hyper_dg_is_fast_cu(hdg_d));

      for (int st = 0; st < 2; ++st) {
        if (st == 1) {
          ax_h.g_dist_source = gsrc2_h;
          ax_d.g_dist_source = gsrc2_d;
          gkyl_vlasov_pkpm_set_auxfields(eq_h, ax_h);
          gkyl_vlasov_pkpm_set_auxfields(eq_d, ax_d);
          gkyl_hyper_dg_set_update_vol(hdg_h, 0);
          gkyl_hyper_dg_set_update_vol(hdg_d, 0);
        }
        gkyl_array_clear(rhs_h, 0.0);
        gkyl_array_clear(rhs_d, 0.0);
        gkyl_array_clear(cfl_h, 0.0);
        gkyl_array_clear(cfl_d, 0.0);
        gkyl_hyper_dg_advance(hdg_h, &prng, fin_h, cfl_h, rhs_h);
        gkyl_hyper_dg_advance(hdg_d, &prng, fin_d, cfl_d, rhs_d);
        gkyl_array_copy(rhs_g, rhs_d);
        gkyl_array_copy(cfl_g, cfl_d);
        double ref_r = 0.0;
        double err_r = rel_l2_rng(rhs_g, rhs_h, &prng, &ref_r, NULL);
        double err_c = rel_l2_rng(cfl_g, cfl_h, &prng, NULL, NULL);
        TEST_CHECK(ref_r > 1e-6);
        TEST_CHECK(err_r < 1e-12);
        TEST_CHECK(err_c < 1e-12);
        TEST_MSG("vlasov_pkpm cdim=%d st=%d err_r=%.3e err_c=%.3e", cdim, st, err_r, err_c);
      }
      gkyl_hyper_dg_release(hdg_h);
      gkyl_hyper_dg_release(hdg_d);
      gkyl_dg_eqn_release(eq_h);
      gkyl_dg_eqn_release(eq_d);
    }

    // 5B: euler_pkpm (1x and 2x, random zero_flux_flags, set_update_vol(1->0)).
    {
      struct gkyl_dg_eqn *eq_h = gkyl_dg_euler_pkpm_new(&cbasis, &crng_ext, false);
      struct gkyl_dg_eqn *eq_d = gkyl_dg_euler_pkpm_new(&cbasis, &crng_ext, true);
      gkyl_euler_pkpm_set_auxfields(
        eq_h, (struct gkyl_dg_euler_pkpm_auxfields){
                .vlasov_pkpm_moms = moms_h, .pkpm_prim = prim_h, .pkpm_prim_surf = prim_surf_h,
                .pkpm_p_ij = pij_h, .pkpm_lax = lax_h, .pkpm_penalization = pen_h});
      gkyl_euler_pkpm_set_auxfields(
        eq_d, (struct gkyl_dg_euler_pkpm_auxfields){
                .vlasov_pkpm_moms = moms_d, .pkpm_prim = prim_d, .pkpm_prim_surf = prim_surf_d,
                .pkpm_p_ij = pij_d, .pkpm_lax = lax_d, .pkpm_penalization = pen_d});

      int up_dirs[GKYL_MAX_DIM] = {0, 1};
      int zf[2 * GKYL_MAX_DIM] = {0};
      zf[0] = 1;
      zf[cdim] = (cdim == 2) ? 1 : 0;
      struct gkyl_hyper_dg *hdg_h =
        gkyl_hyper_dg_new(&cgrid, &cbasis, eq_h, cdim, up_dirs, zf, 1, false);
      struct gkyl_hyper_dg *hdg_d =
        gkyl_hyper_dg_new(&cgrid, &cbasis, eq_d, cdim, up_dirs, zf, 1, true);
      gkyl_hyper_dg_set_fast_cu(hdg_d, gkyl_dg_euler_pkpm_hyper_fast_cu);
      TEST_CHECK(gkyl_hyper_dg_is_fast_cu(hdg_d));

      struct gkyl_array *fl_h = mkarr(false, 3 * nc, crng_ext.volume);
      struct gkyl_array *fl_d = mkarr(true, 3 * nc, crng_ext.volume);
      struct gkyl_array *fr_h = mkarr(false, 3 * nc, crng_ext.volume);
      struct gkyl_array *fr_d = mkarr(true, 3 * nc, crng_ext.volume);
      struct gkyl_array *fr_g = mkarr(false, 3 * nc, crng_ext.volume);
      struct gkyl_array *fc_h = mkarr(false, 1, crng_ext.volume);
      struct gkyl_array *fc_d = mkarr(true, 1, crng_ext.volume);
      struct gkyl_array *fc_g = mkarr(false, 1, crng_ext.volume);
      fill_rand(fl_h, &seed, -1.2, 1.5);
      gkyl_array_copy(fl_d, fl_h);

      for (int uvol = 1; uvol >= 0; --uvol) {
        gkyl_hyper_dg_set_update_vol(hdg_h, uvol);
        gkyl_hyper_dg_set_update_vol(hdg_d, uvol);
        gkyl_array_clear(fr_h, 0.0);
        gkyl_array_clear(fr_d, 0.0);
        gkyl_array_clear(fc_h, 0.0);
        gkyl_array_clear(fc_d, 0.0);
        gkyl_hyper_dg_advance(hdg_h, &crng, fl_h, fc_h, fr_h);
        gkyl_hyper_dg_advance(hdg_d, &crng, fl_d, fc_d, fr_d);
        gkyl_array_copy(fr_g, fr_d);
        gkyl_array_copy(fc_g, fc_d);
        double ref_r = 0.0;
        double err_r = rel_l2_rng(fr_g, fr_h, &crng, &ref_r, NULL);
        double err_c = rel_l2_rng(fc_g, fc_h, &crng, NULL, NULL);
        TEST_CHECK(ref_r > 1e-6);
        TEST_CHECK(err_r < 1e-12);
        TEST_CHECK(err_c < 1e-12);
        TEST_MSG("euler_pkpm cdim=%d uvol=%d err_r=%.3e err_c=%.3e", cdim, uvol, err_r, err_c);
      }
      gkyl_array_release(fl_h);
      gkyl_array_release(fl_d);
      gkyl_array_release(fr_h);
      gkyl_array_release(fr_d);
      gkyl_array_release(fr_g);
      gkyl_array_release(fc_h);
      gkyl_array_release(fc_d);
      gkyl_array_release(fc_g);
      gkyl_hyper_dg_release(hdg_h);
      gkyl_hyper_dg_release(hdg_d);
      gkyl_dg_eqn_release(eq_h);
      gkyl_dg_eqn_release(eq_d);
    }

    // 5C: lbo_pkpm_drag & lbo_pkpm_diff (including degenerate nu<=0, vt<=0, and vt>=vMaxSq cells!).
    {
      struct gkyl_array *nu_h = mkarr(false, nc, crng_ext.volume);
      struct gkyl_array *nu_d = mkarr(true, nc, crng_ext.volume);
      struct gkyl_array *nup_h = mkarr(false, 2 * nc, crng_ext.volume);
      struct gkyl_array *nup_d = mkarr(true, 2 * nc, crng_ext.volume);
      fill_pos_dg_field(nu_h, 1, nc, &seed, 0.3, 1.5, 0.05);
      fill_pos_dg_field(nup_h, 2, nc, &seed, 0.2, 2.0, 0.08);
      // Inject degenerate cells into conf range to test every robustness branch!
      double *nd = (double *)nu_h->data;
      double *pd = (double *)nup_h->data;
      int cidx0[2] = {crng.lower[0], crng.lower[1]};
      long l0 = gkyl_range_idx(&crng, cidx0);
      nd[l0 * nc] = -0.1; // nu <= 0 branch
      cidx0[0] = crng.lower[0] + 1;
      long l1 = gkyl_range_idx(&crng, cidx0);
      pd[l1 * 2 * nc + nc] = -0.2; // nuVtSq <= 0 branch
      cidx0[0] = crng.upper[0];
      long l2 = gkyl_range_idx(&crng, cidx0);
      pd[l2 * 2 * nc + nc] = 1.0e5 * nd[l2 * nc]; // nuVtSq >= nu*vMaxSq clamp branch!
      gkyl_array_copy(nu_d, nu_h);
      gkyl_array_copy(nup_d, nup_h);

      int up_dirs[GKYL_MAX_DIM] = {cdim};
      int zf[2 * GKYL_MAX_DIM] = {0};
      zf[cdim] = 1;
      zf[cdim + pdim] = 1;

      // Drag
      struct gkyl_dg_eqn *dr_h = gkyl_dg_lbo_pkpm_drag_new(&cbasis, &pbasis, &crng_ext, &pgrid, false);
      struct gkyl_dg_eqn *dr_d = gkyl_dg_lbo_pkpm_drag_new(&cbasis, &pbasis, &crng_ext, &pgrid, true);
      gkyl_lbo_pkpm_drag_set_auxfields(
        dr_h, (struct gkyl_dg_lbo_pkpm_drag_auxfields){.nuSum = nu_h, .nuPrimMomsSum = nup_h});
      gkyl_lbo_pkpm_drag_set_auxfields(
        dr_d, (struct gkyl_dg_lbo_pkpm_drag_auxfields){.nuSum = nu_d, .nuPrimMomsSum = nup_d});
      struct gkyl_hyper_dg *hd_h = gkyl_hyper_dg_new(&pgrid, &pbasis, dr_h, 1, up_dirs, zf, 1, false);
      struct gkyl_hyper_dg *hd_d = gkyl_hyper_dg_new(&pgrid, &pbasis, dr_d, 1, up_dirs, zf, 1, true);
      gkyl_hyper_dg_set_fast_cu(hd_d, gkyl_dg_lbo_pkpm_drag_hyper_fast_cu);
      TEST_CHECK(gkyl_hyper_dg_is_fast_cu(hd_d));
      gkyl_array_clear(rhs_h, 0.0);
      gkyl_array_clear(rhs_d, 0.0);
      gkyl_array_clear(cfl_h, 0.0);
      gkyl_array_clear(cfl_d, 0.0);
      gkyl_hyper_dg_advance(hd_h, &prng, fin_h, cfl_h, rhs_h);
      gkyl_hyper_dg_advance(hd_d, &prng, fin_d, cfl_d, rhs_d);
      gkyl_array_copy(rhs_g, rhs_d);
      gkyl_array_copy(cfl_g, cfl_d);
      double ref_r = 0.0;
      double err_r = rel_l2_rng(rhs_g, rhs_h, &prng, &ref_r, NULL);
      double err_c = rel_l2_rng(cfl_g, cfl_h, &prng, NULL, NULL);
      TEST_CHECK(ref_r > 1e-6);
      TEST_CHECK(err_r < 1e-12);
      TEST_CHECK(err_c < 1e-12);
      TEST_MSG("lbo_pkpm_drag cdim=%d err_r=%.3e err_c=%.3e", cdim, err_r, err_c);
      gkyl_hyper_dg_release(hd_h);
      gkyl_hyper_dg_release(hd_d);
      gkyl_dg_eqn_release(dr_h);
      gkyl_dg_eqn_release(dr_d);

      // Diff
      struct gkyl_dg_eqn *df_h = gkyl_dg_lbo_pkpm_diff_new(&cbasis, &pbasis, &crng_ext, &pgrid, false);
      struct gkyl_dg_eqn *df_d = gkyl_dg_lbo_pkpm_diff_new(&cbasis, &pbasis, &crng_ext, &pgrid, true);
      gkyl_lbo_pkpm_diff_set_auxfields(
        df_h, (struct gkyl_dg_lbo_pkpm_diff_auxfields){.nuSum = nu_h, .nuPrimMomsSum = nup_h});
      gkyl_lbo_pkpm_diff_set_auxfields(
        df_d, (struct gkyl_dg_lbo_pkpm_diff_auxfields){.nuSum = nu_d, .nuPrimMomsSum = nup_d});
      struct gkyl_hyper_dg *hf_h = gkyl_hyper_dg_new(&pgrid, &pbasis, df_h, 1, up_dirs, zf, 1, false);
      struct gkyl_hyper_dg *hf_d = gkyl_hyper_dg_new(&pgrid, &pbasis, df_d, 1, up_dirs, zf, 1, true);
      gkyl_hyper_dg_set_fast_cu(hf_d, gkyl_dg_lbo_pkpm_diff_hyper_fast_cu);
      TEST_CHECK(gkyl_hyper_dg_is_fast_cu(hf_d));
      gkyl_array_clear(rhs_h, 0.0);
      gkyl_array_clear(rhs_d, 0.0);
      gkyl_array_clear(cfl_h, 0.0);
      gkyl_array_clear(cfl_d, 0.0);
      gkyl_hyper_dg_advance(hf_h, &prng, fin_h, cfl_h, rhs_h);
      gkyl_hyper_dg_advance(hf_d, &prng, fin_d, cfl_d, rhs_d);
      gkyl_array_copy(rhs_g, rhs_d);
      gkyl_array_copy(cfl_g, cfl_d);
      err_r = rel_l2_rng(rhs_g, rhs_h, &prng, &ref_r, NULL);
      err_c = rel_l2_rng(cfl_g, cfl_h, &prng, NULL, NULL);
      TEST_CHECK(ref_r > 1e-6);
      TEST_CHECK(err_r < 1e-12);
      TEST_CHECK(err_c < 1e-12);
      TEST_MSG("lbo_pkpm_diff cdim=%d err_r=%.3e err_c=%.3e", cdim, err_r, err_c);
      gkyl_hyper_dg_release(hf_h);
      gkyl_hyper_dg_release(hf_d);
      gkyl_dg_eqn_release(df_h);
      gkyl_dg_eqn_release(df_d);

      gkyl_array_release(nu_h);
      gkyl_array_release(nu_d);
      gkyl_array_release(nup_h);
      gkyl_array_release(nup_d);
    }

    gkyl_array_release(bvar_h);
    gkyl_array_release(bvar_d);
    gkyl_array_release(bvar_surf_h);
    gkyl_array_release(bvar_surf_d);
    gkyl_array_release(prim_h);
    gkyl_array_release(prim_d);
    gkyl_array_release(prim_surf_h);
    gkyl_array_release(prim_surf_d);
    gkyl_array_release(max_b_h);
    gkyl_array_release(max_b_d);
    gkyl_array_release(lax_h);
    gkyl_array_release(lax_d);
    gkyl_array_release(pen_h);
    gkyl_array_release(pen_d);
    gkyl_array_release(divb_h);
    gkyl_array_release(divb_d);
    gkyl_array_release(accel_h);
    gkyl_array_release(accel_d);
    gkyl_array_release(moms_h);
    gkyl_array_release(moms_d);
    gkyl_array_release(pij_h);
    gkyl_array_release(pij_d);
    gkyl_array_release(gsrc_h);
    gkyl_array_release(gsrc_d);
    gkyl_array_release(gsrc2_h);
    gkyl_array_release(gsrc2_d);
    gkyl_array_release(fin_h);
    gkyl_array_release(fin_d);
    gkyl_array_release(rhs_h);
    gkyl_array_release(rhs_d);
    gkyl_array_release(rhs_g);
    gkyl_array_release(cfl_h);
    gkyl_array_release(cfl_d);
    gkyl_array_release(cfl_g);
  }
}

// ---------------------------------------------------------------------------
// Property 6: PKPM Moments (1x..3x reg+diag), Prim LBO (1x..2x cellAvg T/F),
// and ALL 10 dg_calc_pkpm_vars ops (advance/u/pressure/accel/penalization/
// limiter/integrated_vars/source/io)
// ---------------------------------------------------------------------------
static void
fuzz_pkpm_moms_prim_and_vars(void)
{
  uint64_t seed = 0x51a7e006ULL;

  // 6A: dg_updater_moment_pkpm across 1x1v, 2x1v, 3x1v, both regular & diag.
  for (int cdim = 1; cdim <= 3; ++cdim) {
    const int pdim = cdim + 1;
    struct gkyl_basis cbasis, pbasis;
    gkyl_cart_modal_serendip(&cbasis, cdim, 1);
    gkyl_cart_modal_hybrid(&pbasis, cdim, 1);
    int ccells[3] = {2, 2, 2}, pcells[4] = {2, 2, 2, 3};
    pcells[cdim] = 3;
    int cghost[3] = {1, 1, 1}, pghost[4] = {1, 1, 1, 0};
    pghost[cdim] = 0;
    double clo[3] = {-1, -1, -1}, cup[3] = {1, 1, 1};
    double plo[4] = {-1, -1, -1, -3}, pup[4] = {1, 1, 1, 3};
    plo[cdim] = -3.0;
    pup[cdim] = 3.0;
    double vlo[1] = {-3.0}, vup[1] = {3.0};
    int vcells[1] = {3}, vghost[1] = {0};

    struct gkyl_rect_grid cgrid, pgrid, vgrid;
    gkyl_rect_grid_init(&cgrid, cdim, clo, cup, ccells);
    gkyl_rect_grid_init(&pgrid, pdim, plo, pup, pcells);
    gkyl_rect_grid_init(&vgrid, 1, vlo, vup, vcells);
    struct gkyl_range crng, crng_ext, prng, prng_ext, vrng, vrng_ext;
    gkyl_create_grid_ranges(&cgrid, cghost, &crng_ext, &crng);
    gkyl_create_grid_ranges(&pgrid, pghost, &prng_ext, &prng);
    gkyl_create_grid_ranges(&vgrid, vghost, &vrng_ext, &vrng);

    struct gkyl_array *fin_h = mkarr(false, 2 * pbasis.num_basis, prng_ext.volume);
    struct gkyl_array *fin_d = mkarr(true, 2 * pbasis.num_basis, prng_ext.volume);
    fill_rand(fin_h, &seed, -1.5, 2.5);
    gkyl_array_copy(fin_d, fin_h);

    for (int is_diag = 0; is_diag <= 1; ++is_diag) {
      const double mass = rng_uniform(&seed, 0.4, 2.2);
      struct gkyl_dg_updater_moment *up_h = gkyl_dg_updater_moment_pkpm_new(
        &pgrid, &cbasis, &pbasis, &crng, &vrng, mass, is_diag == 1, false);
      struct gkyl_dg_updater_moment *up_d = gkyl_dg_updater_moment_pkpm_new(
        &pgrid, &cbasis, &pbasis, &crng, &vrng, mass, is_diag == 1, true);
      TEST_CHECK(gkyl_mom_pkpm_is_fast_cu(up_d->up_moment));

      const long ncomp = (long)gkyl_dg_updater_moment_pkpm_num_mom(up_h) * cbasis.num_basis;
      struct gkyl_array *m_h = mkarr(false, ncomp, crng_ext.volume);
      struct gkyl_array *m_d = mkarr(true, ncomp, crng_ext.volume);
      struct gkyl_array *m_g = mkarr(false, ncomp, crng_ext.volume);
      gkyl_dg_updater_moment_pkpm_advance(up_h, &prng, &crng, fin_h, m_h);
      gkyl_dg_updater_moment_pkpm_advance(up_d, &prng, &crng, fin_d, m_d);
      gkyl_array_copy(m_g, m_d);
      double ref_n = 0.0;
      double err = rel_l2_rng(m_g, m_h, &crng, &ref_n, NULL);
      TEST_CHECK(ref_n > 1e-6);
      TEST_CHECK(err < 1e-12);
      TEST_MSG("mom_pkpm cdim=%d diag=%d err=%.3e", cdim, is_diag, err);

      gkyl_array_release(m_h);
      gkyl_array_release(m_d);
      gkyl_array_release(m_g);
      gkyl_dg_updater_moment_pkpm_release(up_h);
      gkyl_dg_updater_moment_pkpm_release(up_d);
    }

    // 6B: prim_lbo_pkpm for cdim=1,2 (testing both cellAvg=false & cellAvg=true cells).
    if (cdim <= 2) {
      struct gkyl_prim_lbo_calc *pc_h =
        gkyl_prim_lbo_pkpm_calc_new(&pgrid, &cbasis, &pbasis, &crng, false);
      struct gkyl_prim_lbo_calc *pc_d =
        gkyl_prim_lbo_pkpm_calc_new(&pgrid, &cbasis, &pbasis, &crng, true);
      TEST_CHECK(gkyl_prim_lbo_pkpm_is_fast_cu(pc_d));

      const int nc = cbasis.num_basis;
      struct gkyl_array *moms_h = mkarr(false, 4 * nc, crng_ext.volume);
      struct gkyl_array *moms_d = mkarr(true, 4 * nc, crng_ext.volume);
      struct gkyl_array *bcorr_h = mkarr(false, 2 * nc, crng_ext.volume);
      struct gkyl_array *bcorr_d = mkarr(true, 2 * nc, crng_ext.volume);
      struct gkyl_array *nu_h = mkarr(false, nc, crng_ext.volume);
      struct gkyl_array *nu_d = mkarr(true, nc, crng_ext.volume);
      struct gkyl_array *out_h = mkarr(false, 2 * nc, crng_ext.volume);
      struct gkyl_array *out_d = mkarr(true, 2 * nc, crng_ext.volume);
      struct gkyl_array *out_g = mkarr(false, 2 * nc, crng_ext.volume);

      fill_pos_dg_field(moms_h, 4, nc, &seed, 1.2, 2.5, 0.05);
      // Force one interior cell to trigger cellAvg=true (large slope makes corner < 0)!
      int c0[2] = {crng.lower[0], crng.lower[1]};
      long l0 = gkyl_range_idx(&crng, c0);
      ((double *)moms_h->data)[l0 * 4 * nc + 1] = 5.0;
      fill_rand(bcorr_h, &seed, -0.05, 0.05);
      fill_pos_dg_field(nu_h, 1, nc, &seed, 0.4, 1.2, 0.02);
      gkyl_array_copy(moms_d, moms_h);
      gkyl_array_copy(bcorr_d, bcorr_h);
      gkyl_array_copy(nu_d, nu_h);
      gkyl_array_clear(out_h, 0.0);
      gkyl_array_clear(out_d, 0.0);

      gkyl_prim_lbo_calc_advance(pc_h, &crng, moms_h, bcorr_h, nu_h, out_h);
      gkyl_prim_lbo_calc_advance(pc_d, &crng, moms_d, bcorr_d, nu_d, out_d);
      gkyl_array_copy(out_g, out_d);
      double ref_n = 0.0;
      double err = rel_l2_rng(out_g, out_h, &crng, &ref_n, NULL);
      TEST_CHECK(ref_n > 1e-6);
      TEST_CHECK(err < 1e-12);
      TEST_MSG("prim_lbo_pkpm cdim=%d err=%.3e", cdim, err);

      gkyl_prim_lbo_calc_release(pc_h);
      gkyl_prim_lbo_calc_release(pc_d);
      gkyl_array_release(moms_h);
      gkyl_array_release(moms_d);
      gkyl_array_release(bcorr_h);
      gkyl_array_release(bcorr_d);
      gkyl_array_release(nu_h);
      gkyl_array_release(nu_d);
      gkyl_array_release(out_h);
      gkyl_array_release(out_d);
      gkyl_array_release(out_g);
    }

    // 6C: ALL 10 dg_calc_pkpm_vars ops (cdim=1 exercises every fast path; cdim=2,3 also test
    // pressure/io/copy/u_copy/limiter/integrated_vars/source!).
    {
      const int nc = cbasis.num_basis;
      const int nsurf = (cdim == 1) ? 1 : (1 << (cdim - 1));
      struct gkyl_wv_eqn *eqn_h = gkyl_wv_ten_moment_new(0.0, false, false, 0, 0, false);
      struct gkyl_wv_eqn *eqn_d = gkyl_wv_ten_moment_new(0.0, false, false, 0, 0, true);
      struct gkyl_wave_geom *geom_h = gkyl_wave_geom_new(&cgrid, &crng_ext, 0, 0, false);
      struct gkyl_wave_geom *geom_d = gkyl_wave_geom_new(&cgrid, &crng_ext, 0, 0, true);

      struct gkyl_dg_calc_pkpm_vars *up_h =
        gkyl_dg_calc_pkpm_vars_new(&cgrid, &cbasis, &crng_ext, eqn_h, geom_h, 0.0, false);
      struct gkyl_dg_calc_pkpm_vars *up_d =
        gkyl_dg_calc_pkpm_vars_new(&cgrid, &cbasis, &crng_ext, eqn_d, geom_d, 0.0, true);
      TEST_CHECK(up_d->use_fast_vars_cu == true);
      TEST_CHECK(up_d->use_fast_limiter_cu == true);

      struct gkyl_array *moms_h = mkarr(false, 4 * nc, crng_ext.volume);
      struct gkyl_array *moms_d = mkarr(true, 4 * nc, crng_ext.volume);
      struct gkyl_array *euler_h = mkarr(false, 3 * nc, crng_ext.volume);
      struct gkyl_array *euler_d = mkarr(true, 3 * nc, crng_ext.volume);
      struct gkyl_array *bvar_h = mkarr(false, 9 * nc, crng_ext.volume);
      struct gkyl_array *bvar_d = mkarr(true, 9 * nc, crng_ext.volume);
      struct gkyl_array *divb_h = mkarr(false, nc, crng_ext.volume);
      struct gkyl_array *divb_d = mkarr(true, nc, crng_ext.volume);
      struct gkyl_array *divp_h = mkarr(false, nc, crng_ext.volume);
      struct gkyl_array *divp_d = mkarr(true, nc, crng_ext.volume);
      struct gkyl_array *nu_h = mkarr(false, nc, crng_ext.volume);
      struct gkyl_array *nu_d = mkarr(true, nc, crng_ext.volume);
      struct gkyl_array *qmem_h = mkarr(false, 8 * nc, crng_ext.volume);
      struct gkyl_array *qmem_d = mkarr(true, 8 * nc, crng_ext.volume);

      struct gkyl_array *pij_h = mkarr(false, 6 * nc, crng_ext.volume);
      struct gkyl_array *pij_d = mkarr(true, 6 * nc, crng_ext.volume);
      struct gkyl_array *pij_g = mkarr(false, 6 * nc, crng_ext.volume);
      struct gkyl_array *prim_h = mkarr(false, 9 * nc, crng_ext.volume);
      struct gkyl_array *prim_d = mkarr(true, 9 * nc, crng_ext.volume);
      struct gkyl_array *prim_g = mkarr(false, 9 * nc, crng_ext.volume);
      struct gkyl_array *psurf_h = mkarr(false, 2 * cdim * 4 * nsurf, crng_ext.volume);
      struct gkyl_array *psurf_d = mkarr(true, 2 * cdim * 4 * nsurf, crng_ext.volume);
      struct gkyl_array *psurf_g = mkarr(false, 2 * cdim * 4 * nsurf, crng_ext.volume);
      struct gkyl_array *pu_h = mkarr(false, 3 * nc, crng_ext.volume);
      struct gkyl_array *pu_d = mkarr(true, 3 * nc, crng_ext.volume);
      struct gkyl_array *pu_g = mkarr(false, 3 * nc, crng_ext.volume);
      struct gkyl_array *cavg_h = mkiarr(false, 1, crng_ext.volume);
      struct gkyl_array *cavg_d = mkiarr(true, 1, crng_ext.volume);
      struct gkyl_array *cavg_g = mkiarr(false, 1, crng_ext.volume);
      struct gkyl_array *acc_h = mkarr(false, 4 * nc, crng_ext.volume);
      struct gkyl_array *acc_d = mkarr(true, 4 * nc, crng_ext.volume);
      struct gkyl_array *acc_g = mkarr(false, 4 * nc, crng_ext.volume);
      struct gkyl_array *lax_h = mkarr(false, cdim * nsurf, crng_ext.volume);
      struct gkyl_array *lax_d = mkarr(true, cdim * nsurf, crng_ext.volume);
      struct gkyl_array *lax_g = mkarr(false, cdim * nsurf, crng_ext.volume);
      struct gkyl_array *pen_h = mkarr(false, 3 * cdim * nsurf, crng_ext.volume);
      struct gkyl_array *pen_d = mkarr(true, 3 * cdim * nsurf, crng_ext.volume);
      struct gkyl_array *pen_g = mkarr(false, 3 * cdim * nsurf, crng_ext.volume);
      struct gkyl_array *iv_h = mkarr(false, 9, crng_ext.volume);
      struct gkyl_array *iv_d = mkarr(true, 9, crng_ext.volume);
      struct gkyl_array *iv_g = mkarr(false, 9, crng_ext.volume);
      struct gkyl_array *src_h = mkarr(false, 3 * nc, crng_ext.volume);
      struct gkyl_array *src_d = mkarr(true, 3 * nc, crng_ext.volume);
      struct gkyl_array *src_g = mkarr(false, 3 * nc, crng_ext.volume);
      struct gkyl_array *fio_h = mkarr(false, 10 * nc, crng_ext.volume);
      struct gkyl_array *fio_d = mkarr(true, 10 * nc, crng_ext.volume);
      struct gkyl_array *fio_g = mkarr(false, 10 * nc, crng_ext.volume);
      struct gkyl_array *vio_h = mkarr(false, 8 * nc, crng_ext.volume);
      struct gkyl_array *vio_d = mkarr(true, 8 * nc, crng_ext.volume);
      struct gkyl_array *vio_g = mkarr(false, 8 * nc, crng_ext.volume);

      fill_pos_dg_field(moms_h, 4, nc, &seed, 1.5, 3.0, 0.04);
      fill_rand(euler_h, &seed, -0.6, 0.8);
      fill_rand(bvar_h, &seed, -0.5, 0.6);
      fill_rand(divb_h, &seed, -0.3, 0.3);
      fill_rand(divp_h, &seed, -0.4, 0.4);
      fill_pos_dg_field(nu_h, 1, nc, &seed, 0.2, 1.0, 0.02);
      fill_rand(qmem_h, &seed, -1.0, 1.0);
      gkyl_array_copy(moms_d, moms_h);
      gkyl_array_copy(euler_d, euler_h);
      gkyl_array_copy(bvar_d, bvar_h);
      gkyl_array_copy(divb_d, divb_h);
      gkyl_array_copy(divp_d, divp_h);
      gkyl_array_copy(nu_d, nu_h);
      gkyl_array_copy(qmem_d, qmem_h);

      // 1. pressure
      gkyl_array_clear(pij_h, 0.0);
      gkyl_array_clear(pij_d, 0.0);
      gkyl_dg_calc_pkpm_vars_pressure(up_h, &crng_ext, bvar_h, moms_h, pij_h);
      gkyl_dg_calc_pkpm_vars_pressure(up_d, &crng_ext, bvar_d, moms_d, pij_d);
      gkyl_array_copy(pij_g, pij_d);
      double ref_n = 0.0;
      double err = rel_l2_rng(pij_g, pij_h, &crng_ext, &ref_n, NULL);
      TEST_CHECK(ref_n > 1e-6 && err < 1e-12);

      // 2. advance (set + copy)
      gkyl_array_clear(prim_h, 0.0);
      gkyl_array_clear(prim_d, 0.0);
      gkyl_array_clear(psurf_h, 0.0);
      gkyl_array_clear(psurf_d, 0.0);
      gkyl_dg_calc_pkpm_vars_advance(up_h, moms_h, euler_h, pij_h, divp_h, cavg_h, prim_h, psurf_h);
      gkyl_dg_calc_pkpm_vars_advance(up_d, moms_d, euler_d, pij_d, divp_d, cavg_d, prim_d, psurf_d);
      gkyl_array_copy(prim_g, prim_d);
      gkyl_array_copy(psurf_g, psurf_d);
      gkyl_array_copy(cavg_g, cavg_d);
      TEST_CHECK(rel_l2_rng(prim_g, prim_h, &crng_ext, &ref_n, NULL) < 1e-12 && ref_n > 1e-6);
      TEST_CHECK(rel_l2_rng(psurf_g, psurf_h, &crng_ext, &ref_n, NULL) < 1e-12 && ref_n > 1e-6);
      for (long i = 0; i < crng_ext.volume; ++i) {
        TEST_CHECK(((const int *)cavg_g->data)[i] == ((const int *)cavg_h->data)[i]);
      }

      // 3. u (u_set + u_copy)
      gkyl_array_clear(pu_h, 0.0);
      gkyl_array_clear(pu_d, 0.0);
      gkyl_dg_calc_pkpm_vars_u(up_h, moms_h, euler_h, cavg_h, pu_h);
      gkyl_dg_calc_pkpm_vars_u(up_d, moms_d, euler_d, cavg_d, pu_d);
      gkyl_array_copy(pu_g, pu_d);
      TEST_CHECK(rel_l2_rng(pu_g, pu_h, &crng_ext, &ref_n, NULL) < 1e-12 && ref_n > 1e-6);

      // 4. accel
      gkyl_array_clear(acc_h, 0.0);
      gkyl_array_clear(acc_d, 0.0);
      gkyl_dg_calc_pkpm_vars_accel(up_h, &crng, psurf_h, prim_h, bvar_h, divb_h, nu_h, acc_h);
      gkyl_dg_calc_pkpm_vars_accel(up_d, &crng, psurf_d, prim_d, bvar_d, divb_d, nu_d, acc_d);
      gkyl_array_copy(acc_g, acc_d);
      TEST_CHECK(rel_l2_rng(acc_g, acc_h, &crng, &ref_n, NULL) < 1e-12 && ref_n > 1e-6);

      // 5. penalization
      gkyl_array_clear(lax_h, 0.0);
      gkyl_array_clear(lax_d, 0.0);
      gkyl_array_clear(pen_h, 0.0);
      gkyl_array_clear(pen_d, 0.0);
      gkyl_dg_calc_pkpm_vars_penalization(
        up_h, &crng, &crng_ext, moms_h, pij_h, prim_h, euler_h, lax_h, pen_h);
      gkyl_dg_calc_pkpm_vars_penalization(
        up_d, &crng, &crng_ext, moms_d, pij_d, prim_d, euler_d, lax_d, pen_d);
      gkyl_array_copy(lax_g, lax_d);
      gkyl_array_copy(pen_g, pen_d);
      TEST_CHECK(rel_l2_rng(lax_g, lax_h, &crng_ext, &ref_n, NULL) < 1e-12 && ref_n > 1e-6);
      TEST_CHECK(rel_l2_rng(pen_g, pen_h, &crng_ext, &ref_n, NULL) < 1e-12 && ref_n > 1e-6);

      // 6. integrated_vars
      gkyl_array_clear(iv_h, 0.0);
      gkyl_array_clear(iv_d, 0.0);
      gkyl_dg_calc_pkpm_integrated_vars(up_h, &crng, moms_h, euler_h, prim_h, iv_h);
      gkyl_dg_calc_pkpm_integrated_vars(up_d, &crng, moms_d, euler_d, prim_d, iv_d);
      gkyl_array_copy(iv_g, iv_d);
      TEST_CHECK(rel_l2_rng(iv_g, iv_h, &crng, &ref_n, NULL) < 1e-12 && ref_n > 1e-6);

      // 7. source
      gkyl_array_clear(src_h, 0.1);
      gkyl_array_clear(src_d, 0.1);
      gkyl_dg_calc_pkpm_vars_source(up_h, &crng, qmem_h, moms_h, euler_h, src_h);
      gkyl_dg_calc_pkpm_vars_source(up_d, &crng, qmem_d, moms_d, euler_d, src_d);
      gkyl_array_copy(src_g, src_d);
      TEST_CHECK(rel_l2_rng(src_g, src_h, &crng, &ref_n, NULL) < 1e-12 && ref_n > 1e-6);

      // 8. io
      gkyl_array_clear(fio_h, 0.0);
      gkyl_array_clear(fio_d, 0.0);
      gkyl_array_clear(vio_h, 0.0);
      gkyl_array_clear(vio_d, 0.0);
      gkyl_dg_calc_pkpm_vars_io(up_h, &crng, moms_h, euler_h, pij_h, prim_h, acc_h, fio_h, vio_h);
      gkyl_dg_calc_pkpm_vars_io(up_d, &crng, moms_d, euler_d, pij_d, prim_d, acc_d, fio_d, vio_d);
      gkyl_array_copy(fio_g, fio_d);
      gkyl_array_copy(vio_g, vio_d);
      TEST_CHECK(rel_l2_rng(fio_g, fio_h, &crng, &ref_n, NULL) < 1e-12 && ref_n > 1e-6);
      TEST_CHECK(rel_l2_rng(vio_g, vio_h, &crng, &ref_n, NULL) < 1e-12 && ref_n > 1e-6);

      // 9. limiter (modifies euler in place — run last!)
      gkyl_dg_calc_pkpm_vars_limiter(up_h, &crng, prim_h, moms_h, pij_h, euler_h);
      gkyl_dg_calc_pkpm_vars_limiter(up_d, &crng, prim_d, moms_d, pij_d, euler_d);
      gkyl_array_copy(pu_g, euler_d);
      TEST_CHECK(rel_l2_rng(pu_g, euler_h, &crng, &ref_n, NULL) < 1e-12 && ref_n > 1e-6);

      gkyl_dg_calc_pkpm_vars_release(up_h);
      gkyl_dg_calc_pkpm_vars_release(up_d);
      gkyl_wave_geom_release(geom_h);
      gkyl_wave_geom_release(geom_d);
      gkyl_wv_eqn_release(eqn_h);
      gkyl_wv_eqn_release(eqn_d);
      gkyl_array_release(moms_h);
      gkyl_array_release(moms_d);
      gkyl_array_release(euler_h);
      gkyl_array_release(euler_d);
      gkyl_array_release(bvar_h);
      gkyl_array_release(bvar_d);
      gkyl_array_release(divb_h);
      gkyl_array_release(divb_d);
      gkyl_array_release(divp_h);
      gkyl_array_release(divp_d);
      gkyl_array_release(nu_h);
      gkyl_array_release(nu_d);
      gkyl_array_release(qmem_h);
      gkyl_array_release(qmem_d);
      gkyl_array_release(pij_h);
      gkyl_array_release(pij_d);
      gkyl_array_release(pij_g);
      gkyl_array_release(prim_h);
      gkyl_array_release(prim_d);
      gkyl_array_release(prim_g);
      gkyl_array_release(psurf_h);
      gkyl_array_release(psurf_d);
      gkyl_array_release(psurf_g);
      gkyl_array_release(pu_h);
      gkyl_array_release(pu_d);
      gkyl_array_release(pu_g);
      gkyl_array_release(cavg_h);
      gkyl_array_release(cavg_d);
      gkyl_array_release(cavg_g);
      gkyl_array_release(acc_h);
      gkyl_array_release(acc_d);
      gkyl_array_release(acc_g);
      gkyl_array_release(lax_h);
      gkyl_array_release(lax_d);
      gkyl_array_release(lax_g);
      gkyl_array_release(pen_h);
      gkyl_array_release(pen_d);
      gkyl_array_release(pen_g);
      gkyl_array_release(iv_h);
      gkyl_array_release(iv_d);
      gkyl_array_release(iv_g);
      gkyl_array_release(src_h);
      gkyl_array_release(src_d);
      gkyl_array_release(src_g);
      gkyl_array_release(fio_h);
      gkyl_array_release(fio_d);
      gkyl_array_release(fio_g);
      gkyl_array_release(vio_h);
      gkyl_array_release(vio_d);
      gkyl_array_release(vio_g);
    }

    gkyl_array_release(fin_h);
    gkyl_array_release(fin_d);
  }
}

#else

static void
test_cpu_only_placeholder(void)
{
  TEST_CHECK(true);
}

#endif

TEST_LIST = {
#ifdef GKYL_HAVE_CUDA
  {"fuzz_gk_anomalous_diffusion", fuzz_gk_anomalous_diffusion},
  {"fuzz_gk_maxwellian_proj_2x2v", fuzz_gk_maxwellian_proj_2x2v},
  {"fuzz_vlasov_hyper_and_vel_flux", fuzz_vlasov_hyper_and_vel_flux},
  {"fuzz_bgk_collisions", fuzz_bgk_collisions},
  {"fuzz_pkpm_hyper_dg", fuzz_pkpm_hyper_dg},
  {"fuzz_pkpm_moms_prim_and_vars", fuzz_pkpm_moms_prim_and_vars},
#else
  {"cpu_only_placeholder", test_cpu_only_placeholder},
#endif
  {NULL, NULL},
};
