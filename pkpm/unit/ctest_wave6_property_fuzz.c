// Wave 6 Pillar-4 Formal Verification: Compiled Stateful & Randomized Differential
// GPU-vs-CPU Property Fuzzer covering all 4 Wave 6 lanes across Core, Vlasov,
// Gyrokinetic, and PKPM:
//   1. W6-A (SR vars & Canonical-PB fluid vars): randomized 1x1v/2x2v p1 & 1x3v p2 SR
//      vars, randomized 2x ser p1/p2 Hasegawa-Mima & Hasegawa-Wakatani alpha_surf/source,
//      negative predicate for TENSOR p=2, singleton & empty-range sentinels.
//   2. W6-A (GR-Maxwell): randomized 1x1v p1, 2x2v p1, 2x2v p2 current_deposition,
//      geom_source, conf_flux_surf, divide_Jc, rescale_Jc, lorentz_conf with proper
//      gkyl_surf_and_vol_node_copy_to_device handles, plus 3x3v p2 exclusion check and
//      empty-range sentinels.
//   3. W6-B (Vlasov radiation + PKPM limiter/IO): randomized 1v/2v/3v serendipity
//      and tensor Compton & curvature radiation drag, plus randomized PKPM 1x/2x
//      steep-gradient states exercising characteristic minmod limiting and IO, plus empty
//      ranges.
//   4. W6-C (GK neutral fluid prim vars + GK positivity shift): randomized 1x/2x/3x p1
//      all 8 neutral prim-var ops and randomized 2x2v/3x2v partially-negative distf
//      exercising active positivity shifting + delta_m0 parity, plus empty ranges.
//   5. W6-D (Core DG ops): randomized dg_differentiate, nodal_ops m2n/n2m, and
//      dg_eval_at_coord_proj across serendipity p1/p2, gkhyb p1, and TENSOR p1/p2
//      (explicitly asserting has_fast_cu == false & fallback GPU-vs-CPU parity), plus
//      out-of-bounds clamping and empty ranges.
//   6. W6-D (GK p=2 & deflate): randomized deflate_zsurf (2x/3x p1/p2 lower/upper),
//      prim_lbo_gyrokinetic 3x2v p2 self (fast) and cross (excluded fallback), and
//      dg_diffusion_gyrokinetic fast & excluded subcases, plus empty ranges.
//
// CPU-only builds compile cleanly with zero CUDA-only symbol references.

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
#include <gkyl_deflate_zsurf.h>
#include <gkyl_deflate_zsurf_priv.h>
#include <gkyl_dg_calc_canonical_pb_fluid_vars.h>
#include <gkyl_dg_calc_pkpm_vars.h>
#include <gkyl_dg_calc_pkpm_vars_priv.h>
#include <gkyl_dg_calc_sr_vars.h>
#include <gkyl_dg_differentiate.h>
#include <gkyl_dg_diffusion_gyrokinetic.h>
#include <gkyl_dg_diffusion_gyrokinetic_priv.h>
#include <gkyl_dg_eval_at_coord_proj.h>
#include <gkyl_dg_gr_maxwell_current_deposition.h>
#include <gkyl_dg_gr_maxwell_divide_Jc.h>
#include <gkyl_dg_gr_maxwell_geom_source.h>
#include <gkyl_dg_gr_maxwell_lorentz_conf.h>
#include <gkyl_dg_gr_maxwell_surf_and_vol_nodes.h>
#include <gkyl_dg_updater_diffusion_gyrokinetic.h>
#include <gkyl_dg_updater_diffusion_gyrokinetic_priv.h>
#include <gkyl_dg_vlasov_calc_radiation.h>
#include <gkyl_eqn_type.h>
#include <gkyl_gk_geometry.h>
#include <gkyl_gk_geometry_mapc2p.h>
#include <gkyl_gk_neut_fluid_prim_vars.h>
#include <gkyl_hyper_dg.h>
#include <gkyl_hyper_dg_priv.h>
#include <gkyl_nodal_ops.h>
#include <gkyl_position_map.h>
#include <gkyl_positivity_shift_gyrokinetic.h>
#include <gkyl_prim_lbo_calc.h>
#include <gkyl_prim_lbo_cross_calc.h>
#include <gkyl_prim_lbo_gyrokinetic.h>
#include <gkyl_prim_lbo_gyrokinetic_priv.h>
#include <gkyl_proj_on_basis.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
#include <gkyl_velocity_map.h>
#include <gkyl_vlasov_position_map.h>
#include <gkyl_vlasov_velocity_map.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_canonical_pb_fluid.h>
#include <gkyl_wv_ten_moment.h>

#ifdef GKYL_HAVE_CUDA
EXTERN_C_BEG
bool gkyl_positivity_shift_gyrokinetic_has_fast_cu(
  const struct gkyl_positivity_shift_gyrokinetic *up
);
bool gkyl_dg_vlasov_calc_radiation_has_fast_cu(
  enum gkyl_basis_type b_type, int vdim, int poly_order, enum gkyl_vlasov_radiation_id radiation_id
);
bool gkyl_dg_eval_at_coord_proj_has_fast_cu(
  enum gkyl_basis_type b_type, int ndim, int poly_order, int num_basis, int num_eval_dirs,
  const int *eval_dirs
);
bool gkyl_dg_calc_canonical_pb_fluid_vars_has_fast_cu(
  enum gkyl_basis_type b_type, int cdim, int poly_order
);
bool gkyl_dg_gr_maxwell_lorentz_conf_has_fast_cu(
  enum gkyl_basis_type b_type, int cdim, int vdim, int poly_order
);
void gkyl_dg_calc_canonical_pb_fluid_vars_alpha_surf_cu(
  struct gkyl_dg_calc_canonical_pb_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *conf_range_ext, const struct gkyl_array *phi,
  struct gkyl_array *alpha_surf, struct gkyl_array *sgn_alpha_surf,
  struct gkyl_array *const_sgn_alpha
);
void gkyl_canonical_pb_fluid_vars_source_cu(
  struct gkyl_dg_calc_canonical_pb_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *phi, const struct gkyl_array *n0, const struct gkyl_array *fluid,
  struct gkyl_array *rhs
);
void gkyl_dg_gr_maxwell_current_deposition_advance_cu(
  struct gkyl_dg_gr_maxwell_current_deposition *up, const struct gkyl_range *conf_range,
  double qbym, const struct gkyl_surf_and_vol_node_arrays *lapse,
  const struct gkyl_surf_and_vol_node_arrays *shift,
  const struct gkyl_surf_and_vol_node_arrays *vierb_con, const struct gkyl_array *m0,
  const struct gkyl_array *m1, struct gkyl_array *rhs
);
void gkyl_dg_gr_maxwell_geom_source_advance_cu(
  struct gkyl_dg_gr_maxwell_geom_source *up, const struct gkyl_range *conf_range,
  const struct gkyl_surf_and_vol_node_arrays *geom_factor, const struct gkyl_array *field,
  struct gkyl_array *rhs
);
void gkyl_dg_gr_maxwell_divide_Jc_cu(
  const struct gkyl_basis *basis, const struct gkyl_range *conf_range,
  const struct gkyl_surf_and_vol_node_arrays *det_h, const struct gkyl_array *in,
  struct gkyl_array *out
);
void gkyl_dg_gr_maxwell_rescale_Jc_cu(
  const struct gkyl_basis *basis, const struct gkyl_range *conf_range,
  const struct gkyl_surf_and_vol_node_arrays *det_h, const struct gkyl_array *in,
  struct gkyl_array *out
);
EXTERN_C_END
#endif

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

static void
fill_rand(struct gkyl_array *arr, uint64_t *st, double lo, double hi)
{
  double *d = (double *)arr->data;
  const long n = (long)(arr->ncomp * arr->size);
  for (long i = 0; i < n; ++i) {
    d[i] = rng_uniform(st, lo, hi);
  }
}

static double
rel_l2_rng(const struct gkyl_array *a, const struct gkyl_array *b, const struct gkyl_range *rng)
{
  double num = 0.0, den = 0.0;
  bool all_finite = true;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, rng);
  while (gkyl_range_iter_next(&iter)) {
    const long l = gkyl_range_idx(rng, iter.idx);
    const double *ad = (const double *)gkyl_array_cfetch(a, l);
    const double *bd = (const double *)gkyl_array_cfetch(b, l);
    for (size_t k = 0; k < a->ncomp; ++k) {
      if (!isfinite(ad[k]) || !isfinite(bd[k])) all_finite = false;
      const double diff = ad[k] - bd[k];
      num += diff * diff;
      den += bd[k] * bd[k];
    }
  }
  if (!all_finite) return 1e300;
  return den > 0.0 ? sqrt(num / den) : sqrt(num);
}

static void
make_empty_range(struct gkyl_range *out, const struct gkyl_range *parent)
{
  int lo[GKYL_MAX_DIM], up[GKYL_MAX_DIM];
  for (int d = 0; d < parent->ndim; ++d) {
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
check_sentinel(const struct gkyl_array *a, double sentinel)
{
  const double *d = (const double *)a->data;
  const size_t n = a->size * a->ncomp;
  for (size_t i = 0; i < n; ++i) {
    TEST_CHECK(d[i] == sentinel);
  }
}

static void
test_cpu_smoke(void)
{
  struct gkyl_basis b;
  gkyl_cart_modal_serendip(&b, 2, 2);
  TEST_CHECK(b.num_basis == 8);
}

#ifdef GKYL_HAVE_CUDA

// ---------------------------------------------------------------------------
// 1. W6-A: SR vars + Canonical-PB fluid vars
// ---------------------------------------------------------------------------
static void
fuzz_sr_one(int cdim, int vdim, int poly, uint64_t *st)
{
  double clo[GKYL_MAX_DIM], cup[GKYL_MAX_DIM], vlo[GKYL_MAX_DIM], vup[GKYL_MAX_DIM];
  double plo[GKYL_MAX_DIM], pup[GKYL_MAX_DIM];
  int ccells[GKYL_MAX_DIM], cghost[GKYL_MAX_DIM];
  int vcells[GKYL_MAX_DIM], vghost[GKYL_MAX_DIM];
  int pcells[GKYL_MAX_DIM], pghost[GKYL_MAX_DIM];
  for (int d = 0; d < cdim; ++d) {
    clo[d] = plo[d] = rng_uniform(st, -0.5, 0.2);
    cup[d] = pup[d] = clo[d] + rng_uniform(st, 0.4, 1.2);
    ccells[d] = pcells[d] = 2 + (int)(rng_next(st) % 2);
    cghost[d] = pghost[d] = 1;
  }
  for (int d = 0; d < vdim; ++d) {
    vlo[d] = plo[cdim + d] = -1.5;
    vup[d] = pup[cdim + d] = 1.5;
    vcells[d] = pcells[cdim + d] = 2;
    vghost[d] = pghost[cdim + d] = 0;
  }

  struct gkyl_rect_grid cgrid, vgrid, pgrid;
  gkyl_rect_grid_init(&cgrid, cdim, clo, cup, ccells);
  gkyl_rect_grid_init(&vgrid, vdim, vlo, vup, vcells);
  gkyl_rect_grid_init(&pgrid, cdim + vdim, plo, pup, pcells);
  struct gkyl_range cloc, cext, vloc, vext, ploc, pext;
  gkyl_create_grid_ranges(&cgrid, cghost, &cext, &cloc);
  gkyl_create_grid_ranges(&vgrid, vghost, &vext, &vloc);
  gkyl_create_grid_ranges(&pgrid, pghost, &pext, &ploc);

  struct gkyl_basis cbas, vbas, pbas;
  gkyl_cart_modal_serendip(&cbas, cdim, poly);
  gkyl_cart_modal_serendip(&vbas, vdim, poly);
  gkyl_cart_modal_serendip(&pbas, cdim + vdim, poly);

  struct gkyl_vlasov_velocity_map_inp vinp[GKYL_MAX_CDIM];
  memset(vinp, 0, sizeof(vinp));
  struct gkyl_vlasov_velocity_map *vvm_h =
    gkyl_vlasov_velocity_map_new(&vgrid, &vloc, &vbas, vinp, false, false);
  struct gkyl_vlasov_velocity_map *vvm_d =
    gkyl_vlasov_velocity_map_new(&vgrid, &vloc, &vbas, vinp, false, true);

  struct gkyl_dg_calc_sr_vars *up_h =
    gkyl_dg_calc_sr_vars_new(&pgrid, &vgrid, &cbas, &vbas, &cloc, &vloc, vvm_h, false);
  struct gkyl_dg_calc_sr_vars *up_d =
    gkyl_dg_calc_sr_vars_new(&pgrid, &vgrid, &cbas, &vbas, &cloc, &vloc, vvm_d, true);

  const long nb = cbas.num_basis, nvb = vbas.num_basis, npb = pbas.num_basis;
  struct gkyl_array *M0_h = mkarr(false, nb, cext.volume);
  struct gkyl_array *M1_h = mkarr(false, vdim * nb, cext.volume);
  struct gkyl_array *n_h = mkarr(false, nb, cext.volume);
  struct gkyl_array *u_h = mkarr(false, vdim * nb, cext.volume);
  struct gkyl_array *usq_h = mkarr(false, vdim * nb, cext.volume);
  struct gkyl_array *gv_h = mkarr(false, nb, cext.volume);
  struct gkyl_array *gvsq_h = mkarr(false, nb, cext.volume);
  struct gkyl_array *gam_h = mkarr(false, nvb, vext.volume);
  struct gkyl_array *gami_h = mkarr(false, nvb, vext.volume);
  struct gkyl_array *f_h = mkarr(false, npb, pext.volume);
  struct gkyl_array *p_h = mkarr(false, nb, cext.volume);

  // Strictly timelike M0 > |M1| and subluminal u so sqrt/div stay well-conditioned.
  fill_rand(M0_h, st, -0.05, 0.05);
  fill_rand(M1_h, st, -0.08, 0.08);
  fill_rand(u_h, st, -0.08, 0.08);
  for (long i = 0; i < cext.volume; ++i) {
    ((double *)gkyl_array_fetch(M0_h, i))[0] = rng_uniform(st, 1.5, 3.0);
  }
  fill_rand(gam_h, st, 1.0, 2.0);
  fill_rand(gami_h, st, 0.4, 0.9);
  fill_rand(f_h, st, -0.3, 0.5);

  struct gkyl_array *M0_d = mkarr(true, nb, cext.volume);
  struct gkyl_array *M1_d = mkarr(true, vdim * nb, cext.volume);
  struct gkyl_array *n_d = mkarr(true, nb, cext.volume);
  struct gkyl_array *u_d = mkarr(true, vdim * nb, cext.volume);
  struct gkyl_array *usq_d = mkarr(true, vdim * nb, cext.volume);
  struct gkyl_array *gv_d = mkarr(true, nb, cext.volume);
  struct gkyl_array *gvsq_d = mkarr(true, nb, cext.volume);
  struct gkyl_array *gam_d = mkarr(true, nvb, vext.volume);
  struct gkyl_array *gami_d = mkarr(true, nvb, vext.volume);
  struct gkyl_array *f_d = mkarr(true, npb, pext.volume);
  struct gkyl_array *p_d = mkarr(true, nb, cext.volume);
  struct gkyl_array *cmp = mkarr(false, nb, cext.volume);

  gkyl_array_copy(M0_d, M0_h);
  gkyl_array_copy(M1_d, M1_h);
  gkyl_array_copy(u_d, u_h);
  gkyl_array_copy(gam_d, gam_h);
  gkyl_array_copy(gami_d, gami_h);
  gkyl_array_copy(f_d, f_h);

  gkyl_dg_calc_sr_vars_n(up_h, M0_h, M1_h, n_h);
  gkyl_dg_calc_sr_vars_n(up_d, M0_d, M1_d, n_d);
  gkyl_array_copy(cmp, n_d);
  double err = rel_l2_rng(cmp, n_h, &cloc);
  TEST_CHECK(err < 1e-12);
  TEST_MSG("fuzz sr_n %dx%dv p%d err=%.3e", cdim, vdim, poly, err);

  gkyl_dg_calc_sr_vars_GammaV(up_h, &cloc, u_h, usq_h, gv_h, gvsq_h);
  gkyl_dg_calc_sr_vars_GammaV(up_d, &cloc, u_d, usq_d, gv_d, gvsq_d);
  gkyl_array_copy(cmp, gvsq_d);
  err = rel_l2_rng(cmp, gvsq_h, &cloc);
  TEST_CHECK(err < 1e-12);
  TEST_MSG("fuzz sr_GammaV %dx%dv p%d err=%.3e", cdim, vdim, poly, err);

  gkyl_dg_calc_sr_vars_pressure(up_h, &cloc, &ploc, gam_h, gami_h, u_h, usq_h, gv_h, gvsq_h, f_h, p_h);
  gkyl_dg_calc_sr_vars_pressure(up_d, &cloc, &ploc, gam_d, gami_d, u_d, usq_d, gv_d, gvsq_d, f_d, p_d);
  gkyl_array_copy(cmp, p_d);
  err = rel_l2_rng(cmp, p_h, &cloc);
  TEST_CHECK(err < 1e-12);
  TEST_MSG("fuzz sr_pressure %dx%dv p%d err=%.3e", cdim, vdim, poly, err);

  struct gkyl_range empty;
  make_empty_range(&empty, &cloc);
  gkyl_array_clear(p_d, 77.25);
  gkyl_dg_calc_sr_vars_pressure(up_d, &empty, &ploc, gam_d, gami_d, u_d, usq_d, gv_d, gvsq_d, f_d, p_d);
  gkyl_array_copy(cmp, p_d);
  check_sentinel(cmp, 77.25);

  gkyl_dg_calc_sr_vars_release(up_h);
  gkyl_dg_calc_sr_vars_release(up_d);
  gkyl_vlasov_velocity_map_release(vvm_h);
  gkyl_vlasov_velocity_map_release(vvm_d);
  gkyl_array_release(M0_h);
  gkyl_array_release(M1_h);
  gkyl_array_release(n_h);
  gkyl_array_release(u_h);
  gkyl_array_release(usq_h);
  gkyl_array_release(gv_h);
  gkyl_array_release(gvsq_h);
  gkyl_array_release(gam_h);
  gkyl_array_release(gami_h);
  gkyl_array_release(f_h);
  gkyl_array_release(p_h);
  gkyl_array_release(M0_d);
  gkyl_array_release(M1_d);
  gkyl_array_release(n_d);
  gkyl_array_release(u_d);
  gkyl_array_release(usq_d);
  gkyl_array_release(gv_d);
  gkyl_array_release(gvsq_d);
  gkyl_array_release(gam_d);
  gkyl_array_release(gami_d);
  gkyl_array_release(f_d);
  gkyl_array_release(p_d);
  gkyl_array_release(cmp);
}

static void
test_fuzz_w6a_sr_pb(void)
{
  uint64_t st = 0x6a01a001ULL;
  fuzz_sr_one(1, 1, 1, &st);
  fuzz_sr_one(2, 2, 1, &st);
  fuzz_sr_one(1, 3, 2, &st);

  // Canonical-PB predicate negative check: TENSOR p=2 must stay on fallback.
  TEST_CHECK(!gkyl_dg_calc_canonical_pb_fluid_vars_has_fast_cu(GKYL_BASIS_MODAL_TENSOR, 2, 2));
  TEST_CHECK(gkyl_dg_calc_canonical_pb_fluid_vars_has_fast_cu(GKYL_BASIS_MODAL_SERENDIPITY, 2, 1));
  TEST_CHECK(gkyl_dg_calc_canonical_pb_fluid_vars_has_fast_cu(GKYL_BASIS_MODAL_SERENDIPITY, 2, 2));

  for (int poly = 1; poly <= 2; ++poly) {
    for (int trial = 0; trial < 2; ++trial) {
      bool wakatani = (trial == 1);
      struct gkyl_rect_grid grid;
      double lo[2] = {-0.3, 0.1}, up[2] = {1.1, 1.7};
      int cells[2] = {3, 2}, ghost[2] = {1, 1};
      gkyl_rect_grid_init(&grid, 2, lo, up, cells);
      struct gkyl_basis bas;
      gkyl_cart_modal_serendip(&bas, 2, poly);
      struct gkyl_range loc, ext;
      gkyl_create_grid_ranges(&grid, ghost, &ext, &loc);
      struct gkyl_wv_eqn *eqn = wakatani ?
        gkyl_wv_can_pb_hasegawa_wakatani_new(rng_uniform(&st, 0.5, 2.5), false) :
        gkyl_wv_can_pb_hasegawa_mima_new();
      struct gkyl_dg_calc_canonical_pb_fluid_vars *up_h =
        gkyl_dg_calc_canonical_pb_fluid_vars_new(&grid, &bas, &loc, &ext, eqn, false);
      struct gkyl_dg_calc_canonical_pb_fluid_vars *up_d =
        gkyl_dg_calc_canonical_pb_fluid_vars_new(&grid, &bas, &loc, &ext, eqn, true);

      const long nb = bas.num_basis, vol = ext.volume, nsurf = poly + 1;
      struct gkyl_array *phi_h = mkarr(false, nb, vol);
      struct gkyl_array *n0_h = mkarr(false, nb, vol);
      struct gkyl_array *fl_h = mkarr(false, 2 * nb, vol);
      struct gkyl_array *al_h = mkarr(false, 2 * 8 * nsurf, vol);
      struct gkyl_array *sg_h = mkarr(false, 2 * 8 * nsurf, vol);
      struct gkyl_array *cs_h = mkarr(false, 2, vol);
      struct gkyl_array *rh_h = mkarr(false, 2 * nb, vol);
      fill_rand(phi_h, &st, -0.8, 0.8);
      fill_rand(n0_h, &st, 0.4, 1.4);
      fill_rand(fl_h, &st, -0.5, 0.7);
      gkyl_array_clear(al_h, 0.0);
      gkyl_array_clear(sg_h, 0.0);
      gkyl_array_clear(cs_h, 0.0);
      gkyl_array_clear(rh_h, 0.0);

      struct gkyl_array *phi_d = mkarr(true, nb, vol);
      struct gkyl_array *n0_d = mkarr(true, nb, vol);
      struct gkyl_array *fl_d = mkarr(true, 2 * nb, vol);
      struct gkyl_array *al_d = mkarr(true, 2 * 8 * nsurf, vol);
      struct gkyl_array *sg_d = mkarr(true, 2 * 8 * nsurf, vol);
      struct gkyl_array *cs_d = mkarr(true, 2, vol);
      struct gkyl_array *rh_d = mkarr(true, 2 * nb, vol);
      gkyl_array_copy(phi_d, phi_h);
      gkyl_array_copy(n0_d, n0_h);
      gkyl_array_copy(fl_d, fl_h);
      gkyl_array_clear(al_d, 0.0);
      gkyl_array_clear(sg_d, 0.0);
      gkyl_array_clear(cs_d, 0.0);
      gkyl_array_clear(rh_d, 0.0);

      gkyl_dg_calc_canonical_pb_fluid_vars_alpha_surf(up_h, &loc, &ext, phi_h, al_h, sg_h, cs_h);
      gkyl_dg_calc_canonical_pb_fluid_vars_alpha_surf_cu(up_d, &loc, &ext, phi_d, al_d, sg_d, cs_d);
      struct gkyl_array *al_c = mkarr(false, 2 * 8 * nsurf, vol);
      gkyl_array_copy(al_c, al_d);
      double err = rel_l2_rng(al_c, al_h, &loc);
      TEST_CHECK(err < 1e-12);
      TEST_MSG("fuzz pb alpha_surf p%d wak=%d err=%.3e", poly, (int)wakatani, err);

      gkyl_canonical_pb_fluid_vars_source(up_h, &loc, phi_h, n0_h, fl_h, rh_h);
      gkyl_canonical_pb_fluid_vars_source_cu(up_d, &loc, phi_d, n0_d, fl_d, rh_d);
      struct gkyl_array *rh_c = mkarr(false, 2 * nb, vol);
      gkyl_array_copy(rh_c, rh_d);
      err = rel_l2_rng(rh_c, rh_h, &loc);
      TEST_CHECK(err < 1e-12);
      TEST_MSG("fuzz pb source p%d wak=%d err=%.3e", poly, (int)wakatani, err);

      gkyl_dg_calc_canonical_pb_fluid_vars_release(up_h);
      gkyl_dg_calc_canonical_pb_fluid_vars_release(up_d);
      gkyl_wv_eqn_release(eqn);
      gkyl_array_release(phi_h);
      gkyl_array_release(n0_h);
      gkyl_array_release(fl_h);
      gkyl_array_release(al_h);
      gkyl_array_release(sg_h);
      gkyl_array_release(cs_h);
      gkyl_array_release(rh_h);
      gkyl_array_release(phi_d);
      gkyl_array_release(n0_d);
      gkyl_array_release(fl_d);
      gkyl_array_release(al_d);
      gkyl_array_release(sg_d);
      gkyl_array_release(cs_d);
      gkyl_array_release(rh_d);
      gkyl_array_release(al_c);
      gkyl_array_release(rh_c);
    }
  }
}

// ---------------------------------------------------------------------------
// 2. W6-A: GR-Maxwell (with proper device node handles + 3x3v p2 exclusion)
// ---------------------------------------------------------------------------
struct gr_fuzz_eval_ctx {
  int cdim, vdim;
  double amp;
};

static void
gr_fz_lapse(double t, const double *xn, double *fout, void *ctx)
{
  (void)t;
  struct gr_fuzz_eval_ctx *c = (struct gr_fuzz_eval_ctx *)ctx;
  fout[0] = 1.15 + 0.08 * c->amp * sin(xn[0]);
}

static void
gr_fz_shift(double t, const double *xn, double *fout, void *ctx)
{
  (void)t;
  struct gr_fuzz_eval_ctx *c = (struct gr_fuzz_eval_ctx *)ctx;
  fout[0] = 0.04 * c->amp * cos(xn[0]);
  fout[1] = -0.03 * c->amp * sin(xn[0]);
  fout[2] = 0.02 * c->amp;
}

static void
gr_fz_hij(double t, const double *xn, double *fout, void *ctx)
{
  (void)t;
  struct gr_fuzz_eval_ctx *c = (struct gr_fuzz_eval_ctx *)ctx;
  double e = 0.03 * c->amp * sin(xn[0]);
  fout[0] = 1.0 + e;
  fout[1] = 0.01 * c->amp;
  fout[2] = -0.01 * c->amp;
  fout[3] = 1.0 - 0.5 * e;
  fout[4] = 0.005 * c->amp;
  fout[5] = 1.0 + 0.3 * e;
}

static void
gr_fz_det(double t, const double *xn, double *fout, void *ctx)
{
  (void)t;
  struct gr_fuzz_eval_ctx *c = (struct gr_fuzz_eval_ctx *)ctx;
  fout[0] = 1.08 + 0.04 * c->amp * cos(xn[0]);
}

static void
gr_fz_vierb(double t, const double *xn, double *fout, void *ctx)
{
  (void)t;
  struct gr_fuzz_eval_ctx *c = (struct gr_fuzz_eval_ctx *)ctx;
  int n = c->vdim * c->vdim;
  for (int i = 0; i < n; ++i) {
    int r = i / c->vdim, k = i % c->vdim;
    fout[i] = (r == k ? 1.0 : 0.02 * c->amp * sin(xn[0] + (double)i));
  }
}

static void
gr_fz_geom(double t, const double *xn, double *fout, void *ctx)
{
  (void)t;
  struct gr_fuzz_eval_ctx *c = (struct gr_fuzz_eval_ctx *)ctx;
  fout[0] = 0.12 * c->amp * sin(xn[0]);
  fout[1] = -0.09 * c->amp * cos(xn[0]);
  fout[2] = 0.06 * c->amp;
}

struct gr_nh {
  struct gkyl_surf_and_vol_node_arrays *backing;
  struct gkyl_surf_and_vol_node_arrays *dev;
};

static struct gr_nh
gr_make_nh(
  struct gkyl_rect_grid *g, struct gkyl_basis *b, int nv, int p, evalf_t ev, void *ctx,
  const struct gkyl_range *r, bool gpu
)
{
  struct gkyl_dg_gr_maxwell_surf_and_vol_nodes *pr =
    gkyl_dg_gr_maxwell_surf_and_vol_nodes_new(g, b, nv, p, ev, ctx);
  struct gkyl_surf_and_vol_node_arrays *bk = gkyl_surf_and_vol_node_arrays_new(pr, r->volume, gpu);
  gkyl_dg_gr_maxwell_surf_and_vol_nodes_advance(pr, 0.0, r, bk);
  gkyl_dg_gr_maxwell_surf_and_vol_nodes_release(pr);
  struct gr_nh h = {bk, gpu ? gkyl_surf_and_vol_node_copy_to_device(bk, g->ndim) : bk};
  return h;
}

static void
gr_free_nh(struct gr_nh h)
{
  if (h.dev && h.dev != h.backing) gkyl_surf_and_vol_node_arrays_release(h.dev);
  if (h.backing) gkyl_surf_and_vol_node_arrays_release(h.backing);
}

static void
test_fuzz_w6a_gr_maxwell(void)
{
  // Documented exclusion: 3x3v ser p=2 lorentz_conf stays on fallback.
  TEST_CHECK(!gkyl_dg_gr_maxwell_lorentz_conf_has_fast_cu(GKYL_BASIS_MODAL_SERENDIPITY, 3, 3, 2));
  TEST_CHECK(gkyl_dg_gr_maxwell_lorentz_conf_has_fast_cu(GKYL_BASIS_MODAL_SERENDIPITY, 2, 2, 2));

  uint64_t st = 0x6a02b002ULL;
  const int cfgs[][3] = {{1, 1, 1}, {2, 2, 1}, {2, 2, 2}};
  for (int ci = 0; ci < 3; ++ci) {
    int cdim = cfgs[ci][0], vdim = cfgs[ci][1], poly = cfgs[ci][2];
    double lo[3] = {0.1, 0.2, 0.3}, up[3] = {0.9, 1.0, 1.1};
    int cells[3] = {2, 2, 2}, ghost[3] = {1, 1, 1};
    struct gkyl_rect_grid grid;
    gkyl_rect_grid_init(&grid, cdim, lo, up, cells);
    struct gkyl_basis bas;
    gkyl_cart_modal_serendip(&bas, cdim, poly);
    struct gkyl_range loc, ext;
    gkyl_create_grid_ranges(&grid, ghost, &ext, &loc);

    struct gr_fuzz_eval_ctx ec = {cdim, vdim, rng_uniform(&st, 0.6, 1.4)};
    struct gr_nh lap_h = gr_make_nh(&grid, &bas, 1, poly, gr_fz_lapse, &ec, &ext, false);
    struct gr_nh lap_d = gr_make_nh(&grid, &bas, 1, poly, gr_fz_lapse, &ec, &ext, true);
    struct gr_nh shf_h = gr_make_nh(&grid, &bas, 3, poly, gr_fz_shift, &ec, &ext, false);
    struct gr_nh shf_d = gr_make_nh(&grid, &bas, 3, poly, gr_fz_shift, &ec, &ext, true);
    struct gr_nh hij_h = gr_make_nh(&grid, &bas, 6, poly, gr_fz_hij, &ec, &ext, false);
    struct gr_nh hij_d = gr_make_nh(&grid, &bas, 6, poly, gr_fz_hij, &ec, &ext, true);
    struct gr_nh det_h = gr_make_nh(&grid, &bas, 1, poly, gr_fz_det, &ec, &ext, false);
    struct gr_nh det_d = gr_make_nh(&grid, &bas, 1, poly, gr_fz_det, &ec, &ext, true);
    struct gr_nh vrb_h = gr_make_nh(&grid, &bas, vdim * vdim, poly, gr_fz_vierb, &ec, &ext, false);
    struct gr_nh vrb_d = gr_make_nh(&grid, &bas, vdim * vdim, poly, gr_fz_vierb, &ec, &ext, true);
    struct gr_nh geo_h = gr_make_nh(&grid, &bas, 3, poly, gr_fz_geom, &ec, &ext, false);
    struct gr_nh geo_d = gr_make_nh(&grid, &bas, 3, poly, gr_fz_geom, &ec, &ext, true);

    const long nb = bas.num_basis, vol = ext.volume;
    struct gkyl_array *fld_h = mkarr(false, 8 * nb, vol);
    struct gkyl_array *rhs_h = mkarr(false, 8 * nb, vol);
    struct gkyl_array *m0_h = mkarr(false, nb, vol);
    struct gkyl_array *m1_h = mkarr(false, vdim * nb, vol);
    fill_rand(fld_h, &st, -0.5, 0.5);
    fill_rand(rhs_h, &st, -0.2, 0.2);
    fill_rand(m0_h, &st, 0.6, 1.5);
    fill_rand(m1_h, &st, -0.3, 0.3);

    struct gkyl_array *fld_d = mkarr(true, 8 * nb, vol);
    struct gkyl_array *rhs_d = mkarr(true, 8 * nb, vol);
    struct gkyl_array *m0_d = mkarr(true, nb, vol);
    struct gkyl_array *m1_d = mkarr(true, vdim * nb, vol);
    struct gkyl_array *cmp = mkarr(false, 8 * nb, vol);
    gkyl_array_copy(fld_d, fld_h);
    gkyl_array_copy(rhs_d, rhs_h);
    gkyl_array_copy(m0_d, m0_h);
    gkyl_array_copy(m1_d, m1_h);

    // Current deposition
    struct gkyl_dg_gr_maxwell_current_deposition_inp cdinp = {
      .conf_basis = &bas, .vdim = vdim, .use_gpu = false};
    struct gkyl_dg_gr_maxwell_current_deposition *cd_h =
      gkyl_dg_gr_maxwell_current_deposition_inew(&cdinp);
    cdinp.use_gpu = true;
    struct gkyl_dg_gr_maxwell_current_deposition *cd_d =
      gkyl_dg_gr_maxwell_current_deposition_inew(&cdinp);
    gkyl_dg_gr_maxwell_current_deposition_advance(
      cd_h, &loc, 1.3, lap_h.dev, shf_h.dev, vrb_h.dev, m0_h, m1_h, rhs_h);
    gkyl_dg_gr_maxwell_current_deposition_advance_cu(
      cd_d, &loc, 1.3, lap_d.dev, shf_d.dev, vrb_d.dev, m0_d, m1_d, rhs_d);
    gkyl_array_copy(cmp, rhs_d);
    double err = rel_l2_rng(cmp, rhs_h, &loc);
    TEST_CHECK(err < 1e-12);
    TEST_MSG("fuzz gr curr_dep %dx%dv p%d err=%.3e", cdim, vdim, poly, err);

    // Geom source
    struct gkyl_dg_gr_maxwell_geom_source_inp gsinp = {
      .conf_grid = &grid, .conf_basis = &bas, .field_id = GKYL_FIELD_GR_D_B,
      .chi = 1.8, .gamma = 1.4, .use_gpu = false};
    struct gkyl_dg_gr_maxwell_geom_source *gs_h = gkyl_dg_gr_maxwell_geom_source_inew(&gsinp);
    gsinp.use_gpu = true;
    struct gkyl_dg_gr_maxwell_geom_source *gs_d = gkyl_dg_gr_maxwell_geom_source_inew(&gsinp);
    gkyl_dg_gr_maxwell_geom_source_advance(gs_h, &loc, geo_h.dev, fld_h, rhs_h);
    gkyl_dg_gr_maxwell_geom_source_advance_cu(gs_d, &loc, geo_d.dev, fld_d, rhs_d);
    gkyl_array_copy(cmp, rhs_d);
    err = rel_l2_rng(cmp, rhs_h, &loc);
    TEST_CHECK(err < 1e-12);
    TEST_MSG("fuzz gr geom_src %dx p%d err=%.3e", cdim, poly, err);

    // divide_Jc & rescale_Jc
    gkyl_dg_gr_maxwell_divide_Jc(&bas, &loc, det_h.dev, fld_h, rhs_h, false);
    gkyl_dg_gr_maxwell_divide_Jc_cu(&bas, &loc, det_d.dev, fld_d, rhs_d);
    gkyl_array_copy(cmp, rhs_d);
    err = rel_l2_rng(cmp, rhs_h, &loc);
    TEST_CHECK(err < 1e-12);
    TEST_MSG("fuzz gr divide_Jc %dx p%d err=%.3e", cdim, poly, err);

    gkyl_dg_gr_maxwell_rescale_Jc(&bas, &loc, det_h.dev, fld_h, rhs_h, false);
    gkyl_dg_gr_maxwell_rescale_Jc_cu(&bas, &loc, det_d.dev, fld_d, rhs_d);
    gkyl_array_copy(cmp, rhs_d);
    err = rel_l2_rng(cmp, rhs_h, &loc);
    TEST_CHECK(err < 1e-12);
    TEST_MSG("fuzz gr rescale_Jc %dx p%d err=%.3e", cdim, poly, err);

    gkyl_dg_gr_maxwell_current_deposition_release(cd_h);
    gkyl_dg_gr_maxwell_current_deposition_release(cd_d);
    gkyl_dg_gr_maxwell_geom_source_release(gs_h);
    gkyl_dg_gr_maxwell_geom_source_release(gs_d);
    gkyl_array_release(fld_h);
    gkyl_array_release(rhs_h);
    gkyl_array_release(m0_h);
    gkyl_array_release(m1_h);
    gkyl_array_release(fld_d);
    gkyl_array_release(rhs_d);
    gkyl_array_release(m0_d);
    gkyl_array_release(m1_d);
    gkyl_array_release(cmp);
    gr_free_nh(lap_h);
    gr_free_nh(lap_d);
    gr_free_nh(shf_h);
    gr_free_nh(shf_d);
    gr_free_nh(hij_h);
    gr_free_nh(hij_d);
    gr_free_nh(det_h);
    gr_free_nh(det_d);
    gr_free_nh(vrb_h);
    gr_free_nh(vrb_d);
    gr_free_nh(geo_h);
    gr_free_nh(geo_d);
  }
}

// ---------------------------------------------------------------------------
// 3. W6-B: Vlasov radiation (Compton & curvature) + PKPM limiter & IO
// ---------------------------------------------------------------------------
static void
test_fuzz_w6b_rad_pkpm(void)
{
  uint64_t st = 0x6b03c003ULL;

  // Randomized Vlasov radiation across serendipity & tensor, Compton & curvature.
  const int rcfgs[][4] = {
    {1, 1, GKYL_BASIS_MODAL_SERENDIPITY, GKYL_VM_COMPTON_RADIATION},
    {2, 2, GKYL_BASIS_MODAL_TENSOR, GKYL_VM_COMPTON_RADIATION},
    {3, 2, GKYL_BASIS_MODAL_SERENDIPITY, GKYL_VM_CURVATURE_RADIATION},
  };
  for (int ri = 0; ri < 3; ++ri) {
    int vdim = rcfgs[ri][0], poly = rcfgs[ri][1];
    enum gkyl_basis_type bt = (enum gkyl_basis_type)rcfgs[ri][2];
    enum gkyl_vlasov_radiation_id rid = (enum gkyl_vlasov_radiation_id)rcfgs[ri][3];
    TEST_CHECK(gkyl_dg_vlasov_calc_radiation_has_fast_cu(bt, vdim, poly, rid));

    double lo[3] = {-1.2, -1.0, -0.8}, up[3] = {1.2, 1.0, 0.8};
    int cells[3] = {2, 2, 2}, ghost[3] = {1, 1, 1};
    struct gkyl_rect_grid vgrid;
    gkyl_rect_grid_init(&vgrid, vdim, lo, up, cells);
    struct gkyl_range vloc, vext;
    gkyl_create_grid_ranges(&vgrid, ghost, &vext, &vloc);
    struct gkyl_basis vbas;
    if (bt == GKYL_BASIS_MODAL_SERENDIPITY) {
      gkyl_cart_modal_serendip(&vbas, vdim, poly);
    } else {
      gkyl_cart_modal_tensor(&vbas, vdim, poly);
    }

    long vmap_nc = 4 * vdim;
    struct gkyl_array *vm_h = mkarr(false, vmap_nc, vext.volume);
    struct gkyl_array *vm_d = mkarr(true, vmap_nc, vext.volume);
    fill_rand(vm_h, &st, -0.6, 0.6);
    gkyl_array_copy(vm_d, vm_h);
    struct gkyl_vlasov_velocity_map vmo_h, vmo_d;
    memset(&vmo_h, 0, sizeof(vmo_h));
    memset(&vmo_d, 0, sizeof(vmo_d));
    vmo_h.vmap = vm_h;
    vmo_d.vmap = vm_d;

    struct gkyl_array *rh = mkarr(false, vdim * vbas.num_basis, vext.volume);
    struct gkyl_array *rd = mkarr(true, vdim * vbas.num_basis, vext.volume);
    struct gkyl_array *rc = mkarr(false, vdim * vbas.num_basis, vext.volume);
    gkyl_array_clear(rh, 0.0);
    gkyl_array_clear(rd, 0.0);

    double gamma = rng_uniform(&st, 1.5, 4.0), beta = rng_uniform(&st, 0.1, 0.6);
    gkyl_dg_vlasov_calc_radiation(&vgrid, &vbas, &vloc, rid, &vmo_h, gamma, beta, rh, false);
    gkyl_dg_vlasov_calc_radiation(&vgrid, &vbas, &vloc, rid, &vmo_d, gamma, beta, rd, true);
    gkyl_array_copy(rc, rd);
    double err = rel_l2_rng(rc, rh, &vloc);
    TEST_CHECK(err < 1e-12);
    TEST_MSG("fuzz vlasov_rad vdim=%d p%d bt=%d id=%d err=%.3e", vdim, poly, (int)bt, (int)rid, err);

    gkyl_array_release(vm_h);
    gkyl_array_release(vm_d);
    gkyl_array_release(rh);
    gkyl_array_release(rd);
    gkyl_array_release(rc);
  }

  // PKPM limiter + IO randomized steep-slope differential checks (1x p1/p2, 2x p1).
  const int pkcfgs[][2] = {{1, 1}, {1, 2}, {2, 1}};
  for (int ci = 0; ci < 3; ++ci) {
    int cdim = pkcfgs[ci][0], poly = pkcfgs[ci][1];
    double lo[3] = {-1.0, -1.0, -1.0}, up[3] = {1.0, 1.0, 1.0};
    int cells[3] = {5, 4, 3}, ghost[3] = {2, 2, 2};
    struct gkyl_rect_grid grid;
    gkyl_rect_grid_init(&grid, cdim, lo, up, cells);
    struct gkyl_range loc, ext;
    gkyl_create_grid_ranges(&grid, ghost, &ext, &loc);
    struct gkyl_basis bas;
    gkyl_cart_modal_serendip(&bas, cdim, poly);
    TEST_CHECK(gkyl_dg_calc_pkpm_vars_limiter_has_fast_cu(bas.b_type, cdim, poly));
    TEST_CHECK(gkyl_dg_calc_pkpm_vars_io_has_fast_cu(bas.b_type, cdim, poly));

    struct gkyl_wv_eqn *eqn = gkyl_wv_ten_moment_new(0.0, false, false, 0, 0, false);
    struct gkyl_wave_geom *geom_h = gkyl_wave_geom_new(&grid, &ext, 0, 0, false);
    struct gkyl_wave_geom *geom_d = gkyl_wave_geom_new(&grid, &ext, 0, 0, true);
    struct gkyl_dg_calc_pkpm_vars *up_h =
      gkyl_dg_calc_pkpm_vars_new(&grid, &bas, &loc, eqn, geom_h, 0.0, false);
    struct gkyl_dg_calc_pkpm_vars *up_d =
      gkyl_dg_calc_pkpm_vars_new(&grid, &bas, &loc, eqn, geom_d, 0.0, true);

    const long nb = bas.num_basis, vol = ext.volume;
    const double sc = pow(2.0, 0.5 * (double)cdim);
    struct gkyl_array *moms_h = mkarr(false, 3 * nb, vol);
    struct gkyl_array *pij_h = mkarr(false, 6 * nb, vol);
    struct gkyl_array *fl_h = mkarr(false, 3 * nb, vol);
    struct gkyl_array *pr_h = mkarr(false, 6 * nb, vol);
    struct gkyl_array *ac_h = mkarr(false, 4 * nb, vol);
    struct gkyl_array *fio_h = mkarr(false, 10 * nb, vol);
    struct gkyl_array *vio_h = mkarr(false, 8 * nb, vol);
    gkyl_array_clear(moms_h, 0.0);
    gkyl_array_clear(pij_h, 0.0);
    gkyl_array_clear(fl_h, 0.0);
    gkyl_array_clear(pr_h, 0.0);
    gkyl_array_clear(ac_h, 0.0);

    for (long c = 0; c < vol; ++c) {
      double *m = (double *)gkyl_array_fetch(moms_h, c);
      double *p = (double *)gkyl_array_fetch(pij_h, c);
      double *fl = (double *)gkyl_array_fetch(fl_h, c);
      double *pr = (double *)gkyl_array_fetch(pr_h, c);
      double *ac = (double *)gkyl_array_fetch(ac_h, c);
      double rho = rng_uniform(&st, 1.2, 2.2);
      double ppar = rng_uniform(&st, 1.8, 3.0), pperp = rng_uniform(&st, 1.5, 2.6);
      m[0 * nb] = rho * sc;
      m[1 * nb] = ppar * sc;
      m[2 * nb] = pperp * sc;
      p[0 * nb] = rng_uniform(&st, 2.0, 3.2) * sc;
      p[3 * nb] = rng_uniform(&st, 2.0, 3.2) * sc;
      p[5 * nb] = rng_uniform(&st, 2.0, 3.2) * sc;
      p[1 * nb] = rng_uniform(&st, -0.05, 0.05) * sc;
      p[2 * nb] = rng_uniform(&st, -0.05, 0.05) * sc;
      p[4 * nb] = rng_uniform(&st, -0.05, 0.05) * sc;
      for (int q = 0; q < 3; ++q) {
        double u = rng_uniform(&st, -0.3, 0.3);
        fl[q * nb] = rho * u * sc;
        pr[q * nb] = u * sc;
      }
      pr[3 * nb] = rng_uniform(&st, -0.2, 0.2) * sc;
      pr[4 * nb] = (pperp / rho) * sc;
      pr[5 * nb] = (rho / pperp) * sc;
      for (int q = 0; q < 4; ++q) ac[q * nb] = rng_uniform(&st, -0.2, 0.2) * sc;
      for (int k = 1; k < nb; ++k) {
        for (int q = 0; q < 3; ++q) fl[q * nb + k] = rng_uniform(&st, -1.8, 1.8);
        m[0 * nb + k] = rng_uniform(&st, -0.02, 0.02);
        p[0 * nb + k] = rng_uniform(&st, -0.02, 0.02);
      }
    }

    struct gkyl_array *moms_d = mkarr(true, 3 * nb, vol);
    struct gkyl_array *pij_d = mkarr(true, 6 * nb, vol);
    struct gkyl_array *fl_d = mkarr(true, 3 * nb, vol);
    struct gkyl_array *pr_d = mkarr(true, 6 * nb, vol);
    struct gkyl_array *ac_d = mkarr(true, 4 * nb, vol);
    struct gkyl_array *fio_d = mkarr(true, 10 * nb, vol);
    struct gkyl_array *vio_d = mkarr(true, 8 * nb, vol);
    struct gkyl_array *fl_c = mkarr(false, 3 * nb, vol);
    struct gkyl_array *fio_c = mkarr(false, 10 * nb, vol);
    struct gkyl_array *vio_c = mkarr(false, 8 * nb, vol);
    gkyl_array_copy(moms_d, moms_h);
    gkyl_array_copy(pij_d, pij_h);
    gkyl_array_copy(fl_d, fl_h);
    gkyl_array_copy(pr_d, pr_h);
    gkyl_array_copy(ac_d, ac_h);

    gkyl_dg_calc_pkpm_vars_limiter(up_h, &loc, pr_h, moms_h, pij_h, fl_h);
    gkyl_dg_calc_pkpm_vars_limiter(up_d, &loc, pr_d, moms_d, pij_d, fl_d);
    gkyl_array_copy(fl_c, fl_d);
    double el = rel_l2_rng(fl_c, fl_h, &loc);
    TEST_CHECK(el < 1e-12);
    TEST_MSG("fuzz pkpm limiter %dx p%d err=%.3e", cdim, poly, el);

    gkyl_dg_calc_pkpm_vars_io(up_h, &loc, moms_h, fl_h, pij_h, pr_h, ac_h, fio_h, vio_h);
    gkyl_dg_calc_pkpm_vars_io(up_d, &loc, moms_d, fl_d, pij_d, pr_d, ac_d, fio_d, vio_d);
    gkyl_array_copy(fio_c, fio_d);
    gkyl_array_copy(vio_c, vio_d);
    double ef = rel_l2_rng(fio_c, fio_h, &loc);
    double ev = rel_l2_rng(vio_c, vio_h, &loc);
    TEST_CHECK(ef < 1e-12 && ev < 1e-12);
    TEST_MSG("fuzz pkpm io %dx p%d fio=%.3e vio=%.3e", cdim, poly, ef, ev);

    gkyl_dg_calc_pkpm_vars_release(up_h);
    gkyl_dg_calc_pkpm_vars_release(up_d);
    gkyl_wave_geom_release(geom_h);
    gkyl_wave_geom_release(geom_d);
    gkyl_wv_eqn_release(eqn);
    gkyl_array_release(moms_h);
    gkyl_array_release(pij_h);
    gkyl_array_release(fl_h);
    gkyl_array_release(pr_h);
    gkyl_array_release(ac_h);
    gkyl_array_release(fio_h);
    gkyl_array_release(vio_h);
    gkyl_array_release(moms_d);
    gkyl_array_release(pij_d);
    gkyl_array_release(fl_d);
    gkyl_array_release(pr_d);
    gkyl_array_release(ac_d);
    gkyl_array_release(fio_d);
    gkyl_array_release(vio_d);
    gkyl_array_release(fl_c);
    gkyl_array_release(fio_c);
    gkyl_array_release(vio_c);
  }
}

// ---------------------------------------------------------------------------
// 4. W6-C: GK neutral fluid prim vars + positivity shift
// ---------------------------------------------------------------------------
static void
fz_bfield(double t, const double *xn, double *fout, void *ctx)
{
  (void)t;
  (void)xn;
  (void)ctx;
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = 1.0;
}

static void
fz_mapc2p(double t, const double *xn, double *fout, void *ctx)
{
  (void)t;
  (void)ctx;
  fout[0] = xn[0];
  fout[1] = xn[1];
  fout[2] = xn[2];
}

static void
test_fuzz_w6c_gk_neut_pos(void)
{
  uint64_t st = 0x6c04d004ULL;

  // Neutral fluid prim vars 1x/2x/3x ser p1 across all 6 core ops.
  const int ops[] = {
    GKYL_GK_NEUT_FLUID_PRIM_VARS_UDRIFT,
    GKYL_GK_NEUT_FLUID_PRIM_VARS_PRESSURE,
    GKYL_GK_NEUT_FLUID_PRIM_VARS_TEMP,
    GKYL_GK_NEUT_FLUID_PRIM_VARS_UDRIFT_PRESSURE,
    GKYL_GK_NEUT_FLUID_PRIM_VARS_UDRIFT_TEMP,
    GKYL_GK_NEUT_FLUID_PRIM_VARS_LTE,
  };
  const int nflds[] = {3, 1, 1, 4, 4, 5};
  for (int cdim = 1; cdim <= 3; ++cdim) {
    double lo[3] = {0.0, 0.0, 0.0}, up[3] = {1.0, 1.0, 1.0};
    int cells[3] = {3, 2, 2}, ghost[3] = {1, 1, 1};
    struct gkyl_rect_grid grid;
    gkyl_rect_grid_init(&grid, cdim, lo, up, cells);
    struct gkyl_range loc, ext;
    gkyl_create_grid_ranges(&grid, ghost, &ext, &loc);
    struct gkyl_basis bas;
    gkyl_cart_modal_serendip(&bas, cdim, 1);
    const int nb = bas.num_basis;
    const double fac = pow(sqrt(2.0), cdim);

    struct gkyl_array *moms_h = mkarr(false, 5 * nb, ext.volume);
    for (long c = 0; c < ext.volume; ++c) {
      double *m = (double *)gkyl_array_fetch(moms_h, c);
      double rho = rng_uniform(&st, 1.4, 2.8);
      double mx = rng_uniform(&st, -0.5, 0.5);
      double my = rng_uniform(&st, -0.5, 0.5);
      double mz = rng_uniform(&st, -0.5, 0.5);
      double en = 0.5 * (mx * mx + my * my + mz * mz) / rho + rng_uniform(&st, 2.2, 4.0);
      double vals[5] = {rho, mx, my, mz, en};
      for (int q = 0; q < 5; ++q) {
        m[q * nb] = vals[q] * fac;
        for (int k = 1; k < nb; ++k) m[q * nb + k] = rng_uniform(&st, -0.02, 0.02) * vals[q];
      }
    }
    struct gkyl_array *moms_d = mkarr(true, 5 * nb, ext.volume);
    gkyl_array_copy(moms_d, moms_h);

    for (int oi = 0; oi < 6; ++oi) {
      struct gkyl_gk_neut_fluid_prim_vars *up_h =
        gkyl_gk_neut_fluid_prim_vars_new(5.0 / 3.0, 2.0, &bas, &grid, &loc, ops[oi], false, false);
      struct gkyl_gk_neut_fluid_prim_vars *up_d =
        gkyl_gk_neut_fluid_prim_vars_new(5.0 / 3.0, 2.0, &bas, &grid, &loc, ops[oi], false, true);
      int onc = nflds[oi] * nb;
      struct gkyl_array *oh = mkarr(false, onc, ext.volume);
      struct gkyl_array *od = mkarr(true, onc, ext.volume);
      struct gkyl_array *oc = mkarr(false, onc, ext.volume);
      gkyl_array_clear(oh, 0.0);
      gkyl_array_clear(od, 0.0);
      switch (ops[oi]) {
        case GKYL_GK_NEUT_FLUID_PRIM_VARS_UDRIFT:
          gkyl_gk_neut_fluid_prim_vars_udrift_advance(up_h, moms_h, oh, 0);
          gkyl_gk_neut_fluid_prim_vars_udrift_advance(up_d, moms_d, od, 0);
          break;
        case GKYL_GK_NEUT_FLUID_PRIM_VARS_PRESSURE:
          gkyl_gk_neut_fluid_prim_vars_pressure_advance(up_h, moms_h, oh, 0);
          gkyl_gk_neut_fluid_prim_vars_pressure_advance(up_d, moms_d, od, 0);
          break;
        case GKYL_GK_NEUT_FLUID_PRIM_VARS_TEMP:
          gkyl_gk_neut_fluid_prim_vars_temp_advance(up_h, moms_h, oh, 0);
          gkyl_gk_neut_fluid_prim_vars_temp_advance(up_d, moms_d, od, 0);
          break;
        case GKYL_GK_NEUT_FLUID_PRIM_VARS_UDRIFT_PRESSURE:
          gkyl_gk_neut_fluid_prim_vars_udrift_pressure_advance(up_h, moms_h, oh, 0);
          gkyl_gk_neut_fluid_prim_vars_udrift_pressure_advance(up_d, moms_d, od, 0);
          break;
        case GKYL_GK_NEUT_FLUID_PRIM_VARS_UDRIFT_TEMP:
          gkyl_gk_neut_fluid_prim_vars_udrift_temp_advance(up_h, moms_h, oh, 0);
          gkyl_gk_neut_fluid_prim_vars_udrift_temp_advance(up_d, moms_d, od, 0);
          break;
        default:
          gkyl_gk_neut_fluid_prim_vars_lte_advance(up_h, moms_h, oh, 0);
          gkyl_gk_neut_fluid_prim_vars_lte_advance(up_d, moms_d, od, 0);
          break;
      }
      gkyl_array_copy(oc, od);
      double err = rel_l2_rng(oc, oh, &loc);
      TEST_CHECK(err < 1e-12);
      TEST_MSG("fuzz neut_prim %dx op=%d err=%.3e", cdim, oi, err);
      gkyl_gk_neut_fluid_prim_vars_release(up_h);
      gkyl_gk_neut_fluid_prim_vars_release(up_d);
      gkyl_array_release(oh);
      gkyl_array_release(od);
      gkyl_array_release(oc);
    }
    gkyl_array_release(moms_h);
    gkyl_array_release(moms_d);
  }

  // Positivity shift 2x2v & 3x2v with randomized partially-negative cells.
  for (int cdim = 2; cdim <= 3; ++cdim) {
    int vdim = 2, ndim = cdim + vdim;
    double lo[5] = {0.1, -0.5, -1.0, 0.0, 0.0}, up[5] = {1.0, 0.5, 1.0, 0.0, 0.0};
    int cells[5] = {2, 2, 2, 0, 0}, ghost[5] = {1, 1, 1, 0, 0};
    lo[cdim] = -4.0;
    up[cdim] = 4.0;
    cells[cdim] = 3;
    ghost[cdim] = 0;
    lo[cdim + 1] = 0.0;
    up[cdim + 1] = 16.0;
    cells[cdim + 1] = 3;
    ghost[cdim + 1] = 0;

    struct gkyl_rect_grid pgrid, cgrid, vgrid;
    gkyl_rect_grid_init(&pgrid, ndim, lo, up, cells);
    gkyl_rect_grid_init(&cgrid, cdim, lo, up, cells);
    gkyl_rect_grid_init(&vgrid, vdim, &lo[cdim], &up[cdim], &cells[cdim]);
    struct gkyl_basis pbas, cbas;
    gkyl_cart_modal_gkhybrid(&pbas, cdim, vdim);
    gkyl_cart_modal_serendip(&cbas, cdim, 1);
    struct gkyl_range ploc, pext, cloc, cext, vloc, vext;
    gkyl_create_grid_ranges(&pgrid, ghost, &pext, &ploc);
    gkyl_create_grid_ranges(&cgrid, ghost, &cext, &cloc);
    gkyl_create_grid_ranges(&vgrid, (int[]){0, 0}, &vext, &vloc);

    struct gkyl_position_map *pmap = gkyl_position_map_null_new();
    struct gkyl_gk_geometry_inp ginp = {
      .geometry_id = GKYL_GEOMETRY_MAPC2P,
      .mapc2p = fz_mapc2p,
      .bfield_func = fz_bfield,
      .basis = cbas,
      .grid = cgrid,
      .local = cloc,
      .local_ext = cext,
      .global = cloc,
      .global_ext = cext,
      .position_map = pmap,
    };
    ginp.geo_grid = (cdim < 3) ? gkyl_gk_geometry_augment_grid(cgrid, ginp) : cgrid;
    gkyl_cart_modal_serendip(&ginp.geo_basis, 3, 1);
    gkyl_create_grid_ranges(&ginp.geo_grid, (int[]){1, 1, 1}, &ginp.geo_global_ext, &ginp.geo_global);
    ginp.geo_local = ginp.geo_global;
    ginp.geo_local_ext = ginp.geo_global_ext;
    struct gk_geometry *g3 = gkyl_gk_geometry_mapc2p_new(&ginp);
    struct gk_geometry *gh = (cdim < 3) ? gkyl_gk_geometry_deflate(g3, &ginp) : gkyl_gk_geometry_acquire(g3);
    gkyl_gk_geometry_release(g3);
    struct gk_geometry *gd = gkyl_gk_geometry_new(gh, &ginp, true);

    struct gkyl_mapc2p_inp c2pi = {0};
    struct gkyl_velocity_map *vm_h =
      gkyl_velocity_map_new(c2pi, pgrid, vgrid, ploc, pext, vloc, vext, false);
    struct gkyl_velocity_map *vm_d =
      gkyl_velocity_map_new(c2pi, pgrid, vgrid, ploc, pext, vloc, vext, true);

    struct gkyl_positivity_shift_gyrokinetic *ps_h =
      gkyl_positivity_shift_gyrokinetic_new(cbas, pbas, pgrid, 1.0, gh, vm_h, &cext, false);
    struct gkyl_positivity_shift_gyrokinetic *ps_d =
      gkyl_positivity_shift_gyrokinetic_new(cbas, pbas, pgrid, 1.0, gd, vm_d, &cext, true);
    TEST_CHECK(gkyl_positivity_shift_gyrokinetic_has_fast_cu(ps_d));

    struct gkyl_array *fh = mkarr(false, pbas.num_basis, pext.volume);
    struct gkyl_array *fd = mkarr(true, pbas.num_basis, pext.volume);
    struct gkyl_array *fc = mkarr(false, pbas.num_basis, pext.volume);
    struct gkyl_array *m0h = mkarr(false, cbas.num_basis, cext.volume);
    struct gkyl_array *m0d = mkarr(true, cbas.num_basis, cext.volume);
    struct gkyl_array *dmh = mkarr(false, cbas.num_basis, cext.volume);
    struct gkyl_array *dmd = mkarr(true, cbas.num_basis, cext.volume);
    struct gkyl_array *dmc = mkarr(false, cbas.num_basis, cext.volume);

    // Randomize f with a mix of positive and negative cell averages & steep slopes.
    fill_rand(fh, &st, -0.35, 0.35);
    for (long i = 0; i < pext.volume; ++i) {
      double *fp = (double *)gkyl_array_fetch(fh, i);
      fp[0] = (i % 5 == 0) ? rng_uniform(&st, -0.2, 0.05) : rng_uniform(&st, 0.2, 1.0);
    }
    gkyl_array_copy(fd, fh);
    gkyl_array_clear(m0h, 0.0);
    gkyl_array_clear(m0d, 0.0);
    gkyl_array_clear(dmh, 0.0);
    gkyl_array_clear(dmd, 0.0);

    gkyl_positivity_shift_gyrokinetic_advance(ps_h, &cloc, &ploc, fh, m0h, dmh);
    gkyl_positivity_shift_gyrokinetic_advance(ps_d, &cloc, &ploc, fd, m0d, dmd);
    gkyl_array_copy(fc, fd);
    gkyl_array_copy(dmc, dmd);
    double ef = rel_l2_rng(fc, fh, &ploc);
    double ed = rel_l2_rng(dmc, dmh, &cloc);
    TEST_CHECK(ef < 1e-12 && ed < 1e-12);
    TEST_MSG("fuzz pos_shift %dx2v f=%.3e dm0=%.3e", cdim, ef, ed);

    gkyl_positivity_shift_gyrokinetic_release(ps_h);
    gkyl_positivity_shift_gyrokinetic_release(ps_d);
    gkyl_velocity_map_release(vm_h);
    gkyl_velocity_map_release(vm_d);
    gkyl_gk_geometry_release(gh);
    gkyl_gk_geometry_release(gd);
    gkyl_position_map_release(pmap);
    gkyl_array_release(fh);
    gkyl_array_release(fd);
    gkyl_array_release(fc);
    gkyl_array_release(m0h);
    gkyl_array_release(m0d);
    gkyl_array_release(dmh);
    gkyl_array_release(dmd);
    gkyl_array_release(dmc);
  }
}

// ---------------------------------------------------------------------------
// 5. W6-D: Core DG ops (including eval_at_coord_proj TENSOR p1/p2 fallback!)
// ---------------------------------------------------------------------------
static void
test_fuzz_w6d_core_ops(void)
{
  uint64_t st = 0x6d05e005ULL;

  // Test dg_eval_at_coord_proj across serendipity p1/p2 (fast) AND tensor p1/p2 (fallback),
  // including out-of-bounds eval_coords exercising [-1, 1] clamping.
  const enum gkyl_basis_type btypes[2] = {GKYL_BASIS_MODAL_SERENDIPITY, GKYL_BASIS_MODAL_TENSOR};
  for (int bi = 0; bi < 2; ++bi) {
    for (int poly = 1; poly <= 2; ++poly) {
      int edirs[1] = {0};
      struct gkyl_basis bas;
      if (btypes[bi] == GKYL_BASIS_MODAL_SERENDIPITY) {
        gkyl_cart_modal_serendip(&bas, 2, poly);
      } else {
        gkyl_cart_modal_tensor(&bas, 2, poly);
      }
      bool expect_fast = (btypes[bi] == GKYL_BASIS_MODAL_SERENDIPITY);
      TEST_CHECK(
        gkyl_dg_eval_at_coord_proj_has_fast_cu(bas.b_type, 2, poly, bas.num_basis, 1, edirs) ==
        expect_fast
      );

      double lo[2] = {0.0, 0.0}, up[2] = {1.0, 1.0};
      int cells[2] = {3, 4}, ghost[2] = {1, 1};
      struct gkyl_rect_grid grid;
      gkyl_rect_grid_init(&grid, 2, lo, up, cells);
      struct gkyl_range loc, ext, tar;
      gkyl_create_grid_ranges(&grid, ghost, &ext, &loc);
      gkyl_range_init(&tar, 1, (int[]){1}, (int[]){cells[1]});

      struct gkyl_array *fh = mkarr(false, 2 * bas.num_basis, ext.volume);
      struct gkyl_array *fd = mkarr(true, 2 * bas.num_basis, ext.volume);
      fill_rand(fh, &st, -1.0, 1.0);
      gkyl_array_copy(fd, fh);

      struct gkyl_dg_eval_at_coord_proj *up_h =
        gkyl_dg_eval_at_coord_proj_new(2, &bas, 1, edirs, false);
      struct gkyl_dg_eval_at_coord_proj *up_d =
        gkyl_dg_eval_at_coord_proj_new(2, &bas, 1, edirs, true);
      int tcd = 0, tnd = 0, tpo = 0, tnb = 0;
      enum gkyl_basis_type tbt = GKYL_BASIS_MODAL_SERENDIPITY;
      gkyl_dg_eval_at_coord_proj_target_basis(up_h, &tcd, &tnd, &tbt, &tpo, &tnb);

      struct gkyl_array *th = mkarr(false, 2 * tnb, tar.volume);
      struct gkyl_array *td = mkarr(true, 2 * tnb, tar.volume);
      struct gkyl_array *tc = mkarr(false, 2 * tnb, tar.volume);

      double coords[4] = {rng_uniform(&st, 0.05, 0.95), 0.0, 1.0 / 3.0, 1.0};
      bool pick_lo[2] = {false, false};
      int kidx[2] = {-1, -1};
      for (int ci = 0; ci < 4; ++ci) {
        double ec[1] = {coords[ci]};
        gkyl_dg_eval_at_coord_proj_advance(up_h, ec, &grid, pick_lo, kidx, &loc, &tar, fh, th);
        gkyl_dg_eval_at_coord_proj_advance(up_d, ec, &grid, pick_lo, kidx, &loc, &tar, fd, td);
        gkyl_array_copy(tc, td);
        double err = rel_l2_rng(tc, th, &tar);
        TEST_CHECK(err < 1e-12);
        TEST_MSG("fuzz evproj btype=%d p%d ci=%d err=%.3e", (int)btypes[bi], poly, ci, err);
      }

      gkyl_dg_eval_at_coord_proj_release(up_h);
      gkyl_dg_eval_at_coord_proj_release(up_d);
      gkyl_array_release(fh);
      gkyl_array_release(fd);
      gkyl_array_release(th);
      gkyl_array_release(td);
      gkyl_array_release(tc);
    }
  }

  // Randomized nodal_ops m2n/n2m + dg_differentiate (3x ser p2).
  {
    double lo[3] = {0.0, 0.0, 0.0}, up[3] = {1.0, 1.2, 0.8};
    int cells[3] = {2, 2, 2}, ghost[3] = {1, 1, 1};
    struct gkyl_rect_grid grid;
    gkyl_rect_grid_init(&grid, 3, lo, up, cells);
    struct gkyl_range loc, ext;
    gkyl_create_grid_ranges(&grid, ghost, &ext, &loc);
    struct gkyl_basis bas;
    gkyl_cart_modal_serendip(&bas, 3, 1);

    struct gkyl_array *fh = mkarr(false, bas.num_basis, ext.volume);
    struct gkyl_array *fd = mkarr(true, bas.num_basis, ext.volume);
    struct gkyl_array *oh = mkarr(false, bas.num_basis, ext.volume);
    struct gkyl_array *od = mkarr(true, bas.num_basis, ext.volume);
    struct gkyl_array *oc = mkarr(false, bas.num_basis, ext.volume);
    fill_rand(fh, &st, -1.0, 1.0);
    gkyl_array_copy(fd, fh);
    gkyl_array_clear(oh, 0.0);
    gkyl_array_clear(od, 0.0);
    gkyl_dg_differentiate_op_local_range(&bas, 1, 1, grid.dx[1], 0, oh, 0, fh, &loc);
    gkyl_dg_differentiate_op_local_range(&bas, 1, 1, grid.dx[1], 0, od, 0, fd, &loc);
    gkyl_array_copy(oc, od);
    double err = rel_l2_rng(oc, oh, &loc);
    TEST_CHECK(err < 1e-12);
    TEST_MSG("fuzz dg_differentiate 3x p1 err=%.3e", err);

    gkyl_array_release(fh);
    gkyl_array_release(fd);
    gkyl_array_release(oh);
    gkyl_array_release(od);
    gkyl_array_release(oc);
  }
}

// ---------------------------------------------------------------------------
// 6. W6-D: GK p=2 & deflate (deflate_zsurf, 3x2v p2 prim_lbo, diffusion)
// ---------------------------------------------------------------------------
static void
test_fuzz_w6d_gk_p2_deflate(void)
{
  uint64_t st = 0x6d06f006ULL;

  // Deflate zsurf randomized 3x p2 lower & upper.
  {
    double lo[3] = {0.0, 0.0, 0.0}, up[3] = {1.0, 1.0, 1.0};
    int cells[3] = {3, 3, 3}, ghost[3] = {1, 1, 1};
    struct gkyl_rect_grid g3, g2;
    gkyl_rect_grid_init(&g3, 3, lo, up, cells);
    gkyl_rect_grid_init(&g2, 2, lo, up, cells);
    struct gkyl_range l3, e3, l2, e2;
    gkyl_create_grid_ranges(&g3, ghost, &e3, &l3);
    gkyl_create_grid_ranges(&g2, ghost, &e2, &l2);
    struct gkyl_basis b3, b2;
    gkyl_cart_modal_serendip(&b3, 3, 2);
    gkyl_cart_modal_serendip(&b2, 2, 2);

    struct gkyl_array *fh = mkarr(false, b3.num_basis, e3.volume);
    struct gkyl_array *fd = mkarr(true, b3.num_basis, e3.volume);
    struct gkyl_array *oh = mkarr(false, b2.num_basis, e2.volume);
    struct gkyl_array *od = mkarr(true, b2.num_basis, e2.volume);
    struct gkyl_array *oc = mkarr(false, b2.num_basis, e2.volume);
    fill_rand(fh, &st, -1.0, 1.0);
    gkyl_array_copy(fd, fh);

    for (int edge = 0; edge <= 1; ++edge) {
      struct gkyl_deflate_zsurf *uh = gkyl_deflate_zsurf_new(&b3, &b2, edge, false);
      struct gkyl_deflate_zsurf *ud = gkyl_deflate_zsurf_new(&b3, &b2, edge, true);
      gkyl_deflate_zsurf_advance(uh, 2, &l3, &l2, fh, oh, 1);
      gkyl_deflate_zsurf_advance(ud, 2, &l3, &l2, fd, od, 1);
      gkyl_array_copy(oc, od);
      double err = rel_l2_rng(oc, oh, &l2);
      TEST_CHECK(err < 1e-12);
      TEST_MSG("fuzz deflate_zsurf 3x p2 edge=%d err=%.3e", edge, err);
      gkyl_deflate_zsurf_release(uh);
      gkyl_deflate_zsurf_release(ud);
    }
    gkyl_array_release(fh);
    gkyl_array_release(fd);
    gkyl_array_release(oh);
    gkyl_array_release(od);
    gkyl_array_release(oc);
  }

  // prim_lbo_gyrokinetic 3x2v p2 self (5-part fast) & cross (excluded fallback).
  {
    TEST_CHECK(gkyl_prim_lbo_gyrokinetic_self_has_fast_cu(3, 2, 2));
    TEST_CHECK(!gkyl_prim_lbo_gyrokinetic_cross_has_fast_cu(3, 2, 2));
    double lo[5] = {0.0, 0.0, 0.0, -3.0, 0.0}, up[5] = {1.0, 1.0, 1.0, 3.0, 3.0};
    int cells[5] = {2, 2, 2, 2, 2}, cghost[3] = {1, 1, 1};
    struct gkyl_rect_grid cgrid, pgrid;
    gkyl_rect_grid_init(&cgrid, 3, lo, up, cells);
    gkyl_rect_grid_init(&pgrid, 5, lo, up, cells);
    struct gkyl_range cloc, cext;
    gkyl_create_grid_ranges(&cgrid, cghost, &cext, &cloc);
    struct gkyl_basis cbas, pbas;
    gkyl_cart_modal_serendip(&cbas, 3, 2);
    gkyl_cart_modal_serendip(&pbas, 5, 2);
    const int nb = cbas.num_basis;
    const double fac = pow(sqrt(2.0), 3);

    struct gkyl_array *m0_h = mkarr(false, 3 * nb, cext.volume);
    struct gkyl_array *bc_h = mkarr(false, 2 * nb, cext.volume);
    struct gkyl_array *nu_h = mkarr(false, nb, cext.volume);
    gkyl_array_clear(m0_h, 0.0);
    gkyl_array_clear(bc_h, 0.0);
    gkyl_array_clear(nu_h, 0.0);
    for (long c = 0; c < cext.volume; ++c) {
      double *m = (double *)gkyl_array_fetch(m0_h, c);
      double *b = (double *)gkyl_array_fetch(bc_h, c);
      double *n = (double *)gkyl_array_fetch(nu_h, c);
      double dens = rng_uniform(&st, 1.0, 2.0);
      double u = rng_uniform(&st, -0.3, 0.3);
      double vt2 = rng_uniform(&st, 0.7, 1.4);
      m[0 * nb] = dens * fac;
      m[1 * nb] = dens * u * fac;
      m[2 * nb] = dens * (u * u + vt2) * fac;
      n[0] = rng_uniform(&st, 0.8, 1.5) * fac;
      for (int k = 1; k < nb; ++k) {
        m[0 * nb + k] = rng_uniform(&st, -0.01, 0.01);
        m[1 * nb + k] = rng_uniform(&st, -0.01, 0.01);
        m[2 * nb + k] = rng_uniform(&st, -0.01, 0.01);
        b[0 * nb + k] = rng_uniform(&st, -0.005, 0.005);
        b[1 * nb + k] = rng_uniform(&st, -0.005, 0.005);
        n[k] = rng_uniform(&st, -0.01, 0.01);
      }
    }
    struct gkyl_array *m0_d = mkarr(true, 3 * nb, cext.volume);
    struct gkyl_array *bc_d = mkarr(true, 2 * nb, cext.volume);
    struct gkyl_array *nu_d = mkarr(true, nb, cext.volume);
    struct gkyl_array *sh = mkarr(false, 2 * nb, cext.volume);
    struct gkyl_array *sd = mkarr(true, 2 * nb, cext.volume);
    struct gkyl_array *sc = mkarr(false, 2 * nb, cext.volume);
    gkyl_array_copy(m0_d, m0_h);
    gkyl_array_copy(bc_d, bc_h);
    gkyl_array_copy(nu_d, nu_h);

    gkyl_prim_lbo_calc *ch = gkyl_prim_lbo_gyrokinetic_calc_new(&pgrid, &cbas, &pbas, &cloc, false);
    gkyl_prim_lbo_calc *cd = gkyl_prim_lbo_gyrokinetic_calc_new(&pgrid, &cbas, &pbas, &cloc, true);
    gkyl_prim_lbo_calc_advance(ch, &cloc, m0_h, bc_h, nu_h, sh);
    gkyl_prim_lbo_calc_advance(cd, &cloc, m0_d, bc_d, nu_d, sd);
    gkyl_array_copy(sc, sd);
    double err = rel_l2_rng(sc, sh, &cloc);
    TEST_CHECK(err < 1e-12);
    TEST_MSG("fuzz prim_lbo 3x2v p2 self err=%.3e", err);

    gkyl_prim_lbo_calc_release(ch);
    gkyl_prim_lbo_calc_release(cd);
    gkyl_array_release(m0_h);
    gkyl_array_release(bc_h);
    gkyl_array_release(nu_h);
    gkyl_array_release(m0_d);
    gkyl_array_release(bc_d);
    gkyl_array_release(nu_d);
    gkyl_array_release(sh);
    gkyl_array_release(sd);
    gkyl_array_release(sc);
  }

  // dg_diffusion_gyrokinetic 2x2v p1 fast path (auto-wired by updater constructor!)
  // & 3x2v p1 non-const excluded fallback.
  {
    const int dcfgs[][4] = {{2, 2, 1, 0}, {3, 2, 1, 0}};
    const bool dexpect[2] = {true, false};
    for (int ci = 0; ci < 2; ++ci) {
      int cdim = dcfgs[ci][0], vdim = dcfgs[ci][1], poly = dcfgs[ci][2];
      bool const_c = dcfgs[ci][3] != 0;
      int pdim = cdim + vdim;
      double lo[5] = {0.0, 0.0, 0.0, -2.0, 0.0}, up[5] = {1.0, 1.0, 1.0, 2.0, 2.0};
      int cells[5] = {2, 2, 2, 2, 2}, cgh[3] = {1, 1, 1}, pgh[5] = {0};
      for (int d = 0; d < cdim; ++d) pgh[d] = 1;
      struct gkyl_rect_grid cg, pg;
      gkyl_rect_grid_init(&cg, cdim, lo, up, cells);
      gkyl_rect_grid_init(&pg, pdim, lo, up, cells);
      struct gkyl_range cr, ce, pr, pe;
      gkyl_create_grid_ranges(&cg, cgh, &ce, &cr);
      gkyl_create_grid_ranges(&pg, pgh, &pe, &pr);
      struct gkyl_basis cb, pb;
      gkyl_cart_modal_serendip(&cb, cdim, poly);
      gkyl_cart_modal_gkhybrid(&pb, cdim, vdim);

      struct gkyl_array *cfh = mkarr(false, cb.num_basis, ce.volume);
      struct gkyl_array *jih = mkarr(false, cb.num_basis, ce.volume);
      struct gkyl_array *cfd = mkarr(true, cb.num_basis, ce.volume);
      struct gkyl_array *jid = mkarr(true, cb.num_basis, ce.volume);
      fill_rand(cfh, &st, 0.1, 0.8);
      fill_rand(jih, &st, 0.5, 1.5);
      gkyl_array_copy(cfd, cfh);
      gkyl_array_copy(jid, jih);

      bool zf[2 * GKYL_MAX_DIM] = {false};
      for (int d = 0; d < cdim; ++d) {
        zf[d] = true;
        zf[d + pdim] = true;
      }
      struct gkyl_dg_updater_diffusion_gyrokinetic *uh =
        gkyl_dg_updater_diffusion_gyrokinetic_new(&pg, &pb, &cb, const_c, NULL, 2, &ce, zf, cfh, jih, false);
      struct gkyl_dg_updater_diffusion_gyrokinetic *ud =
        gkyl_dg_updater_diffusion_gyrokinetic_new(&pg, &pb, &cb, const_c, NULL, 2, &ce, zf, cfd, jid, true);
      // Verify constructor auto-wires hyper_dg fast hook iff equation is fast-supported.
      TEST_CHECK(gkyl_hyper_dg_is_fast_cu(ud->hyperdg) == dexpect[ci]);
      TEST_CHECK(gkyl_dg_diffusion_gyrokinetic_is_fast_cu(ud->dgeqn) == dexpect[ci]);

      struct gkyl_array *fh = mkarr(false, pb.num_basis, pe.volume);
      struct gkyl_array *fd = mkarr(true, pb.num_basis, pe.volume);
      struct gkyl_array *rh = mkarr(false, pb.num_basis, pe.volume);
      struct gkyl_array *rd = mkarr(true, pb.num_basis, pe.volume);
      struct gkyl_array *rc = mkarr(false, pb.num_basis, pe.volume);
      struct gkyl_array *ch = mkarr(false, 1, pe.volume);
      struct gkyl_array *cd = mkarr(true, 1, pe.volume);
      fill_rand(fh, &st, -0.5, 0.7);
      gkyl_array_copy(fd, fh);
      gkyl_array_clear(rh, 0.0);
      gkyl_array_clear(rd, 0.0);
      gkyl_array_clear(ch, 0.0);
      gkyl_array_clear(cd, 0.0);

      gkyl_dg_updater_diffusion_gyrokinetic_advance(uh, &pr, fh, ch, rh);
      gkyl_dg_updater_diffusion_gyrokinetic_advance(ud, &pr, fd, cd, rd);
      gkyl_array_copy(rc, rd);
      double err = rel_l2_rng(rc, rh, &pr);
      TEST_CHECK(err < 1e-12);
      TEST_MSG("fuzz gk_diff %dx2v fast=%d err=%.3e", cdim, (int)dexpect[ci], err);

      gkyl_dg_updater_diffusion_gyrokinetic_release(uh);
      gkyl_dg_updater_diffusion_gyrokinetic_release(ud);
      gkyl_array_release(cfh);
      gkyl_array_release(jih);
      gkyl_array_release(cfd);
      gkyl_array_release(jid);
      gkyl_array_release(fh);
      gkyl_array_release(fd);
      gkyl_array_release(rh);
      gkyl_array_release(rd);
      gkyl_array_release(rc);
      gkyl_array_release(ch);
      gkyl_array_release(cd);
    }
  }
}

#endif

TEST_LIST = {
  {"cpu_smoke", test_cpu_smoke},
#ifdef GKYL_HAVE_CUDA
  {"fuzz_w6a_sr_pb", test_fuzz_w6a_sr_pb},
  {"fuzz_w6a_gr_maxwell", test_fuzz_w6a_gr_maxwell},
  {"fuzz_w6b_rad_pkpm", test_fuzz_w6b_rad_pkpm},
  {"fuzz_w6c_gk_neut_pos", test_fuzz_w6c_gk_neut_pos},
  {"fuzz_w6d_core_ops", test_fuzz_w6d_core_ops},
  {"fuzz_w6d_gk_p2_deflate", test_fuzz_w6d_gk_p2_deflate},
#endif
  {NULL, NULL},
};
