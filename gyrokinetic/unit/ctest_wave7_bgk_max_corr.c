// Wave 7 unit & differential test suite:
//   - W7-B: GKHYBRID (1x1v, 1x2v, 2x2v, 3x2v p=1) direct non-RDC BGK collisions fast path
//           (positive activation, negative controls, explicit & implicit parity, cflfreq guard, empty range).
//   - W7-A: Fused 1-CTA-per-cell non-RDC GPU GK Maxwellian / Bi-Maxwellian moment correction
//           (1x2v, 2x2v, 3x2v; npass==1 SMEM & npass>1 multi-pass; divide_jacobgeo false/true;
//            FuseInit=false standalone & FuseInit=true async fused proj+correct; use_last_converged
//            false/true; max_iter=0 & non-convergence; NaN/nonpositive inputs; empty range).

#include <acutest.h>
#include <math.h>
#include <string.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_bgk_collisions.h>
#include <gkyl_bgk_collisions_priv.h>
#include <gkyl_gk_cuda_graph_priv.h>
#include <gkyl_gk_geometry.h>
#include <gkyl_gk_geometry_mapc2p.h>
#include <gkyl_gk_maxwellian_correct.h>
#include <gkyl_gk_maxwellian_correct_priv.h>
#include <gkyl_gk_maxwellian_moments.h>
#include <gkyl_gk_maxwellian_proj_on_basis.h>
#include <gkyl_position_map.h>
#include <gkyl_proj_on_basis.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
#include <gkyl_velocity_map.h>

static bool
host_is_nan(double v)
{
  unsigned long long bits = 0ULL;
  memcpy(&bits, &v, sizeof(bits));
  return (bits & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL &&
         (bits & 0x000fffffffffffffULL) != 0ULL;
}

static struct gkyl_array *
mkarr(bool on_gpu, long nc, long size)
{
  return on_gpu ? gkyl_array_cu_dev_new(GKYL_DOUBLE, nc, size) :
                  gkyl_array_new(GKYL_DOUBLE, nc, size);
}

static double
rel_l2_range(const struct gkyl_array *a, const struct gkyl_array *b, const struct gkyl_range *rng)
{
  double num = 0.0, den = 0.0;
  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, rng);
  while (gkyl_range_iter_next(&it)) {
    long loc = gkyl_range_idx(rng, it.idx);
    const double *pa = gkyl_array_cfetch(a, loc);
    const double *pb = gkyl_array_cfetch(b, loc);
    for (size_t k = 0; k < a->ncomp; ++k) {
      double d = pa[k] - pb[k];
      num += d * d;
      den += pb[k] * pb[k];
    }
  }
  return den > 0.0 ? sqrt(num / den) : sqrt(num);
}

static void
mapc2p_id(double t, const double *xc, double *GKYL_RESTRICT xp, void *ctx)
{
  (void)t;
  (void)ctx;
  xp[0] = xc[0];
  xp[1] = xc[1];
  xp[2] = xc[2];
}

static void
bfield_const(double t, const double *xc, double *GKYL_RESTRICT fout, void *ctx)
{
  (void)t;
  (void)xc;
  (void)ctx;
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = 0.75;
}

static void
eval_n_nd(double t, const double *xn, double *GKYL_RESTRICT fout, void *ctx)
{
  (void)t;
  int cdim = *(const int *)ctx;
  double v = 1.0 + 0.25 * cos(xn[0]);
  if (cdim >= 2) v *= (1.0 + 0.15 * sin(xn[1]));
  if (cdim >= 3) v *= (1.0 + 0.1 * cos(xn[2]));
  fout[0] = 1.0e19 * v;
}

static void
eval_upar_nd(double t, const double *xn, double *GKYL_RESTRICT fout, void *ctx)
{
  (void)t;
  (void)ctx;
  double vt = sqrt(10.0 * 1.602e-19 / 9.1e-31);
  fout[0] = 0.35 * vt * (0.5 + 0.4 * sin(xn[0]));
}

static void
eval_tpar_nd(double t, const double *xn, double *GKYL_RESTRICT fout, void *ctx)
{
  (void)t;
  (void)ctx;
  double vtsq = (10.0 * 1.602e-19 / 9.1e-31) * (1.0 + 0.12 * cos(xn[0]));
  fout[0] = vtsq;
}

static void
eval_tperp_nd(double t, const double *xn, double *GKYL_RESTRICT fout, void *ctx)
{
  (void)t;
  (void)ctx;
  double vtsq = (12.0 * 1.602e-19 / 9.1e-31) * (1.0 - 0.1 * sin(xn[0]));
  fout[0] = vtsq;
}

#ifdef GKYL_HAVE_CUDA
static void
test_w7_bgk_gkhyb_activation_and_parity(void)
{
  const int dims[4][2] = {{1, 1}, {1, 2}, {2, 2}, {3, 2}};
  for (int di = 0; di < 4; ++di) {
    const int cdim = dims[di][0], vdim = dims[di][1], pdim = cdim + vdim;
    struct gkyl_basis cb, pb;
    gkyl_cart_modal_serendip(&cb, cdim, 1);
    gkyl_cart_modal_gkhybrid(&pb, cdim, vdim);

    struct gkyl_bgk_collisions *up_h = gkyl_bgk_collisions_new(&cb, &pb, false);
    struct gkyl_bgk_collisions *up_d = gkyl_bgk_collisions_new(&cb, &pb, true);
    TEST_CHECK(gkyl_bgk_collisions_fast_supported(pb.b_type, cdim, vdim, pb.poly_order));
    TEST_CHECK(!gkyl_bgk_collisions_fast_supported(pb.b_type, cdim, vdim, 2));
    TEST_CHECK(!gkyl_bgk_collisions_fast_supported(GKYL_BASIS_MODAL_TENSOR, cdim, vdim, 1));
    TEST_MSG("expected GKHYBRID %dx%dv p1 fast supported", cdim, vdim);

    double plo[5] = {0}, phi[5] = {0};
    int pcells[5] = {0}, pghost[5] = {0};
    double clo[3] = {0}, chi[3] = {0};
    int ccells[3] = {0}, cghost[3] = {0};
    for (int d = 0; d < cdim; ++d) {
      clo[d] = plo[d] = -1.0;
      chi[d] = phi[d] = 1.0;
      ccells[d] = pcells[d] = 2;
      cghost[d] = pghost[d] = 1;
    }
    for (int d = 0; d < vdim; ++d) {
      plo[cdim + d] = (d == 0) ? -2.0 : 0.0;
      phi[cdim + d] = 2.0;
      pcells[cdim + d] = 3;
      pghost[cdim + d] = 0;
    }
    struct gkyl_rect_grid pgrid, cgrid;
    gkyl_rect_grid_init(&pgrid, pdim, plo, phi, pcells);
    gkyl_rect_grid_init(&cgrid, cdim, clo, chi, ccells);
    struct gkyl_range prng, prng_ext, crng, crng_ext;
    gkyl_create_grid_ranges(&pgrid, pghost, &prng_ext, &prng);
    gkyl_create_grid_ranges(&cgrid, cghost, &crng_ext, &crng);

    struct gkyl_array *nu_h = mkarr(false, cb.num_basis, crng_ext.volume);
    struct gkyl_array *nufm_h = mkarr(false, pb.num_basis, prng_ext.volume);
    struct gkyl_array *fin_h = mkarr(false, pb.num_basis, prng_ext.volume);
    struct gkyl_array *out_h = mkarr(false, pb.num_basis, prng_ext.volume);
    struct gkyl_array *cfl_h = mkarr(false, 1, prng_ext.volume);

    for (long i = 0; i < crng_ext.volume; ++i) {
      double *p = gkyl_array_fetch(nu_h, i);
      for (int k = 0; k < cb.num_basis; ++k) {
        p[k] = (k == 0 ? 1.8 : 0.11 * (double)k) + 0.03 * (double)(i % 7);
      }
    }
    for (long i = 0; i < prng_ext.volume; ++i) {
      double *pf = gkyl_array_fetch(fin_h, i);
      double *pm = gkyl_array_fetch(nufm_h, i);
      for (int k = 0; k < pb.num_basis; ++k) {
        pf[k] = 0.7 + 0.05 * (double)(k + 1) + 0.02 * (double)(i % 11);
        pm[k] = 1.1 + 0.04 * (double)(k + 1) - 0.01 * (double)(i % 13);
      }
    }

    struct gkyl_array *nu_d = mkarr(true, cb.num_basis, crng_ext.volume);
    struct gkyl_array *nufm_d = mkarr(true, pb.num_basis, prng_ext.volume);
    struct gkyl_array *fin_d = mkarr(true, pb.num_basis, prng_ext.volume);
    struct gkyl_array *out_d = mkarr(true, pb.num_basis, prng_ext.volume);
    struct gkyl_array *out_g = mkarr(false, pb.num_basis, prng_ext.volume);
    struct gkyl_array *cfl_d = mkarr(true, 1, prng_ext.volume);
    struct gkyl_array *cfl_g = mkarr(false, 1, prng_ext.volume);
    gkyl_array_copy(nu_d, nu_h);
    gkyl_array_copy(nufm_d, nufm_h);
    gkyl_array_copy(fin_d, fin_h);

    for (int imp = 0; imp <= 1; ++imp) {
      const double init_out = 2.5, init_cfl = 3.25;
      gkyl_array_clear(out_h, init_out);
      gkyl_array_clear(out_d, init_out);
      gkyl_array_clear(cfl_h, init_cfl);
      gkyl_array_clear(cfl_d, init_cfl);
      gkyl_bgk_collisions_advance(
        up_h, &crng, &prng, nu_h, nufm_h, fin_h, imp != 0, 0.2, out_h, cfl_h
      );
      gkyl_bgk_collisions_advance(
        up_d, &crng, &prng, nu_d, nufm_d, fin_d, imp != 0, 0.2, out_d, cfl_d
      );
      gkyl_array_copy(out_g, out_d);
      gkyl_array_copy(cfl_g, cfl_d);
      double err_o = rel_l2_range(out_g, out_h, &prng);
      double err_c = rel_l2_range(cfl_g, cfl_h, &prng);
      TEST_CHECK(err_o < 1e-13);
      TEST_CHECK(err_c < 1e-13);
      TEST_MSG("%dx%dv imp=%d err_out=%.3e err_cfl=%.3e", cdim, vdim, imp, err_o, err_c);
      if (imp) {
        // Verify implicit step never overwrites cflfreq even if passed NULL.
        gkyl_bgk_collisions_advance(
          up_d, &crng, &prng, nu_d, nufm_d, fin_d, true, 0.2, out_d, NULL
        );
      }
    }

    // Empty-range zero-crash safety.
    struct gkyl_range empty_p = prng;
    empty_p.volume = 0;
    gkyl_bgk_collisions_advance(up_d, &crng, &empty_p, nu_d, nufm_d, fin_d, false, 0.1, out_d, cfl_d);

    gkyl_bgk_collisions_release(up_h);
    gkyl_bgk_collisions_release(up_d);
    gkyl_array_release(nu_h);
    gkyl_array_release(nufm_h);
    gkyl_array_release(fin_h);
    gkyl_array_release(out_h);
    gkyl_array_release(cfl_h);
    gkyl_array_release(nu_d);
    gkyl_array_release(nufm_d);
    gkyl_array_release(fin_d);
    gkyl_array_release(out_d);
    gkyl_array_release(out_g);
    gkyl_array_release(cfl_d);
    gkyl_array_release(cfl_g);
  }
}

static void
run_gk_max_corr_case(
  int cdim, int nvpar, int nmu, bool bimaxwellian, bool divide_jacobgeo, bool fuse_init_check
)
{
  const int vdim = 2, pdim = cdim + vdim;
  const double mass = 9.1e-31;
  const double vt = sqrt(10.0 * 1.602e-19 / mass);
  const double b0 = 0.75;
  const double mu_max = 0.5 * mass * (4.0 * vt) * (4.0 * vt) / b0;

  double plo[5] = {0}, phi[5] = {0}, clo[3] = {0}, chi[3] = {0}, vlo[2] = {-4.0 * vt, 0.0},
         vhi[2] = {4.0 * vt, mu_max};
  int pcells[5] = {0}, ccells[3] = {0}, vcells[2] = {nvpar, nmu};
  int cghost[3] = {1, 1, 1}, vghost[2] = {0, 0}, pghost[5] = {0};
  for (int d = 0; d < cdim; ++d) {
    clo[d] = plo[d] = -0.8;
    chi[d] = phi[d] = 0.8;
    ccells[d] = pcells[d] = (cdim == 3) ? 2 : 3;
    pghost[d] = 1;
  }
  plo[cdim] = vlo[0];
  phi[cdim] = vhi[0];
  pcells[cdim] = vcells[0];
  plo[cdim + 1] = vlo[1];
  phi[cdim + 1] = vhi[1];
  pcells[cdim + 1] = vcells[1];

  struct gkyl_rect_grid pgrid, cgrid, vgrid;
  gkyl_rect_grid_init(&pgrid, pdim, plo, phi, pcells);
  gkyl_rect_grid_init(&cgrid, cdim, clo, chi, ccells);
  gkyl_rect_grid_init(&vgrid, vdim, vlo, vhi, vcells);

  struct gkyl_basis cb, pb;
  gkyl_cart_modal_serendip(&cb, cdim, 1);
  gkyl_cart_modal_gkhybrid(&pb, cdim, vdim);

  struct gkyl_range crng, crng_ext, vrng, vrng_ext, prng, prng_ext;
  gkyl_create_grid_ranges(&cgrid, cghost, &crng_ext, &crng);
  gkyl_create_grid_ranges(&vgrid, vghost, &vrng_ext, &vrng);
  gkyl_create_grid_ranges(&pgrid, pghost, &prng_ext, &prng);

  struct gkyl_position_map *pmap = gkyl_position_map_null_new();
  struct gkyl_gk_geometry_inp g_inp = {
    .geometry_id = GKYL_GEOMETRY_MAPC2P,
    .world = {0.0, 0.0, 0.0},
    .mapc2p = mapc2p_id,
    .c2p_ctx = 0,
    .bfield_func = bfield_const,
    .bfield_ctx = 0,
    .position_map = pmap,
    .grid = cgrid,
    .local = crng,
    .local_ext = crng_ext,
    .global = crng,
    .global_ext = crng_ext,
    .basis = cb,
  };
  g_inp.geo_grid = (cdim == 3) ? cgrid : gkyl_gk_geometry_augment_grid(cgrid, g_inp);
  gkyl_create_grid_ranges(&g_inp.geo_grid, cghost, &g_inp.geo_local_ext, &g_inp.geo_local);
  gkyl_cart_modal_serendip(&g_inp.geo_basis, 3, 1);
  struct gk_geometry *geom3 = gkyl_gk_geometry_mapc2p_new(&g_inp);
  struct gk_geometry *geom_h =
    (cdim == 3) ? gkyl_gk_geometry_acquire(geom3) : gkyl_gk_geometry_deflate(geom3, &g_inp);
  struct gk_geometry *geom_d = gkyl_gk_geometry_new(geom_h, &g_inp, true);
  gkyl_gk_geometry_release(geom3);

  struct gkyl_mapc2p_inp vmap_inp = {};
  struct gkyl_velocity_map *gvm_h =
    gkyl_velocity_map_new(vmap_inp, pgrid, vgrid, prng, prng_ext, vrng, vrng_ext, false);
  struct gkyl_velocity_map *gvm_d =
    gkyl_velocity_map_new(vmap_inp, pgrid, vgrid, prng, prng_ext, vrng, vrng_ext, true);

  const int ncomp = bimaxwellian ? 4 : 3;
  const int nc = cb.num_basis;
  struct gkyl_array *moms_h = mkarr(false, ncomp * nc, crng_ext.volume);
  struct gkyl_array *moms_d = mkarr(true, ncomp * nc, crng_ext.volume);
  struct gkyl_array *tmp = mkarr(false, nc, crng_ext.volume);
  gkyl_array_clear(moms_h, 0.0);

  int cdim_ctx = cdim;
  gkyl_proj_on_basis *pn = gkyl_proj_on_basis_new(&cgrid, &cb, 2, 1, eval_n_nd, &cdim_ctx);
  gkyl_proj_on_basis *pu = gkyl_proj_on_basis_new(&cgrid, &cb, 2, 1, eval_upar_nd, &cdim_ctx);
  gkyl_proj_on_basis *pt1 = gkyl_proj_on_basis_new(&cgrid, &cb, 2, 1, eval_tpar_nd, &cdim_ctx);
  gkyl_proj_on_basis *pt2 = gkyl_proj_on_basis_new(&cgrid, &cb, 2, 1, eval_tperp_nd, &cdim_ctx);

  gkyl_proj_on_basis_advance(pn, 0.0, &crng, tmp);
  gkyl_array_set_offset(moms_h, 1.0, tmp, 0 * nc);
  gkyl_proj_on_basis_advance(pu, 0.0, &crng, tmp);
  gkyl_array_set_offset(moms_h, 1.0, tmp, 1 * nc);
  gkyl_proj_on_basis_advance(pt1, 0.0, &crng, tmp);
  gkyl_array_set_offset(moms_h, 1.0, tmp, 2 * nc);
  if (bimaxwellian) {
    gkyl_proj_on_basis_advance(pt2, 0.0, &crng, tmp);
    gkyl_array_set_offset(moms_h, 1.0, tmp, 3 * nc);
  }
  gkyl_array_copy(moms_d, moms_h);

  struct gkyl_gk_maxwellian_proj_on_basis_inp p_inp_h = {
    .phase_grid = &pgrid,
    .conf_basis = &cb,
    .phase_basis = &pb,
    .conf_range = &crng,
    .conf_range_ext = &crng_ext,
    .vel_range = &vrng,
    .gk_geom = geom_h,
    .vel_map = gvm_h,
    .mass = mass,
    .bimaxwellian = bimaxwellian,
    .divide_jacobgeo = divide_jacobgeo,
    .use_gpu = false,
  };
  struct gkyl_gk_maxwellian_proj_on_basis_inp p_inp_d = p_inp_h;
  p_inp_d.gk_geom = geom_d;
  p_inp_d.vel_map = gvm_d;
  p_inp_d.use_gpu = true;

  struct gkyl_gk_maxwellian_proj_on_basis *proj_h = gkyl_gk_maxwellian_proj_on_basis_inew(&p_inp_h);
  struct gkyl_gk_maxwellian_proj_on_basis *proj_d = gkyl_gk_maxwellian_proj_on_basis_inew(&p_inp_d);

  struct gkyl_gk_maxwellian_correct_inp c_inp_h = {
    .phase_grid = &pgrid,
    .conf_basis = &cb,
    .phase_basis = &pb,
    .conf_range = &crng,
    .conf_range_ext = &crng_ext,
    .vel_range = &vrng,
    .gk_geom = geom_h,
    .vel_map = gvm_h,
    .mass = mass,
    .bimaxwellian = bimaxwellian,
    .divide_jacobgeo = divide_jacobgeo,
    .max_iter = 50,
    .eps = 1.0e-10,
    .use_last_converged = false,
    .use_gpu = false,
  };
  struct gkyl_gk_maxwellian_correct_inp c_inp_d = c_inp_h;
  c_inp_d.gk_geom = geom_d;
  c_inp_d.vel_map = gvm_d;
  c_inp_d.use_gpu = true;

  gkyl_gk_maxwellian_correct *corr_h = gkyl_gk_maxwellian_correct_inew(&c_inp_h);
  gkyl_gk_maxwellian_correct *corr_d = gkyl_gk_maxwellian_correct_inew(&c_inp_d);
  TEST_CHECK(!gkyl_gk_maxwellian_correct_is_fast_cu(corr_h));
  TEST_CHECK(gkyl_gk_maxwellian_correct_is_fast_cu(corr_d));

  struct gkyl_array *f_h = mkarr(false, pb.num_basis, prng_ext.volume);
  struct gkyl_array *f_d = mkarr(true, pb.num_basis, prng_ext.volume);
  struct gkyl_array *f_g = mkarr(false, pb.num_basis, prng_ext.volume);
  gkyl_array_clear(f_h, 0.0);
  gkyl_array_clear(f_d, 0.0);

  gkyl_gk_maxwellian_proj_on_basis_advance(proj_h, &prng, &crng, moms_h, false, f_h);
  gkyl_gk_maxwellian_proj_on_basis_advance(proj_d, &prng, &crng, moms_d, false, f_d);

  struct gkyl_gk_maxwellian_correct_status st_h =
    gkyl_gk_maxwellian_correct_all_moments(corr_h, f_h, moms_h, &prng, &crng);
  struct gkyl_gk_maxwellian_correct_status st_d =
    gkyl_gk_maxwellian_correct_all_moments(corr_d, f_d, moms_d, &prng, &crng);
  gkyl_array_copy(f_g, f_d);

  TEST_CHECK(st_h.iter_converged == false);
  TEST_CHECK(st_d.iter_converged == false);
  TEST_CHECK(st_d.num_iter > 0 && st_d.num_iter < 50);
  double err_f = rel_l2_range(f_g, f_h, &prng);
  TEST_CHECK(err_f < 1e-10);
  TEST_MSG(
    "%dx2v (%dx%d) bimax=%d divJ=%d: niter_h=%d niter_d=%d rel_l2=%.3e", cdim, nvpar, nmu,
    bimaxwellian, divide_jacobgeo, st_h.num_iter, st_d.num_iter, err_f
  );

  // Verify computed moments of corrected GPU distribution match target moments to 1e-10.
  struct gkyl_gk_maxwellian_moments_inp m_inp = {
    .phase_grid = &pgrid,
    .conf_basis = &cb,
    .phase_basis = &pb,
    .conf_range = &crng,
    .conf_range_ext = &crng_ext,
    .gk_geom = geom_h,
    .vel_map = gvm_h,
    .mass = mass,
    .divide_jacobgeo = divide_jacobgeo,
    .use_gpu = false,
  };
  struct gkyl_gk_maxwellian_moments *mcalc = gkyl_gk_maxwellian_moments_inew(&m_inp);
  struct gkyl_array *moms_out = mkarr(false, ncomp * nc, crng_ext.volume);
  if (bimaxwellian) {
    gkyl_gk_bimaxwellian_moments_advance(mcalc, &prng, &crng, f_g, moms_out);
  } else {
    gkyl_gk_maxwellian_moments_advance(mcalc, &prng, &crng, f_g, moms_out);
  }
  struct gkyl_range_iter cit;
  gkyl_range_iter_init(&cit, &crng);
  while (gkyl_range_iter_next(&cit)) {
    long loc = gkyl_range_idx(&crng, cit.idx);
    const double *mt = gkyl_array_cfetch(moms_h, loc);
    const double *mo = gkyl_array_cfetch(moms_out, loc);
    for (int c = 0; c < ncomp; ++c) {
      double denom = (c == 1 && fabs(mt[c * nc]) < sqrt(mt[2 * nc])) ? sqrt(mt[2 * nc]) :
                                                                       fabs(mt[c * nc]);
      double e = fabs(mo[c * nc] - mt[c * nc]) / denom;
      TEST_CHECK(e < 1e-10);
      TEST_MSG("%dx2v bimax=%d c=%d mom_err=%.3e", cdim, bimaxwellian, c, e);
    }
  }

  // Verify fused proj+correct async path matches standalone proj + correct.
  if (fuse_init_check) {
    struct gkyl_array *f_fused_d = mkarr(true, pb.num_basis, prng_ext.volume);
    struct gkyl_array *f_fused_g = mkarr(false, pb.num_basis, prng_ext.volume);
    gkyl_array_clear(f_fused_d, 0.0);
    struct gk_max_correct_dev_status *slot_d =
      gkyl_cu_malloc(sizeof(struct gk_max_correct_dev_status));
    gkyl_gk_maxwellian_correct_proj_and_correct_async_cu(
      corr_d, f_fused_d, moms_d, &prng, &crng, slot_d
    );
    struct gk_max_correct_dev_status slot_h;
    gkyl_cu_memcpy(&slot_h, slot_d, sizeof(slot_h), GKYL_CU_MEMCPY_D2H);
    struct gkyl_gk_maxwellian_correct_status st_fused;
    gk_max_correct_fast_cu_decode_status(&slot_h, ncomp, &st_fused);
    gkyl_array_copy(f_fused_g, f_fused_d);

    TEST_CHECK(st_fused.iter_converged == false);
    TEST_CHECK(st_fused.num_iter == st_d.num_iter);
    double err_fused = rel_l2_range(f_fused_g, f_g, &prng);
    TEST_CHECK(err_fused < 1e-13);
    TEST_MSG("fused vs standalone %dx2v (%dx%d) rel_l2=%.3e", cdim, nvpar, nmu, err_fused);

    gkyl_cu_free(slot_d);
    gkyl_array_release(f_fused_d);
    gkyl_array_release(f_fused_g);
  }

  gkyl_gk_maxwellian_moments_release(mcalc);
  gkyl_array_release(moms_out);
  gkyl_gk_maxwellian_correct_release(corr_h);
  gkyl_gk_maxwellian_correct_release(corr_d);
  gkyl_gk_maxwellian_proj_on_basis_release(proj_h);
  gkyl_gk_maxwellian_proj_on_basis_release(proj_d);
  gkyl_proj_on_basis_release(pn);
  gkyl_proj_on_basis_release(pu);
  gkyl_proj_on_basis_release(pt1);
  gkyl_proj_on_basis_release(pt2);
  gkyl_array_release(tmp);
  gkyl_array_release(moms_h);
  gkyl_array_release(moms_d);
  gkyl_array_release(f_h);
  gkyl_array_release(f_d);
  gkyl_array_release(f_g);
  gkyl_velocity_map_release(gvm_h);
  gkyl_velocity_map_release(gvm_d);
  gkyl_gk_geometry_release(geom_h);
  gkyl_gk_geometry_release(geom_d);
  gkyl_position_map_release(pmap);
}

static void
test_w7_gk_max_corr_dims_and_modes(void)
{
  // 1x2v (npass==1): Maxwellian & Bi-Maxwellian, divide_jacobgeo false & true
  run_gk_max_corr_case(1, 8, 4, false, false, true);
  run_gk_max_corr_case(1, 8, 4, true, true, false);
  // 2x2v (npass==1 SMEM loop AND npass==2 multi-pass fused Pass-2 moments)
  run_gk_max_corr_case(2, 8, 4, false, false, true);
  run_gk_max_corr_case(2, 16, 10, false, true, true);
  run_gk_max_corr_case(2, 8, 4, true, false, false);
  // 3x2v (npass==1 dynamic SMEM)
  run_gk_max_corr_case(3, 8, 4, false, false, true);
  run_gk_max_corr_case(3, 8, 4, true, true, false);
}

static void
test_w7_gk_max_corr_edges_and_nan(void)
{
  const int cdim = 1, vdim = 2, pdim = 3;
  const double mass = 9.1e-31;
  const double vt = sqrt(10.0 * 1.602e-19 / mass);
  const double mu_max = 0.5 * mass * (4.0 * vt) * (4.0 * vt) / 0.75;
  double plo[3] = {-0.8, -4.0 * vt, 0.0}, phi[3] = {0.8, 4.0 * vt, mu_max};
  double clo[1] = {-0.8}, chi[1] = {0.8}, vlo[2] = {-4.0 * vt, 0.0}, vhi[2] = {4.0 * vt, mu_max};
  int pcells[3] = {2, 8, 4}, ccells[1] = {2}, vcells[2] = {8, 4};
  int cghost[3] = {1, 1, 1}, vghost[2] = {0, 0}, pghost[3] = {1, 0, 0};

  struct gkyl_rect_grid pgrid, cgrid, vgrid;
  gkyl_rect_grid_init(&pgrid, pdim, plo, phi, pcells);
  gkyl_rect_grid_init(&cgrid, cdim, clo, chi, ccells);
  gkyl_rect_grid_init(&vgrid, vdim, vlo, vhi, vcells);

  struct gkyl_basis cb, pb;
  gkyl_cart_modal_serendip(&cb, cdim, 1);
  gkyl_cart_modal_gkhybrid(&pb, cdim, vdim);

  struct gkyl_range crng, crng_ext, vrng, vrng_ext, prng, prng_ext;
  gkyl_create_grid_ranges(&cgrid, cghost, &crng_ext, &crng);
  gkyl_create_grid_ranges(&vgrid, vghost, &vrng_ext, &vrng);
  gkyl_create_grid_ranges(&pgrid, pghost, &prng_ext, &prng);

  struct gkyl_position_map *pmap = gkyl_position_map_null_new();
  struct gkyl_gk_geometry_inp g_inp = {
    .geometry_id = GKYL_GEOMETRY_MAPC2P,
    .world = {0.0, 0.0, 0.0},
    .mapc2p = mapc2p_id,
    .bfield_func = bfield_const,
    .position_map = pmap,
    .grid = cgrid,
    .local = crng,
    .local_ext = crng_ext,
    .global = crng,
    .global_ext = crng_ext,
    .basis = cb,
  };
  g_inp.geo_grid = (cdim == 3) ? cgrid : gkyl_gk_geometry_augment_grid(cgrid, g_inp);
  gkyl_create_grid_ranges(&g_inp.geo_grid, cghost, &g_inp.geo_local_ext, &g_inp.geo_local);
  gkyl_cart_modal_serendip(&g_inp.geo_basis, 3, 1);
  struct gk_geometry *geom3 = gkyl_gk_geometry_mapc2p_new(&g_inp);
  struct gk_geometry *geom_h =
    (cdim == 3) ? gkyl_gk_geometry_acquire(geom3) : gkyl_gk_geometry_deflate(geom3, &g_inp);
  struct gk_geometry *geom_d = gkyl_gk_geometry_new(geom_h, &g_inp, true);
  gkyl_gk_geometry_release(geom3);

  struct gkyl_mapc2p_inp vmap_inp = {};
  struct gkyl_velocity_map *gvm_d =
    gkyl_velocity_map_new(vmap_inp, pgrid, vgrid, prng, prng_ext, vrng, vrng_ext, true);

  struct gkyl_array *moms_h = mkarr(false, 3 * cb.num_basis, crng_ext.volume);
  struct gkyl_array *moms_d = mkarr(true, 3 * cb.num_basis, crng_ext.volume);
  struct gkyl_array *f_d = mkarr(true, pb.num_basis, prng_ext.volume);
  gkyl_array_clear(moms_h, 0.0);
  gkyl_array_clear(f_d, 0.0);

  // Cell 1: valid positive moments; Cell 2: NaN temperature -> must report failed & NaN error without crash.
  double *m1 = gkyl_array_fetch(moms_h, gkyl_range_idx(&crng, (int[]){1}));
  m1[0] = 1.0e19;
  m1[cb.num_basis] = 0.0;
  m1[2 * cb.num_basis] = vt * vt;
  double *m2 = gkyl_array_fetch(moms_h, gkyl_range_idx(&crng, (int[]){2}));
  m2[0] = 1.0e19;
  m2[cb.num_basis] = 0.0;
  m2[2 * cb.num_basis] = NAN;
  gkyl_array_copy(moms_d, moms_h);

  gkyl_gk_maxwellian_correct *corr_nan = gkyl_gk_maxwellian_correct_inew(
    &(struct gkyl_gk_maxwellian_correct_inp){
      .phase_grid = &pgrid,
      .conf_basis = &cb,
      .phase_basis = &pb,
      .conf_range = &crng,
      .conf_range_ext = &crng_ext,
      .vel_range = &vrng,
      .gk_geom = geom_d,
      .vel_map = gvm_d,
      .mass = mass,
      .max_iter = 10,
      .eps = 1e-10,
      .use_last_converged = false,
      .use_gpu = true,
    }
  );
  TEST_CHECK(gkyl_gk_maxwellian_correct_is_fast_cu(corr_nan));
  struct gkyl_gk_maxwellian_correct_status st_nan =
    gkyl_gk_maxwellian_correct_all_moments(corr_nan, f_d, moms_d, &prng, &crng);
  TEST_CHECK(st_nan.iter_converged == true); // true == failed in Gkeyll convention
  TEST_CHECK(host_is_nan(st_nan.error[2]));

  // Empty range zero-crash safety.
  struct gkyl_range empty_p = prng, empty_c = crng;
  empty_p.volume = 0;
  empty_c.volume = 0;
  struct gkyl_gk_maxwellian_correct_status st_empty =
    gkyl_gk_maxwellian_correct_all_moments(corr_nan, f_d, moms_d, &empty_p, &empty_c);
  TEST_CHECK(st_empty.num_iter == 0);

  // max_iter = 0 with use_last_converged = true must fail and leave f_d untouched.
  gkyl_gk_maxwellian_correct *corr_zero = gkyl_gk_maxwellian_correct_inew(
    &(struct gkyl_gk_maxwellian_correct_inp){
      .phase_grid = &pgrid,
      .conf_basis = &cb,
      .phase_basis = &pb,
      .conf_range = &crng,
      .conf_range_ext = &crng_ext,
      .vel_range = &vrng,
      .gk_geom = geom_d,
      .vel_map = gvm_d,
      .mass = mass,
      .max_iter = 0,
      .eps = 1e-10,
      .use_last_converged = true,
      .use_gpu = true,
    }
  );
  gkyl_array_clear(f_d, 42.0);
  struct gkyl_gk_maxwellian_correct_status st_z =
    gkyl_gk_maxwellian_correct_all_moments(corr_zero, f_d, moms_d, &prng, &crng);
  TEST_CHECK(st_z.iter_converged == true);
  TEST_CHECK(st_z.num_iter == 0);
  struct gkyl_array *f_check = mkarr(false, pb.num_basis, prng_ext.volume);
  gkyl_array_copy(f_check, f_d);
  TEST_CHECK(((const double *)gkyl_array_cfetch(f_check, gkyl_range_idx(&prng, (int[]){1, 1, 1})))[0] == 42.0);

  gkyl_array_release(f_check);
  gkyl_gk_maxwellian_correct_release(corr_zero);
  gkyl_gk_maxwellian_correct_release(corr_nan);
  gkyl_array_release(moms_h);
  gkyl_array_release(moms_d);
  gkyl_array_release(f_d);
  gkyl_velocity_map_release(gvm_d);
  gkyl_gk_geometry_release(geom_h);
  gkyl_gk_geometry_release(geom_d);
  gkyl_position_map_release(pmap);
}

struct cg_test_ctx {
  struct gkyl_array *a;
  struct gkyl_array *b;
  double *host_sink;
  bool trigger_d2h;
  bool trigger_alloc;
};

static void
cg_test_body(void *vctx)
{
  struct cg_test_ctx *c = vctx;
  gkyl_array_accumulate(c->a, 1.0, c->b);
  if (c->trigger_d2h) {
    gkyl_cu_memcpy(c->host_sink, c->a->data, sizeof(double), GKYL_CU_MEMCPY_D2H);
  }
  if (c->trigger_alloc) {
    void *d = gkyl_cu_malloc(64);
    void *h = gkyl_cu_malloc_host(64);
    gkyl_cu_free(d);
    gkyl_cu_free_host(h);
  }
}

static void
test_w7_cuda_graph_lifecycle_and_parity(void)
{
  const long n = 64;
  struct gkyl_array *a_ref = mkarr(true, 1, n);
  struct gkyl_array *a_cg = mkarr(true, 1, n);
  struct gkyl_array *a_alt = mkarr(true, 1, n);
  struct gkyl_array *b = mkarr(true, 1, n);
  struct gkyl_array *h_ref = mkarr(false, 1, n);
  struct gkyl_array *h_cg = mkarr(false, 1, n);
  gkyl_array_clear(a_ref, 1.5);
  gkyl_array_clear(a_cg, 1.5);
  gkyl_array_clear(a_alt, 2.0);
  gkyl_array_clear(b, 0.25);

  struct gk_cuda_graph_cache *cache = gk_cuda_graph_cache_new(true);
  TEST_CHECK(cache != NULL);

  struct gk_cuda_graph_key key1 = {
    .phase_id = GK_CG_PHASE_DFDT_GPU,
    .nptrs = 2,
    .ptrs = {(uintptr_t)a_cg, (uintptr_t)b},
  };
  struct cg_test_ctx ctx1 = {.a = a_cg, .b = b, .host_sink = 0, .trigger_d2h = false};

  // 6 steps: step 0 warmup (false), steps 1..5 captured & replayed (true).
  for (int s = 0; s < 6; ++s) {
    gkyl_array_accumulate(a_ref, 1.0, b);
    bool graphed = gk_cuda_graph_run(cache, &key1, cg_test_body, &ctx1);
    if (s == 0) {
      TEST_CHECK(!graphed);
    } else {
      TEST_CHECK(graphed);
    }
  }
  gkyl_array_copy(h_ref, a_ref);
  gkyl_array_copy(h_cg, a_cg);
  for (long i = 0; i < n; ++i) {
    double vr = ((const double *)gkyl_array_cfetch(h_ref, i))[0];
    double vc = ((const double *)gkyl_array_cfetch(h_cg, i))[0];
    TEST_CHECK(fabs(vr - vc) < 1e-14);
  }

  struct gk_cuda_graph_stats st1 = gk_cuda_graph_cache_stats(cache);
  TEST_CHECK(st1.n_captures == 1);
  TEST_CHECK(st1.n_replays == 5);
  TEST_CHECK(st1.n_fallbacks == 0);
  TEST_CHECK(st1.n_nodes_total >= 1);

  // Uncapturable D2H body: must abort capture cleanly, fall back without crash,
  // and execute mathematically EXACTLY ONCE per call across 4 calls.
  double sink = 0.0;
  struct gk_cuda_graph_key key2 = {
    .phase_id = GK_CG_PHASE_APPLY_BC,
    .nptrs = 2,
    .ptrs = {(uintptr_t)a_alt, (uintptr_t)b},
  };
  struct cg_test_ctx ctx2 = {.a = a_alt, .b = b, .host_sink = &sink, .trigger_d2h = true};
  for (int s = 0; s < 4; ++s) {
    bool graphed = gk_cuda_graph_run(cache, &key2, cg_test_body, &ctx2);
    TEST_CHECK(!graphed);
  }
  gkyl_array_copy(h_cg, a_alt);
  // 2.0 + 4 * 0.25 = 3.0 exact!
  TEST_CHECK(fabs(((const double *)gkyl_array_cfetch(h_cg, 0))[0] - 3.0) < 1e-14);
  struct gk_cuda_graph_stats st2 = gk_cuda_graph_cache_stats(cache);
  TEST_CHECK(st2.n_fallbacks == 1);

  // Uncapturable allocating body (gkyl_cu_malloc/free + gkyl_cu_malloc_host/free_host):
  // must abort capture cleanly without exiting or leaking and execute exactly once per call.
  struct gkyl_array *a_alloc = mkarr(true, 1, n);
  gkyl_array_clear(a_alloc, 5.0);
  struct gk_cuda_graph_key key3 = {
    .phase_id = GK_CG_PHASE_CALC_FIELD,
    .nptrs = 2,
    .ptrs = {(uintptr_t)a_alloc, (uintptr_t)b},
  };
  struct cg_test_ctx ctx3 = {.a = a_alloc, .b = b, .host_sink = 0, .trigger_d2h = false, .trigger_alloc = true};
  for (int s = 0; s < 4; ++s) {
    bool graphed = gk_cuda_graph_run(cache, &key3, cg_test_body, &ctx3);
    TEST_CHECK(!graphed);
  }
  gkyl_array_copy(h_cg, a_alloc);
  // 5.0 + 4 * 0.25 = 6.0 exact!
  TEST_CHECK(fabs(((const double *)gkyl_array_cfetch(h_cg, 0))[0] - 6.0) < 1e-14);
  struct gk_cuda_graph_stats st3 = gk_cuda_graph_cache_stats(cache);
  TEST_CHECK(st3.n_fallbacks == 2);

  gkyl_array_release(a_alloc);
  gk_cuda_graph_cache_release(cache);
  gkyl_array_release(a_ref);
  gkyl_array_release(a_cg);
  gkyl_array_release(a_alt);
  gkyl_array_release(b);
  gkyl_array_release(h_ref);
  gkyl_array_release(h_cg);
}
#endif

static void
test_w7_cpu_smoke(void)
{
  struct gkyl_basis cb, pb;
  gkyl_cart_modal_serendip(&cb, 2, 1);
  gkyl_cart_modal_gkhybrid(&pb, 2, 2);
  struct gkyl_bgk_collisions *up = gkyl_bgk_collisions_new(&cb, &pb, false);
  TEST_CHECK(up != NULL);
  gkyl_bgk_collisions_release(up);
}

TEST_LIST = {
  {"w7_cpu_smoke", test_w7_cpu_smoke},
#ifdef GKYL_HAVE_CUDA
  {"w7_bgk_gkhyb_activation_and_parity", test_w7_bgk_gkhyb_activation_and_parity},
  {"w7_gk_max_corr_dims_and_modes", test_w7_gk_max_corr_dims_and_modes},
  {"w7_gk_max_corr_edges_and_nan", test_w7_gk_max_corr_edges_and_nan},
  {"w7_cuda_graph_lifecycle_and_parity", test_w7_cuda_graph_lifecycle_and_parity},
#endif
  {NULL, NULL},
};
