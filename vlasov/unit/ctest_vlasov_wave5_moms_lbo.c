#include <acutest.h>
#include <math.h>
#include <stdbool.h>
#include <stdlib.h>

#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_mom_calc.h>
#include <gkyl_mom_calc_priv.h>
#include <gkyl_mom_vlasov.h>
#include <gkyl_prim_lbo_calc.h>
#include <gkyl_prim_lbo_calc_priv.h>
#include <gkyl_prim_lbo_cross_calc.h>
#include <gkyl_prim_lbo_cross_calc_priv.h>
#include <gkyl_prim_lbo_vlasov.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
#include <gkyl_vlasov_velocity_map.h>

static double
rel_l2_range(
  const struct gkyl_array *a, const struct gkyl_array *b, const struct gkyl_range *rng, int ncomp
)
{
  double num = 0.0, den = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, rng);
  while (gkyl_range_iter_next(&iter)) {
    long idx = gkyl_range_idx(rng, iter.idx);
    const double *pa = gkyl_array_cfetch(a, idx);
    const double *pb = gkyl_array_cfetch(b, idx);
    for (int k = 0; k < ncomp; ++k) {
      double d = pa[k] - pb[k];
      num += d * d;
      den += pb[k] * pb[k];
    }
  }
  return den > 0.0 ? sqrt(num / den) : sqrt(num);
}

static bool
ghosts_preserved(
  const struct gkyl_array *arr, const struct gkyl_range *ext, const struct gkyl_range *sub,
  double sentinel
)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, ext);
  while (gkyl_range_iter_next(&iter)) {
    bool in_sub = true;
    for (int d = 0; d < ext->ndim; ++d) {
      if (iter.idx[d] < sub->lower[d] || iter.idx[d] > sub->upper[d]) {
        in_sub = false;
        break;
      }
    }
    if (!in_sub) {
      long idx = gkyl_range_idx(ext, iter.idx);
      const double *p = gkyl_array_cfetch(arr, idx);
      for (size_t k = 0; k < arr->ncomp; ++k) {
        if (p[k] != sentinel) {
          return false;
        }
      }
    }
  }
  return true;
}

static void
check_mom_calc_ser_p1(int cdim, enum gkyl_distribution_moments mom_id, bool is_int)
{
  int vdim = 3;
  int pdim = cdim + vdim;
  double lo[6] = {0.0, 0.0, 0.0, -3.0, -3.0, -3.0};
  double hi[6] = {1.0, 1.0, 1.0, 3.0, 3.0, 3.0};
  int cells[6] = {2, 2, 2, 2, 2, 2};
  for (int d = 0; d < vdim; ++d) {
    lo[cdim + d] = -3.0;
    hi[cdim + d] = 3.0;
    cells[cdim + d] = 2;
  }

  struct gkyl_rect_grid pgrid, cgrid, vgrid;
  gkyl_rect_grid_init(&pgrid, pdim, lo, hi, cells);
  gkyl_rect_grid_init(&cgrid, cdim, lo, hi, cells);
  gkyl_rect_grid_init(&vgrid, vdim, lo + cdim, hi + cdim, cells + cdim);

  int pghost[6] = {0}, cghost[3] = {0}, vghost[3] = {0};
  for (int d = 0; d < cdim; ++d) {
    pghost[d] = 1;
    cghost[d] = 1;
  }
  struct gkyl_range prng, prng_ext, crng, crng_ext, vrng, vrng_ext;
  gkyl_create_grid_ranges(&pgrid, pghost, &prng_ext, &prng);
  gkyl_create_grid_ranges(&cgrid, cghost, &crng_ext, &crng);
  gkyl_create_grid_ranges(&vgrid, vghost, &vrng_ext, &vrng);

  struct gkyl_basis cb, vb, pb;
  gkyl_cart_modal_serendip(&cb, cdim, 1);
  gkyl_cart_modal_serendip(&vb, vdim, 1);
  gkyl_cart_modal_serendip(&pb, pdim, 1);

  struct gkyl_array *f_ho = gkyl_array_new(GKYL_DOUBLE, pb.num_basis, prng_ext.volume);
  double *fd = f_ho->data;
  for (long i = 0; i < (long)(prng_ext.volume * pb.num_basis); ++i) {
    fd[i] = 1.0 + 0.017 * (double)((i % 23) - 11);
  }
  struct gkyl_array *hamil_ho = gkyl_array_new(GKYL_DOUBLE, vb.num_basis, vrng_ext.volume);
  double *hd = hamil_ho->data;
  for (long i = 0; i < (long)(vrng_ext.volume * vb.num_basis); ++i) {
    hd[i] = 0.5 + 0.05 * (double)(i % 7);
  }

  struct gkyl_vlasov_velocity_map_inp vmap_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_velocity_map *vmap_ho =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrng_ext, &vb, vmap_inp, false, false);

  struct gkyl_mom_vlasov_inp inp_ho = {
    .conf_basis = &cb,
    .phase_basis = &pb,
    .vel_range = &vrng,
    .vel_map = vmap_ho,
    .hamil_range = &vrng,
    .hamil = hamil_ho,
    .model_id = GKYL_MODEL_DEFAULT,
    .hamil_id = GKYL_HAMIL_VEL_SPARSE,
    .mom_type = mom_id,
    .use_gpu = false,
  };
  struct gkyl_mom_type *mt_ho =
    is_int ? gkyl_int_mom_vlasov_inew(&inp_ho) : gkyl_mom_vlasov_inew(&inp_ho);
  struct gkyl_mom_calc *mc_ho = gkyl_mom_calc_new(&pgrid, mt_ho, false);
  int ncomp = is_int ? mt_ho->num_mom : mt_ho->num_mom * cb.num_basis;
  struct gkyl_array *m_ho = gkyl_array_new(GKYL_DOUBLE, ncomp, crng_ext.volume);
  const double sentinel = -13.25;
  gkyl_array_clear(m_ho, sentinel);
  gkyl_mom_calc_advance(mc_ho, &prng, &crng, f_ho, m_ho);

#ifdef GKYL_HAVE_CUDA
  struct gkyl_array *f_cu = gkyl_array_cu_dev_new(GKYL_DOUBLE, pb.num_basis, prng_ext.volume);
  gkyl_array_copy(f_cu, f_ho);
  struct gkyl_array *hamil_cu = gkyl_array_cu_dev_new(GKYL_DOUBLE, vb.num_basis, vrng_ext.volume);
  gkyl_array_copy(hamil_cu, hamil_ho);
  struct gkyl_vlasov_velocity_map *vmap_cu =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrng_ext, &vb, vmap_inp, false, true);

  struct gkyl_mom_vlasov_inp inp_cu = inp_ho;
  inp_cu.vel_map = vmap_cu;
  inp_cu.hamil = hamil_cu;
  inp_cu.use_gpu = true;

  struct gkyl_mom_type *mt_cu =
    is_int ? gkyl_int_mom_vlasov_inew(&inp_cu) : gkyl_mom_vlasov_inew(&inp_cu);
  struct gkyl_mom_calc *mc_cu = gkyl_mom_calc_new(&pgrid, mt_cu, true);
  TEST_CHECK(gkyl_mom_calc_is_fast_cu(mc_cu) == true);

  struct gkyl_array *m_cu = gkyl_array_cu_dev_new(GKYL_DOUBLE, ncomp, crng_ext.volume);
  struct gkyl_array *m_out = gkyl_array_new(GKYL_DOUBLE, ncomp, crng_ext.volume);
  gkyl_array_clear(m_out, sentinel);
  gkyl_array_copy(m_cu, m_out);
  gkyl_mom_calc_advance(mc_cu, &prng, &crng, f_cu, m_cu);
  gkyl_array_copy(m_out, m_cu);

  double err = rel_l2_range(m_out, m_ho, &crng, ncomp);
  TEST_CHECK(err < 1e-12);
  TEST_MSG("cdim=%d mom=%d int=%d err=%.3e", cdim, (int)mom_id, (int)is_int, err);
  TEST_CHECK(ghosts_preserved(m_out, &crng_ext, &crng, sentinel));

  // Empty-range check: clears conf_range and preserves ghosts without error.
  struct gkyl_range empty_prng = prng;
  empty_prng.upper[0] = empty_prng.lower[0] - 1;
  empty_prng.volume = 0;
  gkyl_array_clear(m_out, sentinel);
  gkyl_array_copy(m_cu, m_out);
  gkyl_mom_calc_advance(mc_cu, &empty_prng, &crng, f_cu, m_cu);
  gkyl_array_copy(m_out, m_cu);
  TEST_CHECK(ghosts_preserved(m_out, &crng_ext, &crng, sentinel));

  gkyl_array_release(m_out);
  gkyl_array_release(m_cu);
  gkyl_mom_calc_release(mc_cu);
  gkyl_mom_type_release(mt_cu);
  gkyl_vlasov_velocity_map_release(vmap_cu);
  gkyl_array_release(hamil_cu);
  gkyl_array_release(f_cu);
#endif

  gkyl_array_release(m_ho);
  gkyl_mom_calc_release(mc_ho);
  gkyl_mom_type_release(mt_ho);
  gkyl_vlasov_velocity_map_release(vmap_ho);
  gkyl_array_release(hamil_ho);
  gkyl_array_release(f_ho);
}

static void
test_mom_calc_wave5_ser_p1(void)
{
  const enum gkyl_distribution_moments moms[] = {
    GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1, GKYL_F_MOMENT_M2, GKYL_F_MOMENT_M0M1M2
  };
  for (int cdim = 1; cdim <= 3; ++cdim) {
    for (int i = 0; i < 4; ++i) {
      check_mom_calc_ser_p1(cdim, moms[i], false);
    }
    check_mom_calc_ser_p1(cdim, GKYL_F_MOMENT_M0M1M2, true);
  }
}

static void
test_mom_calc_wave5_fallback(void)
{
#ifdef GKYL_HAVE_CUDA
  double lo[4] = {0.0, -3.0, -3.0, -3.0};
  double hi[4] = {1.0, 3.0, 3.0, 3.0};
  int cells[4] = {2, 2, 2, 2};
  struct gkyl_rect_grid pgrid, vgrid;
  gkyl_rect_grid_init(&pgrid, 4, lo, hi, cells);
  gkyl_rect_grid_init(&vgrid, 3, lo + 1, hi + 1, cells + 1);
  int vghost[3] = {0};
  struct gkyl_range vrng, vrng_ext;
  gkyl_create_grid_ranges(&vgrid, vghost, &vrng_ext, &vrng);

  struct gkyl_basis cb, vb, pb;
  gkyl_cart_modal_serendip(&cb, 1, 2);
  gkyl_cart_modal_serendip(&vb, 3, 2);
  gkyl_cart_modal_serendip(&pb, 4, 2);

  struct gkyl_array *hamil_cu = gkyl_array_cu_dev_new(GKYL_DOUBLE, vb.num_basis, vrng_ext.volume);
  gkyl_array_clear(hamil_cu, 0.5);
  struct gkyl_vlasov_velocity_map_inp vmap_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_velocity_map *vmap_cu =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrng_ext, &vb, vmap_inp, false, true);

  struct gkyl_mom_vlasov_inp inp_cu = {
    .conf_basis = &cb,
    .phase_basis = &pb,
    .vel_range = &vrng,
    .vel_map = vmap_cu,
    .hamil_range = &vrng,
    .hamil = hamil_cu,
    .model_id = GKYL_MODEL_DEFAULT,
    .hamil_id = GKYL_HAMIL_VEL_SPARSE,
    .mom_type = GKYL_F_MOMENT_M0,
    .use_gpu = true,
  };
  struct gkyl_mom_type *mt_cu = gkyl_mom_vlasov_inew(&inp_cu);
  struct gkyl_mom_calc *mc_cu = gkyl_mom_calc_new(&pgrid, mt_cu, true);
  // ser p2 is not dispatched by mom_calc_fast_cu (handled by lte/generic).
  TEST_CHECK(gkyl_mom_calc_is_fast_cu(mc_cu) == false);

  gkyl_mom_calc_release(mc_cu);
  gkyl_mom_type_release(mt_cu);
  gkyl_vlasov_velocity_map_release(vmap_cu);
  gkyl_array_release(hamil_cu);
#endif
}

static void
check_prim_lbo_vlasov(int cdim, int vdim, int poly_order, bool expect_fast)
{
#ifdef GKYL_HAVE_CUDA
  const int pdim = cdim + vdim;
  double lo[6] = {0.0, 0.0, 0.0, -3.0, -3.0, -3.0};
  double hi[6] = {1.0, 1.0, 1.0, 3.0, 3.0, 3.0};
  int cells[6] = {3, 3, 3, 2, 2, 2};
  for (int d = 0; d < vdim; ++d) {
    lo[cdim + d] = -3.0;
    hi[cdim + d] = 3.0;
    cells[cdim + d] = 2;
  }
  struct gkyl_rect_grid cgrid, pgrid;
  gkyl_rect_grid_init(&cgrid, cdim, lo, hi, cells);
  gkyl_rect_grid_init(&pgrid, pdim, lo, hi, cells);
  int cghost[3] = {1, 1, 1};
  struct gkyl_range crng, crng_ext;
  gkyl_create_grid_ranges(&cgrid, cghost, &crng_ext, &crng);

  struct gkyl_basis cb, pb;
  if (poly_order == 1) {
    gkyl_cart_modal_tensor(&cb, cdim, 1);
    gkyl_cart_modal_tensor(&pb, pdim, 1);
  } else {
    gkyl_cart_modal_serendip(&cb, cdim, poly_order);
    gkyl_cart_modal_serendip(&pb, pdim, poly_order);
  }

  const int nc = cb.num_basis;
  const int n_moms = nc * (vdim + 2);
  const int n_prim = nc * (vdim + 1);

  struct gkyl_array *moms_h = gkyl_array_new(GKYL_DOUBLE, n_moms, crng_ext.volume);
  struct gkyl_array *moms2_h = gkyl_array_new(GKYL_DOUBLE, n_moms, crng_ext.volume);
  struct gkyl_array *prim_in_h = gkyl_array_new(GKYL_DOUBLE, n_prim, crng_ext.volume);
  struct gkyl_array *prim2_in_h = gkyl_array_new(GKYL_DOUBLE, n_prim, crng_ext.volume);
  struct gkyl_array *bcorr_h = gkyl_array_new(GKYL_DOUBLE, n_prim, crng_ext.volume);
  struct gkyl_array *nu_h = gkyl_array_new(GKYL_DOUBLE, nc, crng_ext.volume);
  struct gkyl_array *greene_h = gkyl_array_new(GKYL_DOUBLE, nc, crng_ext.volume);
  gkyl_array_clear(moms_h, 0.0);
  gkyl_array_clear(moms2_h, 0.0);
  gkyl_array_clear(prim_in_h, 0.0);
  gkyl_array_clear(prim2_in_h, 0.0);
  gkyl_array_clear(bcorr_h, 0.0);
  gkyl_array_clear(nu_h, 0.0);
  gkyl_array_clear(greene_h, 0.0);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &crng_ext);
  long c = 0;
  while (gkyl_range_iter_next(&iter)) {
    long idx = gkyl_range_idx(&crng_ext, iter.idx);
    double *m1 = gkyl_array_fetch(moms_h, idx);
    double *m2 = gkyl_array_fetch(moms2_h, idx);
    double *p1 = gkyl_array_fetch(prim_in_h, idx);
    double *p2 = gkyl_array_fetch(prim2_in_h, idx);
    double *bc = gkyl_array_fetch(bcorr_h, idx);
    double *nu = gkyl_array_fetch(nu_h, idx);
    double *gr = gkyl_array_fetch(greene_h, idx);
    double s = pow(2.0, 0.5 * cdim);
    // Positive M0 and M2 so linear systems are well-conditioned.
    m1[0] = (1.5 + 0.03 * (c % 5)) * s;
    m2[0] = (1.2 + 0.04 * (c % 7)) * s;
    m1[(vdim + 1) * nc] = (3.5 + 0.07 * (c % 5)) * s;
    m2[(vdim + 1) * nc] = (2.8 + 0.05 * (c % 7)) * s;
    nu[0] = 0.8 * s;
    gr[0] = 0.4 * s;
    for (int d = 0; d < vdim; ++d) {
      m1[(d + 1) * nc] = (0.15 * (d + 1) - 0.02 * (c % 3)) * s;
      m2[(d + 1) * nc] = (-0.1 * (d + 1) + 0.01 * (c % 4)) * s;
      p1[d * nc] = 0.1 * (d + 1) * s;
      p2[d * nc] = -0.05 * (d + 1) * s;
      bc[d * nc] = 0.01 * (d + 1) * s;
    }
    p1[vdim * nc] = 1.0 * s;
    p2[vdim * nc] = 0.9 * s;
    bc[vdim * nc] = 0.02 * s;
    for (int k = 1; k < nc; ++k) {
      m1[k] = 0.02 * k * ((c % 2) ? 1.0 : -1.0);
      m2[k] = 0.015 * k * ((c % 3) ? -1.0 : 1.0);
      nu[k] = 0.01 * k;
      gr[k] = 0.005 * k;
    }
    c++;
  }

  struct gkyl_array *moms_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, n_moms, crng_ext.volume);
  struct gkyl_array *moms2_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, n_moms, crng_ext.volume);
  struct gkyl_array *prim_in_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, n_prim, crng_ext.volume);
  struct gkyl_array *prim2_in_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, n_prim, crng_ext.volume);
  struct gkyl_array *bcorr_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, n_prim, crng_ext.volume);
  struct gkyl_array *nu_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, nc, crng_ext.volume);
  struct gkyl_array *greene_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, nc, crng_ext.volume);
  gkyl_array_copy(moms_d, moms_h);
  gkyl_array_copy(moms2_d, moms2_h);
  gkyl_array_copy(prim_in_d, prim_in_h);
  gkyl_array_copy(prim2_in_d, prim2_in_h);
  gkyl_array_copy(bcorr_d, bcorr_h);
  gkyl_array_copy(nu_d, nu_h);
  gkyl_array_copy(greene_d, greene_h);

  gkyl_prim_lbo_calc *self_h = gkyl_prim_lbo_vlasov_calc_new(&pgrid, &cb, &pb, &crng, false);
  gkyl_prim_lbo_calc *self_d = gkyl_prim_lbo_vlasov_calc_new(&pgrid, &cb, &pb, &crng, true);
  gkyl_prim_lbo_cross_calc *cross_h =
    gkyl_prim_lbo_vlasov_cross_calc_new(&pgrid, &cb, &pb, &crng, false);
  gkyl_prim_lbo_cross_calc *cross_d =
    gkyl_prim_lbo_vlasov_cross_calc_new(&pgrid, &cb, &pb, &crng, true);

  TEST_CHECK((self_d->advance_cu != prim_lbo_calc_advance_generic_cu) == expect_fast);
  TEST_CHECK((cross_d->advance_cu != prim_lbo_cross_calc_advance_generic_cu) == expect_fast);

  const double sentinel = -77.5;
  struct gkyl_array *out_sh = gkyl_array_new(GKYL_DOUBLE, n_prim, crng_ext.volume);
  struct gkyl_array *out_ch = gkyl_array_new(GKYL_DOUBLE, n_prim, crng_ext.volume);
  struct gkyl_array *out_sd = gkyl_array_cu_dev_new(GKYL_DOUBLE, n_prim, crng_ext.volume);
  struct gkyl_array *out_cd = gkyl_array_cu_dev_new(GKYL_DOUBLE, n_prim, crng_ext.volume);
  struct gkyl_array *out_sg = gkyl_array_new(GKYL_DOUBLE, n_prim, crng_ext.volume);
  struct gkyl_array *out_cg = gkyl_array_new(GKYL_DOUBLE, n_prim, crng_ext.volume);
  gkyl_array_clear(out_sh, sentinel);
  gkyl_array_clear(out_ch, sentinel);
  gkyl_array_clear(out_sd, sentinel);
  gkyl_array_clear(out_cd, sentinel);

  gkyl_prim_lbo_calc_advance(self_h, &crng, moms_h, bcorr_h, nu_h, out_sh);
  gkyl_prim_lbo_calc_advance(self_d, &crng, moms_d, bcorr_d, nu_d, out_sd);
  gkyl_prim_lbo_cross_calc_advance(
    cross_h, &crng, greene_h, 1.0, moms_h, prim_in_h, 2.0, moms2_h, prim2_in_h, bcorr_h, nu_h,
    out_ch
  );
  gkyl_prim_lbo_cross_calc_advance(
    cross_d, &crng, greene_d, 1.0, moms_d, prim_in_d, 2.0, moms2_d, prim2_in_d, bcorr_d, nu_d,
    out_cd
  );
  gkyl_array_copy(out_sg, out_sd);
  gkyl_array_copy(out_cg, out_cd);

  double err_s = rel_l2_range(out_sg, out_sh, &crng, n_prim);
  double err_c = rel_l2_range(out_cg, out_ch, &crng, n_prim);
  TEST_CHECK(err_s < 1e-12);
  TEST_MSG("self %dx%dv p%d err=%.3e", cdim, vdim, poly_order, err_s);
  TEST_CHECK(err_c < 1e-12);
  TEST_MSG("cross %dx%dv p%d err=%.3e", cdim, vdim, poly_order, err_c);
  TEST_CHECK(ghosts_preserved(out_sg, &crng_ext, &crng, sentinel));
  TEST_CHECK(ghosts_preserved(out_cg, &crng_ext, &crng, sentinel));

  gkyl_prim_lbo_calc_release(self_h);
  gkyl_prim_lbo_calc_release(self_d);
  gkyl_prim_lbo_cross_calc_release(cross_h);
  gkyl_prim_lbo_cross_calc_release(cross_d);
  struct gkyl_array *all[] = {moms_h, moms2_h, prim_in_h, prim2_in_h, bcorr_h, nu_h, greene_h,
                              moms_d, moms2_d, prim_in_d, prim2_in_d, bcorr_d, nu_d, greene_d,
                              out_sh, out_ch,  out_sd,    out_cd,     out_sg,  out_cg};
  for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); ++i) {
    gkyl_array_release(all[i]);
  }
#else
  (void)cdim;
  (void)vdim;
  (void)poly_order;
  (void)expect_fast;
#endif
}

static void
test_prim_lbo_vlasov_wave5(void)
{
  check_prim_lbo_vlasov(1, 3, 1, true);
  check_prim_lbo_vlasov(2, 2, 1, true);
  check_prim_lbo_vlasov(2, 3, 1, true);
  check_prim_lbo_vlasov(3, 3, 1, true);
  check_prim_lbo_vlasov(1, 2, 2, true);
  check_prim_lbo_vlasov(1, 3, 2, true);
  check_prim_lbo_vlasov(2, 2, 2, false);
}

TEST_LIST = {
  {"mom_calc_wave5_ser_p1", test_mom_calc_wave5_ser_p1},
  {"mom_calc_wave5_fallback", test_mom_calc_wave5_fallback},
  {"prim_lbo_vlasov_wave5", test_prim_lbo_vlasov_wave5},
  {NULL, NULL},
};
