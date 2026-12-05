#include <acutest.h>
#include <math.h>
#include <stdbool.h>
#include <stdlib.h>

#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_vlasov_calc_hamil.h>
#include <gkyl_mom_calc.h>
#include <gkyl_mom_vlasov.h>
#include <gkyl_mom_vlasov_lowd_ser_p2_priv.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
#include <gkyl_vlasov_lte_moments.h>
#include <gkyl_vlasov_velocity_map.h>

static void
nonident_vmap_fn(double t, const double *xn, double *fout, void *ctx)
{
  (void)t;
  (void)ctx;
  fout[0] = xn[0] + 0.05 * xn[0] * xn[0] * xn[0];
}

static void
test_mom_vlasov_lowd_ser_p2_predicates(void)
{
  struct gkyl_basis cb1, pb1, cb2, pb2, cb1_p1, pb1_p1, cb1_ten, pb1_ten, pb1_3v, pb2_3v, pb1_1v;
  gkyl_cart_modal_serendip(&cb1, 1, 2);
  gkyl_cart_modal_serendip(&pb1, 3, 2);
  gkyl_cart_modal_serendip(&cb2, 2, 2);
  gkyl_cart_modal_serendip(&pb2, 4, 2);
  gkyl_cart_modal_serendip(&cb1_p1, 1, 1);
  gkyl_cart_modal_serendip(&pb1_p1, 3, 1);
  gkyl_cart_modal_tensor(&cb1_ten, 1, 2);
  gkyl_cart_modal_tensor(&pb1_ten, 3, 2);
  gkyl_cart_modal_serendip(&pb1_3v, 4, 2);
  gkyl_cart_modal_serendip(&pb2_3v, 5, 2);
  gkyl_cart_modal_serendip(&pb1_1v, 2, 2);

  struct gkyl_basis vbasis_ser, vbasis_ten;
  gkyl_cart_modal_serendip(&vbasis_ser, 2, 2);
  gkyl_cart_modal_tensor(&vbasis_ten, 2, 2);

  double vlower[] = {-4.0, -4.0};
  double vupper[] = {4.0, 4.0};
  int vcells[] = {4, 4};
  struct gkyl_rect_grid vgrid;
  gkyl_rect_grid_init(&vgrid, 2, vlower, vupper, vcells);
  struct gkyl_range vrange;
  gkyl_range_init_from_shape1(&vrange, 2, vcells);

  struct gkyl_vlasov_velocity_map_inp ident_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_velocity_map_inp nonident_inp[GKYL_MAX_CDIM] = {0};
  nonident_inp[0].eval_vmap = nonident_vmap_fn;

  struct gkyl_vlasov_velocity_map *vmap_ident =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrange, &vbasis_ser, ident_inp, false, false);
  struct gkyl_vlasov_velocity_map *vmap_nonident =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrange, &vbasis_ser, nonident_inp, false, false);
  struct gkyl_vlasov_velocity_map *vmap_cubic =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrange, &vbasis_ten, ident_inp, false, false);

  // Check num_mom helper for 2v.
  TEST_CHECK(gkyl_mom_vlasov_lowd_ser_p2_num_mom(GKYL_F_MOMENT_M0M1M2, true) == 4);
  TEST_CHECK(gkyl_mom_vlasov_lowd_ser_p2_num_mom(GKYL_F_MOMENT_M0, true) == 0);
  TEST_CHECK(gkyl_mom_vlasov_lowd_ser_p2_num_mom(GKYL_F_MOMENT_M0, false) == 1);
  TEST_CHECK(gkyl_mom_vlasov_lowd_ser_p2_num_mom(GKYL_F_MOMENT_M1, false) == 2);
  TEST_CHECK(gkyl_mom_vlasov_lowd_ser_p2_num_mom(GKYL_F_MOMENT_M1_FROM_H, false) == 2);
  TEST_CHECK(gkyl_mom_vlasov_lowd_ser_p2_num_mom(GKYL_F_MOMENT_M2, false) == 1);
  TEST_CHECK(gkyl_mom_vlasov_lowd_ser_p2_num_mom(GKYL_F_MOMENT_ENERGY, false) == 1);
  TEST_CHECK(gkyl_mom_vlasov_lowd_ser_p2_num_mom(GKYL_F_MOMENT_M0M1M2, false) == 4);
  TEST_CHECK(gkyl_mom_vlasov_lowd_ser_p2_num_mom(GKYL_F_MOMENT_M2IJ, false) == 3);
  TEST_CHECK(gkyl_mom_vlasov_lowd_ser_p2_num_mom(GKYL_F_MOMENT_LTE, false) == 0);
  TEST_CHECK(gkyl_mom_vlasov_lowd_ser_p2_num_mom(GKYL_F_MOMENT_M3, false) == 0);
  TEST_CHECK(gkyl_mom_vlasov_lowd_ser_p2_num_mom(GKYL_F_MOMENT_M3IJK, false) == 0);

  // CPU always rejected.
  TEST_CHECK(!gkyl_mom_vlasov_lowd_ser_p2_supported(
    &cb1, &pb1, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, vmap_ident, GKYL_F_MOMENT_M0M1M2, true,
    0.0, 0.0, false
  ));
  TEST_CHECK(!gkyl_mom_vlasov_lowd_ser_p2_supported(
    &cb2, &pb2, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, vmap_ident, GKYL_F_MOMENT_M0, false, 0.0,
    0.0, false
  ));

#ifdef GKYL_HAVE_CUDA
  bool expect_ok = true;
#else
  bool expect_ok = false;
#endif

  enum gkyl_distribution_moments ok_modal[] = {GKYL_F_MOMENT_M0,        GKYL_F_MOMENT_M1,
                                               GKYL_F_MOMENT_M1_FROM_H, GKYL_F_MOMENT_M2,
                                               GKYL_F_MOMENT_ENERGY,    GKYL_F_MOMENT_M0M1M2,
                                               GKYL_F_MOMENT_M2IJ};
  for (size_t i = 0; i < sizeof(ok_modal) / sizeof(ok_modal[0]); ++i) {
    TEST_CHECK(
      gkyl_mom_vlasov_lowd_ser_p2_supported(
        &cb1, &pb1, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, vmap_ident, ok_modal[i], false, 0.0,
        0.0, true
      ) == expect_ok
    );
    TEST_CHECK(
      gkyl_mom_vlasov_lowd_ser_p2_supported(
        &cb2, &pb2, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, vmap_ident, ok_modal[i], false, 0.0,
        0.0, true
      ) == expect_ok
    );
  }
  TEST_CHECK(
    gkyl_mom_vlasov_lowd_ser_p2_supported(
      &cb1, &pb1, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, vmap_ident, GKYL_F_MOMENT_M0M1M2, true,
      0.0, 0.0, true
    ) == expect_ok
  );
  TEST_CHECK(
    gkyl_mom_vlasov_lowd_ser_p2_supported(
      &cb2, &pb2, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, vmap_ident, GKYL_F_MOMENT_M0M1M2, true,
      0.0, 0.0, true
    ) == expect_ok
  );

  // Rejects across every contract dimension.
  TEST_CHECK(!gkyl_mom_vlasov_lowd_ser_p2_supported(
    &cb1_p1, &pb1_p1, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, vmap_ident, GKYL_F_MOMENT_M0,
    false, 0.0, 0.0, true
  ));
  TEST_CHECK(!gkyl_mom_vlasov_lowd_ser_p2_supported(
    &cb1_ten, &pb1_ten, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, vmap_ident, GKYL_F_MOMENT_M0,
    false, 0.0, 0.0, true
  ));
  TEST_CHECK(!gkyl_mom_vlasov_lowd_ser_p2_supported(
    &cb1, &pb1_3v, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, vmap_ident, GKYL_F_MOMENT_M0, false,
    0.0, 0.0, true
  ));
  TEST_CHECK(!gkyl_mom_vlasov_lowd_ser_p2_supported(
    &cb2, &pb2_3v, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, vmap_ident, GKYL_F_MOMENT_M0, false,
    0.0, 0.0, true
  ));
  TEST_CHECK(!gkyl_mom_vlasov_lowd_ser_p2_supported(
    &cb1, &pb1_1v, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, vmap_ident, GKYL_F_MOMENT_M0, false,
    0.0, 0.0, true
  ));
  TEST_CHECK(!gkyl_mom_vlasov_lowd_ser_p2_supported(
    &cb1, &pb1, GKYL_MODEL_SR, GKYL_HAMIL_VEL_SPARSE, vmap_ident, GKYL_F_MOMENT_M0, false, 0.0, 0.0,
    true
  ));
  TEST_CHECK(!gkyl_mom_vlasov_lowd_ser_p2_supported(
    &cb1, &pb1, GKYL_MODEL_CANONICAL_PB, GKYL_HAMIL_VEL_SPARSE, vmap_ident, GKYL_F_MOMENT_M0, false,
    0.0, 0.0, true
  ));
  TEST_CHECK(!gkyl_mom_vlasov_lowd_ser_p2_supported(
    &cb1, &pb1, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_DENSE, vmap_ident, GKYL_F_MOMENT_M0, false, 0.0,
    0.0, true
  ));
  TEST_CHECK(!gkyl_mom_vlasov_lowd_ser_p2_supported(
    &cb1, &pb1, GKYL_MODEL_DEFAULT, GKYL_HAMIL_PHASE, vmap_ident, GKYL_F_MOMENT_M0, false, 0.0, 0.0,
    true
  ));
  TEST_CHECK(!gkyl_mom_vlasov_lowd_ser_p2_supported(
    &cb1, &pb1, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, NULL, GKYL_F_MOMENT_M0, false, 0.0, 0.0,
    true
  ));
  TEST_CHECK(!gkyl_mom_vlasov_lowd_ser_p2_supported(
    &cb1, &pb1, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, vmap_nonident, GKYL_F_MOMENT_M0, false,
    0.0, 0.0, true
  ));
  TEST_CHECK(!gkyl_mom_vlasov_lowd_ser_p2_supported(
    &cb1, &pb1, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, vmap_cubic, GKYL_F_MOMENT_M0, false, 0.0,
    0.0, true
  ));
  TEST_CHECK(!gkyl_mom_vlasov_lowd_ser_p2_supported(
    &cb1, &pb1, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, vmap_ident, GKYL_F_MOMENT_M0, false,
    1e-3, 0.0, true
  ));
  TEST_CHECK(!gkyl_mom_vlasov_lowd_ser_p2_supported(
    &cb1, &pb1, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, vmap_ident, GKYL_F_MOMENT_M0, false, 0.0,
    1e-6, true
  ));
  TEST_CHECK(!gkyl_mom_vlasov_lowd_ser_p2_supported(
    &cb1, &pb1, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, vmap_ident, GKYL_F_MOMENT_LTE, false,
    0.0, 0.0, true
  ));
  TEST_CHECK(!gkyl_mom_vlasov_lowd_ser_p2_supported(
    &cb1, &pb1, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, vmap_ident, GKYL_F_MOMENT_M3, false, 0.0,
    0.0, true
  ));
  TEST_CHECK(!gkyl_mom_vlasov_lowd_ser_p2_supported(
    &cb1, &pb1, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, vmap_ident, GKYL_F_MOMENT_M0, true, 0.0,
    0.0, true
  ));

  gkyl_vlasov_velocity_map_release(vmap_ident);
  gkyl_vlasov_velocity_map_release(vmap_nonident);
  gkyl_vlasov_velocity_map_release(vmap_cubic);
}

#ifdef GKYL_HAVE_CUDA

static double
calc_rel_l2_on_range(
  const struct gkyl_array *a, const struct gkyl_array *b, const struct gkyl_range *rng,
  double *out_max_abs, double *out_ref_inf
)
{
  double diff_sq = 0.0, ref_sq = 0.0, max_abs = 0.0, ref_inf = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, rng);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(rng, iter.idx);
    const double *ad = gkyl_array_cfetch(a, loc);
    const double *bd = gkyl_array_cfetch(b, loc);
    for (size_t k = 0; k < a->ncomp; ++k) {
      double d = fabs(ad[k] - bd[k]);
      double r = fabs(bd[k]);
      diff_sq += d * d;
      ref_sq += r * r;
      if (d > max_abs) {
        max_abs = d;
      }
      if (r > ref_inf) {
        ref_inf = r;
      }
    }
  }
  if (out_max_abs) {
    *out_max_abs = max_abs;
  }
  if (out_ref_inf) {
    *out_ref_inf = ref_inf;
  }
  if (ref_sq == 0.0) {
    return diff_sq == 0.0 ? 0.0 : 1.0;
  }
  return sqrt(diff_sq / ref_sq);
}

static void
check_ghosts_untouched(
  const struct gkyl_array *arr, const struct gkyl_range *ext_rng, const struct gkyl_range *int_rng,
  double sentinel
)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, ext_rng);
  while (gkyl_range_iter_next(&iter)) {
    if (gkyl_range_contains_idx(int_rng, iter.idx)) {
      continue;
    }
    long loc = gkyl_range_idx(ext_rng, iter.idx);
    const double *d = gkyl_array_cfetch(arr, loc);
    for (size_t k = 0; k < arr->ncomp; ++k) {
      TEST_CHECK(d[k] == sentinel);
      TEST_MSG("Ghost corrupted at loc=%ld k=%zu: got %.17g want %.17g", loc, k, d[k], sentinel);
    }
  }
}

static void
run_mom_parity_test(int cdim, int nvx, int nvy, bool shifted_mpi)
{
  int vdim = 2;
  int pdim = cdim + vdim;
  int poly_order = 2;

  struct gkyl_basis cbasis, vbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, poly_order);
  gkyl_cart_modal_serendip(&vbasis, vdim, poly_order);
  gkyl_cart_modal_serendip(&pbasis, pdim, poly_order);

  double plower[4] = {0}, pupper[4] = {0};
  int pcells[4] = {0}, nghost[4] = {0};
  if (cdim == 1) {
    plower[0] = -1.2;
    pupper[0] = 2.3;
    pcells[0] = 7;
    nghost[0] = 1;
  } else {
    plower[0] = -1.2;
    pupper[0] = 2.3;
    plower[1] = 0.5;
    pupper[1] = 3.1;
    pcells[0] = 5;
    pcells[1] = 4;
    nghost[0] = 1;
    nghost[1] = 1;
  }
  double vlower[2] = {-4.5, -3.5};
  double vupper[2] = {5.5, 4.5};
  int vcells[2] = {nvx, nvy};
  for (int d = 0; d < 2; ++d) {
    plower[cdim + d] = vlower[d];
    pupper[cdim + d] = vupper[d];
    pcells[cdim + d] = vcells[d];
    nghost[cdim + d] = 0;
  }

  struct gkyl_rect_grid pgrid, vgrid;
  gkyl_rect_grid_init(&pgrid, pdim, plower, pupper, pcells);
  gkyl_rect_grid_init(&vgrid, vdim, vlower, vupper, vcells);

  struct gkyl_range crng_ext, crng, vrng, prng_ext, prng;
  if (shifted_mpi) {
    int c_ext_lo[2] = {13, 19};
    int c_ext_hi[2] = {13 + pcells[0] + 2 * nghost[0] - 1, 19 + pcells[1] + 2 * nghost[1] - 1};
    int c_lo[2] = {13 + nghost[0], 19 + nghost[1]};
    int c_hi[2] = {c_lo[0] + pcells[0] - 1, c_lo[1] + pcells[1] - 1};
    gkyl_range_init(&crng_ext, cdim, c_ext_lo, c_ext_hi);
    gkyl_sub_range_init(&crng, &crng_ext, c_lo, c_hi);

    int v_lo[2] = {1, 1};
    int v_hi[2] = {vcells[0], vcells[1]};
    gkyl_range_init(&vrng, vdim, v_lo, v_hi);

    int p_ext_lo[4], p_ext_hi[4], p_lo[4], p_hi[4];
    for (int d = 0; d < cdim; ++d) {
      p_ext_lo[d] = c_ext_lo[d];
      p_ext_hi[d] = c_ext_hi[d];
      p_lo[d] = c_lo[d];
      p_hi[d] = c_hi[d];
    }
    for (int d = 0; d < vdim; ++d) {
      p_ext_lo[cdim + d] = v_lo[d];
      p_ext_hi[cdim + d] = v_hi[d];
      p_lo[cdim + d] = v_lo[d];
      p_hi[cdim + d] = v_hi[d];
    }
    gkyl_range_init(&prng_ext, pdim, p_ext_lo, p_ext_hi);
    gkyl_sub_range_init(&prng, &prng_ext, p_lo, p_hi);
  } else {
    gkyl_create_grid_ranges(&pgrid, nghost, &prng_ext, &prng);
    struct gkyl_rect_grid cgrid;
    gkyl_rect_grid_init(&cgrid, cdim, plower, pupper, pcells);
    gkyl_create_grid_ranges(&cgrid, nghost, &crng_ext, &crng);
    gkyl_range_init_from_shape1(&vrng, vdim, vcells);
  }

  struct gkyl_vlasov_velocity_map_inp vmap_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_velocity_map *vmap_ho =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_inp, false, false);
  struct gkyl_vlasov_velocity_map *vmap_cu =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_inp, false, true);

  struct gkyl_array *hamil_ho = gkyl_array_new(GKYL_DOUBLE, vbasis.num_basis, vrng.volume);
  struct gkyl_array *hamil_inv_ho = gkyl_array_new(GKYL_DOUBLE, vbasis.num_basis, vrng.volume);
  gkyl_dg_vlasov_calc_hamil(
    &vgrid, &vbasis, &vrng, GKYL_MODEL_DEFAULT, vmap_ho, hamil_ho, hamil_inv_ho, false
  );

  struct gkyl_array *hamil_cu = gkyl_array_cu_dev_new(GKYL_DOUBLE, vbasis.num_basis, vrng.volume);
  struct gkyl_array *hamil_inv_cu =
    gkyl_array_cu_dev_new(GKYL_DOUBLE, vbasis.num_basis, vrng.volume);
  gkyl_dg_vlasov_calc_hamil(
    &vgrid, &vbasis, &vrng, GKYL_MODEL_DEFAULT, vmap_cu, hamil_cu, hamil_inv_cu, true
  );

  struct gkyl_array *fin_ho = gkyl_array_new(GKYL_DOUBLE, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *fin_cu = gkyl_array_cu_dev_new(GKYL_DOUBLE, pbasis.num_basis, prng_ext.volume);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &prng_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&prng_ext, iter.idx);
    double *fd = gkyl_array_fetch(fin_ho, loc);
    bool inside = gkyl_range_contains_idx(&prng, iter.idx);
    for (size_t k = 0; k < fin_ho->ncomp; ++k) {
      if (inside) {
        double arg = 0.13 * (double)(loc + 1) + 0.37 * (double)(k + 1);
        fd[k] = (k == 0 ? 1.5 : 0.0) + 0.4 * sin(arg) + 0.2 * cos(1.7 * arg);
      } else {
        fd[k] = 1e6 + (double)k;
      }
    }
  }
  gkyl_array_copy(fin_cu, fin_ho);

  struct {
    enum gkyl_distribution_moments mom_type;
    bool is_integrated;
    const char *label;
  } cases[] = {
    {GKYL_F_MOMENT_M0M1M2, true, "int_five"}, {GKYL_F_MOMENT_M0, false, "M0"},
    {GKYL_F_MOMENT_M1, false, "M1"},          {GKYL_F_MOMENT_M1_FROM_H, false, "M1_FROM_H"},
    {GKYL_F_MOMENT_M2, false, "M2"},          {GKYL_F_MOMENT_ENERGY, false, "ENERGY"},
    {GKYL_F_MOMENT_M0M1M2, false, "five"},    {GKYL_F_MOMENT_M2IJ, false, "M2IJ"}
  };

  const double ghost_sentinel = 777.25;

  for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
    TEST_CHECK(gkyl_mom_vlasov_lowd_ser_p2_supported(
      &cbasis, &pbasis, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, vmap_cu, cases[ci].mom_type,
      cases[ci].is_integrated, 0.0, 0.0, true
    ));

    int num_mom = gkyl_mom_vlasov_lowd_ser_p2_num_mom(cases[ci].mom_type, cases[ci].is_integrated);
    size_t out_ncomp = cases[ci].is_integrated ? (size_t)num_mom :
                                                 (size_t)(num_mom * cbasis.num_basis);

    struct gkyl_mom_vlasov_inp inp_ho = {
      .conf_basis = &cbasis,
      .phase_basis = &pbasis,
      .vel_range = &vrng,
      .vel_map = vmap_ho,
      .hamil_range = &vrng,
      .hamil = hamil_ho,
      .model_id = GKYL_MODEL_DEFAULT,
      .hamil_id = GKYL_HAMIL_VEL_SPARSE,
      .mom_type = cases[ci].mom_type,
      .use_gpu = false,
    };
    struct gkyl_mom_type *mt_ho = cases[ci].is_integrated ? gkyl_int_mom_vlasov_inew(&inp_ho) :
                                                            gkyl_mom_vlasov_inew(&inp_ho);
    struct gkyl_mom_calc *mc_ho = gkyl_mom_calc_new(&pgrid, mt_ho, false);

    struct gkyl_mom_vlasov_inp inp_cu = inp_ho;
    inp_cu.vel_map = vmap_cu;
    inp_cu.hamil = hamil_cu;
    inp_cu.use_gpu = true;
    struct gkyl_mom_type *mt_cu = cases[ci].is_integrated ? gkyl_int_mom_vlasov_inew(&inp_cu) :
                                                            gkyl_mom_vlasov_inew(&inp_cu);
    struct gkyl_mom_calc *mc_cu = gkyl_mom_calc_new(&pgrid, mt_cu, true);

    struct gkyl_array *m_ref = gkyl_array_new(GKYL_DOUBLE, out_ncomp, crng_ext.volume);
    struct gkyl_array *m_stock_cu = gkyl_array_cu_dev_new(GKYL_DOUBLE, out_ncomp, crng_ext.volume);
    struct gkyl_array *m_stock_ho = gkyl_array_new(GKYL_DOUBLE, out_ncomp, crng_ext.volume);
    struct gkyl_array *m_fast_cu = gkyl_array_cu_dev_new(GKYL_DOUBLE, out_ncomp, crng_ext.volume);
    struct gkyl_array *m_fast_ho = gkyl_array_new(GKYL_DOUBLE, out_ncomp, crng_ext.volume);

    gkyl_array_clear(m_ref, ghost_sentinel);
    gkyl_array_clear(m_stock_cu, ghost_sentinel);
    gkyl_array_clear(m_fast_cu, ghost_sentinel);

    gkyl_mom_calc_advance(mc_ho, &prng, &crng, fin_ho, m_ref);
    gkyl_mom_calc_advance(mc_cu, &prng, &crng, fin_cu, m_stock_cu);

    struct gkyl_mom_vlasov_lowd_ser_p2_cfg cfg = {
      .phase_grid = pgrid,
      .vel_range = vrng,
      .hamil_range = vrng,
      .vel_map = vmap_cu,
      .hamil = hamil_cu,
      .cdim = cdim,
      .mom_type = cases[ci].mom_type,
      .is_integrated = cases[ci].is_integrated,
    };
    gkyl_mom_vlasov_lowd_ser_p2_advance_cu(&cfg, &prng, &crng, fin_cu, m_fast_cu);

    gkyl_array_copy(m_stock_ho, m_stock_cu);
    gkyl_array_copy(m_fast_ho, m_fast_cu);

    double max_abs = 0.0, ref_inf = 0.0;
    double rel_l2_cpu = calc_rel_l2_on_range(m_fast_ho, m_ref, &crng, &max_abs, &ref_inf);
    TEST_CHECK(rel_l2_cpu <= 1e-13);
    TEST_MSG(
      "%dx2v (%dx%d) shift=%d %s vs CPU: rel_l2=%.3e max_abs=%.3e ref_inf=%.3e", cdim, nvx, nvy,
      (int)shifted_mpi, cases[ci].label, rel_l2_cpu, max_abs, ref_inf
    );

    double rel_l2_gpu = calc_rel_l2_on_range(m_fast_ho, m_stock_ho, &crng, &max_abs, &ref_inf);
    TEST_CHECK(rel_l2_gpu <= 1e-13);
    TEST_MSG(
      "%dx2v (%dx%d) shift=%d %s vs stock GPU: rel_l2=%.3e max_abs=%.3e ref_inf=%.3e", cdim, nvx,
      nvy, (int)shifted_mpi, cases[ci].label, rel_l2_gpu, max_abs, ref_inf
    );

    check_ghosts_untouched(m_fast_ho, &crng_ext, &crng, ghost_sentinel);

    if (ci == 0 || ci == 6) {
      int empty_lo[4], empty_hi[4];
      for (int d = 0; d < pdim; ++d) {
        empty_lo[d] = prng.lower[d];
        empty_hi[d] = prng.upper[d];
      }
      empty_hi[0] = empty_lo[0] - 1;
      struct gkyl_range prng_empty;
      gkyl_sub_range_init(&prng_empty, &prng_ext, empty_lo, empty_hi);
      TEST_CHECK(prng_empty.volume == 0);

      gkyl_array_clear(m_fast_cu, ghost_sentinel);
      gkyl_array_clear_range(m_fast_cu, 999.5, &crng);
      gkyl_mom_vlasov_lowd_ser_p2_advance_cu(&cfg, &prng_empty, &crng, fin_cu, m_fast_cu);
      gkyl_array_copy(m_fast_ho, m_fast_cu);

      struct gkyl_range_iter citer;
      gkyl_range_iter_init(&citer, &crng);
      while (gkyl_range_iter_next(&citer)) {
        long loc = gkyl_range_idx(&crng, citer.idx);
        const double *d = gkyl_array_cfetch(m_fast_ho, loc);
        for (size_t k = 0; k < out_ncomp; ++k) {
          TEST_CHECK(d[k] == 0.0);
        }
      }
      check_ghosts_untouched(m_fast_ho, &crng_ext, &crng, ghost_sentinel);

      int sub_lo[4], sub_hi[4];
      for (int d = 0; d < pdim; ++d) {
        sub_lo[d] = prng.lower[d];
        sub_hi[d] = prng.upper[d];
      }
      sub_lo[0] = prng.lower[0] + 1;
      sub_hi[0] = prng.upper[0] - 1;
      struct gkyl_range prng_sub, crng_sub;
      gkyl_sub_range_init(&prng_sub, &prng_ext, sub_lo, sub_hi);
      gkyl_sub_range_init(&crng_sub, &crng_ext, sub_lo, sub_hi);

      gkyl_array_clear(m_ref, ghost_sentinel);
      gkyl_array_clear(m_stock_cu, ghost_sentinel);
      gkyl_array_clear_range(m_stock_cu, 555.25, &crng);
      gkyl_array_clear(m_fast_cu, ghost_sentinel);
      gkyl_array_clear_range(m_fast_cu, 555.25, &crng);
      gkyl_mom_calc_advance(mc_ho, &prng_sub, &crng_sub, fin_ho, m_ref);
      gkyl_mom_calc_advance(mc_cu, &prng_sub, &crng, fin_cu, m_stock_cu);
      gkyl_mom_vlasov_lowd_ser_p2_advance_cu(&cfg, &prng_sub, &crng, fin_cu, m_fast_cu);
      gkyl_array_copy(m_stock_ho, m_stock_cu);
      gkyl_array_copy(m_fast_ho, m_fast_cu);

      double rel_sub_gpu = calc_rel_l2_on_range(m_fast_ho, m_stock_ho, &crng, &max_abs, &ref_inf);
      TEST_CHECK(rel_sub_gpu <= 1e-13);
      TEST_MSG(
        "%dx2v partial subrange %s vs stock GPU: rel_l2=%.3e", cdim, cases[ci].label, rel_sub_gpu
      );
      double rel_sub_cpu = calc_rel_l2_on_range(m_fast_ho, m_ref, &crng_sub, &max_abs, &ref_inf);
      TEST_CHECK(rel_sub_cpu <= 1e-13);
      TEST_MSG(
        "%dx2v partial subrange %s vs CPU on crng_sub: rel_l2=%.3e", cdim, cases[ci].label,
        rel_sub_cpu
      );
      gkyl_range_iter_init(&citer, &crng);
      while (gkyl_range_iter_next(&citer)) {
        if (gkyl_range_contains_idx(&crng_sub, citer.idx)) {
          continue;
        }
        long loc = gkyl_range_idx(&crng, citer.idx);
        const double *d = gkyl_array_cfetch(m_fast_ho, loc);
        for (size_t k = 0; k < out_ncomp; ++k) {
          TEST_CHECK(d[k] == 0.0);
        }
      }
      check_ghosts_untouched(m_fast_ho, &crng_ext, &crng, ghost_sentinel);
    }

    gkyl_array_release(m_ref);
    gkyl_array_release(m_stock_cu);
    gkyl_array_release(m_stock_ho);
    gkyl_array_release(m_fast_cu);
    gkyl_array_release(m_fast_ho);
    gkyl_mom_calc_release(mc_ho);
    gkyl_mom_type_release(mt_ho);
    gkyl_mom_calc_release(mc_cu);
    gkyl_mom_type_release(mt_cu);
  }

  // Test gkyl_vlasov_lte_moments wiring (uses lowd ser p2 fast path on GPU).
  struct gkyl_vlasov_lte_moments_inp lte_inp_ho = {
    .phase_grid = &pgrid,
    .vel_grid = &vgrid,
    .conf_basis = &cbasis,
    .vel_basis = &vbasis,
    .phase_basis = &pbasis,
    .conf_range = &crng,
    .conf_range_ext = &crng_ext,
    .vel_range = &vrng,
    .phase_range = &prng,
    .vel_map = vmap_ho,
    .hamil_range = &vrng,
    .hamil = hamil_ho,
    .model_id = GKYL_MODEL_DEFAULT,
    .hamil_id = GKYL_HAMIL_VEL_SPARSE,
    .use_gpu = false,
  };
  struct gkyl_vlasov_lte_moments_inp lte_inp_cu = lte_inp_ho;
  lte_inp_cu.vel_map = vmap_cu;
  lte_inp_cu.hamil = hamil_cu;
  lte_inp_cu.use_gpu = true;

  struct gkyl_vlasov_lte_moments *lte_ho = gkyl_vlasov_lte_moments_inew(&lte_inp_ho);
  struct gkyl_vlasov_lte_moments *lte_cu = gkyl_vlasov_lte_moments_inew(&lte_inp_cu);

  struct gkyl_array *dens_ho = gkyl_array_new(GKYL_DOUBLE, cbasis.num_basis, crng_ext.volume);
  struct gkyl_array *dens_cu =
    gkyl_array_cu_dev_new(GKYL_DOUBLE, cbasis.num_basis, crng_ext.volume);
  struct gkyl_array *dens_cu_ho = gkyl_array_new(GKYL_DOUBLE, cbasis.num_basis, crng_ext.volume);

  gkyl_vlasov_lte_density_moment_advance(lte_ho, &prng, &crng, fin_ho, dens_ho);
  gkyl_vlasov_lte_density_moment_advance(lte_cu, &prng, &crng, fin_cu, dens_cu);
  gkyl_array_copy(dens_cu_ho, dens_cu);

  double lte_dens_rel = calc_rel_l2_on_range(dens_cu_ho, dens_ho, &crng, NULL, NULL);
  TEST_CHECK(lte_dens_rel <= 1e-13);
  TEST_MSG("%dx2v shift=%d LTE density rel_l2=%.3e", cdim, (int)shifted_mpi, lte_dens_rel);

  size_t lte_ncomp = (size_t)((vdim + 2) * cbasis.num_basis);
  struct gkyl_array *lte_m_ho = gkyl_array_new(GKYL_DOUBLE, lte_ncomp, crng_ext.volume);
  struct gkyl_array *lte_m_cu = gkyl_array_cu_dev_new(GKYL_DOUBLE, lte_ncomp, crng_ext.volume);
  struct gkyl_array *lte_m_cu_ho = gkyl_array_new(GKYL_DOUBLE, lte_ncomp, crng_ext.volume);

  gkyl_vlasov_lte_moments_advance(lte_ho, &prng, &crng, fin_ho, lte_m_ho);
  gkyl_vlasov_lte_moments_advance(lte_cu, &prng, &crng, fin_cu, lte_m_cu);
  gkyl_array_copy(lte_m_cu_ho, lte_m_cu);

  double lte_m_rel = calc_rel_l2_on_range(lte_m_cu_ho, lte_m_ho, &crng, NULL, NULL);
  TEST_CHECK(lte_m_rel <= 1e-13);
  TEST_MSG("%dx2v shift=%d LTE moments rel_l2=%.3e", cdim, (int)shifted_mpi, lte_m_rel);

  gkyl_array_release(dens_ho);
  gkyl_array_release(dens_cu);
  gkyl_array_release(dens_cu_ho);
  gkyl_array_release(lte_m_ho);
  gkyl_array_release(lte_m_cu);
  gkyl_array_release(lte_m_cu_ho);
  gkyl_vlasov_lte_moments_release(lte_ho);
  gkyl_vlasov_lte_moments_release(lte_cu);
  gkyl_array_release(fin_ho);
  gkyl_array_release(fin_cu);
  gkyl_array_release(hamil_ho);
  gkyl_array_release(hamil_inv_ho);
  gkyl_array_release(hamil_cu);
  gkyl_array_release(hamil_inv_cu);
  gkyl_vlasov_velocity_map_release(vmap_ho);
  gkyl_vlasov_velocity_map_release(vmap_cu);
}

static void
test_mom_vlasov_lowd_ser_p2_1x2v_cu(void)
{
  run_mom_parity_test(1, 16, 2, false); // Raman T1 narrow vy=2
  run_mom_parity_test(1, 7, 5, true); // Odd + shifted MPI
  run_mom_parity_test(1, 1, 1, false); // 1x1 edge
}

static void
test_mom_vlasov_lowd_ser_p2_2x2v_cu(void)
{
  run_mom_parity_test(2, 6, 5, false);
  run_mom_parity_test(2, 5, 4, true);
  run_mom_parity_test(2, 1, 1, false);
}

#endif

TEST_LIST = {
  {"mom_vlasov_lowd_ser_p2_predicates", test_mom_vlasov_lowd_ser_p2_predicates},
#ifdef GKYL_HAVE_CUDA
  {"mom_vlasov_lowd_ser_p2_1x2v_cu", test_mom_vlasov_lowd_ser_p2_1x2v_cu},
  {"mom_vlasov_lowd_ser_p2_2x2v_cu", test_mom_vlasov_lowd_ser_p2_2x2v_cu},
#endif
  {NULL, NULL}
};
