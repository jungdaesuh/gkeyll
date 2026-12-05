#include <acutest.h>

#include <math.h>
#include <stdbool.h>
#include <stdlib.h>

#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_dg_maxwell.h>
#include <gkyl_dg_maxwell_ser_p2_priv.h>
#include <gkyl_hyper_dg.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_vlasov_position_map.h>

static void
test_dg_maxwell_ser_p2_supported(void)
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    struct gkyl_basis b_ser_p2, b_ser_p1;
    gkyl_cart_modal_serendip(&b_ser_p2, cdim, 2);
    gkyl_cart_modal_serendip(&b_ser_p1, cdim, 1);

    // CPU builds always return false; CUDA builds return true iff GPU + ser p2 + E_B.
    TEST_CHECK(!gkyl_dg_maxwell_ser_p2_supported(&b_ser_p2, GKYL_FIELD_E_B, false));
    TEST_CHECK(!gkyl_dg_maxwell_ser_p2_supported(&b_ser_p1, GKYL_FIELD_E_B, true));
    TEST_CHECK(!gkyl_dg_maxwell_ser_p2_supported(&b_ser_p2, GKYL_FIELD_GR_D_B, true));
    TEST_CHECK(!gkyl_dg_maxwell_ser_p2_supported(&b_ser_p2, GKYL_FIELD_PHI, true));
    TEST_CHECK(!gkyl_dg_maxwell_ser_p2_supported(&b_ser_p2, GKYL_FIELD_NULL, true));
    TEST_CHECK(!gkyl_dg_maxwell_ser_p2_supported(0, GKYL_FIELD_E_B, true));

#ifdef GKYL_HAVE_CUDA
    TEST_CHECK(gkyl_dg_maxwell_ser_p2_supported(&b_ser_p2, GKYL_FIELD_E_B, true));
#else
    TEST_CHECK(!gkyl_dg_maxwell_ser_p2_supported(&b_ser_p2, GKYL_FIELD_E_B, true));
#endif

    if (cdim >= 2) {
      struct gkyl_basis b_ten_p2;
      gkyl_cart_modal_tensor(&b_ten_p2, cdim, 2);
      TEST_CHECK(!gkyl_dg_maxwell_ser_p2_supported(&b_ten_p2, GKYL_FIELD_E_B, true));
    }
    if (cdim <= 2) {
      struct gkyl_basis b_ser_p3;
      gkyl_cart_modal_serendip(&b_ser_p3, cdim, 3);
      TEST_CHECK(!gkyl_dg_maxwell_ser_p2_supported(&b_ser_p3, GKYL_FIELD_E_B, true));
    }
  }
}

#ifdef GKYL_HAVE_CUDA

static double
det_val(long idx, size_t comp, int salt)
{
  double x = (double)(idx * 37 + (long)comp * 13 + salt * 101);
  return 0.7 * sin(0.173 * x + 0.31) + 0.3 * cos(0.089 * x - 0.19);
}

static void
check_maxwell_ser_p2_dim(
  int cdim, bool nonuniform_jacob, bool is_identity_jacob, bool nonzero_init, bool shifted_range
)
{
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, cdim, 2);

  double lower[3] = {-0.3, 0.2, -0.5};
  double upper[3] = {1.4, 2.7, 0.9};
  int cells[3] = {cdim == 1 ? 19 : (cdim == 2 ? 9 : 5), cdim == 2 ? 7 : 4, 4};
  int ghost[3] = {1, 1, 1};

  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);

  struct gkyl_range crange_ext, crange;
  gkyl_create_grid_ranges(&grid, ghost, &crange_ext, &crange);

  if (shifted_range) {
    // Exercise non-zero MPI-style range lower offsets while preserving sub-range layout inside crange_ext.
    int shift[3] = {5, -3, 2};
    int lo[3], up[3];
    for (int d = 0; d < cdim; ++d) {
      lo[d] = crange.lower[d] + shift[d];
      up[d] = crange.upper[d] + shift[d];
    }
    struct gkyl_range ext_s;
    gkyl_range_shift(&ext_s, &crange_ext, shift);
    crange_ext = ext_s;
    gkyl_sub_range_init(&crange, &crange_ext, lo, up);
  }

  struct gkyl_vlasov_position_map_inp inp_pmap[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_position_map *pos_map =
    gkyl_vlasov_position_map_new(&grid, &crange, &crange_ext, &basis, inp_pmap, true);

  struct gkyl_array *jacob_ho =
    gkyl_array_new(GKYL_DOUBLE, pos_map->jacob_pos->ncomp, crange_ext.volume);
  gkyl_array_copy(jacob_ho, pos_map->jacob_pos);
  if (nonuniform_jacob) {
    for (long c = 0; c < crange_ext.volume; ++c) {
      double *jp = gkyl_array_fetch(jacob_ho, c);
      for (int d = 0; d < cdim; ++d) {
        jp[3 * d] = 1.15 + 0.45 * sin(0.29 * (double)(c + 1) + 0.7 * (double)d);
      }
    }
  }
  struct gkyl_array *jacob_dev =
    gkyl_array_cu_dev_new(GKYL_DOUBLE, jacob_ho->ncomp, crange_ext.volume);
  gkyl_array_copy(jacob_dev, jacob_ho);

  size_t ncomp = (size_t)(8 * basis.num_basis);
  struct gkyl_array *em_ho = gkyl_array_new(GKYL_DOUBLE, ncomp, crange_ext.volume);
  struct gkyl_array *rhs_init_ho = gkyl_array_new(GKYL_DOUBLE, ncomp, crange_ext.volume);
  struct gkyl_array *cfl_init_ho = gkyl_array_new(GKYL_DOUBLE, 1, crange_ext.volume);

  for (long c = 0; c < crange_ext.volume; ++c) {
    double *em_p = gkyl_array_fetch(em_ho, c);
    double *rhs_p = gkyl_array_fetch(rhs_init_ho, c);
    double *cfl_p = gkyl_array_fetch(cfl_init_ho, c);
    for (size_t k = 0; k < ncomp; ++k) {
      em_p[k] = det_val(c, k, 1 + cdim);
      rhs_p[k] = nonzero_init ? det_val(c, k, 17 + cdim) : 0.0;
    }
    cfl_p[0] = nonzero_init ? (1.25 + 0.1 * sin((double)c)) : 0.0;
  }

  struct gkyl_array *em_dev = gkyl_array_cu_dev_new(GKYL_DOUBLE, ncomp, crange_ext.volume);
  struct gkyl_array *rhs_ref_dev = gkyl_array_cu_dev_new(GKYL_DOUBLE, ncomp, crange_ext.volume);
  struct gkyl_array *rhs_dir_dev = gkyl_array_cu_dev_new(GKYL_DOUBLE, ncomp, crange_ext.volume);
  struct gkyl_array *cfl_ref_dev = gkyl_array_cu_dev_new(GKYL_DOUBLE, 1, crange_ext.volume);
  struct gkyl_array *cfl_dir_dev = gkyl_array_cu_dev_new(GKYL_DOUBLE, 1, crange_ext.volume);

  gkyl_array_copy(em_dev, em_ho);
  gkyl_array_copy(rhs_ref_dev, rhs_init_ho);
  gkyl_array_copy(rhs_dir_dev, rhs_init_ho);
  gkyl_array_copy(cfl_ref_dev, cfl_init_ho);
  gkyl_array_copy(cfl_dir_dev, cfl_init_ho);

  double c_light = 2.3;
  double ef = 0.7;
  double mf = 0.45;

  // Stock reference via gkyl_dg_maxwell_inew + gkyl_hyper_dg.
  struct gkyl_dg_maxwell_inp inp_ref = {
    .cbasis = &basis,
    .crange = &crange,
    .jacob_pos = jacob_dev,
    .conf_flux_surf = 0,
    .lightSpeed = c_light,
    .field_id = GKYL_FIELD_E_B,
    .elcErrorSpeedFactor = ef,
    .mgnErrorSpeedFactor = mf,
    .use_gpu = true,
  };
  struct gkyl_dg_eqn *eqn = gkyl_dg_maxwell_inew(&inp_ref);
  int up_dirs[GKYL_MAX_DIM] = {0, 1, 2};
  int zero_flux_flags[2 * GKYL_MAX_DIM] = {false};
  gkyl_hyper_dg *slvr =
    gkyl_hyper_dg_new(&grid, &basis, eqn, cdim, up_dirs, zero_flux_flags, 1, true);
  gkyl_hyper_dg_advance(slvr, &crange, em_dev, cfl_ref_dev, rhs_ref_dev);

  // Direct non-RDC CUDA kernel.
  struct gkyl_dg_maxwell_ser_p2_inp inp_dir = {
    .grid = &grid,
    .conf_range = &crange,
    .jacob_pos = is_identity_jacob ? 0 : jacob_dev,
    .light_speed = c_light,
    .elc_error_speed_factor = ef,
    .mgn_error_speed_factor = mf,
    .is_identity_jacob = is_identity_jacob,
  };
  gkyl_dg_maxwell_ser_p2_advance_cu(&inp_dir, em_dev, cfl_dir_dev, rhs_dir_dev);

  struct gkyl_array *rhs_ref_ho = gkyl_array_new(GKYL_DOUBLE, ncomp, crange_ext.volume);
  struct gkyl_array *rhs_dir_ho = gkyl_array_new(GKYL_DOUBLE, ncomp, crange_ext.volume);
  struct gkyl_array *cfl_ref_ho = gkyl_array_new(GKYL_DOUBLE, 1, crange_ext.volume);
  struct gkyl_array *cfl_dir_ho = gkyl_array_new(GKYL_DOUBLE, 1, crange_ext.volume);
  gkyl_array_copy(rhs_ref_ho, rhs_ref_dev);
  gkyl_array_copy(rhs_dir_ho, rhs_dir_dev);
  gkyl_array_copy(cfl_ref_ho, cfl_ref_dev);
  gkyl_array_copy(cfl_dir_ho, cfl_dir_dev);

  double rhs_err_sq = 0.0, rhs_ref_sq = 0.0, rhs_max_abs = 0.0, rhs_max_ref = 0.0;
  double cfl_max_abs = 0.0, cfl_max_ref = 0.0;

  for (long c = 0; c < crange_ext.volume; ++c) {
    const double *rr = gkyl_array_cfetch(rhs_ref_ho, c);
    const double *rd = gkyl_array_cfetch(rhs_dir_ho, c);
    for (size_t k = 0; k < ncomp; ++k) {
      double d = fabs(rd[k] - rr[k]);
      rhs_err_sq += d * d;
      rhs_ref_sq += rr[k] * rr[k];
      if (d > rhs_max_abs) {
        rhs_max_abs = d;
      }
      if (fabs(rr[k]) > rhs_max_ref) {
        rhs_max_ref = fabs(rr[k]);
      }
    }
    const double *cr = gkyl_array_cfetch(cfl_ref_ho, c);
    const double *cd = gkyl_array_cfetch(cfl_dir_ho, c);
    double dc = fabs(cd[0] - cr[0]);
    if (dc > cfl_max_abs) {
      cfl_max_abs = dc;
    }
    if (fabs(cr[0]) > cfl_max_ref) {
      cfl_max_ref = fabs(cr[0]);
    }
  }

  double rhs_rel_l2 = sqrt(rhs_err_sq / (rhs_ref_sq > 0.0 ? rhs_ref_sq : 1.0));
  double rhs_rel_max = rhs_max_abs / (rhs_max_ref > 0.0 ? rhs_max_ref : 1.0);
  double cfl_rel_max = cfl_max_abs / (cfl_max_ref > 0.0 ? cfl_max_ref : 1.0);

  TEST_CHECK_(
    rhs_rel_l2 <= 1.e-14, "cdim=%d nonunif=%d id=%d nz=%d shift=%d rhs_rel_l2=%.3e", cdim,
    nonuniform_jacob, is_identity_jacob, nonzero_init, shifted_range, rhs_rel_l2
  );
  TEST_CHECK_(
    rhs_rel_max <= 1.e-14, "cdim=%d nonunif=%d id=%d nz=%d shift=%d rhs_rel_max=%.3e", cdim,
    nonuniform_jacob, is_identity_jacob, nonzero_init, shifted_range, rhs_rel_max
  );
  TEST_CHECK_(
    cfl_rel_max <= 1.e-14, "cdim=%d nonunif=%d id=%d nz=%d shift=%d cfl_rel_max=%.3e", cdim,
    nonuniform_jacob, is_identity_jacob, nonzero_init, shifted_range, cfl_rel_max
  );

  gkyl_hyper_dg_release(slvr);
  gkyl_dg_eqn_release(eqn);
  gkyl_array_release(rhs_ref_ho);
  gkyl_array_release(rhs_dir_ho);
  gkyl_array_release(cfl_ref_ho);
  gkyl_array_release(cfl_dir_ho);
  gkyl_array_release(em_dev);
  gkyl_array_release(rhs_ref_dev);
  gkyl_array_release(rhs_dir_dev);
  gkyl_array_release(cfl_ref_dev);
  gkyl_array_release(cfl_dir_dev);
  gkyl_array_release(em_ho);
  gkyl_array_release(rhs_init_ho);
  gkyl_array_release(cfl_init_ho);
  gkyl_array_release(jacob_dev);
  gkyl_array_release(jacob_ho);
  gkyl_vlasov_position_map_release(pos_map);
}

static void
test_dg_maxwell_ser_p2_gpu(void)
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    check_maxwell_ser_p2_dim(cdim, false, true, false, false);
    check_maxwell_ser_p2_dim(cdim, false, true, true, true);
    check_maxwell_ser_p2_dim(cdim, false, false, false, false);
    check_maxwell_ser_p2_dim(cdim, true, false, false, false);
    check_maxwell_ser_p2_dim(cdim, true, false, true, true);
  }
}

#endif

TEST_LIST = {
  {"dg_maxwell_ser_p2_supported", test_dg_maxwell_ser_p2_supported},
#ifdef GKYL_HAVE_CUDA
  {"dg_maxwell_ser_p2_gpu", test_dg_maxwell_ser_p2_gpu},
#endif
  {NULL, NULL}
};
