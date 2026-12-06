// Unit tests for the 1x2v serendipity p=2 collisionless Vlasov-Maxwell GPU
// fast path (vlasov/zero/dg_vlasov_colless_1x2v_p2_cu.cu).

#include <acutest.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_vlasov.h>
#include <gkyl_dg_vlasov_calc_hamil.h>
#include <gkyl_dg_vlasov_colless_1x2v_p2_priv.h>
#include <gkyl_dg_vlasov_vel_flux_surf.h>
#include <gkyl_hyper_dg.h>
#include <gkyl_mom_calc.h>
#include <gkyl_mom_vlasov.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
#include <gkyl_vlasov_kernels.h>
#include <gkyl_vlasov_position_map.h>
#include <gkyl_vlasov_velocity_map.h>

#include "gkyl_unit_array_compare_priv.h"

#ifdef GKYL_HAVE_CUDA

static void
non_identity_map_1d(double t, const double *xn, double *fout, void *ctx)
{
  (void)t;
  (void)ctx;
  fout[0] = xn[0] + 0.05 * xn[0] * xn[0];
}

static struct gkyl_array *
mkarr(bool use_gpu, long nc, long size)
{
  return use_gpu ? gkyl_array_cu_dev_new(GKYL_DOUBLE, nc, size) :
                   gkyl_array_new(GKYL_DOUBLE, nc, size);
}

static uint64_t
xorshift64(uint64_t *state)
{
  uint64_t x = *state;
  x ^= x << 13;
  x ^= x >> 7;
  x ^= x << 17;
  *state = x;
  return x;
}

static double
rand_sym(uint64_t *state)
{
  return 2.0 * ((double)(xorshift64(state) >> 11) * (1.0 / 9007199254740992.0)) - 1.0;
}

static double
make_qnan_bits(void)
{
  const uint64_t qnan = 0x7ff8000000000000ULL;
  double val = 0.0;
  memcpy(&val, &qnan, sizeof(val));
  return val;
}

static bool
is_nan_bits(double val)
{
  uint64_t bits = 0;
  memcpy(&bits, &val, sizeof(bits));
  return ((bits & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL) &&
         ((bits & 0x000fffffffffffffULL) != 0ULL);
}

static bool
is_inf_bits(double val)
{
  uint64_t bits = 0;
  memcpy(&bits, &val, sizeof(bits));
  return ((bits & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL) &&
         ((bits & 0x000fffffffffffffULL) == 0ULL);
}

static void
compare_arrays_range(
  const char *label, const struct gkyl_range *ref_rng, const struct gkyl_array *ref,
  const struct gkyl_range *tst_rng, const struct gkyl_array *tst, int ncomp, double rtol
)
{
  struct gkyl_range cmp_rng;
  int shape[GKYL_MAX_DIM] = {0};
  for (int d = 0; d < ref_rng->ndim; ++d) {
    shape[d] = ref_rng->upper[d] - ref_rng->lower[d] + 1;
  }
  gkyl_range_init_from_shape(&cmp_rng, ref_rng->ndim, shape);

  struct gkyl_array *ref_sub = mkarr(false, ncomp, cmp_rng.volume);
  struct gkyl_array *tst_sub = mkarr(false, ncomp, cmp_rng.volume);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, ref_rng);
  while (gkyl_range_iter_next(&iter)) {
    const long r_lin = gkyl_range_idx(ref_rng, iter.idx);
    int tidx[GKYL_MAX_DIM] = {0};
    int cidx[GKYL_MAX_DIM] = {0};
    for (int d = 0; d < ref_rng->ndim; ++d) {
      cidx[d] = iter.idx[d] - ref_rng->lower[d];
      tidx[d] = iter.idx[d] + (tst_rng->lower[d] - ref_rng->lower[d]);
    }
    const long t_lin = gkyl_range_idx(tst_rng, tidx);
    const long c_lin = gkyl_range_idx(&cmp_rng, cidx);
    memcpy(
      gkyl_array_fetch(ref_sub, c_lin), gkyl_array_cfetch(ref, r_lin),
      sizeof(double) * (size_t)ncomp
    );
    memcpy(
      gkyl_array_fetch(tst_sub, c_lin), gkyl_array_cfetch(tst, t_lin),
      sizeof(double) * (size_t)ncomp
    );
  }

  const struct gkyl_unit_array_diff diff =
    gkyl_unit_array_compare(ref_sub, tst_sub, &cmp_rng, &cmp_rng);
  TEST_CHECK_(
    gkyl_unit_array_diff_ok(&diff, rtol),
    "%s: rel_l2=%.3e max_abs=%.3e ref_max=%.3e nonfinite=%ld worst_mode=%d (tol=%.1e)", label,
    diff.rel_l2, diff.max_abs, diff.ref_max, diff.nonfinite, diff.worst_mode, rtol
  );

  gkyl_array_release(tst_sub);
  gkyl_array_release(ref_sub);
}

static void
check_ghosts_untouched(
  const char *label, const struct gkyl_range *ext_rng, const struct gkyl_range *loc_rng,
  const struct gkyl_array *arr, int ncomp, double sentinel
)
{
  int bad = 0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, ext_rng);
  while (gkyl_range_iter_next(&iter)) {
    if (gkyl_range_contains_idx(loc_rng, iter.idx)) {
      continue;
    }
    const long lin = gkyl_range_idx(ext_rng, iter.idx);
    const double *ptr = (const double *)gkyl_array_cfetch(arr, lin);
    for (int c = 0; c < ncomp; ++c) {
      if (ptr[c] != sentinel) {
        ++bad;
      }
    }
  }
  TEST_CHECK_(bad == 0, "%s: %d ghost entries modified", label, bad);
}

static void
test_colless_1x2v_p2_supported_gate(void)
{
  struct gkyl_basis cbasis, vbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, 1, 2);
  gkyl_cart_modal_serendip(&vbasis, 2, 2);
  gkyl_cart_modal_serendip(&pbasis, 3, 2);

  struct gkyl_basis cbasis_2x, pbasis_2x2v, pbasis_1x3v, cbasis_p1, pbasis_p1, pbasis_ten;
  gkyl_cart_modal_serendip(&cbasis_2x, 2, 2);
  gkyl_cart_modal_serendip(&pbasis_2x2v, 4, 2);
  gkyl_cart_modal_serendip(&pbasis_1x3v, 4, 2);
  gkyl_cart_modal_serendip(&cbasis_p1, 1, 1);
  gkyl_cart_modal_serendip(&pbasis_p1, 3, 1);
  gkyl_cart_modal_tensor(&pbasis_ten, 3, 2);

  int ccells[1] = {4};
  int cghost[1] = {1};
  double clower[1] = {0.0};
  double cupper[1] = {1.0};
  struct gkyl_rect_grid cgrid;
  struct gkyl_range crng, crng_ext;
  gkyl_rect_grid_init(&cgrid, 1, clower, cupper, ccells);
  gkyl_create_grid_ranges(&cgrid, cghost, &crng_ext, &crng);

  int vcells[2] = {4, 4};
  int vghost[2] = {0, 0};
  double vlower[2] = {-3.0, -3.0};
  double vupper[2] = {3.0, 3.0};
  struct gkyl_rect_grid vgrid;
  struct gkyl_range vrng, vrng_ext;
  gkyl_rect_grid_init(&vgrid, 2, vlower, vupper, vcells);
  gkyl_create_grid_ranges(&vgrid, vghost, &vrng_ext, &vrng);

  struct gkyl_vlasov_position_map_inp pmap_id_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_position_map *pos_id =
    gkyl_vlasov_position_map_new(&cgrid, &crng, &crng_ext, &cbasis, pmap_id_inp, false);
  struct gkyl_vlasov_position_map_inp pmap_nonid_inp[GKYL_MAX_CDIM] = {0};
  pmap_nonid_inp[0].eval_pmap = non_identity_map_1d;
  struct gkyl_vlasov_position_map *pos_nonid =
    gkyl_vlasov_position_map_new(&cgrid, &crng, &crng_ext, &cbasis, pmap_nonid_inp, false);

  struct gkyl_vlasov_velocity_map_inp vmap_id_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_velocity_map *vel_id =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_id_inp, false, false);
  struct gkyl_vlasov_velocity_map_inp vmap_nonid_inp[GKYL_MAX_CDIM] = {0};
  vmap_nonid_inp[0].eval_vmap = non_identity_map_1d;
  struct gkyl_vlasov_velocity_map *vel_nonid =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_nonid_inp, false, false);

  // 1x2v pdim=3: vel dirs d=1,2, upper offsets d+3 = 4,5.
  int zf_ok[2 * GKYL_MAX_DIM] = {0};
  zf_ok[1] = zf_ok[2] = 1;
  zf_ok[4] = zf_ok[5] = 1;

  int zf_bad_lo[2 * GKYL_MAX_DIM] = {0};
  memcpy(zf_bad_lo, zf_ok, sizeof(zf_ok));
  zf_bad_lo[2] = 0;

  int zf_bad_hi[2 * GKYL_MAX_DIM] = {0};
  memcpy(zf_bad_hi, zf_ok, sizeof(zf_ok));
  zf_bad_hi[5] = 0;

  TEST_CHECK(gkyl_dg_vlasov_colless_1x2v_p2_supported(
    &cbasis, &pbasis, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pos_id, vel_id,
    true, true, false, false, false, zf_ok, true
  ));

  int zf_x_ok[2 * GKYL_MAX_DIM];
  memcpy(zf_x_ok, zf_ok, sizeof(zf_ok));
  zf_x_ok[0] = zf_x_ok[3] = 1;
  TEST_CHECK(gkyl_dg_vlasov_colless_1x2v_p2_supported(
    &cbasis, &pbasis, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pos_id, vel_id,
    true, false, false, false, false, zf_x_ok, true
  ));

  TEST_CHECK(!gkyl_dg_vlasov_colless_1x2v_p2_supported(
    &cbasis, &pbasis, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pos_id, vel_id,
    true, true, false, false, false, zf_ok, false
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_1x2v_p2_supported(
    &cbasis_2x, &pbasis_2x2v, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pos_id,
    vel_id, true, true, false, false, false, zf_ok, true
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_1x2v_p2_supported(
    &cbasis, &pbasis_1x3v, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pos_id,
    vel_id, true, true, false, false, false, zf_ok, true
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_1x2v_p2_supported(
    &cbasis_p1, &pbasis_p1, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pos_id,
    vel_id, true, true, false, false, false, zf_ok, true
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_1x2v_p2_supported(
    &cbasis, &pbasis_ten, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pos_id, vel_id,
    true, true, false, false, false, zf_ok, true
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_1x2v_p2_supported(
    &cbasis, &pbasis, GKYL_MODEL_SR, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pos_id, vel_id, true,
    true, false, false, false, zf_ok, true
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_1x2v_p2_supported(
    &cbasis, &pbasis, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_DENSE, GKYL_FIELD_E_B, pos_id, vel_id,
    true, true, false, false, false, zf_ok, true
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_1x2v_p2_supported(
    &cbasis, &pbasis, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_PHI, pos_id, vel_id,
    true, true, false, false, false, zf_ok, true
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_1x2v_p2_supported(
    &cbasis, &pbasis, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pos_nonid, vel_id,
    true, true, false, false, false, zf_ok, true
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_1x2v_p2_supported(
    &cbasis, &pbasis, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pos_id, vel_nonid,
    true, true, false, false, false, zf_ok, true
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_1x2v_p2_supported(
    &cbasis, &pbasis, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pos_id, vel_id,
    true, true, true, false, false, zf_ok, true
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_1x2v_p2_supported(
    &cbasis, &pbasis, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pos_id, vel_id,
    true, true, false, true, false, zf_ok, true
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_1x2v_p2_supported(
    &cbasis, &pbasis, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pos_id, vel_id,
    true, true, false, false, true, zf_ok, true
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_1x2v_p2_supported(
    &cbasis, &pbasis, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pos_id, vel_id,
    true, true, false, false, false, zf_bad_lo, true
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_1x2v_p2_supported(
    &cbasis, &pbasis, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pos_id, vel_id,
    true, true, false, false, false, zf_bad_hi, true
  ));

  gkyl_vlasov_position_map_release(pos_id);
  gkyl_vlasov_position_map_release(pos_nonid);
  gkyl_vlasov_velocity_map_release(vel_id);
  gkyl_vlasov_velocity_map_release(vel_nonid);
}

struct colless_1x2v_case {
  int cells[3];
  bool smooth_inputs;
  bool has_E;
  bool has_B;
  int b_mode; // 0: nonzero Bz, 1: exact 0.0, 2: -0.0, 3: E=0 & B=0
  bool x_zero_flux;
  bool nonzero_init;
  bool overwrite_rhs;
  bool overwrite_cflrate;
  bool use_packed_rhs;
  bool nonunit_jacobs;
  double skip_cell_thresh;
  bool check_cpu_ref;
  bool check_m1i;
  double e_scale;
  uint64_t seed;
};

static void
run_colless_1x2v_case(const char *name, const struct colless_1x2v_case *cfg)
{
  const int cdim = 1, vdim = 2, pdim = 3;
  struct gkyl_basis cbasis, vbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 2);
  gkyl_cart_modal_serendip(&vbasis, vdim, 2);
  gkyl_cart_modal_serendip(&pbasis, pdim, 2);

  double plower[3] = {-1.5, -3.2, -2.8};
  double pupper[3] = {2.1, 3.4, 3.0};
  int pghost[3] = {1, 0, 0};

  struct gkyl_rect_grid cgrid, vgrid, pgrid;
  struct gkyl_range crng, crng_ext, vrng, vrng_ext, prng, prng_ext;
  gkyl_rect_grid_init(&cgrid, cdim, plower, pupper, cfg->cells);
  gkyl_create_grid_ranges(&cgrid, pghost, &crng_ext, &crng);

  gkyl_rect_grid_init(&vgrid, vdim, plower + 1, pupper + 1, cfg->cells + 1);
  gkyl_create_grid_ranges(&vgrid, pghost + 1, &vrng_ext, &vrng);

  gkyl_rect_grid_init(&pgrid, pdim, plower, pupper, cfg->cells);
  gkyl_create_grid_ranges(&pgrid, pghost, &prng_ext, &prng);

  struct gkyl_vlasov_position_map_inp pmap_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_velocity_map_inp vmap_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_position_map *pos_map_ho =
    gkyl_vlasov_position_map_new(&cgrid, &crng, &crng_ext, &cbasis, pmap_inp, false);
  struct gkyl_vlasov_velocity_map *vel_map_ho =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_inp, false, false);

  // Optionally inject non-unit, spatially/velocity-varying Jacobians to verify stride-3/stride-4
  // indexing & vy jvs swap identically against stock kernels.
  uint64_t rng_state = cfg->seed;
  if (cfg->nonunit_jacobs) {
    struct gkyl_range_iter ci;
    gkyl_range_iter_init(&ci, &crng_ext);
    while (gkyl_range_iter_next(&ci)) {
      long loc = gkyl_range_idx(&crng_ext, ci.idx);
      double *jp = (double *)gkyl_array_fetch(pos_map_ho->jacob_pos, loc);
      jp[0] = 0.7 + 0.5 * fabs(rand_sym(&rng_state));
    }
    struct gkyl_range_iter vi;
    gkyl_range_iter_init(&vi, &vrng);
    while (gkyl_range_iter_next(&vi)) {
      long loc = gkyl_range_idx(&vrng, vi.idx);
      double *jv = (double *)gkyl_array_fetch(vel_map_ho->jacob_vel, loc);
      jv[0] = 0.65 + 0.6 * fabs(rand_sym(&rng_state));
      jv[3] = 0.85 + 0.7 * fabs(rand_sym(&rng_state));
      double *js = (double *)gkyl_array_fetch(vel_map_ho->jacob_vel_surf, loc);
      js[0] = 0.55 + 0.8 * fabs(rand_sym(&rng_state));
      js[4] = 0.90 + 0.6 * fabs(rand_sym(&rng_state));
    }
  }

  struct gkyl_vlasov_position_map *pos_map_d =
    gkyl_vlasov_position_map_new(&cgrid, &crng, &crng_ext, &cbasis, pmap_inp, true);
  struct gkyl_vlasov_velocity_map *vel_map_d =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_inp, false, true);
  if (cfg->nonunit_jacobs) {
    gkyl_array_copy(pos_map_d->jacob_pos, pos_map_ho->jacob_pos);
    gkyl_array_copy(vel_map_d->jacob_vel, vel_map_ho->jacob_vel);
    gkyl_array_copy(vel_map_d->jacob_vel_surf, vel_map_ho->jacob_vel_surf);
  }

  struct gkyl_array *hamil_ho = mkarr(false, vbasis.num_basis, vrng.volume);
  struct gkyl_array *gamma_inv_ho = mkarr(false, vbasis.num_basis, vrng.volume);
  gkyl_dg_vlasov_calc_hamil(
    &vgrid, &vbasis, &vrng, GKYL_MODEL_DEFAULT, vel_map_ho, hamil_ho, gamma_inv_ho, false
  );
  struct gkyl_array *hamil_d = mkarr(true, vbasis.num_basis, vrng.volume);
  gkyl_array_copy(hamil_d, hamil_ho);

  // qmem: 8 * 3 = 24 doubles per x-cell (Ex=[0..2], Ey=[3..5], Bz=[15..17]).
  const double e_sc = (cfg->e_scale > 0.0) ? cfg->e_scale : 1.0;
  struct gkyl_array *qmem_ho = mkarr(false, 8 * cbasis.num_basis, crng_ext.volume);
  gkyl_array_clear(qmem_ho, 0.0);
  struct gkyl_range_iter citer;
  gkyl_range_iter_init(&citer, &crng_ext);
  while (gkyl_range_iter_next(&citer)) {
    const long cid = gkyl_range_idx(&crng_ext, citer.idx);
    double *qm = (double *)gkyl_array_fetch(qmem_ho, cid);
    double xc[1];
    gkyl_rect_grid_cell_center(&cgrid, citer.idx, xc);
    for (int m = 0; m < 3; ++m) {
      if (cfg->smooth_inputs) {
        qm[0 + m] = e_sc * (0.7 + 0.2 * m) * sin(1.3 * xc[0] + 0.4 * m);
        qm[3 + m] = e_sc * (0.5 - 0.15 * m) * cos(1.1 * xc[0] - 0.3 * m);
        qm[15 + m] = (0.9 - 0.25 * m) * cos(0.8 * xc[0] + 0.6 * m);
      } else {
        qm[0 + m] = e_sc * 1.5 * rand_sym(&rng_state);
        qm[3 + m] = e_sc * 1.5 * rand_sym(&rng_state);
        qm[15 + m] = 1.5 * rand_sym(&rng_state);
      }
    }
    if (cfg->b_mode == 1) {
      for (int m = 0; m < 3; ++m) {
        qm[15 + m] = 0.0;
      }
    } else if (cfg->b_mode == 2) {
      for (int m = 0; m < 3; ++m) {
        qm[15 + m] = -0.0;
      }
    } else if (cfg->b_mode == 3) {
      memset(qm, 0, sizeof(double) * 24);
    }
  }
  struct gkyl_array *qmem_d = mkarr(true, qmem_ho->ncomp, qmem_ho->size);
  gkyl_array_copy(qmem_d, qmem_ho);

  struct gkyl_array *fin_ho = mkarr(false, pbasis.num_basis, prng_ext.volume);
  gkyl_array_clear(fin_ho, 0.0);
  struct gkyl_range_iter piter;
  gkyl_range_iter_init(&piter, &prng_ext);
  while (gkyl_range_iter_next(&piter)) {
    const long pid = gkyl_range_idx(&prng_ext, piter.idx);
    double *fp = (double *)gkyl_array_fetch(fin_ho, pid);
    double xc[3];
    gkyl_rect_grid_cell_center(&pgrid, piter.idx, xc);
    const double v2 = xc[1] * xc[1] + xc[2] * xc[2];
    const bool make_tiny = (cfg->skip_cell_thresh > 0.0) &&
                           (piter.idx[1] <= (prng.lower[1] + prng.upper[1]) / 2);
    const double amp = make_tiny ? (0.1 * cfg->skip_cell_thresh) : 1.0;
    if (cfg->smooth_inputs) {
      const double env = amp * (1.0 + 0.3 * sin(1.7 * xc[0])) * exp(-0.35 * v2);
      fp[0] = 3.0 * env;
      for (int m = 1; m < (int)pbasis.num_basis; ++m) {
        fp[m] = env * 0.25 * cos(0.7 * m + xc[0] + 0.3 * xc[1] - 0.2 * xc[2]) / (1.0 + 0.1 * m);
      }
    } else {
      for (int m = 0; m < (int)pbasis.num_basis; ++m) {
        fp[m] = amp * rand_sym(&rng_state);
      }
      if (cfg->skip_cell_thresh > 0.0 && !make_tiny) {
        const double sgn = (fp[0] >= 0.0) ? 1.0 : -1.0;
        fp[0] = sgn * (0.5 + 0.5 * fabs(fp[0]));
      }
    }
  }
  struct gkyl_array *fin_d = mkarr(true, fin_ho->ncomp, fin_ho->size);
  gkyl_array_copy(fin_d, fin_ho);

  struct gkyl_array *pt_conf_ho = mkarr(false, cbasis.num_basis * 18, crng.volume);
  gkyl_array_clear(pt_conf_ho, 0.0);
  struct gkyl_array *pt_conf_d = mkarr(true, pt_conf_ho->ncomp, pt_conf_ho->size);
  gkyl_array_copy(pt_conf_d, pt_conf_ho);
  struct gkyl_array *pot_tot_d = mkarr(true, 4 * cbasis.num_basis, crng_ext.volume);
  gkyl_array_clear(pot_tot_d, 0.0);
  struct gkyl_array *rad_d = mkarr(true, vdim * vbasis.num_basis, vrng.volume);
  gkyl_array_clear(rad_d, 0.0);

  const double ghost_sentinel = 777.25;
  struct gkyl_array *init_rhs_ho = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *init_cfl_ho = mkarr(false, 1, prng_ext.volume);
  gkyl_array_clear(init_rhs_ho, ghost_sentinel);
  gkyl_array_clear(init_cfl_ho, ghost_sentinel);

  gkyl_range_iter_init(&piter, &prng);
  while (gkyl_range_iter_next(&piter)) {
    const long pid = gkyl_range_idx(&prng, piter.idx);
    double *rp = (double *)gkyl_array_fetch(init_rhs_ho, pid);
    double *cp = (double *)gkyl_array_fetch(init_cfl_ho, pid);
    if (cfg->nonzero_init) {
      cp[0] = 1.25 + 0.5 * fabs(rand_sym(&rng_state));
      for (int m = 0; m < (int)pbasis.num_basis; ++m) {
        rp[m] = 3.0 * rand_sym(&rng_state);
      }
    } else {
      cp[0] = 0.0;
      memset(rp, 0, sizeof(double) * pbasis.num_basis);
    }
  }

  int zero_flux_flags[2 * GKYL_MAX_DIM] = {0};
  if (cfg->x_zero_flux) {
    zero_flux_flags[0] = zero_flux_flags[3] = 1;
  }
  zero_flux_flags[1] = zero_flux_flags[2] = 1;
  zero_flux_flags[4] = zero_flux_flags[5] = 1;

  // Stock GPU reference: vel_flux_surf + hyper_dg
  struct gkyl_dg_vlasov_vel_flux_surf_inp vfs_inp = {
    .phase_grid = &pgrid,
    .conf_basis = &cbasis,
    .phase_basis = &pbasis,
    .vel_map = vel_map_d,
    .pos_map = pos_map_d,
    .hamil_range = &vrng,
    .skip_cell_thresh = cfg->skip_cell_thresh,
    .model_id = GKYL_MODEL_DEFAULT,
    .hamil_id = GKYL_HAMIL_VEL_SPARSE,
    .has_E = cfg->has_E,
    .has_phi = false,
    .has_B = cfg->has_B,
    .has_rad = false,
    .use_lo = false,
    .use_gpu = true,
  };
  struct gkyl_dg_vlasov_vel_flux_surf *calc_vfs_ref = gkyl_dg_vlasov_vel_flux_surf_inew(&vfs_inp);

  const int num_surf_basis = 8; // 2d_ser_p2
  struct gkyl_array *ref_vfs_d = mkarr(true, vdim * num_surf_basis, prng_ext.volume);
  struct gkyl_array *ref_cfl_d = mkarr(true, 1, prng_ext.volume);
  struct gkyl_array *ref_rhs_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  gkyl_array_clear(ref_vfs_d, 0.0);
  gkyl_array_copy(ref_cfl_d, init_cfl_ho);
  gkyl_array_copy(ref_rhs_d, init_rhs_ho);
  if (cfg->overwrite_cflrate) {
    gkyl_array_clear_range(ref_cfl_d, 0.0, &prng);
  }
  if (cfg->overwrite_rhs) {
    gkyl_array_clear_range(ref_rhs_d, 0.0, &prng);
  }

  struct gkyl_dg_vlasov_inp eqn_inp = {
    .conf_basis = &cbasis,
    .phase_basis = &pbasis,
    .conf_range = &crng,
    .hamil_range = &vrng,
    .phase_range = &prng,
    .vel_map = vel_map_d,
    .pos_map = pos_map_d,
    .skip_cell_thresh = cfg->skip_cell_thresh,
    .model_id = GKYL_MODEL_DEFAULT,
    .hamil_id = GKYL_HAMIL_VEL_SPARSE,
    .has_E = cfg->has_E,
    .has_phi = false,
    .has_B = cfg->has_B,
    .has_rad = false,
    .poisson_tensor_conf = pt_conf_d,
    .hamil = hamil_d,
    .qmem = qmem_d,
    .pot_tot = pot_tot_d,
    .vel_flux_surf = ref_vfs_d,
    .f_no_J = 0,
    .rad = rad_d,
    .use_lo = false,
    .use_gpu = true,
  };
  struct gkyl_dg_eqn *eqn_ref = gkyl_dg_vlasov_inew(&eqn_inp);
  int up_dirs[GKYL_MAX_DIM] = {0, 1, 2};
  gkyl_hyper_dg *slvr_ref =
    gkyl_hyper_dg_new(&pgrid, &pbasis, eqn_ref, pdim, up_dirs, zero_flux_flags, 1, true);

  gkyl_dg_vlasov_vel_flux_surf_advance(
    calc_vfs_ref, &crng, &prng, pt_conf_d, hamil_d, qmem_d, pot_tot_d, rad_d, fin_d, ref_cfl_d,
    ref_vfs_d
  );
  gkyl_hyper_dg_advance(slvr_ref, &prng, fin_d, ref_cfl_d, ref_rhs_d);

  struct gkyl_array *ref_rhs_ho = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *ref_cfl_ho = mkarr(false, 1, prng_ext.volume);
  gkyl_array_copy(ref_rhs_ho, ref_rhs_d);
  gkyl_array_copy(ref_cfl_ho, ref_cfl_d);

  // Fast fused 1x2v GPU path
  struct gkyl_range rhs_rng;
  struct gkyl_array *tst_rhs_d = 0;
  struct gkyl_array *tst_rhs_ho = 0;
  if (cfg->use_packed_rhs) {
    gkyl_range_init(&rhs_rng, pdim, prng.lower, prng.upper);
    tst_rhs_d = mkarr(true, pbasis.num_basis, rhs_rng.volume);
    tst_rhs_ho = mkarr(false, pbasis.num_basis, rhs_rng.volume);
    gkyl_range_iter_init(&piter, &prng);
    while (gkyl_range_iter_next(&piter)) {
      long src = gkyl_range_idx(&prng, piter.idx);
      long dst = gkyl_range_idx(&rhs_rng, piter.idx);
      memcpy(
        gkyl_array_fetch(tst_rhs_ho, dst), gkyl_array_cfetch(init_rhs_ho, src),
        sizeof(double) * (size_t)pbasis.num_basis
      );
    }
    gkyl_array_copy(tst_rhs_d, tst_rhs_ho);
  } else {
    rhs_rng = prng;
    tst_rhs_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
    tst_rhs_ho = mkarr(false, pbasis.num_basis, prng_ext.volume);
    gkyl_array_copy(tst_rhs_d, init_rhs_ho);
  }

  struct gkyl_array *tst_cfl_d = mkarr(true, 1, prng_ext.volume);
  struct gkyl_array *tst_cfl_ho = mkarr(false, 1, prng_ext.volume);
  gkyl_array_copy(tst_cfl_d, init_cfl_ho);

  struct gkyl_array *m1i_tst_d = 0;
  struct gkyl_array *m1i_tst_ho = 0;
  struct gkyl_array *m1i_ref_ho = 0;
  if (cfg->check_m1i) {
    m1i_tst_d = mkarr(true, vdim * cbasis.num_basis, crng_ext.volume);
    m1i_tst_ho = mkarr(false, vdim * cbasis.num_basis, crng_ext.volume);
    m1i_ref_ho = mkarr(false, vdim * cbasis.num_basis, crng_ext.volume);
    gkyl_array_clear(m1i_tst_d, ghost_sentinel);
    gkyl_array_clear(m1i_ref_ho, ghost_sentinel);

    struct gkyl_mom_vlasov_inp minp = {
      .conf_basis = &cbasis,
      .phase_basis = &pbasis,
      .vel_range = &vrng,
      .vel_map = vel_map_ho,
      .hamil_range = &vrng,
      .hamil = hamil_ho,
      .model_id = GKYL_MODEL_DEFAULT,
      .hamil_id = GKYL_HAMIL_VEL_SPARSE,
      .mom_type = GKYL_F_MOMENT_M1_FROM_H,
      .use_gpu = false,
    };
    struct gkyl_mom_type *mt = gkyl_mom_vlasov_inew(&minp);
    struct gkyl_mom_calc *mc = gkyl_mom_calc_new(&pgrid, mt, false);
    gkyl_mom_calc_advance(mc, &prng, &crng, fin_ho, m1i_ref_ho);
    gkyl_mom_calc_release(mc);
    gkyl_mom_type_release(mt);
  }

  struct gkyl_dg_vlasov_colless_1x2v_p2_inp finp = {
    .phase_grid = &pgrid,
    .conf_range = &crng,
    .vel_range = &vrng,
    .hamil_range = &vrng,
    .phase_range = &prng,
    .rhs_range = cfg->use_packed_rhs ? &rhs_rng : NULL,
    .hamil = hamil_d,
    .qmem = qmem_d,
    .jacob_pos = pos_map_d->jacob_pos,
    .jacob_vel = vel_map_d->jacob_vel,
    .jacob_vel_surf = vel_map_d->jacob_vel_surf,
    .skip_cell_thresh = cfg->skip_cell_thresh,
    .has_E = cfg->has_E,
    .has_B = cfg->has_B,
    .overwrite_rhs = cfg->overwrite_rhs,
    .overwrite_cflrate = cfg->overwrite_cflrate,
  };
  memcpy(finp.zero_flux_flags, zero_flux_flags, sizeof(zero_flux_flags));

  gkyl_dg_vlasov_colless_1x2v_p2_fused_advance_cu(&finp, fin_d, tst_cfl_d, tst_rhs_d, m1i_tst_d);
  gkyl_array_copy(tst_rhs_ho, tst_rhs_d);
  gkyl_array_copy(tst_cfl_ho, tst_cfl_d);

  char lbl[128];
  snprintf(lbl, sizeof(lbl), "%s rhs vs stock GPU", name);
  compare_arrays_range(lbl, &prng, ref_rhs_ho, &rhs_rng, tst_rhs_ho, pbasis.num_basis, 1e-12);
  snprintf(lbl, sizeof(lbl), "%s cfl vs stock GPU", name);
  compare_arrays_range(lbl, &prng, ref_cfl_ho, &prng, tst_cfl_ho, 1, 1e-12);

  if (!cfg->use_packed_rhs) {
    snprintf(lbl, sizeof(lbl), "%s rhs ghosts", name);
    check_ghosts_untouched(lbl, &prng_ext, &prng, tst_rhs_ho, pbasis.num_basis, ghost_sentinel);
  }
  snprintf(lbl, sizeof(lbl), "%s cfl ghosts", name);
  check_ghosts_untouched(lbl, &prng_ext, &prng, tst_cfl_ho, 1, ghost_sentinel);

  if (cfg->check_m1i) {
    gkyl_array_copy(m1i_tst_ho, m1i_tst_d);
    snprintf(lbl, sizeof(lbl), "%s fused M1i vs CPU", name);
    compare_arrays_range(lbl, &crng, m1i_ref_ho, &crng, m1i_tst_ho, vdim * cbasis.num_basis, 1e-13);
    snprintf(lbl, sizeof(lbl), "%s M1i ghosts", name);
    check_ghosts_untouched(
      lbl, &crng_ext, &crng, m1i_tst_ho, vdim * cbasis.num_basis, ghost_sentinel
    );
  }

  if (cfg->check_cpu_ref) {
    struct gkyl_array *pot_tot_ho = mkarr(false, 4 * cbasis.num_basis, crng_ext.volume);
    struct gkyl_array *rad_ho = mkarr(false, vdim * vbasis.num_basis, vrng.volume);
    gkyl_array_clear(pot_tot_ho, 0.0);
    gkyl_array_clear(rad_ho, 0.0);

    struct gkyl_dg_vlasov_vel_flux_surf_inp vfs_ho_inp = vfs_inp;
    vfs_ho_inp.vel_map = vel_map_ho;
    vfs_ho_inp.pos_map = pos_map_ho;
    vfs_ho_inp.use_gpu = false;
    struct gkyl_dg_vlasov_vel_flux_surf *vfs_ho = gkyl_dg_vlasov_vel_flux_surf_inew(&vfs_ho_inp);

    struct gkyl_array *cpu_vfs = mkarr(false, vdim * num_surf_basis, prng_ext.volume);
    struct gkyl_array *cpu_cfl = mkarr(false, 1, prng_ext.volume);
    struct gkyl_array *cpu_rhs = mkarr(false, pbasis.num_basis, prng_ext.volume);
    gkyl_array_clear(cpu_vfs, 0.0);
    gkyl_array_copy(cpu_cfl, init_cfl_ho);
    gkyl_array_copy(cpu_rhs, init_rhs_ho);
    if (cfg->overwrite_cflrate) {
      gkyl_array_clear_range(cpu_cfl, 0.0, &prng);
    }
    if (cfg->overwrite_rhs) {
      gkyl_array_clear_range(cpu_rhs, 0.0, &prng);
    }

    struct gkyl_dg_vlasov_inp eqn_ho_inp = eqn_inp;
    eqn_ho_inp.vel_map = vel_map_ho;
    eqn_ho_inp.pos_map = pos_map_ho;
    eqn_ho_inp.poisson_tensor_conf = pt_conf_ho;
    eqn_ho_inp.hamil = hamil_ho;
    eqn_ho_inp.qmem = qmem_ho;
    eqn_ho_inp.pot_tot = pot_tot_ho;
    eqn_ho_inp.vel_flux_surf = cpu_vfs;
    eqn_ho_inp.rad = rad_ho;
    eqn_ho_inp.use_gpu = false;
    struct gkyl_dg_eqn *eqn_ho = gkyl_dg_vlasov_inew(&eqn_ho_inp);
    gkyl_hyper_dg *slvr_ho =
      gkyl_hyper_dg_new(&pgrid, &pbasis, eqn_ho, pdim, up_dirs, zero_flux_flags, 1, false);

    gkyl_dg_vlasov_vel_flux_surf_advance(
      vfs_ho, &crng, &prng, pt_conf_ho, hamil_ho, qmem_ho, pot_tot_ho, rad_ho, fin_ho, cpu_cfl,
      cpu_vfs
    );
    gkyl_hyper_dg_advance(slvr_ho, &prng, fin_ho, cpu_cfl, cpu_rhs);

    snprintf(lbl, sizeof(lbl), "%s rhs vs CPU", name);
    compare_arrays_range(lbl, &prng, cpu_rhs, &rhs_rng, tst_rhs_ho, pbasis.num_basis, 1e-12);
    snprintf(lbl, sizeof(lbl), "%s cfl vs CPU", name);
    compare_arrays_range(lbl, &prng, cpu_cfl, &prng, tst_cfl_ho, 1, 1e-12);

    gkyl_hyper_dg_release(slvr_ho);
    gkyl_dg_eqn_release(eqn_ho);
    gkyl_dg_vlasov_vel_flux_surf_release(vfs_ho);
    gkyl_array_release(cpu_rhs);
    gkyl_array_release(cpu_cfl);
    gkyl_array_release(cpu_vfs);
    gkyl_array_release(rad_ho);
    gkyl_array_release(pot_tot_ho);
  }

  if (m1i_tst_d) {
    gkyl_array_release(m1i_tst_d);
    gkyl_array_release(m1i_tst_ho);
    gkyl_array_release(m1i_ref_ho);
  }
  gkyl_array_release(tst_cfl_ho);
  gkyl_array_release(tst_cfl_d);
  gkyl_array_release(tst_rhs_ho);
  gkyl_array_release(tst_rhs_d);
  gkyl_array_release(ref_cfl_ho);
  gkyl_array_release(ref_rhs_ho);
  gkyl_hyper_dg_release(slvr_ref);
  gkyl_dg_eqn_release(eqn_ref);
  gkyl_array_release(ref_rhs_d);
  gkyl_array_release(ref_cfl_d);
  gkyl_array_release(ref_vfs_d);
  gkyl_dg_vlasov_vel_flux_surf_release(calc_vfs_ref);
  gkyl_array_release(init_cfl_ho);
  gkyl_array_release(init_rhs_ho);
  gkyl_array_release(rad_d);
  gkyl_array_release(pot_tot_d);
  gkyl_array_release(pt_conf_d);
  gkyl_array_release(pt_conf_ho);
  gkyl_array_release(fin_d);
  gkyl_array_release(fin_ho);
  gkyl_array_release(qmem_d);
  gkyl_array_release(qmem_ho);
  gkyl_array_release(hamil_d);
  gkyl_array_release(gamma_inv_ho);
  gkyl_array_release(hamil_ho);
  gkyl_vlasov_velocity_map_release(vel_map_d);
  gkyl_vlasov_position_map_release(pos_map_d);
  gkyl_vlasov_velocity_map_release(vel_map_ho);
  gkyl_vlasov_position_map_release(pos_map_ho);
}

static void
test_colless_1x2v_p2_shapes_and_physics(void)
{
  // Raman T1 shape: Nvy=2 -> <16,2> tile instantiation.
  struct colless_1x2v_case c_t1 = {
    .cells = {5, 18, 2},
    .smooth_inputs = true,
    .has_E = true,
    .has_B = true,
    .b_mode = 0,
    .overwrite_rhs = true,
    .overwrite_cflrate = true,
    .check_cpu_ref = true,
    .check_m1i = true,
    .seed = 101,
  };
  run_colless_1x2v_case("1x2v_raman_nvy2", &c_t1);

  // Nvy=1 boundary -> <16,2> tile with 0 interior vy faces.
  struct colless_1x2v_case c_vy1 = {
    .cells = {3, 5, 1},
    .smooth_inputs = false,
    .has_E = true,
    .has_B = true,
    .b_mode = 0,
    .overwrite_rhs = true,
    .overwrite_cflrate = true,
    .check_cpu_ref = true,
    .check_m1i = true,
    .seed = 102,
  };
  run_colless_1x2v_case("1x2v_nvy1", &c_vy1);

  // Nvy=3 -> <8,4> tile with partial vy tile!
  struct colless_1x2v_case c_vy3 = {
    .cells = {4, 9, 3},
    .smooth_inputs = false,
    .has_E = true,
    .has_B = true,
    .b_mode = 0,
    .overwrite_rhs = true,
    .overwrite_cflrate = true,
    .check_cpu_ref = true,
    .check_m1i = true,
    .seed = 103,
  };
  run_colless_1x2v_case("1x2v_nvy3", &c_vy3);

  // Raman T2/T3 shape (Nvy=4) + Nvy=5 top-1 partial tile.
  struct colless_1x2v_case c_vy5 = {
    .cells = {4, 11, 5},
    .smooth_inputs = true,
    .has_E = true,
    .has_B = true,
    .b_mode = 0,
    .overwrite_rhs = true,
    .overwrite_cflrate = true,
    .use_packed_rhs = true,
    .check_cpu_ref = true,
    .check_m1i = true,
    .seed = 104,
  };
  run_colless_1x2v_case("1x2v_nvy5_packed", &c_vy5);

  // 1x1 velocity corner.
  struct colless_1x2v_case c_1x1 = {
    .cells = {3, 1, 1},
    .smooth_inputs = false,
    .has_E = true,
    .has_B = true,
    .b_mode = 0,
    .overwrite_rhs = true,
    .overwrite_cflrate = true,
    .check_cpu_ref = true,
    .check_m1i = true,
    .seed = 105,
  };
  run_colless_1x2v_case("1x2v_1x1_vel", &c_1x1);
}

static void
test_colless_1x2v_p2_modes_bcs_skip_jac(void)
{
  // E-only (Bz == 0.0 and -0.0) and has_B=false, has_E=false, E=0&B=0.
  struct colless_1x2v_case c_b0 = {
    .cells = {4, 10, 4},
    .smooth_inputs = false,
    .has_E = true,
    .has_B = true,
    .b_mode = 1,
    .overwrite_rhs = false,
    .overwrite_cflrate = false,
    .nonzero_init = true,
    .check_cpu_ref = true,
    .check_m1i = true,
    .seed = 201,
  };
  run_colless_1x2v_case("1x2v_bzero_accum", &c_b0);

  struct colless_1x2v_case c_bneg0 = c_b0;
  c_bneg0.b_mode = 2;
  c_bneg0.has_B = false;
  c_bneg0.overwrite_rhs = true;
  c_bneg0.overwrite_cflrate = true;
  c_bneg0.seed = 202;
  run_colless_1x2v_case("1x2v_hasB_false", &c_bneg0);

  struct colless_1x2v_case c_bonly = {
    .cells = {4, 8, 4},
    .smooth_inputs = false,
    .has_E = false,
    .has_B = true,
    .b_mode = 0,
    .overwrite_rhs = true,
    .overwrite_cflrate = true,
    .check_cpu_ref = true,
    .check_m1i = false,
    .seed = 203,
  };
  run_colless_1x2v_case("1x2v_B_only", &c_bonly);

  struct colless_1x2v_case c_eb0 = c_bonly;
  c_eb0.has_E = true;
  c_eb0.b_mode = 3;
  c_eb0.seed = 204;
  run_colless_1x2v_case("1x2v_EB_zero", &c_eb0);

  // x zero-flux + skip_cell_thresh + unconditional M1i!
  struct colless_1x2v_case c_skip = {
    .cells = {4, 10, 4},
    .smooth_inputs = false,
    .has_E = true,
    .has_B = true,
    .b_mode = 0,
    .x_zero_flux = true,
    .nonzero_init = true,
    .overwrite_rhs = true,
    .overwrite_cflrate = true,
    .skip_cell_thresh = 0.05,
    .check_cpu_ref = true,
    .check_m1i = true,
    .seed = 205,
  };
  run_colless_1x2v_case("1x2v_xzf_skip", &c_skip);

  // Non-unit Jacobians (verifies stride-3 jpos/jvel & stride-4 jvs swap on vy!).
  struct colless_1x2v_case c_jac = {
    .cells = {4, 9, 5},
    .smooth_inputs = false,
    .has_E = true,
    .has_B = true,
    .b_mode = 0,
    .x_zero_flux = true,
    .overwrite_rhs = true,
    .overwrite_cflrate = true,
    .nonunit_jacobs = true,
    .check_cpu_ref = true,
    .check_m1i = true,
    .seed = 206,
  };
  run_colless_1x2v_case("1x2v_nonunit_jacobs", &c_jac);

  // Large E scaling (E=200).
  struct colless_1x2v_case c_e200 = {
    .cells = {3, 8, 4},
    .smooth_inputs = true,
    .has_E = true,
    .has_B = true,
    .b_mode = 0,
    .overwrite_rhs = true,
    .overwrite_cflrate = true,
    .e_scale = 200.0,
    .check_cpu_ref = true,
    .check_m1i = false,
    .seed = 207,
  };
  run_colless_1x2v_case("1x2v_e200", &c_e200);
}

static void
test_colless_1x2v_p2_extreme_exponents_and_nonfinite(void)
{
  const int cdim = 1, vdim = 2, pdim = 3;
  struct gkyl_basis cbasis, vbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 2);
  gkyl_cart_modal_serendip(&vbasis, vdim, 2);
  gkyl_cart_modal_serendip(&pbasis, pdim, 2);

  int cells[3] = {3, 4, 4};
  int ghost[3] = {1, 0, 0};
  double lo[3] = {-1.0, -2.0, -2.0};
  double hi[3] = {1.0, 2.0, 2.0};
  struct gkyl_rect_grid cgrid, vgrid, pgrid;
  struct gkyl_range crng, crng_ext, vrng, vrng_ext, prng, prng_ext;
  gkyl_rect_grid_init(&cgrid, cdim, lo, hi, cells);
  gkyl_create_grid_ranges(&cgrid, ghost, &crng_ext, &crng);
  gkyl_rect_grid_init(&vgrid, vdim, lo + 1, hi + 1, cells + 1);
  gkyl_create_grid_ranges(&vgrid, ghost + 1, &vrng_ext, &vrng);
  gkyl_rect_grid_init(&pgrid, pdim, lo, hi, cells);
  gkyl_create_grid_ranges(&pgrid, ghost, &prng_ext, &prng);

  struct gkyl_vlasov_position_map_inp pmap_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_velocity_map_inp vmap_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_position_map *pos_d =
    gkyl_vlasov_position_map_new(&cgrid, &crng, &crng_ext, &cbasis, pmap_inp, true);
  struct gkyl_vlasov_velocity_map *vel_d =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_inp, false, true);
  struct gkyl_vlasov_velocity_map *vel_ho =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_inp, false, false);
  struct gkyl_array *hamil_ho = mkarr(false, vbasis.num_basis, vrng.volume);
  struct gkyl_array *ginv_ho = mkarr(false, vbasis.num_basis, vrng.volume);
  gkyl_dg_vlasov_calc_hamil(
    &vgrid, &vbasis, &vrng, GKYL_MODEL_DEFAULT, vel_ho, hamil_ho, ginv_ho, false
  );
  struct gkyl_array *hamil_d = mkarr(true, vbasis.num_basis, vrng.volume);
  gkyl_array_copy(hamil_d, hamil_ho);

  struct gkyl_array *qmem_ho = mkarr(false, 8 * cbasis.num_basis, crng_ext.volume);
  struct gkyl_array *qmem_d = mkarr(true, 8 * cbasis.num_basis, crng_ext.volume);
  struct gkyl_array *fin_ho = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *fin_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *rhs_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *rhs_ho = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *cfl_d = mkarr(true, 1, prng_ext.volume);
  struct gkyl_array *cfl_ho = mkarr(false, 1, prng_ext.volume);

  int zf[2 * GKYL_MAX_DIM] = {0};
  zf[1] = zf[2] = zf[4] = zf[5] = 1;

  struct gkyl_dg_vlasov_colless_1x2v_p2_inp finp = {
    .phase_grid = &pgrid,
    .conf_range = &crng,
    .vel_range = &vrng,
    .hamil_range = &vrng,
    .phase_range = &prng,
    .hamil = hamil_d,
    .qmem = qmem_d,
    .jacob_pos = pos_d->jacob_pos,
    .jacob_vel = vel_d->jacob_vel,
    .jacob_vel_surf = vel_d->jacob_vel_surf,
    .skip_cell_thresh = 0.0,
    .has_E = true,
    .has_B = true,
    .overwrite_rhs = true,
    .overwrite_cflrate = true,
  };
  memcpy(finp.zero_flux_flags, zf, sizeof(zf));

  // Sub-test A: wide-span 1e250 E/B with 1e-250 f -> must remain finite & non-NaN!
  gkyl_array_clear(qmem_ho, 0.0);
  gkyl_array_clear(fin_ho, 0.0);
  struct gkyl_range_iter ci;
  gkyl_range_iter_init(&ci, &crng_ext);
  while (gkyl_range_iter_next(&ci)) {
    double *qm = (double *)gkyl_array_fetch(qmem_ho, gkyl_range_idx(&crng_ext, ci.idx));
    qm[0] = 1.5e250;
    qm[1] = -0.3e250;
    qm[3] = -1.2e250;
    qm[15] = 0.8e250;
    qm[16] = 0.2e250;
  }
  struct gkyl_range_iter pi;
  gkyl_range_iter_init(&pi, &prng_ext);
  while (gkyl_range_iter_next(&pi)) {
    double *fp = (double *)gkyl_array_fetch(fin_ho, gkyl_range_idx(&prng_ext, pi.idx));
    fp[0] = 2.0e-250;
    fp[1] = 0.5e-250;
    fp[2] = -0.3e-250;
    fp[3] = 0.4e-250;
  }
  gkyl_array_copy(qmem_d, qmem_ho);
  gkyl_array_copy(fin_d, fin_ho);
  gkyl_dg_vlasov_colless_1x2v_p2_fused_advance_cu(&finp, fin_d, cfl_d, rhs_d, NULL);
  gkyl_array_copy(rhs_ho, rhs_d);
  gkyl_array_copy(cfl_ho, cfl_d);

  int nonfin_rhs = 0;
  gkyl_range_iter_init(&pi, &prng);
  while (gkyl_range_iter_next(&pi)) {
    const double *rp = (const double *)gkyl_array_cfetch(rhs_ho, gkyl_range_idx(&prng, pi.idx));
    for (int m = 0; m < (int)pbasis.num_basis; ++m) {
      if (is_nan_bits(rp[m]) || is_inf_bits(rp[m])) {
        ++nonfin_rhs;
      }
    }
  }
  TEST_CHECK_(nonfin_rhs == 0, "1x2v 1e250*1e-250 produced %d non-finite rhs entries", nonfin_rhs);

  // Sub-test B: Inf/NaN propagation without crash and preserving nonfinite class.
  gkyl_array_clear(qmem_ho, 0.0);
  gkyl_array_clear(fin_ho, 1.0);
  {
    int idx0[1] = {crng.lower[0]};
    double *qm = (double *)gkyl_array_fetch(qmem_ho, gkyl_range_idx(&crng, idx0));
    qm[0] = make_qnan_bits();
    int idx1[1] = {crng.lower[0] + 1};
    double *qm1 = (double *)gkyl_array_fetch(qmem_ho, gkyl_range_idx(&crng, idx1));
    qm1[0] = INFINITY;
  }
  gkyl_array_copy(qmem_d, qmem_ho);
  gkyl_array_copy(fin_d, fin_ho);
  gkyl_dg_vlasov_colless_1x2v_p2_fused_advance_cu(&finp, fin_d, cfl_d, rhs_d, NULL);
  gkyl_array_copy(rhs_ho, rhs_d);
  gkyl_array_copy(cfl_ho, cfl_d);
  {
    int idx_nan[3] = {prng.lower[0], prng.lower[1] + 1, prng.lower[2] + 1};
    const double *rp = (const double *)gkyl_array_cfetch(rhs_ho, gkyl_range_idx(&prng, idx_nan));
    TEST_CHECK(is_nan_bits(rp[2]));
    int idx_inf[3] = {prng.lower[0] + 1, prng.lower[1] + 1, prng.lower[2] + 1};
    const double *cp = (const double *)gkyl_array_cfetch(cfl_ho, gkyl_range_idx(&prng, idx_inf));
    TEST_CHECK(is_inf_bits(cp[0]));
  }

  gkyl_array_release(cfl_ho);
  gkyl_array_release(cfl_d);
  gkyl_array_release(rhs_ho);
  gkyl_array_release(rhs_d);
  gkyl_array_release(fin_d);
  gkyl_array_release(fin_ho);
  gkyl_array_release(qmem_d);
  gkyl_array_release(qmem_ho);
  gkyl_array_release(hamil_d);
  gkyl_array_release(ginv_ho);
  gkyl_array_release(hamil_ho);
  gkyl_vlasov_velocity_map_release(vel_ho);
  gkyl_vlasov_velocity_map_release(vel_d);
  gkyl_vlasov_position_map_release(pos_d);
}

#endif

TEST_LIST = {
#ifdef GKYL_HAVE_CUDA
  {"colless_1x2v_p2_supported_gate", test_colless_1x2v_p2_supported_gate},
  {"colless_1x2v_p2_shapes_and_physics", test_colless_1x2v_p2_shapes_and_physics},
  {"colless_1x2v_p2_modes_bcs_skip_jac", test_colless_1x2v_p2_modes_bcs_skip_jac},
  {"colless_1x2v_p2_extreme_exponents", test_colless_1x2v_p2_extreme_exponents_and_nonfinite},
#endif
  {NULL, NULL}
};
