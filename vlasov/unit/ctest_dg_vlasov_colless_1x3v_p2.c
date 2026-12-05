// Unit tests for the 1x3v serendipity p=2 collisionless Vlasov-Maxwell GPU
// fast path (vlasov/zero/dg_vlasov_colless_1x3v_p2_cu.cu).
//
// Compares the direct non-RDC GPU kernels against stock GPU
// (gkyl_dg_vlasov_vel_flux_surf_advance + gkyl_hyper_dg_advance) and host CPU
// references across:
// - Eligibility gating on explicit input properties,
// - Smooth physical Maxwellian + sinusoidal EM inputs (B != 0),
// - Nonzero-initialized rhs/cflrate/vel_flux_surf + random inputs + x zero-flux,
// - Exact B == 0 fast path (all-zero B, negative-zero B, 1D Bz-only, has_B=false),
// - Packed local vel_flux_range and rhs_range (aligned and 0-based) + skip_cell_thresh,
// - Velocity-edge boundary cells, corners, and non-multiple-of-warp volumes.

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
#include <gkyl_dg_vlasov_colless_1x3v_p2_priv.h>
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

static void
test_colless_1x3v_p2_supported_gate(void)
{
  struct gkyl_basis cbasis, vbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, 1, 2);
  gkyl_cart_modal_serendip(&vbasis, 3, 2);
  gkyl_cart_modal_serendip(&pbasis, 4, 2);

  struct gkyl_basis cbasis_2x, pbasis_2x3v, cbasis_p1, pbasis_p1, pbasis_ten;
  gkyl_cart_modal_serendip(&cbasis_2x, 2, 2);
  gkyl_cart_modal_serendip(&pbasis_2x3v, 5, 2);
  gkyl_cart_modal_serendip(&cbasis_p1, 1, 1);
  gkyl_cart_modal_serendip(&pbasis_p1, 4, 1);
  gkyl_cart_modal_tensor(&pbasis_ten, 4, 2);

  int ccells[1] = {4};
  int cghost[1] = {1};
  double clower[1] = {0.0};
  double cupper[1] = {1.0};
  struct gkyl_rect_grid cgrid;
  struct gkyl_range crng, crng_ext;
  gkyl_rect_grid_init(&cgrid, 1, clower, cupper, ccells);
  gkyl_create_grid_ranges(&cgrid, cghost, &crng_ext, &crng);

  int vcells[3] = {4, 4, 4};
  int vghost[3] = {0, 0, 0};
  double vlower[3] = {-3.0, -3.0, -3.0};
  double vupper[3] = {3.0, 3.0, 3.0};
  struct gkyl_rect_grid vgrid;
  struct gkyl_range vrng, vrng_ext;
  gkyl_rect_grid_init(&vgrid, 3, vlower, vupper, vcells);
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

  int zf_ok[2 * GKYL_MAX_DIM] = {0};
  zf_ok[1] = zf_ok[2] = zf_ok[3] = 1;
  zf_ok[5] = zf_ok[6] = zf_ok[7] = 1;

  int zf_bad[2 * GKYL_MAX_DIM] = {0};
  memcpy(zf_bad, zf_ok, sizeof(zf_ok));
  zf_bad[6] = 0;

  // Positive case: x periodic, v zero-flux.
  TEST_CHECK(gkyl_dg_vlasov_colless_1x3v_p2_supported(
    &cbasis, &pbasis, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pos_id, vel_id,
    true, true, false, false, false, zf_ok, true
  ));
  // Positive case with x zero-flux also enabled.
  int zf_x_ok[2 * GKYL_MAX_DIM];
  memcpy(zf_x_ok, zf_ok, sizeof(zf_ok));
  zf_x_ok[0] = zf_x_ok[4] = 1;
  TEST_CHECK(gkyl_dg_vlasov_colless_1x3v_p2_supported(
    &cbasis, &pbasis, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pos_id, vel_id,
    true, false, false, false, false, zf_x_ok, true
  ));

  // Negative cases: every single gate condition.
  TEST_CHECK(!gkyl_dg_vlasov_colless_1x3v_p2_supported(
    &cbasis, &pbasis, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pos_id, vel_id,
    true, true, false, false, false, zf_ok, false
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_1x3v_p2_supported(
    &cbasis_2x, &pbasis_2x3v, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pos_id,
    vel_id, true, true, false, false, false, zf_ok, true
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_1x3v_p2_supported(
    &cbasis_p1, &pbasis_p1, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pos_id,
    vel_id, true, true, false, false, false, zf_ok, true
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_1x3v_p2_supported(
    &cbasis, &pbasis_ten, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pos_id, vel_id,
    true, true, false, false, false, zf_ok, true
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_1x3v_p2_supported(
    &cbasis, &pbasis, GKYL_MODEL_SR, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pos_id, vel_id, true,
    true, false, false, false, zf_ok, true
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_1x3v_p2_supported(
    &cbasis, &pbasis, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_DENSE, GKYL_FIELD_E_B, pos_id, vel_id,
    true, true, false, false, false, zf_ok, true
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_1x3v_p2_supported(
    &cbasis, &pbasis, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_PHI, pos_id, vel_id,
    true, true, false, false, false, zf_ok, true
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_1x3v_p2_supported(
    &cbasis, &pbasis, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pos_nonid, vel_id,
    true, true, false, false, false, zf_ok, true
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_1x3v_p2_supported(
    &cbasis, &pbasis, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pos_id, vel_nonid,
    true, true, false, false, false, zf_ok, true
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_1x3v_p2_supported(
    &cbasis, &pbasis, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pos_id, vel_id,
    true, true, true, false, false, zf_ok, true
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_1x3v_p2_supported(
    &cbasis, &pbasis, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pos_id, vel_id,
    true, true, false, true, false, zf_ok, true
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_1x3v_p2_supported(
    &cbasis, &pbasis, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pos_id, vel_id,
    true, true, false, false, true, zf_ok, true
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_1x3v_p2_supported(
    &cbasis, &pbasis, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pos_id, vel_id,
    true, true, false, false, false, zf_bad, true
  ));

  gkyl_vlasov_position_map_release(pos_id);
  gkyl_vlasov_position_map_release(pos_nonid);
  gkyl_vlasov_velocity_map_release(vel_id);
  gkyl_vlasov_velocity_map_release(vel_nonid);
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

// IEEE-754 bit-level NaN helpers immune to GCC -ffast-math / -ffinite-math-only
// folding isnan(x) to false on host test assertions.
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

static double
rand_sym(uint64_t *state)
{
  // Uniform in [-1.0, 1.0].
  return 2.0 * ((double)(xorshift64(state) >> 11) * (1.0 / 9007199254740992.0)) - 1.0;
}

struct colless_1x3v_case {
  int cells[4];
  bool smooth_inputs;
  bool has_E;
  bool has_B;
  int b_mode; // 0: full 3D B, 1: exact 0.0, 2: negative -0.0, 3: Bz-only (Bx=By=0).
  bool x_zero_flux;
  bool nonzero_init;
  bool overwrite_rhs;
  bool overwrite_cflrate;
  bool use_packed_vfs;
  bool use_packed_rhs;
  bool packed_zero_based;
  double skip_cell_thresh;
  bool check_cpu_ref;
  bool check_m1i;
  uint64_t seed;
};

static void
compare_arrays_range(
  const char *label, const struct gkyl_range *ref_rng, const struct gkyl_array *ref,
  const struct gkyl_range *tst_rng, const struct gkyl_array *tst, int ncomp, double rtol
)
{
  // Pack both slices over the update region so gkyl_unit_array_compare evaluates
  // strict relative-only norms with zero absolute floor on both aligned and
  // zero-based packed ranges (ghost invariance is checked separately).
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

// Verify ghost cells outside local_rng retain exact sentinel value.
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
run_colless_1x3v_case(const char *name, const struct colless_1x3v_case *cfg)
{
  const int cdim = 1, vdim = 3, pdim = 4;
  struct gkyl_basis cbasis, vbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 2);
  gkyl_cart_modal_serendip(&vbasis, vdim, 2);
  gkyl_cart_modal_serendip(&pbasis, pdim, 2);

  double plower[4] = {-1.5, -3.2, -2.8, -3.5};
  double pupper[4] = {2.1, 3.4, 3.0, 2.9};
  int pghost[4] = {1, 0, 0, 0};

  struct gkyl_rect_grid cgrid, vgrid, pgrid;
  struct gkyl_range crng, crng_ext, vrng, vrng_ext, prng, prng_ext;
  gkyl_rect_grid_init(&cgrid, cdim, plower, pupper, cfg->cells);
  gkyl_create_grid_ranges(&cgrid, pghost, &crng_ext, &crng);

  gkyl_rect_grid_init(&vgrid, vdim, plower + 1, pupper + 1, cfg->cells + 1);
  gkyl_create_grid_ranges(&vgrid, pghost + 1, &vrng_ext, &vrng);

  gkyl_rect_grid_init(&pgrid, pdim, plower, pupper, cfg->cells);
  gkyl_create_grid_ranges(&pgrid, pghost, &prng_ext, &prng);

  // Maps and Hamiltonian (GPU + optional host mirror).
  struct gkyl_vlasov_position_map_inp pmap_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_velocity_map_inp vmap_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_position_map *pos_map_d =
    gkyl_vlasov_position_map_new(&cgrid, &crng, &crng_ext, &cbasis, pmap_inp, true);
  struct gkyl_vlasov_velocity_map *vel_map_d =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_inp, false, true);

  struct gkyl_array *hamil_ho = mkarr(false, vbasis.num_basis, vrng.volume);
  struct gkyl_array *gamma_inv_ho = mkarr(false, vbasis.num_basis, vrng.volume);
  struct gkyl_vlasov_velocity_map *vel_map_ho =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_inp, false, false);
  gkyl_dg_vlasov_calc_hamil(
    &vgrid, &vbasis, &vrng, GKYL_MODEL_DEFAULT, vel_map_ho, hamil_ho, gamma_inv_ho, false
  );
  struct gkyl_array *hamil_d = mkarr(true, vbasis.num_basis, vrng.volume);
  gkyl_array_copy(hamil_d, hamil_ho);

  // Build qmem and fin on host, copy to device.
  uint64_t rng_state = cfg->seed;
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
        qm[0 + m] = (0.7 + 0.2 * m) * sin(1.3 * xc[0] + 0.4 * m);
        qm[3 + m] = (0.5 - 0.15 * m) * cos(1.1 * xc[0] - 0.3 * m);
        qm[6 + m] = (-0.6 + 0.1 * m) * sin(0.9 * xc[0] + 0.7 * m);
        qm[9 + m] = (0.8 + 0.1 * m) * cos(1.2 * xc[0] + 0.2 * m);
        qm[12 + m] = (-0.4 + 0.2 * m) * sin(1.5 * xc[0] - 0.5 * m);
        qm[15 + m] = (0.9 - 0.25 * m) * cos(0.8 * xc[0] + 0.6 * m);
      } else {
        for (int comp = 0; comp < 6; ++comp) {
          qm[comp * 3 + m] = 1.5 * rand_sym(&rng_state);
        }
      }
    }
    if (cfg->b_mode == 1) {
      for (int k = 9; k < 18; ++k) {
        qm[k] = 0.0;
      }
    } else if (cfg->b_mode == 2) {
      for (int k = 9; k < 18; ++k) {
        qm[k] = -0.0;
      }
    } else if (cfg->b_mode == 3) {
      for (int k = 9; k < 15; ++k) {
        qm[k] = 0.0;
      }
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
    double xc[4];
    gkyl_rect_grid_cell_center(&pgrid, piter.idx, xc);
    const double v2 = xc[1] * xc[1] + xc[2] * xc[2] + xc[3] * xc[3];
    const bool make_tiny = (cfg->skip_cell_thresh > 0.0) &&
                           (piter.idx[2] <= (prng.lower[2] + prng.upper[2]) / 2);
    const double amp = make_tiny ? (0.1 * cfg->skip_cell_thresh) : 1.0;
    if (cfg->smooth_inputs) {
      const double env = amp * (1.0 + 0.3 * sin(1.7 * xc[0])) * exp(-0.35 * v2);
      fp[0] = 4.0 * env;
      for (int m = 1; m < pbasis.num_basis; ++m) {
        fp[m] = env * 0.25 * cos(0.7 * m + xc[0] + 0.3 * xc[1] - 0.2 * xc[2] + 0.4 * xc[3]) /
                (1.0 + 0.1 * m);
      }
    } else {
      for (int m = 0; m < pbasis.num_basis; ++m) {
        fp[m] = amp * rand_sym(&rng_state);
      }
      if (cfg->skip_cell_thresh > 0.0 && !make_tiny) {
        // Guarantee active cells strictly exceed thresh = 4 * skip_cell_thresh.
        const double sgn = (fp[0] >= 0.0) ? 1.0 : -1.0;
        fp[0] = sgn * (0.5 + 0.5 * fabs(fp[0]));
      }
    }
  }
  struct gkyl_array *fin_d = mkarr(true, fin_ho->ncomp, fin_ho->size);
  gkyl_array_copy(fin_d, fin_ho);

  // Dummy arrays required by stock constructors (unused for GKYL_MODEL_DEFAULT).
  struct gkyl_array *pt_conf_ho = mkarr(false, cbasis.num_basis * 18, crng.volume);
  gkyl_array_clear(pt_conf_ho, 0.0);
  struct gkyl_array *pt_conf_d = mkarr(true, pt_conf_ho->ncomp, pt_conf_ho->size);
  gkyl_array_copy(pt_conf_d, pt_conf_ho);
  struct gkyl_array *pot_tot_d = mkarr(true, 4 * cbasis.num_basis, crng_ext.volume);
  gkyl_array_clear(pot_tot_d, 0.0);
  struct gkyl_array *rad_d = mkarr(true, vdim * vbasis.num_basis, vrng.volume);
  gkyl_array_clear(rad_d, 0.0);

  // Initial values for rhs, cflrate, vel_flux_surf (with distinct ghost sentinels).
  const double ghost_sentinel = 777.25;
  struct gkyl_array *init_rhs_ho = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *init_cfl_ho = mkarr(false, 1, prng_ext.volume);
  struct gkyl_array *init_vfs_ho = mkarr(false, vdim * 20, prng_ext.volume);
  gkyl_array_clear(init_rhs_ho, ghost_sentinel);
  gkyl_array_clear(init_cfl_ho, ghost_sentinel);
  gkyl_array_clear(init_vfs_ho, ghost_sentinel);

  gkyl_range_iter_init(&piter, &prng);
  while (gkyl_range_iter_next(&piter)) {
    const long pid = gkyl_range_idx(&prng, piter.idx);
    double *rp = (double *)gkyl_array_fetch(init_rhs_ho, pid);
    double *cp = (double *)gkyl_array_fetch(init_cfl_ho, pid);
    double *vp = (double *)gkyl_array_fetch(init_vfs_ho, pid);
    if (cfg->nonzero_init) {
      cp[0] = 1.25 + 0.5 * fabs(rand_sym(&rng_state));
      for (int m = 0; m < pbasis.num_basis; ++m) {
        rp[m] = 3.0 * rand_sym(&rng_state);
      }
      for (int k = 0; k < 60; ++k) {
        vp[k] = 2.0 * rand_sym(&rng_state);
      }
    } else {
      cp[0] = 0.0;
      memset(rp, 0, sizeof(double) * pbasis.num_basis);
      memset(vp, 0, sizeof(double) * 60);
    }
  }

  // Zero-flux flags.
  int zero_flux_flags[2 * GKYL_MAX_DIM] = {0};
  if (cfg->x_zero_flux) {
    zero_flux_flags[0] = zero_flux_flags[4] = 1;
  }
  zero_flux_flags[1] = zero_flux_flags[2] = zero_flux_flags[3] = 1;
  zero_flux_flags[5] = zero_flux_flags[6] = zero_flux_flags[7] = 1;

  // ---------------------------------------------------------------------------
  // Stock GPU reference.
  // ---------------------------------------------------------------------------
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

  struct gkyl_array *ref_vfs_d = mkarr(true, 60, prng_ext.volume);
  struct gkyl_array *ref_cfl_d = mkarr(true, 1, prng_ext.volume);
  struct gkyl_array *ref_rhs_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  gkyl_array_copy(ref_vfs_d, init_vfs_ho);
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
  int up_dirs[GKYL_MAX_DIM] = {0, 1, 2, 3};
  gkyl_hyper_dg *slvr_ref =
    gkyl_hyper_dg_new(&pgrid, &pbasis, eqn_ref, pdim, up_dirs, zero_flux_flags, 1, true);

  gkyl_dg_vlasov_vel_flux_surf_advance(
    calc_vfs_ref, &crng, &prng, pt_conf_d, hamil_d, qmem_d, pot_tot_d, rad_d, fin_d, ref_cfl_d,
    ref_vfs_d
  );
  // Snapshot CFL after vel_flux_surf alone so we validate both kernels separately.
  struct gkyl_array *ref_cfl_after_vfs_ho = mkarr(false, 1, prng_ext.volume);
  gkyl_array_copy(ref_cfl_after_vfs_ho, ref_cfl_d);

  gkyl_hyper_dg_advance(slvr_ref, &prng, fin_d, ref_cfl_d, ref_rhs_d);
  TEST_CHECK(cudaDeviceSynchronize() == cudaSuccess);

  struct gkyl_array *ref_vfs_ho = mkarr(false, 60, prng_ext.volume);
  struct gkyl_array *ref_cfl_ho = mkarr(false, 1, prng_ext.volume);
  struct gkyl_array *ref_rhs_ho = mkarr(false, pbasis.num_basis, prng_ext.volume);
  gkyl_array_copy(ref_vfs_ho, ref_vfs_d);
  gkyl_array_copy(ref_cfl_ho, ref_cfl_d);
  gkyl_array_copy(ref_rhs_ho, ref_rhs_d);

  // ---------------------------------------------------------------------------
  // Fast-path GPU kernels under test.
  // ---------------------------------------------------------------------------
  struct gkyl_range packed_rng;
  if (cfg->packed_zero_based) {
    gkyl_range_init_from_shape(&packed_rng, pdim, cfg->cells);
  } else {
    gkyl_range_init(&packed_rng, pdim, prng.lower, prng.upper);
  }

  const struct gkyl_range *tst_vfs_rng = cfg->use_packed_vfs ? &packed_rng : &prng;
  const struct gkyl_range *tst_rhs_rng = cfg->use_packed_rhs ? &packed_rng : &prng;

  struct gkyl_array *tst_vfs_d =
    mkarr(true, 60, cfg->use_packed_vfs ? packed_rng.volume : prng_ext.volume);
  struct gkyl_array *tst_cfl_d = mkarr(true, 1, prng_ext.volume);
  struct gkyl_array *tst_rhs_d =
    mkarr(true, pbasis.num_basis, cfg->use_packed_rhs ? packed_rng.volume : prng_ext.volume);

  if (cfg->use_packed_vfs) {
    struct gkyl_array *tmp_vfs = mkarr(false, 60, packed_rng.volume);
    gkyl_range_iter_init(&piter, &prng);
    while (gkyl_range_iter_next(&piter)) {
      int tidx[4];
      for (int d = 0; d < 4; ++d) {
        tidx[d] = piter.idx[d] + (packed_rng.lower[d] - prng.lower[d]);
      }
      memcpy(
        gkyl_array_fetch(tmp_vfs, gkyl_range_idx(&packed_rng, tidx)),
        gkyl_array_cfetch(init_vfs_ho, gkyl_range_idx(&prng, piter.idx)), sizeof(double) * 60
      );
    }
    gkyl_array_copy(tst_vfs_d, tmp_vfs);
    gkyl_array_release(tmp_vfs);
  } else {
    gkyl_array_copy(tst_vfs_d, init_vfs_ho);
  }

  if (cfg->use_packed_rhs) {
    struct gkyl_array *tmp_rhs = mkarr(false, pbasis.num_basis, packed_rng.volume);
    gkyl_range_iter_init(&piter, &prng);
    while (gkyl_range_iter_next(&piter)) {
      int tidx[4];
      for (int d = 0; d < 4; ++d) {
        tidx[d] = piter.idx[d] + (packed_rng.lower[d] - prng.lower[d]);
      }
      memcpy(
        gkyl_array_fetch(tmp_rhs, gkyl_range_idx(&packed_rng, tidx)),
        gkyl_array_cfetch(init_rhs_ho, gkyl_range_idx(&prng, piter.idx)),
        sizeof(double) * pbasis.num_basis
      );
    }
    gkyl_array_copy(tst_rhs_d, tmp_rhs);
    gkyl_array_release(tmp_rhs);
  } else {
    gkyl_array_copy(tst_rhs_d, init_rhs_ho);
  }
  gkyl_array_copy(tst_cfl_d, init_cfl_ho);

  struct gkyl_dg_vlasov_colless_1x3v_p2_inp fast_inp = {
    .phase_grid = &pgrid,
    .conf_range = &crng,
    .vel_range = &vrng,
    .hamil_range = &vrng,
    .phase_range = &prng,
    .rhs_range = cfg->use_packed_rhs ? &packed_rng : NULL,
    .vel_flux_range = cfg->use_packed_vfs ? &packed_rng : NULL,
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
  memcpy(fast_inp.zero_flux_flags, zero_flux_flags, sizeof(zero_flux_flags));

  gkyl_dg_vlasov_colless_1x3v_p2_vel_flux_surf_cu(&fast_inp, fin_d, tst_cfl_d, tst_vfs_d);
  TEST_CHECK(cudaGetLastError() == cudaSuccess);
  TEST_CHECK(cudaDeviceSynchronize() == cudaSuccess);

  struct gkyl_array *tst_cfl_after_vfs_ho = mkarr(false, 1, prng_ext.volume);
  gkyl_array_copy(tst_cfl_after_vfs_ho, tst_cfl_d);

  gkyl_dg_vlasov_colless_1x3v_p2_hyper_dg_cu(&fast_inp, fin_d, tst_vfs_d, tst_cfl_d, tst_rhs_d);
  TEST_CHECK(cudaGetLastError() == cudaSuccess);
  TEST_CHECK(cudaDeviceSynchronize() == cudaSuccess);

  struct gkyl_array *tst_vfs_ho = mkarr(false, 60, tst_vfs_d->size);
  struct gkyl_array *tst_cfl_ho = mkarr(false, 1, prng_ext.volume);
  struct gkyl_array *tst_rhs_ho = mkarr(false, pbasis.num_basis, tst_rhs_d->size);
  gkyl_array_copy(tst_vfs_ho, tst_vfs_d);
  gkyl_array_copy(tst_cfl_ho, tst_cfl_d);
  gkyl_array_copy(tst_rhs_ho, tst_rhs_d);

  // Compare against stock GPU.
  char lbl[128];
  snprintf(lbl, sizeof(lbl), "%s:vel_flux_surf", name);
  compare_arrays_range(lbl, &prng, ref_vfs_ho, tst_vfs_rng, tst_vfs_ho, 60, 1e-12);
  snprintf(lbl, sizeof(lbl), "%s:cfl_after_vfs", name);
  compare_arrays_range(lbl, &prng, ref_cfl_after_vfs_ho, &prng, tst_cfl_after_vfs_ho, 1, 1e-13);
  snprintf(lbl, sizeof(lbl), "%s:rhs", name);
  compare_arrays_range(lbl, &prng, ref_rhs_ho, tst_rhs_rng, tst_rhs_ho, pbasis.num_basis, 1e-12);
  snprintf(lbl, sizeof(lbl), "%s:cfl_total", name);
  compare_arrays_range(lbl, &prng, ref_cfl_ho, &prng, tst_cfl_ho, 1, 1e-13);

  // Check ghosts remain untouched when using local_ext buffers.
  snprintf(lbl, sizeof(lbl), "%s:cfl_ghosts", name);
  check_ghosts_untouched(lbl, &prng_ext, &prng, tst_cfl_ho, 1, ghost_sentinel);
  if (!cfg->use_packed_vfs) {
    snprintf(lbl, sizeof(lbl), "%s:vfs_ghosts", name);
    check_ghosts_untouched(lbl, &prng_ext, &prng, tst_vfs_ho, 60, ghost_sentinel);
  }
  if (!cfg->use_packed_rhs) {
    snprintf(lbl, sizeof(lbl), "%s:rhs_ghosts", name);
    check_ghosts_untouched(lbl, &prng_ext, &prng, tst_rhs_ho, pbasis.num_basis, ghost_sentinel);
  }

  // ---------------------------------------------------------------------------
  // Milestone 2 Tier 2 fused GPU kernel under test (zero vel_flux_surf array).
  // ---------------------------------------------------------------------------
  struct gkyl_array *fus_cfl_d = mkarr(true, 1, prng_ext.volume);
  struct gkyl_array *fus_rhs_d =
    mkarr(true, pbasis.num_basis, cfg->use_packed_rhs ? packed_rng.volume : prng_ext.volume);
  gkyl_array_copy(fus_cfl_d, init_cfl_ho);
  if (cfg->use_packed_rhs) {
    struct gkyl_array *tmp_rhs = mkarr(false, pbasis.num_basis, packed_rng.volume);
    gkyl_range_iter_init(&piter, &prng);
    while (gkyl_range_iter_next(&piter)) {
      int tidx[4];
      for (int d = 0; d < 4; ++d) {
        tidx[d] = piter.idx[d] + (packed_rng.lower[d] - prng.lower[d]);
      }
      memcpy(
        gkyl_array_fetch(tmp_rhs, gkyl_range_idx(&packed_rng, tidx)),
        gkyl_array_cfetch(init_rhs_ho, gkyl_range_idx(&prng, piter.idx)),
        sizeof(double) * pbasis.num_basis
      );
    }
    gkyl_array_copy(fus_rhs_d, tmp_rhs);
    gkyl_array_release(tmp_rhs);
  } else {
    gkyl_array_copy(fus_rhs_d, init_rhs_ho);
  }

  struct gkyl_array *fus_m1i_d = NULL;
  if (cfg->check_m1i) {
    fus_m1i_d = mkarr(true, vdim * cbasis.num_basis, crng_ext.volume);
    gkyl_array_clear(fus_m1i_d, ghost_sentinel);
  }

  // Note: vel_flux_range is unused by the fused kernel.
  struct gkyl_dg_vlasov_colless_1x3v_p2_inp fus_inp = fast_inp;
  fus_inp.vel_flux_range = NULL;
  gkyl_dg_vlasov_colless_1x3v_p2_fused_advance_cu(&fus_inp, fin_d, fus_cfl_d, fus_rhs_d, fus_m1i_d);
  TEST_CHECK(cudaGetLastError() == cudaSuccess);
  TEST_CHECK(cudaDeviceSynchronize() == cudaSuccess);

  struct gkyl_array *fus_cfl_ho = mkarr(false, 1, prng_ext.volume);
  struct gkyl_array *fus_rhs_ho = mkarr(false, pbasis.num_basis, fus_rhs_d->size);
  gkyl_array_copy(fus_cfl_ho, fus_cfl_d);
  gkyl_array_copy(fus_rhs_ho, fus_rhs_d);

  snprintf(lbl, sizeof(lbl), "%s:fused_rhs", name);
  compare_arrays_range(lbl, &prng, ref_rhs_ho, tst_rhs_rng, fus_rhs_ho, pbasis.num_basis, 1e-12);
  snprintf(lbl, sizeof(lbl), "%s:fused_cfl", name);
  compare_arrays_range(lbl, &prng, ref_cfl_ho, &prng, fus_cfl_ho, 1, 1e-13);

  snprintf(lbl, sizeof(lbl), "%s:fused_cfl_ghosts", name);
  check_ghosts_untouched(lbl, &prng_ext, &prng, fus_cfl_ho, 1, ghost_sentinel);
  if (!cfg->use_packed_rhs) {
    snprintf(lbl, sizeof(lbl), "%s:fused_rhs_ghosts", name);
    check_ghosts_untouched(lbl, &prng_ext, &prng, fus_rhs_ho, pbasis.num_basis, ghost_sentinel);
  }

  if (cfg->check_m1i) {
    struct gkyl_mom_vlasov_inp m1i_inp = {
      .conf_basis = &cbasis,
      .phase_basis = &pbasis,
      .vel_range = &vrng,
      .vel_map = vel_map_d,
      .hamil_range = &vrng,
      .hamil = hamil_d,
      .model_id = GKYL_MODEL_DEFAULT,
      .hamil_id = GKYL_HAMIL_VEL_SPARSE,
      .mom_type = GKYL_F_MOMENT_M1,
      .use_gpu = true,
    };
    struct gkyl_mom_type *m1i_type = gkyl_mom_vlasov_inew(&m1i_inp);
    struct gkyl_mom_calc *m1i_calc = gkyl_mom_calc_new(&pgrid, m1i_type, true);
    struct gkyl_array *ref_m1i_d = mkarr(true, vdim * cbasis.num_basis, crng_ext.volume);
    gkyl_array_clear(ref_m1i_d, ghost_sentinel);
    gkyl_mom_calc_advance(m1i_calc, &prng, &crng, fin_d, ref_m1i_d);
    TEST_CHECK(cudaDeviceSynchronize() == cudaSuccess);

    struct gkyl_array *ref_m1i_ho = mkarr(false, vdim * cbasis.num_basis, crng_ext.volume);
    struct gkyl_array *fus_m1i_ho = mkarr(false, vdim * cbasis.num_basis, crng_ext.volume);
    gkyl_array_copy(ref_m1i_ho, ref_m1i_d);
    gkyl_array_copy(fus_m1i_ho, fus_m1i_d);

    snprintf(lbl, sizeof(lbl), "%s:fused_m1i", name);
    compare_arrays_range(lbl, &crng, ref_m1i_ho, &crng, fus_m1i_ho, vdim * cbasis.num_basis, 1e-13);
    snprintf(lbl, sizeof(lbl), "%s:fused_m1i_ghosts", name);
    check_ghosts_untouched(
      lbl, &crng_ext, &crng, fus_m1i_ho, vdim * cbasis.num_basis, ghost_sentinel
    );

    gkyl_array_release(fus_m1i_ho);
    gkyl_array_release(ref_m1i_ho);
    gkyl_array_release(ref_m1i_d);
    gkyl_mom_calc_release(m1i_calc);
    gkyl_mom_type_release(m1i_type);
  }

  // Optional comparison against stock host CPU path.
  if (cfg->check_cpu_ref) {
    struct gkyl_vlasov_position_map *pos_map_ho =
      gkyl_vlasov_position_map_new(&cgrid, &crng, &crng_ext, &cbasis, pmap_inp, false);
    struct gkyl_array *pot_tot_ho = mkarr(false, 4 * cbasis.num_basis, crng_ext.volume);
    gkyl_array_clear(pot_tot_ho, 0.0);
    struct gkyl_array *rad_ho = mkarr(false, vdim * vbasis.num_basis, vrng.volume);
    gkyl_array_clear(rad_ho, 0.0);

    struct gkyl_dg_vlasov_vel_flux_surf_inp vfs_ho_inp = vfs_inp;
    vfs_ho_inp.vel_map = vel_map_ho;
    vfs_ho_inp.pos_map = pos_map_ho;
    vfs_ho_inp.use_gpu = false;
    struct gkyl_dg_vlasov_vel_flux_surf *calc_vfs_cpu =
      gkyl_dg_vlasov_vel_flux_surf_inew(&vfs_ho_inp);

    struct gkyl_array *cpu_vfs = mkarr(false, 60, prng_ext.volume);
    struct gkyl_array *cpu_cfl = mkarr(false, 1, prng_ext.volume);
    struct gkyl_array *cpu_rhs = mkarr(false, pbasis.num_basis, prng_ext.volume);
    gkyl_array_copy(cpu_vfs, init_vfs_ho);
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
    struct gkyl_dg_eqn *eqn_cpu = gkyl_dg_vlasov_inew(&eqn_ho_inp);
    gkyl_hyper_dg *slvr_cpu =
      gkyl_hyper_dg_new(&pgrid, &pbasis, eqn_cpu, pdim, up_dirs, zero_flux_flags, 1, false);

    gkyl_dg_vlasov_vel_flux_surf_advance(
      calc_vfs_cpu, &crng, &prng, pt_conf_ho, hamil_ho, qmem_ho, pot_tot_ho, rad_ho, fin_ho,
      cpu_cfl, cpu_vfs
    );
    gkyl_hyper_dg_advance(slvr_cpu, &prng, fin_ho, cpu_cfl, cpu_rhs);

    snprintf(lbl, sizeof(lbl), "%s:cpu_rhs", name);
    compare_arrays_range(lbl, &prng, cpu_rhs, tst_rhs_rng, tst_rhs_ho, pbasis.num_basis, 1e-12);
    snprintf(lbl, sizeof(lbl), "%s:cpu_cfl", name);
    compare_arrays_range(lbl, &prng, cpu_cfl, &prng, tst_cfl_ho, 1, 1e-13);
    snprintf(lbl, sizeof(lbl), "%s:fused_cpu_rhs", name);
    compare_arrays_range(lbl, &prng, cpu_rhs, tst_rhs_rng, fus_rhs_ho, pbasis.num_basis, 1e-12);
    snprintf(lbl, sizeof(lbl), "%s:fused_cpu_cfl", name);
    compare_arrays_range(lbl, &prng, cpu_cfl, &prng, fus_cfl_ho, 1, 1e-13);

    gkyl_hyper_dg_release(slvr_cpu);
    gkyl_dg_eqn_release(eqn_cpu);
    gkyl_dg_vlasov_vel_flux_surf_release(calc_vfs_cpu);
    gkyl_array_release(cpu_rhs);
    gkyl_array_release(cpu_cfl);
    gkyl_array_release(cpu_vfs);
    gkyl_array_release(rad_ho);
    gkyl_array_release(pot_tot_ho);
    gkyl_vlasov_position_map_release(pos_map_ho);
  }

  // Cleanup.
  if (fus_m1i_d) {
    gkyl_array_release(fus_m1i_d);
  }
  gkyl_array_release(fus_rhs_ho);
  gkyl_array_release(fus_cfl_ho);
  gkyl_array_release(fus_rhs_d);
  gkyl_array_release(fus_cfl_d);

  gkyl_hyper_dg_release(slvr_ref);
  gkyl_dg_eqn_release(eqn_ref);
  gkyl_dg_vlasov_vel_flux_surf_release(calc_vfs_ref);

  gkyl_array_release(tst_rhs_ho);
  gkyl_array_release(tst_cfl_ho);
  gkyl_array_release(tst_vfs_ho);
  gkyl_array_release(tst_cfl_after_vfs_ho);
  gkyl_array_release(tst_rhs_d);
  gkyl_array_release(tst_cfl_d);
  gkyl_array_release(tst_vfs_d);

  gkyl_array_release(ref_rhs_ho);
  gkyl_array_release(ref_cfl_ho);
  gkyl_array_release(ref_vfs_ho);
  gkyl_array_release(ref_cfl_after_vfs_ho);
  gkyl_array_release(ref_rhs_d);
  gkyl_array_release(ref_cfl_d);
  gkyl_array_release(ref_vfs_d);

  gkyl_array_release(init_vfs_ho);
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
  gkyl_vlasov_velocity_map_release(vel_map_ho);
  gkyl_vlasov_velocity_map_release(vel_map_d);
  gkyl_vlasov_position_map_release(pos_map_d);
}

static void
test_colless_1x3v_p2_smooth_em(void)
{
  struct colless_1x3v_case cfg = {
    .cells = {4, 4, 4, 4},
    .smooth_inputs = true,
    .has_E = true,
    .has_B = true,
    .b_mode = 0,
    .x_zero_flux = false,
    .nonzero_init = false,
    .overwrite_rhs = false,
    .overwrite_cflrate = false,
    .use_packed_vfs = false,
    .use_packed_rhs = false,
    .packed_zero_based = false,
    .skip_cell_thresh = 0.0,
    .check_cpu_ref = true,
    .seed = 0x1001ULL,
  };
  run_colless_1x3v_case("smooth_em_accum", &cfg);

  cfg.overwrite_rhs = true;
  cfg.overwrite_cflrate = true;
  cfg.check_cpu_ref = false;
  run_colless_1x3v_case("smooth_em_overwrite", &cfg);
}

static void
test_colless_1x3v_p2_nonzero_random_em(void)
{
  struct colless_1x3v_case cfg = {
    .cells = {3, 3, 3, 3},
    .smooth_inputs = false,
    .has_E = true,
    .has_B = true,
    .b_mode = 0,
    .x_zero_flux = true,
    .nonzero_init = true,
    .overwrite_rhs = false,
    .overwrite_cflrate = false,
    .use_packed_vfs = false,
    .use_packed_rhs = false,
    .packed_zero_based = false,
    .skip_cell_thresh = 0.0,
    .check_cpu_ref = true,
    .seed = 0x2002ULL,
  };
  run_colless_1x3v_case("random_em_nonzero_accum_xzf", &cfg);

  // Overwrite rhs & cflrate starting from nonzero-initialized buffers.
  cfg.overwrite_rhs = true;
  cfg.overwrite_cflrate = true;
  cfg.x_zero_flux = false;
  cfg.check_cpu_ref = false;
  cfg.seed = 0x2003ULL;
  run_colless_1x3v_case("random_em_nonzero_overwrite", &cfg);
}

static void
test_colless_1x3v_p2_B_zero_fast_path(void)
{
  struct colless_1x3v_case cfg = {
    .cells = {4, 3, 4, 3},
    .smooth_inputs = false,
    .has_E = true,
    .has_B = true,
    .b_mode = 1, // Exact +0.0 B.
    .x_zero_flux = false,
    .nonzero_init = true,
    .overwrite_rhs = false,
    .overwrite_cflrate = false,
    .use_packed_vfs = false,
    .use_packed_rhs = false,
    .packed_zero_based = false,
    .skip_cell_thresh = 0.0,
    .check_cpu_ref = false,
    .seed = 0x3001ULL,
  };
  run_colless_1x3v_case("electrostatic_B_poszero", &cfg);

  cfg.b_mode = 2; // Exact -0.0 B.
  cfg.seed = 0x3002ULL;
  run_colless_1x3v_case("electrostatic_B_negzero", &cfg);

  cfg.b_mode = 3; // 1D Bz-only (Bx=By=0, like 1x3v Weibel).
  cfg.seed = 0x3003ULL;
  run_colless_1x3v_case("weibel_Bz_only", &cfg);

  cfg.has_B = false;
  cfg.b_mode = 0; // Nonzero B in qmem ignored when has_B=false.
  cfg.seed = 0x3004ULL;
  run_colless_1x3v_case("has_B_false", &cfg);
}

static void
test_colless_1x3v_p2_packed_and_skip_thresh(void)
{
  // Packed local vel_flux_surf and rhs (aligned lower), plus skip_cell_thresh > 0.
  struct colless_1x3v_case cfg = {
    .cells = {3, 3, 5, 3},
    .smooth_inputs = false,
    .has_E = true,
    .has_B = true,
    .b_mode = 0,
    .x_zero_flux = true,
    .nonzero_init = true,
    .overwrite_rhs = false,
    .overwrite_cflrate = false,
    .use_packed_vfs = true,
    .use_packed_rhs = true,
    .packed_zero_based = false,
    .skip_cell_thresh = 0.05,
    .check_cpu_ref = false,
    .seed = 0x4001ULL,
  };
  run_colless_1x3v_case("packed_aligned_skip_thresh", &cfg);

  // Zero-based packed local ranges + overwrite mode.
  cfg.packed_zero_based = true;
  cfg.overwrite_rhs = true;
  cfg.overwrite_cflrate = true;
  cfg.x_zero_flux = false;
  cfg.check_m1i = true;
  cfg.seed = 0x4002ULL;
  run_colless_1x3v_case("packed_zero_based_overwrite", &cfg);
}

static void
test_colless_1x3v_p2_fused_edge_tiles_and_m1i(void)
{
  // Non-multiple-of-(4,4,2) velocity grid: 5=4+1, 7=4+3, 3=2+1 (partial edge tiles
  // and interior multi-tile seams along all 3 velocity axes) + fused M1i check.
  struct colless_1x3v_case cfg = {
    .cells = {2, 5, 7, 3},
    .smooth_inputs = false,
    .has_E = true,
    .has_B = true,
    .b_mode = 0,
    .x_zero_flux = false,
    .nonzero_init = true,
    .overwrite_rhs = true,
    .overwrite_cflrate = true,
    .use_packed_vfs = true,
    .use_packed_rhs = true,
    .packed_zero_based = true,
    .skip_cell_thresh = 0.0,
    .check_cpu_ref = false,
    .check_m1i = true,
    .seed = 0x5001ULL,
  };
  run_colless_1x3v_case("fused_partial_tiles_5x7x3_m1i", &cfg);

  // Multi-tile 2x2x2 tile grid (8x8x4) with smooth EM, accumulate mode, and M1i.
  cfg.cells[0] = 3;
  cfg.cells[1] = 8;
  cfg.cells[2] = 8;
  cfg.cells[3] = 4;
  cfg.smooth_inputs = true;
  cfg.overwrite_rhs = false;
  cfg.overwrite_cflrate = false;
  cfg.use_packed_vfs = false;
  cfg.use_packed_rhs = false;
  cfg.packed_zero_based = false;
  cfg.seed = 0x5002ULL;
  run_colless_1x3v_case("fused_multitile_8x8x4_smooth_m1i", &cfg);

  // Minimal 2x2x2 velocity grid (every cell is a velocity domain boundary cell)
  // + x zero-flux + M1i.
  cfg.cells[0] = 2;
  cfg.cells[1] = 2;
  cfg.cells[2] = 2;
  cfg.cells[3] = 2;
  cfg.smooth_inputs = false;
  cfg.x_zero_flux = true;
  cfg.overwrite_rhs = true;
  cfg.overwrite_cflrate = true;
  cfg.seed = 0x5003ULL;
  run_colless_1x3v_case("fused_min_2x2x2_m1i", &cfg);

  // Multi-tile 5x5x3 with nonzero init + skip_cell_thresh + overwrite_rhs/cflrate + M1i:
  // validates #26/#27 skipped-cell zeroing on overwrite and unconditional M1i.
  cfg.cells[0] = 3;
  cfg.cells[1] = 5;
  cfg.cells[2] = 5;
  cfg.cells[3] = 3;
  cfg.x_zero_flux = false;
  cfg.use_packed_rhs = true;
  cfg.packed_zero_based = true;
  cfg.skip_cell_thresh = 0.05;
  cfg.seed = 0x5004ULL;
  run_colless_1x3v_case("fused_multitile_skip_overwrite_m1i", &cfg);
}

// Helper for A2/A3: verify Nx == 1 with single-sided zero-flux wall matches the
// matching boundary cell of a 2-cell stock GPU run and never reads the zero-flux ghost.
static void
check_nx1_single_zf(const char *label, bool lo_zf, bool hi_zf, uint64_t seed)
{
  const int cdim = 1, vdim = 3, pdim = 4;
  struct gkyl_basis cbasis, vbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 2);
  gkyl_cart_modal_serendip(&vbasis, vdim, 2);
  gkyl_cart_modal_serendip(&pbasis, pdim, 2);

  const int cells2[4] = {2, 2, 2, 2};
  const int cells1[4] = {1, 2, 2, 2};
  const int pghost[4] = {1, 0, 0, 0};
  const double dx0 = 1.8;
  const double plower2[4] = {-1.5, -3.2, -2.8, -3.5};
  const double pupper2[4] = {-1.5 + 2.0 * dx0, 3.4, 3.0, 2.9};
  // Align single-cell x-domain with cell i0=1 (if lo_zf) or i0=2 (if hi_zf).
  const double x0_lo1 = hi_zf ? (-1.5 + dx0) : -1.5;
  const double plower1[4] = {x0_lo1, -3.2, -2.8, -3.5};
  const double pupper1[4] = {x0_lo1 + dx0, 3.4, 3.0, 2.9};

  struct gkyl_rect_grid cgrid2, cgrid1, vgrid, pgrid2, pgrid1;
  struct gkyl_range crng2, crng2_ext, crng1, crng1_ext, vrng, vrng_ext;
  struct gkyl_range prng2, prng2_ext, prng1, prng1_ext;
  gkyl_rect_grid_init(&cgrid2, cdim, plower2, pupper2, cells2);
  gkyl_create_grid_ranges(&cgrid2, pghost, &crng2_ext, &crng2);
  gkyl_rect_grid_init(&cgrid1, cdim, plower1, pupper1, cells1);
  gkyl_create_grid_ranges(&cgrid1, pghost, &crng1_ext, &crng1);
  gkyl_rect_grid_init(&vgrid, vdim, plower2 + 1, pupper2 + 1, cells2 + 1);
  gkyl_create_grid_ranges(&vgrid, pghost + 1, &vrng_ext, &vrng);
  gkyl_rect_grid_init(&pgrid2, pdim, plower2, pupper2, cells2);
  gkyl_create_grid_ranges(&pgrid2, pghost, &prng2_ext, &prng2);
  gkyl_rect_grid_init(&pgrid1, pdim, plower1, pupper1, cells1);
  gkyl_create_grid_ranges(&pgrid1, pghost, &prng1_ext, &prng1);

  struct gkyl_vlasov_position_map_inp pmap_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_velocity_map_inp vmap_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_position_map *pos2_d =
    gkyl_vlasov_position_map_new(&cgrid2, &crng2, &crng2_ext, &cbasis, pmap_inp, true);
  struct gkyl_vlasov_position_map *pos1_d =
    gkyl_vlasov_position_map_new(&cgrid1, &crng1, &crng1_ext, &cbasis, pmap_inp, true);
  struct gkyl_vlasov_velocity_map *vel_d =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_inp, false, true);
  struct gkyl_vlasov_velocity_map *vel_ho =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_inp, false, false);

  struct gkyl_array *hamil_ho = mkarr(false, vbasis.num_basis, vrng.volume);
  struct gkyl_array *gamma_inv_ho = mkarr(false, vbasis.num_basis, vrng.volume);
  gkyl_dg_vlasov_calc_hamil(
    &vgrid, &vbasis, &vrng, GKYL_MODEL_DEFAULT, vel_ho, hamil_ho, gamma_inv_ho, false
  );
  struct gkyl_array *hamil_d = mkarr(true, vbasis.num_basis, vrng.volume);
  gkyl_array_copy(hamil_d, hamil_ho);

  uint64_t rng = seed;
  struct gkyl_array *qmem2_ho = mkarr(false, 8 * cbasis.num_basis, crng2_ext.volume);
  gkyl_array_clear(qmem2_ho, 0.0);
  for (int i0 = crng2_ext.lower[0]; i0 <= crng2_ext.upper[0]; ++i0) {
    int idx1[1] = {i0};
    double *qm = (double *)gkyl_array_fetch(qmem2_ho, gkyl_range_idx(&crng2_ext, idx1));
    for (int k = 0; k < 18; ++k) {
      qm[k] = 1.2 * rand_sym(&rng);
    }
  }
  struct gkyl_array *fin2_ho = mkarr(false, pbasis.num_basis, prng2_ext.volume);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &prng2_ext);
  while (gkyl_range_iter_next(&iter)) {
    double *fp = (double *)gkyl_array_fetch(fin2_ho, gkyl_range_idx(&prng2_ext, iter.idx));
    for (int m = 0; m < pbasis.num_basis; ++m) {
      fp[m] = rand_sym(&rng);
    }
  }

  // Run stock GPU on 2-cell grid with the requested single-sided x zero-flux flag.
  int zf[2 * GKYL_MAX_DIM] = {0};
  zf[0] = lo_zf ? 1 : 0;
  zf[4] = hi_zf ? 1 : 0;
  zf[1] = zf[2] = zf[3] = 1;
  zf[5] = zf[6] = zf[7] = 1;

  struct gkyl_array *qmem2_d = mkarr(true, qmem2_ho->ncomp, qmem2_ho->size);
  struct gkyl_array *fin2_d = mkarr(true, fin2_ho->ncomp, fin2_ho->size);
  gkyl_array_copy(qmem2_d, qmem2_ho);
  gkyl_array_copy(fin2_d, fin2_ho);

  struct gkyl_array *pt2_d = mkarr(true, cbasis.num_basis * 18, crng2.volume);
  struct gkyl_array *pot2_d = mkarr(true, 4 * cbasis.num_basis, crng2_ext.volume);
  struct gkyl_array *rad_d = mkarr(true, vdim * vbasis.num_basis, vrng.volume);
  gkyl_array_clear(pt2_d, 0.0);
  gkyl_array_clear(pot2_d, 0.0);
  gkyl_array_clear(rad_d, 0.0);

  struct gkyl_dg_vlasov_vel_flux_surf_inp vfs_inp = {
    .phase_grid = &pgrid2,
    .conf_basis = &cbasis,
    .phase_basis = &pbasis,
    .vel_map = vel_d,
    .pos_map = pos2_d,
    .hamil_range = &vrng,
    .skip_cell_thresh = 0.0,
    .model_id = GKYL_MODEL_DEFAULT,
    .hamil_id = GKYL_HAMIL_VEL_SPARSE,
    .has_E = true,
    .has_phi = false,
    .has_B = true,
    .has_rad = false,
    .use_lo = false,
    .use_gpu = true,
  };
  struct gkyl_dg_vlasov_vel_flux_surf *calc_vfs = gkyl_dg_vlasov_vel_flux_surf_inew(&vfs_inp);
  struct gkyl_array *ref_vfs_d = mkarr(true, 60, prng2_ext.volume);
  struct gkyl_array *ref_cfl_d = mkarr(true, 1, prng2_ext.volume);
  struct gkyl_array *ref_rhs_d = mkarr(true, pbasis.num_basis, prng2_ext.volume);
  gkyl_array_clear(ref_vfs_d, 0.0);
  gkyl_array_clear(ref_cfl_d, 0.0);
  gkyl_array_clear(ref_rhs_d, 0.0);

  struct gkyl_dg_vlasov_inp eqn_inp = {
    .conf_basis = &cbasis,
    .phase_basis = &pbasis,
    .conf_range = &crng2,
    .hamil_range = &vrng,
    .phase_range = &prng2,
    .vel_map = vel_d,
    .pos_map = pos2_d,
    .skip_cell_thresh = 0.0,
    .model_id = GKYL_MODEL_DEFAULT,
    .hamil_id = GKYL_HAMIL_VEL_SPARSE,
    .has_E = true,
    .has_phi = false,
    .has_B = true,
    .has_rad = false,
    .poisson_tensor_conf = pt2_d,
    .hamil = hamil_d,
    .qmem = qmem2_d,
    .pot_tot = pot2_d,
    .vel_flux_surf = ref_vfs_d,
    .f_no_J = 0,
    .rad = rad_d,
    .use_lo = false,
    .use_gpu = true,
  };
  struct gkyl_dg_eqn *eqn_ref = gkyl_dg_vlasov_inew(&eqn_inp);
  int up_dirs[GKYL_MAX_DIM] = {0, 1, 2, 3};
  gkyl_hyper_dg *slvr_ref =
    gkyl_hyper_dg_new(&pgrid2, &pbasis, eqn_ref, pdim, up_dirs, zf, 1, true);
  gkyl_dg_vlasov_vel_flux_surf_advance(
    calc_vfs, &crng2, &prng2, pt2_d, hamil_d, qmem2_d, pot2_d, rad_d, fin2_d, ref_cfl_d, ref_vfs_d
  );
  gkyl_hyper_dg_advance(slvr_ref, &prng2, fin2_d, ref_cfl_d, ref_rhs_d);
  TEST_CHECK(cudaDeviceSynchronize() == cudaSuccess);

  struct gkyl_array *ref_rhs2_ho = mkarr(false, pbasis.num_basis, prng2_ext.volume);
  struct gkyl_array *ref_cfl2_ho = mkarr(false, 1, prng2_ext.volume);
  gkyl_array_copy(ref_rhs2_ho, ref_rhs_d);
  gkyl_array_copy(ref_cfl2_ho, ref_cfl_d);

  // Build 1-cell slice copying the active cell & its open neighbor from the 2-cell grid,
  // and poisoning the zero-flux ghost cell with two distinct huge sentinels.
  const int target_i0 = hi_zf ? 2 : 1;
  const int zf_ghost_i0 = hi_zf ? 2 : 0;
  struct gkyl_array *ref_rhs1_ho = mkarr(false, pbasis.num_basis, prng1_ext.volume);
  struct gkyl_array *ref_cfl1_ho = mkarr(false, 1, prng1_ext.volume);
  gkyl_array_clear(ref_rhs1_ho, 0.0);
  gkyl_array_clear(ref_cfl1_ho, 0.0);

  struct gkyl_array *qmem1_ho = mkarr(false, 8 * cbasis.num_basis, crng1_ext.volume);
  gkyl_array_clear(qmem1_ho, 0.0);
  {
    int src_c[1] = {target_i0};
    int dst_c[1] = {1};
    memcpy(
      gkyl_array_fetch(qmem1_ho, gkyl_range_idx(&crng1_ext, dst_c)),
      gkyl_array_cfetch(qmem2_ho, gkyl_range_idx(&crng2_ext, src_c)),
      sizeof(double) * (size_t)qmem1_ho->ncomp
    );
  }
  struct gkyl_array *qmem1_d = mkarr(true, qmem1_ho->ncomp, qmem1_ho->size);
  gkyl_array_copy(qmem1_d, qmem1_ho);

  struct gkyl_array *fin1_ho = mkarr(false, pbasis.num_basis, prng1_ext.volume);
  struct gkyl_array *fin1_d = mkarr(true, pbasis.num_basis, prng1_ext.volume);
  struct gkyl_array *m1_vfs_d = mkarr(true, 60, prng1_ext.volume);
  struct gkyl_array *m1_cfl_d = mkarr(true, 1, prng1_ext.volume);
  struct gkyl_array *m1_rhs_d = mkarr(true, pbasis.num_basis, prng1_ext.volume);
  struct gkyl_array *m2_cfl_d = mkarr(true, 1, prng1_ext.volume);
  struct gkyl_array *m2_rhs_d = mkarr(true, pbasis.num_basis, prng1_ext.volume);
  struct gkyl_array *m1_rhs_ho = mkarr(false, pbasis.num_basis, prng1_ext.volume);
  struct gkyl_array *m1_cfl_ho = mkarr(false, 1, prng1_ext.volume);
  struct gkyl_array *m2_rhs_ho = mkarr(false, pbasis.num_basis, prng1_ext.volume);
  struct gkyl_array *m2_cfl_ho = mkarr(false, 1, prng1_ext.volume);
  struct gkyl_array *prev_m1_rhs = mkarr(false, pbasis.num_basis, prng1_ext.volume);
  struct gkyl_array *prev_m2_rhs = mkarr(false, pbasis.num_basis, prng1_ext.volume);

  // Extract reference cell target_i0 from 2-cell stock run into prng1_ext.
  gkyl_range_iter_init(&iter, &prng1);
  while (gkyl_range_iter_next(&iter)) {
    int src_idx[4] = {target_i0, iter.idx[1], iter.idx[2], iter.idx[3]};
    memcpy(
      gkyl_array_fetch(ref_rhs1_ho, gkyl_range_idx(&prng1, iter.idx)),
      gkyl_array_cfetch(ref_rhs2_ho, gkyl_range_idx(&prng2, src_idx)),
      sizeof(double) * (size_t)pbasis.num_basis
    );
    memcpy(
      gkyl_array_fetch(ref_cfl1_ho, gkyl_range_idx(&prng1, iter.idx)),
      gkyl_array_cfetch(ref_cfl2_ho, gkyl_range_idx(&prng2, src_idx)), sizeof(double)
    );
  }

  const double sentinels[2] = {9.87e6, -4.32e6};
  for (int pass = 0; pass < 2; ++pass) {
    gkyl_range_iter_init(&iter, &prng1_ext);
    while (gkyl_range_iter_next(&iter)) {
      double *dst = (double *)gkyl_array_fetch(fin1_ho, gkyl_range_idx(&prng1_ext, iter.idx));
      if (iter.idx[0] == zf_ghost_i0) {
        for (int m = 0; m < pbasis.num_basis; ++m) {
          dst[m] = sentinels[pass];
        }
      } else {
        int src_i0 = target_i0 + (iter.idx[0] - 1);
        int src_idx[4] = {src_i0, iter.idx[1], iter.idx[2], iter.idx[3]};
        memcpy(
          dst, gkyl_array_cfetch(fin2_ho, gkyl_range_idx(&prng2_ext, src_idx)),
          sizeof(double) * (size_t)pbasis.num_basis
        );
      }
    }
    gkyl_array_copy(fin1_d, fin1_ho);
    gkyl_array_clear(m1_vfs_d, 0.0);
    gkyl_array_clear(m1_cfl_d, 0.0);
    gkyl_array_clear(m1_rhs_d, 0.0);
    gkyl_array_clear(m2_cfl_d, 0.0);
    gkyl_array_clear(m2_rhs_d, 0.0);

    struct gkyl_dg_vlasov_colless_1x3v_p2_inp inp = {
      .phase_grid = &pgrid1,
      .conf_range = &crng1,
      .vel_range = &vrng,
      .hamil_range = &vrng,
      .phase_range = &prng1,
      .rhs_range = NULL,
      .vel_flux_range = NULL,
      .hamil = hamil_d,
      .qmem = qmem1_d,
      .jacob_pos = pos1_d->jacob_pos,
      .jacob_vel = vel_d->jacob_vel,
      .jacob_vel_surf = vel_d->jacob_vel_surf,
      .skip_cell_thresh = 0.0,
      .has_E = true,
      .has_B = true,
      .overwrite_rhs = true,
      .overwrite_cflrate = true,
    };
    memcpy(inp.zero_flux_flags, zf, sizeof(zf));

    gkyl_dg_vlasov_colless_1x3v_p2_vel_flux_surf_cu(&inp, fin1_d, m1_cfl_d, m1_vfs_d);
    gkyl_dg_vlasov_colless_1x3v_p2_hyper_dg_cu(&inp, fin1_d, m1_vfs_d, m1_cfl_d, m1_rhs_d);
    gkyl_dg_vlasov_colless_1x3v_p2_fused_advance_cu(&inp, fin1_d, m2_cfl_d, m2_rhs_d, NULL);
    TEST_CHECK(cudaGetLastError() == cudaSuccess);
    TEST_CHECK(cudaDeviceSynchronize() == cudaSuccess);

    gkyl_array_copy(m1_rhs_ho, m1_rhs_d);
    gkyl_array_copy(m1_cfl_ho, m1_cfl_d);
    gkyl_array_copy(m2_rhs_ho, m2_rhs_d);
    gkyl_array_copy(m2_cfl_ho, m2_cfl_d);

    char lbl[128];
    snprintf(lbl, sizeof(lbl), "%s:p%d:m1_rhs", label, pass);
    compare_arrays_range(lbl, &prng1, ref_rhs1_ho, &prng1, m1_rhs_ho, pbasis.num_basis, 1e-12);
    snprintf(lbl, sizeof(lbl), "%s:p%d:m1_cfl", label, pass);
    compare_arrays_range(lbl, &prng1, ref_cfl1_ho, &prng1, m1_cfl_ho, 1, 1e-13);
    snprintf(lbl, sizeof(lbl), "%s:p%d:m2_rhs", label, pass);
    compare_arrays_range(lbl, &prng1, ref_rhs1_ho, &prng1, m2_rhs_ho, pbasis.num_basis, 1e-12);
    snprintf(lbl, sizeof(lbl), "%s:p%d:m2_cfl", label, pass);
    compare_arrays_range(lbl, &prng1, ref_cfl1_ho, &prng1, m2_cfl_ho, 1, 1e-13);

    if (pass == 0) {
      gkyl_array_copy(prev_m1_rhs, m1_rhs_ho);
      gkyl_array_copy(prev_m2_rhs, m2_rhs_ho);
    } else {
      const struct gkyl_unit_array_diff dm1 =
        gkyl_unit_array_compare(prev_m1_rhs, m1_rhs_ho, &prng1_ext, &prng1);
      const struct gkyl_unit_array_diff dm2 =
        gkyl_unit_array_compare(prev_m2_rhs, m2_rhs_ho, &prng1_ext, &prng1);
      TEST_CHECK_(
        dm1.max_abs == 0.0, "%s: M1 read zero-flux ghost (max_abs=%.3e)", label, dm1.max_abs
      );
      TEST_CHECK_(
        dm2.max_abs == 0.0, "%s: M2 read zero-flux ghost (max_abs=%.3e)", label, dm2.max_abs
      );
    }
  }

  gkyl_array_release(prev_m2_rhs);
  gkyl_array_release(prev_m1_rhs);
  gkyl_array_release(m2_cfl_ho);
  gkyl_array_release(m2_rhs_ho);
  gkyl_array_release(m1_cfl_ho);
  gkyl_array_release(m1_rhs_ho);
  gkyl_array_release(m2_rhs_d);
  gkyl_array_release(m2_cfl_d);
  gkyl_array_release(m1_rhs_d);
  gkyl_array_release(m1_cfl_d);
  gkyl_array_release(m1_vfs_d);
  gkyl_array_release(fin1_d);
  gkyl_array_release(fin1_ho);
  gkyl_array_release(qmem1_d);
  gkyl_array_release(qmem1_ho);
  gkyl_array_release(ref_cfl1_ho);
  gkyl_array_release(ref_rhs1_ho);
  gkyl_array_release(ref_cfl2_ho);
  gkyl_array_release(ref_rhs2_ho);
  gkyl_hyper_dg_release(slvr_ref);
  gkyl_dg_eqn_release(eqn_ref);
  gkyl_dg_vlasov_vel_flux_surf_release(calc_vfs);
  gkyl_array_release(ref_rhs_d);
  gkyl_array_release(ref_cfl_d);
  gkyl_array_release(ref_vfs_d);
  gkyl_array_release(rad_d);
  gkyl_array_release(pot2_d);
  gkyl_array_release(pt2_d);
  gkyl_array_release(fin2_d);
  gkyl_array_release(qmem2_d);
  gkyl_array_release(fin2_ho);
  gkyl_array_release(qmem2_ho);
  gkyl_array_release(hamil_d);
  gkyl_array_release(gamma_inv_ho);
  gkyl_array_release(hamil_ho);
  gkyl_vlasov_velocity_map_release(vel_ho);
  gkyl_vlasov_velocity_map_release(vel_d);
  gkyl_vlasov_position_map_release(pos1_d);
  gkyl_vlasov_position_map_release(pos2_d);
}

static void
test_colless_1x3v_p2_nx1_zero_flux_edges(void)
{
  // A2: 1-cell conf grids with single-sided zero-flux wall (matches rightmost
  // and leftmost MPI ranks when Nx == cuts_x).
  check_nx1_single_zf("nx1_nonzf_zf_hi", false, true, 0x6001ULL);
  check_nx1_single_zf("nx1_zf_nonzf_lo", true, false, 0x6002ULL);

  // A3: 1-cell conf grid with BOTH x-walls zero-flux: must drop x-surface flux
  // completely, never read either x-ghost, leave cfl_x == 0, and conserve total N.
  const int cdim = 1, vdim = 3, pdim = 4;
  struct gkyl_basis cbasis, vbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 2);
  gkyl_cart_modal_serendip(&vbasis, vdim, 2);
  gkyl_cart_modal_serendip(&pbasis, pdim, 2);

  const int cells[4] = {1, 3, 2, 2};
  const int pghost[4] = {1, 0, 0, 0};
  const double plower[4] = {-1.0, -3.0, -3.0, -3.0};
  const double pupper[4] = {1.0, 3.0, 3.0, 3.0};
  struct gkyl_rect_grid cgrid, vgrid, pgrid;
  struct gkyl_range crng, crng_ext, vrng, vrng_ext, prng, prng_ext;
  gkyl_rect_grid_init(&cgrid, cdim, plower, pupper, cells);
  gkyl_create_grid_ranges(&cgrid, pghost, &crng_ext, &crng);
  gkyl_rect_grid_init(&vgrid, vdim, plower + 1, pupper + 1, cells + 1);
  gkyl_create_grid_ranges(&vgrid, pghost + 1, &vrng_ext, &vrng);
  gkyl_rect_grid_init(&pgrid, pdim, plower, pupper, cells);
  gkyl_create_grid_ranges(&pgrid, pghost, &prng_ext, &prng);

  struct gkyl_vlasov_position_map_inp pmap_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_velocity_map_inp vmap_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_position_map *pos_d =
    gkyl_vlasov_position_map_new(&cgrid, &crng, &crng_ext, &cbasis, pmap_inp, true);
  struct gkyl_vlasov_velocity_map *vel_d =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_inp, false, true);
  struct gkyl_vlasov_velocity_map *vel_ho =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_inp, false, false);

  struct gkyl_array *hamil_ho = mkarr(false, vbasis.num_basis, vrng.volume);
  struct gkyl_array *gamma_inv_ho = mkarr(false, vbasis.num_basis, vrng.volume);
  gkyl_dg_vlasov_calc_hamil(
    &vgrid, &vbasis, &vrng, GKYL_MODEL_DEFAULT, vel_ho, hamil_ho, gamma_inv_ho, false
  );
  struct gkyl_array *hamil_d = mkarr(true, vbasis.num_basis, vrng.volume);
  gkyl_array_copy(hamil_d, hamil_ho);

  uint64_t rng = 0x6003ULL;
  struct gkyl_array *qmem_ho = mkarr(false, 8 * cbasis.num_basis, crng_ext.volume);
  gkyl_array_clear(qmem_ho, 0.0);
  {
    int idx1[1] = {1};
    double *qm = (double *)gkyl_array_fetch(qmem_ho, gkyl_range_idx(&crng_ext, idx1));
    for (int k = 0; k < 18; ++k) {
      qm[k] = 1.1 * rand_sym(&rng);
    }
  }
  struct gkyl_array *qmem_d = mkarr(true, qmem_ho->ncomp, qmem_ho->size);
  gkyl_array_copy(qmem_d, qmem_ho);

  struct gkyl_array *fin_ho = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &prng);
  while (gkyl_range_iter_next(&iter)) {
    double *fp = (double *)gkyl_array_fetch(fin_ho, gkyl_range_idx(&prng_ext, iter.idx));
    for (int m = 0; m < pbasis.num_basis; ++m) {
      fp[m] = rand_sym(&rng);
    }
  }
  struct gkyl_array *fin_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *vfs_d = mkarr(true, 60, prng_ext.volume);
  struct gkyl_array *m1_cfl_d = mkarr(true, 1, prng_ext.volume);
  struct gkyl_array *m1_rhs_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *m2_cfl_d = mkarr(true, 1, prng_ext.volume);
  struct gkyl_array *m2_rhs_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *m1_cfl_vfs_ho = mkarr(false, 1, prng_ext.volume);
  struct gkyl_array *m1_cfl_ho = mkarr(false, 1, prng_ext.volume);
  struct gkyl_array *m1_rhs_ho = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *m2_cfl_ho = mkarr(false, 1, prng_ext.volume);
  struct gkyl_array *m2_rhs_ho = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *prev_m1_rhs = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *prev_m2_rhs = mkarr(false, pbasis.num_basis, prng_ext.volume);

  int zf[2 * GKYL_MAX_DIM] = {1, 1, 1, 1, 1, 1, 1, 1};
  const double sentinels[2] = {1.23e7, -5.67e7};
  for (int pass = 0; pass < 2; ++pass) {
    gkyl_range_iter_init(&iter, &prng_ext);
    while (gkyl_range_iter_next(&iter)) {
      if (!gkyl_range_contains_idx(&prng, iter.idx)) {
        double *fp = (double *)gkyl_array_fetch(fin_ho, gkyl_range_idx(&prng_ext, iter.idx));
        for (int m = 0; m < pbasis.num_basis; ++m) {
          fp[m] = sentinels[pass];
        }
      }
    }
    gkyl_array_copy(fin_d, fin_ho);
    gkyl_array_clear(vfs_d, 0.0);
    gkyl_array_clear(m1_cfl_d, 0.0);
    gkyl_array_clear(m1_rhs_d, 0.0);
    gkyl_array_clear(m2_cfl_d, 0.0);
    gkyl_array_clear(m2_rhs_d, 0.0);

    struct gkyl_dg_vlasov_colless_1x3v_p2_inp inp = {
      .phase_grid = &pgrid,
      .conf_range = &crng,
      .vel_range = &vrng,
      .hamil_range = &vrng,
      .phase_range = &prng,
      .rhs_range = NULL,
      .vel_flux_range = NULL,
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
    memcpy(inp.zero_flux_flags, zf, sizeof(zf));

    gkyl_dg_vlasov_colless_1x3v_p2_vel_flux_surf_cu(&inp, fin_d, m1_cfl_d, vfs_d);
    TEST_CHECK(cudaDeviceSynchronize() == cudaSuccess);
    gkyl_array_copy(m1_cfl_vfs_ho, m1_cfl_d);
    gkyl_dg_vlasov_colless_1x3v_p2_hyper_dg_cu(&inp, fin_d, vfs_d, m1_cfl_d, m1_rhs_d);
    gkyl_dg_vlasov_colless_1x3v_p2_fused_advance_cu(&inp, fin_d, m2_cfl_d, m2_rhs_d, NULL);
    TEST_CHECK(cudaGetLastError() == cudaSuccess);
    TEST_CHECK(cudaDeviceSynchronize() == cudaSuccess);

    gkyl_array_copy(m1_cfl_ho, m1_cfl_d);
    gkyl_array_copy(m1_rhs_ho, m1_rhs_d);
    gkyl_array_copy(m2_cfl_ho, m2_cfl_d);
    gkyl_array_copy(m2_rhs_ho, m2_rhs_d);

    compare_arrays_range("nx1_zf_zf:m1_vs_m2_rhs", &prng, m1_rhs_ho, &prng, m2_rhs_ho, 48, 1e-13);
    compare_arrays_range("nx1_zf_zf:m1_vs_m2_cfl", &prng, m1_cfl_ho, &prng, m2_cfl_ho, 1, 1e-13);
    // Dual zero-flux x-walls must contribute cfl_x == 0.
    const struct gkyl_unit_array_diff dcfl =
      gkyl_unit_array_compare(m1_cfl_vfs_ho, m1_cfl_ho, &prng_ext, &prng);
    TEST_CHECK_(dcfl.max_abs == 0.0, "nx1_zf_zf: cfl_x nonzero (%.3e)", dcfl.max_abs);

    // Exact global particle number conservation: sum_v rhs[0] == 0.
    double sum_m1 = 0.0, abs_m1 = 0.0, sum_m2 = 0.0, abs_m2 = 0.0;
    gkyl_range_iter_init(&iter, &prng);
    while (gkyl_range_iter_next(&iter)) {
      const long lin = gkyl_range_idx(&prng, iter.idx);
      const double r1 = ((const double *)gkyl_array_cfetch(m1_rhs_ho, lin))[0];
      const double r2 = ((const double *)gkyl_array_cfetch(m2_rhs_ho, lin))[0];
      sum_m1 += r1;
      abs_m1 += fabs(r1);
      sum_m2 += r2;
      abs_m2 += fabs(r2);
    }
    TEST_CHECK_(fabs(sum_m1) <= 1e-13 * abs_m1, "nx1_zf_zf: M1 conservation err=%.3e", sum_m1);
    TEST_CHECK_(fabs(sum_m2) <= 1e-13 * abs_m2, "nx1_zf_zf: M2 conservation err=%.3e", sum_m2);

    if (pass == 0) {
      gkyl_array_copy(prev_m1_rhs, m1_rhs_ho);
      gkyl_array_copy(prev_m2_rhs, m2_rhs_ho);
    } else {
      const struct gkyl_unit_array_diff dm1 =
        gkyl_unit_array_compare(prev_m1_rhs, m1_rhs_ho, &prng_ext, &prng);
      const struct gkyl_unit_array_diff dm2 =
        gkyl_unit_array_compare(prev_m2_rhs, m2_rhs_ho, &prng_ext, &prng);
      TEST_CHECK_(dm1.max_abs == 0.0, "nx1_zf_zf: M1 read x-ghost (%.3e)", dm1.max_abs);
      TEST_CHECK_(dm2.max_abs == 0.0, "nx1_zf_zf: M2 read x-ghost (%.3e)", dm2.max_abs);
    }
  }

  gkyl_array_release(prev_m2_rhs);
  gkyl_array_release(prev_m1_rhs);
  gkyl_array_release(m2_rhs_ho);
  gkyl_array_release(m2_cfl_ho);
  gkyl_array_release(m1_rhs_ho);
  gkyl_array_release(m1_cfl_ho);
  gkyl_array_release(m1_cfl_vfs_ho);
  gkyl_array_release(m2_rhs_d);
  gkyl_array_release(m2_cfl_d);
  gkyl_array_release(m1_rhs_d);
  gkyl_array_release(m1_cfl_d);
  gkyl_array_release(vfs_d);
  gkyl_array_release(fin_d);
  gkyl_array_release(fin_ho);
  gkyl_array_release(qmem_d);
  gkyl_array_release(qmem_ho);
  gkyl_array_release(hamil_d);
  gkyl_array_release(gamma_inv_ho);
  gkyl_array_release(hamil_ho);
  gkyl_vlasov_velocity_map_release(vel_ho);
  gkyl_vlasov_velocity_map_release(vel_d);
  gkyl_vlasov_position_map_release(pos_d);
}

static void
test_colless_1x3v_p2_nv1_and_nan_b(void)
{
  const int cdim = 1, vdim = 3, pdim = 4;
  struct gkyl_basis cbasis, vbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 2);
  gkyl_cart_modal_serendip(&vbasis, vdim, 2);
  gkyl_cart_modal_serendip(&pbasis, pdim, 2);

  // A4: Nv_d == 1 along each velocity axis and all three simultaneously (must not OOB).
  const int shapes[4][4] = {{2, 1, 2, 2}, {2, 2, 1, 2}, {2, 2, 2, 1}, {2, 1, 1, 1}};
  const double plower[4] = {-1.2, -2.5, -2.5, -2.5};
  const double pupper[4] = {1.2, 2.5, 2.5, 2.5};
  const int pghost[4] = {1, 0, 0, 0};
  const double ghost_sentinel = 777.25;

  for (int s = 0; s < 4; ++s) {
    struct gkyl_rect_grid cgrid, vgrid, pgrid;
    struct gkyl_range crng, crng_ext, vrng, vrng_ext, prng, prng_ext;
    gkyl_rect_grid_init(&cgrid, cdim, plower, pupper, shapes[s]);
    gkyl_create_grid_ranges(&cgrid, pghost, &crng_ext, &crng);
    gkyl_rect_grid_init(&vgrid, vdim, plower + 1, pupper + 1, shapes[s] + 1);
    gkyl_create_grid_ranges(&vgrid, pghost + 1, &vrng_ext, &vrng);
    gkyl_rect_grid_init(&pgrid, pdim, plower, pupper, shapes[s]);
    gkyl_create_grid_ranges(&pgrid, pghost, &prng_ext, &prng);

    struct gkyl_vlasov_position_map_inp pmap_inp[GKYL_MAX_CDIM] = {0};
    struct gkyl_vlasov_velocity_map_inp vmap_inp[GKYL_MAX_CDIM] = {0};
    struct gkyl_vlasov_position_map *pos_d =
      gkyl_vlasov_position_map_new(&cgrid, &crng, &crng_ext, &cbasis, pmap_inp, true);
    struct gkyl_vlasov_velocity_map *vel_d =
      gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_inp, false, true);
    struct gkyl_vlasov_velocity_map *vel_ho =
      gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_inp, false, false);

    struct gkyl_array *hamil_ho = mkarr(false, vbasis.num_basis, vrng.volume);
    struct gkyl_array *gamma_inv_ho = mkarr(false, vbasis.num_basis, vrng.volume);
    gkyl_dg_vlasov_calc_hamil(
      &vgrid, &vbasis, &vrng, GKYL_MODEL_DEFAULT, vel_ho, hamil_ho, gamma_inv_ho, false
    );
    struct gkyl_array *hamil_d = mkarr(true, vbasis.num_basis, vrng.volume);
    gkyl_array_copy(hamil_d, hamil_ho);

    uint64_t rng = 0x7001ULL + (uint64_t)s;
    struct gkyl_array *qmem_ho = mkarr(false, 8 * cbasis.num_basis, crng_ext.volume);
    gkyl_array_clear(qmem_ho, 0.0);
    struct gkyl_range_iter citer;
    gkyl_range_iter_init(&citer, &crng_ext);
    while (gkyl_range_iter_next(&citer)) {
      double *qm = (double *)gkyl_array_fetch(qmem_ho, gkyl_range_idx(&crng_ext, citer.idx));
      for (int k = 0; k < 18; ++k) {
        qm[k] = rand_sym(&rng);
      }
    }
    struct gkyl_array *qmem_d = mkarr(true, qmem_ho->ncomp, qmem_ho->size);
    gkyl_array_copy(qmem_d, qmem_ho);

    struct gkyl_array *fin_ho = mkarr(false, pbasis.num_basis, prng_ext.volume);
    struct gkyl_range_iter piter;
    gkyl_range_iter_init(&piter, &prng_ext);
    while (gkyl_range_iter_next(&piter)) {
      double *fp = (double *)gkyl_array_fetch(fin_ho, gkyl_range_idx(&prng_ext, piter.idx));
      for (int m = 0; m < pbasis.num_basis; ++m) {
        fp[m] = rand_sym(&rng);
      }
    }
    struct gkyl_array *fin_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
    gkyl_array_copy(fin_d, fin_ho);

    struct gkyl_array *vfs_d = mkarr(true, 60, prng_ext.volume);
    struct gkyl_array *m1_cfl_d = mkarr(true, 1, prng_ext.volume);
    struct gkyl_array *m1_rhs_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
    struct gkyl_array *m2_cfl_d = mkarr(true, 1, prng_ext.volume);
    struct gkyl_array *m2_rhs_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
    struct gkyl_array *m2_m1i_d = mkarr(true, vdim * cbasis.num_basis, crng_ext.volume);
    gkyl_array_clear(vfs_d, ghost_sentinel);
    gkyl_array_clear(m1_cfl_d, ghost_sentinel);
    gkyl_array_clear(m1_rhs_d, ghost_sentinel);
    gkyl_array_clear(m2_cfl_d, ghost_sentinel);
    gkyl_array_clear(m2_rhs_d, ghost_sentinel);
    gkyl_array_clear(m2_m1i_d, ghost_sentinel);

    int zf[2 * GKYL_MAX_DIM] = {1, 1, 1, 1, 1, 1, 1, 1};
    struct gkyl_dg_vlasov_colless_1x3v_p2_inp inp = {
      .phase_grid = &pgrid,
      .conf_range = &crng,
      .vel_range = &vrng,
      .hamil_range = &vrng,
      .phase_range = &prng,
      .rhs_range = NULL,
      .vel_flux_range = NULL,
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
    memcpy(inp.zero_flux_flags, zf, sizeof(zf));

    gkyl_dg_vlasov_colless_1x3v_p2_vel_flux_surf_cu(&inp, fin_d, m1_cfl_d, vfs_d);
    gkyl_dg_vlasov_colless_1x3v_p2_hyper_dg_cu(&inp, fin_d, vfs_d, m1_cfl_d, m1_rhs_d);
    gkyl_dg_vlasov_colless_1x3v_p2_fused_advance_cu(&inp, fin_d, m2_cfl_d, m2_rhs_d, m2_m1i_d);
    TEST_CHECK(cudaGetLastError() == cudaSuccess);
    TEST_CHECK(cudaDeviceSynchronize() == cudaSuccess);

    struct gkyl_array *m1_rhs_ho = mkarr(false, pbasis.num_basis, prng_ext.volume);
    struct gkyl_array *m1_cfl_ho = mkarr(false, 1, prng_ext.volume);
    struct gkyl_array *m2_rhs_ho = mkarr(false, pbasis.num_basis, prng_ext.volume);
    struct gkyl_array *m2_cfl_ho = mkarr(false, 1, prng_ext.volume);
    gkyl_array_copy(m1_rhs_ho, m1_rhs_d);
    gkyl_array_copy(m1_cfl_ho, m1_cfl_d);
    gkyl_array_copy(m2_rhs_ho, m2_rhs_d);
    gkyl_array_copy(m2_cfl_ho, m2_cfl_d);

    char lbl[128];
    snprintf(lbl, sizeof(lbl), "nv1_s%d:m1_vs_m2_rhs", s);
    compare_arrays_range(lbl, &prng, m1_rhs_ho, &prng, m2_rhs_ho, pbasis.num_basis, 1e-13);
    snprintf(lbl, sizeof(lbl), "nv1_s%d:m1_vs_m2_cfl", s);
    compare_arrays_range(lbl, &prng, m1_cfl_ho, &prng, m2_cfl_ho, 1, 1e-13);
    check_ghosts_untouched("nv1:m1_rhs_ghosts", &prng_ext, &prng, m1_rhs_ho, 48, ghost_sentinel);
    check_ghosts_untouched("nv1:m2_rhs_ghosts", &prng_ext, &prng, m2_rhs_ho, 48, ghost_sentinel);

    // Exact global conservation across all cells (all walls zero-flux).
    double sum_r = 0.0, abs_r = 0.0;
    gkyl_range_iter_init(&piter, &prng);
    while (gkyl_range_iter_next(&piter)) {
      const double r0 =
        ((const double *)gkyl_array_cfetch(m2_rhs_ho, gkyl_range_idx(&prng, piter.idx)))[0];
      sum_r += r0;
      abs_r += fabs(r0);
    }
    TEST_CHECK_(fabs(sum_r) <= 1e-13 * abs_r, "nv1_s%d: conservation err=%.3e", s, sum_r);

    // Verify fused M1i matches stock mom_calc on Nv_d == 1 too.
    struct gkyl_mom_vlasov_inp m1i_inp = {
      .conf_basis = &cbasis,
      .phase_basis = &pbasis,
      .vel_range = &vrng,
      .vel_map = vel_d,
      .hamil_range = &vrng,
      .hamil = hamil_d,
      .model_id = GKYL_MODEL_DEFAULT,
      .hamil_id = GKYL_HAMIL_VEL_SPARSE,
      .mom_type = GKYL_F_MOMENT_M1,
      .use_gpu = true,
    };
    struct gkyl_mom_type *m1i_type = gkyl_mom_vlasov_inew(&m1i_inp);
    struct gkyl_mom_calc *m1i_calc = gkyl_mom_calc_new(&pgrid, m1i_type, true);
    struct gkyl_array *ref_m1i_d = mkarr(true, vdim * cbasis.num_basis, crng_ext.volume);
    gkyl_array_clear(ref_m1i_d, ghost_sentinel);
    gkyl_mom_calc_advance(m1i_calc, &prng, &crng, fin_d, ref_m1i_d);
    TEST_CHECK(cudaDeviceSynchronize() == cudaSuccess);
    struct gkyl_array *ref_m1i_ho = mkarr(false, vdim * cbasis.num_basis, crng_ext.volume);
    struct gkyl_array *m2_m1i_ho = mkarr(false, vdim * cbasis.num_basis, crng_ext.volume);
    gkyl_array_copy(ref_m1i_ho, ref_m1i_d);
    gkyl_array_copy(m2_m1i_ho, m2_m1i_d);
    snprintf(lbl, sizeof(lbl), "nv1_s%d:fused_m1i", s);
    compare_arrays_range(lbl, &crng, ref_m1i_ho, &crng, m2_m1i_ho, vdim * cbasis.num_basis, 1e-13);

    gkyl_array_release(m2_m1i_ho);
    gkyl_array_release(ref_m1i_ho);
    gkyl_array_release(ref_m1i_d);
    gkyl_mom_calc_release(m1i_calc);
    gkyl_mom_type_release(m1i_type);
    gkyl_array_release(m2_cfl_ho);
    gkyl_array_release(m2_rhs_ho);
    gkyl_array_release(m1_cfl_ho);
    gkyl_array_release(m1_rhs_ho);
    gkyl_array_release(m2_m1i_d);
    gkyl_array_release(m2_rhs_d);
    gkyl_array_release(m2_cfl_d);
    gkyl_array_release(m1_rhs_d);
    gkyl_array_release(m1_cfl_d);
    gkyl_array_release(vfs_d);
    gkyl_array_release(fin_d);
    gkyl_array_release(fin_ho);
    gkyl_array_release(qmem_d);
    gkyl_array_release(qmem_ho);
    gkyl_array_release(hamil_d);
    gkyl_array_release(gamma_inv_ho);
    gkyl_array_release(hamil_ho);
    gkyl_vlasov_velocity_map_release(vel_ho);
    gkyl_vlasov_velocity_map_release(vel_d);
    gkyl_vlasov_position_map_release(pos_d);
  }

  // A7b: NaN in a higher B mode (with B[0]=B[1]=0) must propagate rather than
  // being silently masked as B == 0.
  {
    const int cells[4] = {2, 2, 2, 2};
    struct gkyl_rect_grid cgrid, vgrid, pgrid;
    struct gkyl_range crng, crng_ext, vrng, vrng_ext, prng, prng_ext;
    gkyl_rect_grid_init(&cgrid, cdim, plower, pupper, cells);
    gkyl_create_grid_ranges(&cgrid, pghost, &crng_ext, &crng);
    gkyl_rect_grid_init(&vgrid, vdim, plower + 1, pupper + 1, cells + 1);
    gkyl_create_grid_ranges(&vgrid, pghost + 1, &vrng_ext, &vrng);
    gkyl_rect_grid_init(&pgrid, pdim, plower, pupper, cells);
    gkyl_create_grid_ranges(&pgrid, pghost, &prng_ext, &prng);

    struct gkyl_vlasov_position_map_inp pmap_inp[GKYL_MAX_CDIM] = {0};
    struct gkyl_vlasov_velocity_map_inp vmap_inp[GKYL_MAX_CDIM] = {0};
    struct gkyl_vlasov_position_map *pos_d =
      gkyl_vlasov_position_map_new(&cgrid, &crng, &crng_ext, &cbasis, pmap_inp, true);
    struct gkyl_vlasov_velocity_map *vel_d =
      gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_inp, false, true);
    struct gkyl_vlasov_velocity_map *vel_ho =
      gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_inp, false, false);

    struct gkyl_array *hamil_ho = mkarr(false, vbasis.num_basis, vrng.volume);
    struct gkyl_array *gamma_inv_ho = mkarr(false, vbasis.num_basis, vrng.volume);
    gkyl_dg_vlasov_calc_hamil(
      &vgrid, &vbasis, &vrng, GKYL_MODEL_DEFAULT, vel_ho, hamil_ho, gamma_inv_ho, false
    );
    struct gkyl_array *hamil_d = mkarr(true, vbasis.num_basis, vrng.volume);
    gkyl_array_copy(hamil_d, hamil_ho);

    struct gkyl_array *qmem_ho = mkarr(false, 8 * cbasis.num_basis, crng_ext.volume);
    gkyl_array_clear(qmem_ho, 0.0);
    struct gkyl_range_iter citer;
    gkyl_range_iter_init(&citer, &crng);
    while (gkyl_range_iter_next(&citer)) {
      double *qm = (double *)gkyl_array_fetch(qmem_ho, gkyl_range_idx(&crng_ext, citer.idx));
      qm[0] = 0.5;
      qm[17] = make_qnan_bits(); // B_z mode 2 is NaN while B_z[0] == B_z[1] == 0.
    }
    struct gkyl_array *qmem_d = mkarr(true, qmem_ho->ncomp, qmem_ho->size);
    gkyl_array_copy(qmem_d, qmem_ho);

    struct gkyl_array *fin_ho = mkarr(false, pbasis.num_basis, prng_ext.volume);
    gkyl_array_clear(fin_ho, 1.0);
    struct gkyl_array *fin_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
    gkyl_array_copy(fin_d, fin_ho);

    struct gkyl_array *vfs_d = mkarr(true, 60, prng_ext.volume);
    struct gkyl_array *m1_cfl_d = mkarr(true, 1, prng_ext.volume);
    struct gkyl_array *m1_rhs_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
    struct gkyl_array *m2_cfl_d = mkarr(true, 1, prng_ext.volume);
    struct gkyl_array *m2_rhs_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
    gkyl_array_clear(vfs_d, 0.0);
    gkyl_array_clear(m1_cfl_d, 0.0);
    gkyl_array_clear(m1_rhs_d, 0.0);
    gkyl_array_clear(m2_cfl_d, 0.0);
    gkyl_array_clear(m2_rhs_d, 0.0);

    int zf[2 * GKYL_MAX_DIM] = {0, 1, 1, 1, 0, 1, 1, 1};
    struct gkyl_dg_vlasov_colless_1x3v_p2_inp inp = {
      .phase_grid = &pgrid,
      .conf_range = &crng,
      .vel_range = &vrng,
      .hamil_range = &vrng,
      .phase_range = &prng,
      .rhs_range = NULL,
      .vel_flux_range = NULL,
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
    memcpy(inp.zero_flux_flags, zf, sizeof(zf));

    gkyl_dg_vlasov_colless_1x3v_p2_vel_flux_surf_cu(&inp, fin_d, m1_cfl_d, vfs_d);
    gkyl_dg_vlasov_colless_1x3v_p2_hyper_dg_cu(&inp, fin_d, vfs_d, m1_cfl_d, m1_rhs_d);
    gkyl_dg_vlasov_colless_1x3v_p2_fused_advance_cu(&inp, fin_d, m2_cfl_d, m2_rhs_d, NULL);
    TEST_CHECK(cudaGetLastError() == cudaSuccess);
    TEST_CHECK(cudaDeviceSynchronize() == cudaSuccess);

    struct gkyl_array *m1_rhs_ho = mkarr(false, pbasis.num_basis, prng_ext.volume);
    struct gkyl_array *m1_cfl_ho = mkarr(false, 1, prng_ext.volume);
    struct gkyl_array *m2_rhs_ho = mkarr(false, pbasis.num_basis, prng_ext.volume);
    struct gkyl_array *m2_cfl_ho = mkarr(false, 1, prng_ext.volume);
    gkyl_array_copy(m1_rhs_ho, m1_rhs_d);
    gkyl_array_copy(m1_cfl_ho, m1_cfl_d);
    gkyl_array_copy(m2_rhs_ho, m2_rhs_d);
    gkyl_array_copy(m2_cfl_ho, m2_cfl_d);

    int m1_rhs_nan = 0, m1_cfl_nan = 0, m2_rhs_nan = 0, m2_cfl_nan = 0;
    struct gkyl_range_iter piter;
    gkyl_range_iter_init(&piter, &prng);
    while (gkyl_range_iter_next(&piter)) {
      const long lin = gkyl_range_idx(&prng, piter.idx);
      const double *r1 = (const double *)gkyl_array_cfetch(m1_rhs_ho, lin);
      const double *r2 = (const double *)gkyl_array_cfetch(m2_rhs_ho, lin);
      const double c1 = ((const double *)gkyl_array_cfetch(m1_cfl_ho, lin))[0];
      const double c2 = ((const double *)gkyl_array_cfetch(m2_cfl_ho, lin))[0];
      if (is_nan_bits(c1)) {
        ++m1_cfl_nan;
      }
      if (is_nan_bits(c2)) {
        ++m2_cfl_nan;
      }
      for (int m = 0; m < pbasis.num_basis; ++m) {
        if (is_nan_bits(r1[m])) {
          ++m1_rhs_nan;
        }
        if (is_nan_bits(r2[m])) {
          ++m2_rhs_nan;
        }
      }
    }
    TEST_CHECK_(
      m1_rhs_nan > 0 && m1_cfl_nan > 0, "nan_B: M1 masked NaN B (rhs=%d cfl=%d)", m1_rhs_nan,
      m1_cfl_nan
    );
    TEST_CHECK_(
      m2_rhs_nan > 0 && m2_cfl_nan > 0, "nan_B: M2 masked NaN B (rhs=%d cfl=%d)", m2_rhs_nan,
      m2_cfl_nan
    );

    gkyl_array_release(m2_cfl_ho);
    gkyl_array_release(m2_rhs_ho);
    gkyl_array_release(m1_cfl_ho);
    gkyl_array_release(m1_rhs_ho);
    gkyl_array_release(m2_rhs_d);
    gkyl_array_release(m2_cfl_d);
    gkyl_array_release(m1_rhs_d);
    gkyl_array_release(m1_cfl_d);
    gkyl_array_release(vfs_d);
    gkyl_array_release(fin_d);
    gkyl_array_release(fin_ho);
    gkyl_array_release(qmem_d);
    gkyl_array_release(qmem_ho);
    gkyl_array_release(hamil_d);
    gkyl_array_release(gamma_inv_ho);
    gkyl_array_release(hamil_ho);
    gkyl_vlasov_velocity_map_release(vel_ho);
    gkyl_vlasov_velocity_map_release(vel_d);
    gkyl_vlasov_position_map_release(pos_d);
  }
}

// Verify 1-ULP boundary parity of skip_cell_thresh scaling:
// stock dg_vlasov / dg_vlasov_vel_flux_surf scale by pow(sqrt(2.0), pdim), which in
// IEEE-754 binary64 is 1 ULP above 4.0 for pdim == 4. At fin[0] == thresh * 4.0 both
// stock and fast paths must skip the cell; at fin[0] == thresh * pow(sqrt(2.0), 4.0)
// neither path may skip.
static void
test_colless_1x3v_p2_skip_thresh_1ulp_boundary(void)
{
  const int cdim = 1, vdim = 3, pdim = 4;
  struct gkyl_basis cbasis, vbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 2);
  gkyl_cart_modal_serendip(&vbasis, vdim, 2);
  gkyl_cart_modal_serendip(&pbasis, pdim, 2);

  const double skip_thresh = 0.25;
  const double exact_4x = skip_thresh * 4.0;
  const double scaled_thresh = skip_thresh * pow(sqrt(2.0), (double)pdim);
  TEST_CHECK(exact_4x < scaled_thresh);

  const int cells[4] = {2, 2, 2, 2};
  const int pghost[4] = {1, 0, 0, 0};
  const double plower[4] = {-1.0, -3.0, -3.0, -3.0};
  const double pupper[4] = {1.0, 3.0, 3.0, 3.0};

  struct gkyl_rect_grid cgrid, vgrid, pgrid;
  struct gkyl_range crng, crng_ext, vrng, vrng_ext, prng, prng_ext;
  gkyl_rect_grid_init(&cgrid, cdim, plower, pupper, cells);
  gkyl_create_grid_ranges(&cgrid, pghost, &crng_ext, &crng);
  gkyl_rect_grid_init(&vgrid, vdim, plower + 1, pupper + 1, cells + 1);
  gkyl_create_grid_ranges(&vgrid, pghost + 1, &vrng_ext, &vrng);
  gkyl_rect_grid_init(&pgrid, pdim, plower, pupper, cells);
  gkyl_create_grid_ranges(&pgrid, pghost, &prng_ext, &prng);

  struct gkyl_vlasov_position_map_inp pmap_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_velocity_map_inp vmap_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_position_map *pos_d =
    gkyl_vlasov_position_map_new(&cgrid, &crng, &crng_ext, &cbasis, pmap_inp, true);
  struct gkyl_vlasov_velocity_map *vel_d =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_inp, false, true);
  struct gkyl_vlasov_velocity_map *vel_ho =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_inp, false, false);

  struct gkyl_array *hamil_ho = mkarr(false, vbasis.num_basis, vrng.volume);
  struct gkyl_array *gamma_inv_ho = mkarr(false, vbasis.num_basis, vrng.volume);
  gkyl_dg_vlasov_calc_hamil(
    &vgrid, &vbasis, &vrng, GKYL_MODEL_DEFAULT, vel_ho, hamil_ho, gamma_inv_ho, false
  );
  struct gkyl_array *hamil_d = mkarr(true, vbasis.num_basis, vrng.volume);
  gkyl_array_copy(hamil_d, hamil_ho);

  struct gkyl_array *qmem_ho = mkarr(false, 8 * cbasis.num_basis, crng_ext.volume);
  gkyl_array_clear(qmem_ho, 0.0);
  struct gkyl_range_iter citer;
  gkyl_range_iter_init(&citer, &crng);
  while (gkyl_range_iter_next(&citer)) {
    double *qm = (double *)gkyl_array_fetch(qmem_ho, gkyl_range_idx(&crng_ext, citer.idx));
    qm[0] = 0.7;
    qm[3] = -0.4;
    qm[6] = 0.5;
    qm[9] = 0.3;
    qm[12] = -0.6;
    qm[15] = 0.8;
  }
  struct gkyl_array *qmem_d = mkarr(true, qmem_ho->ncomp, qmem_ho->size);
  gkyl_array_copy(qmem_d, qmem_ho);

  struct gkyl_array *pt_conf_ho = mkarr(false, 1, crng_ext.volume);
  gkyl_array_clear(pt_conf_ho, 1.0);
  struct gkyl_array *pt_conf_d = mkarr(true, 1, crng_ext.volume);
  gkyl_array_copy(pt_conf_d, pt_conf_ho);
  struct gkyl_array *pot_tot_d = mkarr(true, 4 * cbasis.num_basis, crng_ext.volume);
  gkyl_array_clear(pot_tot_d, 0.0);
  struct gkyl_array *rad_d = mkarr(true, vdim * vbasis.num_basis, vrng.volume);
  gkyl_array_clear(rad_d, 0.0);

  struct gkyl_dg_vlasov_vel_flux_surf_inp vfs_inp = {
    .phase_grid = &pgrid,
    .conf_basis = &cbasis,
    .phase_basis = &pbasis,
    .vel_map = vel_d,
    .pos_map = pos_d,
    .hamil_range = &vrng,
    .skip_cell_thresh = skip_thresh,
    .model_id = GKYL_MODEL_DEFAULT,
    .hamil_id = GKYL_HAMIL_VEL_SPARSE,
    .has_E = true,
    .has_phi = false,
    .has_B = true,
    .has_rad = false,
    .use_lo = false,
    .use_gpu = true,
  };
  struct gkyl_dg_vlasov_vel_flux_surf *calc_vfs_ref = gkyl_dg_vlasov_vel_flux_surf_inew(&vfs_inp);

  struct gkyl_array *ref_vfs_d = mkarr(true, 60, prng_ext.volume);
  struct gkyl_array *ref_cfl_d = mkarr(true, 1, prng_ext.volume);
  struct gkyl_array *ref_rhs_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *m1_vfs_d = mkarr(true, 60, prng_ext.volume);
  struct gkyl_array *m1_cfl_d = mkarr(true, 1, prng_ext.volume);
  struct gkyl_array *m1_rhs_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *m2_cfl_d = mkarr(true, 1, prng_ext.volume);
  struct gkyl_array *m2_rhs_d = mkarr(true, pbasis.num_basis, prng_ext.volume);

  struct gkyl_dg_vlasov_inp eqn_inp = {
    .conf_basis = &cbasis,
    .phase_basis = &pbasis,
    .conf_range = &crng,
    .hamil_range = &vrng,
    .phase_range = &prng,
    .vel_map = vel_d,
    .pos_map = pos_d,
    .skip_cell_thresh = skip_thresh,
    .model_id = GKYL_MODEL_DEFAULT,
    .hamil_id = GKYL_HAMIL_VEL_SPARSE,
    .has_E = true,
    .has_phi = false,
    .has_B = true,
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
  int up_dirs[GKYL_MAX_DIM] = {0, 1, 2, 3};
  int zf[2 * GKYL_MAX_DIM] = {1, 1, 1, 1, 1, 1, 1, 1};
  gkyl_hyper_dg *slvr_ref = gkyl_hyper_dg_new(&pgrid, &pbasis, eqn_ref, pdim, up_dirs, zf, 1, true);

  struct gkyl_array *fin_ho = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *fin_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *ref_rhs_ho = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *ref_cfl_ho = mkarr(false, 1, prng_ext.volume);
  struct gkyl_array *m1_rhs_ho = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *m1_cfl_ho = mkarr(false, 1, prng_ext.volume);
  struct gkyl_array *m2_rhs_ho = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *m2_cfl_ho = mkarr(false, 1, prng_ext.volume);

  struct gkyl_dg_vlasov_colless_1x3v_p2_inp fast_inp = {
    .phase_grid = &pgrid,
    .conf_range = &crng,
    .vel_range = &vrng,
    .hamil_range = &vrng,
    .phase_range = &prng,
    .rhs_range = NULL,
    .vel_flux_range = NULL,
    .hamil = hamil_d,
    .qmem = qmem_d,
    .jacob_pos = pos_d->jacob_pos,
    .jacob_vel = vel_d->jacob_vel,
    .jacob_vel_surf = vel_d->jacob_vel_surf,
    .skip_cell_thresh = skip_thresh,
    .has_E = true,
    .has_B = true,
    .overwrite_rhs = false,
    .overwrite_cflrate = false,
  };
  memcpy(fast_inp.zero_flux_flags, zf, sizeof(zf));

  const double f0_cases[2] = {exact_4x, scaled_thresh};
  for (int tc = 0; tc < 2; ++tc) {
    const bool expect_skip = (tc == 0);
    struct gkyl_range_iter piter;
    gkyl_range_iter_init(&piter, &prng_ext);
    while (gkyl_range_iter_next(&piter)) {
      double *fc = (double *)gkyl_array_fetch(fin_ho, gkyl_range_idx(&prng_ext, piter.idx));
      fc[0] = f0_cases[tc];
      for (int m = 1; m < pbasis.num_basis; ++m) {
        fc[m] = 0.03 * (double)((m % 7) - 3) + 0.01 * (double)piter.idx[0];
      }
    }
    gkyl_array_copy(fin_d, fin_ho);

    gkyl_array_clear(ref_vfs_d, 0.0);
    gkyl_array_clear(ref_cfl_d, 0.0);
    gkyl_array_clear(ref_rhs_d, 0.0);
    gkyl_array_clear(m1_vfs_d, 0.0);
    gkyl_array_clear(m1_cfl_d, 0.0);
    gkyl_array_clear(m1_rhs_d, 0.0);
    gkyl_array_clear(m2_cfl_d, 0.0);
    gkyl_array_clear(m2_rhs_d, 0.0);

    gkyl_dg_vlasov_vel_flux_surf_advance(
      calc_vfs_ref, &crng, &prng, pt_conf_d, hamil_d, qmem_d, pot_tot_d, rad_d, fin_d, ref_cfl_d,
      ref_vfs_d
    );
    gkyl_hyper_dg_advance(slvr_ref, &prng, fin_d, ref_cfl_d, ref_rhs_d);
    gkyl_dg_vlasov_colless_1x3v_p2_vel_flux_surf_cu(&fast_inp, fin_d, m1_cfl_d, m1_vfs_d);
    gkyl_dg_vlasov_colless_1x3v_p2_hyper_dg_cu(&fast_inp, fin_d, m1_vfs_d, m1_cfl_d, m1_rhs_d);
    gkyl_dg_vlasov_colless_1x3v_p2_fused_advance_cu(&fast_inp, fin_d, m2_cfl_d, m2_rhs_d, NULL);
    TEST_CHECK(cudaGetLastError() == cudaSuccess);
    TEST_CHECK(cudaDeviceSynchronize() == cudaSuccess);

    gkyl_array_copy(ref_rhs_ho, ref_rhs_d);
    gkyl_array_copy(ref_cfl_ho, ref_cfl_d);
    gkyl_array_copy(m1_rhs_ho, m1_rhs_d);
    gkyl_array_copy(m1_cfl_ho, m1_cfl_d);
    gkyl_array_copy(m2_rhs_ho, m2_rhs_d);
    gkyl_array_copy(m2_cfl_ho, m2_cfl_d);

    if (expect_skip) {
      gkyl_range_iter_init(&piter, &prng);
      while (gkyl_range_iter_next(&piter)) {
        const long lin = gkyl_range_idx(&prng, piter.idx);
        const double cr = ((const double *)gkyl_array_cfetch(ref_cfl_ho, lin))[0];
        const double c1 = ((const double *)gkyl_array_cfetch(m1_cfl_ho, lin))[0];
        const double c2 = ((const double *)gkyl_array_cfetch(m2_cfl_ho, lin))[0];
        TEST_CHECK_(
          cr == 0.0 && c1 == 0.0 && c2 == 0.0,
          "skip_1ulp exact_4x: expected zero cfl (ref=%.3e m1=%.3e m2=%.3e)", cr, c1, c2
        );
        const double *rr = (const double *)gkyl_array_cfetch(ref_rhs_ho, lin);
        const double *r1 = (const double *)gkyl_array_cfetch(m1_rhs_ho, lin);
        const double *r2 = (const double *)gkyl_array_cfetch(m2_rhs_ho, lin);
        for (int m = 0; m < pbasis.num_basis; ++m) {
          TEST_CHECK_(
            rr[m] == 0.0 && r1[m] == 0.0 && r2[m] == 0.0,
            "skip_1ulp exact_4x: expected zero rhs[%d] (ref=%.3e m1=%.3e m2=%.3e)", m, rr[m], r1[m],
            r2[m]
          );
        }
      }
    } else {
      int nonzero_cfl_cells = 0;
      gkyl_range_iter_init(&piter, &prng);
      while (gkyl_range_iter_next(&piter)) {
        const long lin = gkyl_range_idx(&prng, piter.idx);
        const double cr = ((const double *)gkyl_array_cfetch(ref_cfl_ho, lin))[0];
        const double c1 = ((const double *)gkyl_array_cfetch(m1_cfl_ho, lin))[0];
        const double c2 = ((const double *)gkyl_array_cfetch(m2_cfl_ho, lin))[0];
        if (cr > 0.0) {
          TEST_CHECK_(
            c1 > 0.0 && c2 > 0.0,
            "skip_1ulp scaled_thresh: expected nonzero cfl (ref=%.3e m1=%.3e m2=%.3e)", cr, c1, c2
          );
          ++nonzero_cfl_cells;
        }
        const double *rr = (const double *)gkyl_array_cfetch(ref_rhs_ho, lin);
        const double *r1 = (const double *)gkyl_array_cfetch(m1_rhs_ho, lin);
        const double *r2 = (const double *)gkyl_array_cfetch(m2_rhs_ho, lin);
        double max_r = 0.0, max_1 = 0.0, max_2 = 0.0;
        for (int m = 0; m < pbasis.num_basis; ++m) {
          max_r = fmax(max_r, fabs(rr[m]));
          max_1 = fmax(max_1, fabs(r1[m]));
          max_2 = fmax(max_2, fabs(r2[m]));
        }
        TEST_CHECK_(
          max_r > 0.0 && max_1 > 0.0 && max_2 > 0.0,
          "skip_1ulp scaled_thresh: expected active cell rhs > 0 (ref=%.3e m1=%.3e m2=%.3e)", max_r,
          max_1, max_2
        );
      }
      TEST_CHECK_(nonzero_cfl_cells > 0, "skip_1ulp scaled_thresh: expected nonzero cfl cells");
      compare_arrays_range("skip_1ulp:m1_rhs", &prng, ref_rhs_ho, &prng, m1_rhs_ho, 48, 1e-12);
      compare_arrays_range("skip_1ulp:m1_cfl", &prng, ref_cfl_ho, &prng, m1_cfl_ho, 1, 1e-13);
      compare_arrays_range("skip_1ulp:m2_rhs", &prng, ref_rhs_ho, &prng, m2_rhs_ho, 48, 1e-12);
      compare_arrays_range("skip_1ulp:m2_cfl", &prng, ref_cfl_ho, &prng, m2_cfl_ho, 1, 1e-13);
    }
  }

  gkyl_array_release(m2_cfl_ho);
  gkyl_array_release(m2_rhs_ho);
  gkyl_array_release(m1_cfl_ho);
  gkyl_array_release(m1_rhs_ho);
  gkyl_array_release(ref_cfl_ho);
  gkyl_array_release(ref_rhs_ho);
  gkyl_array_release(fin_d);
  gkyl_array_release(fin_ho);
  gkyl_hyper_dg_release(slvr_ref);
  gkyl_dg_eqn_release(eqn_ref);
  gkyl_dg_vlasov_vel_flux_surf_release(calc_vfs_ref);
  gkyl_array_release(m2_rhs_d);
  gkyl_array_release(m2_cfl_d);
  gkyl_array_release(m1_rhs_d);
  gkyl_array_release(m1_cfl_d);
  gkyl_array_release(m1_vfs_d);
  gkyl_array_release(ref_rhs_d);
  gkyl_array_release(ref_cfl_d);
  gkyl_array_release(ref_vfs_d);
  gkyl_array_release(rad_d);
  gkyl_array_release(pot_tot_d);
  gkyl_array_release(pt_conf_d);
  gkyl_array_release(pt_conf_ho);
  gkyl_array_release(qmem_d);
  gkyl_array_release(qmem_ho);
  gkyl_array_release(hamil_d);
  gkyl_array_release(gamma_inv_ho);
  gkyl_array_release(hamil_ho);
  gkyl_vlasov_velocity_map_release(vel_ho);
  gkyl_vlasov_velocity_map_release(vel_d);
  gkyl_vlasov_position_map_release(pos_d);
}

static double
colless1_from_u64(uint64_t bits)
{
  double v = 0.0;
  memcpy(&v, &bits, sizeof(v));
  return v;
}

static uint64_t
colless1_to_u64(double v)
{
  uint64_t bits = 0;
  memcpy(&bits, &v, sizeof(bits));
  return bits;
}

static bool
colless1_is_ieee_nonfinite(double v)
{
  return (colless1_to_u64(v) & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL;
}

static void
run_1x3v_extreme_case(
  const char *label, const int cells[4], const double dx_in[4], double jvs_vx, double jvs_vz,
  double q_ex0, double q_bz0, double h2_val, double h8_val, double f0_val, bool check_zero_cfl_only,
  bool allow_stock_bvol_nan, bool stock_bvol_underflows, double expected_cfl_vx,
  double expected_cfl_vz
)
{
  const int cdim = 1, vdim = 3, pdim = 4;
  struct gkyl_basis cbasis, vbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 2);
  gkyl_cart_modal_serendip(&vbasis, vdim, 2);
  gkyl_cart_modal_serendip(&pbasis, pdim, 2);

  const int pghost[4] = {1, 0, 0, 0};
  double plower[4] = {0.0, 0.0, 0.0, 0.0};
  double pupper[4];
  for (int d = 0; d < 4; ++d) {
    pupper[d] = (double)cells[d] * dx_in[d];
  }

  struct gkyl_rect_grid cgrid, vgrid, pgrid;
  struct gkyl_range crng, crng_ext, vrng, vrng_ext, prng, prng_ext;
  gkyl_rect_grid_init(&cgrid, cdim, plower, pupper, cells);
  gkyl_create_grid_ranges(&cgrid, pghost, &crng_ext, &crng);
  gkyl_rect_grid_init(&vgrid, vdim, plower + 1, pupper + 1, cells + 1);
  gkyl_create_grid_ranges(&vgrid, pghost + 1, &vrng_ext, &vrng);
  gkyl_rect_grid_init(&pgrid, pdim, plower, pupper, cells);
  gkyl_create_grid_ranges(&pgrid, pghost, &prng_ext, &prng);

  struct gkyl_vlasov_position_map_inp pmap_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_velocity_map_inp vmap_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_position_map *pos_d =
    gkyl_vlasov_position_map_new(&cgrid, &crng, &crng_ext, &cbasis, pmap_inp, true);
  struct gkyl_vlasov_velocity_map *vel_d =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_inp, false, true);

  // Override jacob_vel_surf (vx slot 0 and vz slot 8) on device to test extreme jmin without
  // relying on non-identity velocity maps; copy exact IEEE-754 bits via host staging buffer.
  struct gkyl_array *jvs_ho =
    mkarr(false, vel_d->jacob_vel_surf->ncomp, vel_d->jacob_vel_surf->size);
  gkyl_array_copy(jvs_ho, vel_d->jacob_vel_surf);
  struct gkyl_range_iter viter;
  gkyl_range_iter_init(&viter, &vrng);
  while (gkyl_range_iter_next(&viter)) {
    double *jv = (double *)gkyl_array_fetch(jvs_ho, gkyl_range_idx(&vrng, viter.idx));
    jv[0] = jvs_vx;
    jv[8] = jvs_vz;
  }
  gkyl_array_copy(vel_d->jacob_vel_surf, jvs_ho);

  struct gkyl_array *hamil_ho = mkarr(false, vbasis.num_basis, vrng.volume);
  gkyl_array_clear(hamil_ho, 0.0);
  gkyl_range_iter_init(&viter, &vrng);
  while (gkyl_range_iter_next(&viter)) {
    double *h = (double *)gkyl_array_fetch(hamil_ho, gkyl_range_idx(&vrng, viter.idx));
    h[2] = h2_val;
    h[8] = h8_val;
  }
  struct gkyl_array *hamil_d = mkarr(true, vbasis.num_basis, vrng.volume);
  gkyl_array_copy(hamil_d, hamil_ho);

  struct gkyl_array *qmem_ho = mkarr(false, 8 * cbasis.num_basis, crng_ext.volume);
  gkyl_array_clear(qmem_ho, 0.0);
  {
    int idx1[1] = {1};
    double *qm = (double *)gkyl_array_fetch(qmem_ho, gkyl_range_idx(&crng_ext, idx1));
    qm[0] = q_ex0;
    qm[15] = q_bz0;
  }
  struct gkyl_array *qmem_d = mkarr(true, qmem_ho->ncomp, qmem_ho->size);
  gkyl_array_copy(qmem_d, qmem_ho);

  struct gkyl_array *fin_ho = mkarr(false, pbasis.num_basis, prng_ext.volume);
  gkyl_array_clear(fin_ho, 0.0);
  struct gkyl_range_iter piter;
  gkyl_range_iter_init(&piter, &prng);
  while (gkyl_range_iter_next(&piter)) {
    double *fc = (double *)gkyl_array_fetch(fin_ho, gkyl_range_idx(&prng_ext, piter.idx));
    fc[0] = f0_val;
  }
  struct gkyl_array *fin_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  gkyl_array_copy(fin_d, fin_ho);

  struct gkyl_array *pt_conf_d = mkarr(true, 1, crng_ext.volume);
  gkyl_array_clear(pt_conf_d, 1.0);
  struct gkyl_array *pot_tot_d = mkarr(true, 4 * cbasis.num_basis, crng_ext.volume);
  gkyl_array_clear(pot_tot_d, 0.0);
  struct gkyl_array *rad_d = mkarr(true, vdim * vbasis.num_basis, vrng.volume);
  gkyl_array_clear(rad_d, 0.0);

  const bool has_E = (q_ex0 != 0.0);
  const bool has_B = (q_bz0 != 0.0);
  int up_dirs[GKYL_MAX_DIM] = {0, 1, 2, 3};
  int zf[2 * GKYL_MAX_DIM] = {1, 1, 1, 1, 1, 1, 1, 1};

  struct gkyl_dg_vlasov_vel_flux_surf_inp vfs_inp = {
    .phase_grid = &pgrid,
    .conf_basis = &cbasis,
    .phase_basis = &pbasis,
    .vel_map = vel_d,
    .pos_map = pos_d,
    .hamil_range = &vrng,
    .skip_cell_thresh = 0.0,
    .model_id = GKYL_MODEL_DEFAULT,
    .hamil_id = GKYL_HAMIL_VEL_SPARSE,
    .has_E = has_E,
    .has_phi = false,
    .has_B = has_B,
    .has_rad = false,
    .use_lo = false,
    .use_gpu = true,
  };
  struct gkyl_dg_vlasov_vel_flux_surf *calc_vfs_ref = gkyl_dg_vlasov_vel_flux_surf_inew(&vfs_inp);

  struct gkyl_array *ref_vfs_d = mkarr(true, 60, prng_ext.volume);
  struct gkyl_array *ref_cfl_d = mkarr(true, 1, prng_ext.volume);
  struct gkyl_array *ref_rhs_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *m1_vfs_d = mkarr(true, 60, prng_ext.volume);
  struct gkyl_array *m1_cfl_d = mkarr(true, 1, prng_ext.volume);
  struct gkyl_array *m1_rhs_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *m2_cfl_d = mkarr(true, 1, prng_ext.volume);
  struct gkyl_array *m2_rhs_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  gkyl_array_clear(ref_vfs_d, 0.0);
  gkyl_array_clear(ref_cfl_d, 0.0);
  gkyl_array_clear(ref_rhs_d, 0.0);
  gkyl_array_clear(m1_vfs_d, 0.0);
  gkyl_array_clear(m1_cfl_d, 0.0);
  gkyl_array_clear(m1_rhs_d, 0.0);
  gkyl_array_clear(m2_cfl_d, 0.0);
  gkyl_array_clear(m2_rhs_d, 0.0);

  struct gkyl_dg_vlasov_inp eqn_inp = {
    .conf_basis = &cbasis,
    .phase_basis = &pbasis,
    .conf_range = &crng,
    .hamil_range = &vrng,
    .phase_range = &prng,
    .vel_map = vel_d,
    .pos_map = pos_d,
    .skip_cell_thresh = 0.0,
    .model_id = GKYL_MODEL_DEFAULT,
    .hamil_id = GKYL_HAMIL_VEL_SPARSE,
    .has_E = has_E,
    .has_phi = false,
    .has_B = has_B,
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
  gkyl_hyper_dg *slvr_ref = gkyl_hyper_dg_new(&pgrid, &pbasis, eqn_ref, pdim, up_dirs, zf, 1, true);

  struct gkyl_dg_vlasov_colless_1x3v_p2_inp fast_inp = {
    .phase_grid = &pgrid,
    .conf_range = &crng,
    .vel_range = &vrng,
    .hamil_range = &vrng,
    .phase_range = &prng,
    .rhs_range = NULL,
    .vel_flux_range = NULL,
    .hamil = hamil_d,
    .qmem = qmem_d,
    .jacob_pos = pos_d->jacob_pos,
    .jacob_vel = vel_d->jacob_vel,
    .jacob_vel_surf = vel_d->jacob_vel_surf,
    .skip_cell_thresh = 0.0,
    .has_E = has_E,
    .has_B = has_B,
    .overwrite_rhs = true,
    .overwrite_cflrate = true,
  };
  memcpy(fast_inp.zero_flux_flags, zf, sizeof(zf));

  gkyl_dg_vlasov_vel_flux_surf_advance(
    calc_vfs_ref, &crng, &prng, pt_conf_d, hamil_d, qmem_d, pot_tot_d, rad_d, fin_d, ref_cfl_d,
    ref_vfs_d
  );
  gkyl_hyper_dg_advance(slvr_ref, &prng, fin_d, ref_cfl_d, ref_rhs_d);
  gkyl_dg_vlasov_colless_1x3v_p2_vel_flux_surf_cu(&fast_inp, fin_d, m1_cfl_d, m1_vfs_d);
  gkyl_dg_vlasov_colless_1x3v_p2_hyper_dg_cu(&fast_inp, fin_d, m1_vfs_d, m1_cfl_d, m1_rhs_d);
  gkyl_dg_vlasov_colless_1x3v_p2_fused_advance_cu(&fast_inp, fin_d, m2_cfl_d, m2_rhs_d, NULL);
  TEST_CHECK(cudaGetLastError() == cudaSuccess);
  TEST_CHECK(cudaDeviceSynchronize() == cudaSuccess);

  struct gkyl_array *ref_vfs_ho = mkarr(false, 60, prng_ext.volume);
  struct gkyl_array *ref_rhs_ho = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *ref_cfl_ho = mkarr(false, 1, prng_ext.volume);
  struct gkyl_array *m1_vfs_ho = mkarr(false, 60, prng_ext.volume);
  struct gkyl_array *m1_rhs_ho = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *m1_cfl_ho = mkarr(false, 1, prng_ext.volume);
  struct gkyl_array *m2_rhs_ho = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *m2_cfl_ho = mkarr(false, 1, prng_ext.volume);
  gkyl_array_copy(ref_vfs_ho, ref_vfs_d);
  gkyl_array_copy(ref_rhs_ho, ref_rhs_d);
  gkyl_array_copy(ref_cfl_ho, ref_cfl_d);
  gkyl_array_copy(m1_vfs_ho, m1_vfs_d);
  gkyl_array_copy(m1_rhs_ho, m1_rhs_d);
  gkyl_array_copy(m1_cfl_ho, m1_cfl_d);
  gkyl_array_copy(m2_rhs_ho, m2_rhs_d);
  gkyl_array_copy(m2_cfl_ho, m2_cfl_d);

  double finite_ref_max = 0.0;
  gkyl_range_iter_init(&piter, &prng);
  while (gkyl_range_iter_next(&piter)) {
    const long lin = gkyl_range_idx(&prng_ext, piter.idx);
    const double cr = ((const double *)gkyl_array_cfetch(ref_cfl_ho, lin))[0];
    const double c1 = ((const double *)gkyl_array_cfetch(m1_cfl_ho, lin))[0];
    const double c2 = ((const double *)gkyl_array_cfetch(m2_cfl_ho, lin))[0];
    TEST_CHECK_(
      !colless1_is_ieee_nonfinite(cr) && !colless1_is_ieee_nonfinite(c1) &&
        !colless1_is_ieee_nonfinite(c2),
      "%s: nonfinite cfl (ref=%.3e m1=%.3e m2=%.3e)", label, cr, c1, c2
    );
    if (check_zero_cfl_only) {
      TEST_CHECK_(
        colless1_to_u64(cr) == 0ULL && colless1_to_u64(c1) == 0ULL && colless1_to_u64(c2) == 0ULL,
        "%s: expected exact +0.0 cfl on zero-alpha subnormal jmin (ref=%#llx m1=%#llx m2=%#llx)",
        label, (unsigned long long)colless1_to_u64(cr), (unsigned long long)colless1_to_u64(c1),
        (unsigned long long)colless1_to_u64(c2)
      );
    } else {
      double exp_c = 0.0;
      if (piter.idx[1] == 2) {
        exp_c += expected_cfl_vx;
      }
      if (piter.idx[3] == 2) {
        exp_c += expected_cfl_vz;
      }
      if (exp_c > 0.0) {
        TEST_CHECK_(
          cr > 0.0 && c1 > 0.0 && c2 > 0.0,
          "%s: expected positive cfl (exp=%.17g ref=%.17g m1=%.17g m2=%.17g)", label, exp_c, cr, c1,
          c2
        );
        TEST_CHECK_(
          fabs(c1 - cr) <= 1e-13 * cr && fabs(c2 - cr) <= 1e-13 * cr &&
            fabs(c2 - exp_c) <= 1e-13 * exp_c,
          "%s: cfl mismatch (exp=%.17g ref=%.17g m1=%.17g m2=%.17g)", label, exp_c, cr, c1, c2
        );
      }
    }
    const double *rr = (const double *)gkyl_array_cfetch(ref_rhs_ho, lin);
    const double *r1 = (const double *)gkyl_array_cfetch(m1_rhs_ho, lin);
    const double *r2 = (const double *)gkyl_array_cfetch(m2_rhs_ho, lin);
    for (int m = 0; m < pbasis.num_basis; ++m) {
      TEST_CHECK_(
        !colless1_is_ieee_nonfinite(r1[m]) && !colless1_is_ieee_nonfinite(r2[m]),
        "%s: nonfinite candidate rhs[%d] (ref=%.3e m1=%.3e m2=%.3e)", label, m, rr[m], r1[m], r2[m]
      );
      if (!allow_stock_bvol_nan) {
        TEST_CHECK_(
          !colless1_is_ieee_nonfinite(rr[m]),
          "%s: nonfinite stock rhs[%d] (ref=%.3e m1=%.3e m2=%.3e)", label, m, rr[m], r1[m], r2[m]
        );
      } else if (!colless1_is_ieee_nonfinite(rr[m])) {
        finite_ref_max = fmax(finite_ref_max, fabs(rr[m]));
      }
    }
  }

  if (!check_zero_cfl_only) {
    char lbl[128];
    snprintf(lbl, sizeof(lbl), "%s:m1_vfs", label);
    compare_arrays_range(lbl, &prng, ref_vfs_ho, &prng, m1_vfs_ho, 60, 1e-12);
    snprintf(lbl, sizeof(lbl), "%s:m1_vs_m2_rhs", label);
    compare_arrays_range(lbl, &prng, m1_rhs_ho, &prng, m2_rhs_ho, pbasis.num_basis, 1e-12);
    if (!allow_stock_bvol_nan) {
      snprintf(lbl, sizeof(lbl), "%s:m1_rhs", label);
      compare_arrays_range(lbl, &prng, ref_rhs_ho, &prng, m1_rhs_ho, pbasis.num_basis, 1e-12);
      snprintf(lbl, sizeof(lbl), "%s:m2_rhs", label);
      compare_arrays_range(lbl, &prng, ref_rhs_ho, &prng, m2_rhs_ho, pbasis.num_basis, 1e-12);
    } else {
      // At h[8] = 8e307, stock B_vol's 3.75 * h[8] * 0.0 overflows to NaN on 16 modes while
      // candidate M1/M2 remain 100% finite; verify exact parity on all 32 finite stock modes.
      TEST_CHECK(finite_ref_max > 0.0);
      gkyl_range_iter_init(&piter, &prng);
      while (gkyl_range_iter_next(&piter)) {
        const long lin = gkyl_range_idx(&prng_ext, piter.idx);
        const double *rr = (const double *)gkyl_array_cfetch(ref_rhs_ho, lin);
        const double *r1 = (const double *)gkyl_array_cfetch(m1_rhs_ho, lin);
        const double *r2 = (const double *)gkyl_array_cfetch(m2_rhs_ho, lin);
        for (int m = 0; m < pbasis.num_basis; ++m) {
          if (!colless1_is_ieee_nonfinite(rr[m])) {
            // When dv10*dv11*Bz[0] = 2^-1098 underflows to 0 in stock B_vol (bz_lo), stock
            // drops mode 7's +3.950946e-23 B_vol contribution leaving only surface -1.975473e-23,
            // while exponent-separated M1/M2 compute exact B_vol + surf = +1.975473e-23 (-rr[7]).
            const double exp_m = (stock_bvol_underflows && m == 7) ? -rr[m] : rr[m];
            TEST_CHECK_(
              fabs(r1[m] - exp_m) <= 1e-12 * finite_ref_max &&
                fabs(r2[m] - exp_m) <= 1e-12 * finite_ref_max,
              "%s: finite stock rhs[%d] mismatch (exp=%.6e ref=%.6e m1=%.6e m2=%.6e scale=%.6e)",
              label, m, exp_m, rr[m], r1[m], r2[m], finite_ref_max
            );
          }
        }
      }
    }
  }

  gkyl_array_release(m2_cfl_ho);
  gkyl_array_release(m2_rhs_ho);
  gkyl_array_release(m1_cfl_ho);
  gkyl_array_release(m1_rhs_ho);
  gkyl_array_release(m1_vfs_ho);
  gkyl_array_release(ref_cfl_ho);
  gkyl_array_release(ref_rhs_ho);
  gkyl_array_release(ref_vfs_ho);
  gkyl_hyper_dg_release(slvr_ref);
  gkyl_dg_eqn_release(eqn_ref);
  gkyl_dg_vlasov_vel_flux_surf_release(calc_vfs_ref);
  gkyl_array_release(m2_rhs_d);
  gkyl_array_release(m2_cfl_d);
  gkyl_array_release(m1_rhs_d);
  gkyl_array_release(m1_cfl_d);
  gkyl_array_release(m1_vfs_d);
  gkyl_array_release(ref_rhs_d);
  gkyl_array_release(ref_cfl_d);
  gkyl_array_release(ref_vfs_d);
  gkyl_array_release(rad_d);
  gkyl_array_release(pot_tot_d);
  gkyl_array_release(pt_conf_d);
  gkyl_array_release(fin_d);
  gkyl_array_release(fin_ho);
  gkyl_array_release(qmem_d);
  gkyl_array_release(qmem_ho);
  gkyl_array_release(hamil_d);
  gkyl_array_release(hamil_ho);
  gkyl_array_release(jvs_ho);
  gkyl_vlasov_velocity_map_release(vel_d);
  gkyl_vlasov_position_map_release(pos_d);
}

static void
test_colless_1x3v_p2_extreme_face_arithmetic(void)
{
  // 1. Finding 3A witness: dx_vx = 2^501, j_min = 2^600, |alpha| = 2^960 -> cfl = 2.5 * 2^-140
  //    (exact match to stock 2.5 * dv10 * alpha_max / j_min; no premature dv1/j_min underflow).
  {
    const int cells[4] = {1, 2, 1, 1};
    const double dx[4] = {1.0, ldexp(1.0, 501), 1.0, 1.0};
    // 1D serendipity mode-0 basis is 1/sqrt(2), so q[0] = sqrt(2) * 2^960 -> E_nodal = 2^960.
    run_1x3v_extreme_case(
      "extreme_3a_cfl_vx", cells, dx, ldexp(1.0, 600), 1.0, sqrt(2.0) * ldexp(1.0, 960), 0.0, 0.0,
      0.0, 0.0, false, false, false, 2.5 * ldexp(1.0, -140), 0.0
    );
  }

  // 2a. Subnormal j_min = 2^-1025 with alpha_max == 0 on BOTH vx (jxy_tbl) and vz (slice_j):
  //     precomputing 1.0/j_min would overflow to +Inf and poison 0.0*(+Inf) = NaN; storing j_min
  //     directly and dividing matches stock exact +0.0.
  {
    const int cells[4] = {1, 2, 1, 2};
    const double dx[4] = {1.0, 1.0, 1.0, 1.0};
    const double j_sub = colless1_from_u64(0x0002000000000000ULL); // exact 2^-1025 subnormal.
    run_1x3v_extreme_case(
      "extreme_subnormal_jmin_zero_alpha", cells, dx, j_sub, j_sub, 0.0, 0.0, 0.0, 0.0, 0.0, true,
      false, false, 0.0, 0.0
    );
  }

  // 2b. Huge j_min = 1.5e308 (1/j_min would be subnormal) with alpha = 1e200 on vx:
  {
    const int cells[4] = {1, 2, 1, 1};
    const double dx[4] = {1.0, 1.0, 1.0, 1.0};
    const double j_huge = 1.5e308;
    const double a_val = 1.0e200;
    run_1x3v_extreme_case(
      "extreme_huge_jmin_vx", cells, dx, j_huge, 1.0, sqrt(2.0) * a_val, 0.0, 0.0, 0.0, 0.0, false,
      false, false, (2.5 * 2.0 * a_val) / j_huge, 0.0
    );
  }

  // 3. Finding 3B witnesses: dx_vy = 2^1001, h[8] = 8e307 (exact face_witness.py value, where
  //    old add_conf_nodal_eb_vol_fast overflowed COLLESS1_DH_QUAD * 8e307 = +Inf -> NaN on all
  //    modes, while fixed M1/M2 are 100% finite and match stock vel_flux_surf + all 32 finite
  //    stock B_vol modes, and even avoid stock's dv10*dv11*Bz underflow on bz_lo) AND
  //    h[8] = 4.5e307 (where stock B_vol is also 100% finite across all 48 modes).
  {
    const int cells[4] = {1, 2, 1, 1};
    const double dx[4] = {1.0, 1.0, ldexp(1.0, 1001), 1.0};
    const double d1_gl4_0 = 2.04236409038525180; // 3*sqrt(5/8)*x_max.
    const double c0 = 0.707106781186547573; // 1/sqrt(2).
    const double h8 = 8.0e307;
    const double q_bz_lo = ldexp(1.0, -99);
    const double q_bz_hi = ldexp(1.0, 50);
    const double exp_cfl_lo = 5.0 * (c0 * q_bz_lo) * (d1_gl4_0 * (ldexp(1.0, -1000) * h8));
    const double exp_cfl_hi = 5.0 * (c0 * q_bz_hi) * (d1_gl4_0 * (ldexp(1.0, -1000) * h8));
    run_1x3v_extreme_case(
      "extreme_3b_h8_8e307_bz_lo", cells, dx, 1.0, 1.0, 0.0, q_bz_lo, 0.0, h8, 1.0, false, true,
      true, exp_cfl_lo, 0.0
    );
    run_1x3v_extreme_case(
      "extreme_3b_h8_8e307_bz_hi", cells, dx, 1.0, 1.0, 0.0, q_bz_hi, 0.0, h8, 1.0, false, true,
      false, exp_cfl_hi, 0.0
    );
    const double h8_fin = 4.5e307;
    const double exp_cfl_fin = 5.0 * (c0 * q_bz_hi) * (d1_gl4_0 * (ldexp(1.0, -1000) * h8_fin));
    run_1x3v_extreme_case(
      "extreme_3b_h8_4p5e307_bz_hi", cells, dx, 1.0, 1.0, 0.0, q_bz_hi, 0.0, h8_fin, 1.0, false,
      false, false, exp_cfl_fin, 0.0
    );
  }

  // 4. FOLLOWUP.md exponent-order witnesses (new_scaled_H_underflow & new_scaled_H_overflow):
  //    Verify 1x3v M1 and M2 match stock GPU bit-for-bit on both extreme scaling regimes.
  {
    const int cells[4] = {1, 2, 1, 1};
    const double dx_u[4] = {1.0, 2.0, ldexp(1.0, 1001), 2.0};
    run_1x3v_extreme_case(
      "extreme_followup_scaled_H_underflow", cells, dx_u, 1.0, 1.0,
      sqrt(2.0) * 0.9 * ldexp(1.0, -924), sqrt(2.0) * ldexp(1.0, 150), 0.0, ldexp(1.0, -75), 1.0e-4,
      false, false, false, 0x1.3p-922, 0.0
    );
    const double dx_o[4] = {1.0, ldexp(1.0, 101), 1.0, 2.0};
    run_1x3v_extreme_case(
      "extreme_followup_scaled_H_overflow", cells, dx_o, 1.0, 1.0, 0.0, sqrt(2.0), 1.0e308, 0.0,
      1.0e-4, false, false, false, 2.4153833697769012e+278, 0.0
    );
  }
}

static void
run_1x3v_nov28_case(
  const char *label, const int cells[4], const double dx_in[4], const double jvs_xyz[3],
  const double qmem_cell[18], const double h_lin[3], const double h_quad[3], double f0_val,
  bool check_stock_vfs, bool check_stock_rhs, double expected_cfl_vx, double expected_cfl_vz,
  double expected_rhs2
)
{
  const int cdim = 1, vdim = 3, pdim = 4;
  struct gkyl_basis cbasis, vbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 2);
  gkyl_cart_modal_serendip(&vbasis, vdim, 2);
  gkyl_cart_modal_serendip(&pbasis, pdim, 2);

  const int pghost[4] = {1, 0, 0, 0};
  double plower[4] = {0.0, 0.0, 0.0, 0.0};
  double pupper[4];
  for (int d = 0; d < 4; ++d) {
    pupper[d] = (double)cells[d] * dx_in[d];
  }

  struct gkyl_rect_grid cgrid, vgrid, pgrid;
  struct gkyl_range crng, crng_ext, vrng, vrng_ext, prng, prng_ext;
  gkyl_rect_grid_init(&cgrid, cdim, plower, pupper, cells);
  gkyl_create_grid_ranges(&cgrid, pghost, &crng_ext, &crng);
  gkyl_rect_grid_init(&vgrid, vdim, plower + 1, pupper + 1, cells + 1);
  gkyl_create_grid_ranges(&vgrid, pghost + 1, &vrng_ext, &vrng);
  gkyl_rect_grid_init(&pgrid, pdim, plower, pupper, cells);
  gkyl_create_grid_ranges(&pgrid, pghost, &prng_ext, &prng);

  struct gkyl_vlasov_position_map_inp pmap_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_velocity_map_inp vmap_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_position_map *pos_d =
    gkyl_vlasov_position_map_new(&cgrid, &crng, &crng_ext, &cbasis, pmap_inp, true);
  struct gkyl_vlasov_velocity_map *vel_d =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_inp, false, true);

  struct gkyl_array *jvs_ho =
    mkarr(false, vel_d->jacob_vel_surf->ncomp, vel_d->jacob_vel_surf->size);
  gkyl_array_copy(jvs_ho, vel_d->jacob_vel_surf);
  struct gkyl_range_iter viter;
  gkyl_range_iter_init(&viter, &vrng);
  while (gkyl_range_iter_next(&viter)) {
    double *jv = (double *)gkyl_array_fetch(jvs_ho, gkyl_range_idx(&vrng, viter.idx));
    jv[0] = jvs_xyz[0];
    jv[4] = jvs_xyz[1];
    jv[8] = jvs_xyz[2];
  }
  gkyl_array_copy(vel_d->jacob_vel_surf, jvs_ho);

  struct gkyl_array *hamil_ho = mkarr(false, vbasis.num_basis, vrng.volume);
  gkyl_array_clear(hamil_ho, 0.0);
  gkyl_range_iter_init(&viter, &vrng);
  while (gkyl_range_iter_next(&viter)) {
    double *h = (double *)gkyl_array_fetch(hamil_ho, gkyl_range_idx(&vrng, viter.idx));
    for (int d = 0; d < 3; ++d) {
      h[1 + d] = h_lin[d];
      h[7 + d] = h_quad[d];
    }
  }
  struct gkyl_array *hamil_d = mkarr(true, vbasis.num_basis, vrng.volume);
  gkyl_array_copy(hamil_d, hamil_ho);

  bool has_E = false, has_B = false;
  for (int i = 0; i < 9; ++i) {
    if ((colless1_to_u64(qmem_cell[i]) & 0x7fffffffffffffffULL) != 0ULL) {
      has_E = true;
    }
  }
  for (int i = 9; i < 18; ++i) {
    if ((colless1_to_u64(qmem_cell[i]) & 0x7fffffffffffffffULL) != 0ULL) {
      has_B = true;
    }
  }

  struct gkyl_array *qmem_ho = mkarr(false, 8 * cbasis.num_basis, crng_ext.volume);
  gkyl_array_clear(qmem_ho, 0.0);
  {
    int idx1[GKYL_MAX_DIM] = {1};
    double *qm = (double *)gkyl_array_fetch(qmem_ho, gkyl_range_idx(&crng_ext, idx1));
    memcpy(qm, qmem_cell, 18 * sizeof(double));
  }
  struct gkyl_array *qmem_d = mkarr(true, qmem_ho->ncomp, qmem_ho->size);
  gkyl_array_copy(qmem_d, qmem_ho);

  struct gkyl_array *fin_ho = mkarr(false, pbasis.num_basis, prng_ext.volume);
  gkyl_array_clear(fin_ho, 0.0);
  struct gkyl_range_iter piter;
  gkyl_range_iter_init(&piter, &prng);
  while (gkyl_range_iter_next(&piter)) {
    double *fc = (double *)gkyl_array_fetch(fin_ho, gkyl_range_idx(&prng_ext, piter.idx));
    fc[0] = f0_val;
  }
  struct gkyl_array *fin_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  gkyl_array_copy(fin_d, fin_ho);

  struct gkyl_array *pt_conf_d = mkarr(true, 1, crng_ext.volume);
  gkyl_array_clear(pt_conf_d, 1.0);
  struct gkyl_array *pot_tot_d = mkarr(true, 4 * cbasis.num_basis, crng_ext.volume);
  gkyl_array_clear(pot_tot_d, 0.0);
  struct gkyl_array *rad_d = mkarr(true, vdim * vbasis.num_basis, vrng.volume);
  gkyl_array_clear(rad_d, 0.0);

  int up_dirs[GKYL_MAX_DIM] = {0, 1, 2, 3};
  int zf[2 * GKYL_MAX_DIM] = {1, 1, 1, 1, 1, 1, 1, 1};

  struct gkyl_array *ref_vfs_d = mkarr(true, 60, prng_ext.volume);
  struct gkyl_array *ref_cfl_d = mkarr(true, 1, prng_ext.volume);
  struct gkyl_array *ref_rhs_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *m1_vfs_d = mkarr(true, 60, prng_ext.volume);
  struct gkyl_array *m1_cfl_d = mkarr(true, 1, prng_ext.volume);
  struct gkyl_array *m1_rhs_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *m2_cfl_d = mkarr(true, 1, prng_ext.volume);
  struct gkyl_array *m2_rhs_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  gkyl_array_clear(ref_vfs_d, 0.0);
  gkyl_array_clear(ref_cfl_d, 0.0);
  gkyl_array_clear(ref_rhs_d, 0.0);
  gkyl_array_clear(m1_vfs_d, 0.0);
  gkyl_array_clear(m1_cfl_d, 0.0);
  gkyl_array_clear(m1_rhs_d, 0.0);
  gkyl_array_clear(m2_cfl_d, 0.0);
  gkyl_array_clear(m2_rhs_d, 0.0);

  if (check_stock_vfs || check_stock_rhs) {
    struct gkyl_dg_vlasov_vel_flux_surf_inp vfs_inp = {
      .phase_grid = &pgrid,
      .conf_basis = &cbasis,
      .phase_basis = &pbasis,
      .vel_map = vel_d,
      .pos_map = pos_d,
      .hamil_range = &vrng,
      .skip_cell_thresh = 0.0,
      .model_id = GKYL_MODEL_DEFAULT,
      .hamil_id = GKYL_HAMIL_VEL_SPARSE,
      .has_E = has_E,
      .has_phi = false,
      .has_B = has_B,
      .has_rad = false,
      .use_lo = false,
      .use_gpu = true,
    };
    struct gkyl_dg_vlasov_vel_flux_surf *calc_vfs_ref = gkyl_dg_vlasov_vel_flux_surf_inew(&vfs_inp);
    gkyl_dg_vlasov_vel_flux_surf_advance(
      calc_vfs_ref, &crng, &prng, pt_conf_d, hamil_d, qmem_d, pot_tot_d, rad_d, fin_d, ref_cfl_d,
      ref_vfs_d
    );
    if (check_stock_rhs) {
      struct gkyl_dg_vlasov_inp eqn_inp = {
        .conf_basis = &cbasis,
        .phase_basis = &pbasis,
        .conf_range = &crng,
        .hamil_range = &vrng,
        .phase_range = &prng,
        .vel_map = vel_d,
        .pos_map = pos_d,
        .skip_cell_thresh = 0.0,
        .model_id = GKYL_MODEL_DEFAULT,
        .hamil_id = GKYL_HAMIL_VEL_SPARSE,
        .has_E = has_E,
        .has_phi = false,
        .has_B = has_B,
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
      gkyl_hyper_dg *slvr_ref =
        gkyl_hyper_dg_new(&pgrid, &pbasis, eqn_ref, pdim, up_dirs, zf, 1, true);
      gkyl_hyper_dg_advance(slvr_ref, &prng, fin_d, ref_cfl_d, ref_rhs_d);
      gkyl_hyper_dg_release(slvr_ref);
      gkyl_dg_eqn_release(eqn_ref);
    }
    gkyl_dg_vlasov_vel_flux_surf_release(calc_vfs_ref);
  }

  struct gkyl_dg_vlasov_colless_1x3v_p2_inp fast_inp = {
    .phase_grid = &pgrid,
    .conf_range = &crng,
    .vel_range = &vrng,
    .hamil_range = &vrng,
    .phase_range = &prng,
    .rhs_range = NULL,
    .vel_flux_range = NULL,
    .hamil = hamil_d,
    .qmem = qmem_d,
    .jacob_pos = pos_d->jacob_pos,
    .jacob_vel = vel_d->jacob_vel,
    .jacob_vel_surf = vel_d->jacob_vel_surf,
    .skip_cell_thresh = 0.0,
    .has_E = has_E,
    .has_B = has_B,
    .overwrite_rhs = true,
    .overwrite_cflrate = true,
  };
  memcpy(fast_inp.zero_flux_flags, zf, sizeof(zf));

  gkyl_dg_vlasov_colless_1x3v_p2_vel_flux_surf_cu(&fast_inp, fin_d, m1_cfl_d, m1_vfs_d);
  gkyl_dg_vlasov_colless_1x3v_p2_hyper_dg_cu(&fast_inp, fin_d, m1_vfs_d, m1_cfl_d, m1_rhs_d);
  gkyl_dg_vlasov_colless_1x3v_p2_fused_advance_cu(&fast_inp, fin_d, m2_cfl_d, m2_rhs_d, NULL);
  TEST_CHECK(cudaGetLastError() == cudaSuccess);
  TEST_CHECK(cudaDeviceSynchronize() == cudaSuccess);

  struct gkyl_array *ref_vfs_ho = mkarr(false, 60, prng_ext.volume);
  struct gkyl_array *ref_rhs_ho = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *ref_cfl_ho = mkarr(false, 1, prng_ext.volume);
  struct gkyl_array *m1_vfs_ho = mkarr(false, 60, prng_ext.volume);
  struct gkyl_array *m1_rhs_ho = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *m1_cfl_ho = mkarr(false, 1, prng_ext.volume);
  struct gkyl_array *m2_rhs_ho = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *m2_cfl_ho = mkarr(false, 1, prng_ext.volume);
  gkyl_array_copy(ref_vfs_ho, ref_vfs_d);
  gkyl_array_copy(ref_rhs_ho, ref_rhs_d);
  gkyl_array_copy(ref_cfl_ho, ref_cfl_d);
  gkyl_array_copy(m1_vfs_ho, m1_vfs_d);
  gkyl_array_copy(m1_rhs_ho, m1_rhs_d);
  gkyl_array_copy(m1_cfl_ho, m1_cfl_d);
  gkyl_array_copy(m2_rhs_ho, m2_rhs_d);
  gkyl_array_copy(m2_cfl_ho, m2_cfl_d);

  gkyl_range_iter_init(&piter, &prng);
  while (gkyl_range_iter_next(&piter)) {
    const long lin = gkyl_range_idx(&prng_ext, piter.idx);
    const double c1 = ((const double *)gkyl_array_cfetch(m1_cfl_ho, lin))[0];
    const double c2 = ((const double *)gkyl_array_cfetch(m2_cfl_ho, lin))[0];
    TEST_CHECK_(
      !colless1_is_ieee_nonfinite(c1) && !colless1_is_ieee_nonfinite(c2),
      "%s: nonfinite cfl (m1=%.3e m2=%.3e)", label, c1, c2
    );
    double exp_c = 0.0;
    if (piter.idx[1] == 2) {
      exp_c += expected_cfl_vx;
    }
    if (piter.idx[3] == 2) {
      exp_c += expected_cfl_vz;
    }
    if (exp_c > 0.0) {
      TEST_CHECK_(
        fabs(c1 - exp_c) <= 1e-12 * exp_c && fabs(c2 - exp_c) <= 1e-12 * exp_c,
        "%s: cfl mismatch (exp=%.17g m1=%.17g m2=%.17g)", label, exp_c, c1, c2
      );
      if (check_stock_vfs) {
        const double cr = ((const double *)gkyl_array_cfetch(ref_cfl_ho, lin))[0];
        TEST_CHECK_(
          !colless1_is_ieee_nonfinite(cr) && fabs(c2 - cr) <= 1e-12 * exp_c,
          "%s: cfl vs stock mismatch (ref=%.17g m2=%.17g)", label, cr, c2
        );
      }
    }
    const double *r1 = (const double *)gkyl_array_cfetch(m1_rhs_ho, lin);
    const double *r2 = (const double *)gkyl_array_cfetch(m2_rhs_ho, lin);
    for (int m = 0; m < pbasis.num_basis; ++m) {
      TEST_CHECK_(
        !colless1_is_ieee_nonfinite(r1[m]) && !colless1_is_ieee_nonfinite(r2[m]),
        "%s: nonfinite candidate rhs[%d] (m1=%.3e m2=%.3e)", label, m, r1[m], r2[m]
      );
    }
    if (expected_rhs2 != 0.0) {
      TEST_CHECK_(
        fabs(r1[2] - expected_rhs2) <= 1e-12 * fabs(expected_rhs2) &&
          fabs(r2[2] - expected_rhs2) <= 1e-12 * fabs(expected_rhs2),
        "%s: rhs[2] mismatch (exp=%.17g m1=%.17g m2=%.17g)", label, expected_rhs2, r1[2], r2[2]
      );
    }
  }

  char lbl[128];
  snprintf(lbl, sizeof(lbl), "%s:m1_vs_m2_rhs", label);
  compare_arrays_range(lbl, &prng, m1_rhs_ho, &prng, m2_rhs_ho, pbasis.num_basis, 1e-12);
  if (check_stock_vfs) {
    snprintf(lbl, sizeof(lbl), "%s:m1_vfs", label);
    compare_arrays_range(lbl, &prng, ref_vfs_ho, &prng, m1_vfs_ho, 60, 1e-12);
  }
  if (check_stock_rhs) {
    snprintf(lbl, sizeof(lbl), "%s:m1_rhs", label);
    compare_arrays_range(lbl, &prng, ref_rhs_ho, &prng, m1_rhs_ho, pbasis.num_basis, 1e-12);
    snprintf(lbl, sizeof(lbl), "%s:m2_rhs", label);
    compare_arrays_range(lbl, &prng, ref_rhs_ho, &prng, m2_rhs_ho, pbasis.num_basis, 1e-12);
  }

  gkyl_array_release(m2_cfl_ho);
  gkyl_array_release(m2_rhs_ho);
  gkyl_array_release(m1_cfl_ho);
  gkyl_array_release(m1_rhs_ho);
  gkyl_array_release(m1_vfs_ho);
  gkyl_array_release(ref_cfl_ho);
  gkyl_array_release(ref_rhs_ho);
  gkyl_array_release(ref_vfs_ho);
  gkyl_array_release(m2_rhs_d);
  gkyl_array_release(m2_cfl_d);
  gkyl_array_release(m1_rhs_d);
  gkyl_array_release(m1_cfl_d);
  gkyl_array_release(m1_vfs_d);
  gkyl_array_release(ref_rhs_d);
  gkyl_array_release(ref_cfl_d);
  gkyl_array_release(ref_vfs_d);
  gkyl_array_release(rad_d);
  gkyl_array_release(pot_tot_d);
  gkyl_array_release(pt_conf_d);
  gkyl_array_release(fin_d);
  gkyl_array_release(fin_ho);
  gkyl_array_release(qmem_d);
  gkyl_array_release(qmem_ho);
  gkyl_array_release(hamil_d);
  gkyl_array_release(hamil_ho);
  gkyl_array_release(jvs_ho);
  gkyl_vlasov_velocity_map_release(vel_d);
  gkyl_vlasov_position_map_release(pos_d);
}

static void
test_colless_1x3v_p2_nov28_arithmetic_witnesses(void)
{
  const double s2 = sqrt(2.0);
  const double j_one[3] = {1.0, 1.0, 1.0};
  const double z3[3] = {0.0, 0.0, 0.0};

  // 1. Multi-mode near-DBL_MAX electric projection (exercises eval_conf_gl4_mode_safe):
  //    q[0] = 1.2e308, q[2] = 0.8e308 (stock-finite vel_flux_surf, ~1.62e308 at outer GL4 nodes)
  //    AND q[0] = 1.75e308, q[2] = -0.5e308 (cancelling near DBL_MAX).
  {
    const int cells[4] = {1, 2, 1, 1};
    const double dx[4] = {2.0, 8.0, 2.0, 2.0};
    double q[18] = {0};
    q[0] = 1.2e308;
    q[2] = 0.8e308;
    run_1x3v_nov28_case(
      "nov28_1x3v_f1_electric_multimode_dblmax", cells, dx, j_one, q, z3, z3, 1.0e-4, true, false,
      0.0, 0.0, 0.0
    );
    double q2[18] = {0};
    q2[0] = 1.75e308;
    q2[2] = -0.5e308;
    run_1x3v_nov28_case(
      "nov28_1x3v_f1_electric_multimode_cancel", cells, dx, j_one, q2, z3, z3, 1.0e-4, true, false,
      0.0, 0.0, 0.0
    );
  }

  // 2a. Magnetic force cancellation overflow (exact 1x3v counterpart of NOV28 Finding 3):
  //     dx_vx = 2^101, h[2] = h[3] = 1.79e308, Ex = 7.5e307, By = Bz = -1 -> finite 1.4791e278
  //     matching stock GPU vel_flux_surf + finite M1/M2 RHS (stock E_vol/B_vol overflows on
  //     3.87*Ex while M1 and M2 remain 100% finite and match to <= 1e-12).
  {
    const int cells[4] = {1, 2, 1, 1};
    const double dx[4] = {2.0, ldexp(1.0, 101), 2.0, 2.0};
    double q[18] = {0};
    q[0] = s2 * 7.5e307;
    q[12] = -s2;
    q[15] = -s2;
    const double hl[3] = {0.0, 0x1.fdcf158adbb99p+1023, 0x1.fdcf158adbb99p+1023};
    run_1x3v_nov28_case(
      "nov28_1x3v_f3_mag_force_cancel_overflow", cells, dx, j_one, q, hl, z3, 1.0e-4, true, false,
      1.479114197289397e+278, 0.0, 0.0
    );
  }

  // 2b. Dual magnetic force cancellation where b_sum overflows +Inf while Ex cancels it to finite
  //     +1.39229e308 (exercises colless1_lorentz_alpha 0.25/4.0 guard).
  {
    const int cells[4] = {1, 2, 1, 1};
    const double dx[4] = {2.0, ldexp(1.0, 101), 2.0, 2.0};
    double q[18] = {0};
    q[0] = -s2 * 0.8e308;
    q[12] = -s2;
    q[15] = s2;
    const double hl[3] = {0.0, 0x1.fdcf158adbb99p+1023, 0x1.fdcf158adbb99p+1023};
    const double v_mag = 0.61237243569579452455 * 0x1.fdcf158adbb99p+1023;
    const double exp_alpha = 4.0 * ((-0.2e308) + 0.5 * v_mag);
    const double exp_cfl = 2.5 * ldexp(1.0, -100) * exp_alpha;
    run_1x3v_nov28_case(
      "nov28_1x3v_f3_dual_bsum_overflow", cells, dx, j_one, q, hl, z3, 1.0e-4, false, false,
      exp_cfl, 0.0, 0.0
    );
  }

  // 2c. Extreme rdx / jvs compensating h in sc_first/sc_second (exercises colless1_safe_dh_term
  //     on both vx and vz faces without premature rdx*(1/jvs) underflow or overflow).
  {
    const int cells[4] = {1, 2, 1, 2};
    const double dx[4] = {2.0, 2.0, ldexp(1.0, 501), 2.0};
    const double jvs[3] = {1.0, ldexp(1.0, 600), 1.0};
    double q[18] = {0};
    q[15] = s2; // Bz = 1 -> couples vy (rdx_vy=2^-500, jvs_vy=2^600, h[2]=2^1000) into vx face!
    q[9] = s2; // Bx = 1 -> couples vy into vz face!
    const double hl[3] = {0.0, ldexp(1.0, 1000), 0.0};
    const double exp_a = 0.61237243569579452455 * ldexp(1.0, -100);
    const double exp_cfl = 2.5 * exp_a;
    run_1x3v_nov28_case(
      "nov28_1x3v_f3_sc_rdx_over_jvs_underflow", cells, dx, jvs, q, hl, z3, 1.0e-4, false, false,
      exp_cfl, exp_cfl, 0.0
    );
  }

  // 3a. Exact 1x3v counterpart of NOV28 Finding 4 (B_vol hoisting NaN):
  //     dx_vx = dx_vy = 2^-499, h[2] = 2^100, q[15] = 2^-100, f[0] = 1 -> finite rhs matching stock!
  {
    const int cells[4] = {1, 1, 1, 1};
    const double dx[4] = {2.0, ldexp(1.0, -499), ldexp(1.0, -499), 2.0};
    double q[18] = {0};
    q[15] = ldexp(1.0, -100);
    const double hl[3] = {0.0, ldexp(1.0, 100), 0.0};
    const double exp_r2 = sqrt(3.0) * 0.61237243569579452455 * (1.0 / s2) * ldexp(1.0, 1000);
    run_1x3v_nov28_case(
      "nov28_1x3v_f4_bvol_hoisting_nan", cells, dx, j_one, q, hl, z3, 1.0, true, true, 0.0, 0.0,
      exp_r2
    );
  }

  // 3b. Dual 1x3v B_vol witness (r_a = r_b = 2^500, h[2] = 2^-100, q[15] = 2^100) +
  //     Quadruple witness (r_a = r_b = 2^600, h[2] = 2^-600, q[15] = 2^-600).
  {
    const int cells[4] = {1, 1, 1, 1};
    const double dx_d[4] = {2.0, ldexp(1.0, -499), ldexp(1.0, -499), 2.0};
    double q_d[18] = {0};
    q_d[15] = ldexp(1.0, 100);
    const double hl_d[3] = {0.0, ldexp(1.0, -100), 0.0};
    const double exp_r2_d = sqrt(3.0) * 0.61237243569579452455 * (1.0 / s2) * ldexp(1.0, 1000);
    run_1x3v_nov28_case(
      "nov28_1x3v_f4_bvol_dual_B_huge_h_tiny", cells, dx_d, j_one, q_d, hl_d, z3, 1.0, false, false,
      0.0, 0.0, exp_r2_d
    );

    const double dx_q[4] = {2.0, ldexp(1.0, -599), ldexp(1.0, -599), 2.0};
    double q_q[18] = {0};
    q_q[15] = ldexp(1.0, -600);
    const double hl_q[3] = {0.0, ldexp(1.0, -600), 0.0};
    const double exp_r2_q = sqrt(3.0) * 0.61237243569579452455 * (1.0 / s2);
    run_1x3v_nov28_case(
      "nov28_1x3v_f4_bvol_quad_r_huge_h_tiny_B_tiny", cells, dx_q, j_one, q_q, hl_q, z3, 1.0, false,
      false, 0.0, 0.0, exp_r2_q
    );
  }
}

static void
run_1x3v_vol_scale_witness(
  const char *label, const int cells[4], const double dx_in[4], const double qmem_cell[18],
  const double h_lin[3], const double h_quad[3], const double f_cell[48], bool check_stock_cpu,
  int direct_stock_mode, bool check_stock_vfs_only, const int *check_modes,
  const double *check_vals, int n_checks
)
{
  const int cdim = 1, vdim = 3, pdim = 4;
  struct gkyl_basis cbasis, vbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 2);
  gkyl_cart_modal_serendip(&vbasis, vdim, 2);
  gkyl_cart_modal_serendip(&pbasis, pdim, 2);

  const int pghost[4] = {1, 0, 0, 0};
  double plower[4] = {0.0, 0.0, 0.0, 0.0};
  double pupper[4];
  for (int d = 0; d < 4; ++d) {
    pupper[d] = (double)cells[d] * dx_in[d];
  }

  struct gkyl_rect_grid cgrid, vgrid, pgrid;
  struct gkyl_range crng, crng_ext, vrng, vrng_ext, prng, prng_ext;
  gkyl_rect_grid_init(&cgrid, cdim, plower, pupper, cells);
  gkyl_create_grid_ranges(&cgrid, pghost, &crng_ext, &crng);
  gkyl_rect_grid_init(&vgrid, vdim, plower + 1, pupper + 1, cells + 1);
  gkyl_create_grid_ranges(&vgrid, pghost + 1, &vrng_ext, &vrng);
  gkyl_rect_grid_init(&pgrid, pdim, plower, pupper, cells);
  gkyl_create_grid_ranges(&pgrid, pghost, &prng_ext, &prng);

  struct gkyl_vlasov_position_map_inp pmap_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_velocity_map_inp vmap_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_position_map *pos_d =
    gkyl_vlasov_position_map_new(&cgrid, &crng, &crng_ext, &cbasis, pmap_inp, true);
  struct gkyl_vlasov_velocity_map *vel_d =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_inp, false, true);

  struct gkyl_array *hamil_ho = mkarr(false, vbasis.num_basis, vrng.volume);
  gkyl_array_clear(hamil_ho, 0.0);
  struct gkyl_range_iter viter;
  gkyl_range_iter_init(&viter, &vrng);
  while (gkyl_range_iter_next(&viter)) {
    double *h = (double *)gkyl_array_fetch(hamil_ho, gkyl_range_idx(&vrng, viter.idx));
    for (int d = 0; d < 3; ++d) {
      h[1 + d] = h_lin[d];
      h[7 + d] = h_quad[d];
    }
  }
  struct gkyl_array *hamil_d = mkarr(true, vbasis.num_basis, vrng.volume);
  gkyl_array_copy(hamil_d, hamil_ho);

  bool has_E = false, has_B = false;
  for (int i = 0; i < 9; ++i) {
    if ((colless1_to_u64(qmem_cell[i]) & 0x7fffffffffffffffULL) != 0ULL) {
      has_E = true;
    }
  }
  for (int i = 9; i < 18; ++i) {
    if ((colless1_to_u64(qmem_cell[i]) & 0x7fffffffffffffffULL) != 0ULL) {
      has_B = true;
    }
  }

  struct gkyl_array *qmem_ho = mkarr(false, 8 * cbasis.num_basis, crng_ext.volume);
  gkyl_array_clear(qmem_ho, 0.0);
  {
    int idx1[GKYL_MAX_DIM] = {1};
    double *qm = (double *)gkyl_array_fetch(qmem_ho, gkyl_range_idx(&crng_ext, idx1));
    memcpy(qm, qmem_cell, 18 * sizeof(double));
  }
  struct gkyl_array *qmem_d = mkarr(true, qmem_ho->ncomp, qmem_ho->size);
  gkyl_array_copy(qmem_d, qmem_ho);

  struct gkyl_array *fin_ho = mkarr(false, pbasis.num_basis, prng_ext.volume);
  gkyl_array_clear(fin_ho, 0.0);
  struct gkyl_range_iter piter;
  gkyl_range_iter_init(&piter, &prng);
  while (gkyl_range_iter_next(&piter)) {
    double *fc = (double *)gkyl_array_fetch(fin_ho, gkyl_range_idx(&prng_ext, piter.idx));
    memcpy(fc, f_cell, 48 * sizeof(double));
  }
  struct gkyl_array *fin_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  gkyl_array_copy(fin_d, fin_ho);

  int up_dirs[GKYL_MAX_DIM] = {0, 1, 2, 3};
  int zf[2 * GKYL_MAX_DIM] = {1, 1, 1, 1, 1, 1, 1, 1};

  struct gkyl_array *m1_vfs_d = mkarr(true, 60, prng_ext.volume);
  struct gkyl_array *m1_cfl_d = mkarr(true, 1, prng_ext.volume);
  struct gkyl_array *m1_rhs_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *m2_cfl_d = mkarr(true, 1, prng_ext.volume);
  struct gkyl_array *m2_rhs_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  gkyl_array_clear(m1_vfs_d, 0.0);
  gkyl_array_clear(m1_cfl_d, 0.0);
  gkyl_array_clear(m1_rhs_d, 0.0);
  gkyl_array_clear(m2_cfl_d, 0.0);
  gkyl_array_clear(m2_rhs_d, 0.0);

  struct gkyl_dg_vlasov_colless_1x3v_p2_inp fast_inp = {
    .phase_grid = &pgrid,
    .conf_range = &crng,
    .vel_range = &vrng,
    .hamil_range = &vrng,
    .phase_range = &prng,
    .rhs_range = NULL,
    .vel_flux_range = NULL,
    .hamil = hamil_d,
    .qmem = qmem_d,
    .jacob_pos = pos_d->jacob_pos,
    .jacob_vel = vel_d->jacob_vel,
    .jacob_vel_surf = vel_d->jacob_vel_surf,
    .skip_cell_thresh = 0.0,
    .has_E = has_E,
    .has_B = has_B,
    .overwrite_rhs = true,
    .overwrite_cflrate = true,
  };
  memcpy(fast_inp.zero_flux_flags, zf, sizeof(zf));

  gkyl_dg_vlasov_colless_1x3v_p2_vel_flux_surf_cu(&fast_inp, fin_d, m1_cfl_d, m1_vfs_d);
  gkyl_dg_vlasov_colless_1x3v_p2_hyper_dg_cu(&fast_inp, fin_d, m1_vfs_d, m1_cfl_d, m1_rhs_d);
  gkyl_dg_vlasov_colless_1x3v_p2_fused_advance_cu(&fast_inp, fin_d, m2_cfl_d, m2_rhs_d, NULL);
  TEST_CHECK(cudaGetLastError() == cudaSuccess);
  TEST_CHECK(cudaDeviceSynchronize() == cudaSuccess);

  struct gkyl_array *m1_vfs_ho = mkarr(false, 60, prng_ext.volume);
  struct gkyl_array *m1_rhs_ho = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *m1_cfl_ho = mkarr(false, 1, prng_ext.volume);
  struct gkyl_array *m2_rhs_ho = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *m2_cfl_ho = mkarr(false, 1, prng_ext.volume);
  gkyl_array_copy(m1_vfs_ho, m1_vfs_d);
  gkyl_array_copy(m1_rhs_ho, m1_rhs_d);
  gkyl_array_copy(m1_cfl_ho, m1_cfl_d);
  gkyl_array_copy(m2_rhs_ho, m2_rhs_d);
  gkyl_array_copy(m2_cfl_ho, m2_cfl_d);

  struct gkyl_array *cpu_vfs = NULL;
  struct gkyl_array *cpu_cfl = NULL;
  struct gkyl_array *cpu_rhs = NULL;
  if (check_stock_cpu || check_stock_vfs_only) {
    struct gkyl_vlasov_position_map *pos_ho =
      gkyl_vlasov_position_map_new(&cgrid, &crng, &crng_ext, &cbasis, pmap_inp, false);
    struct gkyl_vlasov_velocity_map *vel_ho =
      gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_inp, false, false);
    struct gkyl_array *pt_conf_ho = mkarr(false, 1, crng_ext.volume);
    gkyl_array_clear(pt_conf_ho, 1.0);
    struct gkyl_array *pot_tot_ho = mkarr(false, 4 * cbasis.num_basis, crng_ext.volume);
    gkyl_array_clear(pot_tot_ho, 0.0);
    struct gkyl_array *rad_ho = mkarr(false, vdim * vbasis.num_basis, vrng.volume);
    gkyl_array_clear(rad_ho, 0.0);

    cpu_vfs = mkarr(false, 60, prng_ext.volume);
    cpu_cfl = mkarr(false, 1, prng_ext.volume);
    gkyl_array_clear(cpu_vfs, 0.0);
    gkyl_array_clear(cpu_cfl, 0.0);

    struct gkyl_dg_vlasov_vel_flux_surf_inp vfs_ho_inp = {
      .phase_grid = &pgrid,
      .conf_basis = &cbasis,
      .phase_basis = &pbasis,
      .vel_map = vel_ho,
      .pos_map = pos_ho,
      .hamil_range = &vrng,
      .skip_cell_thresh = 0.0,
      .model_id = GKYL_MODEL_DEFAULT,
      .hamil_id = GKYL_HAMIL_VEL_SPARSE,
      .has_E = has_E,
      .has_phi = false,
      .has_B = has_B,
      .has_rad = false,
      .use_lo = false,
      .use_gpu = false,
    };
    struct gkyl_dg_vlasov_vel_flux_surf *calc_vfs_cpu =
      gkyl_dg_vlasov_vel_flux_surf_inew(&vfs_ho_inp);

    gkyl_dg_vlasov_vel_flux_surf_advance(
      calc_vfs_cpu, &crng, &prng, pt_conf_ho, hamil_ho, qmem_ho, pot_tot_ho, rad_ho, fin_ho,
      cpu_cfl, cpu_vfs
    );

    if (check_stock_cpu) {
      cpu_rhs = mkarr(false, pbasis.num_basis, prng_ext.volume);
      gkyl_array_clear(cpu_rhs, 0.0);
      struct gkyl_dg_vlasov_inp eqn_ho_inp = {
        .conf_basis = &cbasis,
        .phase_basis = &pbasis,
        .conf_range = &crng,
        .hamil_range = &vrng,
        .phase_range = &prng,
        .vel_map = vel_ho,
        .pos_map = pos_ho,
        .skip_cell_thresh = 0.0,
        .model_id = GKYL_MODEL_DEFAULT,
        .hamil_id = GKYL_HAMIL_VEL_SPARSE,
        .has_E = has_E,
        .has_phi = false,
        .has_B = has_B,
        .has_rad = false,
        .poisson_tensor_conf = pt_conf_ho,
        .hamil = hamil_ho,
        .qmem = qmem_ho,
        .pot_tot = pot_tot_ho,
        .vel_flux_surf = cpu_vfs,
        .f_no_J = 0,
        .rad = rad_ho,
        .use_lo = false,
        .use_gpu = false,
      };
      struct gkyl_dg_eqn *eqn_cpu = gkyl_dg_vlasov_inew(&eqn_ho_inp);
      gkyl_hyper_dg *slvr_cpu =
        gkyl_hyper_dg_new(&pgrid, &pbasis, eqn_cpu, pdim, up_dirs, zf, 1, false);
      gkyl_hyper_dg_advance(slvr_cpu, &prng, fin_ho, cpu_cfl, cpu_rhs);
      gkyl_hyper_dg_release(slvr_cpu);
      gkyl_dg_eqn_release(eqn_cpu);
    }

    gkyl_dg_vlasov_vel_flux_surf_release(calc_vfs_cpu);
    gkyl_array_release(rad_ho);
    gkyl_array_release(pot_tot_ho);
    gkyl_array_release(pt_conf_ho);
    gkyl_vlasov_velocity_map_release(vel_ho);
    gkyl_vlasov_position_map_release(pos_ho);
  }

  double direct_ref[48] = {0};
  double direct_ref_max = 0.0;
  if (direct_stock_mode != 0) {
    const double w0[4] = {0.0, 0.0, 0.0, 0.0};
    const double jv_unit[9] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    if (direct_stock_mode == 1 || direct_stock_mode == 3) {
      vlasov_E_vol_1x3v_ser_p2(w0, dx_in, jv_unit, qmem_cell, f_cell, direct_ref);
    } else if (direct_stock_mode == 2) {
      double h_cell[20] = {0};
      for (int d = 0; d < 3; ++d) {
        h_cell[1 + d] = h_lin[d];
        h_cell[7 + d] = h_quad[d];
      }
      vlasov_Bz_hamil_vel_sparse_vol_1x3v_ser_p2(
        w0, dx_in, jv_unit, h_cell, qmem_cell, f_cell, direct_ref
      );
    } else if (direct_stock_mode == 4) {
      // Full per-operator stock volume reference: hamil_vol (if vx-streaming active) + E_vol
      // + active Bx/By/Bz_vol. Avoids stock gkyl_hyper_dg's 1-cell dual-zero-flux x boundary
      // artifact while verifying all 48 volume modes directly against stock C kernels.
      double h_cell[20] = {0};
      for (int d = 0; d < 3; ++d) {
        h_cell[1 + d] = h_lin[d];
        h_cell[7 + d] = h_quad[d];
      }
      if (h_lin[0] != 0.0 || h_quad[0] != 0.0) {
        const double jpos_unit[3] = {1.0, 0.0, 0.0};
        vlasov_hamil_vel_sparse_vol_1x3v_ser_p2(
          w0, dx_in, NULL, jpos_unit, jv_unit, NULL, h_cell, f_cell, NULL, direct_ref
        );
      }
      if (has_E) {
        vlasov_E_vol_1x3v_ser_p2(w0, dx_in, jv_unit, qmem_cell, f_cell, direct_ref);
      }
      if (qmem_cell[9] != 0.0 || qmem_cell[10] != 0.0 || qmem_cell[11] != 0.0) {
        vlasov_Bx_hamil_vel_sparse_vol_1x3v_ser_p2(
          w0, dx_in, jv_unit, h_cell, qmem_cell, f_cell, direct_ref
        );
      }
      if (qmem_cell[12] != 0.0 || qmem_cell[13] != 0.0 || qmem_cell[14] != 0.0) {
        vlasov_By_hamil_vel_sparse_vol_1x3v_ser_p2(
          w0, dx_in, jv_unit, h_cell, qmem_cell, f_cell, direct_ref
        );
      }
      if (qmem_cell[15] != 0.0 || qmem_cell[16] != 0.0 || qmem_cell[17] != 0.0) {
        vlasov_Bz_hamil_vel_sparse_vol_1x3v_ser_p2(
          w0, dx_in, jv_unit, h_cell, qmem_cell, f_cell, direct_ref
        );
      }
    }
    int finite_direct_cnt = 0;
    for (unsigned m = 0; m < 48; ++m) {
      if (!colless1_is_ieee_nonfinite(direct_ref[m])) {
        ++finite_direct_cnt;
        if (fabs(direct_ref[m]) > direct_ref_max) {
          direct_ref_max = fabs(direct_ref[m]);
        }
      } else if (direct_stock_mode != 3) {
        TEST_CHECK_(false, "%s: nonfinite direct stock vol[%u]=%.3e", label, m, direct_ref[m]);
      }
    }
    if (direct_stock_mode == 3) {
      // Stock E_vol overflows 2.7386*Ex*0 -> NaN on 4..8 zero vx^2 modes while remaining exact
      // on at least 40 modes (including all nonzero modes); candidate must be 0-NaN on all 48.
      TEST_CHECK_(
        finite_direct_cnt >= 40 && direct_ref_max > 0.0,
        "%s: too few finite direct stock E_vol modes (%d, ref_max=%.3e)", label, finite_direct_cnt,
        direct_ref_max
      );
    }
  }

  // Strict bit-level finiteness check across every mode and cell + per-mode checks.
  gkyl_range_iter_init(&piter, &prng);
  while (gkyl_range_iter_next(&piter)) {
    const long lin = gkyl_range_idx(&prng_ext, piter.idx);
    const double c1 = ((const double *)gkyl_array_cfetch(m1_cfl_ho, lin))[0];
    const double c2 = ((const double *)gkyl_array_cfetch(m2_cfl_ho, lin))[0];
    TEST_CHECK_(
      !colless1_is_ieee_nonfinite(c1) && !colless1_is_ieee_nonfinite(c2),
      "%s: nonfinite candidate cfl (m1=%.3e m2=%.3e)", label, c1, c2
    );
    const double *r1 = (const double *)gkyl_array_cfetch(m1_rhs_ho, lin);
    const double *r2 = (const double *)gkyl_array_cfetch(m2_rhs_ho, lin);
    const double *rc = check_stock_cpu ? (const double *)gkyl_array_cfetch(cpu_rhs, lin) : NULL;
    if (check_stock_cpu || check_stock_vfs_only) {
      const double cc = ((const double *)gkyl_array_cfetch(cpu_cfl, lin))[0];
      TEST_CHECK_(!colless1_is_ieee_nonfinite(cc), "%s: nonfinite stock cpu cfl=%.3e", label, cc);
    }
    for (unsigned m = 0; m < pbasis.num_basis; ++m) {
      TEST_CHECK_(
        !colless1_is_ieee_nonfinite(r1[m]) && !colless1_is_ieee_nonfinite(r2[m]),
        "%s: nonfinite candidate rhs[%u] (m1=%.3e m2=%.3e)", label, m, r1[m], r2[m]
      );
      if (rc) {
        TEST_CHECK_(
          !colless1_is_ieee_nonfinite(rc[m]), "%s: nonfinite stock cpu rhs[%u]=%.3e", label, m,
          rc[m]
        );
      }
      if (direct_stock_mode != 0) {
        const double ref_v = direct_ref[m];
        if (colless1_is_ieee_nonfinite(ref_v) || ref_v == 0.0) {
          const double ztol = 1e-14 * direct_ref_max;
          TEST_CHECK_(
            fabs(r1[m]) <= ztol && fabs(r2[m]) <= ztol,
            "%s: direct stock vol[%u]=0 residual exceeds 1e-14*ref_max (m1=%.17g m2=%.17g "
            "tol=%.3e)",
            label, m, r1[m], r2[m], ztol
          );
        } else {
          TEST_CHECK_(
            fabs(r1[m] - ref_v) <= 1e-12 * fabs(ref_v) &&
              fabs(r2[m] - ref_v) <= 1e-12 * fabs(ref_v),
            "%s: direct stock vol[%u] mismatch (ref=%.17g m1=%.17g m2=%.17g)", label, m, ref_v,
            r1[m], r2[m]
          );
        }
      }
    }
    for (int k = 0; k < n_checks; ++k) {
      const int m = check_modes[k];
      const double exp_v = check_vals[k];
      if (exp_v == 0.0) {
        TEST_CHECK_(
          r1[m] == 0.0 && r2[m] == 0.0, "%s: expected exact 0.0 rhs[%d] (m1=%.17g m2=%.17g)", label,
          m, r1[m], r2[m]
        );
      } else {
        TEST_CHECK_(
          fabs(r1[m] - exp_v) <= 1e-12 * fabs(exp_v) && fabs(r2[m] - exp_v) <= 1e-12 * fabs(exp_v),
          "%s: rhs[%d] mismatch (exp=%.17g m1=%.17g m2=%.17g)", label, m, exp_v, r1[m], r2[m]
        );
        if (rc) {
          TEST_CHECK_(
            fabs(rc[m] - exp_v) <= 1e-12 * fabs(exp_v),
            "%s: stock cpu rhs[%d] mismatch (exp=%.17g cpu=%.17g)", label, m, exp_v, rc[m]
          );
        }
      }
    }
  }

  char lbl[128];
  snprintf(lbl, sizeof(lbl), "%s:m1_vs_m2_rhs", label);
  compare_arrays_range(lbl, &prng, m1_rhs_ho, &prng, m2_rhs_ho, pbasis.num_basis, 1e-12);
  snprintf(lbl, sizeof(lbl), "%s:m1_vs_m2_cfl", label);
  compare_arrays_range(lbl, &prng, m1_cfl_ho, &prng, m2_cfl_ho, 1, 1e-12);
  if (check_stock_cpu || check_stock_vfs_only) {
    const bool skip_cpu_full_rhs =
      (direct_stock_mode == 4 && cells[0] == 1 && (h_lin[0] != 0.0 || h_quad[0] != 0.0));
    if (check_stock_cpu) {
      if (!skip_cpu_full_rhs) {
        snprintf(lbl, sizeof(lbl), "%s:m1_vs_cpu_rhs", label);
        compare_arrays_range(lbl, &prng, cpu_rhs, &prng, m1_rhs_ho, pbasis.num_basis, 1e-12);
        snprintf(lbl, sizeof(lbl), "%s:m2_vs_cpu_rhs", label);
        compare_arrays_range(lbl, &prng, cpu_rhs, &prng, m2_rhs_ho, pbasis.num_basis, 1e-12);
      }
      gkyl_array_release(cpu_rhs);
    }
    snprintf(lbl, sizeof(lbl), "%s:m1_vs_cpu_cfl", label);
    compare_arrays_range(lbl, &prng, cpu_cfl, &prng, m1_cfl_ho, 1, 1e-12);
    snprintf(lbl, sizeof(lbl), "%s:m2_vs_cpu_cfl", label);
    compare_arrays_range(lbl, &prng, cpu_cfl, &prng, m2_cfl_ho, 1, 1e-12);
    if (cells[1] > 1 || cells[2] > 1 || cells[3] > 1) {
      snprintf(lbl, sizeof(lbl), "%s:m1_vs_cpu_vfs", label);
      compare_arrays_range(lbl, &prng, cpu_vfs, &prng, m1_vfs_ho, 60, 1e-12);
    }
    gkyl_array_release(cpu_cfl);
    gkyl_array_release(cpu_vfs);
  }

  gkyl_array_release(m2_cfl_ho);
  gkyl_array_release(m2_rhs_ho);
  gkyl_array_release(m1_cfl_ho);
  gkyl_array_release(m1_rhs_ho);
  gkyl_array_release(m1_vfs_ho);
  gkyl_array_release(m2_rhs_d);
  gkyl_array_release(m2_cfl_d);
  gkyl_array_release(m1_rhs_d);
  gkyl_array_release(m1_cfl_d);
  gkyl_array_release(m1_vfs_d);
  gkyl_array_release(fin_d);
  gkyl_array_release(fin_ho);
  gkyl_array_release(qmem_d);
  gkyl_array_release(qmem_ho);
  gkyl_array_release(hamil_d);
  gkyl_array_release(hamil_ho);
  gkyl_vlasov_velocity_map_release(vel_d);
  gkyl_vlasov_position_map_release(pos_d);
}

// Verify pure-E (!has_B_dir) velocity face keeps independent transverse velocity modes b in 0..7
// uncoupled under wide-span f (e.g. f[0]=2^900, f[3]=2^-400), preserving exact small-mode face
// flux & rhs across both M1 (vel_flux_surf + hyper_dg) and M2 (fused).
static void
run_1x3v_pure_e_wide_face_witness(
  const char *label, const double f_left[48], const double f_right[48], double exp_vfs2,
  double exp_rhs0_l, double exp_rhs0_r, double exp_rhs3_l, double exp_rhs3_r
)
{
  const int cdim = 1, vdim = 3, pdim = 4;
  struct gkyl_basis cbasis, vbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 2);
  gkyl_cart_modal_serendip(&vbasis, vdim, 2);
  gkyl_cart_modal_serendip(&pbasis, pdim, 2);

  const int cells[4] = {1, 2, 1, 1};
  const int pghost[4] = {1, 0, 0, 0};
  const double plower[4] = {0.0, 0.0, 0.0, 0.0};
  const double pupper[4] = {2.0, 4.0, 2.0, 2.0}; // dx = {2, 2, 2, 2}.

  struct gkyl_rect_grid cgrid, vgrid, pgrid;
  struct gkyl_range crng, crng_ext, vrng, vrng_ext, prng, prng_ext;
  gkyl_rect_grid_init(&cgrid, cdim, plower, pupper, cells);
  gkyl_create_grid_ranges(&cgrid, pghost, &crng_ext, &crng);
  gkyl_rect_grid_init(&vgrid, vdim, plower + 1, pupper + 1, cells + 1);
  gkyl_create_grid_ranges(&vgrid, pghost + 1, &vrng_ext, &vrng);
  gkyl_rect_grid_init(&pgrid, pdim, plower, pupper, cells);
  gkyl_create_grid_ranges(&pgrid, pghost, &prng_ext, &prng);

  struct gkyl_vlasov_position_map_inp pmap_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_velocity_map_inp vmap_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_position_map *pos_d =
    gkyl_vlasov_position_map_new(&cgrid, &crng, &crng_ext, &cbasis, pmap_inp, true);
  struct gkyl_vlasov_velocity_map *vel_d =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_inp, false, true);

  struct gkyl_array *hamil_d = mkarr(true, vbasis.num_basis, vrng.volume);
  gkyl_array_clear(hamil_d, 0.0);

  struct gkyl_array *qmem_ho = mkarr(false, 8 * cbasis.num_basis, crng_ext.volume);
  gkyl_array_clear(qmem_ho, 0.0);
  {
    int idx1[GKYL_MAX_DIM] = {1};
    double *qm = (double *)gkyl_array_fetch(qmem_ho, gkyl_range_idx(&crng_ext, idx1));
    qm[0] = 1.0; // Pure Ex = 1.0.
  }
  struct gkyl_array *qmem_d = mkarr(true, qmem_ho->ncomp, qmem_ho->size);
  gkyl_array_copy(qmem_d, qmem_ho);

  struct gkyl_array *fin_ho = mkarr(false, pbasis.num_basis, prng_ext.volume);
  gkyl_array_clear(fin_ho, 0.0);
  const int idx_l[4] = {1, 1, 1, 1};
  const int idx_r[4] = {1, 2, 1, 1};
  const long lin_l = gkyl_range_idx(&prng_ext, idx_l);
  const long lin_r = gkyl_range_idx(&prng_ext, idx_r);
  memcpy(gkyl_array_fetch(fin_ho, lin_l), f_left, 48 * sizeof(double));
  memcpy(gkyl_array_fetch(fin_ho, lin_r), f_right, 48 * sizeof(double));
  struct gkyl_array *fin_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  gkyl_array_copy(fin_d, fin_ho);

  struct gkyl_array *m1_vfs_d = mkarr(true, 60, prng_ext.volume);
  struct gkyl_array *m1_cfl_d = mkarr(true, 1, prng_ext.volume);
  struct gkyl_array *m1_rhs_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *m2_cfl_d = mkarr(true, 1, prng_ext.volume);
  struct gkyl_array *m2_rhs_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  gkyl_array_clear(m1_vfs_d, 0.0);
  gkyl_array_clear(m1_cfl_d, 0.0);
  gkyl_array_clear(m1_rhs_d, 0.0);
  gkyl_array_clear(m2_cfl_d, 0.0);
  gkyl_array_clear(m2_rhs_d, 0.0);

  int zf[2 * GKYL_MAX_DIM] = {1, 1, 1, 1, 1, 1, 1, 1};
  struct gkyl_dg_vlasov_colless_1x3v_p2_inp fast_inp = {
    .phase_grid = &pgrid,
    .conf_range = &crng,
    .vel_range = &vrng,
    .hamil_range = &vrng,
    .phase_range = &prng,
    .rhs_range = NULL,
    .vel_flux_range = NULL,
    .hamil = hamil_d,
    .qmem = qmem_d,
    .jacob_pos = pos_d->jacob_pos,
    .jacob_vel = vel_d->jacob_vel,
    .jacob_vel_surf = vel_d->jacob_vel_surf,
    .skip_cell_thresh = 0.0,
    .has_E = true,
    .has_B = false,
    .overwrite_rhs = true,
    .overwrite_cflrate = true,
  };
  memcpy(fast_inp.zero_flux_flags, zf, sizeof(zf));

  gkyl_dg_vlasov_colless_1x3v_p2_vel_flux_surf_cu(&fast_inp, fin_d, m1_cfl_d, m1_vfs_d);
  gkyl_dg_vlasov_colless_1x3v_p2_hyper_dg_cu(&fast_inp, fin_d, m1_vfs_d, m1_cfl_d, m1_rhs_d);
  gkyl_dg_vlasov_colless_1x3v_p2_fused_advance_cu(&fast_inp, fin_d, m2_cfl_d, m2_rhs_d, NULL);
  TEST_CHECK(cudaGetLastError() == cudaSuccess);
  TEST_CHECK(cudaDeviceSynchronize() == cudaSuccess);

  struct gkyl_array *m1_vfs_ho = mkarr(false, 60, prng_ext.volume);
  struct gkyl_array *m1_rhs_ho = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *m1_cfl_ho = mkarr(false, 1, prng_ext.volume);
  struct gkyl_array *m2_rhs_ho = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *m2_cfl_ho = mkarr(false, 1, prng_ext.volume);
  gkyl_array_copy(m1_vfs_ho, m1_vfs_d);
  gkyl_array_copy(m1_rhs_ho, m1_rhs_d);
  gkyl_array_copy(m1_cfl_ho, m1_cfl_d);
  gkyl_array_copy(m2_rhs_ho, m2_rhs_d);
  gkyl_array_copy(m2_cfl_ho, m2_cfl_d);

  struct gkyl_range_iter piter;
  gkyl_range_iter_init(&piter, &prng);
  while (gkyl_range_iter_next(&piter)) {
    const long lin = gkyl_range_idx(&prng_ext, piter.idx);
    const double c1 = ((const double *)gkyl_array_cfetch(m1_cfl_ho, lin))[0];
    const double c2 = ((const double *)gkyl_array_cfetch(m2_cfl_ho, lin))[0];
    TEST_CHECK_(
      !colless1_is_ieee_nonfinite(c1) && !colless1_is_ieee_nonfinite(c2),
      "%s: nonfinite cfl (m1=%.3e m2=%.3e)", label, c1, c2
    );
    const double *v1 = (const double *)gkyl_array_cfetch(m1_vfs_ho, lin);
    for (int k = 0; k < 60; ++k) {
      TEST_CHECK_(
        !colless1_is_ieee_nonfinite(v1[k]), "%s: nonfinite m1_vfs[%d]=%.3e", label, k, v1[k]
      );
    }
    const double *r1 = (const double *)gkyl_array_cfetch(m1_rhs_ho, lin);
    const double *r2 = (const double *)gkyl_array_cfetch(m2_rhs_ho, lin);
    for (unsigned m = 0; m < pbasis.num_basis; ++m) {
      TEST_CHECK_(
        !colless1_is_ieee_nonfinite(r1[m]) && !colless1_is_ieee_nonfinite(r2[m]),
        "%s: nonfinite rhs[%u] (m1=%.3e m2=%.3e)", label, m, r1[m], r2[m]
      );
    }
  }

  const double *vfs_r = (const double *)gkyl_array_cfetch(m1_vfs_ho, lin_r);
  TEST_CHECK_(
    fabs(vfs_r[2] - exp_vfs2) <= 1e-12 * fabs(exp_vfs2),
    "%s: vx face flux[2] mismatch (exp=%.17g got=%.17g)", label, exp_vfs2, vfs_r[2]
  );

  const double *r1_l = (const double *)gkyl_array_cfetch(m1_rhs_ho, lin_l);
  const double *r2_l = (const double *)gkyl_array_cfetch(m2_rhs_ho, lin_l);
  const double *r1_r = (const double *)gkyl_array_cfetch(m1_rhs_ho, lin_r);
  const double *r2_r = (const double *)gkyl_array_cfetch(m2_rhs_ho, lin_r);
  TEST_CHECK_(
    fabs(r1_l[3] - exp_rhs3_l) <= 1e-12 * fabs(exp_rhs3_l) &&
      fabs(r2_l[3] - exp_rhs3_l) <= 1e-12 * fabs(exp_rhs3_l),
    "%s: cell0 rhs[3] mismatch (exp=%.17g m1=%.17g m2=%.17g)", label, exp_rhs3_l, r1_l[3], r2_l[3]
  );
  TEST_CHECK_(
    fabs(r1_r[3] - exp_rhs3_r) <= 1e-12 * fabs(exp_rhs3_r) &&
      fabs(r2_r[3] - exp_rhs3_r) <= 1e-12 * fabs(exp_rhs3_r),
    "%s: cell1 rhs[3] mismatch (exp=%.17g m1=%.17g m2=%.17g)", label, exp_rhs3_r, r1_r[3], r2_r[3]
  );
  if (exp_rhs0_l != 0.0) {
    TEST_CHECK_(
      fabs(r1_l[0] - exp_rhs0_l) <= 1e-12 * fabs(exp_rhs0_l) &&
        fabs(r2_l[0] - exp_rhs0_l) <= 1e-12 * fabs(exp_rhs0_l),
      "%s: cell0 rhs[0] mismatch (exp=%.17g m1=%.17g m2=%.17g)", label, exp_rhs0_l, r1_l[0], r2_l[0]
    );
  }
  if (exp_rhs0_r != 0.0) {
    TEST_CHECK_(
      fabs(r1_r[0] - exp_rhs0_r) <= 1e-12 * fabs(exp_rhs0_r) &&
        fabs(r2_r[0] - exp_rhs0_r) <= 1e-12 * fabs(exp_rhs0_r),
      "%s: cell1 rhs[0] mismatch (exp=%.17g m1=%.17g m2=%.17g)", label, exp_rhs0_r, r1_r[0], r2_r[0]
    );
  }

  char lbl[128];
  snprintf(lbl, sizeof(lbl), "%s:m1_vs_m2_rhs", label);
  compare_arrays_range(lbl, &prng, m1_rhs_ho, &prng, m2_rhs_ho, pbasis.num_basis, 1e-12);
  snprintf(lbl, sizeof(lbl), "%s:m1_vs_m2_cfl", label);
  compare_arrays_range(lbl, &prng, m1_cfl_ho, &prng, m2_cfl_ho, 1, 1e-12);

  gkyl_array_release(m2_cfl_ho);
  gkyl_array_release(m2_rhs_ho);
  gkyl_array_release(m1_cfl_ho);
  gkyl_array_release(m1_rhs_ho);
  gkyl_array_release(m1_vfs_ho);
  gkyl_array_release(m2_rhs_d);
  gkyl_array_release(m2_cfl_d);
  gkyl_array_release(m1_rhs_d);
  gkyl_array_release(m1_cfl_d);
  gkyl_array_release(m1_vfs_d);
  gkyl_array_release(fin_d);
  gkyl_array_release(fin_ho);
  gkyl_array_release(qmem_d);
  gkyl_array_release(qmem_ho);
  gkyl_array_release(hamil_d);
  gkyl_vlasov_velocity_map_release(vel_d);
  gkyl_vlasov_position_map_release(pos_d);
}

static void
test_colless_1x3v_p2_extreme_volume_scaling(void)
{
  const int cells1[4] = {1, 1, 1, 1};
  const int cells2[4] = {1, 2, 1, 1};
  const double dx[4] = {2.0, 2.0, 2.0, 2.0};
  const double z3[3] = {0.0, 0.0, 0.0};

  // 1a. large_f_conf_projection (1x3v/reproduce.py witness 1, pure volume):
  //     q[0] = 2^-100, f[0] = f[1] = 1.1e308 -> 0 nonfinite, matches direct stock
  //     vlasov_E_vol_1x3v_ser_p2 across all 48 modes (full stock hamil_vol hits
  //     (5.3033*1.1e308)*0 -> -nan even at h=0).
  {
    double q[18] = {0};
    double f[48] = {0};
    q[0] = ldexp(1.0, -100);
    f[0] = 1.1e308;
    f[1] = 1.1e308;
    const double exp_e = sqrt(1.5) * ldexp(1.0, -100) * 1.1e308;
    const int modes[2] = {2, 5};
    const double vals[2] = {exp_e, exp_e};
    run_1x3v_vol_scale_witness(
      "large_f_conf_projection", cells1, dx, q, z3, z3, f, false, 1, false, modes, vals, 2
    );
    // 1b. Same 1.1e308 input on a 2-cell vx grid (exercises eval_ho_lax_face_ortho
    //     cold scaling + add_conf_nodal_eb_vol_fast simultaneously; compares vel_flux_surf
    //     & cfl against stock CPU and M1 vs M2 across all 48 modes).
    run_1x3v_vol_scale_witness(
      "large_f_conf_projection_2cell_face", cells2, dx, q, z3, z3, f, false, 0, true, NULL, NULL, 0
    );
    // 1c. 2-cell full-stock control at f[0]=f[1]=3.0e307 where stock hamil_vol stays 0-NaN.
    f[0] = 3.0e307;
    f[1] = 3.0e307;
    run_1x3v_vol_scale_witness(
      "large_f_conf_projection_2cell_full_stock", cells2, dx, q, z3, z3, f, true, 0, false, NULL,
      NULL, 0
    );
  }

  // 2. B_h_product_overflow_before_small_f (1x3v/reproduce.py witness 2):
  //    h[2] = q[15] = 2^600, f[0] = 2^-600 -> 0 nonfinite, matches stock CPU B_vol!
  {
    double q[18] = {0};
    double f[48] = {0};
    q[15] = ldexp(1.0, 600);
    f[0] = ldexp(1.0, -600);
    const double hl[3] = {0.0, ldexp(1.0, 600), 0.0};
    const int modes[2] = {2, 5};
    const double vals[2] = {0.75 * ldexp(1.0, 600), 0.0};
    run_1x3v_vol_scale_witness(
      "B_h_product_overflow_before_small_f", cells1, dx, q, hl, z3, f, true, 2, false, modes, vals,
      2
    );
  }

  // 3. ordinary_B_control (1x3v/reproduce.py control, pure volume + 2-cell face):
  {
    double q[18] = {0};
    double f[48] = {0};
    q[15] = 0.7;
    f[0] = 1.0;
    const double hl[3] = {0.0, 1.3, 0.0};
    const int modes[2] = {2, 5};
    const double vals[2] = {0.75 * 1.3 * 0.7, 0.0};
    run_1x3v_vol_scale_witness(
      "ordinary_B_control", cells1, dx, q, hl, z3, f, true, 2, false, modes, vals, 2
    );
    run_1x3v_vol_scale_witness(
      "ordinary_B_control_2cell", cells2, dx, q, hl, z3, f, true, 0, false, NULL, NULL, 0
    );
  }

  // 4. Combined E+B extreme scale: tiny E + huge linear & quadratic B*h + tiny f (matches CPU).
  {
    double q[18] = {0};
    double f[48] = {0};
    q[0] = ldexp(1.0, -100);
    q[15] = ldexp(1.0, 600);
    f[0] = ldexp(1.0, -600);
    f[3] = ldexp(1.0, -600);
    const double hl[3] = {0.0, ldexp(1.0, 600), 0.0};
    const double hq[3] = {0.0, ldexp(1.0, 600), 0.0};
    run_1x3v_vol_scale_witness(
      "combined_tinyE_hugeBh_smallf", cells1, dx, q, hl, hq, f, true, 0, false, NULL, NULL, 0
    );
  }

  // 5. Orthogonal h_i span (1100 binary exponents: h[1]=2^-500, h[2]=2^600, Bz=2^600, f[0]=2^-400):
  //    proves zero cross-component zeroing on rhs[3] while rhs[2] avoids B*h overflow.
  {
    double q[18] = {0};
    double f[48] = {0};
    q[15] = ldexp(1.0, 600);
    f[0] = ldexp(1.0, -400);
    const double hl[3] = {ldexp(1.0, -500), ldexp(1.0, 600), 0.0};
    const int modes[2] = {2, 3};
    const double vals[2] = {0.75 * ldexp(1.0, 800), -0.75 * ldexp(1.0, -300)};
    run_1x3v_vol_scale_witness(
      "orthogonal_h_span_1100exp", cells1, dx, q, hl, z3, f, true, 2, false, modes, vals, 2
    );
  }

  // 6. Wide-span f (1523 binary exponents: f[0]=f[1]=1.1e308, f[3]=2^-500, q[0]=2^-100):
  //    proves per-velocity-mode f scaling preserves small velocity modes without underflow,
  //    matching direct stock vlasov_E_vol_1x3v_ser_p2 across all 48 modes.
  {
    double q[18] = {0};
    double f[48] = {0};
    q[0] = ldexp(1.0, -100);
    f[0] = 1.1e308;
    f[1] = 1.1e308;
    f[3] = ldexp(1.0, -500);
    const double exp_hi = sqrt(1.5) * ldexp(1.0, -100) * 1.1e308;
    const double exp_lo = sqrt(1.5) * ldexp(1.0, -600);
    const int modes[3] = {2, 5, 7};
    const double vals[3] = {exp_hi, exp_hi, exp_lo};
    run_1x3v_vol_scale_witness(
      "wide_span_f_E_vol_1523exp", cells1, dx, q, z3, z3, f, false, 1, false, modes, vals, 3
    );
  }

  // 7. Huge cancelling B*h terms (+2^1200 - 2^1200 = 0) revealing tiny E (2^-100) * f (2^-100):
  {
    double q[18] = {0};
    double f[48] = {0};
    q[0] = ldexp(1.0, -100);
    q[12] = ldexp(1.0, 600);
    q[15] = ldexp(1.0, 600);
    f[0] = ldexp(1.0, -100);
    const double hl[3] = {0.0, ldexp(1.0, 600), ldexp(1.0, 600)};
    const int modes[1] = {2};
    const double vals[1] = {sqrt(1.5) * ldexp(1.0, -200)};
    run_1x3v_vol_scale_witness(
      "huge_B_cancel_revealing_tiny_E", cells1, dx, q, hl, z3, f, false, 0, false, modes, vals, 1
    );
  }

  // 8. F-3a: 2-mode near-DBL_MAX Bz overflowing GL4 node q=3 (+Inf in em_nodal) with small f:
  //    Bz[0]=Bz[1]=1.1e308, h[2]=1, f[0]=2^-100 -> 0 nonfinite, exact match to full stock CPU
  //    and direct vlasov_Bz_hamil_vel_sparse_vol_1x3v_ser_p2 across all 48 modes.
  {
    double q[18] = {0};
    double f[48] = {0};
    q[15] = 1.1e308;
    q[16] = 1.1e308;
    f[0] = ldexp(1.0, -100);
    const double hl[3] = {0.0, 1.0, 0.0};
    const double exp_b = 0.75 * 1.1e308 * ldexp(1.0, -100);
    const int modes[2] = {2, 5};
    const double vals[2] = {exp_b, exp_b};
    run_1x3v_vol_scale_witness(
      "B_2mode_1p1e308_small_f", cells1, dx, q, hl, z3, f, true, 2, false, modes, vals, 2
    );
  }

  // 9. F-3b: 3-mode near-DBL_MAX Bz overflowing GL4 node q=3 with small f:
  //    Bz[0]=Bz[1]=Bz[2]=7.0e307, h[2]=1, f[0]=2^-100 -> 0 nonfinite, exact match to full stock
  //    CPU and direct vlasov_Bz_hamil_vel_sparse_vol_1x3v_ser_p2 across all 48 modes.
  {
    double q[18] = {0};
    double f[48] = {0};
    q[15] = 7.0e307;
    q[16] = 7.0e307;
    q[17] = 7.0e307;
    f[0] = ldexp(1.0, -100);
    const double hl[3] = {0.0, 1.0, 0.0};
    const double exp_b = 0.75 * 7.0e307 * ldexp(1.0, -100);
    const int modes[3] = {2, 5, 19};
    const double vals[3] = {exp_b, exp_b, exp_b};
    run_1x3v_vol_scale_witness(
      "B_3mode_7e307_small_f", cells1, dx, q, hl, z3, f, true, 2, false, modes, vals, 3
    );
  }

  // 10. F-3c: 2-mode & 3-mode near-DBL_MAX Ex overflowing GL4 node q=3 with small f:
  //     Ex[0]=Ex[1]=1.1e308 (and Ex[0]=Ex[1]=Ex[2]=7.0e307), f[0]=2^-100 -> 0 nonfinite across
  //     all 48 modes in M1 & M2, matching direct stock vlasov_E_vol_1x3v_ser_p2 on all finite
  //     stock modes and exact analytical values.
  {
    double q[18] = {0};
    double f[48] = {0};
    q[0] = 1.1e308;
    q[1] = 1.1e308;
    f[0] = ldexp(1.0, -100);
    const double exp_e2 = sqrt(1.5) * 1.1e308 * ldexp(1.0, -100);
    const int modes2[2] = {2, 5};
    const double vals2[2] = {exp_e2, exp_e2};
    run_1x3v_vol_scale_witness(
      "E_2mode_1p1e308_small_f", cells1, dx, q, z3, z3, f, false, 3, false, modes2, vals2, 2
    );

    q[0] = 7.0e307;
    q[1] = 7.0e307;
    q[2] = 7.0e307;
    const double exp_e3 = sqrt(1.5) * 7.0e307 * ldexp(1.0, -100);
    const int modes3[3] = {2, 5, 19};
    const double vals3[3] = {exp_e3, exp_e3, exp_e3};
    run_1x3v_vol_scale_witness(
      "E_3mode_7e307_small_f", cells1, dx, q, z3, z3, f, false, 3, false, modes3, vals3, 3
    );
  }

  // 11. F-7: Pure-E (!has_B_dir) velocity face transverse mode independence under wide-span f
  //     ({1,2,1,1} vx grid, Ex[0]=1, f[0]=2^900, f[3]=2^-400; plus clean-upwind asymmetric):
  //     proves per-b scaling preserves exact flux[2]=7.904895e-121 and rhs[3] with M1 == M2.
  {
    const double exp_vfs2 = 0.5 * sqrt(50.0 / 3.0) * ldexp(1.0, -400);
    const double exp_rhs3 = (0.5 / sqrt(2.0)) * ldexp(1.0, -400);
    const double exp_rhs0 = (0.5 / sqrt(2.0)) * ldexp(1.0, 900);

    double f_sym[48] = {0};
    f_sym[0] = ldexp(1.0, 900);
    f_sym[3] = ldexp(1.0, -400);
    run_1x3v_pure_e_wide_face_witness(
      "pure_E_face_wide_f_900_m400", f_sym, f_sym, exp_vfs2, -exp_rhs0, exp_rhs0, -exp_rhs3,
      exp_rhs3
    );

    double f_l[48] = {0};
    double f_r[48] = {0};
    f_l[3] = ldexp(1.0, -400);
    f_r[0] = ldexp(1.0, 900);
    run_1x3v_pure_e_wide_face_witness(
      "pure_E_face_clean_upwind_900_m400", f_l, f_r, exp_vfs2, 0.0, 0.0, -exp_rhs3, exp_rhs3
    );
  }

  // 12. Exact REVIEW.md positive-distribution E+B volume cancellation sweep:
  //     f[0]=4, f[2]=f[3]=1, q[0]=1 (Ex0), q[15]=1 (Bz0), h[1]=h[2]=2^p for
  //     p in {0, 12, 24, 48, 54, 60, 200, 600}. The two Bz terms cancel exactly in rhs[7],
  //     leaving Ex_vol = sqrt(1.5). Verifies mode 7 vs sqrt(1.5) in M1, M2, and stock CPU,
  //     plus all 48 modes vs direct stock hamil_vol + E_vol + Bz_vol.
  {
    const int powers[8] = {0, 12, 24, 48, 54, 60, 200, 600};
    for (int i = 0; i < 8; ++i) {
      double q[18] = {0};
      double f[48] = {0};
      q[0] = 1.0;
      q[15] = 1.0;
      f[0] = 4.0;
      f[2] = 1.0;
      f[3] = 1.0;
      const double hp = ldexp(1.0, powers[i]);
      const double hl[3] = {hp, hp, 0.0};
      char label[64];
      snprintf(label, sizeof(label), "review_cancel_exp%d", powers[i]);
      const int modes[1] = {7};
      const double vals[1] = {sqrt(1.5)};
      run_1x3v_vol_scale_witness(label, cells1, dx, q, hl, z3, f, true, 4, false, modes, vals, 1);
    }
    // Non-power-of-2 hot & cold cancellation guard (verifies non-contracted mul/add in FAST).
    const int np2_powers[2] = {60, 600};
    for (int i = 0; i < 2; ++i) {
      double q[18] = {0};
      double f[48] = {0};
      q[0] = 1.0;
      q[15] = 1.0;
      f[0] = 4.0;
      f[2] = 1.3;
      f[3] = 1.3;
      const double hp = 1.7 * ldexp(1.0, np2_powers[i]);
      const double hl[3] = {hp, hp, 0.0};
      char label[64];
      snprintf(label, sizeof(label), "review_cancel_nonpow2_exp%d", np2_powers[i]);
      const int modes[1] = {7};
      const double vals[1] = {1.3 * sqrt(1.5)};
      run_1x3v_vol_scale_witness(label, cells1, dx, q, hl, z3, f, true, 4, false, modes, vals, 1);
    }
  }

  // 13. Cross-B cancellation (hot p=60 and cold p=600): huge cancelling Bz (h1=h2=2^p) must not
  //     wipe out O(1) Bx=0.5, By=1.0 (h3=1) contribution to rhs[7] = +0.375 - 0.75 = -0.375.
  {
    const int powers[2] = {60, 600};
    for (int i = 0; i < 2; ++i) {
      double q[18] = {0};
      double f[48] = {0};
      q[9] = 0.5;
      q[12] = 1.0;
      q[15] = 1.0;
      f[0] = 4.0;
      f[2] = 1.0;
      f[3] = 1.0;
      const double hp = ldexp(1.0, powers[i]);
      const double hl[3] = {hp, hp, 1.0};
      char label[64];
      snprintf(label, sizeof(label), "cross_B_cancel_exp%d", powers[i]);
      const int modes[1] = {7};
      const double vals[1] = {-0.375};
      run_1x3v_vol_scale_witness(label, cells1, dx, q, hl, z3, f, true, 4, false, modes, vals, 1);
    }
  }

  // 14. 1x3v wide-span E field (q[0]=1, q[1]=1e-18 hot; q[0]=2^800, q[1]=2^-760 cold) and
  //     wide-span same-u distribution (f[0]=2^1000, f[1]=2^-1000 cold) under both E and B:
  //     proves pure-modal 3x3 contraction preserves both large and small modes with zero
  //     quadrature rounding or P0->P2 leakage in both M1 and M2.
  {
    // 14a. Hot-band wide-span E: q[0]=1, q[1]=1e-18, f[0]=1 -> rhs[2]=sqrt(1.5),
    //      rhs[5]=sqrt(1.5)*1e-18, rhs[19]=0 exact.
    {
      double q[18] = {0};
      double f[48] = {0};
      q[0] = 1.0;
      q[1] = 1e-18;
      f[0] = 1.0;
      const int modes[3] = {2, 5, 19};
      const double vals[3] = {sqrt(1.5), sqrt(1.5) * 1e-18, 0.0};
      run_1x3v_vol_scale_witness(
        "wide_span_E_1_1e_m18", cells1, dx, q, z3, z3, f, true, 4, false, modes, vals, 3
      );
    }
    // 14b. Cold-band wide-span E: q[0]=2^800, q[1]=2^-760, f[0]=1 -> rhs[2]=sqrt(1.5)*2^800,
    //      rhs[5]=sqrt(1.5)*2^-760, rhs[19]=0 exact.
    {
      double q[18] = {0};
      double f[48] = {0};
      q[0] = ldexp(1.0, 800);
      q[1] = ldexp(1.0, -760);
      f[0] = 1.0;
      const int modes[3] = {2, 5, 19};
      const double vals[3] = {sqrt(1.5) * ldexp(1.0, 800), sqrt(1.5) * ldexp(1.0, -760), 0.0};
      run_1x3v_vol_scale_witness(
        "wide_span_E_2p800_2m760", cells1, dx, q, z3, z3, f, true, 4, false, modes, vals, 3
      );
    }
    // 14c. Cold-band wide-span same-u distribution under E: q[0]=2, f[0]=2^1000, f[1]=2^-1000
    //      -> rhs[2]=sqrt(1.5)*2^1001, rhs[5]=sqrt(1.5)*2^-999, rhs[19]=0 exact.
    {
      double q[18] = {0};
      double f[48] = {0};
      q[0] = 2.0;
      f[0] = ldexp(1.0, 1000);
      f[1] = ldexp(1.0, -1000);
      const int modes[3] = {2, 5, 19};
      const double vals[3] = {sqrt(1.5) * ldexp(1.0, 1001), sqrt(1.5) * ldexp(1.0, -999), 0.0};
      run_1x3v_vol_scale_witness(
        "wide_span_same_u_f_2p1000_2m1000", cells1, dx, q, z3, z3, f, true, 4, false, modes, vals, 3
      );
    }
    // 14d. Cold-band wide-span B and same-u distribution under B:
    //      q[15]=2^800, q[16]=2^-760, h[2]=1, f[0]=1 -> rhs[2]=0.75*2^800, rhs[5]=0.75*2^-760.
    {
      double q[18] = {0};
      double f[48] = {0};
      q[15] = ldexp(1.0, 800);
      q[16] = ldexp(1.0, -760);
      f[0] = 1.0;
      const double hl[3] = {0.0, 1.0, 0.0};
      const int modes[3] = {2, 5, 19};
      const double vals[3] = {0.75 * ldexp(1.0, 800), 0.75 * ldexp(1.0, -760), 0.0};
      run_1x3v_vol_scale_witness(
        "wide_span_B_2p800_2m760", cells1, dx, q, hl, z3, f, true, 4, false, modes, vals, 3
      );
    }
    {
      double q[18] = {0};
      double f[48] = {0};
      q[15] = 2.0;
      f[0] = ldexp(1.0, 1000);
      f[1] = ldexp(1.0, -1000);
      const double hl[3] = {0.0, 1.0, 0.0};
      const int modes[3] = {2, 5, 19};
      const double vals[3] = {0.75 * ldexp(1.0, 1001), 0.75 * ldexp(1.0, -999), 0.0};
      run_1x3v_vol_scale_witness(
        "wide_span_same_u_f_B_2p1000_2m1000", cells1, dx, q, hl, z3, f, true, 4, false, modes, vals,
        3
      );
    }
  }
}

#endif // GKYL_HAVE_CUDA

TEST_LIST = {
#ifdef GKYL_HAVE_CUDA
  {"colless_1x3v_p2_supported_gate", test_colless_1x3v_p2_supported_gate},
  {"colless_1x3v_p2_smooth_em", test_colless_1x3v_p2_smooth_em},
  {"colless_1x3v_p2_nonzero_random_em", test_colless_1x3v_p2_nonzero_random_em},
  {"colless_1x3v_p2_B_zero_fast_path", test_colless_1x3v_p2_B_zero_fast_path},
  {"colless_1x3v_p2_packed_and_skip_thresh", test_colless_1x3v_p2_packed_and_skip_thresh},
  {"colless_1x3v_p2_fused_edge_tiles_and_m1i", test_colless_1x3v_p2_fused_edge_tiles_and_m1i},
  {"colless_1x3v_p2_nx1_zero_flux_edges", test_colless_1x3v_p2_nx1_zero_flux_edges},
  {"colless_1x3v_p2_nv1_and_nan_b", test_colless_1x3v_p2_nv1_and_nan_b},
  {"colless_1x3v_p2_skip_thresh_1ulp_boundary", test_colless_1x3v_p2_skip_thresh_1ulp_boundary},
  {"colless_1x3v_p2_extreme_face_arithmetic", test_colless_1x3v_p2_extreme_face_arithmetic},
  {"colless_1x3v_p2_nov28_arithmetic_witnesses", test_colless_1x3v_p2_nov28_arithmetic_witnesses},
  {"colless_1x3v_p2_extreme_volume_scaling", test_colless_1x3v_p2_extreme_volume_scaling},
#endif
  {NULL, NULL}
};
