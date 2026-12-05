// Wave 2 Track E2: 3x3v serendipity p=1 non-RDC collisionless Vlasov fast path
// (vlasov/zero/dg_vlasov_colless_3x3v_p1_cu.cu) vs stock dg_vlasov + hyper_dg.
//
// The fast path is GPU-only, so all test bodies live under GKYL_HAVE_CUDA while
// TEST_LIST stays visible to a CPU-only `gcc -fsyntax-only`.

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
#include <gkyl_dg_vlasov_colless_3x3v_p1_priv.h>
#include <gkyl_dg_vlasov_vel_flux_surf.h>
#include <gkyl_hyper_dg.h>
#include <gkyl_null_comm.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
#include <gkyl_vlasov_position_map.h>
#include <gkyl_vlasov_priv.h>
#include <gkyl_vlasov_velocity_map.h>

#include "gkyl_unit_array_compare_priv.h"

#ifdef GKYL_HAVE_CUDA

static uint64_t
e2_splitmix64(uint64_t *state)
{
  uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static double
e2_rand_sym(uint64_t *state)
{
  uint64_t r = e2_splitmix64(state) >> 11;
  return 2.0 * ((double)r * (1.0 / 9007199254740992.0)) - 1.0;
}

static int
e2_wrap(int idx, int lower, int n)
{
  int w = (idx - lower) % n;
  return lower + (w < 0 ? w + n : w);
}

static void
e2_nonid_map(double t, const double *xn, double *fout, void *ctx)
{
  (void)t;
  (void)ctx;
  fout[0] = xn[0] + 0.05 * xn[0] * xn[0];
}

struct e2_case {
  const char *name;
  bool has_B;
  bool overwrite_rhs;
  double skip;
  bool empty;
  bool inverted_empty;
};

// Compare fast-path rhs/cfl (host copy) against a stock oracle (host) over the
// full extended range, requiring the interior to match and ghosts untouched.
static void
e2_check(const char *label, const struct gkyl_array *ref, const struct gkyl_array *got,
  const struct gkyl_range *ext, const struct gkyl_range *upd, double tol)
{
  struct gkyl_unit_array_diff d = gkyl_unit_array_compare(ref, got, ext, upd);
  TEST_CHECK_(
    gkyl_unit_array_diff_ok(&d, tol),
    "%s: rel_l2=%.3e max_abs=%.3e ref_max=%.3e nonfinite=%ld outside=%ld worst_mode=%d",
    label, d.rel_l2, d.max_abs, d.ref_max, d.nonfinite, d.changed_outside, d.worst_mode
  );
}

static void
e2_run_case(const struct e2_case *cfg)
{
  const int cdim = 3, vdim = 3, pdim = 6;
  const int NM = 64;

  struct gkyl_basis cbasis, vbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 1);
  gkyl_cart_modal_serendip(&vbasis, vdim, 1);
  gkyl_cart_modal_serendip(&pbasis, pdim, 1);
  TEST_CHECK(cbasis.num_basis == 8 && vbasis.num_basis == 8 && pbasis.num_basis == NM);

  // Use 3 cells per velocity axis so interior velocity faces and 3-cell
  // skip-cell logic execute in addition to lower/upper zero-flux velocity faces.
  int ccells[3] = {2, 2, 2}, cghost[3] = {1, 1, 1};
  int vcells[3] = {3, 3, 3}, vghost[3] = {0, 0, 0};
  int pcells[6] = {2, 2, 2, 3, 3, 3}, pghost[6] = {1, 1, 1, 0, 0, 0};
  double clower[3] = {0.0, 0.0, 0.0}, cupper[3] = {1.0, 1.0, 1.0};
  double vlower[3] = {-3.0, -3.0, -3.0}, vupper[3] = {3.0, 3.0, 3.0};
  double plower[6] = {0.0, 0.0, 0.0, -3.0, -3.0, -3.0};
  double pupper[6] = {1.0, 1.0, 1.0, 3.0, 3.0, 3.0};

  struct gkyl_rect_grid cgrid, vgrid, pgrid;
  struct gkyl_range crng, crng_ext, vrng, vrng_ext, prng, prng_ext;
  gkyl_rect_grid_init(&cgrid, cdim, clower, cupper, ccells);
  gkyl_rect_grid_init(&vgrid, vdim, vlower, vupper, vcells);
  gkyl_rect_grid_init(&pgrid, pdim, plower, pupper, pcells);
  gkyl_create_grid_ranges(&cgrid, cghost, &crng_ext, &crng);
  gkyl_create_grid_ranges(&vgrid, vghost, &vrng_ext, &vrng);
  gkyl_create_grid_ranges(&pgrid, pghost, &prng_ext, &prng);

  struct gkyl_vlasov_position_map_inp pmap_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_velocity_map_inp vmap_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_position_map *pos_ho =
    gkyl_vlasov_position_map_new(&cgrid, &crng, &crng_ext, &cbasis, pmap_inp, false);
  struct gkyl_vlasov_position_map *pos_d =
    gkyl_vlasov_position_map_new(&cgrid, &crng, &crng_ext, &cbasis, pmap_inp, true);
  struct gkyl_vlasov_velocity_map *vel_ho =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_inp, false, false);
  struct gkyl_vlasov_velocity_map *vel_d =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_inp, false, true);

  struct gkyl_array *hamil_ho = mkarr(false, vbasis.num_basis, vrng.volume);
  struct gkyl_array *ginv_ho = mkarr(false, vbasis.num_basis, vrng.volume);
  gkyl_dg_vlasov_calc_hamil(
    &vgrid, &vbasis, &vrng, GKYL_MODEL_DEFAULT, vel_ho, hamil_ho, ginv_ho, false
  );
  struct gkyl_array *hamil_d = mkarr(true, hamil_ho->ncomp, hamil_ho->size);
  gkyl_array_copy(hamil_d, hamil_ho);

  uint64_t rng = 0xE2E2E2E2ULL ^ ((uint64_t)(cfg->has_B ? 1 : 0) << 8) ^
    ((uint64_t)(cfg->overwrite_rhs ? 1 : 0) << 16) ^ (uint64_t)(cfg->skip * 1000.0);

  // qmem: 8 components (Ex,Ey,Ez,Bx,By,Bz,phi? ...) x 8 conf modes.
  struct gkyl_array *qmem_ho = mkarr(false, 8 * cbasis.num_basis, crng_ext.volume);
  gkyl_array_clear(qmem_ho, 0.0);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &crng_ext);
  while (gkyl_range_iter_next(&iter)) {
    long cid = gkyl_range_idx(&crng_ext, iter.idx);
    double *qm = (double *)gkyl_array_fetch(qmem_ho, cid);
    double xc[3];
    gkyl_rect_grid_cell_center(&cgrid, iter.idx, xc);
    for (int comp = 0; comp < 6; ++comp) {
      for (int m = 0; m < (int)cbasis.num_basis; ++m) {
        qm[comp * cbasis.num_basis + m] = (0.2 + 0.07 * comp) *
          sin(1.1 * (comp + 1) * xc[0] + 0.7 * xc[1] - 0.5 * xc[2] + 0.3 * m);
      }
    }
  }
  struct gkyl_array *qmem_d = mkarr(true, qmem_ho->ncomp, qmem_ho->size);
  gkyl_array_copy(qmem_d, qmem_ho);

  struct gkyl_array *fin_ho = mkarr(false, pbasis.num_basis, prng_ext.volume);
  gkyl_array_clear(fin_ho, 0.0);
  gkyl_range_iter_init(&iter, &prng);
  while (gkyl_range_iter_next(&iter)) {
    long pid = gkyl_range_idx(&prng, iter.idx);
    double *fp = (double *)gkyl_array_fetch(fin_ho, pid);
    bool tiny = cfg->skip > 0.0 && iter.idx[0] == prng.lower[0] &&
      iter.idx[1] == prng.lower[1] && iter.idx[4] == prng.lower[4];
    if (tiny) {
      fp[0] = 0.1 * cfg->skip;
      for (int m = 1; m < NM; ++m)
        fp[m] = 1.0e-3 * e2_rand_sym(&rng);
    } else {
      for (int m = 0; m < NM; ++m)
        fp[m] = 0.2 * e2_rand_sym(&rng) + 0.03 * (m + 1);
      fp[0] = (fp[0] >= 0.0 ? 0.8 : -0.8) + 0.2 * fp[0];
    }
  }
  // Populate periodic configuration-space ghost cells from the interior.
  gkyl_range_iter_init(&iter, &prng_ext);
  while (gkyl_range_iter_next(&iter)) {
    if (gkyl_range_contains_idx(&prng, iter.idx))
      continue;
    int src[6];
    for (int d = 0; d < pdim; ++d) {
      src[d] = d < cdim ?
        e2_wrap(iter.idx[d], prng.lower[d], prng.upper[d] - prng.lower[d] + 1) : iter.idx[d];
    }
    long dst_lin = gkyl_range_idx(&prng_ext, iter.idx);
    long src_lin = gkyl_range_idx(&prng, src);
    memcpy(gkyl_array_fetch(fin_ho, dst_lin), gkyl_array_cfetch(fin_ho, src_lin),
      sizeof(double) * (size_t)NM);
  }
  struct gkyl_array *fin_d = mkarr(true, fin_ho->ncomp, fin_ho->size);
  gkyl_array_copy(fin_d, fin_ho);

  const double sentinel = 777.25;
  struct gkyl_array *init_rhs = mkarr(false, NM, prng_ext.volume);
  struct gkyl_array *init_rhs_fast = mkarr(false, NM, prng_ext.volume);
  struct gkyl_array *init_cfl = mkarr(false, 1, prng_ext.volume);
  gkyl_array_clear(init_rhs, sentinel);
  gkyl_array_clear(init_rhs_fast, sentinel);
  gkyl_array_clear(init_cfl, sentinel);
  gkyl_range_iter_init(&iter, &prng);
  while (gkyl_range_iter_next(&iter)) {
    long pid = gkyl_range_idx(&prng, iter.idx);
    double *rp = (double *)gkyl_array_fetch(init_rhs, pid);
    double *rpf = (double *)gkyl_array_fetch(init_rhs_fast, pid);
    double *cp = (double *)gkyl_array_fetch(init_cfl, pid);
    cp[0] = 1.25 + 0.5 * fabs(e2_rand_sym(&rng));
    if (cfg->overwrite_rhs) {
      // Stock hyper_dg accumulates, so ref starts from 0 while fast starts
      // from non-zero garbage to prove overwrite_rhs truly overwrites.
      memset(rp, 0, sizeof(double) * (size_t)NM);
      for (int m = 0; m < NM; ++m)
        rpf[m] = -999.5 + 1.7 * m;
    } else {
      for (int m = 0; m < NM; ++m) {
        double v = 3.0 * e2_rand_sym(&rng);
        rp[m] = v;
        rpf[m] = v;
      }
    }
  }

  int zf[2 * GKYL_MAX_DIM] = {0};
  zf[3] = zf[4] = zf[5] = 1;
  zf[9] = zf[10] = zf[11] = 1;

  struct gkyl_array *pt_conf_ho = mkarr(false, 18 * cbasis.num_basis, crng_ext.volume);
  struct gkyl_array *pot_tot_ho = mkarr(false, 4 * cbasis.num_basis, crng_ext.volume);
  struct gkyl_array *rad_ho = mkarr(false, vdim * vbasis.num_basis, vrng.volume);
  gkyl_array_clear(pt_conf_ho, 0.0);
  gkyl_array_clear(pot_tot_ho, 0.0);
  gkyl_array_clear(rad_ho, 0.0);
  struct gkyl_array *pt_conf_d = mkarr(true, pt_conf_ho->ncomp, pt_conf_ho->size);
  struct gkyl_array *pot_tot_d = mkarr(true, pot_tot_ho->ncomp, pot_tot_ho->size);
  struct gkyl_array *rad_d = mkarr(true, rad_ho->ncomp, rad_ho->size);
  gkyl_array_copy(pt_conf_d, pt_conf_ho);
  gkyl_array_copy(pot_tot_d, pot_tot_ho);
  gkyl_array_copy(rad_d, rad_ho);

  struct gkyl_dg_vlasov_vel_flux_surf_inp vfs_inp_d = {
    .phase_grid = &pgrid,
    .conf_basis = &cbasis,
    .phase_basis = &pbasis,
    .hamil_range = &vrng,
    .vel_map = vel_d,
    .pos_map = pos_d,
    .skip_cell_thresh = cfg->skip,
    .model_id = GKYL_MODEL_DEFAULT,
    .hamil_id = GKYL_HAMIL_VEL_SPARSE,
    .has_E = true,
    .has_phi = false,
    .has_B = cfg->has_B,
    .has_rad = false,
    .use_lo = false,
    .use_gpu = true,
  };
  struct gkyl_dg_vlasov_vel_flux_surf *vfs_d = gkyl_dg_vlasov_vel_flux_surf_inew(&vfs_inp_d);
  int nsurf = gkyl_dg_vlasov_vel_flux_surf_num_surf_basis(vfs_d);
  struct gkyl_array *vf_d = mkarr(true, vdim * nsurf, prng_ext.volume);
  gkyl_array_clear(vf_d, 0.0);

  if (cfg->empty) {
    int lo[6], up[6];
    for (int d = 0; d < pdim; ++d) {
      if (cfg->inverted_empty) {
        // lower={1,...}, upper={-1,...}: stock volume==0, product of (up-lo+1)
        // would be (-1)^6 == +1 if not guarded by volume/axis checks.
        lo[d] = 1;
        up[d] = -1;
      } else {
        lo[d] = prng.lower[d];
        up[d] = prng.lower[d] - 1;
      }
    }
    struct gkyl_range empty;
    gkyl_range_init(&empty, pdim, lo, up);

    struct gkyl_array *rhs_d = mkarr(true, NM, prng_ext.volume);
    struct gkyl_array *cfl_d = mkarr(true, 1, prng_ext.volume);
    struct gkyl_array *rhs_res = mkarr(false, NM, prng_ext.volume);
    struct gkyl_array *cfl_res = mkarr(false, 1, prng_ext.volume);
    gkyl_array_copy(rhs_d, init_rhs_fast);
    gkyl_array_copy(cfl_d, init_cfl);

    struct gkyl_dg_vlasov_colless_3x3v_p1_inp inp = {
      .phase_grid = &pgrid,
      .conf_range = &crng,
      .hamil_range = &vrng,
      .phase_range = &empty,
      .hamil = hamil_d,
      .qmem = qmem_d,
      .skip_cell_thresh = 0.0,
      .has_E = true,
      .has_B = cfg->has_B,
      .overwrite_rhs = true,
    };
    memcpy(inp.zero_flux_flags, zf, sizeof(zf));
    gkyl_dg_vlasov_colless_3x3v_p1_advance_cu(&inp, fin_d, 0, cfl_d, rhs_d);
    gkyl_array_copy(rhs_res, rhs_d);
    gkyl_array_copy(cfl_res, cfl_d);
    e2_check("empty rhs no-op", init_rhs_fast, rhs_res, &prng_ext, &prng, 1e-14);
    e2_check("empty cfl no-op", init_cfl, cfl_res, &prng_ext, &prng, 1e-14);

    gkyl_array_release(cfl_res);
    gkyl_array_release(rhs_res);
    gkyl_array_release(cfl_d);
    gkyl_array_release(rhs_d);
    gkyl_array_release(vf_d);
    gkyl_dg_vlasov_vel_flux_surf_release(vfs_d);
    gkyl_array_release(rad_d);
    gkyl_array_release(pot_tot_d);
    gkyl_array_release(pt_conf_d);
    gkyl_array_release(rad_ho);
    gkyl_array_release(pot_tot_ho);
    gkyl_array_release(pt_conf_ho);
    gkyl_array_release(init_cfl);
    gkyl_array_release(init_rhs_fast);
    gkyl_array_release(init_rhs);
    gkyl_array_release(fin_d);
    gkyl_array_release(fin_ho);
    gkyl_array_release(qmem_d);
    gkyl_array_release(qmem_ho);
    gkyl_array_release(hamil_d);
    gkyl_array_release(ginv_ho);
    gkyl_array_release(hamil_ho);
    gkyl_vlasov_velocity_map_release(vel_d);
    gkyl_vlasov_velocity_map_release(vel_ho);
    gkyl_vlasov_position_map_release(pos_d);
    gkyl_vlasov_position_map_release(pos_ho);
    return;
  }

  // ---- Stock GPU reference (real vel_flux_surf + hyper_dg) ----
  struct gkyl_array *cfl_sgpu_d = mkarr(true, 1, prng_ext.volume);
  struct gkyl_array *rhs_sgpu_d = mkarr(true, NM, prng_ext.volume);
  gkyl_array_copy(cfl_sgpu_d, init_cfl);
  gkyl_array_copy(rhs_sgpu_d, init_rhs);
  gkyl_dg_vlasov_vel_flux_surf_advance(
    vfs_d, &crng, &prng, pt_conf_d, hamil_d, qmem_d, pot_tot_d, rad_d, fin_d, cfl_sgpu_d, vf_d
  );

  struct gkyl_dg_vlasov_colless_3x3v_p1_inp finp = {
    .phase_grid = &pgrid,
    .conf_range = &crng,
    .hamil_range = &vrng,
    .phase_range = &prng,
    .hamil = hamil_d,
    .qmem = qmem_d,
    .skip_cell_thresh = cfg->skip,
    .has_E = true,
    .has_B = cfg->has_B,
    .overwrite_rhs = cfg->overwrite_rhs,
    // Fused mode: the pass accumulates conf-space AND velocity-space CFL.
    .overwrite_cflrate = false,
  };
  memcpy(finp.zero_flux_flags, zf, sizeof(zf));

  struct gkyl_dg_vlasov_inp eqn_inp_d = {
    .conf_basis = &cbasis,
    .phase_basis = &pbasis,
    .conf_range = &crng,
    .hamil_range = &vrng,
    .phase_range = &prng,
    .vel_map = vel_d,
    .pos_map = pos_d,
    .skip_cell_thresh = cfg->skip,
    .model_id = GKYL_MODEL_DEFAULT,
    .hamil_id = GKYL_HAMIL_VEL_SPARSE,
    .has_E = true,
    .has_phi = false,
    .has_B = cfg->has_B,
    .has_rad = false,
    .poisson_tensor_conf = pt_conf_d,
    .hamil = hamil_d,
    .qmem = qmem_d,
    .pot_tot = pot_tot_d,
    .vel_flux_surf = vf_d,
    .f_no_J = 0,
    .rad = rad_d,
    .use_lo = false,
    .use_gpu = true,
  };
  struct gkyl_dg_eqn *eqn_d = gkyl_dg_vlasov_inew(&eqn_inp_d);
  int up_dirs[GKYL_MAX_DIM] = {0, 1, 2, 3, 4, 5};
  struct gkyl_hyper_dg *hdg_d =
    gkyl_hyper_dg_new(&pgrid, &pbasis, eqn_d, pdim, up_dirs, zf, 1, true);
  gkyl_hyper_dg_advance(hdg_d, &prng, fin_d, cfl_sgpu_d, rhs_sgpu_d);

  struct gkyl_array *rhs_sgpu = mkarr(false, NM, prng_ext.volume);
  struct gkyl_array *cfl_sgpu = mkarr(false, 1, prng_ext.volume);
  gkyl_array_copy(rhs_sgpu, rhs_sgpu_d);
  gkyl_array_copy(cfl_sgpu, cfl_sgpu_d);

  // ---- Fast non-RDC GPU path (fused velocity surfaces, vel_flux_surf == NULL) ----
  // The fused pass starts from the same cflrate base as the stock velocity-flux
  // updater (both accumulate) and must reproduce the full stock cflrate.
  struct gkyl_array *cfl_fast_d = mkarr(true, 1, prng_ext.volume);
  gkyl_array_copy(cfl_fast_d, init_cfl);

  struct gkyl_array *rhs_fast_d = mkarr(true, NM, prng_ext.volume);
  gkyl_array_copy(rhs_fast_d, init_rhs_fast);
  gkyl_dg_vlasov_colless_3x3v_p1_advance_cu(&finp, fin_d, 0, cfl_fast_d, rhs_fast_d);
  struct gkyl_array *rhs_fast = mkarr(false, NM, prng_ext.volume);
  struct gkyl_array *cfl_fast = mkarr(false, 1, prng_ext.volume);
  gkyl_array_copy(rhs_fast, rhs_fast_d);
  gkyl_array_copy(cfl_fast, cfl_fast_d);

  char lbl[160];
  snprintf(lbl, sizeof(lbl), "%s rhs vs stock GPU", cfg->name);
  e2_check(lbl, rhs_sgpu, rhs_fast, &prng_ext, &prng, 1e-12);
  snprintf(lbl, sizeof(lbl), "%s cfl vs stock GPU", cfg->name);
  e2_check(lbl, cfl_sgpu, cfl_fast, &prng_ext, &prng, 1e-12);

  // ---- Fused path with a packed (ghost-free) local rhs_range ----
  struct gkyl_range packed_rhs;
  gkyl_range_init(&packed_rhs, pdim, prng.lower, prng.upper);
  TEST_CHECK(packed_rhs.volume == prng.volume);
  struct gkyl_dg_vlasov_colless_3x3v_p1_inp pinp = finp;
  pinp.rhs_range = &packed_rhs;
  struct gkyl_array *rhs_pack_d = mkarr(true, NM, prng.volume);
  struct gkyl_array *cfl_pack_d = mkarr(true, 1, prng_ext.volume);
  if (cfg->overwrite_rhs) {
    gkyl_array_clear(rhs_pack_d, sentinel);
  } else {
    struct gkyl_array *rhs_pack_init = mkarr(false, NM, prng.volume);
    gkyl_range_iter_init(&iter, &prng);
    while (gkyl_range_iter_next(&iter)) {
      long pi = gkyl_range_idx(&packed_rhs, iter.idx);
      long fi = gkyl_range_idx(&prng_ext, iter.idx);
      memcpy(gkyl_array_fetch(rhs_pack_init, pi), gkyl_array_cfetch(init_rhs_fast, fi),
        sizeof(double) * (size_t)NM);
    }
    gkyl_array_copy(rhs_pack_d, rhs_pack_init);
    gkyl_array_release(rhs_pack_init);
  }
  gkyl_array_copy(cfl_pack_d, init_cfl);
  gkyl_dg_vlasov_colless_3x3v_p1_advance_cu(&pinp, fin_d, 0, cfl_pack_d, rhs_pack_d);
  struct gkyl_array *rhs_pack_ho = mkarr(false, NM, prng.volume);
  struct gkyl_array *cfl_pack = mkarr(false, 1, prng_ext.volume);
  gkyl_array_copy(rhs_pack_ho, rhs_pack_d);
  gkyl_array_copy(cfl_pack, cfl_pack_d);
  struct gkyl_array *rhs_pack = mkarr(false, NM, prng_ext.volume);
  gkyl_array_clear(rhs_pack, sentinel);
  gkyl_range_iter_init(&iter, &prng);
  while (gkyl_range_iter_next(&iter)) {
    long pi = gkyl_range_idx(&packed_rhs, iter.idx);
    long fi = gkyl_range_idx(&prng_ext, iter.idx);
    memcpy(gkyl_array_fetch(rhs_pack, fi), gkyl_array_cfetch(rhs_pack_ho, pi),
      sizeof(double) * (size_t)NM);
  }
  snprintf(lbl, sizeof(lbl), "%s rhs local packed", cfg->name);
  e2_check(lbl, rhs_sgpu, rhs_pack, &prng_ext, &prng, 1e-12);
  snprintf(lbl, sizeof(lbl), "%s cfl local packed", cfg->name);
  e2_check(lbl, cfl_sgpu, cfl_pack, &prng_ext, &prng, 1e-12);

  // ---- overwrite_cflrate semantics (the app's fused mode) ----
  // A fused run that starts from a sentinel-filled cflrate with
  // overwrite_cflrate=true must equal an accumulating run that starts from 0.
  struct gkyl_array *cfl_ow_d = mkarr(true, 1, prng_ext.volume);
  struct gkyl_array *cfl_acc_d = mkarr(true, 1, prng_ext.volume);
  gkyl_array_clear(cfl_ow_d, sentinel);
  gkyl_array_clear(cfl_acc_d, 0.0);
  struct gkyl_dg_vlasov_colless_3x3v_p1_inp oinp = finp;
  oinp.overwrite_cflrate = true;
  gkyl_dg_vlasov_colless_3x3v_p1_advance_cu(&oinp, fin_d, 0, cfl_ow_d, rhs_fast_d);
  struct gkyl_dg_vlasov_colless_3x3v_p1_inp ainp = finp;
  ainp.overwrite_cflrate = false;
  gkyl_dg_vlasov_colless_3x3v_p1_advance_cu(&ainp, fin_d, 0, cfl_acc_d, rhs_fast_d);
  struct gkyl_array *cfl_ow = mkarr(false, 1, prng_ext.volume);
  struct gkyl_array *cfl_acc = mkarr(false, 1, prng_ext.volume);
  gkyl_array_copy(cfl_ow, cfl_ow_d);
  gkyl_array_copy(cfl_acc, cfl_acc_d);
  snprintf(lbl, sizeof(lbl), "%s cfl overwrite", cfg->name);
  e2_check(lbl, cfl_acc, cfl_ow, &prng, &prng, 1e-14);
  // Ghost cells of cfl_ow must remain untouched sentinel when overwrite_cflrate=true.
  long cfl_ow_ghost_bad = 0;
  gkyl_range_iter_init(&iter, &prng_ext);
  while (gkyl_range_iter_next(&iter)) {
    if (!gkyl_range_contains_idx(&prng, iter.idx)) {
      long fi = gkyl_range_idx(&prng_ext, iter.idx);
      const double *v = (const double *)gkyl_array_cfetch(cfl_ow, fi);
      if (v[0] != sentinel)
        cfl_ow_ghost_bad++;
    }
  }
  TEST_CHECK(cfl_ow_ghost_bad == 0);
  TEST_MSG("%s cfl overwrite corrupted %ld ghost cells", cfg->name, cfl_ow_ghost_bad);

  // ---- Stock CPU reference for the same fast-path output ----
  struct gkyl_dg_vlasov_vel_flux_surf_inp vfs_inp_ho = vfs_inp_d;
  vfs_inp_ho.vel_map = vel_ho;
  vfs_inp_ho.pos_map = pos_ho;
  vfs_inp_ho.use_gpu = false;
  struct gkyl_dg_vlasov_vel_flux_surf *vfs_ho = gkyl_dg_vlasov_vel_flux_surf_inew(&vfs_inp_ho);
  struct gkyl_array *vf_ho = mkarr(false, vdim * nsurf, prng_ext.volume);
  struct gkyl_array *cfl_cpu = mkarr(false, 1, prng_ext.volume);
  struct gkyl_array *rhs_cpu = mkarr(false, NM, prng_ext.volume);
  gkyl_array_clear(vf_ho, 0.0);
  gkyl_array_copy(cfl_cpu, init_cfl);
  gkyl_array_copy(rhs_cpu, init_rhs);
  gkyl_dg_vlasov_vel_flux_surf_advance(
    vfs_ho, &crng, &prng, pt_conf_ho, hamil_ho, qmem_ho, pot_tot_ho, rad_ho, fin_ho, cfl_cpu, vf_ho
  );

  struct gkyl_dg_vlasov_inp eqn_inp_ho = eqn_inp_d;
  eqn_inp_ho.vel_map = vel_ho;
  eqn_inp_ho.pos_map = pos_ho;
  eqn_inp_ho.poisson_tensor_conf = pt_conf_ho;
  eqn_inp_ho.hamil = hamil_ho;
  eqn_inp_ho.qmem = qmem_ho;
  eqn_inp_ho.pot_tot = pot_tot_ho;
  eqn_inp_ho.vel_flux_surf = vf_ho;
  eqn_inp_ho.rad = rad_ho;
  eqn_inp_ho.use_gpu = false;
  struct gkyl_dg_eqn *eqn_ho = gkyl_dg_vlasov_inew(&eqn_inp_ho);
  struct gkyl_hyper_dg *hdg_ho =
    gkyl_hyper_dg_new(&pgrid, &pbasis, eqn_ho, pdim, up_dirs, zf, 1, false);
  gkyl_hyper_dg_advance(hdg_ho, &prng, fin_ho, cfl_cpu, rhs_cpu);

  snprintf(lbl, sizeof(lbl), "%s rhs vs stock CPU", cfg->name);
  e2_check(lbl, rhs_cpu, rhs_fast, &prng_ext, &prng, 1e-12);
  snprintf(lbl, sizeof(lbl), "%s cfl vs stock CPU", cfg->name);
  e2_check(lbl, cfl_cpu, cfl_fast, &prng_ext, &prng, 1e-12);

  gkyl_hyper_dg_release(hdg_ho);
  gkyl_dg_eqn_release(eqn_ho);
  gkyl_array_release(rhs_cpu);
  gkyl_array_release(cfl_cpu);
  gkyl_array_release(vf_ho);
  gkyl_dg_vlasov_vel_flux_surf_release(vfs_ho);
  gkyl_array_release(rhs_pack);
  gkyl_array_release(cfl_pack);
  gkyl_array_release(rhs_pack_ho);
  gkyl_array_release(cfl_pack_d);
  gkyl_array_release(rhs_pack_d);
  gkyl_array_release(cfl_acc);
  gkyl_array_release(cfl_ow);
  gkyl_array_release(cfl_acc_d);
  gkyl_array_release(cfl_ow_d);
  gkyl_array_release(cfl_fast);
  gkyl_array_release(rhs_fast);
  gkyl_array_release(rhs_fast_d);
  gkyl_array_release(cfl_sgpu);
  gkyl_array_release(rhs_sgpu);
  gkyl_hyper_dg_release(hdg_d);
  gkyl_dg_eqn_release(eqn_d);
  gkyl_array_release(cfl_fast_d);
  gkyl_array_release(rhs_sgpu_d);
  gkyl_array_release(cfl_sgpu_d);
  gkyl_array_release(vf_d);
  gkyl_dg_vlasov_vel_flux_surf_release(vfs_d);
  gkyl_array_release(rad_d);
  gkyl_array_release(pot_tot_d);
  gkyl_array_release(pt_conf_d);
  gkyl_array_release(rad_ho);
  gkyl_array_release(pot_tot_ho);
  gkyl_array_release(pt_conf_ho);
  gkyl_array_release(init_cfl);
  gkyl_array_release(init_rhs_fast);
  gkyl_array_release(init_rhs);
  gkyl_array_release(fin_d);
  gkyl_array_release(fin_ho);
  gkyl_array_release(qmem_d);
  gkyl_array_release(qmem_ho);
  gkyl_array_release(hamil_d);
  gkyl_array_release(ginv_ho);
  gkyl_array_release(hamil_ho);
  gkyl_vlasov_velocity_map_release(vel_d);
  gkyl_vlasov_velocity_map_release(vel_ho);
  gkyl_vlasov_position_map_release(pos_d);
  gkyl_vlasov_position_map_release(pos_ho);
}

static void
test_wave2_parity_modes(void)
{
  struct e2_case cases[] = {
    {"B-on overwrite", true, true, 0.0, false, false},
    {"B-off overwrite (E-only)", false, true, 0.0, false, false},
    {"B-off accumulate", false, false, 0.0, false, false},
    {"B-on skip-cell", true, true, 0.05, false, false},
  };
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i)
    e2_run_case(&cases[i]);
}

static void
test_wave2_empty_range(void)
{
  struct e2_case cfg1 = {"empty_lo_minus_1", true, true, 0.0, true, false};
  struct e2_case cfg2 = {"empty_inverted", true, true, 0.0, true, true};
  e2_run_case(&cfg1);
  e2_run_case(&cfg2);
}

static void
e2_eval_elc_3x3v(double tm, const double *xn, double *fout, void *ctx)
{
  (void)tm;
  (void)ctx;
  double x = xn[0], y = xn[1], z = xn[2];
  double vx = xn[3], vy = xn[4], vz = xn[5];
  double n = 1.0 + 0.1 * sin(2.0 * M_PI * x) * cos(2.0 * M_PI * y) + 0.05 * cos(2.0 * M_PI * z);
  double v2 = (vx - 0.1) * (vx - 0.1) + vy * vy + (vz + 0.05) * (vz + 0.05);
  fout[0] = n * exp(-0.5 * v2) / pow(2.0 * M_PI, 1.5);
}

static void
e2_eval_em_3x(double tm, const double *xn, double *fout, void *ctx)
{
  (void)tm;
  (void)ctx;
  double x = xn[0], y = xn[1], z = xn[2];
  fout[0] = 0.08 * sin(2.0 * M_PI * x) * cos(2.0 * M_PI * y);
  fout[1] = 0.05 * cos(2.0 * M_PI * y) * sin(2.0 * M_PI * z);
  fout[2] = 0.03 * sin(2.0 * M_PI * z);
  fout[3] = 0.02 * cos(2.0 * M_PI * y);
  fout[4] = 0.04 * sin(2.0 * M_PI * z);
  fout[5] = 0.15 + 0.03 * cos(2.0 * M_PI * x);
  fout[6] = 0.0;
  fout[7] = 0.0;
}

// End-to-end 3x3v serendipity p=1 Vlasov-Maxwell app smoke & GPU-vs-CPU parity
// test verifying vm_species_collisionless_init (incl. calc_vel_flux) and RHS.
static void
test_wave2_app_3x3v_smoke(void)
{
  struct gkyl_comm *comm_gpu = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.use_gpu = true});
  struct gkyl_comm *comm_cpu = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.use_gpu = false});

  struct gkyl_vm inp = {
    .name = "vlasov_3x3v_wave2_smoke",
    .cdim = 3,
    .vdim = 3,
    .lower = {0.0, 0.0, 0.0},
    .upper = {1.0, 1.0, 1.0},
    .cells = {2, 2, 2},
    .poly_order = 1,
    .basis_type = GKYL_BASIS_MODAL_SERENDIPITY,
    .num_periodic_dir = 3,
    .periodic_dirs = {0, 1, 2},
    .field = {.epsilon0 = 1.0, .mu0 = 1.0, .init = e2_eval_em_3x},
    .num_species = 1,
    .species[0] =
      {
        .name = "elc",
        .charge = -1.0,
        .mass = 1.0,
        .type = GKYL_SPECIES_VLASOV,
        .kinetic =
          {
            .lower = {-3.0, -3.0, -3.0},
            .upper = {3.0, 3.0, 3.0},
            .cells = {3, 3, 3},
            .num_init = 1,
            .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = e2_eval_elc_3x3v},
          },
      },
    .parallelism = {.use_gpu = true, .cuts = {1, 1, 1}, .comm = comm_gpu},
  };
  gkyl_vlasov_app *app_gpu = gkyl_vlasov_app_new(&inp);

  inp.parallelism.use_gpu = false;
  inp.parallelism.comm = comm_cpu;
  gkyl_vlasov_app *app_cpu = gkyl_vlasov_app_new(&inp);

  // Confirm the 3x3v p=1 fast path is the fused (vel_flux_surf-free) variant:
  // no velocity-surface flux updater and no velocity-surface flux array.
  TEST_CHECK(app_gpu->species[0].kinetic->collisionless.calc_vel_flux == NULL);
  TEST_CHECK(app_gpu->species[0].kinetic->collisionless.vel_flux_surf == NULL);
  TEST_CHECK(app_gpu->species[0].kinetic->collisionless.caps.vel_flux_mode ==
             VM_COLLESS_VEL_FLUX_NONE);
  TEST_CHECK(app_gpu->species[0].kinetic->collisionless.caps.overwrites_rhs == true);
  TEST_CHECK(app_gpu->species[0].kinetic->collisionless.caps.overwrites_cflrate == true);
  TEST_CHECK(app_gpu->species[0].kinetic->collisionless.caps.supports_local_rhs == true);

  // The CPU (stock) path still allocates and uses the velocity-surface flux.
  TEST_CHECK(app_cpu->species[0].kinetic->collisionless.vel_flux_surf != NULL);
  TEST_CHECK(app_cpu->species[0].kinetic->collisionless.caps.vel_flux_mode ==
             VM_COLLESS_VEL_FLUX_EXT);

  gkyl_vlasov_app_apply_ic(app_gpu, 0.0);
  gkyl_vlasov_app_apply_ic(app_cpu, 0.0);

  double dt = 1.0e-3;
  for (int step = 0; step < 2; ++step) {
    struct gkyl_update_status st_g = gkyl_vlasov_update(app_gpu, dt);
    struct gkyl_update_status st_c = gkyl_vlasov_update(app_cpu, dt);
    TEST_CHECK(st_g.success && st_c.success);
    TEST_CHECK(fabs(st_g.dt_actual - st_c.dt_actual) <= 1.0e-12 * fabs(st_c.dt_actual));
    dt = fmin(st_c.dt_suggested, 1.0e-3);
  }

  struct gkyl_array *f_gpu_ho =
    mkarr(false, app_gpu->species[0].kinetic->f->ncomp, app_gpu->species[0].kinetic->f->size);
  gkyl_array_copy(f_gpu_ho, app_gpu->species[0].kinetic->f);
  e2_check(
    "app 3x3v f GPU vs CPU", app_cpu->species[0].kinetic->f, f_gpu_ho,
    &app_cpu->species[0].kinetic->local, &app_cpu->species[0].kinetic->local, 1e-11
  );

  struct gkyl_array *em_gpu_ho = mkarr(false, app_gpu->field->em->ncomp, app_gpu->field->em->size);
  gkyl_array_copy(em_gpu_ho, app_gpu->field->em);
  e2_check(
    "app 3x3v em GPU vs CPU", app_cpu->field->em, em_gpu_ho, &app_cpu->local, &app_cpu->local,
    1e-11
  );

  gkyl_array_release(em_gpu_ho);
  gkyl_array_release(f_gpu_ho);
  gkyl_vlasov_app_release(app_cpu);
  gkyl_vlasov_app_release(app_gpu);
  gkyl_comm_release(comm_cpu);
  gkyl_comm_release(comm_gpu);
}

static void
test_wave2_supported_gate(void)
{
  struct gkyl_basis cbasis, pbasis, cbasis_2x, pbasis_2x3v, cbasis_p2;
  struct gkyl_basis cbasis_ten, pbasis_ten;
  gkyl_cart_modal_serendip(&cbasis, 3, 1);
  gkyl_cart_modal_serendip(&pbasis, 6, 1);
  gkyl_cart_modal_serendip(&cbasis_2x, 2, 1);
  gkyl_cart_modal_serendip(&pbasis_2x3v, 5, 1);
  gkyl_cart_modal_serendip(&cbasis_p2, 3, 2);
  gkyl_cart_modal_tensor(&cbasis_ten, 3, 1);
  gkyl_cart_modal_tensor(&pbasis_ten, 6, 1);

  int ccells[3] = {2, 2, 2}, cghost[3] = {1, 1, 1};
  int vcells[3] = {2, 2, 2}, vghost[3] = {0, 0, 0};
  double clower[3] = {0.0, 0.0, 0.0}, cupper[3] = {1.0, 1.0, 1.0};
  double vlower[3] = {-3.0, -3.0, -3.0}, vupper[3] = {3.0, 3.0, 3.0};
  struct gkyl_rect_grid cgrid, vgrid;
  struct gkyl_range crng, crng_ext, vrng, vrng_ext;
  gkyl_rect_grid_init(&cgrid, 3, clower, cupper, ccells);
  gkyl_rect_grid_init(&vgrid, 3, vlower, vupper, vcells);
  gkyl_create_grid_ranges(&cgrid, cghost, &crng_ext, &crng);
  gkyl_create_grid_ranges(&vgrid, vghost, &vrng_ext, &vrng);

  struct gkyl_vlasov_position_map_inp pmap_id[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_position_map_inp pmap_nonid[GKYL_MAX_CDIM] = {0};
  pmap_nonid[0].eval_pmap = e2_nonid_map;
  struct gkyl_vlasov_position_map *pos_id =
    gkyl_vlasov_position_map_new(&cgrid, &crng, &crng_ext, &cbasis, pmap_id, false);
  struct gkyl_vlasov_position_map *pos_nonid =
    gkyl_vlasov_position_map_new(&cgrid, &crng, &crng_ext, &cbasis, pmap_nonid, false);
  struct gkyl_vlasov_velocity_map_inp vmap_id[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_velocity_map_inp vmap_nonid[GKYL_MAX_CDIM] = {0};
  vmap_nonid[0].eval_vmap = e2_nonid_map;
  struct gkyl_vlasov_velocity_map *vel_id =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &cbasis, vmap_id, false, false);
  struct gkyl_vlasov_velocity_map *vel_nonid =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &cbasis, vmap_nonid, false, false);

  int zf_ok[2 * GKYL_MAX_DIM] = {0};
  zf_ok[3] = zf_ok[4] = zf_ok[5] = 1;
  zf_ok[9] = zf_ok[10] = zf_ok[11] = 1;
  int zf_bad_lo[2 * GKYL_MAX_DIM], zf_bad_hi[2 * GKYL_MAX_DIM], zf_conf_zf[2 * GKYL_MAX_DIM];
  memcpy(zf_bad_lo, zf_ok, sizeof(zf_ok));
  memcpy(zf_bad_hi, zf_ok, sizeof(zf_ok));
  memcpy(zf_conf_zf, zf_ok, sizeof(zf_ok));
  zf_bad_lo[3] = 0;
  zf_bad_hi[11] = 0;
  zf_conf_zf[0] = 1;

  TEST_CHECK(gkyl_dg_vlasov_colless_3x3v_p1_supported(
    &cbasis, &pbasis, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pos_id,
    vel_id, true, true, false, false, false, zf_ok, true
  ));
  TEST_CHECK(gkyl_dg_vlasov_colless_3x3v_p1_supported(
    &cbasis, &pbasis, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pos_id,
    vel_id, true, false, false, false, false, zf_ok, true
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_3x3v_p1_supported(
    &cbasis, &pbasis, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pos_id,
    vel_id, true, true, false, false, false, zf_ok, false
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_3x3v_p1_supported(
    &cbasis_2x, &pbasis_2x3v, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pos_id,
    vel_id, true, true, false, false, false, zf_ok, true
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_3x3v_p1_supported(
    &cbasis, &pbasis_2x3v, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pos_id,
    vel_id, true, true, false, false, false, zf_ok, true
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_3x3v_p1_supported(
    &cbasis_p2, &pbasis, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pos_id,
    vel_id, true, true, false, false, false, zf_ok, true
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_3x3v_p1_supported(
    &cbasis, &pbasis, GKYL_MODEL_SR, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pos_id, vel_id,
    true, true, false, false, false, zf_ok, true
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_3x3v_p1_supported(
    &cbasis, &pbasis, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_DENSE, GKYL_FIELD_E_B, pos_id, vel_id,
    true, true, false, false, false, zf_ok, true
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_3x3v_p1_supported(
    &cbasis, &pbasis, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_PHI, pos_id, vel_id,
    true, true, false, false, false, zf_ok, true
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_3x3v_p1_supported(
    &cbasis, &pbasis, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pos_id, vel_id,
    false, true, false, false, false, zf_ok, true
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_3x3v_p1_supported(
    &cbasis, &pbasis, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pos_nonid,
    vel_id, true, true, false, false, false, zf_ok, true
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_3x3v_p1_supported(
    &cbasis, &pbasis, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pos_id,
    vel_nonid, true, true, false, false, false, zf_ok, true
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_3x3v_p1_supported(
    &cbasis, &pbasis, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pos_id, vel_id,
    true, true, true, false, false, zf_ok, true
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_3x3v_p1_supported(
    &cbasis, &pbasis, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pos_id, vel_id,
    true, true, false, true, false, zf_ok, true
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_3x3v_p1_supported(
    &cbasis, &pbasis, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pos_id, vel_id,
    true, true, false, false, true, zf_ok, true
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_3x3v_p1_supported(
    &cbasis, &pbasis, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pos_id, vel_id,
    true, true, false, false, false, zf_bad_lo, true
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_3x3v_p1_supported(
    &cbasis, &pbasis, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pos_id, vel_id,
    true, true, false, false, false, zf_bad_hi, true
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_3x3v_p1_supported(
    &cbasis_ten, &pbasis, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pos_id, vel_id,
    true, true, false, false, false, zf_ok, true
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_3x3v_p1_supported(
    &cbasis, &pbasis_ten, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pos_id, vel_id,
    true, true, false, false, false, zf_ok, true
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_3x3v_p1_supported(
    &cbasis, &pbasis, GKYL_MODEL_CANONICAL_PB, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pos_id,
    vel_id, true, true, false, false, false, zf_ok, true
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_3x3v_p1_supported(
    &cbasis, &pbasis, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pos_id, vel_id,
    true, true, false, false, false, zf_conf_zf, true
  ));

  gkyl_vlasov_velocity_map_release(vel_nonid);
  gkyl_vlasov_velocity_map_release(vel_id);
  gkyl_vlasov_position_map_release(pos_nonid);
  gkyl_vlasov_position_map_release(pos_id);
}

#endif

TEST_LIST = {
#ifdef GKYL_HAVE_CUDA
  {"vlasov_3x3v_wave2_supported_gate", test_wave2_supported_gate},
  {"vlasov_3x3v_wave2_parity_modes", test_wave2_parity_modes},
  {"vlasov_3x3v_wave2_empty_range", test_wave2_empty_range},
  {"vlasov_3x3v_wave2_app_smoke", test_wave2_app_3x3v_smoke},
#endif
  {NULL, NULL}
};
