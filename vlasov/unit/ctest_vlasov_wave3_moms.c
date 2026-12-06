#include <acutest.h>
#include <math.h>
#include <stdbool.h>
#include <stdlib.h>

#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_mom_calc.h>
#include <gkyl_mom_vlasov.h>
#include <gkyl_mom_vlasov_hyb_p1_priv.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
#include <gkyl_vlasov_lte_moments.h>
#include <gkyl_vlasov_lte_moments_priv.h>
#include <gkyl_vlasov_velocity_map.h>

// Wave 3 Unit W3-D: positive fast-path activation and GPU-vs-stock-CPU parity
// tests for the Vlasov hybrid p=1 (conf p=1 tensor, vel p=2 tensor) non-RDC
// zero-stack modal M0 kernel, both directly and through gkyl_vlasov_lte_moments.

static const int CDIM_SET[5] = {1, 1, 1, 2, 2};
static const int VDIM_SET[5] = {1, 2, 3, 2, 3};

static double
l2_norm(const double *a, const double *b, long n)
{
  double num = 0.0, den = 0.0;
  for (long i = 0; i < n; ++i) {
    double d = a[i] - b[i];
    num += d * d;
    den += b[i] * b[i];
  }
  return (den > 0.0) ? sqrt(num / den) : sqrt(num);
}

static void
test_hyb_p1_predicates(void)
{
  for (int t = 0; t < 5; ++t) {
    int cdim = CDIM_SET[t], vdim = VDIM_SET[t];
    struct gkyl_basis cb, pb;
    gkyl_cart_modal_tensor(&cb, cdim, 1);
    gkyl_cart_modal_hybrid(&pb, cdim, vdim);

#ifdef GKYL_HAVE_CUDA
    bool sup = gkyl_mom_vlasov_hyb_p1_supported(
      &cb, &pb, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, 0, GKYL_F_MOMENT_M0, false, 0.0, 0.0,
      true
    );
    int idx[4] = {0, 0, 0, 0};
    bool tab = gkyl_mom_vlasov_hyb_p1_idx_table(&cb, &pb, idx);
    TEST_CHECK(sup == true);
    TEST_CHECK(tab == true);
    TEST_CHECK(idx[0] == 0);
#endif
    TEST_CHECK(gkyl_mom_vlasov_hyb_p1_num_mom(GKYL_F_MOMENT_M0, false) == 1);
    TEST_CHECK(gkyl_mom_vlasov_hyb_p1_num_mom(GKYL_F_MOMENT_M0, true) == 0);

    // Out of scope: non-M0 moments, integrated M0, CPU.
    TEST_CHECK(
      gkyl_mom_vlasov_hyb_p1_supported(
        &cb, &pb, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, 0, GKYL_F_MOMENT_M1, false, 0.0, 0.0,
        true
      ) == false
    );
    TEST_CHECK(
      gkyl_mom_vlasov_hyb_p1_supported(
        &cb, &pb, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, 0, GKYL_F_MOMENT_M0, true, 0.0, 0.0,
        true
      ) == false
    );
    TEST_CHECK(
      gkyl_mom_vlasov_hyb_p1_supported(
        &cb, &pb, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, 0, GKYL_F_MOMENT_M0, false, 0.0, 0.0,
        false
      ) == false
    );
    TEST_CHECK(gkyl_mom_vlasov_hyb_p1_num_mom(GKYL_F_MOMENT_M2, false) == 0);
  }

  // Serendipity p=2 is not claimed by this fast path.
  struct gkyl_basis cb2, pb2;
  gkyl_cart_modal_serendip(&cb2, 1, 2);
  gkyl_cart_modal_serendip(&pb2, 4, 2);
  TEST_CHECK(
    gkyl_mom_vlasov_hyb_p1_supported(
      &cb2, &pb2, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, 0, GKYL_F_MOMENT_M0, false, 0.0, 0.0,
      true
    ) == false
  );
}

#ifdef GKYL_HAVE_CUDA

static void
run_hyb_p1_m0_parity_vs_stock(int cdim, int vdim)
{
  int ndim = cdim + vdim;
  double lo[6], hi[6];
  int cells[6];
  for (int d = 0; d < ndim; ++d) {
    lo[d] = (d < cdim) ? 0.0 : -2.0;
    hi[d] = (d < cdim) ? 1.5 : 2.0;
    cells[d] = (d < cdim) ? 3 : 2;
  }
  struct gkyl_rect_grid pgrid, cgrid, vgrid;
  gkyl_rect_grid_init(&pgrid, ndim, lo, hi, cells);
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
  gkyl_cart_modal_tensor(&cb, cdim, 1);
  gkyl_cart_modal_tensor(&vb, vdim, 2);
  gkyl_cart_modal_hybrid(&pb, cdim, vdim);

  int nc = cb.num_basis;
  int np = pb.num_basis;

  struct gkyl_array *f_ho = gkyl_array_new(GKYL_DOUBLE, np, prng_ext.volume);
  double *fd = f_ho->data;
  for (long i = 0; i < (long)prng_ext.volume * np; ++i) {
    fd[i] = 1.0 + 0.03 * (double)(i % 19) - 0.007 * (double)(i % 11);
  }
  struct gkyl_array *f_cu = gkyl_array_cu_dev_new(GKYL_DOUBLE, np, prng_ext.volume);
  gkyl_array_copy(f_cu, f_ho);

  // Velocity map and Hamiltonian needed by stock gkyl_mom_vlasov_inew and
  // gkyl_vlasov_lte_moments_inew.
  struct gkyl_vlasov_velocity_map_inp vmap_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_velocity_map *vmap_cu =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrng_ext, &vb, vmap_inp, false, true);
  struct gkyl_vlasov_velocity_map *vmap_ho =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrng_ext, &vb, vmap_inp, false, false);

  struct gkyl_array *hamil_ho = gkyl_array_new(GKYL_DOUBLE, vb.num_basis, vrng_ext.volume);
  gkyl_array_clear(hamil_ho, 0.5);
  struct gkyl_array *hamil_cu = gkyl_array_cu_dev_new(GKYL_DOUBLE, vb.num_basis, vrng_ext.volume);
  gkyl_array_copy(hamil_cu, hamil_ho);

  // Stock CPU gkyl_mom_calc reference (uses tensor_m0_kernels for hybrid basis).
  struct gkyl_mom_vlasov_inp inp_mom = {
    .conf_basis = &cb,
    .phase_basis = &pb,
    .vel_range = &vrng,
    .vel_map = vmap_ho,
    .hamil_range = &vrng,
    .hamil = hamil_ho,
    .model_id = GKYL_MODEL_DEFAULT,
    .hamil_id = GKYL_HAMIL_VEL_SPARSE,
    .mom_type = GKYL_F_MOMENT_M0,
    .use_gpu = false,
  };
  struct gkyl_mom_type *mt_ho = gkyl_mom_vlasov_inew(&inp_mom);
  struct gkyl_mom_calc *mc_ho = gkyl_mom_calc_new(&pgrid, mt_ho, false);
  struct gkyl_array *m_stock = gkyl_array_new(GKYL_DOUBLE, nc, crng_ext.volume);
  gkyl_array_clear(m_stock, 7.75);
  gkyl_mom_calc_advance(mc_ho, &prng, &crng, f_ho, m_stock);

  // Direct fast-path GPU call.
  int idx[4] = {0, 0, 0, 0};
  TEST_CHECK(gkyl_mom_vlasov_hyb_p1_idx_table(&cb, &pb, idx) == true);
  double vol_fact = 1.0;
  for (int d = cdim; d < ndim; ++d) {
    vol_fact *= pgrid.dx[d];
  }
  vol_fact /= (double)(1 << vdim);
  struct gkyl_mom_vlasov_hyb_p1_cfg cfg = {
    .phase_grid = pgrid,
    .vel_range = vrng,
    .cdim = cdim,
    .vdim = vdim,
    .num_conf_basis = nc,
    .mom_type = GKYL_F_MOMENT_M0,
    .is_integrated = false,
    .vol_fact = vol_fact,
    .idx_c0 = {idx[0], idx[1], idx[2], idx[3]},
  };
  struct gkyl_array *m_cu = gkyl_array_cu_dev_new(GKYL_DOUBLE, nc, crng_ext.volume);
  gkyl_array_clear(m_cu, 7.75);
  gkyl_mom_vlasov_hyb_p1_advance_cu(&cfg, &prng, &crng, f_cu, m_cu);
  struct gkyl_array *m_gpu_ho = gkyl_array_new(GKYL_DOUBLE, nc, crng_ext.volume);
  gkyl_array_copy(m_gpu_ho, m_cu);

  // Full extended array comparison checks both interior parity and ghost preservation.
  double rel = l2_norm(m_gpu_ho->data, m_stock->data, (long)crng_ext.volume * nc);
  TEST_CHECK(rel < 1.0e-12);
  TEST_MSG("hyb p1 %dx%dv direct M0 vs stock CPU rel_l2=%g", cdim, vdim, rel);

  // Shifted configuration subrange parity (R2-B1): phase_sub starts at conf
  // cell 2 inside conf_range [1..3], matching stock GPU gkyl_mom_calc_advance_cu
  // (writes cells [2..3] into their matching slots, leaves cell 1 zeroed, and
  // preserves ghost cells).
  int sub_lo[6], sub_up[6];
  for (int d = 0; d < ndim; ++d) {
    sub_lo[d] = (d < cdim) ? prng.lower[d] + 1 : prng.lower[d];
    sub_up[d] = prng.upper[d];
  }
  struct gkyl_range prng_sub;
  gkyl_sub_range_init(&prng_sub, &prng_ext, sub_lo, sub_up);
  struct gkyl_mom_vlasov_inp inp_mom_gpu = inp_mom;
  inp_mom_gpu.vel_map = vmap_cu;
  inp_mom_gpu.hamil = hamil_cu;
  inp_mom_gpu.use_gpu = true;
  struct gkyl_mom_type *mt_gpu = gkyl_mom_vlasov_inew(&inp_mom_gpu);
  struct gkyl_mom_calc *mc_gpu = gkyl_mom_calc_new(&pgrid, mt_gpu, true);
  struct gkyl_array *m_stock_gpu = gkyl_array_cu_dev_new(GKYL_DOUBLE, nc, crng_ext.volume);
  struct gkyl_array *m_stock_gpu_ho = gkyl_array_new(GKYL_DOUBLE, nc, crng_ext.volume);
  gkyl_array_clear(m_stock_gpu, 7.75);
  gkyl_mom_calc_advance(mc_gpu, &prng_sub, &crng, f_cu, m_stock_gpu);
  gkyl_array_copy(m_stock_gpu_ho, m_stock_gpu);
  gkyl_array_clear(m_cu, 7.75);
  gkyl_mom_vlasov_hyb_p1_advance_cu(&cfg, &prng_sub, &crng, f_cu, m_cu);
  gkyl_array_copy(m_gpu_ho, m_cu);
  double rel_sub = l2_norm(m_gpu_ho->data, m_stock_gpu_ho->data, (long)crng_ext.volume * nc);
  TEST_CHECK(rel_sub < 1.0e-12);
  TEST_MSG("hyb p1 %dx%dv shifted subrange M0 vs stock GPU rel_l2=%g", cdim, vdim, rel_sub);
  // Confirm cell at conf_range->lower (outside phase_sub) was cleared to 0.0.
  const double *m_lo = gkyl_array_cfetch(m_gpu_ho, gkyl_range_idx(&crng, crng.lower));
  for (int k = 0; k < nc; ++k) {
    TEST_CHECK(m_lo[k] == 0.0);
  }
  gkyl_array_release(m_stock_gpu_ho);
  gkyl_array_release(m_stock_gpu);
  gkyl_mom_calc_release(mc_gpu);
  gkyl_mom_type_release(mt_gpu);
  // Restore m_cu to full range for the empty-range check below.
  gkyl_array_clear(m_cu, 7.75);
  gkyl_mom_vlasov_hyb_p1_advance_cu(&cfg, &prng, &crng, f_cu, m_cu);

  // End-to-end gkyl_vlasov_lte_moments_inew activation + parity vs stock CPU.
  struct gkyl_vlasov_lte_moments_inp lte_inp = {
    .phase_grid = &pgrid,
    .vel_grid = &vgrid,
    .conf_basis = &cb,
    .vel_basis = &vb,
    .phase_basis = &pb,
    .conf_range = &crng,
    .conf_range_ext = &crng_ext,
    .vel_range = &vrng,
    .phase_range = &prng,
    .vel_map = vmap_cu,
    .hamil_range = &vrng,
    .hamil = hamil_cu,
    .model_id = GKYL_MODEL_DEFAULT,
    .hamil_id = GKYL_HAMIL_VEL_SPARSE,
    .use_gpu = true,
  };
  struct gkyl_vlasov_lte_moments *lte_cu = gkyl_vlasov_lte_moments_inew(&lte_inp);
  TEST_CHECK(lte_cu->use_hyb_p1 == true);
  TEST_MSG("hyb p1 %dx%dv lte_moments did not activate use_hyb_p1", cdim, vdim);

  lte_inp.vel_map = vmap_ho;
  lte_inp.hamil = hamil_ho;
  lte_inp.use_gpu = false;
  struct gkyl_vlasov_lte_moments *lte_ho = gkyl_vlasov_lte_moments_inew(&lte_inp);
  TEST_CHECK(lte_ho->use_hyb_p1 == false);

  struct gkyl_array *n_cu = gkyl_array_cu_dev_new(GKYL_DOUBLE, nc, crng_ext.volume);
  struct gkyl_array *n_ho = gkyl_array_new(GKYL_DOUBLE, nc, crng_ext.volume);
  gkyl_array_clear(n_cu, 3.25);
  gkyl_array_clear(n_ho, 3.25);
  gkyl_vlasov_lte_density_moment_advance(lte_cu, &prng, &crng, f_cu, n_cu);
  gkyl_vlasov_lte_density_moment_advance(lte_ho, &prng, &crng, f_ho, n_ho);
  gkyl_array_copy(m_gpu_ho, n_cu);

  double rel_lte = l2_norm(m_gpu_ho->data, n_ho->data, (long)crng_ext.volume * nc);
  TEST_CHECK(rel_lte < 1.0e-12);
  TEST_MSG("hyb p1 %dx%dv lte density M0 GPU vs CPU rel_l2=%g", cdim, vdim, rel_lte);

  // Empty conf_range is a no-op; empty phase_range clears conf_range to 0.
  struct gkyl_range empty_c = crng;
  empty_c.volume = 0;
  gkyl_mom_vlasov_hyb_p1_advance_cu(&cfg, &prng, &empty_c, f_cu, m_cu);
  gkyl_array_copy(m_gpu_ho, m_cu);
  TEST_CHECK(l2_norm(m_gpu_ho->data, m_stock->data, (long)crng_ext.volume * nc) < 1.0e-12);

  struct gkyl_range empty_p = prng;
  empty_p.volume = 0;
  gkyl_mom_vlasov_hyb_p1_advance_cu(&cfg, &empty_p, &crng, f_cu, m_cu);
  gkyl_array_copy(m_gpu_ho, m_cu);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &crng);
  while (gkyl_range_iter_next(&iter)) {
    const double *mp = gkyl_array_cfetch(m_gpu_ho, gkyl_range_idx(&crng, iter.idx));
    for (int k = 0; k < nc; ++k) {
      TEST_CHECK(mp[k] == 0.0);
    }
  }

  gkyl_array_release(n_ho);
  gkyl_array_release(n_cu);
  gkyl_vlasov_lte_moments_release(lte_ho);
  gkyl_vlasov_lte_moments_release(lte_cu);
  gkyl_array_release(hamil_cu);
  gkyl_array_release(hamil_ho);
  gkyl_vlasov_velocity_map_release(vmap_ho);
  gkyl_vlasov_velocity_map_release(vmap_cu);
  gkyl_array_release(m_gpu_ho);
  gkyl_array_release(m_cu);
  gkyl_array_release(m_stock);
  gkyl_mom_calc_release(mc_ho);
  gkyl_mom_type_release(mt_ho);
  gkyl_array_release(f_cu);
  gkyl_array_release(f_ho);
}

static void
test_hyb_p1_activation_cu(void)
{
  for (int t = 0; t < 5; ++t) {
    run_hyb_p1_m0_parity_vs_stock(CDIM_SET[t], VDIM_SET[t]);
  }
}

#endif

TEST_LIST = {
  {"vlasov_wave3_moms_hyb_p1_predicates", test_hyb_p1_predicates},
#ifdef GKYL_HAVE_CUDA
  {"vlasov_wave3_moms_hyb_p1_activation_cu", test_hyb_p1_activation_cu},
#endif
  {NULL, NULL}
};
