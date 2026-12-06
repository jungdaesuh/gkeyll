#include <acutest.h>
#include <math.h>
#include <string.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_bin_ops.h>
#include <gkyl_dg_bin_ops_priv.h>
#include <gkyl_range.h>
#include <gkyl_util.h>

#ifdef GKYL_HAVE_CUDA
#include <cuda_runtime.h>
#endif

static void
fill_seq(struct gkyl_array *a, double seed)
{
  const size_t n = a->size * a->ncomp;
  double *d = (double *)a->data;
  for (size_t i = 0; i < n; ++i) {
    d[i] = 0.125 * (double)((i + (size_t)(7.0 * seed)) % 17) - 0.75 + 1.0e-3 * (double)(i % 5);
  }
}

static double
rel_l2(const struct gkyl_array *a, const struct gkyl_array *b)
{
  const size_t n = a->size * a->ncomp;
  const double *ad = (const double *)a->data;
  const double *bd = (const double *)b->data;
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double diff = ad[i] - bd[i];
    num += diff * diff;
    den += bd[i] * bd[i];
  }
  return den > 0.0 ? sqrt(num / den) : sqrt(num);
}

static void
make_bases(
  enum gkyl_basis_type b_type, int cdim, int vdim, int poly_order, struct gkyl_basis *cbasis,
  struct gkyl_basis *pbasis
)
{
  if (b_type == GKYL_BASIS_MODAL_SERENDIPITY) {
    gkyl_cart_modal_serendip(cbasis, cdim, poly_order);
    gkyl_cart_modal_serendip(pbasis, cdim + vdim, poly_order);
  } else {
    gkyl_cart_modal_serendip(cbasis, cdim, 1);
    if (b_type == GKYL_BASIS_MODAL_GKHYBRID) {
      gkyl_cart_modal_gkhybrid(pbasis, cdim, vdim);
    } else {
      gkyl_cart_modal_hybrid(pbasis, cdim, vdim);
    }
  }
}

static void
conf_phase_case(enum gkyl_basis_type b_type, int cdim, int vdim, int poly_order)
{
  struct gkyl_basis cbasis, pbasis;
  make_bases(b_type, cdim, vdim, poly_order, &cbasis, &pbasis);
  const int pdim = cdim + vdim;
  TEST_CHECK(gkyl_dg_bin_ops_mul_conf_phase_has_fast_cu(b_type, cdim, vdim, poly_order));

  int plo[GKYL_MAX_DIM] = {0}, pup[GKYL_MAX_DIM] = {0};
  int clo[GKYL_MAX_DIM] = {0}, cup[GKYL_MAX_DIM] = {0};
  for (int d = 0; d < pdim; ++d) {
    pup[d] = (pdim == 6) ? 1 : 2;
  }
  for (int d = 0; d < cdim; ++d) {
    cup[d] = (pdim == 6) ? 1 : 2;
  }
  struct gkyl_range prange, crange;
  gkyl_range_init(&prange, pdim, plo, pup);
  gkyl_range_init(&crange, cdim, clo, cup);

  struct gkyl_array *cop = gkyl_array_new(GKYL_DOUBLE, cbasis.num_basis, crange.volume);
  struct gkyl_array *pop = gkyl_array_new(GKYL_DOUBLE, pbasis.num_basis, prange.volume);
  struct gkyl_array *out_cpu = gkyl_array_new(GKYL_DOUBLE, pbasis.num_basis, prange.volume);
  struct gkyl_array *out_gpu = gkyl_array_new(GKYL_DOUBLE, pbasis.num_basis, prange.volume);
  fill_seq(cop, 1.0);
  fill_seq(pop, 2.0);
  gkyl_array_clear(out_cpu, -123.0);

  gkyl_dg_mul_conf_phase_op_range(
    &cbasis, &pbasis, out_cpu, cop, pop, &crange, &prange
  );

#ifdef GKYL_HAVE_CUDA
  struct gkyl_array *cop_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, cbasis.num_basis, crange.volume);
  struct gkyl_array *pop_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, pbasis.num_basis, prange.volume);
  struct gkyl_array *out_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, pbasis.num_basis, prange.volume);
  gkyl_array_copy(cop_d, cop);
  gkyl_array_copy(pop_d, pop);
  gkyl_array_clear(out_d, -123.0);
  // Out-of-place GPU vs CPU.
  gkyl_dg_mul_conf_phase_op_range(
    &cbasis, &pbasis, out_d, cop_d, pop_d, &crange, &prange
  );
  gkyl_array_copy(out_gpu, out_d);
  TEST_CHECK(rel_l2(out_gpu, out_cpu) < 1.0e-12);
  TEST_MSG("out-of-place b_type=%d %dx%dv p%d err=%.3e", (int)b_type, cdim, vdim, poly_order, rel_l2(out_gpu, out_cpu));

  // In-place (pout == pop) GPU vs CPU (matches production LTE / BGK rescaling calls).
  gkyl_array_copy(pop_d, pop);
  gkyl_dg_mul_conf_phase_op_range(
    &cbasis, &pbasis, pop_d, cop_d, pop_d, &crange, &prange
  );
  gkyl_array_copy(out_gpu, pop_d);
  TEST_CHECK(rel_l2(out_gpu, out_cpu) < 1.0e-12);
  TEST_MSG("in-place b_type=%d %dx%dv p%d err=%.3e", (int)b_type, cdim, vdim, poly_order, rel_l2(out_gpu, out_cpu));

  gkyl_array_release(cop_d);
  gkyl_array_release(pop_d);
  gkyl_array_release(out_d);
#else
  (void)out_gpu;
  TEST_CHECK(true);
#endif
  gkyl_array_release(cop);
  gkyl_array_release(pop);
  gkyl_array_release(out_cpu);
  gkyl_array_release(out_gpu);
}

static void
mul_case(int ndim, int poly_order)
{
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, ndim, poly_order);
  TEST_CHECK(gkyl_dg_bin_ops_mul_has_fast_cu(GKYL_BASIS_MODAL_SERENDIPITY, ndim, poly_order));

  // Use multi-block range (> 256 cells) to exercise multi-block launch and grid-stride loops.
  int lo[GKYL_MAX_DIM] = {0}, up[GKYL_MAX_DIM] = {0};
  up[0] = (ndim == 1) ? 319 : ((ndim == 2) ? 19 : 7);
  if (ndim >= 2) {
    up[1] = (ndim == 2) ? 19 : 7;
  }
  if (ndim >= 3) {
    up[2] = 6;
  }
  struct gkyl_range range;
  gkyl_range_init(&range, ndim, lo, up);
  TEST_CHECK(range.volume > 256);

  const int nvec = 3;
  const int c_o = 1, c_l = 2, c_r = 1;
  struct gkyl_array *lop = gkyl_array_new(GKYL_DOUBLE, nvec * basis.num_basis, range.volume);
  struct gkyl_array *rop = gkyl_array_new(GKYL_DOUBLE, nvec * basis.num_basis, range.volume);
  struct gkyl_array *out_cpu = gkyl_array_new(GKYL_DOUBLE, nvec * basis.num_basis, range.volume);
  struct gkyl_array *out_gpu = gkyl_array_new(GKYL_DOUBLE, nvec * basis.num_basis, range.volume);
  fill_seq(lop, 3.0);
  fill_seq(rop, 5.0);
  gkyl_array_clear(out_cpu, -456.0);

  gkyl_dg_mul_op(&basis, c_o, out_cpu, c_l, lop, c_r, rop);

#ifdef GKYL_HAVE_CUDA
  struct gkyl_array *lop_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, nvec * basis.num_basis, range.volume);
  struct gkyl_array *rop_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, nvec * basis.num_basis, range.volume);
  struct gkyl_array *out_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, nvec * basis.num_basis, range.volume);
  gkyl_array_copy(lop_d, lop);
  gkyl_array_copy(rop_d, rop);
  gkyl_array_clear(out_d, -456.0);
  // Out-of-place with nonzero component offsets (c_o=1, c_l=2, c_r=1).
  gkyl_dg_mul_op(&basis, c_o, out_d, c_l, lop_d, c_r, rop_d);
  gkyl_array_copy(out_gpu, out_d);
  TEST_CHECK(rel_l2(out_gpu, out_cpu) < 1.0e-12);

  // Range variant with nonzero component offsets + in-place (out == lop).
  struct gkyl_array *inpl_cpu = gkyl_array_new(GKYL_DOUBLE, nvec * basis.num_basis, range.volume);
  gkyl_array_copy(inpl_cpu, lop);
  gkyl_dg_mul_op_range(&basis, c_l, inpl_cpu, c_l, inpl_cpu, c_r, rop, &range);
  gkyl_dg_mul_op_range(&basis, c_l, lop_d, c_l, lop_d, c_r, rop_d, &range);
  gkyl_array_copy(out_gpu, lop_d);
  TEST_CHECK(rel_l2(out_gpu, inpl_cpu) < 1.0e-12);
  gkyl_array_release(inpl_cpu);

  // Dot-product fast path (excluding 3D p2 which falls back): out-of-place and in-place (out == lop).
  if (!(ndim == 3 && poly_order == 2)) {
    struct gkyl_array *dlop = gkyl_array_new(GKYL_DOUBLE, basis.num_basis, range.volume);
    struct gkyl_array *drop = gkyl_array_new(GKYL_DOUBLE, basis.num_basis, range.volume);
    struct gkyl_array *dcpu = gkyl_array_new(GKYL_DOUBLE, basis.num_basis, range.volume);
    struct gkyl_array *dgpu = gkyl_array_new(GKYL_DOUBLE, basis.num_basis, range.volume);
    fill_seq(dlop, 1.7);
    fill_seq(drop, 2.3);
    gkyl_dg_dot_product_op_range(&basis, dcpu, dlop, drop, &range);

    struct gkyl_array *dlop_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, basis.num_basis, range.volume);
    struct gkyl_array *drop_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, basis.num_basis, range.volume);
    struct gkyl_array *dout_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, basis.num_basis, range.volume);
    gkyl_array_copy(dlop_d, dlop);
    gkyl_array_copy(drop_d, drop);
    gkyl_dg_dot_product_op_range(&basis, dout_d, dlop_d, drop_d, &range);
    gkyl_array_copy(dgpu, dout_d);
    TEST_CHECK(rel_l2(dgpu, dcpu) < 1.0e-12);

    // In-place dot product (out == lop).
    gkyl_dg_dot_product_op(&basis, dlop_d, dlop_d, drop_d);
    gkyl_array_copy(dgpu, dlop_d);
    TEST_CHECK(rel_l2(dgpu, dcpu) < 1.0e-12);

    gkyl_array_release(dlop_d);
    gkyl_array_release(drop_d);
    gkyl_array_release(dout_d);
    gkyl_array_release(dlop);
    gkyl_array_release(drop);
    gkyl_array_release(dcpu);
    gkyl_array_release(dgpu);
  }

  gkyl_array_release(lop_d);
  gkyl_array_release(rop_d);
  gkyl_array_release(out_d);
#else
  (void)out_gpu;
  TEST_CHECK(true);
#endif
  gkyl_array_release(lop);
  gkyl_array_release(rop);
  gkyl_array_release(out_cpu);
  gkyl_array_release(out_gpu);
}

static void
test_conf_phase_fast(void)
{
  // Cover ALL 21 supported conf x phase predicate keys (both out-of-place and in-place).
  conf_phase_case(GKYL_BASIS_MODAL_GKHYBRID, 1, 1, 1);
  conf_phase_case(GKYL_BASIS_MODAL_GKHYBRID, 1, 2, 1);
  conf_phase_case(GKYL_BASIS_MODAL_GKHYBRID, 2, 2, 1);
  conf_phase_case(GKYL_BASIS_MODAL_GKHYBRID, 3, 2, 1);
  conf_phase_case(GKYL_BASIS_MODAL_HYBRID, 1, 1, 1);
  conf_phase_case(GKYL_BASIS_MODAL_HYBRID, 1, 2, 1);
  conf_phase_case(GKYL_BASIS_MODAL_HYBRID, 1, 3, 1);
  conf_phase_case(GKYL_BASIS_MODAL_HYBRID, 2, 2, 1);
  conf_phase_case(GKYL_BASIS_MODAL_HYBRID, 2, 3, 1);
  conf_phase_case(GKYL_BASIS_MODAL_HYBRID, 3, 3, 1);
  conf_phase_case(GKYL_BASIS_MODAL_SERENDIPITY, 1, 1, 1);
  conf_phase_case(GKYL_BASIS_MODAL_SERENDIPITY, 1, 2, 1);
  conf_phase_case(GKYL_BASIS_MODAL_SERENDIPITY, 1, 3, 1);
  conf_phase_case(GKYL_BASIS_MODAL_SERENDIPITY, 2, 2, 1);
  conf_phase_case(GKYL_BASIS_MODAL_SERENDIPITY, 2, 3, 1);
  conf_phase_case(GKYL_BASIS_MODAL_SERENDIPITY, 3, 3, 1);
  conf_phase_case(GKYL_BASIS_MODAL_SERENDIPITY, 1, 1, 2);
  conf_phase_case(GKYL_BASIS_MODAL_SERENDIPITY, 1, 2, 2);
  conf_phase_case(GKYL_BASIS_MODAL_SERENDIPITY, 1, 3, 2);
  conf_phase_case(GKYL_BASIS_MODAL_SERENDIPITY, 2, 2, 2);
  conf_phase_case(GKYL_BASIS_MODAL_SERENDIPITY, 2, 3, 2);
}

static void
test_mul_fast(void)
{
  for (int ndim = 1; ndim <= 3; ++ndim) {
    mul_case(ndim, 1);
    mul_case(ndim, 2);
  }
}

static void
test_fast_path_predicates(void)
{
  struct gkyl_basis tensor;
  gkyl_cart_modal_tensor(&tensor, 2, 2);
  TEST_CHECK(!gkyl_dg_bin_ops_mul_conf_phase_has_fast_cu(GKYL_BASIS_MODAL_TENSOR, 1, 1, 2));
  TEST_CHECK(!gkyl_dg_bin_ops_mul_has_fast_cu(GKYL_BASIS_MODAL_TENSOR, 2, 2));
  TEST_CHECK(!gkyl_dg_bin_ops_mul_has_fast_cu(GKYL_BASIS_MODAL_SERENDIPITY, 2, 3));
  TEST_CHECK(gkyl_dg_bin_ops_mul_conf_phase_has_fast_cu(GKYL_BASIS_MODAL_HYBRID, 2, 3, 1));
  TEST_CHECK(gkyl_dg_bin_ops_mul_conf_phase_has_fast_cu(GKYL_BASIS_MODAL_GKHYBRID, 3, 2, 1));
}

static void
test_empty_range_noop(void)
{
  struct gkyl_basis cbasis, pbasis;
  make_bases(GKYL_BASIS_MODAL_HYBRID, 1, 2, 1, &cbasis, &pbasis);
  int plo[3] = {0, 0, 0}, pup[3] = {-1, 0, 0};
  int clo[1] = {0}, cup[1] = {0};
  struct gkyl_range prange, crange;
  gkyl_range_init(&prange, 3, plo, pup);
  gkyl_range_init(&crange, 1, clo, cup);
  TEST_CHECK(prange.volume == 0);

  struct gkyl_array *cop = gkyl_array_new(GKYL_DOUBLE, cbasis.num_basis, crange.volume);
  struct gkyl_array *pop = gkyl_array_new(GKYL_DOUBLE, pbasis.num_basis, 1);
  struct gkyl_array *out = gkyl_array_new(GKYL_DOUBLE, pbasis.num_basis, 1);
  fill_seq(cop, 7.0);
  fill_seq(pop, 8.0);
  gkyl_array_clear(out, 42.0);
#ifdef GKYL_HAVE_CUDA
  struct gkyl_array *cop_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, cbasis.num_basis, crange.volume);
  struct gkyl_array *pop_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, pbasis.num_basis, 1);
  struct gkyl_array *out_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, pbasis.num_basis, 1);
  gkyl_array_copy(cop_d, cop);
  gkyl_array_copy(pop_d, pop);
  gkyl_array_clear(out_d, 42.0);
  gkyl_dg_mul_conf_phase_op_range(&cbasis, &pbasis, out_d, cop_d, pop_d, &crange, &prange);
  gkyl_array_copy(out, out_d);
  const double *o = (const double *)out->data;
  for (int k = 0; k < pbasis.num_basis; ++k) {
    TEST_CHECK(o[k] == 42.0);
  }
  gkyl_array_release(cop_d);
  gkyl_array_release(pop_d);
  gkyl_array_release(out_d);
#else
  TEST_CHECK(true);
#endif
  gkyl_array_release(cop);
  gkyl_array_release(pop);
  gkyl_array_release(out);
}

static void
test_subrange_ghost_preserved(void)
{
  struct gkyl_basis cbasis, pbasis;
  make_bases(GKYL_BASIS_MODAL_HYBRID, 1, 2, 1, &cbasis, &pbasis);
  const int pdim = 3;
  int parent_lo[3] = {0, 0, 0}, parent_up[3] = {2, 2, 2};
  int sub_lo[3] = {0, 0, 0}, sub_up[3] = {1, 1, 1};
  int cparent_lo[1] = {0}, cparent_up[1] = {2};
  int csub_lo[1] = {0}, csub_up[1] = {1};
  struct gkyl_range parent_prange, prange, parent_crange, crange;
  gkyl_range_init(&parent_prange, pdim, parent_lo, parent_up);
  gkyl_sub_range_init(&prange, &parent_prange, sub_lo, sub_up);
  gkyl_range_init(&parent_crange, 1, cparent_lo, cparent_up);
  gkyl_sub_range_init(&crange, &parent_crange, csub_lo, csub_up);
  TEST_CHECK(parent_prange.volume > prange.volume);

  struct gkyl_array *cop = gkyl_array_new(GKYL_DOUBLE, cbasis.num_basis, parent_crange.volume);
  struct gkyl_array *pop = gkyl_array_new(GKYL_DOUBLE, pbasis.num_basis, parent_prange.volume);
  struct gkyl_array *out_cpu = gkyl_array_new(GKYL_DOUBLE, pbasis.num_basis, parent_prange.volume);
  struct gkyl_array *out_gpu = gkyl_array_new(GKYL_DOUBLE, pbasis.num_basis, parent_prange.volume);
  fill_seq(cop, 11.0);
  fill_seq(pop, 13.0);
  gkyl_array_clear(out_cpu, -999.0);
  gkyl_array_clear(out_gpu, -999.0);

  gkyl_dg_mul_conf_phase_op_range(
    &cbasis, &pbasis, out_cpu, cop, pop, &crange, &prange
  );

#ifdef GKYL_HAVE_CUDA
  struct gkyl_array *cop_d =
    gkyl_array_cu_dev_new(GKYL_DOUBLE, cbasis.num_basis, parent_crange.volume);
  struct gkyl_array *pop_d =
    gkyl_array_cu_dev_new(GKYL_DOUBLE, pbasis.num_basis, parent_prange.volume);
  struct gkyl_array *out_d =
    gkyl_array_cu_dev_new(GKYL_DOUBLE, pbasis.num_basis, parent_prange.volume);
  gkyl_array_copy(cop_d, cop);
  gkyl_array_copy(pop_d, pop);
  gkyl_array_clear(out_d, -999.0);
  gkyl_dg_mul_conf_phase_op_range(
    &cbasis, &pbasis, out_d, cop_d, pop_d, &crange, &prange
  );
  gkyl_array_copy(out_gpu, out_d);

  int idx[GKYL_MAX_DIM];
  for (long l = 0; l < parent_prange.volume; ++l) {
    gkyl_range_inv_idx(&parent_prange, l, idx);
    const bool interior =
      idx[0] >= sub_lo[0] && idx[0] <= sub_up[0] && idx[1] >= sub_lo[1] &&
      idx[1] <= sub_up[1] && idx[2] >= sub_lo[2] && idx[2] <= sub_up[2];
    const double *g = (const double *)gkyl_array_cfetch(out_gpu, l);
    if (!interior) {
      for (int k = 0; k < pbasis.num_basis; ++k) {
        TEST_CHECK(g[k] == -999.0);
      }
    }
  }
  TEST_CHECK(rel_l2(out_gpu, out_cpu) < 1.0e-12);
  gkyl_array_release(cop_d);
  gkyl_array_release(pop_d);
  gkyl_array_release(out_d);
#else
  (void)out_gpu;
  TEST_CHECK(true);
#endif
  gkyl_array_release(cop);
  gkyl_array_release(pop);
  gkyl_array_release(out_cpu);
  gkyl_array_release(out_gpu);
}

// Regression for R4-02, R4-03, R4-04, R4-05:
// 1. Wide range [128,128,256,131072] (549,755,813,888 cells) must NOT wrap nblocks negative.
// 2. gkyl_cu_nblocks_capped must compute exact overflow-free block counts across INT_MAX ceilings.
// 3. Empty-range accumulate fallback must be a valid no-op without 0-dim CUDA launch.
// 4. Fast wrapper must not silently skip a nonempty range even if cached nblocks <= 0.
static void
test_wide_nblocks_and_empty_accum(void)
{
  int wide_shape[4] = {128, 128, 256, 131072};
  struct gkyl_range wide;
  gkyl_range_init_from_shape(&wide, 4, wide_shape);
  TEST_CHECK(wide.volume == 549755813888L);
  TEST_CHECK(wide.nblocks > 0);
  TEST_CHECK((unsigned long)wide.nblocks * (unsigned long)wide.nthreads <= UINT32_MAX);
  TEST_CHECK(gkyl_cu_nblocks_capped(wide.volume, 256, 65535) == 65535);
  TEST_CHECK(gkyl_cu_nblocks_capped(2147483646L, 128, INT_MAX) == 16777216);
  TEST_CHECK(gkyl_cu_nblocks_capped(2147483646L, 128, 65535) == 65535);
  TEST_CHECK(gkyl_cu_nblocks_capped(68719476736L, 32, 65535) == 65535);
  TEST_CHECK(gkyl_cu_nblocks_capped(8589934592L, 4, 65535) == 65535);
  TEST_CHECK(gkyl_cu_nblocks_capped(0, 256, 65535) == 0);

#ifdef GKYL_HAVE_CUDA
  struct gkyl_basis cbasis, pbasis;
  make_bases(GKYL_BASIS_MODAL_HYBRID, 1, 2, 1, &cbasis, &pbasis);
  int plo[3] = {0, 0, 0}, pup_empty[3] = {-1, 0, 0}, pup_one[3] = {0, 0, 0};
  int clo[1] = {0}, cup[1] = {0};
  struct gkyl_range prange_empty, prange_one, crange;
  gkyl_range_init(&prange_empty, 3, plo, pup_empty);
  gkyl_range_init(&prange_one, 3, plo, pup_one);
  gkyl_range_init(&crange, 1, clo, cup);

  struct gkyl_array *cop = gkyl_array_new(GKYL_DOUBLE, cbasis.num_basis, 1);
  struct gkyl_array *pop = gkyl_array_new(GKYL_DOUBLE, pbasis.num_basis, 1);
  struct gkyl_array *out = gkyl_array_new(GKYL_DOUBLE, pbasis.num_basis, 1);
  struct gkyl_array *ref = gkyl_array_new(GKYL_DOUBLE, pbasis.num_basis, 1);
  fill_seq(cop, 2.0);
  fill_seq(pop, 3.0);
  gkyl_array_clear(out, 42.0);
  gkyl_dg_mul_conf_phase_op_range(&cbasis, &pbasis, ref, cop, pop, &crange, &prange_one);

  struct gkyl_array *cop_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, cbasis.num_basis, 1);
  struct gkyl_array *pop_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, pbasis.num_basis, 1);
  struct gkyl_array *out_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, pbasis.num_basis, 1);
  gkyl_array_copy(cop_d, cop);
  gkyl_array_copy(pop_d, pop);
  gkyl_array_clear(out_d, 42.0);

  // R4-04: accumulate fallback on empty range must NOT launch a 0-dim grid.
  gkyl_dg_mul_conf_phase_op_accumulate_range(
    &cbasis, &pbasis, out_d, 1.5, cop_d, pop_d, &crange, &prange_empty
  );
  gkyl_array_copy(out, out_d);
  for (int k = 0; k < pbasis.num_basis; ++k) {
    TEST_CHECK(((const double *)out->data)[k] == 42.0);
  }

  // R4-02: nonempty range with corrupted negative cached nblocks must STILL execute.
  prange_one.nblocks = -2147483647;
  gkyl_array_clear(out_d, 0.0);
  gkyl_dg_mul_conf_phase_op_range(&cbasis, &pbasis, out_d, cop_d, pop_d, &crange, &prange_one);
  gkyl_array_copy(out, out_d);
  TEST_CHECK(rel_l2(out, ref) < 1.0e-12);

  gkyl_array_release(cop_d);
  gkyl_array_release(pop_d);
  gkyl_array_release(out_d);
  gkyl_array_release(cop);
  gkyl_array_release(pop);
  gkyl_array_release(out);
  gkyl_array_release(ref);
#endif
}

#ifdef GKYL_HAVE_CUDA
TEST_LIST = {
  {"conf_phase_fast", test_conf_phase_fast},
  {"mul_fast", test_mul_fast},
  {"fast_path_predicates", test_fast_path_predicates},
  {"empty_range_noop", test_empty_range_noop},
  {"subrange_ghost_preserved", test_subrange_ghost_preserved},
  {"wide_nblocks_and_empty_accum", test_wide_nblocks_and_empty_accum},
  {NULL, NULL},
};
#else
static void
test_cpu_stock_smoke(void)
{
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, 1, 1);
  TEST_CHECK(basis.num_basis == 2);
}

TEST_LIST = {
  {"cpu_stock_smoke", test_cpu_stock_smoke},
  {"wide_nblocks_and_empty_accum", test_wide_nblocks_and_empty_accum},
  {NULL, NULL},
};
#endif
