// Wave 6-B Vlasov radiation differential and activation unit test:
//   * Vlasov radiation (serendipity and tensor bases, Compton and curvature,
//     1v/2v/3v p=1/2/3), against the stock CPU path;
//   * Positive/negative activation predicates and empty-range sentinel no-ops
//     on both CPU-only and CUDA builds.
//
// PKPM limiter and io fast paths are tested separately in
// pkpm/unit/ctest_wave6_pkpm_limiter_io.c (linked directly against libg0pkpm).

#include <acutest.h>
#include <math.h>
#include <string.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_vlasov_calc_radiation.h>
#include <gkyl_dg_vlasov_calc_radiation_priv.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
#include <gkyl_vlasov_velocity_map.h>

static struct gkyl_array *
mkarr_host(long ncomp, long size)
{
  return gkyl_array_new(GKYL_DOUBLE, ncomp, size);
}

static void
fill_pattern(struct gkyl_array *a, double scale, double offset)
{
  for (long i = 0; i < a->size; ++i) {
    double *p = (double *)gkyl_array_fetch(a, i);
    for (long k = 0; k < a->ncomp; ++k) {
      p[k] = offset + scale * (0.25 + 0.013 * (double)((i * 7 + k) % 23) + 0.007 * (double)k);
    }
  }
}

static double
array_l2(const struct gkyl_array *a, const struct gkyl_range *rng)
{
  double norm = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, rng);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(rng, iter.idx);
    const double *pa = (const double *)gkyl_array_cfetch(a, loc);
    for (long k = 0; k < a->ncomp; ++k) {
      norm += pa[k] * pa[k];
    }
  }
  return sqrt(norm);
}

static double
rel_l2(const struct gkyl_array *a, const struct gkyl_array *b, const struct gkyl_range *rng)
{
  double err = 0.0, norm = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, rng);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(rng, iter.idx);
    const double *pa = (const double *)gkyl_array_cfetch(a, loc);
    const double *pb = (const double *)gkyl_array_cfetch(b, loc);
    for (long k = 0; k < a->ncomp; ++k) {
      double d = pa[k] - pb[k];
      err += d * d;
      norm += pb[k] * pb[k];
    }
  }
  return norm > 0.0 ? sqrt(err / norm) : sqrt(err);
}

static void
check_sentinel_all(const struct gkyl_array *a, const struct gkyl_range *rng, double sentinel)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, rng);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(rng, iter.idx);
    const double *p = (const double *)gkyl_array_cfetch(a, loc);
    for (long k = 0; k < a->ncomp; ++k) {
      TEST_CHECK(p[k] == sentinel);
    }
  }
}

static void
empty_range(struct gkyl_range *out, const struct gkyl_range *parent)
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

// CPU-only probe: Vlasov radiation empty-range no-op contract.
void
test_radiation_cpu_empty_range(void)
{
  double lo[2] = {-1.0, -1.0}, up[2] = {1.0, 1.0};
  int cells[2] = {2, 2}, ghost[2] = {1, 1};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 2, lo, up, cells);
  struct gkyl_range local, local_ext, empty;
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);
  empty_range(&empty, &local);

  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, 2, 1);
  struct gkyl_array *vmap = mkarr_host(8, local_ext.volume);
  struct gkyl_array *rad = mkarr_host(2 * basis.num_basis, local_ext.volume);
  fill_pattern(vmap, 0.5, 0.1);
  gkyl_array_clear(rad, 1.0);

  struct gkyl_vlasov_velocity_map vmap_obj;
  memset(&vmap_obj, 0, sizeof(vmap_obj));
  vmap_obj.vmap = vmap;

  gkyl_dg_vlasov_calc_radiation(
    &grid, &basis, &empty, GKYL_VM_CURVATURE_RADIATION, &vmap_obj, 2.5, 0.3, rad, false
  );
  check_sentinel_all(rad, &local, 1.0);

  gkyl_array_release(rad);
  gkyl_array_release(vmap);
}

#ifdef GKYL_HAVE_CUDA

void
test_radiation_predicates(void)
{
  TEST_CHECK(gkyl_dg_vlasov_calc_radiation_has_fast_cu(
    GKYL_BASIS_MODAL_SERENDIPITY, 1, 1, GKYL_VM_COMPTON_RADIATION
  ));
  TEST_CHECK(gkyl_dg_vlasov_calc_radiation_has_fast_cu(
    GKYL_BASIS_MODAL_SERENDIPITY, 1, 3, GKYL_VM_CURVATURE_RADIATION
  ));
  TEST_CHECK(gkyl_dg_vlasov_calc_radiation_has_fast_cu(
    GKYL_BASIS_MODAL_SERENDIPITY, 3, 2, GKYL_VM_CURVATURE_RADIATION
  ));
  TEST_CHECK(gkyl_dg_vlasov_calc_radiation_has_fast_cu(
    GKYL_BASIS_MODAL_TENSOR, 2, 2, GKYL_VM_COMPTON_RADIATION
  ));
  TEST_CHECK(gkyl_dg_vlasov_calc_radiation_has_fast_cu(
    GKYL_BASIS_MODAL_TENSOR, 3, 2, GKYL_VM_CURVATURE_RADIATION
  ));
  TEST_CHECK(!gkyl_dg_vlasov_calc_radiation_has_fast_cu(
    GKYL_BASIS_MODAL_SERENDIPITY, 2, 3, GKYL_VM_COMPTON_RADIATION
  ));
  TEST_CHECK(!gkyl_dg_vlasov_calc_radiation_has_fast_cu(
    GKYL_BASIS_MODAL_TENSOR, 3, 3, GKYL_VM_CURVATURE_RADIATION
  ));
  TEST_CHECK(!gkyl_dg_vlasov_calc_radiation_has_fast_cu(
    GKYL_BASIS_MODAL_SERENDIPITY, 4, 1, GKYL_VM_COMPTON_RADIATION
  ));
  TEST_CHECK(!gkyl_dg_vlasov_calc_radiation_has_fast_cu(
    GKYL_BASIS_MODAL_TENSOR, 1, 1, (enum gkyl_vlasov_radiation_id)999
  ));
}

static void
run_radiation_parity(
  int vdim, int poly_order, enum gkyl_basis_type b_type,
  enum gkyl_vlasov_radiation_id radiation_id
)
{
  double lo[3] = {-1.0, -1.0, -1.0}, up[3] = {1.0, 1.0, 1.0};
  int cells[3] = {2, 3, 2};
  int ghost[3] = {1, 1, 1};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, vdim, lo, up, cells);
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  struct gkyl_basis basis;
  if (b_type == GKYL_BASIS_MODAL_SERENDIPITY) {
    gkyl_cart_modal_serendip(&basis, vdim, poly_order);
  } else {
    gkyl_cart_modal_tensor(&basis, vdim, poly_order);
  }

  long vmap_nc = 4 * vdim;
  struct gkyl_array *vmap_h = mkarr_host(vmap_nc, local_ext.volume);
  struct gkyl_array *vmap_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, vmap_nc, local_ext.volume);
  for (long i = 0; i < local_ext.volume; ++i) {
    double *p = (double *)gkyl_array_fetch(vmap_h, i);
    for (long k = 0; k < vmap_nc; ++k) {
      p[k] = 0.15 * (double)(k + 1) + 0.003 * (double)(i % 13) - 0.5;
    }
  }
  gkyl_array_copy(vmap_d, vmap_h);

  struct gkyl_vlasov_velocity_map vmap_obj_h;
  struct gkyl_vlasov_velocity_map vmap_obj_d;
  memset(&vmap_obj_h, 0, sizeof(vmap_obj_h));
  memset(&vmap_obj_d, 0, sizeof(vmap_obj_d));
  vmap_obj_h.vmap = vmap_h;
  vmap_obj_d.vmap = vmap_d;

  struct gkyl_array *rad_h = mkarr_host(vdim * basis.num_basis, local_ext.volume);
  struct gkyl_array *rad_d =
    gkyl_array_cu_dev_new(GKYL_DOUBLE, vdim * basis.num_basis, local_ext.volume);
  gkyl_array_clear(rad_h, 0.0);
  gkyl_array_clear(rad_d, 0.0);

  gkyl_dg_vlasov_calc_radiation(
    &grid, &basis, &local, radiation_id, &vmap_obj_h, 2.5, 0.3, rad_h, false
  );
  gkyl_dg_vlasov_calc_radiation(
    &grid, &basis, &local, radiation_id, &vmap_obj_d, 2.5, 0.3, rad_d, true
  );

  struct gkyl_array *rad_g = mkarr_host(vdim * basis.num_basis, local_ext.volume);
  gkyl_array_copy(rad_g, rad_d);
  TEST_CHECK(array_l2(rad_h, &local) > 0.0);
  double err = rel_l2(rad_g, rad_h, &local);
  TEST_CHECK(err < 1e-12);
  TEST_MSG("radiation vdim=%d p=%d type=%d id=%d rel_l2=%.3e", vdim, poly_order, (int)b_type,
           (int)radiation_id, err);

  struct gkyl_range empty;
  empty_range(&empty, &local);
  gkyl_array_clear(rad_d, 1.0);
  gkyl_dg_vlasov_calc_radiation(
    &grid, &basis, &empty, radiation_id, &vmap_obj_d, 2.5, 0.3, rad_d, true
  );
  gkyl_array_copy(rad_g, rad_d);
  check_sentinel_all(rad_g, &local, 1.0);

  gkyl_array_release(rad_g);
  gkyl_array_release(rad_h);
  gkyl_array_release(rad_d);
  gkyl_array_release(vmap_h);
  gkyl_array_release(vmap_d);
}

void
test_radiation_ser(void)
{
  run_radiation_parity(1, 1, GKYL_BASIS_MODAL_SERENDIPITY, GKYL_VM_COMPTON_RADIATION);
  run_radiation_parity(1, 3, GKYL_BASIS_MODAL_SERENDIPITY, GKYL_VM_CURVATURE_RADIATION);
  run_radiation_parity(2, 1, GKYL_BASIS_MODAL_SERENDIPITY, GKYL_VM_CURVATURE_RADIATION);
  run_radiation_parity(3, 2, GKYL_BASIS_MODAL_SERENDIPITY, GKYL_VM_COMPTON_RADIATION);
  run_radiation_parity(3, 2, GKYL_BASIS_MODAL_SERENDIPITY, GKYL_VM_CURVATURE_RADIATION);
}

void
test_radiation_tensor(void)
{
  run_radiation_parity(1, 2, GKYL_BASIS_MODAL_TENSOR, GKYL_VM_CURVATURE_RADIATION);
  run_radiation_parity(1, 3, GKYL_BASIS_MODAL_TENSOR, GKYL_VM_COMPTON_RADIATION);
  run_radiation_parity(2, 2, GKYL_BASIS_MODAL_TENSOR, GKYL_VM_COMPTON_RADIATION);
  run_radiation_parity(3, 2, GKYL_BASIS_MODAL_TENSOR, GKYL_VM_CURVATURE_RADIATION);
}

#endif // GKYL_HAVE_CUDA

TEST_LIST = {
  {"radiation_cpu_empty_range", test_radiation_cpu_empty_range},
#ifdef GKYL_HAVE_CUDA
  {"radiation_predicates", test_radiation_predicates},
  {"radiation_ser", test_radiation_ser},
  {"radiation_tensor", test_radiation_tensor},
#endif
  {NULL, NULL}
};
