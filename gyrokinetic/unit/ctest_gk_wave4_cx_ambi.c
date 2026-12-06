// Parity and positive fast-path activation tests for Wave 4 Unit W4-A:
//   - gyrokinetic/zero/dg_cx_cu.cu        (direct non-RDC sigma_cx kernels)
//   - gyrokinetic/zero/ambi_bolt_potential_cu.cu (direct non-RDC p2 kernels)
//
// dg_cx is checked on GPU vs CPU for all five supported (cdim, poly_order)
// combinations: 1x p1, 1x p2, 2x p1, 2x p2, 3x p1. Each case verifies
// rel_l2 < 1e-12 over the updated range, bit-exact preservation of the
// output ghost cells (sentinel values), and that an empty conf_rng is a
// no-op.
//
// ambi_bolt_potential is checked on GPU vs CPU for 1x p1, 1x p2, 2x p1,
// 2x p2 and 3x p1: sheath_calc at both the lower and upper field-line
// edges, and phi_calc. Each comparison uses rel_l2 < 1e-12 over the
// updated range and verifies bit-exact ghost preservation.
//
// Positive activation: the private structs expose use_direct_cu, which the
// GPU constructors/dispatchers set when the self-contained -rdc=false fast
// path is selected.

#include <acutest.h>

#include <gkyl_alloc.h>
#include <gkyl_ambi_bolt_potential.h>
#include <gkyl_ambi_bolt_potential_priv.h>
#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_cx.h>
#include <gkyl_dg_cx_priv.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#ifdef GKYL_HAVE_CUDA

static uint64_t w4a_rng = 0x9e3779b97f4a7c15ull;

static double
w4a_rand(double lo, double hi)
{
  w4a_rng ^= w4a_rng >> 12;
  w4a_rng ^= w4a_rng << 25;
  w4a_rng ^= w4a_rng >> 27;
  uint64_t r = w4a_rng * 0x2545f4914f6cdd1dull;
  return lo + (hi - lo) * (double)(r >> 11) * 0x1.0p-53;
}

static double
w4a_sentinel(long i)
{
  return 1000.0 + 0.125 * (double)(i + 1);
}

static struct gkyl_array *
w4a_random_array(long ncomp, long size, double lo, double hi)
{
  struct gkyl_array *arr = gkyl_array_new(GKYL_DOUBLE, ncomp, size);
  double *d = arr->data;
  for (long i = 0; i < ncomp * size; ++i) {
    d[i] = w4a_rand(lo, hi);
  }
  return arr;
}

static struct gkyl_array *
w4a_positive_dg_array(long nb, long size, double lo0, double hi0, double amp)
{
  struct gkyl_array *arr = gkyl_array_new(GKYL_DOUBLE, nb, size);
  double *d = arr->data;
  for (long i = 0; i < size; ++i) {
    d[i * nb + 0] = w4a_rand(lo0, hi0);
    for (long k = 1; k < nb; ++k) {
      d[i * nb + k] = w4a_rand(-amp, amp);
    }
  }
  return arr;
}

static struct gkyl_array *
w4a_sentinel_array(long ncomp, long size)
{
  struct gkyl_array *arr = gkyl_array_new(GKYL_DOUBLE, ncomp, size);
  double *d = arr->data;
  for (long i = 0; i < ncomp * size; ++i) {
    d[i] = w4a_sentinel(i);
  }
  return arr;
}

static struct gkyl_array *
w4a_clone(const struct gkyl_array *src)
{
  struct gkyl_array *dst = gkyl_array_new(src->type, src->ncomp, src->size);
  gkyl_array_copy(dst, src);
  return dst;
}

static struct gkyl_array *
w4a_to_dev(const struct gkyl_array *ho)
{
  struct gkyl_array *dev = gkyl_array_cu_dev_new(ho->type, ho->ncomp, ho->size);
  gkyl_array_copy(dev, ho);
  return dev;
}

static struct gkyl_array *
w4a_to_ho(const struct gkyl_array *dev)
{
  struct gkyl_array *ho = gkyl_array_new(dev->type, dev->ncomp, dev->size);
  gkyl_array_copy(ho, dev);
  return ho;
}

static bool
w4a_is_finite(double x)
{
  uint64_t bits;
  memcpy(&bits, &x, sizeof(bits));
  return ((bits >> 52) & 0x7ff) != 0x7ff;
}

// Scaled relative L2 norm over an update range whose indices map into arr_r.
static double
w4a_rel_l2(const struct gkyl_array *spec, const struct gkyl_array *ref,
           const struct gkyl_range *iter_r, const struct gkyl_range *arr_r)
{
  const double *sd = spec->data, *rd = ref->data;
  double d_scale = 0.0, d_ssq = 0.0, r_scale = 0.0, r_ssq = 0.0;
  bool finite = true;

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, iter_r);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(arr_r, iter.idx);
    const double *s = (const double *)gkyl_array_cfetch(spec, loc);
    const double *r = (const double *)gkyl_array_cfetch(ref, loc);
    for (long k = 0; k < (long)spec->ncomp; ++k) {
      double diff = s[k] - r[k];
      finite = finite && w4a_is_finite(s[k]) && w4a_is_finite(r[k]) && w4a_is_finite(diff);
      double ad = fabs(diff), ar = fabs(r[k]);
      if (ad > 0.0) {
        if (d_scale < ad) {
          double t = d_scale / ad;
          d_ssq = 1.0 + d_ssq * t * t;
          d_scale = ad;
        } else {
          double t = ad / d_scale;
          d_ssq += t * t;
        }
      }
      if (ar > 0.0) {
        if (r_scale < ar) {
          double t = r_scale / ar;
          r_ssq = 1.0 + r_ssq * t * t;
          r_scale = ar;
        } else {
          double t = ar / r_scale;
          r_ssq += t * t;
        }
      }
    }
  }
  (void)sd;
  (void)rd;
  if (!finite) {
    return DBL_MAX;
  }
  if (r_scale == 0.0) {
    return d_scale == 0.0 ? 0.0 : DBL_MAX;
  }
  return (d_scale / r_scale) * sqrt(d_ssq / r_ssq);
}

// True if every cell of arr outside update_r still holds the sentinel pattern.
static bool
w4a_ghosts_preserved(const struct gkyl_array *arr, const struct gkyl_range *update_r,
                     const struct gkyl_range *arr_r)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, arr_r);
  while (gkyl_range_iter_next(&iter)) {
    if (gkyl_range_contains_idx(update_r, iter.idx)) {
      continue;
    }
    long loc = gkyl_range_idx(arr_r, iter.idx);
    const double *a = (const double *)gkyl_array_cfetch(arr, loc);
    for (long k = 0; k < (long)arr->ncomp; ++k) {
      if (a[k] != w4a_sentinel(loc * (long)arr->ncomp + k)) {
        return false;
      }
    }
  }
  return true;
}

static bool
w4a_all_sentinel(const struct gkyl_array *arr)
{
  const double *d = arr->data;
  for (long i = 0; i < (long)(arr->ncomp * arr->size); ++i) {
    if (d[i] != w4a_sentinel(i)) {
      return false;
    }
  }
  return true;
}

static void
w4a_make_grid(int cdim, struct gkyl_rect_grid *grid, struct gkyl_range *local,
              struct gkyl_range *local_ext)
{
  double lower[3] = {-1.0, -0.75, -0.5};
  double upper[3] = {1.0, 0.75, 0.5};
  int cells[3] = {4, 3, 2};
  int ghost[3] = {1, 1, 1};
  gkyl_rect_grid_init(grid, cdim, lower, upper, cells);
  gkyl_create_grid_ranges(grid, ghost, local_ext, local);
}

// ---------------------------------------------------------------------------
// dg_cx parity
// ---------------------------------------------------------------------------

static void
w4a_cx_case(int cdim, int poly_order)
{
  struct gkyl_rect_grid grid;
  struct gkyl_range local, local_ext;
  w4a_make_grid(cdim, &grid, &local, &local_ext);

  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, cdim, poly_order);
  long nb = basis.num_basis;
  long vol = local_ext.volume;

  struct gkyl_dg_cx_inp inp = {
    .cbasis = &basis,
    .conf_rng = &local,
    .conf_rng_ext = &local_ext,
    .vt_sq_ion_min = 1.0,
    .vt_sq_neut_min = 1.0,
    .type_ion = GKYL_ION_D,
  };
  struct gkyl_dg_cx *cx_ho = gkyl_dg_cx_new(&inp, false);
  struct gkyl_dg_cx *cx_gpu = gkyl_dg_cx_new(&inp, true);

  // Positive activation gate.
  TEST_CHECK(cx_gpu->use_direct_cu);
  TEST_MSG("dg_cx %dx p%d direct GPU path not selected", cdim, poly_order);

  struct gkyl_array *ion_ho = w4a_random_array(3 * nb, vol, 0.5, 2.0);
  struct gkyl_array *neut_ho = w4a_random_array(5 * nb, vol, 0.5, 2.0);
  struct gkyl_array *upar_ho = w4a_random_array(3 * nb, vol, -1.0, 1.0);
  struct gkyl_array *coef0 = w4a_sentinel_array(nb, vol);

  struct gkyl_array *ion_dev = w4a_to_dev(ion_ho);
  struct gkyl_array *neut_dev = w4a_to_dev(neut_ho);
  struct gkyl_array *upar_dev = w4a_to_dev(upar_ho);
  struct gkyl_array *coef_cpu = w4a_clone(coef0);
  struct gkyl_array *coef_dev = w4a_to_dev(coef0);

  gkyl_dg_cx_coll(cx_ho, ion_ho, neut_ho, upar_ho, coef_cpu, NULL);
  gkyl_dg_cx_coll(cx_gpu, ion_dev, neut_dev, upar_dev, coef_dev, NULL);
  checkCuda(cudaGetLastError());
  checkCuda(cudaDeviceSynchronize());

  struct gkyl_array *coef_gpu = w4a_to_ho(coef_dev);
  double rel = w4a_rel_l2(coef_gpu, coef_cpu, &local, &local_ext);
  TEST_CHECK(rel < 1e-12);
  TEST_MSG("dg_cx %dx p%d rel_l2=%g", cdim, poly_order, rel);
  TEST_CHECK(w4a_ghosts_preserved(coef_gpu, &local, &local_ext));
  TEST_CHECK(w4a_ghosts_preserved(coef_cpu, &local, &local_ext));

  // Empty conf_rng must leave the output untouched on both paths.
  int elo[3], eup[3];
  for (int d = 0; d < cdim; ++d) {
    elo[d] = local.upper[d] + 1;
    eup[d] = local.lower[d] - 1;
  }
  struct gkyl_range empty;
  gkyl_range_init(&empty, cdim, elo, eup);
  empty.nblocks = 0;
  empty.nthreads = 0;
  TEST_CHECK(empty.volume == 0);

  struct gkyl_array *coef_empty0 = w4a_sentinel_array(nb, vol);
  struct gkyl_array *coef_empty_cpu = w4a_clone(coef_empty0);
  struct gkyl_array *coef_empty_dev = w4a_to_dev(coef_empty0);

  const struct gkyl_range *saved_ho = cx_ho->conf_rng;
  const struct gkyl_range *saved_gpu = cx_gpu->conf_rng;
  cx_ho->conf_rng = &empty;
  cx_gpu->conf_rng = &empty;

  gkyl_dg_cx_coll(cx_ho, ion_ho, neut_ho, upar_ho, coef_empty_cpu, NULL);
  gkyl_dg_cx_coll(cx_gpu, ion_dev, neut_dev, upar_dev, coef_empty_dev, NULL);
  checkCuda(cudaGetLastError());
  checkCuda(cudaDeviceSynchronize());

  struct gkyl_array *coef_empty_gpu = w4a_to_ho(coef_empty_dev);
  TEST_CHECK(w4a_all_sentinel(coef_empty_cpu));
  TEST_CHECK(w4a_all_sentinel(coef_empty_gpu));
  TEST_MSG("dg_cx %dx p%d empty range was not a no-op", cdim, poly_order);

  cx_ho->conf_rng = saved_ho;
  cx_gpu->conf_rng = saved_gpu;

  gkyl_array_release(coef_empty_gpu);
  gkyl_array_release(coef_empty_dev);
  gkyl_array_release(coef_empty_cpu);
  gkyl_array_release(coef_empty0);
  gkyl_array_release(coef_gpu);
  gkyl_array_release(coef_dev);
  gkyl_array_release(coef_cpu);
  gkyl_array_release(upar_dev);
  gkyl_array_release(neut_dev);
  gkyl_array_release(ion_dev);
  gkyl_array_release(coef0);
  gkyl_array_release(upar_ho);
  gkyl_array_release(neut_ho);
  gkyl_array_release(ion_ho);
  gkyl_dg_cx_release(cx_gpu);
  gkyl_dg_cx_release(cx_ho);
}

// ---------------------------------------------------------------------------
// ambi_bolt_potential parity
// ---------------------------------------------------------------------------

static void
w4a_ambi_case(int cdim, int poly_order)
{
  struct gkyl_rect_grid grid;
  struct gkyl_range local, local_ext;
  w4a_make_grid(cdim, &grid, &local, &local_ext);

  int ghost[3] = {1, 1, 1};
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, cdim, poly_order);
  long nb = basis.num_basis;
  long vol = local_ext.volume;

  double mass_e = 1.0, charge_e = -1.0, temp_e = 1.0;
  struct gkyl_ambi_bolt_potential *ambi_ho =
    gkyl_ambi_bolt_potential_new(&grid, &basis, mass_e, charge_e, temp_e, false);
  struct gkyl_ambi_bolt_potential *ambi_gpu =
    gkyl_ambi_bolt_potential_new(&grid, &basis, mass_e, charge_e, temp_e, true);

  struct gkyl_array *cmag_ho = w4a_positive_dg_array(nb, vol, 2.5, 4.0, 0.05);
  struct gkyl_array *jac_ho = w4a_positive_dg_array(nb, vol, 2.5, 4.0, 0.05);
  struct gkyl_array *m0i_ho = w4a_positive_dg_array(nb, vol, 2.5, 4.0, 0.05);
  struct gkyl_array *Jm0i_ho = w4a_positive_dg_array(nb, vol, 2.5, 4.0, 0.05);
  struct gkyl_array *gammai_ho = w4a_positive_dg_array(nb, vol, 2.5, 4.0, 0.05);

  struct gkyl_array *cmag_dev = w4a_to_dev(cmag_ho);
  struct gkyl_array *jac_dev = w4a_to_dev(jac_ho);
  struct gkyl_array *m0i_dev = w4a_to_dev(m0i_ho);
  struct gkyl_array *Jm0i_dev = w4a_to_dev(Jm0i_ho);
  struct gkyl_array *gammai_dev = w4a_to_dev(gammai_ho);

  int dir = cdim - 1;
  struct gkyl_range lower_skin, lower_ghost, upper_skin, upper_ghost;
  gkyl_skin_ghost_ranges(
    &lower_skin, &lower_ghost, dir, GKYL_LOWER_EDGE, &local_ext, ghost
  );
  gkyl_skin_ghost_ranges(
    &upper_skin, &upper_ghost, dir, GKYL_UPPER_EDGE, &local_ext, ghost
  );

  struct gkyl_array *sv0 = w4a_sentinel_array(2 * nb, vol);

  // Lower edge.
  struct gkyl_array *sv_lo_cpu = w4a_clone(sv0);
  struct gkyl_array *sv_lo_dev = w4a_to_dev(sv0);
  gkyl_ambi_bolt_potential_sheath_calc(
    ambi_ho, GKYL_LOWER_EDGE, &lower_skin, &lower_ghost, cmag_ho, jac_ho, gammai_ho, m0i_ho,
    Jm0i_ho, sv_lo_cpu
  );
  gkyl_ambi_bolt_potential_sheath_calc(
    ambi_gpu, GKYL_LOWER_EDGE, &lower_skin, &lower_ghost, cmag_dev, jac_dev, gammai_dev,
    m0i_dev, Jm0i_dev, sv_lo_dev
  );
  checkCuda(cudaGetLastError());
  checkCuda(cudaDeviceSynchronize());

  TEST_CHECK(ambi_gpu->use_direct_cu);
  TEST_MSG("ambi_bolt %dx p%d direct GPU sheath path not selected", cdim, poly_order);

  struct gkyl_array *sv_lo_gpu = w4a_to_ho(sv_lo_dev);
  double rel_lo = w4a_rel_l2(sv_lo_gpu, sv_lo_cpu, &lower_ghost, &local_ext);
  TEST_CHECK(rel_lo < 1e-12);
  TEST_MSG("ambi_bolt %dx p%d lower sheath rel_l2=%g", cdim, poly_order, rel_lo);
  TEST_CHECK(w4a_ghosts_preserved(sv_lo_gpu, &lower_ghost, &local_ext));
  TEST_CHECK(w4a_ghosts_preserved(sv_lo_cpu, &lower_ghost, &local_ext));

  // Upper edge.
  struct gkyl_array *sv_hi_cpu = w4a_clone(sv0);
  struct gkyl_array *sv_hi_dev = w4a_to_dev(sv0);
  gkyl_ambi_bolt_potential_sheath_calc(
    ambi_ho, GKYL_UPPER_EDGE, &upper_skin, &upper_ghost, cmag_ho, jac_ho, gammai_ho, m0i_ho,
    Jm0i_ho, sv_hi_cpu
  );
  gkyl_ambi_bolt_potential_sheath_calc(
    ambi_gpu, GKYL_UPPER_EDGE, &upper_skin, &upper_ghost, cmag_dev, jac_dev, gammai_dev,
    m0i_dev, Jm0i_dev, sv_hi_dev
  );
  checkCuda(cudaGetLastError());
  checkCuda(cudaDeviceSynchronize());

  struct gkyl_array *sv_hi_gpu = w4a_to_ho(sv_hi_dev);
  double rel_hi = w4a_rel_l2(sv_hi_gpu, sv_hi_cpu, &upper_ghost, &local_ext);
  TEST_CHECK(rel_hi < 1e-12);
  TEST_MSG("ambi_bolt %dx p%d upper sheath rel_l2=%g", cdim, poly_order, rel_hi);
  TEST_CHECK(w4a_ghosts_preserved(sv_hi_gpu, &upper_ghost, &local_ext));
  TEST_CHECK(w4a_ghosts_preserved(sv_hi_cpu, &upper_ghost, &local_ext));

  // phi_calc. The lower sheath values are used by both the host and device
  // paths (the GPU lower output is an identical copy up to roundoff).
  struct gkyl_array *phi0 = w4a_sentinel_array(nb, vol);
  struct gkyl_array *phi_cpu = w4a_clone(phi0);
  struct gkyl_array *phi_dev = w4a_to_dev(phi0);
  gkyl_ambi_bolt_potential_phi_calc(ambi_ho, &local, &local_ext, m0i_ho, sv_lo_cpu, phi_cpu);
  gkyl_ambi_bolt_potential_phi_calc(ambi_gpu, &local, &local_ext, m0i_dev, sv_lo_dev, phi_dev);
  checkCuda(cudaGetLastError());
  checkCuda(cudaDeviceSynchronize());

  struct gkyl_array *phi_gpu = w4a_to_ho(phi_dev);
  double rel_phi = w4a_rel_l2(phi_gpu, phi_cpu, &local, &local_ext);
  TEST_CHECK(rel_phi < 1e-12);
  TEST_MSG("ambi_bolt %dx p%d phi rel_l2=%g", cdim, poly_order, rel_phi);
  TEST_CHECK(w4a_ghosts_preserved(phi_gpu, &local, &local_ext));
  TEST_CHECK(w4a_ghosts_preserved(phi_cpu, &local, &local_ext));
  TEST_CHECK(ambi_gpu->use_direct_cu);

  // Empty range with zero launch dimensions must be a clean no-op (no CUDA error)
  // for both lower/upper sheath_calc and phi_calc across p1 and p2.
  int elo[3], eup[3];
  for (int d = 0; d < cdim; ++d) {
    elo[d] = local.upper[d] + 1;
    eup[d] = local.lower[d] - 1;
  }
  struct gkyl_range empty;
  gkyl_range_init(&empty, cdim, elo, eup);
  empty.nblocks = 0;
  empty.nthreads = 0;
  TEST_CHECK(empty.volume == 0);

  struct gkyl_array *sv_emp_dev = w4a_to_dev(sv0);
  gkyl_ambi_bolt_potential_sheath_calc(
    ambi_gpu, GKYL_LOWER_EDGE, &empty, &empty, cmag_dev, jac_dev, gammai_dev, m0i_dev, Jm0i_dev,
    sv_emp_dev
  );
  TEST_CHECK(cudaGetLastError() == cudaSuccess);
  gkyl_ambi_bolt_potential_sheath_calc(
    ambi_gpu, GKYL_UPPER_EDGE, &empty, &empty, cmag_dev, jac_dev, gammai_dev, m0i_dev, Jm0i_dev,
    sv_emp_dev
  );
  TEST_CHECK(cudaGetLastError() == cudaSuccess);
  checkCuda(cudaDeviceSynchronize());
  struct gkyl_array *sv_emp_gpu = w4a_to_ho(sv_emp_dev);
  TEST_CHECK(w4a_all_sentinel(sv_emp_gpu));

  struct gkyl_array *phi_emp_dev = w4a_to_dev(phi0);
  gkyl_ambi_bolt_potential_phi_calc(ambi_gpu, &empty, &local_ext, m0i_dev, sv_lo_dev, phi_emp_dev);
  TEST_CHECK(cudaGetLastError() == cudaSuccess);
  checkCuda(cudaDeviceSynchronize());
  struct gkyl_array *phi_emp_gpu = w4a_to_ho(phi_emp_dev);
  TEST_CHECK(w4a_all_sentinel(phi_emp_gpu));

  gkyl_array_release(phi_emp_gpu);
  gkyl_array_release(phi_emp_dev);
  gkyl_array_release(sv_emp_gpu);
  gkyl_array_release(sv_emp_dev);

  gkyl_array_release(phi_gpu);
  gkyl_array_release(phi_dev);
  gkyl_array_release(phi_cpu);
  gkyl_array_release(phi0);
  gkyl_array_release(sv_hi_gpu);
  gkyl_array_release(sv_hi_dev);
  gkyl_array_release(sv_hi_cpu);
  gkyl_array_release(sv_lo_gpu);
  gkyl_array_release(sv_lo_dev);
  gkyl_array_release(sv_lo_cpu);
  gkyl_array_release(sv0);
  gkyl_array_release(gammai_dev);
  gkyl_array_release(Jm0i_dev);
  gkyl_array_release(m0i_dev);
  gkyl_array_release(jac_dev);
  gkyl_array_release(cmag_dev);
  gkyl_array_release(gammai_ho);
  gkyl_array_release(Jm0i_ho);
  gkyl_array_release(m0i_ho);
  gkyl_array_release(jac_ho);
  gkyl_array_release(cmag_ho);
  gkyl_ambi_bolt_potential_release(ambi_gpu);
  gkyl_ambi_bolt_potential_release(ambi_ho);
}

static void test_cx_1x_p1(void) { w4a_cx_case(1, 1); }
static void test_cx_1x_p2(void) { w4a_cx_case(1, 2); }
static void test_cx_2x_p1(void) { w4a_cx_case(2, 1); }
static void test_cx_2x_p2(void) { w4a_cx_case(2, 2); }
static void test_cx_3x_p1(void) { w4a_cx_case(3, 1); }

static void test_ambi_1x_p1(void) { w4a_ambi_case(1, 1); }
static void test_ambi_1x_p2(void) { w4a_ambi_case(1, 2); }
static void test_ambi_2x_p1(void) { w4a_ambi_case(2, 1); }
static void test_ambi_2x_p2(void) { w4a_ambi_case(2, 2); }
static void test_ambi_3x_p1(void) { w4a_ambi_case(3, 1); }
static void test_ambi_3x_p2(void) { w4a_ambi_case(3, 2); }

#else

static void
test_cpu_stub(void)
{
  TEST_CHECK(true);
}

#endif

TEST_LIST = {
#ifdef GKYL_HAVE_CUDA
  {"cx_1x_p1", test_cx_1x_p1},
  {"cx_1x_p2", test_cx_1x_p2},
  {"cx_2x_p1", test_cx_2x_p1},
  {"cx_2x_p2", test_cx_2x_p2},
  {"cx_3x_p1", test_cx_3x_p1},
  {"ambi_1x_p1", test_ambi_1x_p1},
  {"ambi_1x_p2", test_ambi_1x_p2},
  {"ambi_2x_p1", test_ambi_2x_p1},
  {"ambi_2x_p2", test_ambi_2x_p2},
  {"ambi_3x_p1", test_ambi_3x_p1},
  {"ambi_3x_p2", test_ambi_3x_p2},
#else
  {"cpu_stub", test_cpu_stub},
#endif
  {NULL, NULL}
};
