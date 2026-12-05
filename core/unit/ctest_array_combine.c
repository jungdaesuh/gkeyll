#include <acutest.h>

#include <gkyl_array.h>
#include <gkyl_array_combine.h>
#include <gkyl_array_ops.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>

#include <math.h>
#include <string.h>

static struct gkyl_array *
mkarr(bool use_gpu, long nc, long size)
{
  return use_gpu ? gkyl_array_cu_dev_new(GKYL_DOUBLE, nc, size) :
                   gkyl_array_new(GKYL_DOUBLE, nc, size);
}

// Fill a host array with pseudo-random values of both signs and magnitudes 2^-20..2^20, so that
// the rounding of the products in a combine matters.
static void
fill_mixed(struct gkyl_array *arr, unsigned long seed)
{
  double *arr_d = arr->data;
  for (size_t i = 0; i < arr->size * arr->ncomp; ++i) {
    seed = seed * 6364136223846793005ul + 1442695040888963407ul;
    double u = (double)(seed >> 11) / 9007199254740992.0;
    int expo = (int)((seed >> 3) % 41) - 20;
    arr_d[i] = (u - 0.5) * ldexp(1.0, expo);
  }
}

// Compare gkyl_array_combine with gkyl_array_set followed by gkyl_array_accumulate, bit for
// bit, with a distinct output and in place (out = arr1), on host or device arrays.
static void
check_vs_two_calls_sz(bool use_gpu, int ncomp, int size, double c1, double c2)
{
  struct gkyl_array *a1_ho = mkarr(false, ncomp, size), *a2_ho = mkarr(false, ncomp, size);
  fill_mixed(a1_ho, 1);
  fill_mixed(a2_ho, 2);
  struct gkyl_array *a1 = mkarr(use_gpu, ncomp, size), *a2 = mkarr(use_gpu, ncomp, size);
  struct gkyl_array *ref = mkarr(use_gpu, ncomp, size), *out = mkarr(use_gpu, ncomp, size);
  gkyl_array_copy(a1, a1_ho);
  gkyl_array_copy(a2, a2_ho);

  gkyl_array_accumulate(gkyl_array_set(ref, c1, a1), c2, a2);
  struct gkyl_array *ref_ho = mkarr(false, ncomp, size), *out_ho = mkarr(false, ncomp, size);
  gkyl_array_copy(ref_ho, ref);
  size_t nbytes = sizeof(double) * ncomp * size;

  TEST_CHECK(gkyl_array_combine(out, c1, a1, c2, a2) == out);
  gkyl_array_copy(out_ho, out);
  TEST_CHECK(memcmp(out_ho->data, ref_ho->data, nbytes) == 0);

  gkyl_array_copy(out, a1);
  gkyl_array_combine(out, c1, out, c2, a2);
  gkyl_array_copy(out_ho, out);
  TEST_CHECK(memcmp(out_ho->data, ref_ho->data, nbytes) == 0);

  // The value itself, within the rounding of the two-step form.
  const double *a1_d = a1_ho->data, *a2_d = a2_ho->data, *out_d = out_ho->data;
  for (int i = 0; i < ncomp * size; ++i) {
    double exact = c1 * a1_d[i] + c2 * a2_d[i];
    double scale = fabs(c1 * a1_d[i]) + fabs(c2 * a2_d[i]);
    TEST_CHECK(fabs(out_d[i] - exact) <= 8.0e-16 * scale);
  }

  struct gkyl_array *arrs[] = {a1_ho, a2_ho, a1, a2, ref, out, ref_ho, out_ho};
  for (int i = 0; i < 8; ++i) {
    gkyl_array_release(arrs[i]);
  }
}

static void
check_vs_two_calls(bool use_gpu, double c1, double c2)
{
  check_vs_two_calls_sz(use_gpu, 3, 1000, c1, c2);
  check_vs_two_calls_sz(use_gpu, 3, 1001, c1, c2);
}

// Compare gkyl_array_combine3 with gkyl_array_set + two gkyl_array_accumulate calls,
// checking bit-for-bit parity (on GPU, and under strict FP on CPU), rounding bounds,
// and all in-place aliasing modes (out == arr1, out == arr2, out == arr3).
static void
check_combine3_sz(bool use_gpu, int ncomp, int size, double c1, double c2, double c3)
{
  struct gkyl_array *a1_ho = mkarr(false, ncomp, size), *a2_ho = mkarr(false, ncomp, size),
                    *a3_ho = mkarr(false, ncomp, size);
  fill_mixed(a1_ho, 11);
  fill_mixed(a2_ho, 22);
  fill_mixed(a3_ho, 33);
  struct gkyl_array *a1 = mkarr(use_gpu, ncomp, size), *a2 = mkarr(use_gpu, ncomp, size),
                    *a3 = mkarr(use_gpu, ncomp, size);
  struct gkyl_array *ref = mkarr(use_gpu, ncomp, size), *out = mkarr(use_gpu, ncomp, size);
  gkyl_array_copy(a1, a1_ho);
  gkyl_array_copy(a2, a2_ho);
  gkyl_array_copy(a3, a3_ho);

  gkyl_array_accumulate(gkyl_array_accumulate(gkyl_array_set(ref, c1, a1), c2, a2), c3, a3);
  struct gkyl_array *ref_ho = mkarr(false, ncomp, size), *out_ho = mkarr(false, ncomp, size);
  struct gkyl_array *base_ho = mkarr(false, ncomp, size);
  gkyl_array_copy(ref_ho, ref);
  size_t nbytes = sizeof(double) * ncomp * size;

  // Device always matches set + accumulate + accumulate bit for bit; host does
  // so under strict FP (GKYL_FP_CONTRACT_OFF).
  bool expect_bit_exact_ref = use_gpu;
#ifdef GKYL_FP_CONTRACT_OFF
  expect_bit_exact_ref = true;
#endif

  // Distinct output.
  TEST_CHECK(gkyl_array_combine3(out, c1, a1, c2, a2, c3, a3) == out);
  gkyl_array_copy(base_ho, out);
  if (expect_bit_exact_ref) {
    TEST_CHECK(memcmp(base_ho->data, ref_ho->data, nbytes) == 0);
  }

  // Alias out == arr1 (Stage 3: f = 1/3*f + 2/3*f1 + (2*dt/3)*rhs).
  gkyl_array_copy(out, a1);
  TEST_CHECK(gkyl_array_combine3(out, c1, out, c2, a2, c3, a3) == out);
  gkyl_array_copy(out_ho, out);
  TEST_CHECK(memcmp(out_ho->data, base_ho->data, nbytes) == 0);

  // Alias out == arr2 (Stage 2: f1 = 3/4*f + 1/4*f1 + (dt/4)*rhs).
  gkyl_array_copy(out, a2);
  TEST_CHECK(gkyl_array_combine3(out, c1, a1, c2, out, c3, a3) == out);
  gkyl_array_copy(out_ho, out);
  TEST_CHECK(memcmp(out_ho->data, base_ho->data, nbytes) == 0);

  // Alias out == arr3.
  gkyl_array_copy(out, a3);
  TEST_CHECK(gkyl_array_combine3(out, c1, a1, c2, a2, c3, out) == out);
  gkyl_array_copy(out_ho, out);
  TEST_CHECK(memcmp(out_ho->data, base_ho->data, nbytes) == 0);

  // Value bound against reference double arithmetic.
  const double *a1_d = a1_ho->data, *a2_d = a2_ho->data, *a3_d = a3_ho->data, *out_d = out_ho->data;
  const double *ref_d = ref_ho->data;
  for (int i = 0; i < ncomp * size; ++i) {
    double scale = fabs(c1 * a1_d[i]) + fabs(c2 * a2_d[i]) + fabs(c3 * a3_d[i]);
    TEST_CHECK(fabs(out_d[i] - ref_d[i]) <= 1.6e-15 * scale);
  }

  struct gkyl_array *arrs[] = {a1_ho, a2_ho, a3_ho, a1, a2, a3, ref, out, ref_ho, out_ho, base_ho};
  for (int i = 0; i < 11; ++i) {
    gkyl_array_release(arrs[i]);
  }
}

static void
check_combine3(bool use_gpu, double c1, double c2, double c3)
{
  check_combine3_sz(use_gpu, 7, 1024, c1, c2, c3);
  check_combine3_sz(use_gpu, 7, 1023, c1, c2, c3);
}

// Verify range-aware 2-input and 3-input combines with both matching extended
// subranges and packed local-only rhs ranges, across single-strip (1x3v-like),
// large multi-strip (2x3v-like), and small multi-strip geometries.
static void
check_combine_ranges_shifted(
  bool use_gpu, int ndim, const int *lower, const int *shape, const int *ghost, int ncomp,
  bool packed_rhs
)
{
  int upper[GKYL_MAX_DIM];
  for (int d = 0; d < ndim; ++d) {
    upper[d] = lower[d] + shape[d] - 1;
  }
  struct gkyl_range local_init, local, local_ext, local_packed;
  gkyl_range_init(&local_init, ndim, lower, upper);
  gkyl_create_ranges(&local_init, ghost, &local_ext, &local);
  gkyl_range_init(&local_packed, ndim, local.lower, local.upper);
  const struct gkyl_range *rhs_rng = packed_rhs ? &local_packed : &local;
  long rhs_vol = packed_rhs ? local.volume : local_ext.volume;

  struct gkyl_array *a1_ho = mkarr(false, ncomp, local_ext.volume);
  struct gkyl_array *a2_ho = mkarr(false, ncomp, local_ext.volume);
  struct gkyl_array *a3_ho = mkarr(false, ncomp, rhs_vol);
  fill_mixed(a1_ho, 101);
  fill_mixed(a2_ho, 202);
  fill_mixed(a3_ho, 303);

  struct gkyl_array *a1 = mkarr(use_gpu, ncomp, local_ext.volume);
  struct gkyl_array *a2 = mkarr(use_gpu, ncomp, local_ext.volume);
  struct gkyl_array *a3 = mkarr(use_gpu, ncomp, rhs_vol);
  struct gkyl_array *out = mkarr(use_gpu, ncomp, local_ext.volume);
  struct gkyl_array *ref = mkarr(use_gpu, ncomp, local_ext.volume);
  struct gkyl_array *out_ho = mkarr(false, ncomp, local_ext.volume);
  struct gkyl_array *ref_ho = mkarr(false, ncomp, local_ext.volume);
  gkyl_array_copy(a1, a1_ho);
  gkyl_array_copy(a2, a2_ho);
  gkyl_array_copy(a3, a3_ho);

  const double sentinel = -98765.4321;
  bool expect_bit_exact_ref = use_gpu;
#ifdef GKYL_FP_CONTRACT_OFF
  expect_bit_exact_ref = true;
#endif
  size_t ext_nbytes = sizeof(double) * ncomp * local_ext.volume;

  // Test 2-input range combine: Stage 1 f1 = 1.0*f + dt*rhs.
  double c1 = 1.0, c2 = 0.0123456789;
  gkyl_array_clear(out, sentinel);
  TEST_CHECK(gkyl_array_combine_range(out, c1, a1, c2, a3, &local, rhs_rng) == out);
  gkyl_array_copy(out_ho, out);

  if (!packed_rhs) {
    gkyl_array_clear(ref, sentinel);
    gkyl_array_set_range(ref, c1, a1, &local);
    gkyl_array_accumulate_range(ref, c2, a3, &local);
    gkyl_array_copy(ref_ho, ref);
    if (expect_bit_exact_ref) {
      TEST_CHECK(memcmp(out_ho->data, ref_ho->data, ext_nbytes) == 0);
    }

    // Legal aliasing: out == arr2 when range2 is NULL or indexes identically.
    struct gkyl_range local_copy = local;
    gkyl_array_copy(out, a3);
    TEST_CHECK(gkyl_array_combine_range(out, c1, a1, c2, out, &local, 0) == out);
    gkyl_array_copy(out_ho, out);
    gkyl_array_copy(ref, a3);
    gkyl_array_combine_range(ref, c1, a1, c2, ref, &local, &local_copy);
    gkyl_array_copy(ref_ho, ref);
    TEST_CHECK(memcmp(out_ho->data, ref_ho->data, ext_nbytes) == 0);

    // Restore out from fresh non-aliased run for cell-by-cell check below.
    gkyl_array_clear(out, sentinel);
    gkyl_array_combine_range(out, c1, a1, c2, a3, &local, rhs_rng);
    gkyl_array_copy(out_ho, out);
  }

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local_ext);
  while (gkyl_range_iter_next(&iter)) {
    long lidx = gkyl_range_idx(&local_ext, iter.idx);
    const double *o = gkyl_array_cfetch(out_ho, lidx);
    if (gkyl_range_contains_idx(&local, iter.idx)) {
      long ridx = gkyl_range_idx(rhs_rng, iter.idx);
      const double *p1 = gkyl_array_cfetch(a1_ho, lidx);
      const double *p3 = gkyl_array_cfetch(a3_ho, ridx);
      for (int k = 0; k < ncomp; ++k) {
        double exact = c1 * p1[k] + c2 * p3[k];
        double scale = fabs(c1 * p1[k]) + fabs(c2 * p3[k]);
        TEST_CHECK(fabs(o[k] - exact) <= 8.0e-16 * scale);
      }
    } else {
      // Ghost cells outside local must remain untouched.
      for (int k = 0; k < ncomp; ++k) {
        TEST_CHECK(o[k] == sentinel);
      }
    }
  }

  // Test 3-input range combine in place on arr2 (Stage 2: f1 = 3/4*f + 1/4*f1 + (dt/4)*rhs)
  // and in place on arr1 (Stage 3: f = 1/3*f + 2/3*f1 + (2*dt/3)*rhs).
  double s_c1[2] = {3.0 / 4.0, 1.0 / 3.0};
  double s_c2[2] = {1.0 / 4.0, 2.0 / 3.0};
  double s_c3[2] = {0.0123456789 / 4.0, 2.0 * 0.0123456789 / 3.0};

  for (int stg = 0; stg < 2; ++stg) {
    // Seed out with sentinel in ghosts and a2 (or a1) in interior.
    gkyl_array_clear(out_ho, sentinel);
    gkyl_range_iter_init(&iter, &local);
    while (gkyl_range_iter_next(&iter)) {
      long lidx = gkyl_range_idx(&local, iter.idx);
      double *o = gkyl_array_fetch(out_ho, lidx);
      const double *src = gkyl_array_cfetch(stg == 0 ? a2_ho : a1_ho, lidx);
      memcpy(o, src, sizeof(double) * ncomp);
    }
    gkyl_array_copy(out, out_ho);

    if (stg == 0) {
      TEST_CHECK(
        gkyl_array_combine3_range(
          out, s_c1[stg], a1, s_c2[stg], out, s_c3[stg], a3, &local, rhs_rng
        ) == out
      );
    } else {
      TEST_CHECK(
        gkyl_array_combine3_range(
          out, s_c1[stg], out, s_c2[stg], a2, s_c3[stg], a3, &local, rhs_rng
        ) == out
      );
    }
    gkyl_array_copy(out_ho, out);

    if (!packed_rhs && expect_bit_exact_ref) {
      gkyl_array_clear(ref, sentinel);
      gkyl_array_set_range(ref, s_c1[stg], a1, &local);
      gkyl_array_accumulate_range(ref, s_c2[stg], a2, &local);
      gkyl_array_accumulate_range(ref, s_c3[stg], a3, &local);
      gkyl_array_copy(ref_ho, ref);
      TEST_CHECK(memcmp(out_ho->data, ref_ho->data, ext_nbytes) == 0);
    }

    gkyl_range_iter_init(&iter, &local_ext);
    while (gkyl_range_iter_next(&iter)) {
      long lidx = gkyl_range_idx(&local_ext, iter.idx);
      const double *o = gkyl_array_cfetch(out_ho, lidx);
      if (gkyl_range_contains_idx(&local, iter.idx)) {
        long ridx = gkyl_range_idx(rhs_rng, iter.idx);
        const double *p1 = gkyl_array_cfetch(a1_ho, lidx);
        const double *p2 = gkyl_array_cfetch(a2_ho, lidx);
        const double *p3 = gkyl_array_cfetch(a3_ho, ridx);
        for (int k = 0; k < ncomp; ++k) {
          double exact = (s_c1[stg] * p1[k] + s_c2[stg] * p2[k]) + s_c3[stg] * p3[k];
          double scale =
            fabs(s_c1[stg] * p1[k]) + fabs(s_c2[stg] * p2[k]) + fabs(s_c3[stg] * p3[k]);
          TEST_CHECK(fabs(o[k] - exact) <= 1.6e-15 * scale);
        }
      } else {
        for (int k = 0; k < ncomp; ++k) {
          TEST_CHECK(o[k] == sentinel);
        }
      }
    }
  }

  // NULL range3 and identical-indexing range3 copy (including out == arr3 aliasing).
  if (!packed_rhs) {
    struct gkyl_range local_copy = local;
    gkyl_array_clear(out, sentinel);
    TEST_CHECK(
      gkyl_array_combine3_range(out, s_c1[0], a1, s_c2[0], a2, s_c3[0], a3, &local, 0) == out
    );
    gkyl_array_copy(out_ho, out);

    gkyl_array_clear(ref, sentinel);
    gkyl_array_copy_range(ref, a3, &local);
    TEST_CHECK(
      gkyl_array_combine3_range(ref, s_c1[0], a1, s_c2[0], a2, s_c3[0], ref, &local, &local_copy) ==
      ref
    );
    gkyl_array_copy(ref_ho, ref);
    TEST_CHECK(memcmp(out_ho->data, ref_ho->data, ext_nbytes) == 0);
  }

  struct gkyl_array *arrs[] = {a1_ho, a2_ho, a3_ho, a1, a2, a3, out, ref, out_ho, ref_ho};
  for (int i = 0; i < 10; ++i) {
    gkyl_array_release(arrs[i]);
  }
}

static void
check_combine_ranges(
  bool use_gpu, int ndim, const int *shape, const int *ghost, int ncomp, bool packed_rhs
)
{
  int lower[GKYL_MAX_DIM];
  for (int d = 0; d < ndim; ++d) {
    lower[d] = 1;
  }
  check_combine_ranges_shifted(use_gpu, ndim, lower, shape, ghost, ncomp, packed_rhs);
}

// Verify aligned double2 affine2d kernel when strip_nelm is odd (even stride, odd strip tail).
static void
check_combine_affine_odd_tail(bool use_gpu)
{
  struct gkyl_range ext, sub;
  int ext_lo[2] = {0, 0}, ext_up[2] = {3, 259}; // stride = 260 (even)
  int sub_lo[2] = {0, 0}, sub_up[2] = {3, 256}; // strip_nelm = 257 (odd, >= 256)
  gkyl_range_init(&ext, 2, ext_lo, ext_up);
  gkyl_sub_range_init(&sub, &ext, sub_lo, sub_up);

  struct gkyl_array *a1_ho = mkarr(false, 1, ext.volume);
  struct gkyl_array *a2_ho = mkarr(false, 1, ext.volume);
  struct gkyl_array *a3_ho = mkarr(false, 1, ext.volume);
  fill_mixed(a1_ho, 401);
  fill_mixed(a2_ho, 402);
  fill_mixed(a3_ho, 403);

  struct gkyl_array *a1 = mkarr(use_gpu, 1, ext.volume);
  struct gkyl_array *a2 = mkarr(use_gpu, 1, ext.volume);
  struct gkyl_array *a3 = mkarr(use_gpu, 1, ext.volume);
  struct gkyl_array *out = mkarr(use_gpu, 1, ext.volume);
  struct gkyl_array *ref = mkarr(use_gpu, 1, ext.volume);
  struct gkyl_array *out_ho = mkarr(false, 1, ext.volume);
  struct gkyl_array *ref_ho = mkarr(false, 1, ext.volume);
  gkyl_array_copy(a1, a1_ho);
  gkyl_array_copy(a2, a2_ho);
  gkyl_array_copy(a3, a3_ho);

  const double sentinel = -12345.6789;
  double c1 = 3.0 / 4.0, c2 = 1.0 / 4.0, c3 = 0.00314159;

  gkyl_array_clear(out, sentinel);
  gkyl_array_combine_range(out, c1, a1, c2, a2, &sub, &sub);
  gkyl_array_copy(out_ho, out);
  gkyl_array_clear(ref, sentinel);
  gkyl_array_set_range(ref, c1, a1, &sub);
  gkyl_array_accumulate_range(ref, c2, a2, &sub);
  gkyl_array_copy(ref_ho, ref);
  if (use_gpu) {
    TEST_CHECK(memcmp(out_ho->data, ref_ho->data, sizeof(double) * ext.volume) == 0);
  }

  gkyl_array_clear(out, sentinel);
  gkyl_array_combine3_range(out, c1, a1, c2, a2, c3, a3, &sub, &sub);
  gkyl_array_copy(out_ho, out);
  gkyl_array_clear(ref, sentinel);
  gkyl_array_set_range(ref, c1, a1, &sub);
  gkyl_array_accumulate_range(ref, c2, a2, &sub);
  gkyl_array_accumulate_range(ref, c3, a3, &sub);
  gkyl_array_copy(ref_ho, ref);
  if (use_gpu) {
    TEST_CHECK(memcmp(out_ho->data, ref_ho->data, sizeof(double) * ext.volume) == 0);
  }

  const double *o = out_ho->data, *r = ref_ho->data;
  for (long i = 0; i < ext.volume; ++i) {
    TEST_CHECK(fabs(o[i] - r[i]) <= 1.6e-15 * fmax(1.0, fabs(r[i])));
  }

  struct gkyl_array *arrs[] = {a1_ho, a2_ho, a3_ho, a1, a2, a3, out, ref, out_ho, ref_ho};
  for (int i = 0; i < 10; ++i) {
    gkyl_array_release(arrs[i]);
  }
}

// The coefficients of the SSP-RK3 stage combines and of a forward-Euler step.
static void
test_array_combine(bool use_gpu)
{
  check_vs_two_calls(use_gpu, 3.0 / 4.0, 1.0 / 4.0);
  check_vs_two_calls(use_gpu, 1.0 / 3.0, 2.0 / 3.0);
  check_vs_two_calls(use_gpu, 0.0123456789, 1.0);

  check_combine3(use_gpu, 3.0 / 4.0, 1.0 / 4.0, 0.0123456789 / 4.0);
  check_combine3(use_gpu, 1.0 / 3.0, 2.0 / 3.0, 2.0 * 0.0123456789 / 3.0);
  check_combine3(use_gpu, -0.7, 1.3, -0.25);

  // 1x3v-like single contiguous strip: aligned (vec2) and unaligned (scalar).
  int s_1x3v[4] = {4, 3, 2, 2}, g_1x3v[4] = {1, 0, 0, 0};
  check_combine_ranges(use_gpu, 4, s_1x3v, g_1x3v, 48, false);
  check_combine_ranges(use_gpu, 4, s_1x3v, g_1x3v, 48, true);
  int s_1x3v_odd[4] = {3, 3, 3, 3}, g_1x3v_odd[4] = {1, 0, 0, 0};
  check_combine_ranges(use_gpu, 4, s_1x3v_odd, g_1x3v_odd, 3, false);
  check_combine_ranges(use_gpu, 4, s_1x3v_odd, g_1x3v_odd, 3, true);

  // 2x3v-like affine multi-strip (n_outer == 1, strip_nelm >= 256):
  // aligned vec2, MPI-shifted lower[], unaligned scalar, and odd-tail vec2.
  int s_2x3v[5] = {3, 4, 2, 2, 2}, g_2x3v[5] = {1, 1, 0, 0, 0};
  check_combine_ranges(use_gpu, 5, s_2x3v, g_2x3v, 112, false);
  check_combine_ranges(use_gpu, 5, s_2x3v, g_2x3v, 112, true);
  int lo_mpi[5] = {17, 9, 1, 1, 1};
  check_combine_ranges_shifted(use_gpu, 5, lo_mpi, s_2x3v, g_2x3v, 112, true);
  int s_aff_odd[2] = {5, 101}, g_aff_odd[2] = {1, 1};
  check_combine_ranges(use_gpu, 2, s_aff_odd, g_aff_odd, 3, false);
  check_combine_ranges(use_gpu, 2, s_aff_odd, g_aff_odd, 3, true);
  check_combine_affine_odd_tail(use_gpu);

  // Affine short strips (n_outer == 1, strip_nelm < 256 -> affine1d).
  int s_aff1d[2] = {5, 7}, g_aff1d[2] = {1, 1};
  check_combine_ranges(use_gpu, 2, s_aff1d, g_aff1d, 4, false);
  check_combine_ranges(use_gpu, 2, s_aff1d, g_aff1d, 4, true);

  // 3x3v-like multi-outer-dim large strips (n_outer == 2, strip_nelm >= 256):
  // aligned vec2 and unaligned scalar.
  int s_3x2v[5] = {2, 3, 4, 2, 2}, g_3x2v[5] = {1, 1, 1, 0, 0};
  check_combine_ranges(use_gpu, 5, s_3x2v, g_3x2v, 32, false);
  check_combine_ranges(use_gpu, 5, s_3x2v, g_3x2v, 32, true);
  int s_3x2v_odd[5] = {2, 3, 3, 3, 3}, g_3x2v_odd[5] = {1, 1, 1, 0, 0};
  check_combine_ranges(use_gpu, 5, s_3x2v_odd, g_3x2v_odd, 11, false);
  check_combine_ranges(use_gpu, 5, s_3x2v_odd, g_3x2v_odd, 11, true);

  // Small multi-outer-dim 3D subrange (n_outer == 2, strip_nelm < 256 -> strips1d).
  int s_3d[3] = {3, 4, 2}, g_3d[3] = {1, 1, 1};
  check_combine_ranges(use_gpu, 3, s_3d, g_3d, 5, false);
  check_combine_ranges(use_gpu, 3, s_3d, g_3d, 5, true);
}

void
test_array_combine_ho()
{
  test_array_combine(false);
}

#ifdef GKYL_HAVE_CUDA
void
test_array_combine_dev()
{
  test_array_combine(true);
}
#endif

TEST_LIST = {
  {"array_combine_ho", test_array_combine_ho},
#ifdef GKYL_HAVE_CUDA
  {"array_combine_dev", test_array_combine_dev},
#endif
  {NULL, NULL}
};
