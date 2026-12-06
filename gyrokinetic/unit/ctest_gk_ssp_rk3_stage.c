// Tests of the fused SSP-RK3 stage passes (gk_ssp_rk3_stage.c): on host and device arrays they must
// round as the whole-array passes the gyrokinetic stepper used before them, bit for bit: the
// forward-Euler step as gkyl_array_scale then gkyl_array_accumulate, the stage as that followed by
// gkyl_array_set_range and gkyl_array_accumulate_range over the whole array, also when the output
// is one of the inputs (as in stage 3, out = f_prev).

#include <acutest.h>

#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_gk_ssp_rk3_stage.h>
#include <gkyl_range.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

// Deterministic pseudorandom numbers (xorshift64*).
static uint64_t rk3_rng = 0x2545f4914f6cdd1dull;

static double
rk3_rand_unit(void)
{
  rk3_rng ^= rk3_rng >> 12;
  rk3_rng ^= rk3_rng << 25;
  rk3_rng ^= rk3_rng >> 27;
  return (double)((rk3_rng * 0x2545f4914f6cdd1dull) >> 11) * 0x1.0p-53;
}

// Random values of either sign over 40 binary orders of magnitude, with some signed zeros, so the
// roundings of the products and sums differ between orders of evaluation.
static struct gkyl_array *
rk3_random_array(long ncomp, long size)
{
  struct gkyl_array *arr = gkyl_array_new(GKYL_DOUBLE, ncomp, size);
  double *d = arr->data;
  for (long i = 0; i < ncomp * size; ++i) {
    double u = rk3_rand_unit();
    d[i] =
      (u < 0.5 ? -1.0 : 1.0) * ldexp(1.0 + rk3_rand_unit(), (int)(40.0 * rk3_rand_unit()) - 20);
    if (u < 0.01) {
      d[i] = (u < 0.005) ? 0.0 : -0.0;
    }
  }
  return arr;
}

static struct gkyl_array *
rk3_copy(bool use_gpu, const struct gkyl_array *arr_ho)
{
  struct gkyl_array *arr = use_gpu ?
                             gkyl_array_cu_dev_new(GKYL_DOUBLE, arr_ho->ncomp, arr_ho->size) :
                             gkyl_array_new(GKYL_DOUBLE, arr_ho->ncomp, arr_ho->size);
  gkyl_array_copy(arr, arr_ho);
  return arr;
}

// Number of values of two arrays (either may be on the device) that differ in any bit.
static long
rk3_num_bit_diffs(const struct gkyl_array *a, const struct gkyl_array *b)
{
  struct gkyl_array *a_ho = gkyl_array_new(GKYL_DOUBLE, a->ncomp, a->size);
  struct gkyl_array *b_ho = gkyl_array_new(GKYL_DOUBLE, b->ncomp, b->size);
  gkyl_array_copy(a_ho, a);
  gkyl_array_copy(b_ho, b);
  const double *ad = a_ho->data, *bd = b_ho->data;
  long ndiff = 0;
  for (long i = 0; i < a->ncomp * a->size; ++i) {
    ndiff += memcmp(&ad[i], &bd[i], sizeof(double)) != 0;
  }
  gkyl_array_release(a_ho);
  gkyl_array_release(b_ho);
  return ndiff;
}

static void
test_stage_passes(bool use_gpu)
{
  // A 2D phase-space-like extended range: the stepper's arrays span exactly their extended range.
  int lower[] = {0, 1}, upper[] = {37, 23};
  struct gkyl_range range;
  gkyl_range_init(&range, 2, lower, upper);
  const long ncomp = 48;

  struct gkyl_array *f_ho = rk3_random_array(ncomp, range.volume);
  struct gkyl_array *f1_ho = rk3_random_array(ncomp, range.volume);
  struct gkyl_array *rhs_ho = rk3_random_array(ncomp, range.volume);
  const double dt = 0x1.3c5e2a7b9d1f4p-7;

  // Stage 1: forward Euler.
  struct gkyl_array *fe_old = rk3_copy(use_gpu, rhs_ho), *f = rk3_copy(use_gpu, f_ho);
  gkyl_array_accumulate(gkyl_array_scale(fe_old, dt), 1.0, f);
  struct gkyl_array *fe_new = rk3_copy(use_gpu, rhs_ho);
  gkyl_gk_ssp_rk3_stage_forward_euler(fe_new, dt, f);
  long fe_diffs = rk3_num_bit_diffs(fe_new, fe_old);
  TEST_CHECK(fe_diffs == 0);
  TEST_MSG("fused forward Euler differs from scale + accumulate in %ld values", fe_diffs);

  // Stage 2: f1 = 3/4 f + 1/4 (f1 + dt*rhs), the output aliasing fin.
  struct gkyl_array *f1 = rk3_copy(use_gpu, f1_ho), *rhs = rk3_copy(use_gpu, rhs_ho);
  struct gkyl_array *fnew_old = rk3_copy(use_gpu, rhs_ho), *f1_old = rk3_copy(use_gpu, f1_ho);
  gkyl_array_accumulate(gkyl_array_scale(fnew_old, dt), 1.0, f1_old);
  gkyl_array_accumulate_range(
    gkyl_array_set_range(f1_old, 3.0 / 4.0, f, &range), 1.0 / 4.0, fnew_old, &range
  );
  gkyl_gk_ssp_rk3_stage_combine(f1, 3.0 / 4.0, f, 1.0 / 4.0, dt, rhs, f1);
  long s2_diffs = rk3_num_bit_diffs(f1, f1_old);
  TEST_CHECK(s2_diffs == 0);
  TEST_MSG("fused stage 2 differs from the former passes in %ld values", s2_diffs);

  // Stage 3: f = 1/3 f + 2/3 (f1 + dt*rhs), the output aliasing f_prev, in place of combining into
  // f1 and copying f1 to f.
  struct gkyl_array *f_old = rk3_copy(use_gpu, f_ho), *f1_s3 = rk3_copy(use_gpu, f1_ho);
  gkyl_array_copy(fnew_old, rhs);
  gkyl_array_accumulate(gkyl_array_scale(fnew_old, dt), 1.0, f1_s3);
  gkyl_array_accumulate_range(
    gkyl_array_set_range(f1_s3, 1.0 / 3.0, f_old, &range), 2.0 / 3.0, fnew_old, &range
  );
  gkyl_array_copy_range(f_old, f1_s3, &range);
  struct gkyl_array *f1_in = rk3_copy(use_gpu, f1_ho);
  gkyl_gk_ssp_rk3_stage_combine(f, 1.0 / 3.0, f, 2.0 / 3.0, dt, rhs, f1_in);
  long s3_diffs = rk3_num_bit_diffs(f, f_old);
  TEST_CHECK(s3_diffs == 0);
  TEST_MSG("fused stage 3 differs from the former passes in %ld values", s3_diffs);

  gkyl_array_release(f1_in);
  gkyl_array_release(f1_s3);
  gkyl_array_release(f_old);
  gkyl_array_release(f1_old);
  gkyl_array_release(fnew_old);
  gkyl_array_release(rhs);
  gkyl_array_release(f1);
  gkyl_array_release(fe_new);
  gkyl_array_release(f);
  gkyl_array_release(fe_old);
  gkyl_array_release(rhs_ho);
  gkyl_array_release(f1_ho);
  gkyl_array_release(f_ho);
}

static void
test_stage_passes_ho(void)
{
  test_stage_passes(false);
}

#ifdef GKYL_HAVE_CUDA
static void
test_stage_passes_dev(void)
{
  test_stage_passes(true);
}
#endif

TEST_LIST = {
  {"stage_passes_ho", test_stage_passes_ho},
#ifdef GKYL_HAVE_CUDA
  {"stage_passes_dev", test_stage_passes_dev},
#endif
  {NULL, NULL}
};
