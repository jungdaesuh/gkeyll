#include <acutest.h>
#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_vlasov.h>
#include <gkyl_dg_vlasov_calc_hamil.h>
#include <gkyl_dg_vlasov_colless_2x3v_p2_priv.h>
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

static uint64_t
colless2_splitmix64(uint64_t *state)
{
  uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static double
colless2_rand_sym(uint64_t *state)
{
  // Uniform in [-1.0, 1.0)
  uint64_t r = colless2_splitmix64(state) >> 11;
  return 2.0 * ((double)r * (1.0 / 9007199254740992.0)) - 1.0;
}

static struct gkyl_array *
mkarr(bool use_gpu, long nc, long size)
{
  return use_gpu ? gkyl_array_cu_dev_new(GKYL_DOUBLE, nc, size) :
                   gkyl_array_new(GKYL_DOUBLE, nc, size);
}

static void
fill_random_array(struct gkyl_array *arr, uint64_t seed, double amp)
{
  uint64_t st = seed;
  double *d = (double *)arr->data;
  size_t n = arr->size * arr->ncomp;
  for (size_t i = 0; i < n; ++i) {
    d[i] = amp * colless2_rand_sym(&st);
  }
}

static void
fill_const_array(struct gkyl_array *arr, double val)
{
  double *d = (double *)arr->data;
  size_t n = arr->size * arr->ncomp;
  for (size_t i = 0; i < n; ++i) {
    d[i] = val;
  }
}

// IEEE-754 bit-level helpers immune to GCC -ffast-math (-ffinite-math-only).
static double
colless2_ieee_qnan(void)
{
  uint64_t bits = 0x7ff8000000000000ULL;
  double val = 0.0;
  memcpy(&val, &bits, sizeof(val));
  return val;
}

static double
colless2_ieee_inf(bool neg)
{
  uint64_t bits = neg ? 0xfff0000000000000ULL : 0x7ff0000000000000ULL;
  double val = 0.0;
  memcpy(&val, &bits, sizeof(val));
  return val;
}

static bool
colless2_is_ieee_nonfinite(double x)
{
  uint64_t bits = 0;
  memcpy(&bits, &x, sizeof(bits));
  return (bits & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL;
}

static bool
colless2_is_ieee_nan(double x)
{
  uint64_t bits = 0;
  memcpy(&bits, &x, sizeof(bits));
  return (bits & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL &&
         (bits & 0x000fffffffffffffULL) != 0ULL;
}

static bool
colless2_ieee_nonfin_class_eq(double a, double b)
{
  const bool a_nan = colless2_is_ieee_nan(a);
  const bool b_nan = colless2_is_ieee_nan(b);
  if (a_nan || b_nan) {
    return a_nan && b_nan;
  }
  uint64_t ba = 0, bb = 0;
  memcpy(&ba, &a, sizeof(ba));
  memcpy(&bb, &b, sizeof(bb));
  return (ba == 0x7ff0000000000000ULL && bb == 0x7ff0000000000000ULL) ||
         (ba == 0xfff0000000000000ULL && bb == 0xfff0000000000000ULL);
}

static uint64_t
colless2_d2u64(double x)
{
  uint64_t bits = 0;
  memcpy(&bits, &x, sizeof(bits));
  return bits;
}

static double
colless2_u642d(uint64_t bits)
{
  double val = 0.0;
  memcpy(&val, &bits, sizeof(val));
  return val;
}

#if defined(__GNUC__) || defined(__clang__)
#define COLLESS2_NOINLINE __attribute__((noinline))
#else
#define COLLESS2_NOINLINE
#endif

// Temporarily clear host FTZ/DAZ bits installed by GCC crtfastmath.o under -ffast-math so
// subnormal witness tests construct and verify subnormals faithfully on host without affecting
// other unit tests. Memory barriers prevent compiler reordering of FP ops across MXCSR/FPCR.
static COLLESS2_NOINLINE uint64_t
colless2_host_ftz_daz_disable(void)
{
  uint64_t saved = 0;
#if defined(__x86_64__) || defined(_M_X64)
  __asm__ __volatile__("" ::: "memory");
  unsigned mxcsr = _mm_getcsr();
  saved = (uint64_t)mxcsr;
  _mm_setcsr(mxcsr & ~0x8040u);
  __asm__ __volatile__("" ::: "memory");
#elif defined(__aarch64__)
  __asm__ __volatile__("mrs %0, fpcr" : "=r"(saved)::"memory");
  uint64_t cleared = saved & ~(1ULL << 24);
  __asm__ __volatile__("msr fpcr, %0" ::"r"(cleared) : "memory");
#endif
  return saved;
}

static COLLESS2_NOINLINE void
colless2_host_ftz_daz_restore(uint64_t saved)
{
#if defined(__x86_64__) || defined(_M_X64)
  __asm__ __volatile__("" ::: "memory");
  _mm_setcsr((unsigned)saved);
  __asm__ __volatile__("" ::: "memory");
#elif defined(__aarch64__)
  __asm__ __volatile__("msr fpcr, %0" ::"r"(saved) : "memory");
#else
  (void)saved;
#endif
}

// Non-reassociating host FP helpers immune to -ffast-math (-fassociative-math / hoisting).
static COLLESS2_NOINLINE double
colless2_strict_mul(double a, double b)
{
  volatile double va = a;
  volatile double vb = b;
  return va * vb;
}

static COLLESS2_NOINLINE double
colless2_strict_add(double a, double b)
{
  volatile double va = a;
  volatile double vb = b;
  return va + vb;
}

static COLLESS2_NOINLINE double
colless2_strict_fma(double a, double b, double c)
{
  volatile double va = a;
  volatile double vb = b;
  volatile double vc = c;
  return fma(va, vb, vc);
}

// Startup self-test of the dynamic-scaling comparator (gkyl_unit_array_compare_priv.h).
static void
test_comparator_self_test(void)
{
  int shape[2] = {4, 4};
  int ghost[2] = {1, 1};
  double lo[2] = {0.0, 0.0}, hi[2] = {1.0, 1.0};
  struct gkyl_rect_grid grid;
  struct gkyl_range ext, upd;
  gkyl_rect_grid_init(&grid, 2, lo, hi, shape);
  gkyl_create_grid_ranges(&grid, ghost, &ext, &upd);

  struct gkyl_array *ref = gkyl_array_new(GKYL_DOUBLE, 4, ext.volume);
  struct gkyl_array *got = gkyl_array_new(GKYL_DOUBLE, 4, ext.volume);

  // 1. Extreme scales (1e-200 and 1e+200) must neither underflow nor overflow.
  double scales[2] = {1e-200, 1e+200};
  for (int s = 0; s < 2; ++s) {
    fill_const_array(ref, scales[s]);
    fill_const_array(got, scales[s]);
    struct gkyl_unit_array_diff d_eq = gkyl_unit_array_compare(ref, got, &ext, &upd);
    TEST_CHECK(gkyl_unit_array_diff_ok(&d_eq, 1e-14));
    TEST_CHECK(d_eq.rel_l2 == 0.0);

    int idx[2] = {2, 2};
    double *g = (double *)gkyl_array_fetch(got, gkyl_range_idx(&ext, idx));
    g[0] = scales[s] * (1.0 + 1e-6);
    struct gkyl_unit_array_diff d_bad = gkyl_unit_array_compare(ref, got, &ext, &upd);
    TEST_CHECK(!gkyl_unit_array_diff_ok(&d_bad, 1e-12));
    TEST_CHECK(!colless2_is_ieee_nonfinite(d_bad.rel_l2) && d_bad.rel_l2 > 1e-8);
  }

  // 2. Zero reference rejects any nonzero residual (no absolute floor).
  fill_const_array(ref, 0.0);
  fill_const_array(got, 0.0);
  int idx_in[2] = {1, 1};
  ((double *)gkyl_array_fetch(got, gkyl_range_idx(&ext, idx_in)))[2] = 1e-300;
  struct gkyl_unit_array_diff d_zero = gkyl_unit_array_compare(ref, got, &ext, &upd);
  TEST_CHECK(!gkyl_unit_array_diff_ok(&d_zero, 1e-6));

  // 3. Outside-range mutation is caught as changed_outside > 0.
  fill_const_array(ref, 1.0);
  fill_const_array(got, 1.0);
  int idx_gh[2] = {0, 0};
  ((double *)gkyl_array_fetch(got, gkyl_range_idx(&ext, idx_gh)))[0] = 2.0;
  struct gkyl_unit_array_diff d_out = gkyl_unit_array_compare(ref, got, &ext, &upd);
  TEST_CHECK(d_out.changed_outside == 1);
  TEST_CHECK(!gkyl_unit_array_diff_ok(&d_out, 1.0));

  // 4. Nonfinite value is rejected.
  fill_const_array(got, 1.0);
  ((double *)gkyl_array_fetch(got, gkyl_range_idx(&ext, idx_in)))[1] = colless2_ieee_qnan();
  struct gkyl_unit_array_diff d_nan = gkyl_unit_array_compare(ref, got, &ext, &upd);
  TEST_CHECK(d_nan.nonfinite == 1);
  TEST_CHECK(!gkyl_unit_array_diff_ok(&d_nan, 1.0));

  gkyl_array_release(ref);
  gkyl_array_release(got);
}

static void
test_supported_gates(void)
{
  struct gkyl_basis c2_s2, p5_s2, c2_s1, p5_t2, c1_s2, p4_s2, v3_s2;
  gkyl_cart_modal_serendip(&c2_s2, 2, 2);
  gkyl_cart_modal_serendip(&p5_s2, 5, 2);
  gkyl_cart_modal_serendip(&c2_s1, 2, 1);
  gkyl_cart_modal_tensor(&p5_t2, 5, 2);
  gkyl_cart_modal_serendip(&c1_s2, 1, 2);
  gkyl_cart_modal_serendip(&p4_s2, 4, 2);
  gkyl_cart_modal_serendip(&v3_s2, 3, 2);

  int ccells[2] = {2, 2}, cghost[2] = {1, 1};
  double clo[2] = {0.0, 0.0}, chi[2] = {1.0, 1.0};
  struct gkyl_rect_grid cgrid;
  struct gkyl_range crng, crng_ext;
  gkyl_rect_grid_init(&cgrid, 2, clo, chi, ccells);
  gkyl_create_grid_ranges(&cgrid, cghost, &crng_ext, &crng);

  int vcells[3] = {2, 2, 2}, vghost[3] = {0, 0, 0};
  double vlo[3] = {-1.0, -1.0, -1.0}, vhi[3] = {1.0, 1.0, 1.0};
  struct gkyl_rect_grid vgrid;
  struct gkyl_range vrng, vrng_ext;
  gkyl_rect_grid_init(&vgrid, 3, vlo, vhi, vcells);
  gkyl_create_grid_ranges(&vgrid, vghost, &vrng_ext, &vrng);

  struct gkyl_vlasov_position_map_inp pmap_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_position_map *pmap_id =
    gkyl_vlasov_position_map_new(&cgrid, &crng, &crng_ext, &c2_s2, pmap_inp, true);
  struct gkyl_vlasov_velocity_map_inp vmap_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_velocity_map *vmap_id =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &v3_s2, vmap_inp, false, true);

  int zf_ok[2 * GKYL_MAX_DIM] = {0};
  zf_ok[2] = zf_ok[3] = zf_ok[4] = zf_ok[7] = zf_ok[8] = zf_ok[9] = 1;

  // Positive cases: both periodic conf and zero-flux conf, E+B and E-only.
  TEST_CHECK(gkyl_dg_vlasov_colless_2x3v_p2_supported(
    &c2_s2, &p5_s2, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pmap_id, vmap_id,
    true, true, false, false, false, zf_ok, true
  ));
  int zf_conf[2 * GKYL_MAX_DIM] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
  TEST_CHECK(gkyl_dg_vlasov_colless_2x3v_p2_supported(
    &c2_s2, &p5_s2, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pmap_id, vmap_id,
    true, false, false, false, false, zf_conf, true
  ));

  // Negative cases.
  TEST_CHECK(!gkyl_dg_vlasov_colless_2x3v_p2_supported(
    &c2_s2, &p5_s2, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pmap_id, vmap_id,
    true, true, false, false, false, zf_ok, false
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_2x3v_p2_supported(
    &c2_s1, &p5_s2, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pmap_id, vmap_id,
    true, true, false, false, false, zf_ok, true
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_2x3v_p2_supported(
    &c2_s2, &p5_t2, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pmap_id, vmap_id,
    true, true, false, false, false, zf_ok, true
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_2x3v_p2_supported(
    &c1_s2, &p4_s2, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pmap_id, vmap_id,
    true, true, false, false, false, zf_ok, true
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_2x3v_p2_supported(
    &c2_s2, &p5_s2, GKYL_MODEL_SR, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pmap_id, vmap_id, true,
    true, false, false, false, zf_ok, true
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_2x3v_p2_supported(
    &c2_s2, &p5_s2, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_DENSE, GKYL_FIELD_E_B, pmap_id, vmap_id,
    true, true, false, false, false, zf_ok, true
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_2x3v_p2_supported(
    &c2_s2, &p5_s2, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_NULL, pmap_id, vmap_id,
    true, true, false, false, false, zf_ok, true
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_2x3v_p2_supported(
    &c2_s2, &p5_s2, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pmap_id, vmap_id,
    true, true, true, false, false, zf_ok, true
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_2x3v_p2_supported(
    &c2_s2, &p5_s2, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pmap_id, vmap_id,
    true, true, false, true, false, zf_ok, true
  ));
  TEST_CHECK(!gkyl_dg_vlasov_colless_2x3v_p2_supported(
    &c2_s2, &p5_s2, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pmap_id, vmap_id,
    true, true, false, false, true, zf_ok, true
  ));
  // Missing any single velocity zero-flux flag must fail gate.
  int vflags[6] = {2, 3, 4, 7, 8, 9};
  for (int i = 0; i < 6; ++i) {
    int zf_bad[2 * GKYL_MAX_DIM];
    memcpy(zf_bad, zf_ok, sizeof(zf_bad));
    zf_bad[vflags[i]] = 0;
    TEST_CHECK(!gkyl_dg_vlasov_colless_2x3v_p2_supported(
      &c2_s2, &p5_s2, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pmap_id, vmap_id,
      true, true, false, false, false, zf_bad, true
    ));
  }

  // Simulate non-identity maps.
  pmap_id->is_identity = false;
  TEST_CHECK(!gkyl_dg_vlasov_colless_2x3v_p2_supported(
    &c2_s2, &p5_s2, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pmap_id, vmap_id,
    true, true, false, false, false, zf_ok, true
  ));
  pmap_id->is_identity = true;
  vmap_id->is_identity = false;
  TEST_CHECK(!gkyl_dg_vlasov_colless_2x3v_p2_supported(
    &c2_s2, &p5_s2, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pmap_id, vmap_id,
    true, true, false, false, false, zf_ok, true
  ));
  vmap_id->is_identity = true;

  // Non-C0-linear velocity map representation must fail gate.
  vmap_id->rep = GKYL_VLASOV_VMAP_C1_CUBIC;
  TEST_CHECK(!gkyl_dg_vlasov_colless_2x3v_p2_supported(
    &c2_s2, &p5_s2, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, pmap_id, vmap_id,
    true, true, false, false, false, zf_ok, true
  ));
  vmap_id->rep = GKYL_VLASOV_VMAP_C0_LINEAR;

  gkyl_vlasov_position_map_release(pmap_id);
  gkyl_vlasov_velocity_map_release(vmap_id);
}

enum colless2_test_pattern {
  PAT_RANDOM = 0,
  PAT_SMOOTH_PHYSICAL = 1,
  PAT_B_ZERO = 2,
  PAT_B_HIGHER_MODES_ONLY = 3, // Adversarial: B[0]==0 while B[1..7] != 0!
  PAT_SKIP_THRESH = 4,
  PAT_SKIP_ALL = 5, // Every cell below skip_cell_thresh (#26/#27 overwrite zeroing check).
  PAT_CONST_SIGN_GUIDE = 6, // Strong guide Bz + 6-comp EM (~95% const-sign B!=0 faces).
  PAT_MIXED_SIGN_ALL_DIRS = 7, // Zero-mean oscillating E/B forcing mixed-sign in all 3 vdirs.
  PAT_DIR1_VY_CROSS_ONLY = 8, // E=0, By=0, Bx & Bz nonzero (isolates #112 dir==1 t0/t1 swap).
  PAT_OUTGOING_SKIP_THRESH = 9, // Strong uniform E+B (outgoing f_ext) + mixed skip_cell_thresh.
  PAT_SKIP_THRESH_1ULP_BOUNDARY = 10, // Exact 1-ULP boundary of raw * pow(sqrt(2.0), 5.0).
  PAT_STRONG_EB_CANCEL = 11 // Strong |E|,|v x B| ~ 1e7 cancelling to +-1e-10 (const_sign margin).
};

struct colless2_case_cfg {
  const char *name;
  int cells[5];
  enum colless2_test_pattern pattern;
  double amp;
  bool has_E;
  bool has_B;
  int conf_zf[4]; // x_lo, y_lo, x_hi, y_hi
  bool init_nonzero_rhs;
  bool overwrite_rhs;
  bool overwrite_cflrate;
  bool use_packed_ranges;
  bool packed_zero_based;
  double skip_cell_thresh;
  bool test_m1i;
  uint64_t seed;
};

static void
populate_smooth_physical(
  const struct gkyl_rect_grid *pgrid, const struct gkyl_range *prng_ext,
  const struct gkyl_range *crng_ext, struct gkyl_array *fin_h, struct gkyl_array *qmem_h, double amp
)
{
  // Smooth physical shifted Maxwellian + higher p2 modal derivatives in fin,
  // and smooth sinusoidal E, B in qmem.
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, crng_ext);
  while (gkyl_range_iter_next(&iter)) {
    double xc[5] = {0};
    xc[0] = pgrid->lower[0] + (iter.idx[0] - 0.5) * pgrid->dx[0];
    xc[1] = pgrid->lower[1] + (iter.idx[1] - 0.5) * pgrid->dx[1];
    double *q = (double *)gkyl_array_fetch(qmem_h, gkyl_range_idx(crng_ext, iter.idx));
    for (int comp = 0; comp < 6; ++comp) {
      double ph = 0.7 * comp;
      q[comp * 8 + 0] = amp * (0.4 + 0.6 * sin(2.0 * xc[0] + ph) * cos(1.5 * xc[1] - ph));
      q[comp * 8 + 1] = amp * 0.25 * cos(2.0 * xc[0] + ph);
      q[comp * 8 + 2] = amp * (-0.2) * sin(1.5 * xc[1] - ph);
      q[comp * 8 + 3] = amp * 0.1 * sin(xc[0] + xc[1] + ph);
      q[comp * 8 + 4] = amp * 0.05 * cos(2.0 * xc[0] - ph);
      q[comp * 8 + 5] = amp * (-0.04) * cos(1.5 * xc[1] + ph);
      q[comp * 8 + 6] = amp * 0.02 * sin(xc[0] - 2.0 * xc[1] + ph);
      q[comp * 8 + 7] = amp * (-0.015) * cos(2.0 * xc[0] + xc[1] - ph);
    }
  }

  gkyl_range_iter_init(&iter, prng_ext);
  while (gkyl_range_iter_next(&iter)) {
    double xc[5];
    gkyl_rect_grid_cell_center(pgrid, iter.idx, xc);
    double v2 = (xc[2] - 0.2) * (xc[2] - 0.2) + (xc[3] + 0.15) * (xc[3] + 0.15) +
                (xc[4] - 0.1) * (xc[4] - 0.1);
    double env = amp * exp(-0.35 * v2) * (1.0 + 0.3 * sin(1.7 * xc[0] - 1.1 * xc[1]));
    double *f = (double *)gkyl_array_fetch(fin_h, gkyl_range_idx(prng_ext, iter.idx));
    for (int m = 0; m < 112; ++m) {
      f[m] =
        env * (1.0 / (1.0 + 0.2 * m)) * cos(0.37 * m + 0.5 * xc[0] - 0.4 * xc[1] + 0.2 * xc[2]);
    }
    f[0] = env;
  }
}

static void
run_parity_case(const struct colless2_case_cfg *cfg, bool run_m1, bool run_m2)
{
  const int cdim = 2, vdim = 3, pdim = 5;
  struct gkyl_basis cbasis, vbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 2);
  gkyl_cart_modal_serendip(&vbasis, vdim, 2);
  gkyl_cart_modal_serendip(&pbasis, pdim, 2);

  double plo[5] = {0.0, -0.5, -2.4, -2.1, -1.9};
  double phi[5] = {2.0, 1.5, 2.2, 2.5, 2.3};
  int pghost[5] = {1, 1, 0, 0, 0};
  int cghost[2] = {1, 1};
  int vghost[3] = {0, 0, 0};

  struct gkyl_rect_grid cgrid, vgrid, pgrid;
  struct gkyl_range crng, crng_ext, vrng, vrng_ext, prng, prng_ext;
  gkyl_rect_grid_init(&cgrid, cdim, plo, phi, cfg->cells);
  gkyl_create_grid_ranges(&cgrid, cghost, &crng_ext, &crng);
  gkyl_rect_grid_init(&vgrid, vdim, plo + 2, phi + 2, cfg->cells + 2);
  gkyl_create_grid_ranges(&vgrid, vghost, &vrng_ext, &vrng);
  gkyl_rect_grid_init(&pgrid, pdim, plo, phi, cfg->cells);
  gkyl_create_grid_ranges(&pgrid, pghost, &prng_ext, &prng);

  // Maps & Hamiltonian (host and device).
  struct gkyl_vlasov_position_map_inp pmap_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_velocity_map_inp vmap_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_position_map *pmap_h =
    gkyl_vlasov_position_map_new(&cgrid, &crng, &crng_ext, &cbasis, pmap_inp, false);
  struct gkyl_vlasov_position_map *pmap_d =
    gkyl_vlasov_position_map_new(&cgrid, &crng, &crng_ext, &cbasis, pmap_inp, true);
  struct gkyl_vlasov_velocity_map *vmap_h =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_inp, false, false);
  struct gkyl_vlasov_velocity_map *vmap_d =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_inp, false, true);

  struct gkyl_array *hamil_h = mkarr(false, vbasis.num_basis, vrng.volume);
  struct gkyl_array *gamma_h = mkarr(false, vbasis.num_basis, vrng.volume);
  gkyl_dg_vlasov_calc_hamil(
    &vgrid, &vbasis, &vrng, GKYL_MODEL_DEFAULT, vmap_h, hamil_h, gamma_h, false
  );
  struct gkyl_array *hamil_d = mkarr(true, vbasis.num_basis, vrng.volume);
  gkyl_array_copy(hamil_d, hamil_h);

  // Dummy unused aux arrays required by stock API.
  struct gkyl_array *ptens_h = mkarr(false, cbasis.num_basis * 18, crng_ext.volume);
  struct gkyl_array *ptens_d = mkarr(true, cbasis.num_basis * 18, crng_ext.volume);
  gkyl_array_clear(ptens_h, 0.0);
  gkyl_array_copy(ptens_d, ptens_h);

  // Inputs fin and qmem.
  struct gkyl_array *fin_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *qmem_h = mkarr(false, 8 * cbasis.num_basis, crng_ext.volume);
  gkyl_array_clear(qmem_h, 0.0);

  if (cfg->pattern == PAT_SMOOTH_PHYSICAL) {
    populate_smooth_physical(&pgrid, &prng_ext, &crng_ext, fin_h, qmem_h, cfg->amp);
  } else {
    fill_random_array(fin_h, cfg->seed, cfg->amp);
    fill_random_array(qmem_h, cfg->seed ^ 0x55aa33ccULL, cfg->amp);
    if (cfg->pattern == PAT_B_ZERO) {
      struct gkyl_range_iter it;
      gkyl_range_iter_init(&it, &crng_ext);
      while (gkyl_range_iter_next(&it)) {
        double *q = (double *)gkyl_array_fetch(qmem_h, gkyl_range_idx(&crng_ext, it.idx));
        for (int k = 24; k < 48; ++k) {
          q[k] = 0.0;
        }
      }
    } else if (cfg->pattern == PAT_B_HIGHER_MODES_ONLY) {
      // Adversarial gate test: B_x[0] = B_y[0] = B_z[0] = 0, higher modes 1..7 nonzero!
      struct gkyl_range_iter it;
      gkyl_range_iter_init(&it, &crng_ext);
      while (gkyl_range_iter_next(&it)) {
        double *q = (double *)gkyl_array_fetch(qmem_h, gkyl_range_idx(&crng_ext, it.idx));
        q[24] = 0.0;
        q[32] = 0.0;
        q[40] = 0.0;
      }
    } else if (cfg->pattern == PAT_SKIP_THRESH) {
      // Zero out mode 0 (and scale down below thresh) on ~2/3 of the cells in a checkerboard
      // pattern so both skipped and non-skipped stencil combinations are exercised.
      struct gkyl_range_iter it;
      gkyl_range_iter_init(&it, &prng_ext);
      while (gkyl_range_iter_next(&it)) {
        double *f = (double *)gkyl_array_fetch(fin_h, gkyl_range_idx(&prng_ext, it.idx));
        int par = (it.idx[0] + it.idx[1] + it.idx[2] + it.idx[3] + it.idx[4]) % 3;
        if (par != 0) {
          f[0] = 0.1 * cfg->skip_cell_thresh; // Below scaled threshold (raw * 4*sqrt(2))!
        } else {
          f[0] = 10.0 * cfg->skip_cell_thresh * (f[0] >= 0.0 ? 1.0 : -1.0);
        }
      }
    } else if (cfg->pattern == PAT_SKIP_ALL) {
      // Every cell below skip_cell_thresh: exercises #26/#27 overwrite-zeroing contract.
      struct gkyl_range_iter it;
      gkyl_range_iter_init(&it, &prng_ext);
      while (gkyl_range_iter_next(&it)) {
        double *f = (double *)gkyl_array_fetch(fin_h, gkyl_range_idx(&prng_ext, it.idx));
        f[0] = 0.05 * cfg->skip_cell_thresh;
      }
    } else if (cfg->pattern == PAT_CONST_SIGN_GUIDE) {
      // Strong uniform E_d + strong guide Bz with mild perturbations -> ~95% const-sign B!=0.
      struct gkyl_range_iter it;
      gkyl_range_iter_init(&it, &crng_ext);
      while (gkyl_range_iter_next(&it)) {
        double *q = (double *)gkyl_array_fetch(qmem_h, gkyl_range_idx(&crng_ext, it.idx));
        for (int k = 0; k < 48; ++k) {
          q[k] *= 0.05;
        }
        q[0] += 8.0 * cfg->amp; // Strong +Ex
        q[8] -= 7.5 * cfg->amp; // Strong -Ey
        q[16] += 9.0 * cfg->amp; // Strong +Ez
        q[24] += 0.25 * cfg->amp;
        q[32] -= 0.2 * cfg->amp;
        q[40] += 3.0 * cfg->amp; // Strong guide Bz
      }
    } else if (cfg->pattern == PAT_MIXED_SIGN_ALL_DIRS) {
      // Zero mode-0 E and B with large higher modes -> forces sign changes across (x,y) AND v!
      struct gkyl_range_iter it;
      gkyl_range_iter_init(&it, &crng_ext);
      while (gkyl_range_iter_next(&it)) {
        double *q = (double *)gkyl_array_fetch(qmem_h, gkyl_range_idx(&crng_ext, it.idx));
        for (int comp = 0; comp < 6; ++comp) {
          q[comp * 8 + 0] = 0.05 * q[comp * 8 + 0];
          for (int c = 1; c < 8; ++c) {
            q[comp * 8 + c] *= 3.0;
          }
        }
      }
    } else if (cfg->pattern == PAT_DIR1_VY_CROSS_ONLY) {
      // E == 0, By == 0, strong Bx & Bz with higher modes -> isolates dir==1 (vz*Bx - vx*Bz)!
      struct gkyl_range_iter it;
      gkyl_range_iter_init(&it, &crng_ext);
      while (gkyl_range_iter_next(&it)) {
        double *q = (double *)gkyl_array_fetch(qmem_h, gkyl_range_idx(&crng_ext, it.idx));
        for (int k = 0; k < 24; ++k) {
          q[k] = 0.0;
        }
        for (int k = 32; k < 40; ++k) {
          q[k] = 0.0;
        }
        q[24] = 2.5 * cfg->amp; // Strong Bx
        q[40] = -1.8 * cfg->amp; // Strong -Bz
      }
    } else if (cfg->pattern == PAT_OUTGOING_SKIP_THRESH) {
      // Strong uniform E+B (const-sign outgoing f_ext) combined with mixed skip_cell_thresh!
      struct gkyl_range_iter it;
      gkyl_range_iter_init(&it, &crng_ext);
      while (gkyl_range_iter_next(&it)) {
        double *q = (double *)gkyl_array_fetch(qmem_h, gkyl_range_idx(&crng_ext, it.idx));
        for (int k = 0; k < 48; ++k) {
          q[k] *= 0.03;
        }
        q[0] += 10.0 * cfg->amp;
        q[8] -= 10.0 * cfg->amp;
        q[16] += 10.0 * cfg->amp;
        q[40] += 1.5 * cfg->amp;
      }
      gkyl_range_iter_init(&it, &prng_ext);
      while (gkyl_range_iter_next(&it)) {
        double *f = (double *)gkyl_array_fetch(fin_h, gkyl_range_idx(&prng_ext, it.idx));
        int par = (it.idx[0] + it.idx[1] + it.idx[2] + it.idx[3] + it.idx[4]) % 3;
        if (par != 0) {
          f[0] = 0.1 * cfg->skip_cell_thresh;
        } else {
          f[0] = 10.0 * cfg->skip_cell_thresh * (f[0] >= 0.0 ? 1.0 : -1.0);
        }
      }
    } else if (cfg->pattern == PAT_SKIP_THRESH_1ULP_BOUNDARY) {
      // Place f[0] on the exact runtime stock threshold raw * pow(sqrt(2.0), pdim_rt), +-1 ULP
      // around it, and raw * 4*sqrt(2) (-2 ULP), verifying bit-identical skip decisions across
      // stock CPU, stock GPU, M1, and M2 under both FAST (-ffast-math) and STRICT builds.
      volatile int pdim_rt = pgrid.ndim;
      const double exact_thresh = cfg->skip_cell_thresh * pow(sqrt(2.0), (int)pdim_rt);
      const double below_1ulp = nextafter(exact_thresh, 0.0);
      const double below_2ulp = nextafter(below_1ulp, 0.0);
      const double above_1ulp = nextafter(exact_thresh, 2.0 * exact_thresh);
      struct gkyl_range_iter it;
      gkyl_range_iter_init(&it, &prng_ext);
      while (gkyl_range_iter_next(&it)) {
        double *f = (double *)gkyl_array_fetch(fin_h, gkyl_range_idx(&prng_ext, it.idx));
        int par = (it.idx[0] + it.idx[1] + it.idx[2] + it.idx[3] + it.idx[4]) % 4;
        double mag = (par == 0) ? exact_thresh :
                     (par == 1) ? below_1ulp :
                     (par == 2) ? above_1ulp :
                                  below_2ulp;
        f[0] = (f[0] >= 0.0 ? 1.0 : -1.0) * mag;
      }
    } else if (cfg->pattern == PAT_STRONG_EB_CANCEL) {
      // Strong |E|, |v x B| ~ 1e7 cancelling at GL4 velocity-face corners to +-1e-10 (strictly
      // inside 16 * DBL_EPSILON * a_scale ~ 1e-7), exercising the const_sign FP64 margin.
      const double gl4_xmax = 0.86113631159405257;
      const double b_mag = 1.0e7 * cfg->amp;
      const double bx = 1.0 * b_mag, by = -1.0 * b_mag, bz = 1.0 * b_mag;
      // Cell center & half-width of velocity cell idx=(3,3,3) on a 4^3 grid over plo..phi.
      int vref_idx[5] = {1, 1, 3, 3, 3};
      double vc[5] = {0};
      gkyl_rect_grid_cell_center(&pgrid, vref_idx, vc);
      const double hvx = 0.5 * pgrid.dx[2], hvy = 0.5 * pgrid.dx[3], hvz = 0.5 * pgrid.dx[4];
      const double ex0 = -(vc[3] * bz - vc[4] * by) + gl4_xmax * (fabs(bz) * hvy + fabs(by) * hvz);
      const double ey0 = -(vc[4] * bx - vc[2] * bz) - gl4_xmax * (fabs(bx) * hvz + fabs(bz) * hvx);
      const double ez0 = -(vc[2] * by - vc[3] * bx) + gl4_xmax * (fabs(by) * hvx + fabs(bx) * hvy);
      struct gkyl_range_iter it;
      gkyl_range_iter_init(&it, &crng_ext);
      while (gkyl_range_iter_next(&it)) {
        double *q = (double *)gkyl_array_fetch(qmem_h, gkyl_range_idx(&crng_ext, it.idx));
        for (int k = 0; k < 48; ++k) {
          q[k] *= 1.0e-11 * cfg->amp;
        }
        int cpar = (it.idx[0] + it.idx[1]) % 3;
        double eps_off = (cpar == 0) ? 1.0e-10 : ((cpar == 1) ? -1.0e-10 : 0.0);
        // Mode 0 of 2D serendipity basis has value 1/2 = 0.5, so modal coeff = 2.0 * phys_val.
        q[0] = 2.0 * (ex0 + eps_off);
        q[8] = 2.0 * (ey0 - eps_off);
        q[16] = 2.0 * (ez0 + eps_off);
        q[24] = 2.0 * bx;
        q[32] = 2.0 * by;
        q[40] = 2.0 * bz;
      }
    }
  }

  struct gkyl_array *fin_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *qmem_d = mkarr(true, 8 * cbasis.num_basis, crng_ext.volume);
  gkyl_array_copy(fin_d, fin_h);
  gkyl_array_copy(qmem_d, qmem_h);

  // Zero-flux flags.
  int zf[2 * GKYL_MAX_DIM] = {0};
  zf[0] = cfg->conf_zf[0];
  zf[1] = cfg->conf_zf[1];
  zf[5] = cfg->conf_zf[2];
  zf[6] = cfg->conf_zf[3];
  zf[2] = zf[3] = zf[4] = zf[7] = zf[8] = zf[9] = 1;

  // Build stock CPU & stock GPU updaters.
  struct gkyl_dg_vlasov_vel_flux_surf_inp vf_inp_h = {
    .phase_grid = &pgrid,
    .conf_basis = &cbasis,
    .phase_basis = &pbasis,
    .vel_map = vmap_h,
    .pos_map = pmap_h,
    .hamil_range = &vrng,
    .skip_cell_thresh = cfg->skip_cell_thresh,
    .model_id = GKYL_MODEL_DEFAULT,
    .hamil_id = GKYL_HAMIL_VEL_SPARSE,
    .has_E = cfg->has_E,
    .has_phi = false,
    .has_B = cfg->has_B,
    .has_rad = false,
    .use_lo = false,
    .use_gpu = false,
  };
  struct gkyl_dg_vlasov_vel_flux_surf_inp vf_inp_d = vf_inp_h;
  vf_inp_d.vel_map = vmap_d;
  vf_inp_d.pos_map = pmap_d;
  vf_inp_d.use_gpu = true;

  struct gkyl_dg_vlasov_vel_flux_surf *vf_up_h = gkyl_dg_vlasov_vel_flux_surf_inew(&vf_inp_h);
  struct gkyl_dg_vlasov_vel_flux_surf *vf_up_d = gkyl_dg_vlasov_vel_flux_surf_inew(&vf_inp_d);
  int nsurf = gkyl_dg_vlasov_vel_flux_surf_num_surf_basis(vf_up_h);
  TEST_CHECK(nsurf == 48);

  // Initial rhs, cflrate, vel_flux_surf buffers (shared sentinel across stock CPU, stock GPU, fast).
  struct gkyl_array *rhs_init_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *cfl_init_h = mkarr(false, 1, prng_ext.volume);
  struct gkyl_array *vf_init_h = mkarr(false, vdim * nsurf, prng_ext.volume);
  if (cfg->init_nonzero_rhs) {
    fill_random_array(rhs_init_h, cfg->seed ^ 0x11223344ULL, cfg->amp);
    fill_random_array(cfl_init_h, cfg->seed ^ 0x778899aaULL, 0.5);
  } else {
    gkyl_array_clear(rhs_init_h, 0.0);
    gkyl_array_clear(cfl_init_h, 0.0);
  }
  // Sentinel in vel_flux_surf ensures lower velocity edges (untouched) match identically.
  fill_const_array(vf_init_h, 0.123456789 * cfg->amp);

  // Stock CPU outputs.
  struct gkyl_array *vf_cpu = mkarr(false, vdim * nsurf, prng_ext.volume);
  struct gkyl_array *cfl_cpu = mkarr(false, 1, prng_ext.volume);
  struct gkyl_array *rhs_cpu = mkarr(false, pbasis.num_basis, prng_ext.volume);
  gkyl_array_copy(vf_cpu, vf_init_h);
  if (cfg->overwrite_cflrate) {
    gkyl_array_clear(cfl_cpu, 0.0);
  } else {
    gkyl_array_copy(cfl_cpu, cfl_init_h);
  }
  if (cfg->overwrite_rhs) {
    gkyl_array_clear(rhs_cpu, 0.0);
  } else {
    gkyl_array_copy(rhs_cpu, rhs_init_h);
  }

  // Stock GPU outputs.
  struct gkyl_array *vf_sgpu_d = mkarr(true, vdim * nsurf, prng_ext.volume);
  struct gkyl_array *cfl_sgpu_d = mkarr(true, 1, prng_ext.volume);
  struct gkyl_array *rhs_sgpu_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  gkyl_array_copy(vf_sgpu_d, vf_init_h);
  gkyl_array_copy(cfl_sgpu_d, cfl_cpu);
  gkyl_array_copy(rhs_sgpu_d, rhs_cpu);

  // Stock CPU & GPU dg_vlasov + hyper_dg.
  struct gkyl_dg_vlasov_inp eqn_inp_h = {
    .conf_basis = &cbasis,
    .phase_basis = &pbasis,
    .conf_range = &crng,
    .hamil_range = &vrng,
    .phase_range = &prng,
    .vel_map = vmap_h,
    .pos_map = pmap_h,
    .skip_cell_thresh = cfg->skip_cell_thresh,
    .model_id = GKYL_MODEL_DEFAULT,
    .hamil_id = GKYL_HAMIL_VEL_SPARSE,
    .has_E = cfg->has_E,
    .has_phi = false,
    .has_B = cfg->has_B,
    .has_rad = false,
    .poisson_tensor_conf = ptens_h,
    .hamil = hamil_h,
    .qmem = qmem_h,
    .pot_tot = NULL,
    .conf_flux_surf = NULL,
    .vel_flux_surf = vf_cpu,
    .f_no_J = NULL,
    .rad = NULL,
    .use_lo = false,
    .use_gpu = false,
  };
  struct gkyl_dg_vlasov_inp eqn_inp_d = eqn_inp_h;
  eqn_inp_d.vel_map = vmap_d;
  eqn_inp_d.pos_map = pmap_d;
  eqn_inp_d.poisson_tensor_conf = ptens_d;
  eqn_inp_d.hamil = hamil_d;
  eqn_inp_d.qmem = qmem_d;
  eqn_inp_d.vel_flux_surf = vf_sgpu_d;
  eqn_inp_d.use_gpu = true;

  struct gkyl_dg_eqn *eqn_h = gkyl_dg_vlasov_inew(&eqn_inp_h);
  struct gkyl_dg_eqn *eqn_d = gkyl_dg_vlasov_inew(&eqn_inp_d);
  int up_dirs[GKYL_MAX_DIM] = {0, 1, 2, 3, 4};
  struct gkyl_hyper_dg *hdg_h = gkyl_hyper_dg_new(&pgrid, &pbasis, eqn_h, 5, up_dirs, zf, 1, false);
  struct gkyl_hyper_dg *hdg_d = gkyl_hyper_dg_new(&pgrid, &pbasis, eqn_d, 5, up_dirs, zf, 1, true);

  // Execute stock CPU.
  gkyl_dg_vlasov_vel_flux_surf_advance(
    vf_up_h, &crng, &prng, ptens_h, hamil_h, qmem_h, NULL, NULL, fin_h, cfl_cpu, vf_cpu
  );
  gkyl_hyper_dg_advance(hdg_h, &prng, fin_h, cfl_cpu, rhs_cpu);

  // Execute stock GPU.
  gkyl_dg_vlasov_vel_flux_surf_advance(
    vf_up_d, &crng, &prng, ptens_d, hamil_d, qmem_d, NULL, NULL, fin_d, cfl_sgpu_d, vf_sgpu_d
  );
  gkyl_hyper_dg_advance(hdg_d, &prng, fin_d, cfl_sgpu_d, rhs_sgpu_d);

  struct gkyl_array *vf_sgpu_h = mkarr(false, vdim * nsurf, prng_ext.volume);
  struct gkyl_array *cfl_sgpu_h = mkarr(false, 1, prng_ext.volume);
  struct gkyl_array *rhs_sgpu_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
  gkyl_array_copy(vf_sgpu_h, vf_sgpu_d);
  gkyl_array_copy(cfl_sgpu_h, cfl_sgpu_d);
  gkyl_array_copy(rhs_sgpu_h, rhs_sgpu_d);

  // Execute Milestone 1 fast path (either local_ext ranges or packed local ranges).
  struct gkyl_range packed_rng;
  if (cfg->packed_zero_based) {
    gkyl_range_init_from_shape(&packed_rng, pdim, cfg->cells);
  } else {
    gkyl_range_init_from_shape1(&packed_rng, pdim, cfg->cells);
  }

  long rhs_vol = cfg->use_packed_ranges ? packed_rng.volume : prng_ext.volume;
  long vf_vol = cfg->use_packed_ranges ? packed_rng.volume : prng_ext.volume;

  struct gkyl_array *vf_fast_d = mkarr(true, vdim * nsurf, vf_vol);
  struct gkyl_array *cfl_fast_d = mkarr(true, 1, prng_ext.volume);
  struct gkyl_array *rhs_fast_d = mkarr(true, pbasis.num_basis, rhs_vol);

  // Seed fast buffers with nonzero junk even when overwrite_* is true (proves overwrite truly writes!).
  struct gkyl_array *rhs_fast_init_h = mkarr(false, pbasis.num_basis, rhs_vol);
  struct gkyl_array *vf_fast_init_h = mkarr(false, vdim * nsurf, vf_vol);
  if (cfg->use_packed_ranges) {
    // Copy interior of rhs_init_h / vf_init_h into packed layout (or junk if overwrite_rhs).
    fill_const_array(vf_fast_init_h, 0.123456789 * cfg->amp);
    struct gkyl_range_iter it;
    gkyl_range_iter_init(&it, &prng);
    while (gkyl_range_iter_next(&it)) {
      int pidx_p[5];
      for (int d = 0; d < 5; ++d) {
        pidx_p[d] = packed_rng.lower[d] + (it.idx[d] - prng.lower[d]);
      }
      double *dst =
        (double *)gkyl_array_fetch(rhs_fast_init_h, gkyl_range_idx(&packed_rng, pidx_p));
      const double *src =
        (const double *)gkyl_array_cfetch(rhs_init_h, gkyl_range_idx(&prng_ext, it.idx));
      for (int m = 0; m < 112; ++m) {
        dst[m] = cfg->overwrite_rhs ? (999.0 * cfg->amp + m) : src[m];
      }
    }
  } else {
    gkyl_array_copy(vf_fast_init_h, vf_init_h);
    gkyl_array_copy(rhs_fast_init_h, rhs_init_h);
    if (cfg->overwrite_rhs) {
      // Overwrite interior with sentinel junk while keeping ghost cells equal to rhs_cpu!
      struct gkyl_range_iter it;
      gkyl_range_iter_init(&it, &prng);
      while (gkyl_range_iter_next(&it)) {
        double *dst =
          (double *)gkyl_array_fetch(rhs_fast_init_h, gkyl_range_idx(&prng_ext, it.idx));
        for (int m = 0; m < 112; ++m) {
          dst[m] = 999.0 * cfg->amp + m;
        }
      }
      // Keep ghost cells matched to rhs_cpu (which was cleared to 0.0 when overwrite_rhs=true).
      gkyl_range_iter_init(&it, &prng_ext);
      while (gkyl_range_iter_next(&it)) {
        if (!gkyl_range_contains_idx(&prng, it.idx)) {
          double *dst =
            (double *)gkyl_array_fetch(rhs_fast_init_h, gkyl_range_idx(&prng_ext, it.idx));
          for (int m = 0; m < 112; ++m) {
            dst[m] = 0.0;
          }
        }
      }
    }
  }
  gkyl_array_copy(vf_fast_d, vf_fast_init_h);
  gkyl_array_copy(rhs_fast_d, rhs_fast_init_h);

  // Seed cfl_fast_d: if overwrite_cflrate, put nonzero junk inside prng (and 0 outside to match cfl_cpu).
  struct gkyl_array *cfl_fast_init_h = mkarr(false, 1, prng_ext.volume);
  if (cfg->overwrite_cflrate) {
    gkyl_array_clear(cfl_fast_init_h, 0.0);
    struct gkyl_range_iter it;
    gkyl_range_iter_init(&it, &prng);
    while (gkyl_range_iter_next(&it)) {
      ((double *)gkyl_array_fetch(cfl_fast_init_h, gkyl_range_idx(&prng_ext, it.idx)))[0] = 777.0;
    }
  } else {
    gkyl_array_copy(cfl_fast_init_h, cfl_init_h);
  }
  gkyl_array_copy(cfl_fast_d, cfl_fast_init_h);

  struct gkyl_dg_vlasov_colless_2x3v_p2_inp fast_inp = {
    .phase_grid = &pgrid,
    .conf_range = &crng,
    .vel_range = &vrng,
    .hamil_range = &vrng,
    .phase_range = &prng,
    .rhs_range = cfg->use_packed_ranges ? &packed_rng : NULL,
    .vel_flux_range = cfg->use_packed_ranges ? &packed_rng : NULL,
    .hamil = hamil_d,
    .qmem = qmem_d,
    .jacob_pos = pmap_d->jacob_pos,
    .jacob_vel = vmap_d->jacob_vel,
    .jacob_vel_surf = vmap_d->jacob_vel_surf,
    .skip_cell_thresh = cfg->skip_cell_thresh,
    .has_E = cfg->has_E,
    .has_B = cfg->has_B,
    .overwrite_rhs = cfg->overwrite_rhs,
    .overwrite_cflrate = cfg->overwrite_cflrate,
  };
  memcpy(fast_inp.zero_flux_flags, zf, sizeof(zf));

  const double tol = 1e-12;

  if (run_m1) {
    gkyl_dg_vlasov_colless_2x3v_p2_vel_flux_surf_cu(&fast_inp, fin_d, cfl_fast_d, vf_fast_d);
    gkyl_dg_vlasov_colless_2x3v_p2_hyper_dg_cu(&fast_inp, fin_d, vf_fast_d, cfl_fast_d, rhs_fast_d);

    // Copy back fast outputs to host (unpacking into prng_ext if packed for uniform comparison).
    struct gkyl_array *vf_fast_h = mkarr(false, vdim * nsurf, prng_ext.volume);
    struct gkyl_array *cfl_fast_h = mkarr(false, 1, prng_ext.volume);
    struct gkyl_array *rhs_fast_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
    gkyl_array_copy(cfl_fast_h, cfl_fast_d);

    if (cfg->use_packed_ranges) {
      struct gkyl_array *vf_pk_h = mkarr(false, vdim * nsurf, packed_rng.volume);
      struct gkyl_array *rhs_pk_h = mkarr(false, pbasis.num_basis, packed_rng.volume);
      gkyl_array_copy(vf_pk_h, vf_fast_d);
      gkyl_array_copy(rhs_pk_h, rhs_fast_d);
      gkyl_array_copy(vf_fast_h, vf_cpu);
      gkyl_array_copy(rhs_fast_h, rhs_cpu);
      struct gkyl_range_iter it;
      gkyl_range_iter_init(&it, &prng);
      while (gkyl_range_iter_next(&it)) {
        int pidx_p[5];
        for (int d = 0; d < 5; ++d) {
          pidx_p[d] = packed_rng.lower[d] + (it.idx[d] - prng.lower[d]);
        }
        long lin_ext = gkyl_range_idx(&prng_ext, it.idx);
        long lin_pk = gkyl_range_idx(&packed_rng, pidx_p);
        memcpy(
          gkyl_array_fetch(vf_fast_h, lin_ext), gkyl_array_cfetch(vf_pk_h, lin_pk),
          (size_t)(vdim * nsurf) * sizeof(double)
        );
        memcpy(
          gkyl_array_fetch(rhs_fast_h, lin_ext), gkyl_array_cfetch(rhs_pk_h, lin_pk),
          (size_t)pbasis.num_basis * sizeof(double)
        );
      }
      gkyl_array_release(vf_pk_h);
      gkyl_array_release(rhs_pk_h);
    } else {
      gkyl_array_copy(vf_fast_h, vf_fast_d);
      gkyl_array_copy(rhs_fast_h, rhs_fast_d);
    }

    struct gkyl_unit_array_diff d_vf_cpu =
      gkyl_unit_array_compare(vf_cpu, vf_fast_h, &prng_ext, &prng);
    struct gkyl_unit_array_diff d_vf_gpu =
      gkyl_unit_array_compare(vf_sgpu_h, vf_fast_h, &prng_ext, &prng);
    struct gkyl_unit_array_diff d_rhs_cpu =
      gkyl_unit_array_compare(rhs_cpu, rhs_fast_h, &prng_ext, &prng);
    struct gkyl_unit_array_diff d_rhs_gpu =
      gkyl_unit_array_compare(rhs_sgpu_h, rhs_fast_h, &prng_ext, &prng);
    struct gkyl_unit_array_diff d_cfl_cpu =
      gkyl_unit_array_compare(cfl_cpu, cfl_fast_h, &prng_ext, &prng);
    struct gkyl_unit_array_diff d_cfl_gpu =
      gkyl_unit_array_compare(cfl_sgpu_h, cfl_fast_h, &prng_ext, &prng);

    TEST_CHECK(gkyl_unit_array_diff_ok(&d_vf_cpu, tol));
    TEST_MSG(
      "%s M1 vf vs CPU: rel_l2=%.3e max_abs=%.3e ref_max=%.3e mode=%d nonfin=%ld out=%ld",
      cfg->name, d_vf_cpu.rel_l2, d_vf_cpu.max_abs, d_vf_cpu.ref_max, d_vf_cpu.worst_mode,
      d_vf_cpu.nonfinite, d_vf_cpu.changed_outside
    );
    TEST_CHECK(gkyl_unit_array_diff_ok(&d_vf_gpu, tol));
    TEST_MSG(
      "%s M1 vf vs GPU: rel_l2=%.3e max_abs=%.3e ref_max=%.3e mode=%d nonfin=%ld out=%ld",
      cfg->name, d_vf_gpu.rel_l2, d_vf_gpu.max_abs, d_vf_gpu.ref_max, d_vf_gpu.worst_mode,
      d_vf_gpu.nonfinite, d_vf_gpu.changed_outside
    );
    TEST_CHECK(gkyl_unit_array_diff_ok(&d_rhs_cpu, tol));
    TEST_MSG(
      "%s M1 rhs vs CPU: rel_l2=%.3e max_abs=%.3e ref_max=%.3e mode=%d nonfin=%ld out=%ld",
      cfg->name, d_rhs_cpu.rel_l2, d_rhs_cpu.max_abs, d_rhs_cpu.ref_max, d_rhs_cpu.worst_mode,
      d_rhs_cpu.nonfinite, d_rhs_cpu.changed_outside
    );
    TEST_CHECK(gkyl_unit_array_diff_ok(&d_rhs_gpu, tol));
    TEST_MSG(
      "%s M1 rhs vs GPU: rel_l2=%.3e max_abs=%.3e ref_max=%.3e mode=%d nonfin=%ld out=%ld",
      cfg->name, d_rhs_gpu.rel_l2, d_rhs_gpu.max_abs, d_rhs_gpu.ref_max, d_rhs_gpu.worst_mode,
      d_rhs_gpu.nonfinite, d_rhs_gpu.changed_outside
    );
    TEST_CHECK(gkyl_unit_array_diff_ok(&d_cfl_cpu, tol));
    TEST_MSG(
      "%s M1 cfl vs CPU: rel_l2=%.3e max_abs=%.3e ref_max=%.3e nonfin=%ld out=%ld", cfg->name,
      d_cfl_cpu.rel_l2, d_cfl_cpu.max_abs, d_cfl_cpu.ref_max, d_cfl_cpu.nonfinite,
      d_cfl_cpu.changed_outside
    );
    TEST_CHECK(gkyl_unit_array_diff_ok(&d_cfl_gpu, tol));
    TEST_MSG(
      "%s M1 cfl vs GPU: rel_l2=%.3e max_abs=%.3e ref_max=%.3e nonfin=%ld out=%ld", cfg->name,
      d_cfl_gpu.rel_l2, d_cfl_gpu.max_abs, d_cfl_gpu.ref_max, d_cfl_gpu.nonfinite,
      d_cfl_gpu.changed_outside
    );

    gkyl_array_release(vf_fast_h);
    gkyl_array_release(cfl_fast_h);
    gkyl_array_release(rhs_fast_h);
  }

  if (run_m2) {
    // Re-seed device buffers identically for Milestone 2 fused advance (no vel_flux_surf!).
    gkyl_array_copy(rhs_fast_d, rhs_fast_init_h);
    gkyl_array_copy(cfl_fast_d, cfl_fast_init_h);

    struct gkyl_array *m1i_cpu = NULL, *m1i_sgpu_d = NULL, *m1i_sgpu_h = NULL;
    struct gkyl_array *m1i_m2_d = NULL, *m1i_m2_h = NULL;
    if (cfg->test_m1i) {
      int m1i_nc = 3 * cbasis.num_basis;
      struct gkyl_mom_vlasov_inp minp_h = {
        .conf_basis = &cbasis,
        .phase_basis = &pbasis,
        .model_id = GKYL_MODEL_DEFAULT,
        .hamil_id = GKYL_HAMIL_VEL_SPARSE,
        .vel_range = &vrng,
        .vel_map = vmap_h,
        .hamil_range = &vrng,
        .hamil = hamil_h,
        .mom_type = GKYL_F_MOMENT_M1_FROM_H,
        .use_gpu = false,
      };
      struct gkyl_mom_vlasov_inp minp_d = minp_h;
      minp_d.vel_map = vmap_d;
      minp_d.hamil = hamil_d;
      minp_d.use_gpu = true;

      struct gkyl_mom_type *mt_h = gkyl_mom_vlasov_inew(&minp_h);
      struct gkyl_mom_type *mt_d = gkyl_mom_vlasov_inew(&minp_d);
      struct gkyl_mom_calc *mc_h = gkyl_mom_calc_new(&pgrid, mt_h, false);
      struct gkyl_mom_calc *mc_d = gkyl_mom_calc_new(&pgrid, mt_d, true);

      m1i_cpu = mkarr(false, m1i_nc, crng_ext.volume);
      m1i_sgpu_d = mkarr(true, m1i_nc, crng_ext.volume);
      m1i_sgpu_h = mkarr(false, m1i_nc, crng_ext.volume);
      m1i_m2_d = mkarr(true, m1i_nc, crng_ext.volume);
      m1i_m2_h = mkarr(false, m1i_nc, crng_ext.volume);

      // Seed ghost sentinel + nonzero interior junk in all three to test clear_range & ghost safety!
      fill_const_array(m1i_cpu, 42.25 * cfg->amp);
      gkyl_array_copy(m1i_sgpu_d, m1i_cpu);
      gkyl_array_copy(m1i_m2_d, m1i_cpu);

      gkyl_mom_calc_advance(mc_h, &prng, &crng, fin_h, m1i_cpu);
      gkyl_mom_calc_advance(mc_d, &prng, &crng, fin_d, m1i_sgpu_d);
      gkyl_array_copy(m1i_sgpu_h, m1i_sgpu_d);

      gkyl_mom_calc_release(mc_h);
      gkyl_mom_calc_release(mc_d);
      gkyl_mom_type_release(mt_h);
      gkyl_mom_type_release(mt_d);
    }

    gkyl_dg_vlasov_colless_2x3v_p2_fused_advance_cu(
      &fast_inp, fin_d, cfl_fast_d, rhs_fast_d, m1i_m2_d
    );

    struct gkyl_array *cfl_m2_h = mkarr(false, 1, prng_ext.volume);
    struct gkyl_array *rhs_m2_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
    gkyl_array_copy(cfl_m2_h, cfl_fast_d);

    if (cfg->use_packed_ranges) {
      struct gkyl_array *rhs_pk_h = mkarr(false, pbasis.num_basis, packed_rng.volume);
      gkyl_array_copy(rhs_pk_h, rhs_fast_d);
      gkyl_array_copy(rhs_m2_h, rhs_cpu);
      struct gkyl_range_iter it;
      gkyl_range_iter_init(&it, &prng);
      while (gkyl_range_iter_next(&it)) {
        int pidx_p[5];
        for (int d = 0; d < 5; ++d) {
          pidx_p[d] = packed_rng.lower[d] + (it.idx[d] - prng.lower[d]);
        }
        long lin_ext = gkyl_range_idx(&prng_ext, it.idx);
        long lin_pk = gkyl_range_idx(&packed_rng, pidx_p);
        memcpy(
          gkyl_array_fetch(rhs_m2_h, lin_ext), gkyl_array_cfetch(rhs_pk_h, lin_pk),
          (size_t)pbasis.num_basis * sizeof(double)
        );
      }
      gkyl_array_release(rhs_pk_h);
    } else {
      gkyl_array_copy(rhs_m2_h, rhs_fast_d);
    }

    struct gkyl_unit_array_diff d_rhs_cpu =
      gkyl_unit_array_compare(rhs_cpu, rhs_m2_h, &prng_ext, &prng);
    struct gkyl_unit_array_diff d_rhs_gpu =
      gkyl_unit_array_compare(rhs_sgpu_h, rhs_m2_h, &prng_ext, &prng);
    struct gkyl_unit_array_diff d_cfl_cpu =
      gkyl_unit_array_compare(cfl_cpu, cfl_m2_h, &prng_ext, &prng);
    struct gkyl_unit_array_diff d_cfl_gpu =
      gkyl_unit_array_compare(cfl_sgpu_h, cfl_m2_h, &prng_ext, &prng);

    TEST_CHECK(gkyl_unit_array_diff_ok(&d_rhs_cpu, tol));
    TEST_MSG(
      "%s M2 rhs vs CPU: rel_l2=%.3e max_abs=%.3e ref_max=%.3e mode=%d nonfin=%ld out=%ld",
      cfg->name, d_rhs_cpu.rel_l2, d_rhs_cpu.max_abs, d_rhs_cpu.ref_max, d_rhs_cpu.worst_mode,
      d_rhs_cpu.nonfinite, d_rhs_cpu.changed_outside
    );
    TEST_CHECK(gkyl_unit_array_diff_ok(&d_rhs_gpu, tol));
    TEST_MSG(
      "%s M2 rhs vs GPU: rel_l2=%.3e max_abs=%.3e ref_max=%.3e mode=%d nonfin=%ld out=%ld",
      cfg->name, d_rhs_gpu.rel_l2, d_rhs_gpu.max_abs, d_rhs_gpu.ref_max, d_rhs_gpu.worst_mode,
      d_rhs_gpu.nonfinite, d_rhs_gpu.changed_outside
    );
    TEST_CHECK(gkyl_unit_array_diff_ok(&d_cfl_cpu, tol));
    TEST_MSG(
      "%s M2 cfl vs CPU: rel_l2=%.3e max_abs=%.3e ref_max=%.3e nonfin=%ld out=%ld", cfg->name,
      d_cfl_cpu.rel_l2, d_cfl_cpu.max_abs, d_cfl_cpu.ref_max, d_cfl_cpu.nonfinite,
      d_cfl_cpu.changed_outside
    );
    TEST_CHECK(gkyl_unit_array_diff_ok(&d_cfl_gpu, tol));
    TEST_MSG(
      "%s M2 cfl vs GPU: rel_l2=%.3e max_abs=%.3e ref_max=%.3e nonfin=%ld out=%ld", cfg->name,
      d_cfl_gpu.rel_l2, d_cfl_gpu.max_abs, d_cfl_gpu.ref_max, d_cfl_gpu.nonfinite,
      d_cfl_gpu.changed_outside
    );

    if (cfg->test_m1i) {
      gkyl_array_copy(m1i_m2_h, m1i_m2_d);
      struct gkyl_unit_array_diff d_m1_cpu =
        gkyl_unit_array_compare(m1i_cpu, m1i_m2_h, &crng_ext, &crng);
      struct gkyl_unit_array_diff d_m1_gpu =
        gkyl_unit_array_compare(m1i_sgpu_h, m1i_m2_h, &crng_ext, &crng);
      TEST_CHECK(gkyl_unit_array_diff_ok(&d_m1_cpu, tol));
      TEST_MSG(
        "%s M2 m1i vs CPU: rel_l2=%.3e max_abs=%.3e ref_max=%.3e mode=%d nonfin=%ld out=%ld",
        cfg->name, d_m1_cpu.rel_l2, d_m1_cpu.max_abs, d_m1_cpu.ref_max, d_m1_cpu.worst_mode,
        d_m1_cpu.nonfinite, d_m1_cpu.changed_outside
      );
      TEST_CHECK(gkyl_unit_array_diff_ok(&d_m1_gpu, tol));
      TEST_MSG(
        "%s M2 m1i vs GPU: rel_l2=%.3e max_abs=%.3e ref_max=%.3e mode=%d nonfin=%ld out=%ld",
        cfg->name, d_m1_gpu.rel_l2, d_m1_gpu.max_abs, d_m1_gpu.ref_max, d_m1_gpu.worst_mode,
        d_m1_gpu.nonfinite, d_m1_gpu.changed_outside
      );
      gkyl_array_release(m1i_cpu);
      gkyl_array_release(m1i_sgpu_d);
      gkyl_array_release(m1i_sgpu_h);
      gkyl_array_release(m1i_m2_d);
      gkyl_array_release(m1i_m2_h);
    }

    gkyl_array_release(cfl_m2_h);
    gkyl_array_release(rhs_m2_h);
  }

  // Release everything.
  gkyl_hyper_dg_release(hdg_h);
  gkyl_hyper_dg_release(hdg_d);
  gkyl_dg_eqn_release(eqn_h);
  gkyl_dg_eqn_release(eqn_d);
  gkyl_dg_vlasov_vel_flux_surf_release(vf_up_h);
  gkyl_dg_vlasov_vel_flux_surf_release(vf_up_d);
  gkyl_vlasov_position_map_release(pmap_h);
  gkyl_vlasov_position_map_release(pmap_d);
  gkyl_vlasov_velocity_map_release(vmap_h);
  gkyl_vlasov_velocity_map_release(vmap_d);

  gkyl_array_release(hamil_h);
  gkyl_array_release(gamma_h);
  gkyl_array_release(hamil_d);
  gkyl_array_release(ptens_h);
  gkyl_array_release(ptens_d);
  gkyl_array_release(fin_h);
  gkyl_array_release(qmem_h);
  gkyl_array_release(fin_d);
  gkyl_array_release(qmem_d);
  gkyl_array_release(rhs_init_h);
  gkyl_array_release(cfl_init_h);
  gkyl_array_release(vf_init_h);
  gkyl_array_release(vf_cpu);
  gkyl_array_release(cfl_cpu);
  gkyl_array_release(rhs_cpu);
  gkyl_array_release(vf_sgpu_d);
  gkyl_array_release(cfl_sgpu_d);
  gkyl_array_release(rhs_sgpu_d);
  gkyl_array_release(vf_sgpu_h);
  gkyl_array_release(cfl_sgpu_h);
  gkyl_array_release(rhs_sgpu_h);
  gkyl_array_release(vf_fast_d);
  gkyl_array_release(cfl_fast_d);
  gkyl_array_release(rhs_fast_d);
  gkyl_array_release(rhs_fast_init_h);
  gkyl_array_release(vf_fast_init_h);
  gkyl_array_release(cfl_fast_init_h);
}

static void
test_m1_random_amplitudes_zero_and_nonzero_rhs(void)
{
  const struct colless2_case_cfg cases[] = {
    {
      .name = "rand_zero_rhs_amp1",
      .cells = {4, 3, 3, 5, 4},
      .pattern = PAT_RANDOM,
      .amp = 1.0,
      .has_E = true,
      .has_B = true,
      .conf_zf = {0, 0, 0, 0},
      .init_nonzero_rhs = false,
      .overwrite_rhs = false,
      .overwrite_cflrate = false,
      .use_packed_ranges = false,
      .skip_cell_thresh = 0.0,
      .seed = 1001,
    },
    {
      .name = "rand_zero_rhs_amp1e-6",
      .cells = {3, 4, 4, 3, 5},
      .pattern = PAT_RANDOM,
      .amp = 1e-6,
      .has_E = true,
      .has_B = true,
      .conf_zf = {0, 0, 0, 0},
      .init_nonzero_rhs = false,
      .overwrite_rhs = false,
      .overwrite_cflrate = false,
      .use_packed_ranges = false,
      .skip_cell_thresh = 0.0,
      .seed = 1002,
    },
    {
      .name = "rand_zero_rhs_amp1e4",
      .cells = {3, 3, 3, 3, 3},
      .pattern = PAT_RANDOM,
      .amp = 1e4,
      .has_E = true,
      .has_B = true,
      .conf_zf = {0, 0, 0, 0},
      .init_nonzero_rhs = false,
      .overwrite_rhs = false,
      .overwrite_cflrate = false,
      .use_packed_ranges = false,
      .skip_cell_thresh = 0.0,
      .seed = 1003,
    },
    {
      .name = "rand_nonzero_rhs_accum",
      .cells = {4, 3, 3, 5, 4},
      .pattern = PAT_RANDOM,
      .amp = 1.0,
      .has_E = true,
      .has_B = true,
      .conf_zf = {0, 0, 0, 0},
      .init_nonzero_rhs = true,
      .overwrite_rhs = false,
      .overwrite_cflrate = false,
      .use_packed_ranges = false,
      .skip_cell_thresh = 0.0,
      .seed = 1004,
    },
    {
      .name = "rand_overwrite_rhs_and_cfl",
      .cells = {4, 3, 3, 5, 4},
      .pattern = PAT_RANDOM,
      .amp = 1.0,
      .has_E = true,
      .has_B = true,
      .conf_zf = {0, 0, 0, 0},
      .init_nonzero_rhs = true,
      .overwrite_rhs = true,
      .overwrite_cflrate = true,
      .use_packed_ranges = false,
      .skip_cell_thresh = 0.0,
      .seed = 1005,
    },
  };
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
    run_parity_case(&cases[i], true, false);
  }
}

static void
test_m1_smooth_and_b_paths(void)
{
  const struct colless2_case_cfg cases[] = {
    {
      .name = "smooth_physical_E_and_B",
      .cells = {4, 4, 4, 4, 4},
      .pattern = PAT_SMOOTH_PHYSICAL,
      .amp = 1.0,
      .has_E = true,
      .has_B = true,
      .conf_zf = {0, 0, 0, 0},
      .init_nonzero_rhs = false,
      .overwrite_rhs = true,
      .overwrite_cflrate = true,
      .use_packed_ranges = false,
      .skip_cell_thresh = 0.0,
      .seed = 2001,
    },
    {
      .name = "b_zero_fast_path_hasB_true",
      .cells = {4, 3, 3, 4, 3},
      .pattern = PAT_B_ZERO,
      .amp = 1.0,
      .has_E = true,
      .has_B = true,
      .conf_zf = {0, 0, 0, 0},
      .init_nonzero_rhs = false,
      .overwrite_rhs = false,
      .overwrite_cflrate = false,
      .use_packed_ranges = false,
      .skip_cell_thresh = 0.0,
      .seed = 2002,
    },
    {
      .name = "b_disabled_hasB_false",
      .cells = {3, 4, 3, 3, 4},
      .pattern = PAT_RANDOM,
      .amp = 1.0,
      .has_E = true,
      .has_B = false,
      .conf_zf = {0, 0, 0, 0},
      .init_nonzero_rhs = false,
      .overwrite_rhs = false,
      .overwrite_cflrate = false,
      .use_packed_ranges = false,
      .skip_cell_thresh = 0.0,
      .seed = 2003,
    },
    {
      .name = "b_higher_modes_only_adversarial",
      .cells = {4, 3, 3, 4, 3},
      .pattern = PAT_B_HIGHER_MODES_ONLY,
      .amp = 1.0,
      .has_E = true,
      .has_B = true,
      .conf_zf = {0, 0, 0, 0},
      .init_nonzero_rhs = false,
      .overwrite_rhs = false,
      .overwrite_cflrate = false,
      .use_packed_ranges = false,
      .skip_cell_thresh = 0.0,
      .seed = 2004,
    },
    {
      .name = "streaming_only_noE_noB",
      .cells = {3, 3, 4, 3, 3},
      .pattern = PAT_RANDOM,
      .amp = 1.0,
      .has_E = false,
      .has_B = false,
      .conf_zf = {0, 0, 0, 0},
      .init_nonzero_rhs = false,
      .overwrite_rhs = false,
      .overwrite_cflrate = false,
      .use_packed_ranges = false,
      .skip_cell_thresh = 0.0,
      .seed = 2005,
    },
  };
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
    run_parity_case(&cases[i], true, false);
  }
}

static void
test_m1_boundaries_packed_and_skip(void)
{
  const struct colless2_case_cfg cases[] = {
    {
      .name = "conf_zero_flux_all4",
      .cells = {4, 3, 3, 4, 3},
      .pattern = PAT_RANDOM,
      .amp = 1.0,
      .has_E = true,
      .has_B = true,
      .conf_zf = {1, 1, 1, 1},
      .init_nonzero_rhs = false,
      .overwrite_rhs = false,
      .overwrite_cflrate = false,
      .use_packed_ranges = false,
      .skip_cell_thresh = 0.0,
      .seed = 3001,
    },
    {
      .name = "conf_zero_flux_mixed_edges",
      .cells = {3, 4, 3, 3, 4},
      .pattern = PAT_RANDOM,
      .amp = 1.0,
      .has_E = true,
      .has_B = true,
      .conf_zf = {1, 0, 0, 1},
      .init_nonzero_rhs = true,
      .overwrite_rhs = false,
      .overwrite_cflrate = false,
      .use_packed_ranges = false,
      .skip_cell_thresh = 0.0,
      .seed = 3002,
    },
    {
      .name = "packed_local_0based_overwrite",
      .cells = {4, 3, 3, 5, 4},
      .pattern = PAT_RANDOM,
      .amp = 1.0,
      .has_E = true,
      .has_B = true,
      .conf_zf = {0, 0, 0, 0},
      .init_nonzero_rhs = true,
      .overwrite_rhs = true,
      .overwrite_cflrate = true,
      .use_packed_ranges = true,
      .packed_zero_based = true,
      .skip_cell_thresh = 0.0,
      .seed = 3003,
    },
    {
      .name = "packed_local_1based_accum",
      .cells = {3, 4, 4, 3, 3},
      .pattern = PAT_RANDOM,
      .amp = 1.0,
      .has_E = true,
      .has_B = true,
      .conf_zf = {1, 0, 1, 0},
      .init_nonzero_rhs = true,
      .overwrite_rhs = false,
      .overwrite_cflrate = false,
      .use_packed_ranges = true,
      .packed_zero_based = false,
      .skip_cell_thresh = 0.0,
      .seed = 3004,
    },
    {
      .name = "skip_cell_thresh_mixed",
      .cells = {4, 3, 3, 4, 4},
      .pattern = PAT_SKIP_THRESH,
      .amp = 1.0,
      .has_E = true,
      .has_B = true,
      .conf_zf = {1, 0, 0, 1},
      .init_nonzero_rhs = false,
      .overwrite_rhs = false,
      .overwrite_cflrate = false,
      .use_packed_ranges = false,
      .skip_cell_thresh = 0.25,
      .seed = 3005,
    },
    {
      .name = "multi_tile_conf_9x10",
      .cells = {9, 10, 2, 3, 2},
      .pattern = PAT_SMOOTH_PHYSICAL,
      .amp = 1.0,
      .has_E = true,
      .has_B = true,
      .conf_zf = {0, 0, 0, 0},
      .init_nonzero_rhs = false,
      .overwrite_rhs = true,
      .overwrite_cflrate = true,
      .use_packed_ranges = true,
      .packed_zero_based = true,
      .skip_cell_thresh = 0.0,
      .seed = 3006,
    },
  };
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
    run_parity_case(&cases[i], true, false);
  }
}

static void
test_m2_fused_amplitudes_and_overwrite(void)
{
  const struct colless2_case_cfg cases[] = {
    {
      .name = "m2_rand_zero_rhs_amp1",
      .cells = {4, 3, 3, 5, 4},
      .pattern = PAT_RANDOM,
      .amp = 1.0,
      .has_E = true,
      .has_B = true,
      .conf_zf = {0, 0, 0, 0},
      .init_nonzero_rhs = false,
      .overwrite_rhs = false,
      .overwrite_cflrate = false,
      .use_packed_ranges = false,
      .skip_cell_thresh = 0.0,
      .test_m1i = false,
      .seed = 4001,
    },
    {
      .name = "m2_rand_zero_rhs_amp1e-6",
      .cells = {3, 4, 4, 3, 5},
      .pattern = PAT_RANDOM,
      .amp = 1e-6,
      .has_E = true,
      .has_B = true,
      .conf_zf = {0, 0, 0, 0},
      .init_nonzero_rhs = false,
      .overwrite_rhs = false,
      .overwrite_cflrate = false,
      .use_packed_ranges = false,
      .skip_cell_thresh = 0.0,
      .test_m1i = true,
      .seed = 4002,
    },
    {
      .name = "m2_rand_zero_rhs_amp1e4",
      .cells = {3, 3, 3, 3, 3},
      .pattern = PAT_RANDOM,
      .amp = 1e4,
      .has_E = true,
      .has_B = true,
      .conf_zf = {0, 0, 0, 0},
      .init_nonzero_rhs = false,
      .overwrite_rhs = false,
      .overwrite_cflrate = false,
      .use_packed_ranges = false,
      .skip_cell_thresh = 0.0,
      .test_m1i = true,
      .seed = 4003,
    },
    {
      .name = "m2_rand_nonzero_rhs_accum",
      .cells = {4, 3, 3, 5, 4},
      .pattern = PAT_RANDOM,
      .amp = 1.0,
      .has_E = true,
      .has_B = true,
      .conf_zf = {0, 0, 0, 0},
      .init_nonzero_rhs = true,
      .overwrite_rhs = false,
      .overwrite_cflrate = false,
      .use_packed_ranges = false,
      .skip_cell_thresh = 0.0,
      .test_m1i = false,
      .seed = 4004,
    },
    {
      .name = "m2_rand_overwrite_both",
      .cells = {4, 3, 3, 5, 4},
      .pattern = PAT_RANDOM,
      .amp = 1.0,
      .has_E = true,
      .has_B = true,
      .conf_zf = {0, 0, 0, 0},
      .init_nonzero_rhs = true,
      .overwrite_rhs = true,
      .overwrite_cflrate = true,
      .use_packed_ranges = false,
      .skip_cell_thresh = 0.0,
      .test_m1i = true,
      .seed = 4005,
    },
    {
      .name = "m2_rand_overwrite_rhs_only",
      .cells = {3, 3, 4, 4, 3},
      .pattern = PAT_RANDOM,
      .amp = 1.0,
      .has_E = true,
      .has_B = true,
      .conf_zf = {0, 0, 0, 0},
      .init_nonzero_rhs = true,
      .overwrite_rhs = true,
      .overwrite_cflrate = false,
      .use_packed_ranges = false,
      .skip_cell_thresh = 0.0,
      .test_m1i = false,
      .seed = 4006,
    },
    {
      .name = "m2_rand_overwrite_cfl_only",
      .cells = {3, 3, 4, 4, 3},
      .pattern = PAT_RANDOM,
      .amp = 1.0,
      .has_E = true,
      .has_B = true,
      .conf_zf = {0, 0, 0, 0},
      .init_nonzero_rhs = true,
      .overwrite_rhs = false,
      .overwrite_cflrate = true,
      .use_packed_ranges = false,
      .skip_cell_thresh = 0.0,
      .test_m1i = false,
      .seed = 4007,
    },
  };
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
    run_parity_case(&cases[i], false, true);
  }
}

// Verify unit-velocity-dimension grids (Nv_d == 1, exercising pure {0,2}, {0,1}, {0}, and Nvz==1
// TLA+ #2 partial-tile paths). Stock hyper_dg assumes Nv_d >= 2 for zero-flux boundaries, so we
// cross-check M2 fused against M1 direct (both apply exact zero-flux when at_lo && at_hi) and
// cross-check M2 fused M1i against stock CPU and GPU gkyl_mom_calc_advance.
static void
run_unit_vel_dim_m1_vs_m2_case(const struct colless2_case_cfg *cfg)
{
  const int cdim = 2, vdim = 3, pdim = 5;
  struct gkyl_basis cbasis, vbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 2);
  gkyl_cart_modal_serendip(&vbasis, vdim, 2);
  gkyl_cart_modal_serendip(&pbasis, pdim, 2);

  double plo[5] = {0.0, -0.5, -2.4, -2.1, -1.9};
  double phi[5] = {2.0, 1.5, 2.2, 2.5, 2.3};
  int pghost[5] = {1, 1, 0, 0, 0};
  int cghost[2] = {1, 1};
  int vghost[3] = {0, 0, 0};

  struct gkyl_rect_grid cgrid, vgrid, pgrid;
  struct gkyl_range crng, crng_ext, vrng, vrng_ext, prng, prng_ext;
  gkyl_rect_grid_init(&cgrid, cdim, plo, phi, cfg->cells);
  gkyl_create_grid_ranges(&cgrid, cghost, &crng_ext, &crng);
  gkyl_rect_grid_init(&vgrid, vdim, plo + 2, phi + 2, cfg->cells + 2);
  gkyl_create_grid_ranges(&vgrid, vghost, &vrng_ext, &vrng);
  gkyl_rect_grid_init(&pgrid, pdim, plo, phi, cfg->cells);
  gkyl_create_grid_ranges(&pgrid, pghost, &prng_ext, &prng);

  struct gkyl_vlasov_position_map_inp pmap_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_velocity_map_inp vmap_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_position_map *pmap_d =
    gkyl_vlasov_position_map_new(&cgrid, &crng, &crng_ext, &cbasis, pmap_inp, true);
  struct gkyl_vlasov_velocity_map *vmap_h =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_inp, false, false);
  struct gkyl_vlasov_velocity_map *vmap_d =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_inp, false, true);

  struct gkyl_array *hamil_h = mkarr(false, vbasis.num_basis, vrng.volume);
  struct gkyl_array *gamma_h = mkarr(false, vbasis.num_basis, vrng.volume);
  gkyl_dg_vlasov_calc_hamil(
    &vgrid, &vbasis, &vrng, GKYL_MODEL_DEFAULT, vmap_h, hamil_h, gamma_h, false
  );
  struct gkyl_array *hamil_d = mkarr(true, vbasis.num_basis, vrng.volume);
  gkyl_array_copy(hamil_d, hamil_h);

  struct gkyl_array *fin_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *qmem_h = mkarr(false, 8 * cbasis.num_basis, crng_ext.volume);
  fill_random_array(fin_h, cfg->seed, cfg->amp);
  fill_random_array(qmem_h, cfg->seed ^ 0x55aa33ccULL, cfg->amp);
  struct gkyl_array *fin_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *qmem_d = mkarr(true, 8 * cbasis.num_basis, crng_ext.volume);
  gkyl_array_copy(fin_d, fin_h);
  gkyl_array_copy(qmem_d, qmem_h);

  int zf[2 * GKYL_MAX_DIM] = {0};
  zf[0] = cfg->conf_zf[0];
  zf[1] = cfg->conf_zf[1];
  zf[5] = cfg->conf_zf[2];
  zf[6] = cfg->conf_zf[3];
  zf[2] = zf[3] = zf[4] = zf[7] = zf[8] = zf[9] = 1;

  struct gkyl_dg_vlasov_colless_2x3v_p2_inp inp = {
    .phase_grid = &pgrid,
    .conf_range = &crng,
    .vel_range = &vrng,
    .hamil_range = &vrng,
    .phase_range = &prng,
    .hamil = hamil_d,
    .qmem = qmem_d,
    .jacob_pos = pmap_d->jacob_pos,
    .jacob_vel = vmap_d->jacob_vel,
    .jacob_vel_surf = vmap_d->jacob_vel_surf,
    .skip_cell_thresh = 0.0,
    .has_E = cfg->has_E,
    .has_B = cfg->has_B,
    .overwrite_rhs = cfg->overwrite_rhs,
    .overwrite_cflrate = cfg->overwrite_cflrate,
  };
  memcpy(inp.zero_flux_flags, zf, sizeof(zf));

  struct gkyl_array *rhs_init_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *cfl_init_h = mkarr(false, 1, prng_ext.volume);
  fill_random_array(rhs_init_h, cfg->seed ^ 0x11223344ULL, cfg->amp);
  fill_random_array(cfl_init_h, cfg->seed ^ 0x778899aaULL, 0.5);

  struct gkyl_array *vf_d = mkarr(true, vdim * 48, prng_ext.volume);
  struct gkyl_array *rhs_m1_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *cfl_m1_d = mkarr(true, 1, prng_ext.volume);
  struct gkyl_array *rhs_m2_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *cfl_m2_d = mkarr(true, 1, prng_ext.volume);
  gkyl_array_clear(vf_d, 0.0);
  gkyl_array_copy(rhs_m1_d, rhs_init_h);
  gkyl_array_copy(cfl_m1_d, cfl_init_h);
  gkyl_array_copy(rhs_m2_d, rhs_init_h);
  gkyl_array_copy(cfl_m2_d, cfl_init_h);

  int m1i_nc = 3 * cbasis.num_basis;
  struct gkyl_mom_vlasov_inp minp_h = {
    .conf_basis = &cbasis,
    .phase_basis = &pbasis,
    .model_id = GKYL_MODEL_DEFAULT,
    .hamil_id = GKYL_HAMIL_VEL_SPARSE,
    .vel_range = &vrng,
    .vel_map = vmap_h,
    .hamil_range = &vrng,
    .hamil = hamil_h,
    .mom_type = GKYL_F_MOMENT_M1_FROM_H,
    .use_gpu = false,
  };
  struct gkyl_mom_type *mt_h = gkyl_mom_vlasov_inew(&minp_h);
  struct gkyl_mom_calc *mc_h = gkyl_mom_calc_new(&pgrid, mt_h, false);
  struct gkyl_array *m1i_cpu = mkarr(false, m1i_nc, crng_ext.volume);
  struct gkyl_array *m1i_m2_d = mkarr(true, m1i_nc, crng_ext.volume);
  struct gkyl_array *m1i_m2_h = mkarr(false, m1i_nc, crng_ext.volume);
  fill_const_array(m1i_cpu, 42.25 * cfg->amp);
  gkyl_array_copy(m1i_m2_d, m1i_cpu);
  gkyl_mom_calc_advance(mc_h, &prng, &crng, fin_h, m1i_cpu);

  gkyl_dg_vlasov_colless_2x3v_p2_vel_flux_surf_cu(&inp, fin_d, cfl_m1_d, vf_d);
  gkyl_dg_vlasov_colless_2x3v_p2_hyper_dg_cu(&inp, fin_d, vf_d, cfl_m1_d, rhs_m1_d);
  gkyl_dg_vlasov_colless_2x3v_p2_fused_advance_cu(&inp, fin_d, cfl_m2_d, rhs_m2_d, m1i_m2_d);

  struct gkyl_array *rhs_m1_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *cfl_m1_h = mkarr(false, 1, prng_ext.volume);
  struct gkyl_array *rhs_m2_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *cfl_m2_h = mkarr(false, 1, prng_ext.volume);
  gkyl_array_copy(rhs_m1_h, rhs_m1_d);
  gkyl_array_copy(cfl_m1_h, cfl_m1_d);
  gkyl_array_copy(rhs_m2_h, rhs_m2_d);
  gkyl_array_copy(cfl_m2_h, cfl_m2_d);
  gkyl_array_copy(m1i_m2_h, m1i_m2_d);

  const double tol = 1e-12;
  struct gkyl_unit_array_diff d_rhs = gkyl_unit_array_compare(rhs_m1_h, rhs_m2_h, &prng_ext, &prng);
  struct gkyl_unit_array_diff d_cfl = gkyl_unit_array_compare(cfl_m1_h, cfl_m2_h, &prng_ext, &prng);
  struct gkyl_unit_array_diff d_m1 = gkyl_unit_array_compare(m1i_cpu, m1i_m2_h, &crng_ext, &crng);
  TEST_CHECK(gkyl_unit_array_diff_ok(&d_rhs, tol));
  TEST_MSG(
    "%s M2 vs M1 rhs: rel_l2=%.3e max_abs=%.3e nonfin=%ld out=%ld", cfg->name, d_rhs.rel_l2,
    d_rhs.max_abs, d_rhs.nonfinite, d_rhs.changed_outside
  );
  TEST_CHECK(gkyl_unit_array_diff_ok(&d_cfl, tol));
  TEST_MSG(
    "%s M2 vs M1 cfl: rel_l2=%.3e max_abs=%.3e nonfin=%ld out=%ld", cfg->name, d_cfl.rel_l2,
    d_cfl.max_abs, d_cfl.nonfinite, d_cfl.changed_outside
  );
  TEST_CHECK(gkyl_unit_array_diff_ok(&d_m1, tol));
  TEST_MSG(
    "%s M2 m1i vs CPU: rel_l2=%.3e max_abs=%.3e nonfin=%ld out=%ld", cfg->name, d_m1.rel_l2,
    d_m1.max_abs, d_m1.nonfinite, d_m1.changed_outside
  );

  gkyl_mom_calc_release(mc_h);
  gkyl_mom_type_release(mt_h);
  gkyl_vlasov_position_map_release(pmap_d);
  gkyl_vlasov_velocity_map_release(vmap_h);
  gkyl_vlasov_velocity_map_release(vmap_d);
  gkyl_array_release(hamil_h);
  gkyl_array_release(gamma_h);
  gkyl_array_release(hamil_d);
  gkyl_array_release(fin_h);
  gkyl_array_release(qmem_h);
  gkyl_array_release(fin_d);
  gkyl_array_release(qmem_d);
  gkyl_array_release(rhs_init_h);
  gkyl_array_release(cfl_init_h);
  gkyl_array_release(vf_d);
  gkyl_array_release(rhs_m1_d);
  gkyl_array_release(cfl_m1_d);
  gkyl_array_release(rhs_m2_d);
  gkyl_array_release(cfl_m2_d);
  gkyl_array_release(rhs_m1_h);
  gkyl_array_release(cfl_m1_h);
  gkyl_array_release(rhs_m2_h);
  gkyl_array_release(cfl_m2_h);
  gkyl_array_release(m1i_cpu);
  gkyl_array_release(m1i_m2_d);
  gkyl_array_release(m1i_m2_h);
}

static void
test_m2_fused_partial_tiles_and_edges(void)
{
  // Exercises all 4 TLA+ #2 partial-tile velocity shapes ({0,1,2,3}, {0,2}, {0,1}, {0}),
  // multi-CTA velocity-tile atomicAdd reduction for M1i, and Nv_d == 1 unit-dim edge shapes.
  const struct colless2_case_cfg stock_cases[] = {
    {
      .name = "m2_tile_all4_shapes_3x5x4",
      .cells = {3, 2, 3, 5, 4},
      .pattern = PAT_RANDOM,
      .amp = 1.0,
      .has_E = true,
      .has_B = true,
      .conf_zf = {0, 0, 0, 0},
      .init_nonzero_rhs = false,
      .overwrite_rhs = true,
      .overwrite_cflrate = true,
      .use_packed_ranges = false,
      .skip_cell_thresh = 0.0,
      .test_m1i = true,
      .seed = 5001,
    },
    {
      .name = "m2_tile_partial_y_2x3x2",
      .cells = {2, 2, 2, 3, 2},
      .pattern = PAT_RANDOM,
      .amp = 1.0,
      .has_E = true,
      .has_B = true,
      .conf_zf = {0, 0, 0, 0},
      .init_nonzero_rhs = true,
      .overwrite_rhs = true,
      .overwrite_cflrate = true,
      .use_packed_ranges = false,
      .skip_cell_thresh = 0.0,
      .test_m1i = true,
      .seed = 5002,
    },
    {
      .name = "m2_tile_partial_x_3x2x2",
      .cells = {2, 2, 3, 2, 2},
      .pattern = PAT_RANDOM,
      .amp = 1.0,
      .has_E = true,
      .has_B = true,
      .conf_zf = {0, 0, 0, 0},
      .init_nonzero_rhs = true,
      .overwrite_rhs = false,
      .overwrite_cflrate = false,
      .use_packed_ranges = false,
      .skip_cell_thresh = 0.0,
      .test_m1i = true,
      .seed = 5003,
    },
    {
      .name = "m2_tile_all4_3x3x2",
      .cells = {2, 2, 3, 3, 2},
      .pattern = PAT_RANDOM,
      .amp = 1.0,
      .has_E = true,
      .has_B = true,
      .conf_zf = {0, 0, 0, 0},
      .init_nonzero_rhs = true,
      .overwrite_rhs = true,
      .overwrite_cflrate = true,
      .use_packed_ranges = false,
      .skip_cell_thresh = 0.0,
      .test_m1i = true,
      .seed = 5004,
    },
    {
      .name = "m2_tile_full_2x2x2",
      .cells = {3, 3, 2, 2, 2},
      .pattern = PAT_RANDOM,
      .amp = 1.0,
      .has_E = true,
      .has_B = true,
      .conf_zf = {1, 0, 0, 1},
      .init_nonzero_rhs = false,
      .overwrite_rhs = true,
      .overwrite_cflrate = true,
      .use_packed_ranges = false,
      .skip_cell_thresh = 0.0,
      .test_m1i = true,
      .seed = 5005,
    },
    {
      .name = "m2_tile_multi_cta_5x5x4_m1i",
      .cells = {2, 3, 5, 5, 4},
      .pattern = PAT_SMOOTH_PHYSICAL,
      .amp = 1.0,
      .has_E = true,
      .has_B = true,
      .conf_zf = {0, 0, 0, 0},
      .init_nonzero_rhs = false,
      .overwrite_rhs = true,
      .overwrite_cflrate = true,
      .use_packed_ranges = false,
      .skip_cell_thresh = 0.0,
      .test_m1i = true,
      .seed = 5006,
    },
  };
  for (size_t i = 0; i < sizeof(stock_cases) / sizeof(stock_cases[0]); ++i) {
    run_parity_case(&stock_cases[i], false, true);
  }

  const struct colless2_case_cfg unit_dim_cases[] = {
    {
      .name = "m2_unit_nvx1_1x3x2",
      .cells = {2, 2, 1, 3, 2},
      .amp = 1.0,
      .has_E = true,
      .has_B = true,
      .conf_zf = {0, 0, 0, 0},
      .overwrite_rhs = true,
      .overwrite_cflrate = true,
      .seed = 5101,
    },
    {
      .name = "m2_unit_nvy1_3x1x2",
      .cells = {2, 2, 3, 1, 2},
      .amp = 1.0,
      .has_E = true,
      .has_B = true,
      .conf_zf = {0, 0, 0, 0},
      .overwrite_rhs = false,
      .overwrite_cflrate = false,
      .seed = 5102,
    },
    {
      .name = "m2_unit_1x1x1",
      .cells = {2, 2, 1, 1, 1},
      .amp = 1.0,
      .has_E = true,
      .has_B = true,
      .conf_zf = {0, 0, 0, 0},
      .overwrite_rhs = true,
      .overwrite_cflrate = true,
      .seed = 5103,
    },
    {
      .name = "m2_unit_nvz1_2x2x1",
      .cells = {3, 3, 2, 2, 1},
      .amp = 1.0,
      .has_E = true,
      .has_B = true,
      .conf_zf = {1, 0, 0, 1},
      .overwrite_rhs = true,
      .overwrite_cflrate = true,
      .seed = 5104,
    },
  };
  for (size_t i = 0; i < sizeof(unit_dim_cases) / sizeof(unit_dim_cases[0]); ++i) {
    run_unit_vel_dim_m1_vs_m2_case(&unit_dim_cases[i]);
  }
}

static void
test_m2_fused_physics_b_packed_and_skip(void)
{
  const struct colless2_case_cfg cases[] = {
    {
      .name = "m2_smooth_physical_E_and_B_m1i",
      .cells = {4, 4, 4, 4, 4},
      .pattern = PAT_SMOOTH_PHYSICAL,
      .amp = 1.0,
      .has_E = true,
      .has_B = true,
      .conf_zf = {0, 0, 0, 0},
      .init_nonzero_rhs = false,
      .overwrite_rhs = true,
      .overwrite_cflrate = true,
      .use_packed_ranges = false,
      .skip_cell_thresh = 0.0,
      .test_m1i = true,
      .seed = 6001,
    },
    {
      .name = "m2_b_zero_fast_path",
      .cells = {4, 3, 3, 4, 3},
      .pattern = PAT_B_ZERO,
      .amp = 1.0,
      .has_E = true,
      .has_B = true,
      .conf_zf = {0, 0, 0, 0},
      .init_nonzero_rhs = false,
      .overwrite_rhs = true,
      .overwrite_cflrate = true,
      .use_packed_ranges = false,
      .skip_cell_thresh = 0.0,
      .test_m1i = false,
      .seed = 6002,
    },
    {
      .name = "m2_b_disabled_hasB_false",
      .cells = {3, 4, 3, 3, 4},
      .pattern = PAT_RANDOM,
      .amp = 1.0,
      .has_E = true,
      .has_B = false,
      .conf_zf = {0, 0, 0, 0},
      .init_nonzero_rhs = false,
      .overwrite_rhs = false,
      .overwrite_cflrate = false,
      .use_packed_ranges = false,
      .skip_cell_thresh = 0.0,
      .test_m1i = false,
      .seed = 6003,
    },
    {
      .name = "m2_b_higher_modes_adversarial",
      .cells = {4, 3, 3, 4, 3},
      .pattern = PAT_B_HIGHER_MODES_ONLY,
      .amp = 1.0,
      .has_E = true,
      .has_B = true,
      .conf_zf = {0, 0, 0, 0},
      .init_nonzero_rhs = false,
      .overwrite_rhs = false,
      .overwrite_cflrate = false,
      .use_packed_ranges = false,
      .skip_cell_thresh = 0.0,
      .test_m1i = false,
      .seed = 6004,
    },
    {
      .name = "m2_streaming_only_noE_noB",
      .cells = {3, 3, 4, 3, 3},
      .pattern = PAT_RANDOM,
      .amp = 1.0,
      .has_E = false,
      .has_B = false,
      .conf_zf = {0, 0, 0, 0},
      .init_nonzero_rhs = false,
      .overwrite_rhs = true,
      .overwrite_cflrate = true,
      .use_packed_ranges = false,
      .skip_cell_thresh = 0.0,
      .test_m1i = true,
      .seed = 6005,
    },
    {
      .name = "m2_conf_zero_flux_all4",
      .cells = {4, 3, 3, 4, 3},
      .pattern = PAT_RANDOM,
      .amp = 1.0,
      .has_E = true,
      .has_B = true,
      .conf_zf = {1, 1, 1, 1},
      .init_nonzero_rhs = true,
      .overwrite_rhs = false,
      .overwrite_cflrate = false,
      .use_packed_ranges = false,
      .skip_cell_thresh = 0.0,
      .test_m1i = false,
      .seed = 6006,
    },
    {
      .name = "m2_packed_local_0based_overwrite",
      .cells = {4, 3, 3, 5, 4},
      .pattern = PAT_RANDOM,
      .amp = 1.0,
      .has_E = true,
      .has_B = true,
      .conf_zf = {0, 0, 0, 0},
      .init_nonzero_rhs = true,
      .overwrite_rhs = true,
      .overwrite_cflrate = true,
      .use_packed_ranges = true,
      .packed_zero_based = true,
      .skip_cell_thresh = 0.0,
      .test_m1i = true,
      .seed = 6007,
    },
    {
      .name = "m2_packed_local_1based_accum",
      .cells = {3, 4, 4, 3, 3},
      .pattern = PAT_RANDOM,
      .amp = 1.0,
      .has_E = true,
      .has_B = true,
      .conf_zf = {1, 0, 1, 0},
      .init_nonzero_rhs = true,
      .overwrite_rhs = false,
      .overwrite_cflrate = false,
      .use_packed_ranges = true,
      .packed_zero_based = false,
      .skip_cell_thresh = 0.0,
      .test_m1i = false,
      .seed = 6008,
    },
    {
      .name = "m2_skip_thresh_mixed_accum",
      .cells = {4, 3, 3, 4, 4},
      .pattern = PAT_SKIP_THRESH,
      .amp = 1.0,
      .has_E = true,
      .has_B = true,
      .conf_zf = {1, 0, 0, 1},
      .init_nonzero_rhs = false,
      .overwrite_rhs = false,
      .overwrite_cflrate = false,
      .use_packed_ranges = false,
      .skip_cell_thresh = 0.25,
      .test_m1i = false,
      .seed = 6009,
    },
    {
      .name = "m2_skip_all_overwrite_zeroing",
      .cells = {3, 3, 3, 3, 3},
      .pattern = PAT_SKIP_ALL,
      .amp = 1.0,
      .has_E = true,
      .has_B = true,
      .conf_zf = {0, 0, 0, 0},
      .init_nonzero_rhs = true,
      .overwrite_rhs = true,
      .overwrite_cflrate = true,
      .use_packed_ranges = false,
      .skip_cell_thresh = 1.0,
      .test_m1i = false,
      .seed = 6010,
    },
    {
      .name = "m2_multi_tile_conf_9x10_packed_m1i",
      .cells = {9, 10, 3, 3, 3},
      .pattern = PAT_SMOOTH_PHYSICAL,
      .amp = 1.0,
      .has_E = true,
      .has_B = true,
      .conf_zf = {0, 0, 0, 0},
      .init_nonzero_rhs = false,
      .overwrite_rhs = true,
      .overwrite_cflrate = true,
      .use_packed_ranges = true,
      .packed_zero_based = true,
      .skip_cell_thresh = 0.0,
      .test_m1i = true,
      .seed = 6011,
    },
  };
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
    run_parity_case(&cases[i], false, true);
  }
}

// Verify Nx == 1 or Ny == 1 configuration grids with dual zero-flux walls ({ZF, ZF}):
// poisons ghost cells along the dual-ZF conf direction(s) with NAN in both fin and jacob_pos
// to prove zero ghost reads, verifies M2 vs M1 parity + M1i vs CPU, and checks exact global
// density conservation when all 10 domain walls are zero-flux.
static void
run_unit_conf_dual_zf_case(const struct colless2_case_cfg *cfg, bool check_conservation)
{
  const int cdim = 2, vdim = 3, pdim = 5;
  struct gkyl_basis cbasis, vbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 2);
  gkyl_cart_modal_serendip(&vbasis, vdim, 2);
  gkyl_cart_modal_serendip(&pbasis, pdim, 2);

  double plo[5] = {0.0, -0.5, -2.4, -2.1, -1.9};
  double phi[5] = {2.0, 1.5, 2.2, 2.5, 2.3};
  int pghost[5] = {1, 1, 0, 0, 0};
  int cghost[2] = {1, 1};
  int vghost[3] = {0, 0, 0};

  struct gkyl_rect_grid cgrid, vgrid, pgrid;
  struct gkyl_range crng, crng_ext, vrng, vrng_ext, prng, prng_ext;
  gkyl_rect_grid_init(&cgrid, cdim, plo, phi, cfg->cells);
  gkyl_create_grid_ranges(&cgrid, cghost, &crng_ext, &crng);
  gkyl_rect_grid_init(&vgrid, vdim, plo + 2, phi + 2, cfg->cells + 2);
  gkyl_create_grid_ranges(&vgrid, vghost, &vrng_ext, &vrng);
  gkyl_rect_grid_init(&pgrid, pdim, plo, phi, cfg->cells);
  gkyl_create_grid_ranges(&pgrid, pghost, &prng_ext, &prng);

  struct gkyl_vlasov_position_map_inp pmap_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_velocity_map_inp vmap_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_position_map *pmap_h =
    gkyl_vlasov_position_map_new(&cgrid, &crng, &crng_ext, &cbasis, pmap_inp, false);
  struct gkyl_vlasov_velocity_map *vmap_h =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_inp, false, false);
  struct gkyl_vlasov_velocity_map *vmap_d =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_inp, false, true);

  struct gkyl_array *hamil_h = mkarr(false, vbasis.num_basis, vrng.volume);
  struct gkyl_array *gamma_h = mkarr(false, vbasis.num_basis, vrng.volume);
  gkyl_dg_vlasov_calc_hamil(
    &vgrid, &vbasis, &vrng, GKYL_MODEL_DEFAULT, vmap_h, hamil_h, gamma_h, false
  );
  struct gkyl_array *hamil_d = mkarr(true, vbasis.num_basis, vrng.volume);
  gkyl_array_copy(hamil_d, hamil_h);

  struct gkyl_array *fin_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *qmem_h = mkarr(false, 8 * cbasis.num_basis, crng_ext.volume);
  struct gkyl_array *jpos_h = mkarr(false, pmap_h->jacob_pos->ncomp, crng_ext.volume);
  fill_random_array(fin_h, cfg->seed, cfg->amp);
  fill_random_array(qmem_h, cfg->seed ^ 0x55aa33ccULL, cfg->amp);
  gkyl_array_copy(jpos_h, pmap_h->jacob_pos);

  bool dual_zf_x = (cfg->cells[0] == 1 && cfg->conf_zf[0] && cfg->conf_zf[2]);
  bool dual_zf_y = (cfg->cells[1] == 1 && cfg->conf_zf[1] && cfg->conf_zf[3]);

  // Poison ghost cells along dual-ZF conf directions with qNaN in both fin and jacob_pos.
  const double qnan = colless2_ieee_qnan();
  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, &prng_ext);
  while (gkyl_range_iter_next(&it)) {
    bool bad_x = dual_zf_x && (it.idx[0] < prng.lower[0] || it.idx[0] > prng.upper[0]);
    bool bad_y = dual_zf_y && (it.idx[1] < prng.lower[1] || it.idx[1] > prng.upper[1]);
    if (bad_x || bad_y) {
      double *f = (double *)gkyl_array_fetch(fin_h, gkyl_range_idx(&prng_ext, it.idx));
      for (int m = 0; m < pbasis.num_basis; ++m) {
        f[m] = qnan;
      }
    }
  }
  gkyl_range_iter_init(&it, &crng_ext);
  while (gkyl_range_iter_next(&it)) {
    bool bad_x = dual_zf_x && (it.idx[0] < crng.lower[0] || it.idx[0] > crng.upper[0]);
    bool bad_y = dual_zf_y && (it.idx[1] < crng.lower[1] || it.idx[1] > crng.upper[1]);
    if (bad_x || bad_y) {
      double *jp = (double *)gkyl_array_fetch(jpos_h, gkyl_range_idx(&crng_ext, it.idx));
      for (int k = 0; k < (int)jpos_h->ncomp; ++k) {
        jp[k] = qnan;
      }
    }
  }

  struct gkyl_array *fin_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *qmem_d = mkarr(true, 8 * cbasis.num_basis, crng_ext.volume);
  struct gkyl_array *jpos_d = mkarr(true, jpos_h->ncomp, crng_ext.volume);
  gkyl_array_copy(fin_d, fin_h);
  gkyl_array_copy(qmem_d, qmem_h);
  gkyl_array_copy(jpos_d, jpos_h);

  int zf[2 * GKYL_MAX_DIM] = {0};
  zf[0] = cfg->conf_zf[0];
  zf[1] = cfg->conf_zf[1];
  zf[5] = cfg->conf_zf[2];
  zf[6] = cfg->conf_zf[3];
  zf[2] = zf[3] = zf[4] = zf[7] = zf[8] = zf[9] = 1;

  struct gkyl_dg_vlasov_colless_2x3v_p2_inp inp = {
    .phase_grid = &pgrid,
    .conf_range = &crng,
    .vel_range = &vrng,
    .hamil_range = &vrng,
    .phase_range = &prng,
    .hamil = hamil_d,
    .qmem = qmem_d,
    .jacob_pos = jpos_d,
    .jacob_vel = vmap_d->jacob_vel,
    .jacob_vel_surf = vmap_d->jacob_vel_surf,
    .skip_cell_thresh = 0.0,
    .has_E = cfg->has_E,
    .has_B = cfg->has_B,
    .overwrite_rhs = true,
    .overwrite_cflrate = true,
  };
  memcpy(inp.zero_flux_flags, zf, sizeof(zf));

  struct gkyl_array *vf_d = mkarr(true, vdim * 48, prng_ext.volume);
  struct gkyl_array *rhs_m1_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *cfl_m1_d = mkarr(true, 1, prng_ext.volume);
  struct gkyl_array *rhs_m2_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *cfl_m2_d = mkarr(true, 1, prng_ext.volume);
  gkyl_array_clear(vf_d, 0.0);
  gkyl_array_clear(rhs_m1_d, 0.0);
  gkyl_array_clear(cfl_m1_d, 0.0);
  gkyl_array_clear(rhs_m2_d, 0.0);
  gkyl_array_clear(cfl_m2_d, 0.0);

  int m1i_nc = 3 * cbasis.num_basis;
  struct gkyl_mom_vlasov_inp minp_h = {
    .conf_basis = &cbasis,
    .phase_basis = &pbasis,
    .model_id = GKYL_MODEL_DEFAULT,
    .hamil_id = GKYL_HAMIL_VEL_SPARSE,
    .vel_range = &vrng,
    .vel_map = vmap_h,
    .hamil_range = &vrng,
    .hamil = hamil_h,
    .mom_type = GKYL_F_MOMENT_M1_FROM_H,
    .use_gpu = false,
  };
  struct gkyl_mom_type *mt_h = gkyl_mom_vlasov_inew(&minp_h);
  struct gkyl_mom_calc *mc_h = gkyl_mom_calc_new(&pgrid, mt_h, false);
  struct gkyl_array *m1i_cpu = mkarr(false, m1i_nc, crng_ext.volume);
  struct gkyl_array *m1i_m2_d = mkarr(true, m1i_nc, crng_ext.volume);
  struct gkyl_array *m1i_m2_h = mkarr(false, m1i_nc, crng_ext.volume);
  fill_const_array(m1i_cpu, 42.25 * cfg->amp);
  gkyl_array_copy(m1i_m2_d, m1i_cpu);
  gkyl_mom_calc_advance(mc_h, &prng, &crng, fin_h, m1i_cpu);

  gkyl_dg_vlasov_colless_2x3v_p2_vel_flux_surf_cu(&inp, fin_d, cfl_m1_d, vf_d);
  gkyl_dg_vlasov_colless_2x3v_p2_hyper_dg_cu(&inp, fin_d, vf_d, cfl_m1_d, rhs_m1_d);
  gkyl_dg_vlasov_colless_2x3v_p2_fused_advance_cu(&inp, fin_d, cfl_m2_d, rhs_m2_d, m1i_m2_d);

  struct gkyl_array *rhs_m1_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *cfl_m1_h = mkarr(false, 1, prng_ext.volume);
  struct gkyl_array *rhs_m2_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *cfl_m2_h = mkarr(false, 1, prng_ext.volume);
  gkyl_array_copy(rhs_m1_h, rhs_m1_d);
  gkyl_array_copy(cfl_m1_h, cfl_m1_d);
  gkyl_array_copy(rhs_m2_h, rhs_m2_d);
  gkyl_array_copy(cfl_m2_h, cfl_m2_d);
  gkyl_array_copy(m1i_m2_h, m1i_m2_d);

  const double tol = 1e-12;
  struct gkyl_unit_array_diff d_rhs = gkyl_unit_array_compare(rhs_m1_h, rhs_m2_h, &prng_ext, &prng);
  struct gkyl_unit_array_diff d_cfl = gkyl_unit_array_compare(cfl_m1_h, cfl_m2_h, &prng_ext, &prng);
  struct gkyl_unit_array_diff d_m1 = gkyl_unit_array_compare(m1i_cpu, m1i_m2_h, &crng_ext, &crng);
  TEST_CHECK(gkyl_unit_array_diff_ok(&d_rhs, tol));
  TEST_MSG(
    "%s dual-ZF M2 vs M1 rhs: rel_l2=%.3e max_abs=%.3e nonfin=%ld out=%ld", cfg->name, d_rhs.rel_l2,
    d_rhs.max_abs, d_rhs.nonfinite, d_rhs.changed_outside
  );
  TEST_CHECK(gkyl_unit_array_diff_ok(&d_cfl, tol));
  TEST_MSG(
    "%s dual-ZF M2 vs M1 cfl: rel_l2=%.3e max_abs=%.3e nonfin=%ld out=%ld", cfg->name, d_cfl.rel_l2,
    d_cfl.max_abs, d_cfl.nonfinite, d_cfl.changed_outside
  );
  TEST_CHECK(gkyl_unit_array_diff_ok(&d_m1, tol));
  TEST_MSG(
    "%s dual-ZF M2 m1i vs CPU: rel_l2=%.3e max_abs=%.3e nonfin=%ld out=%ld", cfg->name, d_m1.rel_l2,
    d_m1.max_abs, d_m1.nonfinite, d_m1.changed_outside
  );

  if (check_conservation) {
    double sum_m1 = 0.0, abs_m1 = 0.0, sum_m2 = 0.0, abs_m2 = 0.0;
    gkyl_range_iter_init(&it, &prng);
    while (gkyl_range_iter_next(&it)) {
      long lin = gkyl_range_idx(&prng_ext, it.idx);
      double r1 = ((const double *)gkyl_array_cfetch(rhs_m1_h, lin))[0];
      double r2 = ((const double *)gkyl_array_cfetch(rhs_m2_h, lin))[0];
      sum_m1 += r1;
      abs_m1 += fabs(r1);
      sum_m2 += r2;
      abs_m2 += fabs(r2);
    }
    TEST_CHECK(
      !colless2_is_ieee_nonfinite(sum_m1) && !colless2_is_ieee_nonfinite(abs_m1) && abs_m1 > 0.0 &&
      fabs(sum_m1) <= 1e-13 * abs_m1
    );
    TEST_MSG("%s M1 conservation: sum=%.3e abs=%.3e", cfg->name, sum_m1, abs_m1);
    TEST_CHECK(
      !colless2_is_ieee_nonfinite(sum_m2) && !colless2_is_ieee_nonfinite(abs_m2) && abs_m2 > 0.0 &&
      fabs(sum_m2) <= 1e-13 * abs_m2
    );
    TEST_MSG("%s M2 conservation: sum=%.3e abs=%.3e", cfg->name, sum_m2, abs_m2);
  }

  gkyl_mom_calc_release(mc_h);
  gkyl_mom_type_release(mt_h);
  gkyl_vlasov_position_map_release(pmap_h);
  gkyl_vlasov_velocity_map_release(vmap_h);
  gkyl_vlasov_velocity_map_release(vmap_d);
  gkyl_array_release(hamil_h);
  gkyl_array_release(gamma_h);
  gkyl_array_release(hamil_d);
  gkyl_array_release(fin_h);
  gkyl_array_release(qmem_h);
  gkyl_array_release(jpos_h);
  gkyl_array_release(fin_d);
  gkyl_array_release(qmem_d);
  gkyl_array_release(jpos_d);
  gkyl_array_release(vf_d);
  gkyl_array_release(rhs_m1_d);
  gkyl_array_release(cfl_m1_d);
  gkyl_array_release(rhs_m2_d);
  gkyl_array_release(cfl_m2_d);
  gkyl_array_release(rhs_m1_h);
  gkyl_array_release(cfl_m1_h);
  gkyl_array_release(rhs_m2_h);
  gkyl_array_release(cfl_m2_h);
  gkyl_array_release(m1i_cpu);
  gkyl_array_release(m1i_m2_d);
  gkyl_array_release(m1i_m2_h);
}

// Verify Nx == 1 or Ny == 1 configuration grids with a single-sided zero-flux wall
// ({non-ZF, ZF} or {ZF, non-ZF}). Stock hyper_dg.c:92 / hyper_dg_cu.cu:64 has a known
// edge=-1 bug when shape[dir] == 1 && !lo_zf && hi_zf (because lower[dir] == upper[dir]).
// Build a 2-cell stock CPU + GPU oracle along dir with identical dx and extract slice
// target_ic = hi_zf ? 2 : 1, while poisoning the 1-cell zero-flux ghost in BOTH fin and
// jacob_pos with IEEE qNaN to prove zero reads of the zero-flux ghost.
static void
run_unit_conf_single_zf_2cell_oracle(const struct colless2_case_cfg *cfg, int dir, bool hi_zf)
{
  const int cdim = 2, vdim = 3, pdim = 5;
  struct gkyl_basis cbasis, vbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 2);
  gkyl_cart_modal_serendip(&vbasis, vdim, 2);
  gkyl_cart_modal_serendip(&pbasis, pdim, 2);

  int cells2[5];
  memcpy(cells2, cfg->cells, sizeof(cells2));
  cells2[dir] = 2;

  double plo2[5] = {0.0, -0.5, -2.4, -2.1, -1.9};
  double phi2[5] = {2.0, 1.5, 2.2, 2.5, 2.3};
  double plo1[5], phi1[5];
  memcpy(plo1, plo2, sizeof(plo1));
  memcpy(phi1, phi2, sizeof(phi1));
  const double mid_d = 0.5 * (plo2[dir] + phi2[dir]);
  if (hi_zf) {
    plo1[dir] = mid_d;
  } else {
    phi1[dir] = mid_d;
  }

  const int target_ic = hi_zf ? 2 : 1;
  const int zf_ghost_ic = hi_zf ? 2 : 0;
  int pghost[5] = {1, 1, 0, 0, 0};
  int cghost[2] = {1, 1};
  int vghost[3] = {0, 0, 0};

  struct gkyl_rect_grid cgrid2, vgrid, pgrid2, cgrid1, pgrid1;
  struct gkyl_range crng2, crng2_ext, vrng, vrng_ext, prng2, prng2_ext;
  struct gkyl_range crng1, crng1_ext, prng1, prng1_ext;
  gkyl_rect_grid_init(&cgrid2, cdim, plo2, phi2, cells2);
  gkyl_create_grid_ranges(&cgrid2, cghost, &crng2_ext, &crng2);
  gkyl_rect_grid_init(&vgrid, vdim, plo2 + 2, phi2 + 2, cells2 + 2);
  gkyl_create_grid_ranges(&vgrid, vghost, &vrng_ext, &vrng);
  gkyl_rect_grid_init(&pgrid2, pdim, plo2, phi2, cells2);
  gkyl_create_grid_ranges(&pgrid2, pghost, &prng2_ext, &prng2);

  gkyl_rect_grid_init(&cgrid1, cdim, plo1, phi1, cfg->cells);
  gkyl_create_grid_ranges(&cgrid1, cghost, &crng1_ext, &crng1);
  gkyl_rect_grid_init(&pgrid1, pdim, plo1, phi1, cfg->cells);
  gkyl_create_grid_ranges(&pgrid1, pghost, &prng1_ext, &prng1);

  struct gkyl_vlasov_position_map_inp pmap_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_velocity_map_inp vmap_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_position_map *pmap2_h =
    gkyl_vlasov_position_map_new(&cgrid2, &crng2, &crng2_ext, &cbasis, pmap_inp, false);
  struct gkyl_vlasov_position_map *pmap2_d =
    gkyl_vlasov_position_map_new(&cgrid2, &crng2, &crng2_ext, &cbasis, pmap_inp, true);
  struct gkyl_vlasov_position_map *pmap1_h =
    gkyl_vlasov_position_map_new(&cgrid1, &crng1, &crng1_ext, &cbasis, pmap_inp, false);
  struct gkyl_vlasov_velocity_map *vmap_h =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_inp, false, false);
  struct gkyl_vlasov_velocity_map *vmap_d =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_inp, false, true);

  struct gkyl_array *hamil_h = mkarr(false, vbasis.num_basis, vrng.volume);
  struct gkyl_array *gamma_h = mkarr(false, vbasis.num_basis, vrng.volume);
  gkyl_dg_vlasov_calc_hamil(
    &vgrid, &vbasis, &vrng, GKYL_MODEL_DEFAULT, vmap_h, hamil_h, gamma_h, false
  );
  struct gkyl_array *hamil_d = mkarr(true, vbasis.num_basis, vrng.volume);
  gkyl_array_copy(hamil_d, hamil_h);

  struct gkyl_array *ptens2_h = mkarr(false, cbasis.num_basis * 18, crng2_ext.volume);
  struct gkyl_array *ptens2_d = mkarr(true, cbasis.num_basis * 18, crng2_ext.volume);
  gkyl_array_clear(ptens2_h, 0.0);
  gkyl_array_copy(ptens2_d, ptens2_h);

  struct gkyl_array *fin2_h = mkarr(false, pbasis.num_basis, prng2_ext.volume);
  struct gkyl_array *qmem2_h = mkarr(false, 8 * cbasis.num_basis, crng2_ext.volume);
  fill_random_array(fin2_h, cfg->seed, cfg->amp);
  fill_random_array(qmem2_h, cfg->seed ^ 0x55aa33ccULL, cfg->amp);
  struct gkyl_array *fin2_d = mkarr(true, pbasis.num_basis, prng2_ext.volume);
  struct gkyl_array *qmem2_d = mkarr(true, 8 * cbasis.num_basis, crng2_ext.volume);
  gkyl_array_copy(fin2_d, fin2_h);
  gkyl_array_copy(qmem2_d, qmem2_h);

  int zf[2 * GKYL_MAX_DIM] = {0};
  zf[dir] = hi_zf ? 0 : 1;
  zf[dir + 5] = hi_zf ? 1 : 0;
  zf[2] = zf[3] = zf[4] = zf[7] = zf[8] = zf[9] = 1;

  struct gkyl_dg_vlasov_vel_flux_surf_inp vf_inp_h = {
    .phase_grid = &pgrid2,
    .conf_basis = &cbasis,
    .phase_basis = &pbasis,
    .vel_map = vmap_h,
    .pos_map = pmap2_h,
    .hamil_range = &vrng,
    .skip_cell_thresh = 0.0,
    .model_id = GKYL_MODEL_DEFAULT,
    .hamil_id = GKYL_HAMIL_VEL_SPARSE,
    .has_E = cfg->has_E,
    .has_phi = false,
    .has_B = cfg->has_B,
    .has_rad = false,
    .use_lo = false,
    .use_gpu = false,
  };
  struct gkyl_dg_vlasov_vel_flux_surf_inp vf_inp_d = vf_inp_h;
  vf_inp_d.vel_map = vmap_d;
  vf_inp_d.pos_map = pmap2_d;
  vf_inp_d.use_gpu = true;

  struct gkyl_dg_vlasov_vel_flux_surf *vf_up_h = gkyl_dg_vlasov_vel_flux_surf_inew(&vf_inp_h);
  struct gkyl_dg_vlasov_vel_flux_surf *vf_up_d = gkyl_dg_vlasov_vel_flux_surf_inew(&vf_inp_d);
  const int nsurf = 48;

  struct gkyl_array *rhs2_init_h = mkarr(false, pbasis.num_basis, prng2_ext.volume);
  struct gkyl_array *cfl2_init_h = mkarr(false, 1, prng2_ext.volume);
  struct gkyl_array *vf2_init_h = mkarr(false, vdim * nsurf, prng2_ext.volume);
  if (cfg->init_nonzero_rhs) {
    fill_random_array(rhs2_init_h, cfg->seed ^ 0x11223344ULL, cfg->amp);
    fill_random_array(cfl2_init_h, cfg->seed ^ 0x778899aaULL, 0.5);
  } else {
    gkyl_array_clear(rhs2_init_h, 0.0);
    gkyl_array_clear(cfl2_init_h, 0.0);
  }
  fill_const_array(vf2_init_h, 0.123456789 * cfg->amp);

  struct gkyl_array *vf2_cpu = mkarr(false, vdim * nsurf, prng2_ext.volume);
  struct gkyl_array *cfl2_cpu = mkarr(false, 1, prng2_ext.volume);
  struct gkyl_array *rhs2_cpu = mkarr(false, pbasis.num_basis, prng2_ext.volume);
  gkyl_array_copy(vf2_cpu, vf2_init_h);
  if (cfg->overwrite_cflrate) {
    gkyl_array_clear(cfl2_cpu, 0.0);
  } else {
    gkyl_array_copy(cfl2_cpu, cfl2_init_h);
  }
  if (cfg->overwrite_rhs) {
    gkyl_array_clear(rhs2_cpu, 0.0);
  } else {
    gkyl_array_copy(rhs2_cpu, rhs2_init_h);
  }

  struct gkyl_array *vf2_sgpu_d = mkarr(true, vdim * nsurf, prng2_ext.volume);
  struct gkyl_array *cfl2_sgpu_d = mkarr(true, 1, prng2_ext.volume);
  struct gkyl_array *rhs2_sgpu_d = mkarr(true, pbasis.num_basis, prng2_ext.volume);
  gkyl_array_copy(vf2_sgpu_d, vf2_init_h);
  gkyl_array_copy(cfl2_sgpu_d, cfl2_cpu);
  gkyl_array_copy(rhs2_sgpu_d, rhs2_cpu);

  struct gkyl_dg_vlasov_inp eqn_inp_h = {
    .conf_basis = &cbasis,
    .phase_basis = &pbasis,
    .conf_range = &crng2,
    .hamil_range = &vrng,
    .phase_range = &prng2,
    .vel_map = vmap_h,
    .pos_map = pmap2_h,
    .skip_cell_thresh = 0.0,
    .model_id = GKYL_MODEL_DEFAULT,
    .hamil_id = GKYL_HAMIL_VEL_SPARSE,
    .has_E = cfg->has_E,
    .has_phi = false,
    .has_B = cfg->has_B,
    .has_rad = false,
    .poisson_tensor_conf = ptens2_h,
    .hamil = hamil_h,
    .qmem = qmem2_h,
    .pot_tot = NULL,
    .conf_flux_surf = NULL,
    .vel_flux_surf = vf2_cpu,
    .f_no_J = NULL,
    .rad = NULL,
    .use_lo = false,
    .use_gpu = false,
  };
  struct gkyl_dg_vlasov_inp eqn_inp_d = eqn_inp_h;
  eqn_inp_d.vel_map = vmap_d;
  eqn_inp_d.pos_map = pmap2_d;
  eqn_inp_d.poisson_tensor_conf = ptens2_d;
  eqn_inp_d.hamil = hamil_d;
  eqn_inp_d.qmem = qmem2_d;
  eqn_inp_d.vel_flux_surf = vf2_sgpu_d;
  eqn_inp_d.use_gpu = true;

  struct gkyl_dg_eqn *eqn2_h = gkyl_dg_vlasov_inew(&eqn_inp_h);
  struct gkyl_dg_eqn *eqn2_d = gkyl_dg_vlasov_inew(&eqn_inp_d);
  int up_dirs[GKYL_MAX_DIM] = {0, 1, 2, 3, 4};
  struct gkyl_hyper_dg *hdg2_h =
    gkyl_hyper_dg_new(&pgrid2, &pbasis, eqn2_h, 5, up_dirs, zf, 1, false);
  struct gkyl_hyper_dg *hdg2_d =
    gkyl_hyper_dg_new(&pgrid2, &pbasis, eqn2_d, 5, up_dirs, zf, 1, true);

  gkyl_dg_vlasov_vel_flux_surf_advance(
    vf_up_h, &crng2, &prng2, ptens2_h, hamil_h, qmem2_h, NULL, NULL, fin2_h, cfl2_cpu, vf2_cpu
  );
  gkyl_hyper_dg_advance(hdg2_h, &prng2, fin2_h, cfl2_cpu, rhs2_cpu);

  gkyl_dg_vlasov_vel_flux_surf_advance(
    vf_up_d, &crng2, &prng2, ptens2_d, hamil_d, qmem2_d, NULL, NULL, fin2_d, cfl2_sgpu_d, vf2_sgpu_d
  );
  gkyl_hyper_dg_advance(hdg2_d, &prng2, fin2_d, cfl2_sgpu_d, rhs2_sgpu_d);

  struct gkyl_array *vf2_sgpu_h = mkarr(false, vdim * nsurf, prng2_ext.volume);
  struct gkyl_array *cfl2_sgpu_h = mkarr(false, 1, prng2_ext.volume);
  struct gkyl_array *rhs2_sgpu_h = mkarr(false, pbasis.num_basis, prng2_ext.volume);
  gkyl_array_copy(vf2_sgpu_h, vf2_sgpu_d);
  gkyl_array_copy(cfl2_sgpu_h, cfl2_sgpu_d);
  gkyl_array_copy(rhs2_sgpu_h, rhs2_sgpu_d);

  // Build 1-cell slice copying active cell + open neighbor from Grid 2, and poison
  // the zero-flux ghost cell in BOTH fin1 and jpos1 with IEEE qNaN.
  const double qnan = colless2_ieee_qnan();
  struct gkyl_array *fin1_h = mkarr(false, pbasis.num_basis, prng1_ext.volume);
  struct gkyl_array *qmem1_h = mkarr(false, 8 * cbasis.num_basis, crng1_ext.volume);
  struct gkyl_array *jpos1_h = mkarr(false, pmap1_h->jacob_pos->ncomp, crng1_ext.volume);
  gkyl_array_clear(qmem1_h, 0.0);
  gkyl_array_copy(jpos1_h, pmap1_h->jacob_pos);

  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, &prng1_ext);
  while (gkyl_range_iter_next(&it)) {
    double *dst = (double *)gkyl_array_fetch(fin1_h, gkyl_range_idx(&prng1_ext, it.idx));
    if (it.idx[dir] == zf_ghost_ic) {
      for (int m = 0; m < pbasis.num_basis; ++m) {
        dst[m] = qnan;
      }
    } else {
      int src_idx[5];
      memcpy(src_idx, it.idx, sizeof(src_idx));
      src_idx[dir] = target_ic + (it.idx[dir] - 1);
      memcpy(
        dst, gkyl_array_cfetch(fin2_h, gkyl_range_idx(&prng2_ext, src_idx)),
        (size_t)pbasis.num_basis * sizeof(double)
      );
    }
  }
  gkyl_range_iter_init(&it, &crng1_ext);
  while (gkyl_range_iter_next(&it)) {
    if (it.idx[dir] == 1) {
      int src_c[2] = {it.idx[0], it.idx[1]};
      src_c[dir] = target_ic;
      memcpy(
        gkyl_array_fetch(qmem1_h, gkyl_range_idx(&crng1_ext, it.idx)),
        gkyl_array_cfetch(qmem2_h, gkyl_range_idx(&crng2_ext, src_c)),
        (size_t)qmem1_h->ncomp * sizeof(double)
      );
    }
    if (it.idx[dir] == zf_ghost_ic) {
      double *jp = (double *)gkyl_array_fetch(jpos1_h, gkyl_range_idx(&crng1_ext, it.idx));
      for (int k = 0; k < (int)jpos1_h->ncomp; ++k) {
        jp[k] = qnan;
      }
    }
  }

  struct gkyl_array *fin1_d = mkarr(true, pbasis.num_basis, prng1_ext.volume);
  struct gkyl_array *qmem1_d = mkarr(true, 8 * cbasis.num_basis, crng1_ext.volume);
  struct gkyl_array *jpos1_d = mkarr(true, jpos1_h->ncomp, crng1_ext.volume);
  gkyl_array_copy(fin1_d, fin1_h);
  gkyl_array_copy(qmem1_d, qmem1_h);
  gkyl_array_copy(jpos1_d, jpos1_h);

  // Seed 1-cell fast buffers and reference slices with identical outside-range sentinels.
  struct gkyl_array *vf1_init_h = mkarr(false, vdim * nsurf, prng1_ext.volume);
  struct gkyl_array *rhs1_init_h = mkarr(false, pbasis.num_basis, prng1_ext.volume);
  struct gkyl_array *cfl1_init_h = mkarr(false, 1, prng1_ext.volume);
  fill_const_array(vf1_init_h, 0.123456789 * cfg->amp);
  fill_const_array(rhs1_init_h, 7.75 * cfg->amp);
  fill_const_array(cfl1_init_h, 3.5 * cfg->amp);

  struct gkyl_array *vf1_ref_cpu = mkarr(false, vdim * nsurf, prng1_ext.volume);
  struct gkyl_array *vf1_ref_gpu = mkarr(false, vdim * nsurf, prng1_ext.volume);
  struct gkyl_array *rhs1_ref_cpu = mkarr(false, pbasis.num_basis, prng1_ext.volume);
  struct gkyl_array *rhs1_ref_gpu = mkarr(false, pbasis.num_basis, prng1_ext.volume);
  struct gkyl_array *cfl1_ref_cpu = mkarr(false, 1, prng1_ext.volume);
  struct gkyl_array *cfl1_ref_gpu = mkarr(false, 1, prng1_ext.volume);
  gkyl_array_copy(vf1_ref_cpu, vf1_init_h);
  gkyl_array_copy(vf1_ref_gpu, vf1_init_h);
  gkyl_array_copy(rhs1_ref_cpu, rhs1_init_h);
  gkyl_array_copy(rhs1_ref_gpu, rhs1_init_h);
  gkyl_array_copy(cfl1_ref_cpu, cfl1_init_h);
  gkyl_array_copy(cfl1_ref_gpu, cfl1_init_h);

  gkyl_range_iter_init(&it, &prng1);
  while (gkyl_range_iter_next(&it)) {
    int src_idx[5];
    memcpy(src_idx, it.idx, sizeof(src_idx));
    src_idx[dir] = target_ic;
    long dst_lin = gkyl_range_idx(&prng1_ext, it.idx);
    long src_lin = gkyl_range_idx(&prng2_ext, src_idx);

    if (!cfg->overwrite_rhs) {
      memcpy(
        gkyl_array_fetch(rhs1_init_h, dst_lin), gkyl_array_cfetch(rhs2_init_h, src_lin),
        (size_t)pbasis.num_basis * sizeof(double)
      );
    }
    if (!cfg->overwrite_cflrate) {
      memcpy(
        gkyl_array_fetch(cfl1_init_h, dst_lin), gkyl_array_cfetch(cfl2_init_h, src_lin),
        sizeof(double)
      );
    }
    memcpy(
      gkyl_array_fetch(vf1_ref_cpu, dst_lin), gkyl_array_cfetch(vf2_cpu, src_lin),
      (size_t)(vdim * nsurf) * sizeof(double)
    );
    memcpy(
      gkyl_array_fetch(vf1_ref_gpu, dst_lin), gkyl_array_cfetch(vf2_sgpu_h, src_lin),
      (size_t)(vdim * nsurf) * sizeof(double)
    );
    memcpy(
      gkyl_array_fetch(rhs1_ref_cpu, dst_lin), gkyl_array_cfetch(rhs2_cpu, src_lin),
      (size_t)pbasis.num_basis * sizeof(double)
    );
    memcpy(
      gkyl_array_fetch(rhs1_ref_gpu, dst_lin), gkyl_array_cfetch(rhs2_sgpu_h, src_lin),
      (size_t)pbasis.num_basis * sizeof(double)
    );
    memcpy(
      gkyl_array_fetch(cfl1_ref_cpu, dst_lin), gkyl_array_cfetch(cfl2_cpu, src_lin), sizeof(double)
    );
    memcpy(
      gkyl_array_fetch(cfl1_ref_gpu, dst_lin), gkyl_array_cfetch(cfl2_sgpu_h, src_lin),
      sizeof(double)
    );
  }

  struct gkyl_dg_vlasov_colless_2x3v_p2_inp inp = {
    .phase_grid = &pgrid1,
    .conf_range = &crng1,
    .vel_range = &vrng,
    .hamil_range = &vrng,
    .phase_range = &prng1,
    .hamil = hamil_d,
    .qmem = qmem1_d,
    .jacob_pos = jpos1_d,
    .jacob_vel = vmap_d->jacob_vel,
    .jacob_vel_surf = vmap_d->jacob_vel_surf,
    .skip_cell_thresh = 0.0,
    .has_E = cfg->has_E,
    .has_B = cfg->has_B,
    .overwrite_rhs = cfg->overwrite_rhs,
    .overwrite_cflrate = cfg->overwrite_cflrate,
  };
  memcpy(inp.zero_flux_flags, zf, sizeof(zf));

  struct gkyl_array *vf_m1_d = mkarr(true, vdim * nsurf, prng1_ext.volume);
  struct gkyl_array *rhs_m1_d = mkarr(true, pbasis.num_basis, prng1_ext.volume);
  struct gkyl_array *cfl_m1_d = mkarr(true, 1, prng1_ext.volume);
  struct gkyl_array *rhs_m2_d = mkarr(true, pbasis.num_basis, prng1_ext.volume);
  struct gkyl_array *cfl_m2_d = mkarr(true, 1, prng1_ext.volume);
  gkyl_array_copy(vf_m1_d, vf1_init_h);
  gkyl_array_copy(rhs_m1_d, rhs1_init_h);
  gkyl_array_copy(cfl_m1_d, cfl1_init_h);
  gkyl_array_copy(rhs_m2_d, rhs1_init_h);
  gkyl_array_copy(cfl_m2_d, cfl1_init_h);

  struct gkyl_array *m1i_cpu = NULL, *m1i_m2_d = NULL, *m1i_m2_h = NULL;
  if (cfg->test_m1i) {
    int m1i_nc = 3 * cbasis.num_basis;
    struct gkyl_mom_vlasov_inp minp_h = {
      .conf_basis = &cbasis,
      .phase_basis = &pbasis,
      .model_id = GKYL_MODEL_DEFAULT,
      .hamil_id = GKYL_HAMIL_VEL_SPARSE,
      .vel_range = &vrng,
      .vel_map = vmap_h,
      .hamil_range = &vrng,
      .hamil = hamil_h,
      .mom_type = GKYL_F_MOMENT_M1_FROM_H,
      .use_gpu = false,
    };
    struct gkyl_mom_type *mt_h = gkyl_mom_vlasov_inew(&minp_h);
    struct gkyl_mom_calc *mc_h = gkyl_mom_calc_new(&pgrid1, mt_h, false);
    m1i_cpu = mkarr(false, m1i_nc, crng1_ext.volume);
    m1i_m2_d = mkarr(true, m1i_nc, crng1_ext.volume);
    m1i_m2_h = mkarr(false, m1i_nc, crng1_ext.volume);
    fill_const_array(m1i_cpu, 42.25 * cfg->amp);
    gkyl_array_copy(m1i_m2_d, m1i_cpu);
    gkyl_mom_calc_advance(mc_h, &prng1, &crng1, fin1_h, m1i_cpu);
    gkyl_mom_calc_release(mc_h);
    gkyl_mom_type_release(mt_h);
  }

  gkyl_dg_vlasov_colless_2x3v_p2_vel_flux_surf_cu(&inp, fin1_d, cfl_m1_d, vf_m1_d);
  gkyl_dg_vlasov_colless_2x3v_p2_hyper_dg_cu(&inp, fin1_d, vf_m1_d, cfl_m1_d, rhs_m1_d);
  gkyl_dg_vlasov_colless_2x3v_p2_fused_advance_cu(&inp, fin1_d, cfl_m2_d, rhs_m2_d, m1i_m2_d);

  struct gkyl_array *vf_m1_h = mkarr(false, vdim * nsurf, prng1_ext.volume);
  struct gkyl_array *rhs_m1_h = mkarr(false, pbasis.num_basis, prng1_ext.volume);
  struct gkyl_array *cfl_m1_h = mkarr(false, 1, prng1_ext.volume);
  struct gkyl_array *rhs_m2_h = mkarr(false, pbasis.num_basis, prng1_ext.volume);
  struct gkyl_array *cfl_m2_h = mkarr(false, 1, prng1_ext.volume);
  gkyl_array_copy(vf_m1_h, vf_m1_d);
  gkyl_array_copy(rhs_m1_h, rhs_m1_d);
  gkyl_array_copy(cfl_m1_h, cfl_m1_d);
  gkyl_array_copy(rhs_m2_h, rhs_m2_d);
  gkyl_array_copy(cfl_m2_h, cfl_m2_d);

  const double tol = 1e-12;
  struct gkyl_unit_array_diff d_m1_vf_cpu =
    gkyl_unit_array_compare(vf1_ref_cpu, vf_m1_h, &prng1_ext, &prng1);
  struct gkyl_unit_array_diff d_m1_vf_gpu =
    gkyl_unit_array_compare(vf1_ref_gpu, vf_m1_h, &prng1_ext, &prng1);
  struct gkyl_unit_array_diff d_m1_rhs_cpu =
    gkyl_unit_array_compare(rhs1_ref_cpu, rhs_m1_h, &prng1_ext, &prng1);
  struct gkyl_unit_array_diff d_m1_rhs_gpu =
    gkyl_unit_array_compare(rhs1_ref_gpu, rhs_m1_h, &prng1_ext, &prng1);
  struct gkyl_unit_array_diff d_m1_cfl_cpu =
    gkyl_unit_array_compare(cfl1_ref_cpu, cfl_m1_h, &prng1_ext, &prng1);
  struct gkyl_unit_array_diff d_m1_cfl_gpu =
    gkyl_unit_array_compare(cfl1_ref_gpu, cfl_m1_h, &prng1_ext, &prng1);

  struct gkyl_unit_array_diff d_m2_rhs_cpu =
    gkyl_unit_array_compare(rhs1_ref_cpu, rhs_m2_h, &prng1_ext, &prng1);
  struct gkyl_unit_array_diff d_m2_rhs_gpu =
    gkyl_unit_array_compare(rhs1_ref_gpu, rhs_m2_h, &prng1_ext, &prng1);
  struct gkyl_unit_array_diff d_m2_cfl_cpu =
    gkyl_unit_array_compare(cfl1_ref_cpu, cfl_m2_h, &prng1_ext, &prng1);
  struct gkyl_unit_array_diff d_m2_cfl_gpu =
    gkyl_unit_array_compare(cfl1_ref_gpu, cfl_m2_h, &prng1_ext, &prng1);

  TEST_CHECK(gkyl_unit_array_diff_ok(&d_m1_vf_cpu, tol));
  TEST_MSG(
    "%s M1 vf vs 2-cell CPU: rel_l2=%.3e nonfin=%ld out=%ld", cfg->name, d_m1_vf_cpu.rel_l2,
    d_m1_vf_cpu.nonfinite, d_m1_vf_cpu.changed_outside
  );
  TEST_CHECK(gkyl_unit_array_diff_ok(&d_m1_vf_gpu, tol));
  TEST_MSG(
    "%s M1 vf vs 2-cell GPU: rel_l2=%.3e nonfin=%ld out=%ld", cfg->name, d_m1_vf_gpu.rel_l2,
    d_m1_vf_gpu.nonfinite, d_m1_vf_gpu.changed_outside
  );
  TEST_CHECK(gkyl_unit_array_diff_ok(&d_m1_rhs_cpu, tol));
  TEST_MSG(
    "%s M1 rhs vs 2-cell CPU: rel_l2=%.3e nonfin=%ld out=%ld", cfg->name, d_m1_rhs_cpu.rel_l2,
    d_m1_rhs_cpu.nonfinite, d_m1_rhs_cpu.changed_outside
  );
  TEST_CHECK(gkyl_unit_array_diff_ok(&d_m1_rhs_gpu, tol));
  TEST_MSG(
    "%s M1 rhs vs 2-cell GPU: rel_l2=%.3e nonfin=%ld out=%ld", cfg->name, d_m1_rhs_gpu.rel_l2,
    d_m1_rhs_gpu.nonfinite, d_m1_rhs_gpu.changed_outside
  );
  TEST_CHECK(gkyl_unit_array_diff_ok(&d_m1_cfl_cpu, tol));
  TEST_MSG(
    "%s M1 cfl vs 2-cell CPU: rel_l2=%.3e nonfin=%ld out=%ld", cfg->name, d_m1_cfl_cpu.rel_l2,
    d_m1_cfl_cpu.nonfinite, d_m1_cfl_cpu.changed_outside
  );
  TEST_CHECK(gkyl_unit_array_diff_ok(&d_m1_cfl_gpu, tol));
  TEST_MSG(
    "%s M1 cfl vs 2-cell GPU: rel_l2=%.3e nonfin=%ld out=%ld", cfg->name, d_m1_cfl_gpu.rel_l2,
    d_m1_cfl_gpu.nonfinite, d_m1_cfl_gpu.changed_outside
  );
  TEST_CHECK(gkyl_unit_array_diff_ok(&d_m2_rhs_cpu, tol));
  TEST_MSG(
    "%s M2 rhs vs 2-cell CPU: rel_l2=%.3e nonfin=%ld out=%ld", cfg->name, d_m2_rhs_cpu.rel_l2,
    d_m2_rhs_cpu.nonfinite, d_m2_rhs_cpu.changed_outside
  );
  TEST_CHECK(gkyl_unit_array_diff_ok(&d_m2_rhs_gpu, tol));
  TEST_MSG(
    "%s M2 rhs vs 2-cell GPU: rel_l2=%.3e nonfin=%ld out=%ld", cfg->name, d_m2_rhs_gpu.rel_l2,
    d_m2_rhs_gpu.nonfinite, d_m2_rhs_gpu.changed_outside
  );
  TEST_CHECK(gkyl_unit_array_diff_ok(&d_m2_cfl_cpu, tol));
  TEST_MSG(
    "%s M2 cfl vs 2-cell CPU: rel_l2=%.3e nonfin=%ld out=%ld", cfg->name, d_m2_cfl_cpu.rel_l2,
    d_m2_cfl_cpu.nonfinite, d_m2_cfl_cpu.changed_outside
  );
  TEST_CHECK(gkyl_unit_array_diff_ok(&d_m2_cfl_gpu, tol));
  TEST_MSG(
    "%s M2 cfl vs 2-cell GPU: rel_l2=%.3e nonfin=%ld out=%ld", cfg->name, d_m2_cfl_gpu.rel_l2,
    d_m2_cfl_gpu.nonfinite, d_m2_cfl_gpu.changed_outside
  );

  if (cfg->test_m1i) {
    gkyl_array_copy(m1i_m2_h, m1i_m2_d);
    struct gkyl_unit_array_diff d_m1 =
      gkyl_unit_array_compare(m1i_cpu, m1i_m2_h, &crng1_ext, &crng1);
    TEST_CHECK(gkyl_unit_array_diff_ok(&d_m1, tol));
    TEST_MSG(
      "%s M2 m1i vs CPU: rel_l2=%.3e nonfin=%ld out=%ld", cfg->name, d_m1.rel_l2, d_m1.nonfinite,
      d_m1.changed_outside
    );
    gkyl_array_release(m1i_cpu);
    gkyl_array_release(m1i_m2_d);
    gkyl_array_release(m1i_m2_h);
  }

  gkyl_hyper_dg_release(hdg2_h);
  gkyl_hyper_dg_release(hdg2_d);
  gkyl_dg_eqn_release(eqn2_h);
  gkyl_dg_eqn_release(eqn2_d);
  gkyl_dg_vlasov_vel_flux_surf_release(vf_up_h);
  gkyl_dg_vlasov_vel_flux_surf_release(vf_up_d);
  gkyl_vlasov_position_map_release(pmap2_h);
  gkyl_vlasov_position_map_release(pmap2_d);
  gkyl_vlasov_position_map_release(pmap1_h);
  gkyl_vlasov_velocity_map_release(vmap_h);
  gkyl_vlasov_velocity_map_release(vmap_d);

  gkyl_array_release(hamil_h);
  gkyl_array_release(gamma_h);
  gkyl_array_release(hamil_d);
  gkyl_array_release(ptens2_h);
  gkyl_array_release(ptens2_d);
  gkyl_array_release(fin2_h);
  gkyl_array_release(qmem2_h);
  gkyl_array_release(fin2_d);
  gkyl_array_release(qmem2_d);
  gkyl_array_release(rhs2_init_h);
  gkyl_array_release(cfl2_init_h);
  gkyl_array_release(vf2_init_h);
  gkyl_array_release(vf2_cpu);
  gkyl_array_release(cfl2_cpu);
  gkyl_array_release(rhs2_cpu);
  gkyl_array_release(vf2_sgpu_d);
  gkyl_array_release(cfl2_sgpu_d);
  gkyl_array_release(rhs2_sgpu_d);
  gkyl_array_release(vf2_sgpu_h);
  gkyl_array_release(cfl2_sgpu_h);
  gkyl_array_release(rhs2_sgpu_h);
  gkyl_array_release(fin1_h);
  gkyl_array_release(qmem1_h);
  gkyl_array_release(jpos1_h);
  gkyl_array_release(fin1_d);
  gkyl_array_release(qmem1_d);
  gkyl_array_release(jpos1_d);
  gkyl_array_release(vf1_init_h);
  gkyl_array_release(rhs1_init_h);
  gkyl_array_release(cfl1_init_h);
  gkyl_array_release(vf1_ref_cpu);
  gkyl_array_release(vf1_ref_gpu);
  gkyl_array_release(rhs1_ref_cpu);
  gkyl_array_release(rhs1_ref_gpu);
  gkyl_array_release(cfl1_ref_cpu);
  gkyl_array_release(cfl1_ref_gpu);
  gkyl_array_release(vf_m1_d);
  gkyl_array_release(rhs_m1_d);
  gkyl_array_release(cfl_m1_d);
  gkyl_array_release(rhs_m2_d);
  gkyl_array_release(cfl_m2_d);
  gkyl_array_release(vf_m1_h);
  gkyl_array_release(rhs_m1_h);
  gkyl_array_release(cfl_m1_h);
  gkyl_array_release(rhs_m2_h);
  gkyl_array_release(cfl_m2_h);
}

// Verify that a qNaN in a higher B mode (Bz[7] = qNaN with Bx=By=0, Bz[0..6]=0) is NOT
// masked by the B == 0 fast path and propagates NaN into BOTH M1 and M2 rhs under both
// --use_fast_math/-ffast-math and USE_STRICT_FP=1.
static void
run_nan_b_higher_mode_case(void)
{
  const int cdim = 2, vdim = 3, pdim = 5;
  struct gkyl_basis cbasis, vbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 2);
  gkyl_cart_modal_serendip(&vbasis, vdim, 2);
  gkyl_cart_modal_serendip(&pbasis, pdim, 2);

  int cells[5] = {2, 2, 2, 2, 2};
  double plo[5] = {0.0, -0.5, -2.4, -2.1, -1.9};
  double phi[5] = {2.0, 1.5, 2.2, 2.5, 2.3};
  int pghost[5] = {1, 1, 0, 0, 0};
  int cghost[2] = {1, 1};
  int vghost[3] = {0, 0, 0};

  struct gkyl_rect_grid cgrid, vgrid, pgrid;
  struct gkyl_range crng, crng_ext, vrng, vrng_ext, prng, prng_ext;
  gkyl_rect_grid_init(&cgrid, cdim, plo, phi, cells);
  gkyl_create_grid_ranges(&cgrid, cghost, &crng_ext, &crng);
  gkyl_rect_grid_init(&vgrid, vdim, plo + 2, phi + 2, cells + 2);
  gkyl_create_grid_ranges(&vgrid, vghost, &vrng_ext, &vrng);
  gkyl_rect_grid_init(&pgrid, pdim, plo, phi, cells);
  gkyl_create_grid_ranges(&pgrid, pghost, &prng_ext, &prng);

  struct gkyl_vlasov_position_map_inp pmap_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_velocity_map_inp vmap_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_position_map *pmap_d =
    gkyl_vlasov_position_map_new(&cgrid, &crng, &crng_ext, &cbasis, pmap_inp, true);
  struct gkyl_vlasov_velocity_map *vmap_h =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_inp, false, false);
  struct gkyl_vlasov_velocity_map *vmap_d =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_inp, false, true);

  struct gkyl_array *hamil_h = mkarr(false, vbasis.num_basis, vrng.volume);
  struct gkyl_array *gamma_h = mkarr(false, vbasis.num_basis, vrng.volume);
  gkyl_dg_vlasov_calc_hamil(
    &vgrid, &vbasis, &vrng, GKYL_MODEL_DEFAULT, vmap_h, hamil_h, gamma_h, false
  );
  struct gkyl_array *hamil_d = mkarr(true, vbasis.num_basis, vrng.volume);
  gkyl_array_copy(hamil_d, hamil_h);

  const double qnan = colless2_ieee_qnan();
  struct gkyl_array *qmem_h = mkarr(false, 8 * cbasis.num_basis, crng_ext.volume);
  gkyl_array_clear(qmem_h, 0.0);
  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, &crng);
  while (gkyl_range_iter_next(&it)) {
    double *qm = (double *)gkyl_array_fetch(qmem_h, gkyl_range_idx(&crng_ext, it.idx));
    qm[0] = 0.5;
    qm[47] = qnan; // Bz mode 7 = qNaN while all other B modes (24..46) are 0.0.
  }
  struct gkyl_array *qmem_d = mkarr(true, 8 * cbasis.num_basis, crng_ext.volume);
  gkyl_array_copy(qmem_d, qmem_h);

  struct gkyl_array *fin_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
  fill_random_array(fin_h, 7201ULL, 1.0);
  struct gkyl_array *fin_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  gkyl_array_copy(fin_d, fin_h);

  int zf[2 * GKYL_MAX_DIM] = {0};
  zf[2] = zf[3] = zf[4] = zf[7] = zf[8] = zf[9] = 1;
  struct gkyl_dg_vlasov_colless_2x3v_p2_inp inp = {
    .phase_grid = &pgrid,
    .conf_range = &crng,
    .vel_range = &vrng,
    .hamil_range = &vrng,
    .phase_range = &prng,
    .hamil = hamil_d,
    .qmem = qmem_d,
    .jacob_pos = pmap_d->jacob_pos,
    .jacob_vel = vmap_d->jacob_vel,
    .jacob_vel_surf = vmap_d->jacob_vel_surf,
    .skip_cell_thresh = 0.0,
    .has_E = true,
    .has_B = true,
    .overwrite_rhs = true,
    .overwrite_cflrate = true,
  };
  memcpy(inp.zero_flux_flags, zf, sizeof(zf));

  struct gkyl_array *vf_d = mkarr(true, vdim * 48, prng_ext.volume);
  struct gkyl_array *rhs_m1_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *cfl_m1_d = mkarr(true, 1, prng_ext.volume);
  struct gkyl_array *rhs_m2_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *cfl_m2_d = mkarr(true, 1, prng_ext.volume);
  gkyl_array_clear(vf_d, 0.0);
  gkyl_array_clear(rhs_m1_d, 0.0);
  gkyl_array_clear(cfl_m1_d, 0.0);
  gkyl_array_clear(rhs_m2_d, 0.0);
  gkyl_array_clear(cfl_m2_d, 0.0);

  gkyl_dg_vlasov_colless_2x3v_p2_vel_flux_surf_cu(&inp, fin_d, cfl_m1_d, vf_d);
  gkyl_dg_vlasov_colless_2x3v_p2_hyper_dg_cu(&inp, fin_d, vf_d, cfl_m1_d, rhs_m1_d);
  gkyl_dg_vlasov_colless_2x3v_p2_fused_advance_cu(&inp, fin_d, cfl_m2_d, rhs_m2_d, NULL);

  struct gkyl_array *rhs_m1_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *rhs_m2_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
  gkyl_array_copy(rhs_m1_h, rhs_m1_d);
  gkyl_array_copy(rhs_m2_h, rhs_m2_d);

  long m1_nan = 0, m2_nan = 0;
  gkyl_range_iter_init(&it, &prng);
  while (gkyl_range_iter_next(&it)) {
    long lin = gkyl_range_idx(&prng_ext, it.idx);
    const double *r1 = (const double *)gkyl_array_cfetch(rhs_m1_h, lin);
    const double *r2 = (const double *)gkyl_array_cfetch(rhs_m2_h, lin);
    for (int m = 0; m < pbasis.num_basis; ++m) {
      if (colless2_is_ieee_nan(r1[m])) {
        ++m1_nan;
      }
      if (colless2_is_ieee_nan(r2[m])) {
        ++m2_nan;
      }
    }
  }
  TEST_CHECK(m1_nan > 0);
  TEST_MSG("nan_B_higher_mode: M1 masked NaN B (m1_nan=%ld)", m1_nan);
  TEST_CHECK(m2_nan > 0);
  TEST_MSG("nan_B_higher_mode: M2 masked NaN B (m2_nan=%ld)", m2_nan);

  gkyl_vlasov_position_map_release(pmap_d);
  gkyl_vlasov_velocity_map_release(vmap_h);
  gkyl_vlasov_velocity_map_release(vmap_d);
  gkyl_array_release(hamil_h);
  gkyl_array_release(gamma_h);
  gkyl_array_release(hamil_d);
  gkyl_array_release(qmem_h);
  gkyl_array_release(qmem_d);
  gkyl_array_release(fin_h);
  gkyl_array_release(fin_d);
  gkyl_array_release(vf_d);
  gkyl_array_release(rhs_m1_d);
  gkyl_array_release(cfl_m1_d);
  gkyl_array_release(rhs_m2_d);
  gkyl_array_release(cfl_m2_d);
  gkyl_array_release(rhs_m1_h);
  gkyl_array_release(rhs_m2_h);
}

static void
test_conf_unit_dim_boundaries(void)
{
  // Single-sided {non-ZF, ZF} and {ZF, non-ZF} on Nx == 1 and Ny == 1 compared against
  // an exact 2-cell stock CPU + GPU oracle (avoiding stock hyper_dg's Nx==1 edge=-1 bug)
  // with qNaN-poisoned zero-flux ghosts.
  const struct colless2_case_cfg single_zf_cases[] = {
    {
      .name = "conf_nx1_hi_zf_only",
      .cells = {1, 3, 2, 3, 2},
      .pattern = PAT_RANDOM,
      .amp = 1.0,
      .has_E = true,
      .has_B = true,
      .conf_zf = {0, 0, 1, 0},
      .init_nonzero_rhs = false,
      .overwrite_rhs = true,
      .overwrite_cflrate = true,
      .use_packed_ranges = false,
      .skip_cell_thresh = 0.0,
      .test_m1i = true,
      .seed = 7001,
    },
    {
      .name = "conf_nx1_lo_zf_only",
      .cells = {1, 3, 2, 3, 2},
      .pattern = PAT_RANDOM,
      .amp = 1.0,
      .has_E = true,
      .has_B = true,
      .conf_zf = {1, 0, 0, 0},
      .init_nonzero_rhs = true,
      .overwrite_rhs = false,
      .overwrite_cflrate = false,
      .use_packed_ranges = false,
      .skip_cell_thresh = 0.0,
      .test_m1i = false,
      .seed = 7002,
    },
    {
      .name = "conf_ny1_lo_zf_only",
      .cells = {3, 1, 2, 3, 2},
      .pattern = PAT_RANDOM,
      .amp = 1.0,
      .has_E = true,
      .has_B = true,
      .conf_zf = {0, 1, 0, 0},
      .init_nonzero_rhs = false,
      .overwrite_rhs = true,
      .overwrite_cflrate = true,
      .use_packed_ranges = false,
      .skip_cell_thresh = 0.0,
      .test_m1i = true,
      .seed = 7003,
    },
    {
      .name = "conf_ny1_hi_zf_only",
      .cells = {3, 1, 2, 3, 2},
      .pattern = PAT_RANDOM,
      .amp = 1.0,
      .has_E = true,
      .has_B = true,
      .conf_zf = {0, 0, 0, 1},
      .init_nonzero_rhs = true,
      .overwrite_rhs = false,
      .overwrite_cflrate = false,
      .use_packed_ranges = false,
      .skip_cell_thresh = 0.0,
      .test_m1i = false,
      .seed = 7004,
    },
  };
  run_unit_conf_single_zf_2cell_oracle(&single_zf_cases[0], 0, true);
  run_unit_conf_single_zf_2cell_oracle(&single_zf_cases[1], 0, false);
  run_unit_conf_single_zf_2cell_oracle(&single_zf_cases[2], 1, false);
  run_unit_conf_single_zf_2cell_oracle(&single_zf_cases[3], 1, true);

  // Dual zero-flux {ZF, ZF} on Nx == 1, Ny == 1, and 1x1 (qNaN-poisoned ghosts + conservation).
  const struct colless2_case_cfg dual_zf_cases[] = {
    {
      .name = "conf_nx1_dual_zf",
      .cells = {1, 3, 2, 3, 2},
      .amp = 1.0,
      .has_E = true,
      .has_B = true,
      .conf_zf = {1, 0, 1, 0},
      .seed = 7101,
    },
    {
      .name = "conf_ny1_dual_zf",
      .cells = {3, 1, 2, 3, 2},
      .amp = 1.0,
      .has_E = true,
      .has_B = true,
      .conf_zf = {0, 1, 0, 1},
      .seed = 7102,
    },
    {
      .name = "conf_1x1_all_dual_zf_conserve",
      .cells = {1, 1, 3, 3, 2},
      .amp = 1.0,
      .has_E = true,
      .has_B = true,
      .conf_zf = {1, 1, 1, 1},
      .seed = 7103,
    },
  };
  run_unit_conf_dual_zf_case(&dual_zf_cases[0], false);
  run_unit_conf_dual_zf_case(&dual_zf_cases[1], false);
  run_unit_conf_dual_zf_case(&dual_zf_cases[2], true);

  // Verify qNaN in higher B mode propagates through both M1 and M2 under --use_fast_math.
  run_nan_b_higher_mode_case();
}

// Verify that Inf and qNaN in higher E or B modes are NOT swallowed by const-sign tests,
// fmin/fmax, or B == 0 fast paths, propagating nonfinite bits into BOTH M1 and M2 rhs.
static void
run_nonfinite_eb_case(const char *label, int qmem_slot, double bad_val)
{
  const int cdim = 2, vdim = 3, pdim = 5;
  struct gkyl_basis cbasis, vbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 2);
  gkyl_cart_modal_serendip(&vbasis, vdim, 2);
  gkyl_cart_modal_serendip(&pbasis, pdim, 2);

  int cells[5] = {2, 2, 2, 2, 2};
  double plo[5] = {0.0, -0.5, -2.4, -2.1, -1.9};
  double phi[5] = {2.0, 1.5, 2.2, 2.5, 2.3};
  int pghost[5] = {1, 1, 0, 0, 0};
  int cghost[2] = {1, 1};
  int vghost[3] = {0, 0, 0};

  struct gkyl_rect_grid cgrid, vgrid, pgrid;
  struct gkyl_range crng, crng_ext, vrng, vrng_ext, prng, prng_ext;
  gkyl_rect_grid_init(&cgrid, cdim, plo, phi, cells);
  gkyl_create_grid_ranges(&cgrid, cghost, &crng_ext, &crng);
  gkyl_rect_grid_init(&vgrid, vdim, plo + 2, phi + 2, cells + 2);
  gkyl_create_grid_ranges(&vgrid, vghost, &vrng_ext, &vrng);
  gkyl_rect_grid_init(&pgrid, pdim, plo, phi, cells);
  gkyl_create_grid_ranges(&pgrid, pghost, &prng_ext, &prng);

  struct gkyl_vlasov_position_map_inp pmap_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_velocity_map_inp vmap_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_position_map *pmap_d =
    gkyl_vlasov_position_map_new(&cgrid, &crng, &crng_ext, &cbasis, pmap_inp, true);
  struct gkyl_vlasov_velocity_map *vmap_h =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_inp, false, false);
  struct gkyl_vlasov_velocity_map *vmap_d =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_inp, false, true);

  struct gkyl_array *hamil_h = mkarr(false, vbasis.num_basis, vrng.volume);
  struct gkyl_array *gamma_h = mkarr(false, vbasis.num_basis, vrng.volume);
  gkyl_dg_vlasov_calc_hamil(
    &vgrid, &vbasis, &vrng, GKYL_MODEL_DEFAULT, vmap_h, hamil_h, gamma_h, false
  );
  struct gkyl_array *hamil_d = mkarr(true, vbasis.num_basis, vrng.volume);
  gkyl_array_copy(hamil_d, hamil_h);

  struct gkyl_array *qmem_h = mkarr(false, 8 * cbasis.num_basis, crng_ext.volume);
  gkyl_array_clear(qmem_h, 0.0);
  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, &crng);
  while (gkyl_range_iter_next(&it)) {
    double *qm = (double *)gkyl_array_fetch(qmem_h, gkyl_range_idx(&crng_ext, it.idx));
    qm[0] = 0.5;
    qm[qmem_slot] = bad_val;
  }
  struct gkyl_array *qmem_d = mkarr(true, 8 * cbasis.num_basis, crng_ext.volume);
  gkyl_array_copy(qmem_d, qmem_h);

  struct gkyl_array *fin_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
  fill_random_array(fin_h, 7301ULL ^ (uint64_t)qmem_slot, 1.0);
  struct gkyl_array *fin_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  gkyl_array_copy(fin_d, fin_h);

  int zf[2 * GKYL_MAX_DIM] = {0};
  zf[2] = zf[3] = zf[4] = zf[7] = zf[8] = zf[9] = 1;
  struct gkyl_dg_vlasov_colless_2x3v_p2_inp inp = {
    .phase_grid = &pgrid,
    .conf_range = &crng,
    .vel_range = &vrng,
    .hamil_range = &vrng,
    .phase_range = &prng,
    .hamil = hamil_d,
    .qmem = qmem_d,
    .jacob_pos = pmap_d->jacob_pos,
    .jacob_vel = vmap_d->jacob_vel,
    .jacob_vel_surf = vmap_d->jacob_vel_surf,
    .skip_cell_thresh = 0.0,
    .has_E = true,
    .has_B = true,
    .overwrite_rhs = true,
    .overwrite_cflrate = true,
  };
  memcpy(inp.zero_flux_flags, zf, sizeof(zf));

  struct gkyl_array *vf_d = mkarr(true, vdim * 48, prng_ext.volume);
  struct gkyl_array *rhs_m1_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *cfl_m1_d = mkarr(true, 1, prng_ext.volume);
  struct gkyl_array *rhs_m2_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *cfl_m2_d = mkarr(true, 1, prng_ext.volume);
  gkyl_array_clear(vf_d, 0.0);
  gkyl_array_clear(rhs_m1_d, 0.0);
  gkyl_array_clear(cfl_m1_d, 0.0);
  gkyl_array_clear(rhs_m2_d, 0.0);
  gkyl_array_clear(cfl_m2_d, 0.0);

  gkyl_dg_vlasov_colless_2x3v_p2_vel_flux_surf_cu(&inp, fin_d, cfl_m1_d, vf_d);
  gkyl_dg_vlasov_colless_2x3v_p2_hyper_dg_cu(&inp, fin_d, vf_d, cfl_m1_d, rhs_m1_d);
  gkyl_dg_vlasov_colless_2x3v_p2_fused_advance_cu(&inp, fin_d, cfl_m2_d, rhs_m2_d, NULL);

  struct gkyl_array *rhs_m1_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *rhs_m2_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
  gkyl_array_copy(rhs_m1_h, rhs_m1_d);
  gkyl_array_copy(rhs_m2_h, rhs_m2_d);

  long m1_nf = 0, m2_nf = 0;
  gkyl_range_iter_init(&it, &prng);
  while (gkyl_range_iter_next(&it)) {
    long lin = gkyl_range_idx(&prng_ext, it.idx);
    const double *r1 = (const double *)gkyl_array_cfetch(rhs_m1_h, lin);
    const double *r2 = (const double *)gkyl_array_cfetch(rhs_m2_h, lin);
    for (int m = 0; m < pbasis.num_basis; ++m) {
      if (colless2_is_ieee_nonfinite(r1[m])) {
        ++m1_nf;
      }
      if (colless2_is_ieee_nonfinite(r2[m])) {
        ++m2_nf;
      }
    }
  }
  TEST_CHECK(m1_nf > 0);
  TEST_MSG("%s: M1 masked nonfinite E/B (m1_nf=%ld)", label, m1_nf);
  TEST_CHECK(m2_nf > 0);
  TEST_MSG("%s: M2 masked nonfinite E/B (m2_nf=%ld)", label, m2_nf);

  gkyl_vlasov_position_map_release(pmap_d);
  gkyl_vlasov_velocity_map_release(vmap_h);
  gkyl_vlasov_velocity_map_release(vmap_d);
  gkyl_array_release(hamil_h);
  gkyl_array_release(gamma_h);
  gkyl_array_release(hamil_d);
  gkyl_array_release(qmem_h);
  gkyl_array_release(qmem_d);
  gkyl_array_release(fin_h);
  gkyl_array_release(fin_d);
  gkyl_array_release(vf_d);
  gkyl_array_release(rhs_m1_d);
  gkyl_array_release(cfl_m1_d);
  gkyl_array_release(rhs_m2_d);
  gkyl_array_release(cfl_m2_d);
  gkyl_array_release(rhs_m1_h);
  gkyl_array_release(rhs_m2_h);
}

// Verify Codex's exact finite-input 1e16 -> 140 cancellation reproducer routes to exact
// 256-node quadrature via rate_ok (matching M1 quadrature rate to <= 1e-12, zero underestimate).
static void
run_const_sign_cfl_codex_reproducer_case(void)
{
  const int cdim = 2, vdim = 3, pdim = 5;
  struct gkyl_basis cbasis, vbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 2);
  gkyl_cart_modal_serendip(&vbasis, vdim, 2);
  gkyl_cart_modal_serendip(&pbasis, pdim, 2);

  // Single interior vx face (ivx=1|2), no interior vy/vz faces (nvy=nvz=1), huge dx/dy so
  // conf-space streaming CFL (~4e-19) vanishes relative to the isolated vx-face CFL (~715).
  int cells[5] = {2, 2, 2, 1, 1};
  double plo[5] = {0.0, 0.0, -1.0, -1.0, -2.0};
  double phi[5] = {2.0e35, 2.0e35, 1.0, 1.0, 2.0};
  int pghost[5] = {1, 1, 0, 0, 0};
  int cghost[2] = {1, 1};
  int vghost[3] = {0, 0, 0};

  struct gkyl_rect_grid cgrid, vgrid, pgrid;
  struct gkyl_range crng, crng_ext, vrng, vrng_ext, prng, prng_ext;
  gkyl_rect_grid_init(&cgrid, cdim, plo, phi, cells);
  gkyl_create_grid_ranges(&cgrid, cghost, &crng_ext, &crng);
  gkyl_rect_grid_init(&vgrid, vdim, plo + 2, phi + 2, cells + 2);
  gkyl_create_grid_ranges(&vgrid, vghost, &vrng_ext, &vrng);
  gkyl_rect_grid_init(&pgrid, pdim, plo, phi, cells);
  gkyl_create_grid_ranges(&pgrid, pghost, &prng_ext, &prng);

  struct gkyl_vlasov_position_map_inp pmap_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_velocity_map_inp vmap_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_position_map *pmap_d =
    gkyl_vlasov_position_map_new(&cgrid, &crng, &crng_ext, &cbasis, pmap_inp, true);
  struct gkyl_vlasov_velocity_map *vmap_h =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_inp, false, false);
  struct gkyl_vlasov_velocity_map *vmap_d =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_inp, false, true);

  struct gkyl_array *hamil_h = mkarr(false, vbasis.num_basis, vrng.volume);
  struct gkyl_array *gamma_h = mkarr(false, vbasis.num_basis, vrng.volume);
  gkyl_dg_vlasov_calc_hamil(
    &vgrid, &vbasis, &vrng, GKYL_MODEL_DEFAULT, vmap_h, hamil_h, gamma_h, false
  );

  // Set vy/vz Hamiltonian modes so dvy=2.0 (rdx=1.0) and dvz=4.0 (rdx=0.5) yield Codex's exact
  // finite inputs: vp = 1.7426445108825514e16 (v_p_lin = 1.0), vn = 1.5769032949253688e16
  // (v_n_lin = 2.0). Choose qmem mode-0 coefficients accounting for COLLESS2_C0^2 so the
  // evaluated nodal fields (E, bp, bn) reproduce Codex's ~1.5% shortcut underestimate in-kernel
  // under both FAST (FMA) and STRICT (non-FMA) builds!
  const double c0 = 0.70710678118654752440;
  const double q_e = -22569146290162144.0;
  const double q_bn = 0.99999999999999989;
  const double q_bp = 2.1999999999999997;
  const double electric = c0 * (c0 * q_e); // -11284573145081074.0
  const double bn = c0 * (c0 * q_bn); // 0.5
  const double bp = c0 * (c0 * q_bp); // 1.0999999999999999
  const double vp_exact = 1.7426445108825514e16;
  const double vn_exact = 1.5769032949253688e16;
  const double h2_exact = 28457265698161456.0;
  const double h3_exact = 51501445950409176.0;
  const double h8_exact = 0.4216370213557839;
  const double h9_exact = 1.6865480854231356;

  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, &vrng);
  while (gkyl_range_iter_next(&it)) {
    double *h = (double *)gkyl_array_fetch(hamil_h, gkyl_range_idx(&vrng, it.idx));
    h[2] = h2_exact;
    h[3] = h3_exact;
    h[8] = h8_exact;
    h[9] = h9_exact;
  }
  struct gkyl_array *hamil_d = mkarr(true, vbasis.num_basis, vrng.volume);
  gkyl_array_copy(hamil_d, hamil_h);

  // Precondition check: old sign-only guard accepted this face (underestimating max|alpha| by
  // ~1.49% in both FMA and STRICT) while rate_ok must reject it to exact 256-node quadrature.
  {
    const double gl4_xmax = 0.861136311594052573;
    const double a_mid = fma(bp, vp_exact, fma(-bn, vn_exact, electric));
    const double a_rad = gl4_xmax * (fabs(bp * 1.0) + fabs(bn * 2.0));
    const double a_scale = fabs(electric) + fabs(bp * vp_exact) + fabs(bn * vn_exact) + a_rad;
    const double a_margin = 16.0 * DBL_EPSILON * a_scale;
    const double a_peak = fabs(a_mid) + a_rad;
    TEST_CHECK(a_mid - a_rad > a_margin);
    TEST_CHECK(!(a_margin <= 1.0e-12 * a_peak));
  }

  struct gkyl_array *qmem_h = mkarr(false, 8 * cbasis.num_basis, crng_ext.volume);
  gkyl_array_clear(qmem_h, 0.0);
  gkyl_range_iter_init(&it, &crng_ext);
  while (gkyl_range_iter_next(&it)) {
    double *q = (double *)gkyl_array_fetch(qmem_h, gkyl_range_idx(&crng_ext, it.idx));
    q[0] = q_e; // Ex
    q[32] = q_bn; // By (b_neg for dir=0)
    q[40] = q_bp; // Bz (b_pos for dir=0)
  }
  struct gkyl_array *qmem_d = mkarr(true, 8 * cbasis.num_basis, crng_ext.volume);
  gkyl_array_copy(qmem_d, qmem_h);

  struct gkyl_array *fin_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
  fill_random_array(fin_h, 8101ULL, 1.0);
  struct gkyl_array *fin_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  gkyl_array_copy(fin_d, fin_h);

  int zf[2 * GKYL_MAX_DIM] = {0};
  zf[2] = zf[3] = zf[4] = zf[7] = zf[8] = zf[9] = 1;
  struct gkyl_dg_vlasov_colless_2x3v_p2_inp inp = {
    .phase_grid = &pgrid,
    .conf_range = &crng,
    .vel_range = &vrng,
    .hamil_range = &vrng,
    .phase_range = &prng,
    .hamil = hamil_d,
    .qmem = qmem_d,
    .jacob_pos = pmap_d->jacob_pos,
    .jacob_vel = vmap_d->jacob_vel,
    .jacob_vel_surf = vmap_d->jacob_vel_surf,
    .skip_cell_thresh = 0.0,
    .has_E = true,
    .has_B = true,
    .overwrite_rhs = true,
    .overwrite_cflrate = true,
  };
  memcpy(inp.zero_flux_flags, zf, sizeof(zf));

  struct gkyl_array *vf_d = mkarr(true, vdim * 48, prng_ext.volume);
  struct gkyl_array *rhs_m1_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *cfl_m1_d = mkarr(true, 1, prng_ext.volume);
  struct gkyl_array *rhs_m2_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *cfl_m2_d = mkarr(true, 1, prng_ext.volume);
  gkyl_array_clear(vf_d, 0.0);
  gkyl_array_clear(rhs_m1_d, 0.0);
  gkyl_array_clear(cfl_m1_d, 0.0);
  gkyl_array_clear(rhs_m2_d, 0.0);
  gkyl_array_clear(cfl_m2_d, 0.0);

  // M1 executes the exact 256-node quadrature path; M2 must reject the uncertain shortcut via
  // rate_ok and match M1's quadrature CFL rate (rel_err <= 1e-12, zero underestimate).
  gkyl_dg_vlasov_colless_2x3v_p2_vel_flux_surf_cu(&inp, fin_d, cfl_m1_d, vf_d);
  gkyl_dg_vlasov_colless_2x3v_p2_hyper_dg_cu(&inp, fin_d, vf_d, cfl_m1_d, rhs_m1_d);
  gkyl_dg_vlasov_colless_2x3v_p2_fused_advance_cu(&inp, fin_d, cfl_m2_d, rhs_m2_d, NULL);

  struct gkyl_array *rhs_m1_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *cfl_m1_h = mkarr(false, 1, prng_ext.volume);
  struct gkyl_array *rhs_m2_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *cfl_m2_h = mkarr(false, 1, prng_ext.volume);
  gkyl_array_copy(rhs_m1_h, rhs_m1_d);
  gkyl_array_copy(cfl_m1_h, cfl_m1_d);
  gkyl_array_copy(rhs_m2_h, rhs_m2_d);
  gkyl_array_copy(cfl_m2_h, cfl_m2_d);

  int checked_faces = 0;
  gkyl_range_iter_init(&it, &prng);
  while (gkyl_range_iter_next(&it)) {
    if (it.idx[2] != 2) {
      continue;
    }
    long lin = gkyl_range_idx(&prng_ext, it.idx);
    double c_m1 = ((const double *)gkyl_array_cfetch(cfl_m1_h, lin))[0];
    double c_m2 = ((const double *)gkyl_array_cfetch(cfl_m2_h, lin))[0];
    double rel_err = fabs(c_m2 - c_m1) / c_m1;
    // cfl_scale = 2.5 * (2.0 / dvx) = 5.0; exact quadrature alpha_max is ~147.08 (FMA) / 148.0
    // (STRICT), whereas the unguarded shortcut underestimated by ~1.49% at ~144.89 / ~145.81.
    TEST_CHECK(c_m2 > 5.0 * 146.5);
    TEST_MSG(
      "codex_1e16_reproducer: c_m2=%.17g fell back to underestimated shortcut (c_m1=%.17g)", c_m2,
      c_m1
    );
    TEST_CHECK(c_m2 >= c_m1);
    TEST_MSG("codex_1e16_reproducer: c_m2=%.17g underestimated quadrature c_m1=%.17g", c_m2, c_m1);
    TEST_CHECK(rel_err <= 1.0e-12);
    TEST_MSG(
      "codex_1e16_reproducer: cfl rel_err=%.3e > 1e-12 (c_m1=%.17g c_m2=%.17g)", rel_err, c_m1, c_m2
    );
    ++checked_faces;
  }
  TEST_CHECK(checked_faces == 4);

  // With ~1e16 -> 140 cancellation (kappa ~ 1.4e14), M1's conf-nodal E_vol+B_vol and M2's
  // modal E_vol+B_vol incur O(kappa * DBL_EPSILON ~ 3e-2) FP64 rounding differences in rhs,
  // while the velocity-face CFL quadrature rate matches to <= 1e-12 above.
  struct gkyl_unit_array_diff d_rhs = gkyl_unit_array_compare(rhs_m1_h, rhs_m2_h, &prng_ext, &prng);
  TEST_CHECK(gkyl_unit_array_diff_ok(&d_rhs, 5.0e-2));
  TEST_MSG(
    "codex_1e16_reproducer rhs M2 vs M1: rel_l2=%.3e max_abs=%.3e nonfin=%ld out=%ld", d_rhs.rel_l2,
    d_rhs.max_abs, d_rhs.nonfinite, d_rhs.changed_outside
  );

  gkyl_vlasov_position_map_release(pmap_d);
  gkyl_vlasov_velocity_map_release(vmap_h);
  gkyl_vlasov_velocity_map_release(vmap_d);
  gkyl_array_release(hamil_h);
  gkyl_array_release(gamma_h);
  gkyl_array_release(hamil_d);
  gkyl_array_release(qmem_h);
  gkyl_array_release(qmem_d);
  gkyl_array_release(fin_h);
  gkyl_array_release(fin_d);
  gkyl_array_release(vf_d);
  gkyl_array_release(rhs_m1_d);
  gkyl_array_release(cfl_m1_d);
  gkyl_array_release(rhs_m2_d);
  gkyl_array_release(cfl_m2_d);
  gkyl_array_release(rhs_m1_h);
  gkyl_array_release(cfl_m1_h);
  gkyl_array_release(rhs_m2_h);
  gkyl_array_release(cfl_m2_h);
}

// Verify an accepted const_sign != 0 face (both +1 and -1) with moderate (~120x) cancellation
// passing rate_ok returns a strictly conservative (cfl_m2 >= cfl_stock_gpu) and accurate
// (rel_err <= 1e-11) CFL rate plus exact RHS parity against stock GPU and CPU.
static void
run_const_sign_cfl_accepted_cancel_case(void)
{
  const int cdim = 2, vdim = 3, pdim = 5;
  struct gkyl_basis cbasis, vbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 2);
  gkyl_cart_modal_serendip(&vbasis, vdim, 2);
  gkyl_cart_modal_serendip(&pbasis, pdim, 2);

  // Natural uniform velocity grid (vy_c=100.13, dvy=0.5; vz_c=80.17, dvz=0.5; vx in [-1,1])
  // with single interior vx face (nvy=nvz=1) and large dx/dy isolating the vx-face CFL.
  int cells[5] = {2, 2, 2, 1, 1};
  double plo[5] = {0.0, 0.0, -1.0, 99.88, 79.92};
  double phi[5] = {2.0e30, 2.0e30, 1.0, 100.38, 80.42};
  int pghost[5] = {1, 1, 0, 0, 0};
  int cghost[2] = {1, 1};
  int vghost[3] = {0, 0, 0};

  struct gkyl_rect_grid cgrid, vgrid, pgrid;
  struct gkyl_range crng, crng_ext, vrng, vrng_ext, prng, prng_ext;
  gkyl_rect_grid_init(&cgrid, cdim, plo, phi, cells);
  gkyl_create_grid_ranges(&cgrid, cghost, &crng_ext, &crng);
  gkyl_rect_grid_init(&vgrid, vdim, plo + 2, phi + 2, cells + 2);
  gkyl_create_grid_ranges(&vgrid, vghost, &vrng_ext, &vrng);
  gkyl_rect_grid_init(&pgrid, pdim, plo, phi, cells);
  gkyl_create_grid_ranges(&pgrid, pghost, &prng_ext, &prng);

  struct gkyl_vlasov_position_map_inp pmap_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_velocity_map_inp vmap_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_position_map *pmap_h =
    gkyl_vlasov_position_map_new(&cgrid, &crng, &crng_ext, &cbasis, pmap_inp, false);
  struct gkyl_vlasov_position_map *pmap_d =
    gkyl_vlasov_position_map_new(&cgrid, &crng, &crng_ext, &cbasis, pmap_inp, true);
  struct gkyl_vlasov_velocity_map *vmap_h =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_inp, false, false);
  struct gkyl_vlasov_velocity_map *vmap_d =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_inp, false, true);

  struct gkyl_array *hamil_h = mkarr(false, vbasis.num_basis, vrng.volume);
  struct gkyl_array *gamma_h = mkarr(false, vbasis.num_basis, vrng.volume);
  gkyl_dg_vlasov_calc_hamil(
    &vgrid, &vbasis, &vrng, GKYL_MODEL_DEFAULT, vmap_h, hamil_h, gamma_h, false
  );
  struct gkyl_array *hamil_d = mkarr(true, vbasis.num_basis, vrng.volume);
  gkyl_array_copy(hamil_d, hamil_h);

  struct gkyl_array *ptens_h = mkarr(false, cbasis.num_basis * 18, crng_ext.volume);
  struct gkyl_array *ptens_d = mkarr(true, cbasis.num_basis * 18, crng_ext.volume);
  gkyl_array_clear(ptens_h, 0.0);
  gkyl_array_copy(ptens_d, ptens_h);

  const double bp = 1.1001;
  const double bn = 0.5;
  const double ex_pos =
    -65.568013; // ~45x nodal (~89x modal) cancel, const_sign = +1, rate_ok = true
  const double ex_neg =
    -74.568013; // ~46x nodal (~93x modal) cancel, const_sign = -1, rate_ok = true

  // Host precondition check verifying BOTH +1 and -1 faces pass both sign guard and rate_ok
  // under the warp-uniform raw modal L1 a_scale and a_margin = 32 * DBL_EPSILON * a_scale.
  {
    const double gl4_xmax = 0.861136311594052573;
    const double vp_c = 100.13, vn_c = 80.17, vpl = 0.25, vnl = 0.25;
    const double rad = gl4_xmax * (fabs(bp * vpl) + fabs(bn * vnl));
    const double ex_vals[2] = {ex_pos, ex_neg};
    for (int s = 0; s < 2; ++s) {
      double mid = ex_vals[s] + fma(bp, vp_c, -bn * vn_c);
      double sc = 2.0 * fabs(ex_vals[s]) + 2.0 * bp * (vp_c + gl4_xmax * vpl) +
                  2.0 * bn * (vn_c + gl4_xmax * vnl);
      double mg = 32.0 * DBL_EPSILON * sc;
      double pk = fabs(mid) + rad;
      TEST_CHECK(sc / pk > 80.0);
      TEST_CHECK(mg <= 1.0e-12 * pk);
      if (s == 0) {
        TEST_CHECK(mid - rad > mg);
      } else {
        TEST_CHECK(mid + rad < -mg);
      }
    }
  }

  struct gkyl_array *qmem_h = mkarr(false, 8 * cbasis.num_basis, crng_ext.volume);
  gkyl_array_clear(qmem_h, 0.0);
  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, &crng_ext);
  while (gkyl_range_iter_next(&it)) {
    double *q = (double *)gkyl_array_fetch(qmem_h, gkyl_range_idx(&crng_ext, it.idx));
    double ex_v = (it.idx[0] == 1) ? ex_pos : ex_neg;
    q[0] = 2.0 * ex_v; // Ex
    q[32] = 2.0 * bn; // By
    q[40] = 2.0 * bp; // Bz
    if (it.idx[1] == 2) {
      // Mild spatial variation (still ~100x cancellation & accepted const_sign != 0).
      q[1] = 1.0e-3;
      q[2] = -7.0e-4;
      q[41] = 2.0e-4;
      q[33] = -1.5e-4;
    }
  }
  struct gkyl_array *qmem_d = mkarr(true, 8 * cbasis.num_basis, crng_ext.volume);
  gkyl_array_copy(qmem_d, qmem_h);

  struct gkyl_array *fin_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
  fill_random_array(fin_h, 8102ULL, 1.0);
  struct gkyl_array *fin_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  gkyl_array_copy(fin_d, fin_h);

  int zf[2 * GKYL_MAX_DIM] = {0};
  zf[2] = zf[3] = zf[4] = zf[7] = zf[8] = zf[9] = 1;

  struct gkyl_dg_vlasov_vel_flux_surf_inp vf_inp_h = {
    .phase_grid = &pgrid,
    .conf_basis = &cbasis,
    .phase_basis = &pbasis,
    .vel_map = vmap_h,
    .pos_map = pmap_h,
    .hamil_range = &vrng,
    .skip_cell_thresh = 0.0,
    .model_id = GKYL_MODEL_DEFAULT,
    .hamil_id = GKYL_HAMIL_VEL_SPARSE,
    .has_E = true,
    .has_phi = false,
    .has_B = true,
    .has_rad = false,
    .use_lo = false,
    .use_gpu = false,
  };
  struct gkyl_dg_vlasov_vel_flux_surf_inp vf_inp_d = vf_inp_h;
  vf_inp_d.vel_map = vmap_d;
  vf_inp_d.pos_map = pmap_d;
  vf_inp_d.use_gpu = true;

  struct gkyl_dg_vlasov_vel_flux_surf *vf_up_h = gkyl_dg_vlasov_vel_flux_surf_inew(&vf_inp_h);
  struct gkyl_dg_vlasov_vel_flux_surf *vf_up_d = gkyl_dg_vlasov_vel_flux_surf_inew(&vf_inp_d);

  struct gkyl_array *vf_cpu = mkarr(false, vdim * 48, prng_ext.volume);
  struct gkyl_array *cfl_cpu = mkarr(false, 1, prng_ext.volume);
  struct gkyl_array *rhs_cpu = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *vf_sgpu_d = mkarr(true, vdim * 48, prng_ext.volume);
  struct gkyl_array *cfl_sgpu_d = mkarr(true, 1, prng_ext.volume);
  struct gkyl_array *rhs_sgpu_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  gkyl_array_clear(vf_cpu, 0.0);
  gkyl_array_clear(cfl_cpu, 0.0);
  gkyl_array_clear(rhs_cpu, 0.0);
  gkyl_array_clear(vf_sgpu_d, 0.0);
  gkyl_array_clear(cfl_sgpu_d, 0.0);
  gkyl_array_clear(rhs_sgpu_d, 0.0);

  struct gkyl_dg_vlasov_inp eqn_inp_h = {
    .conf_basis = &cbasis,
    .phase_basis = &pbasis,
    .conf_range = &crng,
    .hamil_range = &vrng,
    .phase_range = &prng,
    .vel_map = vmap_h,
    .pos_map = pmap_h,
    .skip_cell_thresh = 0.0,
    .model_id = GKYL_MODEL_DEFAULT,
    .hamil_id = GKYL_HAMIL_VEL_SPARSE,
    .has_E = true,
    .has_phi = false,
    .has_B = true,
    .has_rad = false,
    .poisson_tensor_conf = ptens_h,
    .hamil = hamil_h,
    .qmem = qmem_h,
    .pot_tot = NULL,
    .conf_flux_surf = NULL,
    .vel_flux_surf = vf_cpu,
    .f_no_J = NULL,
    .rad = NULL,
    .use_lo = false,
    .use_gpu = false,
  };
  struct gkyl_dg_vlasov_inp eqn_inp_d = eqn_inp_h;
  eqn_inp_d.vel_map = vmap_d;
  eqn_inp_d.pos_map = pmap_d;
  eqn_inp_d.poisson_tensor_conf = ptens_d;
  eqn_inp_d.hamil = hamil_d;
  eqn_inp_d.qmem = qmem_d;
  eqn_inp_d.vel_flux_surf = vf_sgpu_d;
  eqn_inp_d.use_gpu = true;

  struct gkyl_dg_eqn *eqn_h = gkyl_dg_vlasov_inew(&eqn_inp_h);
  struct gkyl_dg_eqn *eqn_d = gkyl_dg_vlasov_inew(&eqn_inp_d);
  int up_dirs[GKYL_MAX_DIM] = {0, 1, 2, 3, 4};
  struct gkyl_hyper_dg *hdg_h = gkyl_hyper_dg_new(&pgrid, &pbasis, eqn_h, 5, up_dirs, zf, 1, false);
  struct gkyl_hyper_dg *hdg_d = gkyl_hyper_dg_new(&pgrid, &pbasis, eqn_d, 5, up_dirs, zf, 1, true);

  gkyl_dg_vlasov_vel_flux_surf_advance(
    vf_up_h, &crng, &prng, ptens_h, hamil_h, qmem_h, NULL, NULL, fin_h, cfl_cpu, vf_cpu
  );
  gkyl_hyper_dg_advance(hdg_h, &prng, fin_h, cfl_cpu, rhs_cpu);

  gkyl_dg_vlasov_vel_flux_surf_advance(
    vf_up_d, &crng, &prng, ptens_d, hamil_d, qmem_d, NULL, NULL, fin_d, cfl_sgpu_d, vf_sgpu_d
  );
  gkyl_hyper_dg_advance(hdg_d, &prng, fin_d, cfl_sgpu_d, rhs_sgpu_d);

  struct gkyl_dg_vlasov_colless_2x3v_p2_inp fast_inp = {
    .phase_grid = &pgrid,
    .conf_range = &crng,
    .vel_range = &vrng,
    .hamil_range = &vrng,
    .phase_range = &prng,
    .hamil = hamil_d,
    .qmem = qmem_d,
    .jacob_pos = pmap_d->jacob_pos,
    .jacob_vel = vmap_d->jacob_vel,
    .jacob_vel_surf = vmap_d->jacob_vel_surf,
    .skip_cell_thresh = 0.0,
    .has_E = true,
    .has_B = true,
    .overwrite_rhs = true,
    .overwrite_cflrate = true,
  };
  memcpy(fast_inp.zero_flux_flags, zf, sizeof(zf));

  struct gkyl_array *rhs_m2_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *cfl_m2_d = mkarr(true, 1, prng_ext.volume);
  gkyl_array_clear(rhs_m2_d, 0.0);
  gkyl_array_clear(cfl_m2_d, 0.0);
  gkyl_dg_vlasov_colless_2x3v_p2_fused_advance_cu(&fast_inp, fin_d, cfl_m2_d, rhs_m2_d, NULL);

  struct gkyl_array *cfl_sgpu_h = mkarr(false, 1, prng_ext.volume);
  struct gkyl_array *rhs_sgpu_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *cfl_m2_h = mkarr(false, 1, prng_ext.volume);
  struct gkyl_array *rhs_m2_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
  gkyl_array_copy(cfl_sgpu_h, cfl_sgpu_d);
  gkyl_array_copy(rhs_sgpu_h, rhs_sgpu_d);
  gkyl_array_copy(cfl_m2_h, cfl_m2_d);
  gkyl_array_copy(rhs_m2_h, rhs_m2_d);

  int checked_faces = 0;
  gkyl_range_iter_init(&it, &prng);
  while (gkyl_range_iter_next(&it)) {
    if (it.idx[2] != 2) {
      continue;
    }
    long lin = gkyl_range_idx(&prng_ext, it.idx);
    double c_cpu = ((const double *)gkyl_array_cfetch(cfl_cpu, lin))[0];
    double c_sgpu = ((const double *)gkyl_array_cfetch(cfl_sgpu_h, lin))[0];
    double c_m2 = ((const double *)gkyl_array_cfetch(cfl_m2_h, lin))[0];
    double rel_err = fabs(c_m2 - c_sgpu) / c_sgpu;
    double rel_err_cpu = fabs(c_m2 - c_cpu) / c_cpu;
    TEST_CHECK(c_sgpu > 0.0);
    TEST_CHECK(c_m2 >= c_sgpu);
    TEST_MSG(
      "accepted_cancel_cfl (ix=%d,iy=%d): c_m2=%.17g < c_stock_gpu=%.17g (diff=%.3e)", it.idx[0],
      it.idx[1], c_m2, c_sgpu, c_m2 - c_sgpu
    );
    TEST_CHECK(c_m2 >= c_cpu);
    TEST_MSG(
      "accepted_cancel_cfl (ix=%d,iy=%d): c_m2=%.17g < c_stock_cpu=%.17g (diff=%.3e)", it.idx[0],
      it.idx[1], c_m2, c_cpu, c_m2 - c_cpu
    );
    TEST_CHECK(rel_err <= 1.0e-11 && rel_err_cpu <= 1.0e-11);
    TEST_MSG(
      "accepted_cancel_cfl (ix=%d,iy=%d): rel_err=%.3e cpu=%.3e > 1e-11 (c_m2=%.17g c_sgpu=%.17g)",
      it.idx[0], it.idx[1], rel_err, rel_err_cpu, c_m2, c_sgpu
    );
    ++checked_faces;
  }
  TEST_CHECK(checked_faces == 4);

  struct gkyl_unit_array_diff d_rhs_gpu =
    gkyl_unit_array_compare(rhs_sgpu_h, rhs_m2_h, &prng_ext, &prng);
  struct gkyl_unit_array_diff d_rhs_cpu =
    gkyl_unit_array_compare(rhs_cpu, rhs_m2_h, &prng_ext, &prng);
  TEST_CHECK(gkyl_unit_array_diff_ok(&d_rhs_gpu, 1.0e-12));
  TEST_MSG(
    "accepted_cancel_cfl rhs vs stock GPU: rel_l2=%.3e max_abs=%.3e nonfin=%ld out=%ld",
    d_rhs_gpu.rel_l2, d_rhs_gpu.max_abs, d_rhs_gpu.nonfinite, d_rhs_gpu.changed_outside
  );
  TEST_CHECK(gkyl_unit_array_diff_ok(&d_rhs_cpu, 1.0e-12));
  TEST_MSG(
    "accepted_cancel_cfl rhs vs stock CPU: rel_l2=%.3e max_abs=%.3e nonfin=%ld out=%ld",
    d_rhs_cpu.rel_l2, d_rhs_cpu.max_abs, d_rhs_cpu.nonfinite, d_rhs_cpu.changed_outside
  );

  gkyl_hyper_dg_release(hdg_h);
  gkyl_hyper_dg_release(hdg_d);
  gkyl_dg_eqn_release(eqn_h);
  gkyl_dg_eqn_release(eqn_d);
  gkyl_dg_vlasov_vel_flux_surf_release(vf_up_h);
  gkyl_dg_vlasov_vel_flux_surf_release(vf_up_d);
  gkyl_vlasov_position_map_release(pmap_h);
  gkyl_vlasov_position_map_release(pmap_d);
  gkyl_vlasov_velocity_map_release(vmap_h);
  gkyl_vlasov_velocity_map_release(vmap_d);
  gkyl_array_release(hamil_h);
  gkyl_array_release(gamma_h);
  gkyl_array_release(hamil_d);
  gkyl_array_release(ptens_h);
  gkyl_array_release(ptens_d);
  gkyl_array_release(qmem_h);
  gkyl_array_release(qmem_d);
  gkyl_array_release(fin_h);
  gkyl_array_release(fin_d);
  gkyl_array_release(vf_cpu);
  gkyl_array_release(cfl_cpu);
  gkyl_array_release(rhs_cpu);
  gkyl_array_release(vf_sgpu_d);
  gkyl_array_release(cfl_sgpu_d);
  gkyl_array_release(rhs_sgpu_d);
  gkyl_array_release(rhs_m2_d);
  gkyl_array_release(cfl_m2_d);
  gkyl_array_release(cfl_sgpu_h);
  gkyl_array_release(rhs_sgpu_h);
  gkyl_array_release(cfl_m2_h);
  gkyl_array_release(rhs_m2_h);
}

// Helper for isolated single-interior-vx-face domain-guard tests:
// cells = {2, 2, 2, 1, 1}, conf_zf = {1, 1, 1, 1} (exact 0.0 conf CFL), dvx = 2.0 (cfl_scale = 2.5).
// Checks M2 fused vs M1 direct quadrature on all 4 cells at ivx=2.
// expect_accept == false asserts exact quadrature fallback (c_m2 == c_m1, zero +16*eps margin);
// expect_accept == true  asserts accepted const_sign fast path (c_m2 > c_m1, rel_err <= 2e-14).
static COLLESS2_NOINLINE void
run_isolated_vx_domain_case(
  const char *name, double dvy, double dvz, double dx_conf, double q_e, double q_bp, double q_bn,
  double h2, double h3, double h8, double h9, bool zero_vx_hamil, bool expect_accept,
  uint64_t exact_cfl_bits, double min_cfl_strict_gt, double rhs_tol, uint64_t seed
)
{
  const int cdim = 2, vdim = 3, pdim = 5;
  struct gkyl_basis cbasis, vbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 2);
  gkyl_cart_modal_serendip(&vbasis, vdim, 2);
  gkyl_cart_modal_serendip(&pbasis, pdim, 2);

  int cells[5] = {2, 2, 2, 1, 1};
  double plo[5] = {0.0, 0.0, -2.0, -0.5 * dvy, -0.5 * dvz};
  double phi[5] = {2.0 * dx_conf, 2.0 * dx_conf, 2.0, 0.5 * dvy, 0.5 * dvz};
  int pghost[5] = {1, 1, 0, 0, 0};
  int cghost[2] = {1, 1};
  int vghost[3] = {0, 0, 0};

  struct gkyl_rect_grid cgrid, vgrid, pgrid;
  struct gkyl_range crng, crng_ext, vrng, vrng_ext, prng, prng_ext;
  gkyl_rect_grid_init(&cgrid, cdim, plo, phi, cells);
  gkyl_create_grid_ranges(&cgrid, cghost, &crng_ext, &crng);
  gkyl_rect_grid_init(&vgrid, vdim, plo + 2, phi + 2, cells + 2);
  gkyl_create_grid_ranges(&vgrid, vghost, &vrng_ext, &vrng);
  gkyl_rect_grid_init(&pgrid, pdim, plo, phi, cells);
  gkyl_create_grid_ranges(&pgrid, pghost, &prng_ext, &prng);

  struct gkyl_vlasov_position_map_inp pmap_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_velocity_map_inp vmap_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_position_map *pmap_d =
    gkyl_vlasov_position_map_new(&cgrid, &crng, &crng_ext, &cbasis, pmap_inp, true);
  struct gkyl_vlasov_velocity_map *vmap_h =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_inp, false, false);
  struct gkyl_vlasov_velocity_map *vmap_d =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_inp, false, true);

  struct gkyl_array *hamil_h = mkarr(false, vbasis.num_basis, vrng.volume);
  struct gkyl_array *gamma_h = mkarr(false, vbasis.num_basis, vrng.volume);
  gkyl_dg_vlasov_calc_hamil(
    &vgrid, &vbasis, &vrng, GKYL_MODEL_DEFAULT, vmap_h, hamil_h, gamma_h, false
  );

  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, &vrng);
  while (gkyl_range_iter_next(&it)) {
    double *h = (double *)gkyl_array_fetch(hamil_h, gkyl_range_idx(&vrng, it.idx));
    if (zero_vx_hamil) {
      h[1] = 0.0;
      h[7] = 0.0;
    }
    h[2] = h2;
    h[3] = h3;
    h[8] = h8;
    h[9] = h9;
  }
  struct gkyl_array *hamil_d = mkarr(true, vbasis.num_basis, vrng.volume);
  gkyl_array_copy(hamil_d, hamil_h);

  struct gkyl_array *qmem_h = mkarr(false, 8 * cbasis.num_basis, crng_ext.volume);
  gkyl_array_clear(qmem_h, 0.0);
  gkyl_range_iter_init(&it, &crng_ext);
  while (gkyl_range_iter_next(&it)) {
    double *q = (double *)gkyl_array_fetch(qmem_h, gkyl_range_idx(&crng_ext, it.idx));
    q[0] = q_e; // Ex
    q[32] = q_bn; // By (b_neg for dir=0)
    q[40] = q_bp; // Bz (b_pos for dir=0)
  }
  struct gkyl_array *qmem_d = mkarr(true, 8 * cbasis.num_basis, crng_ext.volume);
  gkyl_array_copy(qmem_d, qmem_h);

  struct gkyl_array *fin_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
  fill_random_array(fin_h, seed, 1.0);
  struct gkyl_array *fin_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  gkyl_array_copy(fin_d, fin_h);

  int zf[2 * GKYL_MAX_DIM] = {0};
  zf[0] = zf[1] = zf[5] = zf[6] = 1; // Zero-flux on all conf boundaries -> exact 0.0 conf CFL.
  zf[2] = zf[3] = zf[4] = zf[7] = zf[8] = zf[9] = 1;
  bool has_e = (colless2_d2u64(q_e) & 0x7fffffffffffffffULL) != 0ULL;
  bool has_b = ((colless2_d2u64(q_bp) & 0x7fffffffffffffffULL) != 0ULL) ||
               ((colless2_d2u64(q_bn) & 0x7fffffffffffffffULL) != 0ULL);
  struct gkyl_dg_vlasov_colless_2x3v_p2_inp inp = {
    .phase_grid = &pgrid,
    .conf_range = &crng,
    .vel_range = &vrng,
    .hamil_range = &vrng,
    .phase_range = &prng,
    .hamil = hamil_d,
    .qmem = qmem_d,
    .jacob_pos = pmap_d->jacob_pos,
    .jacob_vel = vmap_d->jacob_vel,
    .jacob_vel_surf = vmap_d->jacob_vel_surf,
    .skip_cell_thresh = 0.0,
    .has_E = has_e,
    .has_B = has_b,
    .overwrite_rhs = true,
    .overwrite_cflrate = true,
  };
  memcpy(inp.zero_flux_flags, zf, sizeof(zf));

  struct gkyl_array *vf_d = mkarr(true, vdim * 48, prng_ext.volume);
  struct gkyl_array *rhs_m1_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *cfl_m1_d = mkarr(true, 1, prng_ext.volume);
  struct gkyl_array *rhs_m2_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *cfl_m2_d = mkarr(true, 1, prng_ext.volume);
  gkyl_array_clear(vf_d, 0.0);
  gkyl_array_clear(rhs_m1_d, 0.0);
  gkyl_array_clear(cfl_m1_d, 0.0);
  gkyl_array_clear(rhs_m2_d, 0.0);
  gkyl_array_clear(cfl_m2_d, 0.0);

  gkyl_dg_vlasov_colless_2x3v_p2_vel_flux_surf_cu(&inp, fin_d, cfl_m1_d, vf_d);
  gkyl_dg_vlasov_colless_2x3v_p2_hyper_dg_cu(&inp, fin_d, vf_d, cfl_m1_d, rhs_m1_d);
  gkyl_dg_vlasov_colless_2x3v_p2_fused_advance_cu(&inp, fin_d, cfl_m2_d, rhs_m2_d, NULL);

  struct gkyl_array *rhs_m1_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *cfl_m1_h = mkarr(false, 1, prng_ext.volume);
  struct gkyl_array *rhs_m2_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *cfl_m2_h = mkarr(false, 1, prng_ext.volume);
  gkyl_array_copy(rhs_m1_h, rhs_m1_d);
  gkyl_array_copy(cfl_m1_h, cfl_m1_d);
  gkyl_array_copy(rhs_m2_h, rhs_m2_d);
  gkyl_array_copy(cfl_m2_h, cfl_m2_d);

  int checked = 0;
  gkyl_range_iter_init(&it, &prng);
  while (gkyl_range_iter_next(&it)) {
    if (it.idx[2] != 2) {
      continue;
    }
    long lin = gkyl_range_idx(&prng_ext, it.idx);
    double c_m1 = ((const double *)gkyl_array_cfetch(cfl_m1_h, lin))[0];
    double c_m2 = ((const double *)gkyl_array_cfetch(cfl_m2_h, lin))[0];
    uint64_t c1_bits = colless2_d2u64(c_m1);
    uint64_t c2_bits = colless2_d2u64(c_m2);
    TEST_CHECK(
      !colless2_is_ieee_nonfinite(c_m1) && !colless2_is_ieee_nonfinite(c_m2) && c_m1 > 0.0 &&
      c_m2 > 0.0 && (c1_bits & 0x7fffffffffffffffULL) != 0ULL &&
      (c2_bits & 0x7fffffffffffffffULL) != 0ULL
    );
    TEST_MSG(
      "%s: nonfinite/nonpos cfl c_m1=%.17g (0x%016llx) c_m2=%.17g (0x%016llx)", name, c_m1,
      (unsigned long long)c1_bits, c_m2, (unsigned long long)c2_bits
    );
    TEST_CHECK(c_m2 >= c_m1);
    TEST_MSG("%s: c_m2=%.17g underestimated quadrature c_m1=%.17g", name, c_m2, c_m1);
    if (min_cfl_strict_gt > 0.0) {
      TEST_CHECK(c_m2 > min_cfl_strict_gt);
      TEST_MSG("%s: c_m2=%.17g <= min_strict=%.17g", name, c_m2, min_cfl_strict_gt);
    }
    if (exact_cfl_bits != 0ULL) {
      TEST_CHECK(c2_bits == exact_cfl_bits && c1_bits == exact_cfl_bits);
      TEST_MSG(
        "%s: expected exact bits 0x%016llx, got c1=0x%016llx (%.17g) c2=0x%016llx (%.17g)", name,
        (unsigned long long)exact_cfl_bits, (unsigned long long)c1_bits, c_m1,
        (unsigned long long)c2_bits, c_m2
      );
    }
    double rel = (c_m2 - c_m1) / c_m1;
    if (expect_accept) {
      TEST_CHECK(c_m2 > c_m1 && rel >= 12.0 * DBL_EPSILON && rel <= 2.0e-14);
      TEST_MSG(
        "%s: expected accepted fast path (12*eps <= rel <= 2e-14), got c_m1=%.17g c_m2=%.17g "
        "rel=%.3e",
        name, c_m1, c_m2, rel
      );
    } else {
      TEST_CHECK(rel <= 4.0 * DBL_EPSILON);
      TEST_MSG(
        "%s: expected quadrature fallback (rel <= 4*eps), got c_m1=%.17g c_m2=%.17g rel=%.3e", name,
        c_m1, c_m2, rel
      );
    }
    ++checked;
  }
  TEST_CHECK(checked == 4);

  struct gkyl_unit_array_diff d_rhs = gkyl_unit_array_compare(rhs_m1_h, rhs_m2_h, &prng_ext, &prng);
  TEST_CHECK(gkyl_unit_array_diff_ok(&d_rhs, rhs_tol));
  TEST_MSG(
    "%s rhs M2 vs M1: rel_l2=%.3e max_abs=%.3e nonfin=%ld out=%ld", name, d_rhs.rel_l2,
    d_rhs.max_abs, d_rhs.nonfinite, d_rhs.changed_outside
  );

  gkyl_vlasov_position_map_release(pmap_d);
  gkyl_vlasov_velocity_map_release(vmap_h);
  gkyl_vlasov_velocity_map_release(vmap_d);
  gkyl_array_release(hamil_h);
  gkyl_array_release(gamma_h);
  gkyl_array_release(hamil_d);
  gkyl_array_release(qmem_h);
  gkyl_array_release(qmem_d);
  gkyl_array_release(fin_h);
  gkyl_array_release(fin_d);
  gkyl_array_release(vf_d);
  gkyl_array_release(rhs_m1_d);
  gkyl_array_release(cfl_m1_d);
  gkyl_array_release(rhs_m2_d);
  gkyl_array_release(cfl_m2_d);
  gkyl_array_release(rhs_m1_h);
  gkyl_array_release(cfl_m1_h);
  gkyl_array_release(rhs_m2_h);
  gkyl_array_release(cfl_m2_h);
}

// Verify AUDIT.md Finding 4 subnormal/underflow & near-overflow domain guards on const_sign:
//  (1) Codex's exact subnormal witness (11z, 7z, -83z) -> exact 280z (not buggy 278z),
//  (2) #256 huge-B * subnormal-v witness escaping an a_scale-only guard -> quadrature (no sign flip),
//  (3) exact 1-ULP boundaries around a_scale in [2^-960, 2^960], |bp| <= 2^960, v_p_scale <= 2^960.
static void
test_t4_const_sign_subnormal_domain_guard(void)
{
  // Clear host FTZ/DAZ (installed by GCC crtfastmath.o under -ffast-math) for the duration of
  // this subnormal & exact-boundary test, and verify subnormal arithmetic is genuinely live.
  const uint64_t fp_ctrl_saved = colless2_host_ftz_daz_disable();
  const double z = colless2_u642d(1ULL); // 2^-1074
  {
    volatile double zv = z;
    TEST_CHECK(colless2_d2u64(zv) == 1ULL && zv > 0.0 && colless2_strict_mul(2.0, zv) > zv);
  }
  const double c0 = 0.70710678118654752440;
  const double gl4_xmax = 0.861136311594052573;

  // (1) Codex exact subnormal witness: (E, Bp, Bn) = (11z, 7z, -83z),
  //     (vp_mid, vn_mid, vp_lin, vn_lin) = (-0.625, -1.25, 0.875, 0.125), cfl_scale = 2.5.
  {
    const double q_e = colless2_u642d(22ULL);
    const double q_bp = colless2_u642d(14ULL);
    const double q_bn = colless2_u642d((1ULL << 63) | 166ULL);
    const double e_ev = colless2_strict_mul(c0, colless2_strict_mul(c0, q_e));
    const double bp_ev = colless2_strict_mul(c0, colless2_strict_mul(c0, q_bp));
    const double bn_ev = colless2_strict_mul(c0, colless2_strict_mul(c0, q_bn));
    TEST_CHECK(
      colless2_d2u64(e_ev) == 11ULL && colless2_d2u64(bp_ev) == 7ULL &&
      colless2_d2u64(bn_ev) == ((1ULL << 63) | 83ULL)
    );

    // Precondition: unguarded shortcut gave mid=-97z, rad=14z, margin=0, peak=111z -> 278z < 280z.
    const double a_mid =
      colless2_strict_fma(bp_ev, -0.625, colless2_strict_fma(-bn_ev, -1.25, e_ev));
    const double a_rad = colless2_strict_mul(
      gl4_xmax, colless2_strict_add(
                  fabs(colless2_strict_mul(bp_ev, 0.875)), fabs(colless2_strict_mul(bn_ev, 0.125))
                )
    );
    const double a_scale = colless2_strict_add(
      colless2_strict_add(
        colless2_strict_add(fabs(e_ev), fabs(colless2_strict_mul(bp_ev, -0.625))),
        fabs(colless2_strict_mul(bn_ev, -1.25))
      ),
      a_rad
    );
    const double a_margin = colless2_strict_mul(16.0 * DBL_EPSILON, a_scale);
    const double a_peak = colless2_strict_add(fabs(a_mid), a_rad);
    TEST_CHECK(
      colless2_d2u64(a_mid) == ((1ULL << 63) | 97ULL) && colless2_d2u64(a_rad) == 14ULL &&
      colless2_d2u64(a_margin) == 0ULL
    );
    TEST_CHECK(
      colless2_d2u64(a_peak) == 111ULL && colless2_d2u64(colless2_strict_mul(2.5, a_peak)) == 278ULL
    );

    run_isolated_vx_domain_case(
      "codex_subnormal_witness", 2.0, 2.0, 2.0, q_e, q_bp, q_bn, -0x1.0547666079ba7p+0,
      -0x1.0547666079ba7p+1, 0x1.79c969d54553cp-2, 0x1.afc19d8606169p-5, false, false, 280ULL,
      colless2_u642d(278ULL), 1.0e-12, 8201ULL
    );
  }

  // (2) #256 huge-B * subnormal-v_lin witness (a_scale in [2^-960, 2^960], but v_p_scale = z < 2^-960):
  //     Without v_scale_ok, shortcut accepts const_sign=+1, underestimates CFL by 7.3%, and flips
  //     the upwind sign at x = -x_max (causing O(1) RHS error when vx = vz = 0).
  {
    const double bp_target = ldexp(1.0, 150);
    const double e_target = 0.9 * ldexp(1.0, -924);
    const double q_e = 2.0 * e_target;
    const double q_bp = 2.0 * bp_target;
    const double e_ev = colless2_strict_mul(c0, colless2_strict_mul(c0, q_e));
    const double bp_ev = colless2_strict_mul(c0, colless2_strict_mul(c0, q_bp));
    const double a_rad = colless2_strict_mul(gl4_xmax, fabs(colless2_strict_mul(bp_ev, z)));
    const double a_scale = colless2_strict_add(fabs(e_ev), a_rad);
    const double a_margin = colless2_strict_mul(16.0 * DBL_EPSILON, a_scale);
    const double a_peak = colless2_strict_add(fabs(e_ev), a_rad);
    TEST_CHECK(a_scale >= 0x1p-960 && a_scale <= 0x1p960);
    TEST_CHECK(
      (colless2_strict_add(e_ev, -a_rad) > a_margin) &&
      (a_margin <= colless2_strict_mul(1.0e-12, a_peak))
    );

    // dvy = 4.0 (rdx = 0.5), h[8] = z -> v_p_lin = 0.5 * (3*sqrt(5/8) * z) = z exact.
    // Note: subnormal h[8] = z has only 1 bit of mantissa, so M2 modal B_vol (dh_quad * z = 1z)
    // vs M1 GL4 B_vol (2.3717 * x_q * z = {1z, 2z}) differs by ~29% in B_vol; here we assert
    // exact quadrature CFL parity (rel <= 4*eps, strictly > the 7.3%-low shortcut bound) + finite
    // RHS with natural vx Hamiltonian (zero_vx_hamil = false -> O(2^150) B_vol matches to <= 1e-12).
    run_isolated_vx_domain_case(
      "huge_b_subnormal_v_witness", 4.0, 2.0, 1.0e300, q_e, q_bp, 0.0, 0.0, 0.0, z, 0.0, false,
      false, 0ULL, colless2_strict_mul(2.5, colless2_strict_add(a_peak, a_margin)), 1.0e-12, 8202ULL
    );
  }

  // (3a) Raw-input E=200 safe-band lower boundary: |E| = 0.5*q_e < 2^-200 (exp = -201) -> fall back.
  {
    const double q_e = 0x1.fffffffffffffp-200;
    const double e_ev = colless2_strict_mul(0.5, q_e);
    TEST_CHECK(e_ev < 0x1p-200 && e_ev >= 0.5 * 0x1p-200);
    run_isolated_vx_domain_case(
      "e_below_2m200", 2.0, 2.0, 2.0, q_e, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, true, false, 0ULL, 0.0,
      1.0e-12, 8203ULL
    );
  }

  // (3b) Raw-input E=200 safe-band exact lower bound: |E| = 0.5*q_e = 2^-200 (exp = -200) -> accept.
  {
    const double q_e = 0x1.0000000000000p-199;
    const double e_ev = colless2_strict_mul(0.5, q_e);
    TEST_CHECK(e_ev == 0x1p-200);
    run_isolated_vx_domain_case(
      "e_at_2m200", 2.0, 2.0, 2.0, q_e, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, true, true, 0ULL, 0.0,
      1.0e-12, 8204ULL
    );
  }

  // (3c) Raw-input E=200 safe-band upper bound: |E| = 0.5*q_e = 0x1.fffffffffffffp+200 -> accept.
  {
    const double q_e = 0x1.fffffffffffffp+201;
    const double e_ev = colless2_strict_mul(0.5, q_e);
    TEST_CHECK(e_ev < 0x1p201 && e_ev >= 0x1p200);
    run_isolated_vx_domain_case(
      "e_at_max_exp_p200", 2.0, 2.0, 2.0, q_e, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, true, true, 0ULL, 0.0,
      1.0e-12, 8205ULL
    );
  }

  // (3d) Raw-input E=200 safe-band overflow boundary: |E| = 0.5*q_e = 2^201 (exp = +201) -> fall back.
  {
    const double q_e = 0x1.0000000000000p+202;
    const double e_ev = colless2_strict_mul(0.5, q_e);
    TEST_CHECK(e_ev == 0x1p201);
    run_isolated_vx_domain_case(
      "e_at_2p201", 2.0, 2.0, 2.0, q_e, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, true, false, 0ULL, 0.0,
      1.0e-12, 8206ULL
    );
  }

  // (3e) |bp| >= 2^201 with normal a_scale (~2^11) -> MUST fall back via raw-input safe band.
  {
    const double q_bp = 0x1.0000000000000p+202;
    const double bp_ev = colless2_strict_mul(c0, colless2_strict_mul(c0, q_bp));
    TEST_CHECK(bp_ev >= 0x1p201);
    run_isolated_vx_domain_case(
      "bp_above_2p201_normal_ascale", 2.0, 2.0, 2.0, 0.0, q_bp, 0.0, -0x1.0547666079ba7p-190, 0.0,
      0.0, 0.0, true, false, 0ULL, 0.0, 1.0e-12, 8207ULL
    );
  }

  // (3f) |h[2]| >= 2^201 with normal a_scale (~2^11) -> MUST fall back via raw-input safe band.
  {
    const double q_bp = 0x1.0000000000000p-190;
    run_isolated_vx_domain_case(
      "h2_above_2p201_normal_ascale", 2.0, 2.0, 1.0e300, 0.0, q_bp, 0.0, -0x1.0547666079ba7p+201,
      0.0, 0.0, 0.0, true, false, 0ULL, 0.0, 1.0e-12, 8208ULL
    );
  }

  // (3g) rdx_p = 2/dvy = 2^201 with normal v_p_mid and normal a_scale -> MUST fall back.
  {
    run_isolated_vx_domain_case(
      "rdxp_at_2p201_normal_ascale", 0x1.0p-200, 2.0, 1.0e300, 0.0, 2.0, 0.0, 0x1.0p-195, 0.0, 0.0,
      0.0, true, false, 0ULL, 0.0, 1.0e-12, 8209ULL
    );
  }

  // (4) Stock-6c158d7d4 Finding 3 (3A & 3B) + FOLLOWUP.md exponent-order counterexamples:
  //     Compare stock CPU gkyl_dg_vlasov_vel_flux_surf_advance, M1 GPU, and M2 GPU directly.
  {
    struct {
      const char *name;
      double dvx;
      double dvy;
      double jvs_vx;
      double q_e;
      double q_bp;
      double h2;
      double h8;
      bool check_stock;
      bool check_rhs;
      bool expect_accept;
      double expected_cfl;
      uint64_t seed;
    } fw_cases[] = {
      // In-band E=200 acceptance: dx=2, j_min=2^200, E=0x1.ffffffffffffep+200 -> exact fast path!
      {"face_witness_inband_e200_accept", 2.0, 2.0, ldexp(1.0, 200), 0x1.ffffffffffffdp+201, 0.0,
       0.0, 0.0, true, true, true, 5.0, 8300ULL},
      // 3A (out-of-band): dx=2^501, j_min=2^600, E=2^960 -> fallback, exact 2.5*2^-140 (NOT 0.0!)
      {"face_witness_3a_cfl_jmin_2p960", ldexp(1.0, 501), 2.0, ldexp(1.0, 600),
       0x1.fffffffffffffp+960, 0.0, 0.0, 0.0, true, true, false, 2.5 * ldexp(1.0, -140), 8301ULL},
      // 3A (out-of-band): dx=2^501, j_min=2^600, E=nextafter(2^960,+Inf) -> fallback, 2.5*2^-140!
      {"face_witness_3a_cfl_jmin_fallback", ldexp(1.0, 501), 2.0, ldexp(1.0, 600),
       0x1.0000000000000p+961, 0.0, 0.0, 0.0, true, true, false, 2.5 * ldexp(1.0, -140), 8302ULL},
      // 3B (exact face_witness.py): dx[2]=1, dx[3]=2^1001, h[8]=8e307, q[40]=2^-99 -> finite!
      {"face_witness_3b_hamil_8e307", 1.0, ldexp(1.0, 1001), 1.0, 0.0, ldexp(1.0, -99), 0.0,
       8.0e307, true, true, false, 5.0 * 1.2028955618848314e-23, 8303ULL},
      // 3B-Bvol (O(1) B_vol + face): dx[2]=1, dx[3]=2^1001, h[8]=8e307, q[40]=2^-10 -> finite!
      {"face_witness_3b_bvol_8e307_normal_bz", 1.0, ldexp(1.0, 1001), 1.0, 0.0, ldexp(1.0, -10),
       0.0, 8.0e307, true, true, false, ldexp(5.0 * 1.2028955618848314e-23, 89), 8305ULL},
      // 3B-extreme (#292 M1+M2): dx[2]=1, dx[3]=2^1001, h[8]=1e308 (2.042*1e308 > DBL_MAX!) -> finite!
      {"face_witness_3b_hamil_1e308", 1.0, ldexp(1.0, 1001), 1.0, 0.0, ldexp(1.0, -99), 0.0,
       1.0e308, false, true, false, 5.0 * 1.5036194523560392e-23, 8304ULL},
      // FOLLOWUP.md Witness 1 (new_scaled_H_underflow): dx[3]=2^1001 (scp=2^-1000), h[8]=2^-75,
      // q[40]=2^151 (B=2^150), q[0]=1.8*2^-924 (E=0.9*2^-924). Old (scp*h)*C underflowed scp*h=0,
      // wrongly accepted const_sign=+1, and returned -52.6% CFL (1.5866e-278). Must fall back and
      // match stock exact sign flip & CFL 0x1.3p-922 = 3.3494817520929455e-278!
      {"followup_new_scaled_H_underflow", 2.0, ldexp(1.0, 1001), 1.0, 1.8 * ldexp(1.0, -924),
       ldexp(1.0, 151), 0.0, ldexp(1.0, -75), true, false, false, 0x1.3p-922, 8306ULL},
      // FOLLOWUP.md Witness 2 (new_scaled_H_overflow): dx[2]=2^101, dx[3]=1 (scp=2), h[2]=1e308,
      // q[40]=2 (B=1). Old (scp*h)*DH_LIN overflowed scp*h=2e308 -> +Inf and returned +Inf CFL.
      // Must fall back and match stock finite CFL 2.4153833697769012e+278 and finite M1/M2 RHS!
      {"followup_new_scaled_H_overflow", ldexp(1.0, 101), 1.0, 1.0, 0.0, 2.0, 1.0e308, 0.0, true,
       true, false, 2.4153833697769012e+278, 8307ULL}
    };

    const int cdim = 2, vdim = 3, pdim = 5;
    struct gkyl_basis cbasis, vbasis, pbasis;
    gkyl_cart_modal_serendip(&cbasis, cdim, 2);
    gkyl_cart_modal_serendip(&vbasis, vdim, 2);
    gkyl_cart_modal_serendip(&pbasis, pdim, 2);

    for (size_t ic = 0; ic < sizeof(fw_cases) / sizeof(fw_cases[0]); ++ic) {
      int cells[5] = {2, 2, 2, 1, 1};
      double plo[5] = {0.0, 0.0, -fw_cases[ic].dvx, -0.5 * fw_cases[ic].dvy, -1.0};
      double phi[5] = {4.0, 4.0, fw_cases[ic].dvx, 0.5 * fw_cases[ic].dvy, 1.0};
      int pghost[5] = {1, 1, 0, 0, 0};
      int cghost[2] = {1, 1};
      int vghost[3] = {0, 0, 0};

      struct gkyl_rect_grid cgrid, vgrid, pgrid;
      struct gkyl_range crng, crng_ext, vrng, vrng_ext, prng, prng_ext;
      gkyl_rect_grid_init(&cgrid, cdim, plo, phi, cells);
      gkyl_create_grid_ranges(&cgrid, cghost, &crng_ext, &crng);
      gkyl_rect_grid_init(&vgrid, vdim, plo + 2, phi + 2, cells + 2);
      gkyl_create_grid_ranges(&vgrid, vghost, &vrng_ext, &vrng);
      gkyl_rect_grid_init(&pgrid, pdim, plo, phi, cells);
      gkyl_create_grid_ranges(&pgrid, pghost, &prng_ext, &prng);

      struct gkyl_vlasov_position_map_inp pmap_inp[GKYL_MAX_CDIM] = {0};
      struct gkyl_vlasov_velocity_map_inp vmap_inp[GKYL_MAX_CDIM] = {0};
      struct gkyl_vlasov_position_map *pmap_h =
        gkyl_vlasov_position_map_new(&cgrid, &crng, &crng_ext, &cbasis, pmap_inp, false);
      struct gkyl_vlasov_position_map *pmap_d =
        gkyl_vlasov_position_map_new(&cgrid, &crng, &crng_ext, &cbasis, pmap_inp, true);
      struct gkyl_vlasov_velocity_map *vmap_h =
        gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_inp, false, false);
      struct gkyl_vlasov_velocity_map *vmap_d =
        gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_inp, false, true);

      // Override jacob_vel_surf[0] (vx face Jacobian) on both host & device maps for 3A tests.
      struct gkyl_range_iter it;
      if (fw_cases[ic].jvs_vx != 1.0) {
        gkyl_range_iter_init(&it, &vrng);
        while (gkyl_range_iter_next(&it)) {
          double *js =
            (double *)gkyl_array_fetch(vmap_h->jacob_vel_surf, gkyl_range_idx(&vrng, it.idx));
          js[0] = fw_cases[ic].jvs_vx;
        }
        gkyl_array_copy(vmap_d->jacob_vel_surf, vmap_h->jacob_vel_surf);
      }

      struct gkyl_array *hamil_h = mkarr(false, vbasis.num_basis, vrng.volume);
      gkyl_array_clear(hamil_h, 0.0);
      gkyl_range_iter_init(&it, &vrng);
      while (gkyl_range_iter_next(&it)) {
        double *h = (double *)gkyl_array_fetch(hamil_h, gkyl_range_idx(&vrng, it.idx));
        h[2] = fw_cases[ic].h2;
        h[8] = fw_cases[ic].h8;
      }
      struct gkyl_array *hamil_d = mkarr(true, vbasis.num_basis, vrng.volume);
      gkyl_array_copy(hamil_d, hamil_h);

      struct gkyl_array *qmem_h = mkarr(false, 8 * cbasis.num_basis, crng_ext.volume);
      gkyl_array_clear(qmem_h, 0.0);
      gkyl_range_iter_init(&it, &crng_ext);
      while (gkyl_range_iter_next(&it)) {
        double *q = (double *)gkyl_array_fetch(qmem_h, gkyl_range_idx(&crng_ext, it.idx));
        q[0] = fw_cases[ic].q_e;
        q[40] = fw_cases[ic].q_bp;
      }
      struct gkyl_array *qmem_d = mkarr(true, 8 * cbasis.num_basis, crng_ext.volume);
      gkyl_array_copy(qmem_d, qmem_h);

      struct gkyl_array *fin_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
      fill_random_array(fin_h, fw_cases[ic].seed, 1.0e-4);
      struct gkyl_array *fin_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
      gkyl_array_copy(fin_d, fin_h);

      bool has_e = (colless2_d2u64(fw_cases[ic].q_e) & 0x7fffffffffffffffULL) != 0ULL;
      bool has_b = (colless2_d2u64(fw_cases[ic].q_bp) & 0x7fffffffffffffffULL) != 0ULL;

      struct gkyl_array *cfl_stock_h = mkarr(false, 1, prng_ext.volume);
      struct gkyl_array *cfl_stock_gpu_h = mkarr(false, 1, prng_ext.volume);
      struct gkyl_array *vf_cpu = mkarr(false, vdim * 48, prng_ext.volume);
      gkyl_array_clear(cfl_stock_h, 0.0);
      gkyl_array_clear(cfl_stock_gpu_h, 0.0);
      gkyl_array_clear(vf_cpu, 0.0);
      if (fw_cases[ic].check_stock) {
        struct gkyl_dg_vlasov_vel_flux_surf_inp vf_inp_h = {
          .phase_grid = &pgrid,
          .conf_basis = &cbasis,
          .phase_basis = &pbasis,
          .vel_map = vmap_h,
          .pos_map = pmap_h,
          .hamil_range = &vrng,
          .skip_cell_thresh = 0.0,
          .model_id = GKYL_MODEL_DEFAULT,
          .hamil_id = GKYL_HAMIL_VEL_SPARSE,
          .has_E = has_e,
          .has_phi = false,
          .has_B = has_b,
          .has_rad = false,
          .use_lo = false,
          .use_gpu = false,
        };
        struct gkyl_dg_vlasov_vel_flux_surf *vf_up_h = gkyl_dg_vlasov_vel_flux_surf_inew(&vf_inp_h);
        struct gkyl_array *ptens_h = mkarr(false, cbasis.num_basis * 18, crng_ext.volume);
        gkyl_array_clear(ptens_h, 0.0);
        gkyl_dg_vlasov_vel_flux_surf_advance(
          vf_up_h, &crng, &prng, ptens_h, hamil_h, qmem_h, NULL, NULL, fin_h, cfl_stock_h, vf_cpu
        );
        gkyl_dg_vlasov_vel_flux_surf_release(vf_up_h);
        gkyl_array_release(ptens_h);

        // Also run stock GPU vel_flux_surf (under host -ffast-math, GCC may reassociate stock
        // CPU's 2.5*dv10*alpha_max as (2.5*alpha_max)*dv10 -> +Inf on new_scaled_H_overflow).
        struct gkyl_dg_vlasov_vel_flux_surf_inp vf_inp_d = vf_inp_h;
        vf_inp_d.vel_map = vmap_d;
        vf_inp_d.pos_map = pmap_d;
        vf_inp_d.use_gpu = true;
        struct gkyl_dg_vlasov_vel_flux_surf *vf_up_d = gkyl_dg_vlasov_vel_flux_surf_inew(&vf_inp_d);
        struct gkyl_array *ptens_d = mkarr(true, cbasis.num_basis * 18, crng_ext.volume);
        struct gkyl_array *cfl_stock_d = mkarr(true, 1, prng_ext.volume);
        struct gkyl_array *vf_stock_d = mkarr(true, vdim * 48, prng_ext.volume);
        gkyl_array_clear(ptens_d, 0.0);
        gkyl_array_clear(cfl_stock_d, 0.0);
        gkyl_array_clear(vf_stock_d, 0.0);
        gkyl_dg_vlasov_vel_flux_surf_advance(
          vf_up_d, &crng, &prng, ptens_d, hamil_d, qmem_d, NULL, NULL, fin_d, cfl_stock_d,
          vf_stock_d
        );
        gkyl_array_copy(cfl_stock_gpu_h, cfl_stock_d);
        gkyl_dg_vlasov_vel_flux_surf_release(vf_up_d);
        gkyl_array_release(ptens_d);
        gkyl_array_release(cfl_stock_d);
        gkyl_array_release(vf_stock_d);
      }

      int zf[2 * GKYL_MAX_DIM] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
      struct gkyl_dg_vlasov_colless_2x3v_p2_inp inp = {
        .phase_grid = &pgrid,
        .conf_range = &crng,
        .vel_range = &vrng,
        .hamil_range = &vrng,
        .phase_range = &prng,
        .hamil = hamil_d,
        .qmem = qmem_d,
        .jacob_pos = pmap_d->jacob_pos,
        .jacob_vel = vmap_d->jacob_vel,
        .jacob_vel_surf = vmap_d->jacob_vel_surf,
        .skip_cell_thresh = 0.0,
        .has_E = has_e,
        .has_B = has_b,
        .overwrite_rhs = true,
        .overwrite_cflrate = true,
      };
      memcpy(inp.zero_flux_flags, zf, sizeof(zf));

      struct gkyl_array *vf_d = mkarr(true, vdim * 48, prng_ext.volume);
      struct gkyl_array *rhs_m1_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
      struct gkyl_array *cfl_m1_d = mkarr(true, 1, prng_ext.volume);
      struct gkyl_array *rhs_m2_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
      struct gkyl_array *cfl_m2_d = mkarr(true, 1, prng_ext.volume);
      gkyl_array_clear(vf_d, 0.0);
      gkyl_array_clear(rhs_m1_d, 0.0);
      gkyl_array_clear(cfl_m1_d, 0.0);
      gkyl_array_clear(rhs_m2_d, 0.0);
      gkyl_array_clear(cfl_m2_d, 0.0);

      gkyl_dg_vlasov_colless_2x3v_p2_vel_flux_surf_cu(&inp, fin_d, cfl_m1_d, vf_d);
      gkyl_dg_vlasov_colless_2x3v_p2_hyper_dg_cu(&inp, fin_d, vf_d, cfl_m1_d, rhs_m1_d);
      gkyl_dg_vlasov_colless_2x3v_p2_fused_advance_cu(&inp, fin_d, cfl_m2_d, rhs_m2_d, NULL);

      struct gkyl_array *rhs_m1_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
      struct gkyl_array *cfl_m1_h = mkarr(false, 1, prng_ext.volume);
      struct gkyl_array *rhs_m2_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
      struct gkyl_array *cfl_m2_h = mkarr(false, 1, prng_ext.volume);
      gkyl_array_copy(rhs_m1_h, rhs_m1_d);
      gkyl_array_copy(cfl_m1_h, cfl_m1_d);
      gkyl_array_copy(rhs_m2_h, rhs_m2_d);
      gkyl_array_copy(cfl_m2_h, cfl_m2_d);

      int checked = 0;
      gkyl_range_iter_init(&it, &prng);
      while (gkyl_range_iter_next(&it)) {
        if (it.idx[2] != 2) {
          continue;
        }
        long lin = gkyl_range_idx(&prng_ext, it.idx);
        double c_m1 = ((const double *)gkyl_array_cfetch(cfl_m1_h, lin))[0];
        double c_m2 = ((const double *)gkyl_array_cfetch(cfl_m2_h, lin))[0];
        TEST_CHECK(
          !colless2_is_ieee_nonfinite(c_m1) && !colless2_is_ieee_nonfinite(c_m2) && c_m1 > 0.0 &&
          c_m2 > 0.0
        );
        TEST_MSG("%s: nonfinite/nonpos cfl c_m1=%.17g c_m2=%.17g", fw_cases[ic].name, c_m1, c_m2);
        double rel_exp = fabs(c_m2 - fw_cases[ic].expected_cfl) / fw_cases[ic].expected_cfl;
        TEST_CHECK(rel_exp <= 1.0e-12);
        TEST_MSG(
          "%s: c_m2=%.17g vs expected=%.17g (rel=%.3e)", fw_cases[ic].name, c_m2,
          fw_cases[ic].expected_cfl, rel_exp
        );
        double rel_m1 = (c_m2 - c_m1) / c_m1;
        TEST_CHECK(c_m2 >= c_m1);
        if (fw_cases[ic].expect_accept) {
          TEST_CHECK(rel_m1 >= 12.0 * DBL_EPSILON && rel_m1 <= 2.0e-14);
        } else {
          TEST_CHECK(fabs(rel_m1) <= 1.0e-12);
        }
        if (fw_cases[ic].check_stock) {
          double c_st_gpu = ((const double *)gkyl_array_cfetch(cfl_stock_gpu_h, lin))[0];
          double rel_st_gpu = fabs(c_m2 - c_st_gpu) / c_st_gpu;
          TEST_CHECK(
            !colless2_is_ieee_nonfinite(c_st_gpu) && c_st_gpu > 0.0 && rel_st_gpu <= 1.0e-12
          );
          TEST_MSG(
            "%s: c_m2=%.17g vs stock_gpu=%.17g (rel=%.3e)", fw_cases[ic].name, c_m2, c_st_gpu,
            rel_st_gpu
          );
          double c_st = ((const double *)gkyl_array_cfetch(cfl_stock_h, lin))[0];
          // Under host -ffast-math, GCC may reassociate stock CPU's 2.5*dv10*alpha_max on
          // new_scaled_H_overflow (alpha_max=1.2247e308 > DBL_MAX/2.5); strict-FP stays finite.
          if (!colless2_is_ieee_nonfinite(c_st)) {
            double rel_st = fabs(c_m2 - c_st) / c_st;
            TEST_CHECK(c_st > 0.0 && rel_st <= 1.0e-12);
            TEST_MSG(
              "%s: c_m2=%.17g vs stock_cpu=%.17g (rel=%.3e)", fw_cases[ic].name, c_m2, c_st, rel_st
            );
          } else {
#ifdef GKYL_FP_CONTRACT_OFF
            TEST_CHECK(false);
            TEST_MSG("%s: unexpected nonfinite stock_cpu under strict FP", fw_cases[ic].name);
#else
            TEST_CHECK(fw_cases[ic].h2 >= 1.0e308);
#endif
          }
        }
        ++checked;
      }
      TEST_CHECK(checked == 4);

      if (fw_cases[ic].check_stock) {
        struct gkyl_array *vf_m1_h = mkarr(false, vdim * 48, prng_ext.volume);
        gkyl_array_copy(vf_m1_h, vf_d);
        struct gkyl_unit_array_diff d_vf =
          gkyl_unit_array_compare(vf_cpu, vf_m1_h, &prng_ext, &prng);
        TEST_CHECK(gkyl_unit_array_diff_ok(&d_vf, 1.0e-12));
        TEST_MSG(
          "%s vel_flux_surf M1 vs stock CPU: rel_l2=%.3e max_abs=%.3e nonfin=%ld out=%ld",
          fw_cases[ic].name, d_vf.rel_l2, d_vf.max_abs, d_vf.nonfinite, d_vf.changed_outside
        );
        gkyl_array_release(vf_m1_h);
      }
      if (fw_cases[ic].check_rhs) {
        struct gkyl_unit_array_diff d_rhs =
          gkyl_unit_array_compare(rhs_m1_h, rhs_m2_h, &prng_ext, &prng);
        TEST_CHECK(gkyl_unit_array_diff_ok(&d_rhs, 1.0e-12));
        TEST_MSG(
          "%s rhs M2 vs M1: rel_l2=%.3e max_abs=%.3e nonfin=%ld out=%ld", fw_cases[ic].name,
          d_rhs.rel_l2, d_rhs.max_abs, d_rhs.nonfinite, d_rhs.changed_outside
        );
      } else {
        struct gkyl_unit_array_diff d_rhs =
          gkyl_unit_array_compare(rhs_m1_h, rhs_m2_h, &prng_ext, &prng);
        TEST_CHECK(d_rhs.nonfinite == 0 && d_rhs.changed_outside == 0);
        TEST_MSG(
          "%s rhs finiteness: nonfin=%ld out=%ld", fw_cases[ic].name, d_rhs.nonfinite,
          d_rhs.changed_outside
        );
      }

      gkyl_vlasov_position_map_release(pmap_h);
      gkyl_vlasov_position_map_release(pmap_d);
      gkyl_vlasov_velocity_map_release(vmap_h);
      gkyl_vlasov_velocity_map_release(vmap_d);
      gkyl_array_release(hamil_h);
      gkyl_array_release(hamil_d);
      gkyl_array_release(qmem_h);
      gkyl_array_release(qmem_d);
      gkyl_array_release(fin_h);
      gkyl_array_release(fin_d);
      gkyl_array_release(cfl_stock_h);
      gkyl_array_release(cfl_stock_gpu_h);
      gkyl_array_release(vf_cpu);
      gkyl_array_release(vf_d);
      gkyl_array_release(rhs_m1_d);
      gkyl_array_release(cfl_m1_d);
      gkyl_array_release(rhs_m2_d);
      gkyl_array_release(cfl_m2_d);
      gkyl_array_release(rhs_m1_h);
      gkyl_array_release(cfl_m1_h);
      gkyl_array_release(rhs_m2_h);
      gkyl_array_release(cfl_m2_h);
    }
  }

  colless2_host_ftz_daz_restore(fp_ctrl_saved);
}

static void
test_t4_modal_dmma_edge_cases(void)
{
  const struct colless2_case_cfg cases[] = {
    {
      .name = "t4_const_sign_guide_em",
      .cells = {4, 3, 4, 4, 4},
      .pattern = PAT_CONST_SIGN_GUIDE,
      .amp = 1.0,
      .has_E = true,
      .has_B = true,
      .conf_zf = {0, 0, 0, 0},
      .init_nonzero_rhs = false,
      .overwrite_rhs = true,
      .overwrite_cflrate = true,
      .use_packed_ranges = false,
      .skip_cell_thresh = 0.0,
      .test_m1i = true,
      .seed = 8001,
    },
    {
      .name = "t4_mixed_sign_all_dirs",
      .cells = {4, 3, 4, 4, 4},
      .pattern = PAT_MIXED_SIGN_ALL_DIRS,
      .amp = 1.0,
      .has_E = true,
      .has_B = true,
      .conf_zf = {0, 0, 0, 0},
      .init_nonzero_rhs = true,
      .overwrite_rhs = false,
      .overwrite_cflrate = false,
      .use_packed_ranges = false,
      .skip_cell_thresh = 0.0,
      .test_m1i = false,
      .seed = 8002,
    },
    {
      .name = "t4_dir1_vy_cross_only",
      .cells = {3, 4, 4, 4, 4},
      .pattern = PAT_DIR1_VY_CROSS_ONLY,
      .amp = 1.0,
      .has_E = false,
      .has_B = true,
      .conf_zf = {0, 0, 0, 0},
      .init_nonzero_rhs = false,
      .overwrite_rhs = true,
      .overwrite_cflrate = true,
      .use_packed_ranges = false,
      .skip_cell_thresh = 0.0,
      .test_m1i = false,
      .seed = 8003,
    },
    {
      .name = "t4_outgoing_fext_with_skip_thresh",
      .cells = {3, 3, 4, 4, 4},
      .pattern = PAT_OUTGOING_SKIP_THRESH,
      .amp = 1.0,
      .has_E = true,
      .has_B = true,
      .conf_zf = {1, 0, 0, 1},
      .init_nonzero_rhs = true,
      .overwrite_rhs = false,
      .overwrite_cflrate = false,
      .use_packed_ranges = false,
      .skip_cell_thresh = 0.25,
      .test_m1i = false,
      .seed = 8004,
    },
    {
      .name = "t4_skip_thresh_1ulp_boundary",
      .cells = {3, 3, 4, 4, 4},
      .pattern = PAT_SKIP_THRESH_1ULP_BOUNDARY,
      .amp = 1.0,
      .has_E = true,
      .has_B = true,
      .conf_zf = {0, 0, 0, 0},
      .init_nonzero_rhs = true,
      .overwrite_rhs = false,
      .overwrite_cflrate = false,
      .use_packed_ranges = false,
      .skip_cell_thresh = 0.25,
      .test_m1i = false,
      .seed = 8005,
    },
    {
      .name = "t4_strong_eb_cancel_margin",
      .cells = {3, 3, 4, 4, 4},
      .pattern = PAT_STRONG_EB_CANCEL,
      .amp = 1.0,
      .has_E = true,
      .has_B = true,
      .conf_zf = {0, 0, 0, 0},
      .init_nonzero_rhs = false,
      .overwrite_rhs = true,
      .overwrite_cflrate = true,
      .use_packed_ranges = false,
      .skip_cell_thresh = 0.0,
      .test_m1i = false,
      .seed = 8006,
    },
  };
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
    bool run_m1 =
      (cases[i].pattern == PAT_SKIP_THRESH_1ULP_BOUNDARY || cases[i].pattern == PAT_STRONG_EB_CANCEL
      );
    run_parity_case(&cases[i], run_m1, true);
  }

  // Nonfinite E/B propagation checks: +Inf in Ey[5], -Inf in Bx[6], qNaN in Ez[3], qNaN in Bz[7].
  run_nonfinite_eb_case("t4_pos_inf_Ey5", 8 + 5, colless2_ieee_inf(false));
  run_nonfinite_eb_case("t4_neg_inf_Bx6", 24 + 6, colless2_ieee_inf(true));
  run_nonfinite_eb_case("t4_qnan_Ez3", 16 + 3, colless2_ieee_qnan());
  run_nonfinite_eb_case("t4_qnan_Bz7", 40 + 7, colless2_ieee_qnan());

  // Conservative & accurate const_sign CFL rate tests (Codex 1e16 reproducer + accepted ~45x cancel).
  run_const_sign_cfl_codex_reproducer_case();
  run_const_sign_cfl_accepted_cancel_case();
}

// Helper for NOV28_REVIEW.md reproducible arithmetic/sign GPU updater witnesses comparing
// M1 split and M2 fused directly against stock CPU and stock GPU updaters.
static void
run_nov28_witness_case(
  const char *name, const int cells[5], const double dx_in[5], const double qmem_cell[48],
  const double h_lin[3], const double h_quad[3], bool f_mode0_unit, bool check_stock_vfs,
  bool check_stock_rhs, bool allow_stock_gpu_hvol_inf, bool check_m1_m2_rhs,
  bool expect_cfl_fallback, double expected_cfl, double expected_rhs2, double expected_rhs3,
  double expected_rhs4, uint64_t seed
)
{
  const int cdim = 2, vdim = 3, pdim = 5;
  struct gkyl_basis cbasis, vbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 2);
  gkyl_cart_modal_serendip(&vbasis, vdim, 2);
  gkyl_cart_modal_serendip(&pbasis, pdim, 2);

  double plo[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
  double phi[5];
  for (int d = 0; d < 5; ++d) {
    phi[d] = (double)cells[d] * dx_in[d];
  }
  int pghost[5] = {1, 1, 0, 0, 0};
  int cghost[2] = {1, 1};
  int vghost[3] = {0, 0, 0};

  struct gkyl_rect_grid cgrid, vgrid, pgrid;
  struct gkyl_range crng, crng_ext, vrng, vrng_ext, prng, prng_ext;
  gkyl_rect_grid_init(&cgrid, cdim, plo, phi, cells);
  gkyl_create_grid_ranges(&cgrid, cghost, &crng_ext, &crng);
  gkyl_rect_grid_init(&vgrid, vdim, plo + 2, phi + 2, cells + 2);
  gkyl_create_grid_ranges(&vgrid, vghost, &vrng_ext, &vrng);
  gkyl_rect_grid_init(&pgrid, pdim, plo, phi, cells);
  gkyl_create_grid_ranges(&pgrid, pghost, &prng_ext, &prng);

  struct gkyl_vlasov_position_map_inp pmap_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_velocity_map_inp vmap_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_position_map *pmap_h =
    gkyl_vlasov_position_map_new(&cgrid, &crng, &crng_ext, &cbasis, pmap_inp, false);
  struct gkyl_vlasov_position_map *pmap_d =
    gkyl_vlasov_position_map_new(&cgrid, &crng, &crng_ext, &cbasis, pmap_inp, true);
  struct gkyl_vlasov_velocity_map *vmap_h =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_inp, false, false);
  struct gkyl_vlasov_velocity_map *vmap_d =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_inp, false, true);

  struct gkyl_array *hamil_h = mkarr(false, vbasis.num_basis, vrng.volume);
  gkyl_array_clear(hamil_h, 0.0);
  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, &vrng);
  while (gkyl_range_iter_next(&it)) {
    double *h = (double *)gkyl_array_fetch(hamil_h, gkyl_range_idx(&vrng, it.idx));
    for (int d = 0; d < 3; ++d) {
      h[1 + d] = h_lin[d];
      h[7 + d] = h_quad[d];
    }
  }
  struct gkyl_array *hamil_d = mkarr(true, vbasis.num_basis, vrng.volume);
  gkyl_array_copy(hamil_d, hamil_h);

  bool has_e = false, has_b = false;
  for (int i = 0; i < 24; ++i) {
    if ((colless2_d2u64(qmem_cell[i]) & 0x7fffffffffffffffULL) != 0ULL) {
      has_e = true;
    }
  }
  for (int i = 24; i < 48; ++i) {
    if ((colless2_d2u64(qmem_cell[i]) & 0x7fffffffffffffffULL) != 0ULL) {
      has_b = true;
    }
  }

  struct gkyl_array *qmem_h = mkarr(false, 8 * cbasis.num_basis, crng_ext.volume);
  gkyl_array_clear(qmem_h, 0.0);
  gkyl_range_iter_init(&it, &crng_ext);
  while (gkyl_range_iter_next(&it)) {
    double *q = (double *)gkyl_array_fetch(qmem_h, gkyl_range_idx(&crng_ext, it.idx));
    memcpy(q, qmem_cell, 48 * sizeof(double));
  }
  struct gkyl_array *qmem_d = mkarr(true, 8 * cbasis.num_basis, crng_ext.volume);
  gkyl_array_copy(qmem_d, qmem_h);

  struct gkyl_array *fin_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
  gkyl_array_clear(fin_h, 0.0);
  if (f_mode0_unit) {
    gkyl_range_iter_init(&it, &prng_ext);
    while (gkyl_range_iter_next(&it)) {
      double *f = (double *)gkyl_array_fetch(fin_h, gkyl_range_idx(&prng_ext, it.idx));
      f[0] = 1.0;
    }
  } else {
    fill_random_array(fin_h, seed, 1.0e-4);
  }
  struct gkyl_array *fin_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  gkyl_array_copy(fin_d, fin_h);

  int zf[2 * GKYL_MAX_DIM] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
  // Omit unit-extent double-zero-flux directions from stock gkyl_hyper_dg so stock does not
  // hit its known shape[d]==1 edge=-1 boundary_surf bug while M1/M2 still run full 5D.
  int stock_up_dirs[GKYL_MAX_DIM] = {0};
  int num_stock_up_dirs = 0;
  for (int d = 0; d < pdim; ++d) {
    if (!(cells[d] == 1 && zf[d] && zf[d + pdim])) {
      stock_up_dirs[num_stock_up_dirs++] = d;
    }
  }

  struct gkyl_array *vf_cpu = mkarr(false, vdim * 48, prng_ext.volume);
  struct gkyl_array *cfl_cpu = mkarr(false, 1, prng_ext.volume);
  struct gkyl_array *rhs_cpu = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *cfl_sgpu_h = mkarr(false, 1, prng_ext.volume);
  struct gkyl_array *rhs_sgpu_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
  gkyl_array_clear(vf_cpu, 0.0);
  gkyl_array_clear(cfl_cpu, 0.0);
  gkyl_array_clear(rhs_cpu, 0.0);
  gkyl_array_clear(cfl_sgpu_h, 0.0);
  gkyl_array_clear(rhs_sgpu_h, 0.0);

  if (check_stock_vfs || check_stock_rhs) {
    struct gkyl_array *ptens_h = mkarr(false, cbasis.num_basis * 18, crng_ext.volume);
    struct gkyl_array *ptens_d = mkarr(true, cbasis.num_basis * 18, crng_ext.volume);
    gkyl_array_clear(ptens_h, 0.0);
    gkyl_array_clear(ptens_d, 0.0);

    struct gkyl_dg_vlasov_vel_flux_surf_inp vf_inp_h = {
      .phase_grid = &pgrid,
      .conf_basis = &cbasis,
      .phase_basis = &pbasis,
      .vel_map = vmap_h,
      .pos_map = pmap_h,
      .hamil_range = &vrng,
      .skip_cell_thresh = 0.0,
      .model_id = GKYL_MODEL_DEFAULT,
      .hamil_id = GKYL_HAMIL_VEL_SPARSE,
      .has_E = has_e,
      .has_phi = false,
      .has_B = has_b,
      .has_rad = false,
      .use_lo = false,
      .use_gpu = false,
    };
    struct gkyl_dg_vlasov_vel_flux_surf_inp vf_inp_d = vf_inp_h;
    vf_inp_d.vel_map = vmap_d;
    vf_inp_d.pos_map = pmap_d;
    vf_inp_d.use_gpu = true;

    struct gkyl_dg_vlasov_vel_flux_surf *vf_up_h = gkyl_dg_vlasov_vel_flux_surf_inew(&vf_inp_h);
    struct gkyl_dg_vlasov_vel_flux_surf *vf_up_d = gkyl_dg_vlasov_vel_flux_surf_inew(&vf_inp_d);
    struct gkyl_array *vf_sgpu_d = mkarr(true, vdim * 48, prng_ext.volume);
    struct gkyl_array *cfl_sgpu_d = mkarr(true, 1, prng_ext.volume);
    struct gkyl_array *rhs_sgpu_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
    gkyl_array_clear(vf_sgpu_d, 0.0);
    gkyl_array_clear(cfl_sgpu_d, 0.0);
    gkyl_array_clear(rhs_sgpu_d, 0.0);

    gkyl_dg_vlasov_vel_flux_surf_advance(
      vf_up_h, &crng, &prng, ptens_h, hamil_h, qmem_h, NULL, NULL, fin_h, cfl_cpu, vf_cpu
    );
    gkyl_dg_vlasov_vel_flux_surf_advance(
      vf_up_d, &crng, &prng, ptens_d, hamil_d, qmem_d, NULL, NULL, fin_d, cfl_sgpu_d, vf_sgpu_d
    );

    if (check_stock_rhs) {
      struct gkyl_dg_vlasov_inp eqn_inp_h = {
        .conf_basis = &cbasis,
        .phase_basis = &pbasis,
        .conf_range = &crng,
        .hamil_range = &vrng,
        .phase_range = &prng,
        .vel_map = vmap_h,
        .pos_map = pmap_h,
        .skip_cell_thresh = 0.0,
        .model_id = GKYL_MODEL_DEFAULT,
        .hamil_id = GKYL_HAMIL_VEL_SPARSE,
        .has_E = has_e,
        .has_phi = false,
        .has_B = has_b,
        .has_rad = false,
        .poisson_tensor_conf = ptens_h,
        .hamil = hamil_h,
        .qmem = qmem_h,
        .pot_tot = NULL,
        .conf_flux_surf = NULL,
        .vel_flux_surf = vf_cpu,
        .f_no_J = NULL,
        .rad = NULL,
        .use_lo = false,
        .use_gpu = false,
      };
      struct gkyl_dg_vlasov_inp eqn_inp_d = eqn_inp_h;
      eqn_inp_d.vel_map = vmap_d;
      eqn_inp_d.pos_map = pmap_d;
      eqn_inp_d.poisson_tensor_conf = ptens_d;
      eqn_inp_d.hamil = hamil_d;
      eqn_inp_d.qmem = qmem_d;
      eqn_inp_d.vel_flux_surf = vf_sgpu_d;
      eqn_inp_d.use_gpu = true;

      struct gkyl_dg_eqn *eqn_h = gkyl_dg_vlasov_inew(&eqn_inp_h);
      struct gkyl_dg_eqn *eqn_d = gkyl_dg_vlasov_inew(&eqn_inp_d);
      struct gkyl_hyper_dg *hdg_h =
        gkyl_hyper_dg_new(&pgrid, &pbasis, eqn_h, num_stock_up_dirs, stock_up_dirs, zf, 1, false);
      struct gkyl_hyper_dg *hdg_d =
        gkyl_hyper_dg_new(&pgrid, &pbasis, eqn_d, num_stock_up_dirs, stock_up_dirs, zf, 1, true);
      gkyl_hyper_dg_advance(hdg_h, &prng, fin_h, cfl_cpu, rhs_cpu);
      gkyl_hyper_dg_advance(hdg_d, &prng, fin_d, cfl_sgpu_d, rhs_sgpu_d);
      gkyl_array_copy(rhs_sgpu_h, rhs_sgpu_d);
      gkyl_hyper_dg_release(hdg_h);
      gkyl_hyper_dg_release(hdg_d);
      gkyl_dg_eqn_release(eqn_h);
      gkyl_dg_eqn_release(eqn_d);
    }

    gkyl_array_copy(cfl_sgpu_h, cfl_sgpu_d);
    gkyl_dg_vlasov_vel_flux_surf_release(vf_up_h);
    gkyl_dg_vlasov_vel_flux_surf_release(vf_up_d);
    gkyl_array_release(vf_sgpu_d);
    gkyl_array_release(cfl_sgpu_d);
    gkyl_array_release(rhs_sgpu_d);
    gkyl_array_release(ptens_h);
    gkyl_array_release(ptens_d);
  }

  struct gkyl_dg_vlasov_colless_2x3v_p2_inp inp = {
    .phase_grid = &pgrid,
    .conf_range = &crng,
    .vel_range = &vrng,
    .hamil_range = &vrng,
    .phase_range = &prng,
    .hamil = hamil_d,
    .qmem = qmem_d,
    .jacob_pos = pmap_d->jacob_pos,
    .jacob_vel = vmap_d->jacob_vel,
    .jacob_vel_surf = vmap_d->jacob_vel_surf,
    .skip_cell_thresh = 0.0,
    .has_E = has_e,
    .has_B = has_b,
    .overwrite_rhs = true,
    .overwrite_cflrate = true,
  };
  memcpy(inp.zero_flux_flags, zf, sizeof(zf));

  struct gkyl_array *vf_d = mkarr(true, vdim * 48, prng_ext.volume);
  struct gkyl_array *rhs_m1_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *cfl_m1_d = mkarr(true, 1, prng_ext.volume);
  struct gkyl_array *rhs_m2_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *cfl_m2_d = mkarr(true, 1, prng_ext.volume);
  gkyl_array_clear(vf_d, 0.0);
  gkyl_array_clear(rhs_m1_d, 0.0);
  gkyl_array_clear(cfl_m1_d, 0.0);
  gkyl_array_clear(rhs_m2_d, 0.0);
  gkyl_array_clear(cfl_m2_d, 0.0);

  gkyl_dg_vlasov_colless_2x3v_p2_vel_flux_surf_cu(&inp, fin_d, cfl_m1_d, vf_d);
  gkyl_dg_vlasov_colless_2x3v_p2_hyper_dg_cu(&inp, fin_d, vf_d, cfl_m1_d, rhs_m1_d);
  gkyl_dg_vlasov_colless_2x3v_p2_fused_advance_cu(&inp, fin_d, cfl_m2_d, rhs_m2_d, NULL);

  struct gkyl_array *vf_m1_h = mkarr(false, vdim * 48, prng_ext.volume);
  struct gkyl_array *rhs_m1_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *cfl_m1_h = mkarr(false, 1, prng_ext.volume);
  struct gkyl_array *rhs_m2_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *cfl_m2_h = mkarr(false, 1, prng_ext.volume);
  gkyl_array_copy(vf_m1_h, vf_d);
  gkyl_array_copy(rhs_m1_h, rhs_m1_d);
  gkyl_array_copy(cfl_m1_h, cfl_m1_d);
  gkyl_array_copy(rhs_m2_h, rhs_m2_d);
  gkyl_array_copy(cfl_m2_h, cfl_m2_d);

  gkyl_range_iter_init(&it, &prng);
  while (gkyl_range_iter_next(&it)) {
    long lin = gkyl_range_idx(&prng_ext, it.idx);
    double c_m1 = ((const double *)gkyl_array_cfetch(cfl_m1_h, lin))[0];
    double c_m2 = ((const double *)gkyl_array_cfetch(cfl_m2_h, lin))[0];
    TEST_CHECK(!colless2_is_ieee_nonfinite(c_m1) && !colless2_is_ieee_nonfinite(c_m2));
    TEST_MSG("%s: nonfinite cfl c_m1=%.17g c_m2=%.17g", name, c_m1, c_m2);

    if (cells[2] > 1 && it.idx[2] == 2) {
      if (expected_cfl > 0.0) {
        double rel_e1 = fabs(c_m1 - expected_cfl) / expected_cfl;
        double rel_e2 = fabs(c_m2 - expected_cfl) / expected_cfl;
        TEST_CHECK(rel_e1 <= 1.0e-12 && rel_e2 <= 1.0e-12);
        TEST_MSG(
          "%s: cfl vs expected=%.17g got c_m1=%.17g (%.3e) c_m2=%.17g (%.3e)", name, expected_cfl,
          c_m1, rel_e1, c_m2, rel_e2
        );
      }
      if (expect_cfl_fallback) {
        TEST_CHECK(c_m1 > 0.0 && c_m2 > 0.0);
        double rel_fb = fabs(c_m2 - c_m1) / c_m1;
        TEST_CHECK(rel_fb <= 4.0 * DBL_EPSILON);
        TEST_MSG(
          "%s: expected const_sign rejection (rel <= 4*eps), got c_m1=%.17g c_m2=%.17g rel=%.3e",
          name, c_m1, c_m2, rel_fb
        );
      }
      if (check_stock_vfs) {
        double c_sg = ((const double *)gkyl_array_cfetch(cfl_sgpu_h, lin))[0];
        double rel_sg = fabs(c_m2 - c_sg) / fmax(fabs(c_sg), 1.0e-300);
        TEST_CHECK(!colless2_is_ieee_nonfinite(c_sg) && rel_sg <= 1.0e-12);
        TEST_MSG("%s: cfl vs stock_gpu=%.17g got c_m2=%.17g (rel=%.3e)", name, c_sg, c_m2, rel_sg);
        double c_sc = ((const double *)gkyl_array_cfetch(cfl_cpu, lin))[0];
        if (!colless2_is_ieee_nonfinite(c_sc)) {
          double rel_sc = fabs(c_m2 - c_sc) / fmax(fabs(c_sc), 1.0e-300);
          TEST_CHECK(rel_sc <= 1.0e-12);
          TEST_MSG("%s: cfl vs stock_cpu=%.17g got c_m2=%.17g (rel=%.3e)", name, c_sc, c_m2, rel_sc);
        }
      }
    }

    const double *r1 = (const double *)gkyl_array_cfetch(rhs_m1_h, lin);
    const double *r2 = (const double *)gkyl_array_cfetch(rhs_m2_h, lin);
    for (int m = 0; m < pbasis.num_basis; ++m) {
      TEST_CHECK(!colless2_is_ieee_nonfinite(r1[m]) && !colless2_is_ieee_nonfinite(r2[m]));
      TEST_MSG("%s: nonfinite rhs[%d] r1=%.17g r2=%.17g", name, m, r1[m], r2[m]);
    }
    if (expected_rhs2 != 0.0) {
      double rel1 = fabs(r1[2] - expected_rhs2) / fabs(expected_rhs2);
      double rel2 = fabs(r2[2] - expected_rhs2) / fabs(expected_rhs2);
      TEST_CHECK(rel1 <= 1.0e-12 && rel2 <= 1.0e-12);
      TEST_MSG(
        "%s: rhs[2] expected=%.17g got r1=%.17g (%.3e) r2=%.17g (%.3e)", name, expected_rhs2, r1[2],
        rel1, r2[2], rel2
      );
    }
    if (expected_rhs3 != 0.0) {
      double rel1 = fabs(r1[3] - expected_rhs3) / fabs(expected_rhs3);
      double rel2 = fabs(r2[3] - expected_rhs3) / fabs(expected_rhs3);
      TEST_CHECK(rel1 <= 1.0e-12 && rel2 <= 1.0e-12);
      TEST_MSG(
        "%s: rhs[3] expected=%.17g got r1=%.17g (%.3e) r2=%.17g (%.3e)", name, expected_rhs3, r1[3],
        rel1, r2[3], rel2
      );
    }
    if (expected_rhs4 != 0.0) {
      double rel1 = fabs(r1[4] - expected_rhs4) / fabs(expected_rhs4);
      double rel2 = fabs(r2[4] - expected_rhs4) / fabs(expected_rhs4);
      TEST_CHECK(rel1 <= 1.0e-12 && rel2 <= 1.0e-12);
      TEST_MSG(
        "%s: rhs[4] expected=%.17g got r1=%.17g (%.3e) r2=%.17g (%.3e)", name, expected_rhs4, r1[4],
        rel1, r2[4], rel2
      );
    }
  }

  if (check_stock_vfs) {
    struct gkyl_unit_array_diff d_vf = gkyl_unit_array_compare(vf_cpu, vf_m1_h, &prng_ext, &prng);
    TEST_CHECK(gkyl_unit_array_diff_ok(&d_vf, 1.0e-12));
    TEST_MSG(
      "%s vel_flux_surf M1 vs stock CPU: rel_l2=%.3e max_abs=%.3e nonfin=%ld out=%ld", name,
      d_vf.rel_l2, d_vf.max_abs, d_vf.nonfinite, d_vf.changed_outside
    );
  }
  if (check_m1_m2_rhs) {
    struct gkyl_unit_array_diff d_rhs =
      gkyl_unit_array_compare(rhs_m1_h, rhs_m2_h, &prng_ext, &prng);
    TEST_CHECK(gkyl_unit_array_diff_ok(&d_rhs, 1.0e-12));
    TEST_MSG(
      "%s rhs M2 vs M1: rel_l2=%.3e max_abs=%.3e nonfin=%ld out=%ld", name, d_rhs.rel_l2,
      d_rhs.max_abs, d_rhs.nonfinite, d_rhs.changed_outside
    );
  }
  if (check_stock_rhs) {
    struct gkyl_unit_array_diff d_cpu =
      gkyl_unit_array_compare(rhs_cpu, rhs_m2_h, &prng_ext, &prng);
    struct gkyl_unit_array_diff d_gpu =
      gkyl_unit_array_compare(rhs_sgpu_h, rhs_m2_h, &prng_ext, &prng);
    // In stock vlasov_hamil_vel_sparse_vol_2x3v_ser_p2.c:84, `(1.06*f[0]*h[2])*dv11*dx11`
    // overflows left-to-right on nvcc (and strict-FP CPU) when h[2]*dv11 > DBL_MAX even when
    // h[2]*dv11*dx11 is finite; GCC -ffast-math hoists dv11*dx11 first so FAST stock CPU stays
    // finite. When allow_stock_gpu_hvol_inf is set, require exact stock match whenever stock is
    // finite (always true on FAST stock CPU) while M1/M2 are also checked against exact rhs[2..3].
    if (!allow_stock_gpu_hvol_inf || d_cpu.nonfinite == 0) {
      TEST_CHECK(gkyl_unit_array_diff_ok(&d_cpu, 1.0e-12));
      TEST_MSG(
        "%s rhs M2 vs stock CPU: rel_l2=%.3e max_abs=%.3e nonfin=%ld out=%ld", name, d_cpu.rel_l2,
        d_cpu.max_abs, d_cpu.nonfinite, d_cpu.changed_outside
      );
    }
    if (!allow_stock_gpu_hvol_inf || d_gpu.nonfinite == 0) {
      TEST_CHECK(gkyl_unit_array_diff_ok(&d_gpu, 1.0e-12));
      TEST_MSG(
        "%s rhs M2 vs stock GPU: rel_l2=%.3e max_abs=%.3e nonfin=%ld out=%ld", name, d_gpu.rel_l2,
        d_gpu.max_abs, d_gpu.nonfinite, d_gpu.changed_outside
      );
    }
  }

  gkyl_vlasov_position_map_release(pmap_h);
  gkyl_vlasov_position_map_release(pmap_d);
  gkyl_vlasov_velocity_map_release(vmap_h);
  gkyl_vlasov_velocity_map_release(vmap_d);
  gkyl_array_release(hamil_h);
  gkyl_array_release(hamil_d);
  gkyl_array_release(qmem_h);
  gkyl_array_release(qmem_d);
  gkyl_array_release(fin_h);
  gkyl_array_release(fin_d);
  gkyl_array_release(vf_cpu);
  gkyl_array_release(cfl_cpu);
  gkyl_array_release(rhs_cpu);
  gkyl_array_release(cfl_sgpu_h);
  gkyl_array_release(rhs_sgpu_h);
  gkyl_array_release(vf_d);
  gkyl_array_release(rhs_m1_d);
  gkyl_array_release(cfl_m1_d);
  gkyl_array_release(rhs_m2_d);
  gkyl_array_release(cfl_m2_d);
  gkyl_array_release(vf_m1_h);
  gkyl_array_release(rhs_m1_h);
  gkyl_array_release(cfl_m1_h);
  gkyl_array_release(rhs_m2_h);
  gkyl_array_release(cfl_m2_h);
}

// Public GPU updater regression witnesses for M1 & M2 E_vol / B_vol exponent separation:
//   - two_modes (q0=q1=1.875*2^-600, f0=1.6e308, f1=5.5e307): verifies per-u f scaling prevents
//     pre-shift C_E @ f_c overflow and matches stock CPU vlasov_E_vol_2x3v_ser_p2 across all 112 modes.
//   - same_products control: shifts 2^-600 from q to f and verifies exact parity vs stock CPU/GPU.
//   - modal_span (q0=2^900, q1=2^-180, f0=1): verifies C_E / C_B midpoint/capped exponent preserves
//     both out[3] and out[7] matching stock CPU & GPU without underflowing the small co-present mode.
//   - large-f B_vol (small B ~ 2^-600, large f near DBL_MAX): verifies f scaling prevents C_B @ S_B
//     overflow across full stock CPU/GPU, direct stock Bx/Bz kernels, and M1/M2 parity.
//   - wide-span f (C7a/C7b/C7c): verifies per-velocity-mode f scaling (E_vol, M1) & band-peeled f
//     (M2 B_vol) preserve small independent velocity modes (out[18]) without flushing to zero.
//   - M1 in-band f with large field/metric/H prefactors (C5a/C5b): verifies M1 cold-path guards
//     keep all 112 modes finite and matching stock CPU/GPU and M2.
//   - Same-u wide conf span (F-16): verifies M2 E_vol (max_hi=750 in-band) and M2 B_vol
//     (max_hi=550 in-band) preserve small conf modes (out[7]) matching stock CPU/GPU.
//   - Band-peeling anti-split (F-12a/b) and M1 multi-mode E/B split (F-13): verifies zero cluster
//     splitting on E_vol+B_vol cancellation and zero M1 overflow on multi-mode E/B + small f.
static void
run_t4_evol_bvol_scaling_and_span_witnesses(void)
{
  const struct {
    const char *name;
    bool has_e;
    bool has_b;
    int q_idx0;
    int q_idx1;
    double q0;
    double q1;
    int h_idx;
    double h_val;
    int f_idx1;
    double f0;
    double f1;
    int check_m0;
    int check_m1;
    bool check_m1_both_modes;
    bool check_full_stock_hdg;
    bool check_direct_stock_full;
  } cases[] = {
    {
      .name = "nov28_evol_two_modes",
      .has_e = true,
      .has_b = false,
      .q_idx0 = 0,
      .q_idx1 = 1,
      .q0 = ldexp(1.875, -600),
      .q1 = ldexp(1.875, -600),
      .h_idx = 0,
      .h_val = 0.0,
      .f_idx1 = 1,
      .f0 = 1.6e308,
      .f1 = 5.5e307,
      .check_m0 = 3,
      .check_m1 = 7,
      .check_m1_both_modes = true,
      .check_full_stock_hdg = false, // Stock hamil_vol hits (2.37*1.6e308)*0 -> NaN even at h=0.
      .check_direct_stock_full = true,
    },
    {
      .name = "nov28_evol_same_products",
      .has_e = true,
      .has_b = false,
      .q_idx0 = 0,
      .q_idx1 = 1,
      .q0 = 1.875,
      .q1 = 1.875,
      .h_idx = 0,
      .h_val = 0.0,
      .f_idx1 = 1,
      .f0 = ldexp(1.6e308, -600),
      .f1 = ldexp(5.5e307, -600),
      .check_m0 = 3,
      .check_m1 = 7,
      .check_m1_both_modes = true,
      .check_full_stock_hdg = true,
      .check_direct_stock_full = true,
    },
    {
      .name = "nov28_evol_modal_span",
      .has_e = true,
      .has_b = false,
      .q_idx0 = 0,
      .q_idx1 = 1,
      .q0 = ldexp(1.0, 900),
      .q1 = ldexp(1.0, -180),
      .h_idx = 0,
      .h_val = 0.0,
      .f_idx1 = 1,
      .f0 = 1.0,
      .f1 = 0.0,
      .check_m0 = 3,
      .check_m1 = 7,
      .check_m1_both_modes = true,
      .check_full_stock_hdg = true,
      .check_direct_stock_full = true,
    },
    {
      .name = "nov28_bvol_large_f_full_stock",
      .has_e = false,
      .has_b = true,
      .q_idx0 = 40,
      .q_idx1 = 41,
      .q0 = ldexp(1.875, -600),
      .q1 = ldexp(1.875, -600),
      .h_idx = 2,
      .h_val = 2.0,
      .f_idx1 = 1,
      .f0 = 7.0e307,
      .f1 = 3.0e307,
      .check_m0 = 3,
      .check_m1 = 7,
      .check_m1_both_modes = true,
      .check_full_stock_hdg = true,
      .check_direct_stock_full = false,
    },
    {
      .name = "nov28_bvol_large_f_1p6e308",
      .has_e = false,
      .has_b = true,
      .q_idx0 = 40,
      .q_idx1 = 41,
      .q0 = ldexp(1.875, -600),
      .q1 = ldexp(1.875, -600),
      .h_idx = 2,
      .h_val = 1.0,
      .f_idx1 = 1,
      .f0 = 1.6e308,
      .f1 = 5.5e307,
      .check_m0 = 3,
      .check_m1 = 7,
      .check_m1_both_modes = true,
      .check_full_stock_hdg = false, // Stock Bz_vol hits (1.186*1.6e308)*0 -> NaN in out[11].
      .check_direct_stock_full = false,
    },
    {
      .name = "nov28_bvol_large_f_bx_stock_ker",
      .has_e = false,
      .has_b = true,
      .q_idx0 = 24,
      .q_idx1 = 25,
      .q0 = ldexp(1.875, -600),
      .q1 = ldexp(1.875, -600),
      .h_idx = 3,
      .h_val = 1.0,
      .f_idx1 = 1,
      .f0 = 1.5e308,
      .f1 = 5.5e307,
      .check_m0 = 4,
      .check_m1 = 9,
      .check_m1_both_modes = true,
      .check_full_stock_hdg = false, // Stock hamil_vol hits (2.37*1.5e308)*0 -> NaN even at h_xy=0.
      .check_direct_stock_full = true,
    },
    {
      .name = "nov28_bvol_modal_span",
      .has_e = false,
      .has_b = true,
      .q_idx0 = 40,
      .q_idx1 = 41,
      .q0 = ldexp(1.0, 900),
      .q1 = ldexp(1.0, -180),
      .h_idx = 2,
      .h_val = 1.0,
      .f_idx1 = 1,
      .f0 = 1.0,
      .f1 = 0.0,
      .check_m0 = 3,
      .check_m1 = 7,
      .check_m1_both_modes = true,
      .check_full_stock_hdg = true,
      .check_direct_stock_full = false,
    },
    {
      .name = "nov28_f2_c7a_evol_wide_f_1523",
      .has_e = true,
      .has_b = false,
      .q_idx0 = 0,
      .q_idx1 = 1,
      .q0 = ldexp(1.0, -150),
      .q1 = 0.0,
      .h_idx = 0,
      .h_val = 0.0,
      .f_idx1 = 3,
      .f0 = 1.1e308,
      .f1 = ldexp(1.0, -500),
      .check_m0 = 3,
      .check_m1 = 18,
      .check_m1_both_modes = true,
      .check_full_stock_hdg = false, // Stock hamil_vol hits (2.37*1.1e308)*0 -> NaN even at h=0.
      .check_direct_stock_full = true,
    },
    {
      .name = "nov28_f2_c7b_evol_wide_f_1650",
      .has_e = true,
      .has_b = false,
      .q_idx0 = 0,
      .q_idx1 = 1,
      .q0 = 1.0,
      .q1 = 0.0,
      .h_idx = 0,
      .h_val = 0.0,
      .f_idx1 = 3,
      .f0 = ldexp(1.0, 900),
      .f1 = ldexp(1.0, -750),
      .check_m0 = 3,
      .check_m1 = 18,
      .check_m1_both_modes = true,
      .check_full_stock_hdg = true,
      .check_direct_stock_full = true,
    },
    {
      .name = "nov28_f2_c7c_bvol_wide_f_1450",
      .has_e = false,
      .has_b = true,
      .q_idx0 = 40,
      .q_idx1 = 41,
      .q0 = 1.0,
      .q1 = 0.0,
      .h_idx = 2,
      .h_val = 1.0,
      .f_idx1 = 3,
      .f0 = ldexp(1.0, 900),
      .f1 = ldexp(1.0, -550),
      .check_m0 = 3,
      .check_m1 = 18,
      .check_m1_both_modes = true,
      .check_full_stock_hdg = true,
      .check_direct_stock_full = false,
    },
    {
      .name = "nov28_f4_c5a_m1_bvol_inband_f",
      .has_e = false,
      .has_b = true,
      .q_idx0 = 40,
      .q_idx1 = 41,
      .q0 = ldexp(1.0, 600),
      .q1 = 0.0,
      .h_idx = 2,
      .h_val = ldexp(1.0, 600),
      .f_idx1 = 1,
      .f0 = ldexp(1.0, -200),
      .f1 = 0.0,
      .check_m0 = 3,
      .check_m1 = 3,
      .check_m1_both_modes = true,
      .check_full_stock_hdg = true,
      .check_direct_stock_full = false,
    },
    {
      .name = "nov28_f16_same_u_wide_conf_evol",
      .has_e = true,
      .has_b = false,
      .q_idx0 = 0,
      .q_idx1 = 1,
      .q0 = 1.0,
      .q1 = 0.0,
      .h_idx = 0,
      .h_val = 0.0,
      .f_idx1 = 1,
      .f0 = ldexp(1.0, 900),
      .f1 = ldexp(1.0, -750),
      .check_m0 = 3,
      .check_m1 = 7,
      .check_m1_both_modes = true,
      .check_full_stock_hdg = true,
      .check_direct_stock_full = true,
    },
    {
      .name = "nov28_f16_same_u_wide_conf_bvol",
      .has_e = false,
      .has_b = true,
      .q_idx0 = 40,
      .q_idx1 = 41,
      .q0 = 1.0,
      .q1 = 0.0,
      .h_idx = 2,
      .h_val = 1.0,
      .f_idx1 = 1,
      .f0 = ldexp(1.0, 900),
      .f1 = ldexp(1.0, -600),
      .check_m0 = 3,
      .check_m1 = 7,
      .check_m1_both_modes = true,
      .check_full_stock_hdg = true,
      .check_direct_stock_full = false,
    },
    {
      .name = "review_field_span",
      .has_e = true,
      .has_b = false,
      .q_idx0 = 0,
      .q_idx1 = 1,
      .q0 = ldexp(1.0, 800),
      .q1 = ldexp(1.0, -760),
      .h_idx = 0,
      .h_val = 0.0,
      .f_idx1 = 1,
      .f0 = 1.0,
      .f1 = 0.0,
      .check_m0 = 3,
      .check_m1 = 7,
      .check_m1_both_modes = true,
      .check_full_stock_hdg = true,
      .check_direct_stock_full = true,
    },
    {
      .name = "review_distribution_span",
      .has_e = true,
      .has_b = false,
      .q_idx0 = 0,
      .q_idx1 = 1,
      .q0 = 2.0,
      .q1 = 0.0,
      .h_idx = 0,
      .h_val = 0.0,
      .f_idx1 = 1,
      .f0 = ldexp(1.0, 1000),
      .f1 = ldexp(1.0, -1000),
      .check_m0 = 3,
      .check_m1 = 7,
      .check_m1_both_modes = true,
      .check_full_stock_hdg = true,
      .check_direct_stock_full = true,
    },
    {
      .name = "review_field_span_inband_1e18",
      .has_e = true,
      .has_b = false,
      .q_idx0 = 0,
      .q_idx1 = 1,
      .q0 = 1.0,
      .q1 = 1.0e-18,
      .h_idx = 0,
      .h_val = 0.0,
      .f_idx1 = 1,
      .f0 = 1.0,
      .f1 = 0.0,
      .check_m0 = 3,
      .check_m1 = 7,
      .check_m1_both_modes = true,
      .check_full_stock_hdg = true,
      .check_direct_stock_full = true,
    },
    {
      .name = "review_field_span_1000_m700",
      .has_e = true,
      .has_b = false,
      .q_idx0 = 0,
      .q_idx1 = 1,
      .q0 = ldexp(1.0, 1000),
      .q1 = ldexp(1.0, -700),
      .h_idx = 0,
      .h_val = 0.0,
      .f_idx1 = 1,
      .f0 = 1.0,
      .f1 = 0.0,
      .check_m0 = 3,
      .check_m1 = 7,
      .check_m1_both_modes = true,
      .check_full_stock_hdg = true,
      .check_direct_stock_full = true,
    },
    {
      .name = "review_bvol_field_span",
      .has_e = false,
      .has_b = true,
      .q_idx0 = 40,
      .q_idx1 = 41,
      .q0 = ldexp(1.0, 800),
      .q1 = ldexp(1.0, -760),
      .h_idx = 2,
      .h_val = 1.0,
      .f_idx1 = 1,
      .f0 = 1.0,
      .f1 = 0.0,
      .check_m0 = 3,
      .check_m1 = 7,
      .check_m1_both_modes = true,
      .check_full_stock_hdg = true,
      .check_direct_stock_full = false,
    },
    {
      .name = "review_bvol_dist_span",
      .has_e = false,
      .has_b = true,
      .q_idx0 = 40,
      .q_idx1 = 41,
      .q0 = 2.0,
      .q1 = 0.0,
      .h_idx = 2,
      .h_val = 1.0,
      .f_idx1 = 1,
      .f0 = ldexp(1.0, 1000),
      .f1 = ldexp(1.0, -1000),
      .check_m0 = 3,
      .check_m1 = 7,
      .check_m1_both_modes = true,
      .check_full_stock_hdg = true,
      .check_direct_stock_full = false,
    },
  };

  const int cdim = 2, vdim = 3, pdim = 5;
  struct gkyl_basis cbasis, vbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 2);
  gkyl_cart_modal_serendip(&vbasis, vdim, 2);
  gkyl_cart_modal_serendip(&pbasis, pdim, 2);
  const int cells[5] = {1, 1, 1, 1, 1};
  double plo[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
  double phi[5] = {2.0, 2.0, 2.0, 2.0, 2.0};
  int pghost[5] = {1, 1, 0, 0, 0};
  int cghost[2] = {1, 1};
  int vghost[3] = {0, 0, 0};
  int zf[2 * GKYL_MAX_DIM] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
  int up_dirs[GKYL_MAX_DIM] = {0, 1, 2, 3, 4};

  struct gkyl_rect_grid cgrid, vgrid, pgrid;
  struct gkyl_range crng, crng_ext, vrng, vrng_ext, prng, prng_ext;
  gkyl_rect_grid_init(&cgrid, cdim, plo, phi, cells);
  gkyl_create_grid_ranges(&cgrid, cghost, &crng_ext, &crng);
  gkyl_rect_grid_init(&vgrid, vdim, plo + 2, phi + 2, cells + 2);
  gkyl_create_grid_ranges(&vgrid, vghost, &vrng_ext, &vrng);
  gkyl_rect_grid_init(&pgrid, pdim, plo, phi, cells);
  gkyl_create_grid_ranges(&pgrid, pghost, &prng_ext, &prng);

  struct gkyl_vlasov_position_map_inp pmap_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_velocity_map_inp vmap_inp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_position_map *pmap_h =
    gkyl_vlasov_position_map_new(&cgrid, &crng, &crng_ext, &cbasis, pmap_inp, false);
  struct gkyl_vlasov_position_map *pmap_d =
    gkyl_vlasov_position_map_new(&cgrid, &crng, &crng_ext, &cbasis, pmap_inp, true);
  struct gkyl_vlasov_velocity_map *vmap_h =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_inp, false, false);
  struct gkyl_vlasov_velocity_map *vmap_d =
    gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_inp, false, true);

  struct gkyl_array *hamil_h = mkarr(false, vbasis.num_basis, vrng.volume);
  struct gkyl_array *hamil_d = mkarr(true, vbasis.num_basis, vrng.volume);
  struct gkyl_array *ptens_h = mkarr(false, cbasis.num_basis * 18, crng_ext.volume);
  struct gkyl_array *ptens_d = mkarr(true, cbasis.num_basis * 18, crng_ext.volume);
  struct gkyl_array *qmem_h = mkarr(false, 8 * cbasis.num_basis, crng_ext.volume);
  struct gkyl_array *qmem_d = mkarr(true, 8 * cbasis.num_basis, crng_ext.volume);
  struct gkyl_array *fin_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *fin_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *vf_cpu = mkarr(false, vdim * 48, prng_ext.volume);
  struct gkyl_array *vf_d = mkarr(true, vdim * 48, prng_ext.volume);
  struct gkyl_array *cfl_cpu = mkarr(false, 1, prng_ext.volume);
  struct gkyl_array *rhs_cpu = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *rhs_ker_ref = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *cfl_sgpu_d = mkarr(true, 1, prng_ext.volume);
  struct gkyl_array *rhs_sgpu_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *rhs_sgpu_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *cfl_m1_d = mkarr(true, 1, prng_ext.volume);
  struct gkyl_array *rhs_m1_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *rhs_m1_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *cfl_m2_d = mkarr(true, 1, prng_ext.volume);
  struct gkyl_array *rhs_m2_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *rhs_m2_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
  gkyl_array_clear(ptens_h, 0.0);
  gkyl_array_clear(ptens_d, 0.0);
  gkyl_array_clear(vf_cpu, 0.0);
  gkyl_array_clear(vf_d, 0.0);

  double two_modes_ref3 = 0.0;
  double two_modes_ref7 = 0.0;

  for (size_t ic = 0; ic < sizeof(cases) / sizeof(cases[0]); ++ic) {
    gkyl_array_clear(hamil_h, 0.0);
    gkyl_array_clear(qmem_h, 0.0);
    gkyl_array_clear(fin_h, 0.0);
    gkyl_array_clear(rhs_ker_ref, 0.0);

    struct gkyl_range_iter it;
    if (cases[ic].h_idx > 0) {
      gkyl_range_iter_init(&it, &vrng);
      while (gkyl_range_iter_next(&it)) {
        double *h = (double *)gkyl_array_fetch(hamil_h, gkyl_range_idx(&vrng, it.idx));
        h[cases[ic].h_idx] = cases[ic].h_val;
      }
    }
    gkyl_range_iter_init(&it, &crng_ext);
    while (gkyl_range_iter_next(&it)) {
      double *q = (double *)gkyl_array_fetch(qmem_h, gkyl_range_idx(&crng_ext, it.idx));
      q[cases[ic].q_idx0] = cases[ic].q0;
      q[cases[ic].q_idx1] = cases[ic].q1;
    }
    gkyl_range_iter_init(&it, &prng_ext);
    while (gkyl_range_iter_next(&it)) {
      double *f = (double *)gkyl_array_fetch(fin_h, gkyl_range_idx(&prng_ext, it.idx));
      f[0] = cases[ic].f0;
      f[cases[ic].f_idx1] = cases[ic].f1;
    }
    gkyl_array_copy(hamil_d, hamil_h);
    gkyl_array_copy(qmem_d, qmem_h);
    gkyl_array_copy(fin_d, fin_h);

    gkyl_array_clear(cfl_cpu, 0.0);
    gkyl_array_clear(rhs_cpu, 0.0);
    gkyl_array_clear(cfl_sgpu_d, 0.0);
    gkyl_array_clear(rhs_sgpu_d, 0.0);
    gkyl_array_clear(cfl_m1_d, 0.0);
    gkyl_array_clear(rhs_m1_d, 0.0);
    gkyl_array_clear(cfl_m2_d, 0.0);
    gkyl_array_clear(rhs_m2_d, 0.0);

    // Direct stock CPU volume kernel reference (immune to stock hamil_vol NaN on f near DBL_MAX).
    {
      const double w_zero[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
      const double dx_arr[5] = {2.0, 2.0, 2.0, 2.0, 2.0};
      gkyl_range_iter_init(&it, &prng);
      while (gkyl_range_iter_next(&it)) {
        long plin = gkyl_range_idx(&prng_ext, it.idx);
        long clin = gkyl_range_idx(&crng_ext, it.idx);
        long vlin = gkyl_range_idx(&vrng, it.idx + 2);
        const double *jv_ptr = (const double *)gkyl_array_cfetch(vmap_h->jacob_vel, vlin);
        const double *f_ptr = (const double *)gkyl_array_cfetch(fin_h, plin);
        const double *q_ptr = (const double *)gkyl_array_cfetch(qmem_h, clin);
        const double *h_ptr = (const double *)gkyl_array_cfetch(hamil_h, vlin);
        double *ref_ptr = (double *)gkyl_array_fetch(rhs_ker_ref, plin);
        if (cases[ic].has_e) {
          vlasov_E_vol_2x3v_ser_p2(w_zero, dx_arr, jv_ptr, q_ptr, f_ptr, ref_ptr);
        }
        if (cases[ic].has_b) {
          if (cases[ic].q_idx0 == 24) {
            vlasov_Bx_hamil_vel_sparse_vol_2x3v_ser_p2(
              w_zero, dx_arr, jv_ptr, h_ptr, q_ptr, f_ptr, ref_ptr
            );
          } else {
            vlasov_Bz_hamil_vel_sparse_vol_2x3v_ser_p2(
              w_zero, dx_arr, jv_ptr, h_ptr, q_ptr, f_ptr, ref_ptr
            );
          }
        }
      }
    }

    if (cases[ic].check_full_stock_hdg) {
      struct gkyl_dg_vlasov_inp eqn_inp_h = {
        .conf_basis = &cbasis,
        .phase_basis = &pbasis,
        .conf_range = &crng,
        .hamil_range = &vrng,
        .phase_range = &prng,
        .vel_map = vmap_h,
        .pos_map = pmap_h,
        .skip_cell_thresh = 0.0,
        .model_id = GKYL_MODEL_DEFAULT,
        .hamil_id = GKYL_HAMIL_VEL_SPARSE,
        .has_E = cases[ic].has_e,
        .has_phi = false,
        .has_B = cases[ic].has_b,
        .has_rad = false,
        .poisson_tensor_conf = ptens_h,
        .hamil = hamil_h,
        .qmem = qmem_h,
        .pot_tot = NULL,
        .conf_flux_surf = NULL,
        .vel_flux_surf = vf_cpu,
        .f_no_J = NULL,
        .rad = NULL,
        .use_lo = false,
        .use_gpu = false,
      };
      struct gkyl_dg_vlasov_inp eqn_inp_d = eqn_inp_h;
      eqn_inp_d.vel_map = vmap_d;
      eqn_inp_d.pos_map = pmap_d;
      eqn_inp_d.poisson_tensor_conf = ptens_d;
      eqn_inp_d.hamil = hamil_d;
      eqn_inp_d.qmem = qmem_d;
      eqn_inp_d.vel_flux_surf = vf_d;
      eqn_inp_d.use_gpu = true;

      struct gkyl_dg_eqn *eqn_h = gkyl_dg_vlasov_inew(&eqn_inp_h);
      struct gkyl_dg_eqn *eqn_d = gkyl_dg_vlasov_inew(&eqn_inp_d);
      struct gkyl_hyper_dg *hdg_h =
        gkyl_hyper_dg_new(&pgrid, &pbasis, eqn_h, 0, up_dirs, zf, 1, false);
      struct gkyl_hyper_dg *hdg_d =
        gkyl_hyper_dg_new(&pgrid, &pbasis, eqn_d, 0, up_dirs, zf, 1, true);
      gkyl_hyper_dg_advance(hdg_h, &prng, fin_h, cfl_cpu, rhs_cpu);
      gkyl_hyper_dg_advance(hdg_d, &prng, fin_d, cfl_sgpu_d, rhs_sgpu_d);
      gkyl_hyper_dg_release(hdg_h);
      gkyl_hyper_dg_release(hdg_d);
      gkyl_dg_eqn_release(eqn_h);
      gkyl_dg_eqn_release(eqn_d);
      gkyl_array_copy(rhs_sgpu_h, rhs_sgpu_d);
    }

    struct gkyl_dg_vlasov_colless_2x3v_p2_inp inp = {
      .phase_grid = &pgrid,
      .conf_range = &crng,
      .vel_range = &vrng,
      .hamil_range = &vrng,
      .phase_range = &prng,
      .hamil = hamil_d,
      .qmem = qmem_d,
      .jacob_pos = pmap_d->jacob_pos,
      .jacob_vel = vmap_d->jacob_vel,
      .jacob_vel_surf = vmap_d->jacob_vel_surf,
      .skip_cell_thresh = 0.0,
      .has_E = cases[ic].has_e,
      .has_B = cases[ic].has_b,
      .overwrite_rhs = true,
      .overwrite_cflrate = true,
    };
    memcpy(inp.zero_flux_flags, zf, sizeof(zf));
    gkyl_dg_vlasov_colless_2x3v_p2_hyper_dg_cu(&inp, fin_d, vf_d, cfl_m1_d, rhs_m1_d);
    gkyl_dg_vlasov_colless_2x3v_p2_fused_advance_cu(&inp, fin_d, cfl_m2_d, rhs_m2_d, NULL);
    gkyl_array_copy(rhs_m1_h, rhs_m1_d);
    gkyl_array_copy(rhs_m2_h, rhs_m2_d);

    gkyl_range_iter_init(&it, &prng);
    while (gkyl_range_iter_next(&it)) {
      long lin = gkyl_range_idx(&prng_ext, it.idx);
      const double *r1 = (const double *)gkyl_array_cfetch(rhs_m1_h, lin);
      const double *r2 = (const double *)gkyl_array_cfetch(rhs_m2_h, lin);
      const double *rk = (const double *)gkyl_array_cfetch(rhs_ker_ref, lin);
      for (int m = 0; m < pbasis.num_basis; ++m) {
        TEST_CHECK(!colless2_is_ieee_nonfinite(r1[m]) && !colless2_is_ieee_nonfinite(r2[m]));
        TEST_MSG("%s: nonfinite rhs[%d] r1=%.17g r2=%.17g", cases[ic].name, m, r1[m], r2[m]);
      }

      const int m0 = cases[ic].check_m0;
      const int m1 = cases[ic].check_m1;
      const double ref0 = rk[m0];
      const double ref1 = rk[m1];
      TEST_CHECK(!colless2_is_ieee_nonfinite(ref0) && ref0 > 0.0);
      TEST_CHECK(!colless2_is_ieee_nonfinite(ref1) && ref1 > 0.0);
      TEST_MSG(
        "%s: bad stock kernel ref[%d]=%.17g ref[%d]=%.17g", cases[ic].name, m0, ref0, m1, ref1
      );

      // M2 must match stock on BOTH checked modes (including small co-present modal_span mode!).
      const double rel2_0 = fabs(r2[m0] - ref0) / fabs(ref0);
      const double rel2_1 = fabs(r2[m1] - ref1) / fabs(ref1);
      TEST_CHECK(rel2_0 <= 1.0e-12 && rel2_1 <= 1.0e-12);
      TEST_MSG(
        "%s M2 mode check: m%d=%.17g (ref=%.17g rel=%.3e), m%d=%.17g (ref=%.17g rel=%.3e)",
        cases[ic].name, m0, r2[m0], ref0, rel2_0, m1, r2[m1], ref1, rel2_1
      );
      if (cases[ic].check_full_stock_hdg) {
        const double *rc = (const double *)gkyl_array_cfetch(rhs_cpu, lin);
        const double *rg = (const double *)gkyl_array_cfetch(rhs_sgpu_h, lin);
        const double rel_c0 = fabs(r2[m0] - rc[m0]) / fabs(rc[m0]);
        const double rel_c1 = fabs(r2[m1] - rc[m1]) / fabs(rc[m1]);
        const double rel_g0 = fabs(r2[m0] - rg[m0]) / fabs(rg[m0]);
        const double rel_g1 = fabs(r2[m1] - rg[m1]) / fabs(rg[m1]);
        TEST_CHECK(rel_c0 <= 1.0e-12 && rel_c1 <= 1.0e-12 && rel_g0 <= 1.0e-12 && rel_g1 <= 1.0e-12);
        TEST_MSG(
          "%s M2 vs stock CPU/GPU modes: m%d=(%.3e,%.3e) m%d=(%.3e,%.3e)", cases[ic].name, m0,
          rel_c0, rel_g0, m1, rel_c1, rel_g1
        );
        const double rel1_c0 = fabs(r1[m0] - rc[m0]) / fabs(rc[m0]);
        const double rel1_g0 = fabs(r1[m0] - rg[m0]) / fabs(rg[m0]);
        TEST_CHECK(rel1_c0 <= 1.0e-12 && rel1_g0 <= 1.0e-12);
        TEST_MSG("%s M1 vs stock CPU/GPU m%d: (%.3e,%.3e)", cases[ic].name, m0, rel1_c0, rel1_g0);
        if (cases[ic].check_m1_both_modes) {
          const double rel1_c1 = fabs(r1[m1] - rc[m1]) / fabs(rc[m1]);
          const double rel1_g1 = fabs(r1[m1] - rg[m1]) / fabs(rg[m1]);
          TEST_CHECK(rel1_c1 <= 1.0e-12 && rel1_g1 <= 1.0e-12);
          TEST_MSG("%s M1 vs stock CPU/GPU m%d: (%.3e,%.3e)", cases[ic].name, m1, rel1_c1, rel1_g1);
        }
      }

      // M1 must match on m0 (and on m1 whenever not a conf-nodal modal_span case).
      const double rel1_0 = fabs(r1[m0] - ref0) / fabs(ref0);
      TEST_CHECK(rel1_0 <= 1.0e-12);
      TEST_MSG(
        "%s M1 m%d check: got=%.17g ref=%.17g rel=%.3e", cases[ic].name, m0, r1[m0], ref0, rel1_0
      );
      if (cases[ic].check_m1_both_modes) {
        const double rel1_1 = fabs(r1[m1] - ref1) / fabs(ref1);
        TEST_CHECK(rel1_1 <= 1.0e-12);
        TEST_MSG(
          "%s M1 m%d check: got=%.17g ref=%.17g rel=%.3e", cases[ic].name, m1, r1[m1], ref1, rel1_1
        );
      }

      if (ic == 0) {
        two_modes_ref3 = r2[m0];
        two_modes_ref7 = r2[m1];
      } else if (ic == 1) {
        // same_products control must match two_modes to machine precision.
        TEST_CHECK(
          fabs(r2[m0] - two_modes_ref3) <= 1.0e-12 * fabs(two_modes_ref3) &&
          fabs(r2[m1] - two_modes_ref7) <= 1.0e-12 * fabs(two_modes_ref7)
        );
        TEST_MSG(
          "same_products vs two_modes: got (%.17g, %.17g) vs (%.17g, %.17g)", r2[m0], r2[m1],
          two_modes_ref3, two_modes_ref7
        );
      }
    }

    struct gkyl_unit_array_diff d_m12 =
      gkyl_unit_array_compare(rhs_m1_h, rhs_m2_h, &prng_ext, &prng);
    TEST_CHECK(gkyl_unit_array_diff_ok(&d_m12, 1.0e-12));
    TEST_MSG(
      "%s rhs M2 vs M1: rel_l2=%.3e max_abs=%.3e nonfin=%ld out=%ld", cases[ic].name, d_m12.rel_l2,
      d_m12.max_abs, d_m12.nonfinite, d_m12.changed_outside
    );

    if (cases[ic].check_direct_stock_full) {
      struct gkyl_unit_array_diff d_k2 =
        gkyl_unit_array_compare(rhs_ker_ref, rhs_m2_h, &prng_ext, &prng);
      struct gkyl_unit_array_diff d_k1 =
        gkyl_unit_array_compare(rhs_ker_ref, rhs_m1_h, &prng_ext, &prng);
      TEST_CHECK(gkyl_unit_array_diff_ok(&d_k2, 1.0e-12));
      TEST_MSG(
        "%s rhs M2 vs stock vol kernel: rel_l2=%.3e max_abs=%.3e nonfin=%ld out=%ld",
        cases[ic].name, d_k2.rel_l2, d_k2.max_abs, d_k2.nonfinite, d_k2.changed_outside
      );
      TEST_CHECK(gkyl_unit_array_diff_ok(&d_k1, 1.0e-12));
      TEST_MSG(
        "%s rhs M1 vs stock vol kernel: rel_l2=%.3e max_abs=%.3e nonfin=%ld out=%ld",
        cases[ic].name, d_k1.rel_l2, d_k1.max_abs, d_k1.nonfinite, d_k1.changed_outside
      );
    }

    if (cases[ic].check_full_stock_hdg) {
      struct gkyl_unit_array_diff d_cpu =
        gkyl_unit_array_compare(rhs_cpu, rhs_m2_h, &prng_ext, &prng);
      struct gkyl_unit_array_diff d_gpu =
        gkyl_unit_array_compare(rhs_sgpu_h, rhs_m2_h, &prng_ext, &prng);
      struct gkyl_unit_array_diff d_cpu1 =
        gkyl_unit_array_compare(rhs_cpu, rhs_m1_h, &prng_ext, &prng);
      struct gkyl_unit_array_diff d_gpu1 =
        gkyl_unit_array_compare(rhs_sgpu_h, rhs_m1_h, &prng_ext, &prng);
      TEST_CHECK(gkyl_unit_array_diff_ok(&d_cpu, 1.0e-12));
      TEST_MSG(
        "%s rhs M2 vs stock CPU: rel_l2=%.3e max_abs=%.3e nonfin=%ld out=%ld", cases[ic].name,
        d_cpu.rel_l2, d_cpu.max_abs, d_cpu.nonfinite, d_cpu.changed_outside
      );
      TEST_CHECK(gkyl_unit_array_diff_ok(&d_gpu, 1.0e-12));
      TEST_MSG(
        "%s rhs M2 vs stock GPU: rel_l2=%.3e max_abs=%.3e nonfin=%ld out=%ld", cases[ic].name,
        d_gpu.rel_l2, d_gpu.max_abs, d_gpu.nonfinite, d_gpu.changed_outside
      );
      TEST_CHECK(gkyl_unit_array_diff_ok(&d_cpu1, 1.0e-12));
      TEST_MSG(
        "%s rhs M1 vs stock CPU: rel_l2=%.3e max_abs=%.3e nonfin=%ld out=%ld", cases[ic].name,
        d_cpu1.rel_l2, d_cpu1.max_abs, d_cpu1.nonfinite, d_cpu1.changed_outside
      );
      TEST_CHECK(gkyl_unit_array_diff_ok(&d_gpu1, 1.0e-12));
      TEST_MSG(
        "%s rhs M1 vs stock GPU: rel_l2=%.3e max_abs=%.3e nonfin=%ld out=%ld", cases[ic].name,
        d_gpu1.rel_l2, d_gpu1.max_abs, d_gpu1.nonfinite, d_gpu1.changed_outside
      );
    }
  }

  // Crucible F-4 C5b: M1 E_vol in-band f[0]=2^-200 with dv1_0=2^600 (dx[2]=2^-599) and
  // Ex[0]=2^600 -> exact rhs[3] = (sqrt(3)/2)*2^1000 = 9.279537e+300, 0 nonfinite on M1 & M2.
  {
    double plo_c5b[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    double phi_c5b[5] = {2.0, 2.0, ldexp(1.0, -599), 2.0, 2.0};
    struct gkyl_rect_grid vgrid_b, pgrid_b;
    struct gkyl_range vrng_b, vrng_ext_b, prng_b, prng_ext_b;
    gkyl_rect_grid_init(&vgrid_b, vdim, plo_c5b + 2, phi_c5b + 2, cells + 2);
    gkyl_create_grid_ranges(&vgrid_b, vghost, &vrng_ext_b, &vrng_b);
    gkyl_rect_grid_init(&pgrid_b, pdim, plo_c5b, phi_c5b, cells);
    gkyl_create_grid_ranges(&pgrid_b, pghost, &prng_ext_b, &prng_b);

    struct gkyl_vlasov_velocity_map *vmap_hb =
      gkyl_vlasov_velocity_map_new(&vgrid_b, &vrng_b, &vbasis, vmap_inp, false, false);
    struct gkyl_vlasov_velocity_map *vmap_db =
      gkyl_vlasov_velocity_map_new(&vgrid_b, &vrng_b, &vbasis, vmap_inp, false, true);

    gkyl_array_clear(hamil_h, 0.0);
    gkyl_array_clear(hamil_d, 0.0);
    gkyl_array_clear(qmem_h, 0.0);
    gkyl_array_clear(fin_h, 0.0);
    struct gkyl_range_iter it;
    gkyl_range_iter_init(&it, &crng_ext);
    while (gkyl_range_iter_next(&it)) {
      double *q = (double *)gkyl_array_fetch(qmem_h, gkyl_range_idx(&crng_ext, it.idx));
      q[0] = ldexp(1.0, 600);
    }
    gkyl_range_iter_init(&it, &prng_ext_b);
    while (gkyl_range_iter_next(&it)) {
      double *f = (double *)gkyl_array_fetch(fin_h, gkyl_range_idx(&prng_ext_b, it.idx));
      f[0] = ldexp(1.0, -200);
    }
    gkyl_array_copy(qmem_d, qmem_h);
    gkyl_array_copy(fin_d, fin_h);

    gkyl_array_clear(cfl_cpu, 0.0);
    gkyl_array_clear(rhs_cpu, 0.0);
    gkyl_array_clear(cfl_sgpu_d, 0.0);
    gkyl_array_clear(rhs_sgpu_d, 0.0);
    gkyl_array_clear(cfl_m1_d, 0.0);
    gkyl_array_clear(rhs_m1_d, 0.0);
    gkyl_array_clear(cfl_m2_d, 0.0);
    gkyl_array_clear(rhs_m2_d, 0.0);

    struct gkyl_dg_vlasov_inp eqn_inp_hb = {
      .conf_basis = &cbasis,
      .phase_basis = &pbasis,
      .conf_range = &crng,
      .hamil_range = &vrng_b,
      .phase_range = &prng_b,
      .vel_map = vmap_hb,
      .pos_map = pmap_h,
      .skip_cell_thresh = 0.0,
      .model_id = GKYL_MODEL_DEFAULT,
      .hamil_id = GKYL_HAMIL_VEL_SPARSE,
      .has_E = true,
      .has_phi = false,
      .has_B = false,
      .has_rad = false,
      .poisson_tensor_conf = ptens_h,
      .hamil = hamil_h,
      .qmem = qmem_h,
      .pot_tot = NULL,
      .conf_flux_surf = NULL,
      .vel_flux_surf = vf_cpu,
      .f_no_J = NULL,
      .rad = NULL,
      .use_lo = false,
      .use_gpu = false,
    };
    struct gkyl_dg_vlasov_inp eqn_inp_db = eqn_inp_hb;
    eqn_inp_db.vel_map = vmap_db;
    eqn_inp_db.pos_map = pmap_d;
    eqn_inp_db.poisson_tensor_conf = ptens_d;
    eqn_inp_db.hamil = hamil_d;
    eqn_inp_db.qmem = qmem_d;
    eqn_inp_db.vel_flux_surf = vf_d;
    eqn_inp_db.use_gpu = true;

    struct gkyl_dg_eqn *eqn_hb = gkyl_dg_vlasov_inew(&eqn_inp_hb);
    struct gkyl_dg_eqn *eqn_db = gkyl_dg_vlasov_inew(&eqn_inp_db);
    struct gkyl_hyper_dg *hdg_hb =
      gkyl_hyper_dg_new(&pgrid_b, &pbasis, eqn_hb, 0, up_dirs, zf, 1, false);
    struct gkyl_hyper_dg *hdg_db =
      gkyl_hyper_dg_new(&pgrid_b, &pbasis, eqn_db, 0, up_dirs, zf, 1, true);
    gkyl_hyper_dg_advance(hdg_hb, &prng_b, fin_h, cfl_cpu, rhs_cpu);
    gkyl_hyper_dg_advance(hdg_db, &prng_b, fin_d, cfl_sgpu_d, rhs_sgpu_d);
    gkyl_hyper_dg_release(hdg_hb);
    gkyl_hyper_dg_release(hdg_db);
    gkyl_dg_eqn_release(eqn_hb);
    gkyl_dg_eqn_release(eqn_db);
    gkyl_array_copy(rhs_sgpu_h, rhs_sgpu_d);

    struct gkyl_dg_vlasov_colless_2x3v_p2_inp inp_b = {
      .phase_grid = &pgrid_b,
      .conf_range = &crng,
      .vel_range = &vrng_b,
      .hamil_range = &vrng_b,
      .phase_range = &prng_b,
      .hamil = hamil_d,
      .qmem = qmem_d,
      .jacob_pos = pmap_d->jacob_pos,
      .jacob_vel = vmap_db->jacob_vel,
      .jacob_vel_surf = vmap_db->jacob_vel_surf,
      .skip_cell_thresh = 0.0,
      .has_E = true,
      .has_B = false,
      .overwrite_rhs = true,
      .overwrite_cflrate = true,
    };
    memcpy(inp_b.zero_flux_flags, zf, sizeof(zf));
    gkyl_dg_vlasov_colless_2x3v_p2_hyper_dg_cu(&inp_b, fin_d, vf_d, cfl_m1_d, rhs_m1_d);
    gkyl_dg_vlasov_colless_2x3v_p2_fused_advance_cu(&inp_b, fin_d, cfl_m2_d, rhs_m2_d, NULL);
    gkyl_array_copy(rhs_m1_h, rhs_m1_d);
    gkyl_array_copy(rhs_m2_h, rhs_m2_d);

    const double exp_c5b = 0.5 * sqrt(3.0) * ldexp(1.0, 1000);
    gkyl_range_iter_init(&it, &prng_b);
    while (gkyl_range_iter_next(&it)) {
      long lin = gkyl_range_idx(&prng_ext_b, it.idx);
      const double *r1 = (const double *)gkyl_array_cfetch(rhs_m1_h, lin);
      const double *r2 = (const double *)gkyl_array_cfetch(rhs_m2_h, lin);
      for (int m = 0; m < pbasis.num_basis; ++m) {
        TEST_CHECK(!colless2_is_ieee_nonfinite(r1[m]) && !colless2_is_ieee_nonfinite(r2[m]));
        TEST_MSG(
          "nov28_f4_c5b_m1_evol_inband_f: nonfinite rhs[%d] r1=%.17g r2=%.17g", m, r1[m], r2[m]
        );
      }
      const double rel1 = fabs(r1[3] - exp_c5b) / fabs(exp_c5b);
      const double rel2 = fabs(r2[3] - exp_c5b) / fabs(exp_c5b);
      TEST_CHECK(rel1 <= 1.0e-12 && rel2 <= 1.0e-12);
      TEST_MSG(
        "nov28_f4_c5b_m1_evol_inband_f: rhs[3] expected=%.17g r1=%.17g (%.3e) r2=%.17g (%.3e)",
        exp_c5b, r1[3], rel1, r2[3], rel2
      );
    }

    struct gkyl_unit_array_diff d_m12 =
      gkyl_unit_array_compare(rhs_m1_h, rhs_m2_h, &prng_ext_b, &prng_b);
    struct gkyl_unit_array_diff d_cpu =
      gkyl_unit_array_compare(rhs_cpu, rhs_m2_h, &prng_ext_b, &prng_b);
    struct gkyl_unit_array_diff d_gpu =
      gkyl_unit_array_compare(rhs_sgpu_h, rhs_m2_h, &prng_ext_b, &prng_b);
    TEST_CHECK(gkyl_unit_array_diff_ok(&d_m12, 1.0e-12));
    TEST_MSG(
      "nov28_f4_c5b M2 vs M1: rel_l2=%.3e max_abs=%.3e nonfin=%ld out=%ld", d_m12.rel_l2,
      d_m12.max_abs, d_m12.nonfinite, d_m12.changed_outside
    );
    TEST_CHECK(gkyl_unit_array_diff_ok(&d_cpu, 1.0e-12));
    TEST_MSG(
      "nov28_f4_c5b M2 vs stock CPU: rel_l2=%.3e max_abs=%.3e nonfin=%ld out=%ld", d_cpu.rel_l2,
      d_cpu.max_abs, d_cpu.nonfinite, d_cpu.changed_outside
    );
    TEST_CHECK(gkyl_unit_array_diff_ok(&d_gpu, 1.0e-12));
    TEST_MSG(
      "nov28_f4_c5b M2 vs stock GPU: rel_l2=%.3e max_abs=%.3e nonfin=%ld out=%ld", d_gpu.rel_l2,
      d_gpu.max_abs, d_gpu.nonfinite, d_gpu.changed_outside
    );

    gkyl_vlasov_velocity_map_release(vmap_hb);
    gkyl_vlasov_velocity_map_release(vmap_db);
  }

  // Crucible Round 2 F-12a/b (band-peeling anti-split with exact symmetric mode-11 cancellation,
  // invariant under both FAST FMA and STRICT_FP) & F-13 (M1 multi-mode E/B overflow before small
  // f): all 4 cases are 100%-finite in stock CPU/GPU, M1, and M2 with tight mode-11/mode-3 checks.
  {
    const double exp_evol_2700 = 0.5 * sqrt(3.0) * ldexp(1.0, 700);
    const struct {
      const char *name;
      bool has_e;
      bool has_b;
      int n_h;
      int h_idx[4];
      double h_val[4];
      int n_q;
      int q_idx[4];
      double q_val[4];
      int n_f;
      int f_idx[5];
      double f_val[5];
      int check_m;
      double exp_val;
    } r2_cases[] = {
      {
        .name = "nov28_f12_h_antisplit_evol_bvol",
        .has_e = true,
        .has_b = true,
        .n_h = 4,
        .h_idx = {7, 2, 1, 8},
        .h_val = {ldexp(1.0, 1000), ldexp(1.0, 854), ldexp(1.0, 853), ldexp(1.0, 790)},
        .n_q = 2,
        .q_idx = {0, 40},
        .q_val = {ldexp(1.0, 701), 1.0},
        .n_f = 2,
        .f_idx = {4, 3},
        .f_val = {0.5, 1.0},
        .check_m = 11,
        .exp_val = exp_evol_2700,
      },
      {
        .name = "nov28_f12_f_antisplit_evol_bvol",
        .has_e = true,
        .has_b = true,
        .n_h = 2,
        .h_idx = {2, 1},
        .h_val = {1.0, 2.0},
        .n_q = 2,
        .q_idx = {0, 40},
        .q_val = {ldexp(1.0, -154), 1.0},
        .n_f = 5,
        .f_idx = {5, 4, 3, 15, 14},
        .f_val =
          {ldexp(1.0, 1000), ldexp(1.0, 854), ldexp(1.0, 853), ldexp(1.0, 790), ldexp(1.0, 600)},
        .check_m = 11,
        .exp_val = exp_evol_2700,
      },
      {
        .name = "nov28_f13_m1_b_3mode_1e308",
        .has_e = false,
        .has_b = true,
        .n_h = 1,
        .h_idx = {2},
        .h_val = {1.0},
        .n_q = 3,
        .q_idx = {40, 41, 42},
        .q_val = {1.0e308, 1.0e308, 1.0e308},
        .n_f = 1,
        .f_idx = {0},
        .f_val = {ldexp(1.0, -100)},
        .check_m = 3,
        .exp_val = 0.5 * sqrt(3.0) * 0.61237243569579452455 * ldexp(1.0e308, -100),
      },
      {
        .name = "nov28_f13_m1_e_4mode_7e307",
        .has_e = true,
        .has_b = false,
        .n_h = 0,
        .h_idx = {0},
        .h_val = {0.0},
        .n_q = 4,
        .q_idx = {0, 1, 2, 3},
        .q_val = {7.0e307, 7.0e307, 7.0e307, 7.0e307},
        .n_f = 1,
        .f_idx = {0},
        .f_val = {ldexp(1.0, -100)},
        .check_m = 3,
        .exp_val = 0.5 * sqrt(3.0) * ldexp(7.0e307, -100),
      },
    };

    for (size_t ic = 0; ic < sizeof(r2_cases) / sizeof(r2_cases[0]); ++ic) {
      gkyl_array_clear(hamil_h, 0.0);
      gkyl_array_clear(qmem_h, 0.0);
      gkyl_array_clear(fin_h, 0.0);

      struct gkyl_range_iter it;
      if (r2_cases[ic].n_h > 0) {
        gkyl_range_iter_init(&it, &vrng);
        while (gkyl_range_iter_next(&it)) {
          double *h = (double *)gkyl_array_fetch(hamil_h, gkyl_range_idx(&vrng, it.idx));
          for (int k = 0; k < r2_cases[ic].n_h; ++k) {
            h[r2_cases[ic].h_idx[k]] = r2_cases[ic].h_val[k];
          }
        }
      }
      gkyl_range_iter_init(&it, &crng_ext);
      while (gkyl_range_iter_next(&it)) {
        double *q = (double *)gkyl_array_fetch(qmem_h, gkyl_range_idx(&crng_ext, it.idx));
        for (int k = 0; k < r2_cases[ic].n_q; ++k) {
          q[r2_cases[ic].q_idx[k]] = r2_cases[ic].q_val[k];
        }
      }
      gkyl_range_iter_init(&it, &prng_ext);
      while (gkyl_range_iter_next(&it)) {
        double *f = (double *)gkyl_array_fetch(fin_h, gkyl_range_idx(&prng_ext, it.idx));
        for (int k = 0; k < r2_cases[ic].n_f; ++k) {
          f[r2_cases[ic].f_idx[k]] = r2_cases[ic].f_val[k];
        }
      }
      gkyl_array_copy(hamil_d, hamil_h);
      gkyl_array_copy(qmem_d, qmem_h);
      gkyl_array_copy(fin_d, fin_h);

      gkyl_array_clear(cfl_cpu, 0.0);
      gkyl_array_clear(rhs_cpu, 0.0);
      gkyl_array_clear(cfl_sgpu_d, 0.0);
      gkyl_array_clear(rhs_sgpu_d, 0.0);
      gkyl_array_clear(cfl_m1_d, 0.0);
      gkyl_array_clear(rhs_m1_d, 0.0);
      gkyl_array_clear(cfl_m2_d, 0.0);
      gkyl_array_clear(rhs_m2_d, 0.0);

      struct gkyl_dg_vlasov_inp eqn_inp_h = {
        .conf_basis = &cbasis,
        .phase_basis = &pbasis,
        .conf_range = &crng,
        .hamil_range = &vrng,
        .phase_range = &prng,
        .vel_map = vmap_h,
        .pos_map = pmap_h,
        .skip_cell_thresh = 0.0,
        .model_id = GKYL_MODEL_DEFAULT,
        .hamil_id = GKYL_HAMIL_VEL_SPARSE,
        .has_E = r2_cases[ic].has_e,
        .has_phi = false,
        .has_B = r2_cases[ic].has_b,
        .has_rad = false,
        .poisson_tensor_conf = ptens_h,
        .hamil = hamil_h,
        .qmem = qmem_h,
        .pot_tot = NULL,
        .conf_flux_surf = NULL,
        .vel_flux_surf = vf_cpu,
        .f_no_J = NULL,
        .rad = NULL,
        .use_lo = false,
        .use_gpu = false,
      };
      struct gkyl_dg_vlasov_inp eqn_inp_d = eqn_inp_h;
      eqn_inp_d.vel_map = vmap_d;
      eqn_inp_d.pos_map = pmap_d;
      eqn_inp_d.poisson_tensor_conf = ptens_d;
      eqn_inp_d.hamil = hamil_d;
      eqn_inp_d.qmem = qmem_d;
      eqn_inp_d.vel_flux_surf = vf_d;
      eqn_inp_d.use_gpu = true;

      struct gkyl_dg_eqn *eqn_h = gkyl_dg_vlasov_inew(&eqn_inp_h);
      struct gkyl_dg_eqn *eqn_d = gkyl_dg_vlasov_inew(&eqn_inp_d);
      struct gkyl_hyper_dg *hdg_h =
        gkyl_hyper_dg_new(&pgrid, &pbasis, eqn_h, 0, up_dirs, zf, 1, false);
      struct gkyl_hyper_dg *hdg_d =
        gkyl_hyper_dg_new(&pgrid, &pbasis, eqn_d, 0, up_dirs, zf, 1, true);
      gkyl_hyper_dg_advance(hdg_h, &prng, fin_h, cfl_cpu, rhs_cpu);
      gkyl_hyper_dg_advance(hdg_d, &prng, fin_d, cfl_sgpu_d, rhs_sgpu_d);
      gkyl_hyper_dg_release(hdg_h);
      gkyl_hyper_dg_release(hdg_d);
      gkyl_dg_eqn_release(eqn_h);
      gkyl_dg_eqn_release(eqn_d);
      gkyl_array_copy(rhs_sgpu_h, rhs_sgpu_d);

      struct gkyl_dg_vlasov_colless_2x3v_p2_inp inp = {
        .phase_grid = &pgrid,
        .conf_range = &crng,
        .vel_range = &vrng,
        .hamil_range = &vrng,
        .phase_range = &prng,
        .hamil = hamil_d,
        .qmem = qmem_d,
        .jacob_pos = pmap_d->jacob_pos,
        .jacob_vel = vmap_d->jacob_vel,
        .jacob_vel_surf = vmap_d->jacob_vel_surf,
        .skip_cell_thresh = 0.0,
        .has_E = r2_cases[ic].has_e,
        .has_B = r2_cases[ic].has_b,
        .overwrite_rhs = true,
        .overwrite_cflrate = true,
      };
      memcpy(inp.zero_flux_flags, zf, sizeof(zf));
      gkyl_dg_vlasov_colless_2x3v_p2_hyper_dg_cu(&inp, fin_d, vf_d, cfl_m1_d, rhs_m1_d);
      gkyl_dg_vlasov_colless_2x3v_p2_fused_advance_cu(&inp, fin_d, cfl_m2_d, rhs_m2_d, NULL);
      gkyl_array_copy(rhs_m1_h, rhs_m1_d);
      gkyl_array_copy(rhs_m2_h, rhs_m2_d);

      gkyl_range_iter_init(&it, &prng);
      while (gkyl_range_iter_next(&it)) {
        long lin = gkyl_range_idx(&prng_ext, it.idx);
        const double *rc = (const double *)gkyl_array_cfetch(rhs_cpu, lin);
        const double *rg = (const double *)gkyl_array_cfetch(rhs_sgpu_h, lin);
        const double *r1 = (const double *)gkyl_array_cfetch(rhs_m1_h, lin);
        const double *r2 = (const double *)gkyl_array_cfetch(rhs_m2_h, lin);
        for (int m = 0; m < pbasis.num_basis; ++m) {
          TEST_CHECK(
            !colless2_is_ieee_nonfinite(rc[m]) && !colless2_is_ieee_nonfinite(rg[m]) &&
            !colless2_is_ieee_nonfinite(r1[m]) && !colless2_is_ieee_nonfinite(r2[m])
          );
          TEST_MSG(
            "%s: nonfinite rhs[%d] cpu=%.17g sgpu=%.17g m1=%.17g m2=%.17g", r2_cases[ic].name, m,
            rc[m], rg[m], r1[m], r2[m]
          );
        }
        const int cm = r2_cases[ic].check_m;
        const double exp_v = r2_cases[ic].exp_val;
        const double rel_c = fabs(rc[cm] - exp_v) / fabs(exp_v);
        const double rel_g = fabs(rg[cm] - exp_v) / fabs(exp_v);
        const double rel_1 = fabs(r1[cm] - exp_v) / fabs(exp_v);
        const double rel_2 = fabs(r2[cm] - exp_v) / fabs(exp_v);
        TEST_CHECK(rel_c <= 1.0e-12 && rel_g <= 1.0e-12 && rel_1 <= 1.0e-12 && rel_2 <= 1.0e-12);
        TEST_MSG(
          "%s: rhs[%d] expected=%.17g cpu=%.17g (%.3e) sgpu=%.17g (%.3e) m1=%.17g (%.3e) m2=%.17g "
          "(%.3e)",
          r2_cases[ic].name, cm, exp_v, rc[cm], rel_c, rg[cm], rel_g, r1[cm], rel_1, r2[cm], rel_2
        );
      }

      struct gkyl_unit_array_diff d_m12 =
        gkyl_unit_array_compare(rhs_m1_h, rhs_m2_h, &prng_ext, &prng);
      struct gkyl_unit_array_diff d_m1_cpu =
        gkyl_unit_array_compare(rhs_cpu, rhs_m1_h, &prng_ext, &prng);
      struct gkyl_unit_array_diff d_m1_gpu =
        gkyl_unit_array_compare(rhs_sgpu_h, rhs_m1_h, &prng_ext, &prng);
      struct gkyl_unit_array_diff d_m2_cpu =
        gkyl_unit_array_compare(rhs_cpu, rhs_m2_h, &prng_ext, &prng);
      struct gkyl_unit_array_diff d_m2_gpu =
        gkyl_unit_array_compare(rhs_sgpu_h, rhs_m2_h, &prng_ext, &prng);
      TEST_CHECK(gkyl_unit_array_diff_ok(&d_m12, 1.0e-12));
      TEST_MSG(
        "%s M2 vs M1: rel_l2=%.3e max_abs=%.3e nonfin=%ld out=%ld", r2_cases[ic].name, d_m12.rel_l2,
        d_m12.max_abs, d_m12.nonfinite, d_m12.changed_outside
      );
      TEST_CHECK(gkyl_unit_array_diff_ok(&d_m1_cpu, 1.0e-12));
      TEST_MSG(
        "%s M1 vs stock CPU: rel_l2=%.3e max_abs=%.3e nonfin=%ld out=%ld", r2_cases[ic].name,
        d_m1_cpu.rel_l2, d_m1_cpu.max_abs, d_m1_cpu.nonfinite, d_m1_cpu.changed_outside
      );
      TEST_CHECK(gkyl_unit_array_diff_ok(&d_m1_gpu, 1.0e-12));
      TEST_MSG(
        "%s M1 vs stock GPU: rel_l2=%.3e max_abs=%.3e nonfin=%ld out=%ld", r2_cases[ic].name,
        d_m1_gpu.rel_l2, d_m1_gpu.max_abs, d_m1_gpu.nonfinite, d_m1_gpu.changed_outside
      );
      TEST_CHECK(gkyl_unit_array_diff_ok(&d_m2_cpu, 1.0e-12));
      TEST_MSG(
        "%s M2 vs stock CPU: rel_l2=%.3e max_abs=%.3e nonfin=%ld out=%ld", r2_cases[ic].name,
        d_m2_cpu.rel_l2, d_m2_cpu.max_abs, d_m2_cpu.nonfinite, d_m2_cpu.changed_outside
      );
      TEST_CHECK(gkyl_unit_array_diff_ok(&d_m2_gpu, 1.0e-12));
      TEST_MSG(
        "%s M2 vs stock GPU: rel_l2=%.3e max_abs=%.3e nonfin=%ld out=%ld", r2_cases[ic].name,
        d_m2_gpu.rel_l2, d_m2_gpu.max_abs, d_m2_gpu.nonfinite, d_m2_gpu.changed_outside
      );
    }
  }

  // Crucible Round 1 regression suite (F-1, F-2, F-3, F-4 + B_vol F-4 sibling & single-OOB F-2):
  //   F-1: isolated per-component B_vol accumulator across split h-bands (BUG3a) & 112-mode
  //        staircase f-bands (BUG3b) preserves O(1) E_vol = sqrt(3)/2 to 16 digits.
  //   F-2: nonfinite h[1]=+Inf + finite h[2]=1 preserves exact q_exp/f_exp on finite modes
  //        (BUG1, BUG1b, BUG1c) without 0*Inf contamination across bands.
  //   F-3: per-component 6-bit eb_nf_mask keeps unrelated finite wide-span E/B components
  //        band-peeled when another component is NaN (BUG2a, BUG2c, BUG2d).
  //   F-4: nonfinite f[1]=+Inf with wide-span E/B runs unmasked raw pass so nonzero q[1]*Inf =
  //        +Inf instead of band-masked 0.0*Inf = NaN (BUG5, BUG5b).
  {
    const double sqrt3_half = 0.5 * sqrt(3.0);
    const double c_bvol = 0.5 * sqrt(3.0) * 0.61237243569579452455;
    const double qnan = colless2_ieee_qnan();
    const double pos_inf = colless2_ieee_inf(false);
    const struct {
      const char *name;
      bool has_e;
      bool has_b;
      bool is_staircase;
      bool expect_all_finite;
      bool check_all112_vs_ker_ref;
      bool check_all112_vs_sgpu;
      bool check_posinf_vs_sgpu;
      int n_h;
      int h_idx[4];
      double h_val[4];
      int n_q;
      int q_idx[4];
      double q_val[4];
      int n_f;
      int f_idx[4];
      double f_val[4];
      int n_fin_chk;
      int fin_m[2];
      double fin_exp[2];
      int n_posinf_chk;
      int posinf_m[2];
    } r1_cases[] = {
      {
        .name = "crucible_f1_eb_cancel_split_h_bands",
        .has_e = true,
        .has_b = true,
        .is_staircase = false,
        .expect_all_finite = true,
        .check_all112_vs_ker_ref = true,
        .check_all112_vs_sgpu = true,
        .check_posinf_vs_sgpu = false,
        .n_h = 2,
        .h_idx = {1, 2},
        .h_val = {ldexp(1.0, 300), 1.0},
        .n_q = 2,
        .q_idx = {0, 40},
        .q_val = {ldexp(1.0, -100), 1.0},
        .n_f = 3,
        .f_idx = {0, 3, 4},
        .f_val = {ldexp(1.0, 104), ldexp(1.0, -200), ldexp(1.0, 100)},
        .n_fin_chk = 1,
        .fin_m = {11, -1},
        .fin_exp = {sqrt3_half, 0.0},
        .n_posinf_chk = 0,
        .posinf_m = {-1, -1},
      },
      {
        .name = "crucible_f1_bvol_staircase_cancel",
        .has_e = true,
        .has_b = true,
        .is_staircase = true,
        .expect_all_finite = true,
        .check_all112_vs_ker_ref = true,
        .check_all112_vs_sgpu = true,
        .check_posinf_vs_sgpu = false,
        .n_h = 2,
        .h_idx = {1, 2},
        .h_val = {1.0, 16.0},
        .n_q = 2,
        .q_idx = {0, 40},
        .q_val = {ldexp(1.0, -604), 1.0},
        .n_f = 2,
        .f_idx = {3, 4},
        .f_val = {ldexp(1.0, 608), ldexp(1.0, 604)},
        .n_fin_chk = 1,
        .fin_m = {11, -1},
        .fin_exp = {sqrt3_half, 0.0},
        .n_posinf_chk = 0,
        .posinf_m = {-1, -1},
      },
      {
        .name = "crucible_f2_bvol_h1_inf_wide_q",
        .has_e = false,
        .has_b = true,
        .is_staircase = false,
        .expect_all_finite = false,
        .check_all112_vs_ker_ref = true,
        .check_all112_vs_sgpu = false,
        .check_posinf_vs_sgpu = false,
        .n_h = 2,
        .h_idx = {1, 2},
        .h_val = {pos_inf, 1.0},
        .n_q = 2,
        .q_idx = {40, 41},
        .q_val = {ldexp(1.0, 800), ldexp(1.0, -760)},
        .n_f = 1,
        .f_idx = {0},
        .f_val = {1.0},
        .n_fin_chk = 1,
        .fin_m = {3, -1},
        .fin_exp = {c_bvol * ldexp(1.0, 800), 0.0},
        .n_posinf_chk = 0,
        .posinf_m = {-1, -1},
      },
      {
        .name = "crucible_f2_bvol_h1_inf_wide_f",
        .has_e = false,
        .has_b = true,
        .is_staircase = false,
        .expect_all_finite = false,
        .check_all112_vs_ker_ref = true,
        .check_all112_vs_sgpu = false,
        .check_posinf_vs_sgpu = false,
        .n_h = 2,
        .h_idx = {1, 2},
        .h_val = {pos_inf, 1.0},
        .n_q = 1,
        .q_idx = {40},
        .q_val = {2.0},
        .n_f = 2,
        .f_idx = {0, 1},
        .f_val = {ldexp(1.0, 1000), ldexp(1.0, -1000)},
        .n_fin_chk = 1,
        .fin_m = {3, -1},
        .fin_exp = {c_bvol * ldexp(1.0, 1001), 0.0},
        .n_posinf_chk = 0,
        .posinf_m = {-1, -1},
      },
      {
        .name = "crucible_f2_bvol_h1_inf_single_oob_q",
        .has_e = false,
        .has_b = true,
        .is_staircase = false,
        .expect_all_finite = false,
        .check_all112_vs_ker_ref = true,
        .check_all112_vs_sgpu = false,
        .check_posinf_vs_sgpu = false,
        .n_h = 2,
        .h_idx = {1, 2},
        .h_val = {pos_inf, 1.0},
        .n_q = 1,
        .q_idx = {40},
        .q_val = {ldexp(1.0, 800)},
        .n_f = 1,
        .f_idx = {0},
        .f_val = {1.0},
        .n_fin_chk = 1,
        .fin_m = {3, -1},
        .fin_exp = {c_bvol * ldexp(1.0, 800), 0.0},
        .n_posinf_chk = 0,
        .posinf_m = {-1, -1},
      },
      {
        .name = "crucible_f3_evol_wide_with_Ey_nan",
        .has_e = true,
        .has_b = false,
        .is_staircase = false,
        .expect_all_finite = false,
        .check_all112_vs_ker_ref = true,
        .check_all112_vs_sgpu = true,
        .check_posinf_vs_sgpu = false,
        .n_h = 0,
        .h_idx = {0},
        .h_val = {0.0},
        .n_q = 3,
        .q_idx = {0, 1, 8},
        .q_val = {ldexp(1.0, 800), ldexp(1.0, -760), qnan},
        .n_f = 1,
        .f_idx = {0},
        .f_val = {1.0},
        .n_fin_chk = 2,
        .fin_m = {3, 7},
        .fin_exp = {sqrt3_half * ldexp(1.0, 800), sqrt3_half * ldexp(1.0, -760)},
        .n_posinf_chk = 0,
        .posinf_m = {-1, -1},
      },
      {
        .name = "crucible_f3_evol_f_wide_with_Ey_nan",
        .has_e = true,
        .has_b = false,
        .is_staircase = false,
        .expect_all_finite = false,
        .check_all112_vs_ker_ref = true,
        .check_all112_vs_sgpu = true,
        .check_posinf_vs_sgpu = false,
        .n_h = 0,
        .h_idx = {0},
        .h_val = {0.0},
        .n_q = 2,
        .q_idx = {0, 8},
        .q_val = {2.0, qnan},
        .n_f = 2,
        .f_idx = {0, 1},
        .f_val = {ldexp(1.0, 1000), ldexp(1.0, -1000)},
        .n_fin_chk = 2,
        .fin_m = {3, 7},
        .fin_exp = {sqrt3_half * ldexp(1.0, 1001), sqrt3_half * ldexp(1.0, -999)},
        .n_posinf_chk = 0,
        .posinf_m = {-1, -1},
      },
      {
        .name = "crucible_f3_bvol_Bx_wide_with_By_nan",
        .has_e = false,
        .has_b = true,
        .is_staircase = false,
        .expect_all_finite = false,
        .check_all112_vs_ker_ref = false,
        .check_all112_vs_sgpu = true,
        .check_posinf_vs_sgpu = false,
        .n_h = 2,
        .h_idx = {2, 3},
        .h_val = {1.0, 1.0},
        .n_q = 3,
        .q_idx = {24, 25, 32},
        .q_val = {ldexp(1.0, 800), ldexp(1.0, -760), qnan},
        .n_f = 1,
        .f_idx = {0},
        .f_val = {1.0},
        .n_fin_chk = 2,
        .fin_m = {4, 9},
        .fin_exp = {c_bvol * ldexp(1.0, 800), c_bvol * ldexp(1.0, -760)},
        .n_posinf_chk = 0,
        .posinf_m = {-1, -1},
      },
      {
        .name = "crucible_f4_evol_wide_q_f1_inf",
        .has_e = true,
        .has_b = false,
        .is_staircase = false,
        .expect_all_finite = false,
        .check_all112_vs_ker_ref = false,
        .check_all112_vs_sgpu = false,
        .check_posinf_vs_sgpu = true,
        .n_h = 0,
        .h_idx = {0},
        .h_val = {0.0},
        .n_q = 2,
        .q_idx = {0, 1},
        .q_val = {ldexp(1.0, 800), ldexp(1.0, -760)},
        .n_f = 2,
        .f_idx = {0, 1},
        .f_val = {1.0, pos_inf},
        .n_fin_chk = 0,
        .fin_m = {-1, -1},
        .fin_exp = {0.0, 0.0},
        .n_posinf_chk = 1,
        .posinf_m = {3, -1},
      },
      {
        .name = "crucible_f4_bvol_wide_q_f1_inf",
        .has_e = false,
        .has_b = true,
        .is_staircase = false,
        .expect_all_finite = false,
        .check_all112_vs_ker_ref = false,
        .check_all112_vs_sgpu = false,
        .check_posinf_vs_sgpu = false,
        .n_h = 1,
        .h_idx = {2},
        .h_val = {1.0},
        .n_q = 2,
        .q_idx = {40, 41},
        .q_val = {ldexp(1.0, 800), ldexp(1.0, -760)},
        .n_f = 2,
        .f_idx = {0, 1},
        .f_val = {1.0, pos_inf},
        .n_fin_chk = 0,
        .fin_m = {-1, -1},
        .fin_exp = {0.0, 0.0},
        .n_posinf_chk = 1,
        .posinf_m = {3, -1},
      },
    };

    for (size_t ic = 0; ic < sizeof(r1_cases) / sizeof(r1_cases[0]); ++ic) {
      gkyl_array_clear(hamil_h, 0.0);
      gkyl_array_clear(qmem_h, 0.0);
      gkyl_array_clear(fin_h, 0.0);
      gkyl_array_clear(rhs_ker_ref, 0.0);

      struct gkyl_range_iter it;
      if (r1_cases[ic].n_h > 0) {
        gkyl_range_iter_init(&it, &vrng);
        while (gkyl_range_iter_next(&it)) {
          double *h = (double *)gkyl_array_fetch(hamil_h, gkyl_range_idx(&vrng, it.idx));
          for (int k = 0; k < r1_cases[ic].n_h; ++k) {
            h[r1_cases[ic].h_idx[k]] = r1_cases[ic].h_val[k];
          }
        }
      }
      gkyl_range_iter_init(&it, &crng_ext);
      while (gkyl_range_iter_next(&it)) {
        double *q = (double *)gkyl_array_fetch(qmem_h, gkyl_range_idx(&crng_ext, it.idx));
        for (int k = 0; k < r1_cases[ic].n_q; ++k) {
          q[r1_cases[ic].q_idx[k]] = r1_cases[ic].q_val[k];
        }
      }
      gkyl_range_iter_init(&it, &prng_ext);
      while (gkyl_range_iter_next(&it)) {
        double *f = (double *)gkyl_array_fetch(fin_h, gkyl_range_idx(&prng_ext, it.idx));
        if (r1_cases[ic].is_staircase) {
          int exp_cur = 996;
          for (int k = 5; k < pbasis.num_basis && exp_cur >= 600; ++k) {
            if (k == 11 || k == 18 || k == 19) {
              continue;
            }
            f[k] = ldexp(1.0, exp_cur);
            exp_cur -= 4;
          }
        }
        for (int k = 0; k < r1_cases[ic].n_f; ++k) {
          f[r1_cases[ic].f_idx[k]] = r1_cases[ic].f_val[k];
        }
      }
      gkyl_array_copy(hamil_d, hamil_h);
      gkyl_array_copy(qmem_d, qmem_h);
      gkyl_array_copy(fin_d, fin_h);

      gkyl_array_clear(cfl_cpu, 0.0);
      gkyl_array_clear(rhs_cpu, 0.0);
      gkyl_array_clear(cfl_sgpu_d, 0.0);
      gkyl_array_clear(rhs_sgpu_d, 0.0);
      gkyl_array_clear(cfl_m1_d, 0.0);
      gkyl_array_clear(rhs_m1_d, 0.0);
      gkyl_array_clear(cfl_m2_d, 0.0);
      gkyl_array_clear(rhs_m2_d, 0.0);

      // Direct stock C volume kernel reference matching M1/M2 active-B dispatch.
      {
        const double w_zero[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
        const double dx_arr[5] = {2.0, 2.0, 2.0, 2.0, 2.0};
        const double jp_id[6] = {1.0, 0.0, 0.0, 1.0, 0.0, 0.0};
        gkyl_range_iter_init(&it, &prng);
        while (gkyl_range_iter_next(&it)) {
          long plin = gkyl_range_idx(&prng_ext, it.idx);
          long clin = gkyl_range_idx(&crng_ext, it.idx);
          long vlin = gkyl_range_idx(&vrng, it.idx + 2);
          const double *jv_ptr = (const double *)gkyl_array_cfetch(vmap_h->jacob_vel, vlin);
          const double *f_ptr = (const double *)gkyl_array_cfetch(fin_h, plin);
          const double *q_ptr = (const double *)gkyl_array_cfetch(qmem_h, clin);
          const double *h_ptr = (const double *)gkyl_array_cfetch(hamil_h, vlin);
          double *ref_ptr = (double *)gkyl_array_fetch(rhs_ker_ref, plin);
          vlasov_hamil_vel_sparse_vol_2x3v_ser_p2(
            w_zero, dx_arr, NULL, jp_id, jv_ptr, NULL, h_ptr, f_ptr, NULL, ref_ptr
          );
          if (r1_cases[ic].has_e) {
            vlasov_E_vol_2x3v_ser_p2(w_zero, dx_arr, jv_ptr, q_ptr, f_ptr, ref_ptr);
          }
          if (r1_cases[ic].has_b) {
            bool bx = false, by = false, bz = false;
            for (int c = 0; c < 8; ++c) {
              if (q_ptr[24 + c] != 0.0 || colless2_is_ieee_nonfinite(q_ptr[24 + c])) {
                bx = true;
              }
              if (q_ptr[32 + c] != 0.0 || colless2_is_ieee_nonfinite(q_ptr[32 + c])) {
                by = true;
              }
              if (q_ptr[40 + c] != 0.0 || colless2_is_ieee_nonfinite(q_ptr[40 + c])) {
                bz = true;
              }
            }
            if (bx) {
              vlasov_Bx_hamil_vel_sparse_vol_2x3v_ser_p2(
                w_zero, dx_arr, jv_ptr, h_ptr, q_ptr, f_ptr, ref_ptr
              );
            }
            if (by) {
              vlasov_By_hamil_vel_sparse_vol_2x3v_ser_p2(
                w_zero, dx_arr, jv_ptr, h_ptr, q_ptr, f_ptr, ref_ptr
              );
            }
            if (bz) {
              vlasov_Bz_hamil_vel_sparse_vol_2x3v_ser_p2(
                w_zero, dx_arr, jv_ptr, h_ptr, q_ptr, f_ptr, ref_ptr
              );
            }
          }
        }
      }

      struct gkyl_dg_vlasov_inp eqn_inp_h = {
        .conf_basis = &cbasis,
        .phase_basis = &pbasis,
        .conf_range = &crng,
        .hamil_range = &vrng,
        .phase_range = &prng,
        .vel_map = vmap_h,
        .pos_map = pmap_h,
        .skip_cell_thresh = 0.0,
        .model_id = GKYL_MODEL_DEFAULT,
        .hamil_id = GKYL_HAMIL_VEL_SPARSE,
        .has_E = r1_cases[ic].has_e,
        .has_phi = false,
        .has_B = r1_cases[ic].has_b,
        .has_rad = false,
        .poisson_tensor_conf = ptens_h,
        .hamil = hamil_h,
        .qmem = qmem_h,
        .pot_tot = NULL,
        .conf_flux_surf = NULL,
        .vel_flux_surf = vf_cpu,
        .f_no_J = NULL,
        .rad = NULL,
        .use_lo = false,
        .use_gpu = false,
      };
      struct gkyl_dg_vlasov_inp eqn_inp_d = eqn_inp_h;
      eqn_inp_d.vel_map = vmap_d;
      eqn_inp_d.pos_map = pmap_d;
      eqn_inp_d.poisson_tensor_conf = ptens_d;
      eqn_inp_d.hamil = hamil_d;
      eqn_inp_d.qmem = qmem_d;
      eqn_inp_d.vel_flux_surf = vf_d;
      eqn_inp_d.use_gpu = true;

      struct gkyl_dg_eqn *eqn_h = gkyl_dg_vlasov_inew(&eqn_inp_h);
      struct gkyl_dg_eqn *eqn_d = gkyl_dg_vlasov_inew(&eqn_inp_d);
      struct gkyl_hyper_dg *hdg_h =
        gkyl_hyper_dg_new(&pgrid, &pbasis, eqn_h, 0, up_dirs, zf, 1, false);
      struct gkyl_hyper_dg *hdg_d =
        gkyl_hyper_dg_new(&pgrid, &pbasis, eqn_d, 0, up_dirs, zf, 1, true);
      gkyl_hyper_dg_advance(hdg_h, &prng, fin_h, cfl_cpu, rhs_cpu);
      gkyl_hyper_dg_advance(hdg_d, &prng, fin_d, cfl_sgpu_d, rhs_sgpu_d);
      gkyl_hyper_dg_release(hdg_h);
      gkyl_hyper_dg_release(hdg_d);
      gkyl_dg_eqn_release(eqn_h);
      gkyl_dg_eqn_release(eqn_d);
      gkyl_array_copy(rhs_sgpu_h, rhs_sgpu_d);

      struct gkyl_dg_vlasov_colless_2x3v_p2_inp inp = {
        .phase_grid = &pgrid,
        .conf_range = &crng,
        .vel_range = &vrng,
        .hamil_range = &vrng,
        .phase_range = &prng,
        .hamil = hamil_d,
        .qmem = qmem_d,
        .jacob_pos = pmap_d->jacob_pos,
        .jacob_vel = vmap_d->jacob_vel,
        .jacob_vel_surf = vmap_d->jacob_vel_surf,
        .skip_cell_thresh = 0.0,
        .has_E = r1_cases[ic].has_e,
        .has_B = r1_cases[ic].has_b,
        .overwrite_rhs = true,
        .overwrite_cflrate = true,
      };
      memcpy(inp.zero_flux_flags, zf, sizeof(zf));
      gkyl_dg_vlasov_colless_2x3v_p2_hyper_dg_cu(&inp, fin_d, vf_d, cfl_m1_d, rhs_m1_d);
      gkyl_dg_vlasov_colless_2x3v_p2_fused_advance_cu(&inp, fin_d, cfl_m2_d, rhs_m2_d, NULL);
      gkyl_array_copy(rhs_m1_h, rhs_m1_d);
      gkyl_array_copy(rhs_m2_h, rhs_m2_d);

      gkyl_range_iter_init(&it, &prng);
      while (gkyl_range_iter_next(&it)) {
        long lin = gkyl_range_idx(&prng_ext, it.idx);
        const double *rk = (const double *)gkyl_array_cfetch(rhs_ker_ref, lin);
        const double *rc = (const double *)gkyl_array_cfetch(rhs_cpu, lin);
        const double *rg = (const double *)gkyl_array_cfetch(rhs_sgpu_h, lin);
        const double *r1 = (const double *)gkyl_array_cfetch(rhs_m1_h, lin);
        const double *r2 = (const double *)gkyl_array_cfetch(rhs_m2_h, lin);

        for (int k = 0; k < r1_cases[ic].n_fin_chk; ++k) {
          const int cm = r1_cases[ic].fin_m[k];
          const double exp_v = r1_cases[ic].fin_exp[k];
          TEST_CHECK(
            !colless2_is_ieee_nonfinite(rk[cm]) && !colless2_is_ieee_nonfinite(rc[cm]) &&
            !colless2_is_ieee_nonfinite(rg[cm]) && !colless2_is_ieee_nonfinite(r1[cm]) &&
            !colless2_is_ieee_nonfinite(r2[cm])
          );
          const double rel_k = fabs(rk[cm] - exp_v) / fabs(exp_v);
          const double rel_c = fabs(rc[cm] - exp_v) / fabs(exp_v);
          const double rel_g = fabs(rg[cm] - exp_v) / fabs(exp_v);
          const double rel_1 = fabs(r1[cm] - exp_v) / fabs(exp_v);
          const double rel_2 = fabs(r2[cm] - exp_v) / fabs(exp_v);
          TEST_CHECK(
            rel_k <= 1.0e-12 && rel_c <= 1.0e-12 && rel_g <= 1.0e-12 && rel_1 <= 1.0e-12 &&
            rel_2 <= 1.0e-12
          );
          TEST_MSG(
            "%s: rhs[%d] expected=%.17g ker=%.17g (%.3e) cpu=%.17g (%.3e) sgpu=%.17g (%.3e) "
            "m1=%.17g (%.3e) m2=%.17g (%.3e)",
            r1_cases[ic].name, cm, exp_v, rk[cm], rel_k, rc[cm], rel_c, rg[cm], rel_g, r1[cm],
            rel_1, r2[cm], rel_2
          );
        }

        for (int k = 0; k < r1_cases[ic].n_posinf_chk; ++k) {
          const int cm = r1_cases[ic].posinf_m[k];
          const uint64_t pinf_bits = 0x7ff0000000000000ULL;
          TEST_CHECK(
            colless2_d2u64(rk[cm]) == pinf_bits && colless2_d2u64(r1[cm]) == pinf_bits &&
            colless2_d2u64(r2[cm]) == pinf_bits
          );
          TEST_MSG(
            "%s: rhs[%d] expected +Inf got ker=%.17g m1=%.17g m2=%.17g", r1_cases[ic].name, cm,
            rk[cm], r1[cm], r2[cm]
          );
          if (r1_cases[ic].check_posinf_vs_sgpu) {
            TEST_CHECK(colless2_d2u64(rc[cm]) == pinf_bits && colless2_d2u64(rg[cm]) == pinf_bits);
            TEST_MSG(
              "%s: rhs[%d] expected +Inf on stock hdg got cpu=%.17g sgpu=%.17g", r1_cases[ic].name,
              cm, rc[cm], rg[cm]
            );
          }
        }

        for (int m = 0; m < pbasis.num_basis; ++m) {
          const bool nf_1 = colless2_is_ieee_nonfinite(r1[m]);
          const bool nf_2 = colless2_is_ieee_nonfinite(r2[m]);
          if (r1_cases[ic].expect_all_finite) {
            TEST_CHECK(
              !colless2_is_ieee_nonfinite(rc[m]) && !colless2_is_ieee_nonfinite(rg[m]) && !nf_1 &&
              !nf_2
            );
            TEST_MSG(
              "%s: unexpected nonfinite rhs[%d] cpu=%.17g sgpu=%.17g m1=%.17g m2=%.17g",
              r1_cases[ic].name, m, rc[m], rg[m], r1[m], r2[m]
            );
          }
          // M1 vs M2 must agree on every mode (finite to <= 1e-12, nonfinite exact class).
          TEST_CHECK(nf_1 == nf_2);
          if (nf_1) {
            TEST_CHECK(colless2_ieee_nonfin_class_eq(r1[m], r2[m]));
            TEST_MSG(
              "%s: M1 vs M2 nonfinite mismatch rhs[%d] m1=%.17g m2=%.17g", r1_cases[ic].name, m,
              r1[m], r2[m]
            );
          } else {
            const double scale12 = (fabs(r1[m]) > 0.0) ? fabs(r1[m]) : 1.0;
            const double err12 = fabs(r2[m] - r1[m]) / scale12;
            TEST_CHECK(err12 <= 1.0e-12);
            TEST_MSG(
              "%s: M1 vs M2 finite mismatch rhs[%d] m1=%.17g m2=%.17g (%.3e)", r1_cases[ic].name, m,
              r1[m], r2[m], err12
            );
          }
          if (r1_cases[ic].check_all112_vs_ker_ref) {
            const bool nf_k = colless2_is_ieee_nonfinite(rk[m]);
            if (nf_k) {
              TEST_CHECK(
                colless2_ieee_nonfin_class_eq(rk[m], r1[m]) &&
                colless2_ieee_nonfin_class_eq(rk[m], r2[m])
              );
              TEST_MSG(
                "%s: ker_ref nonfinite mismatch rhs[%d] ker=%.17g m1=%.17g m2=%.17g",
                r1_cases[ic].name, m, rk[m], r1[m], r2[m]
              );
            } else {
              TEST_CHECK(!nf_1 && !nf_2);
              const double scale = (fabs(rk[m]) > 0.0) ? fabs(rk[m]) : 1.0;
              const double err_1 = fabs(r1[m] - rk[m]) / scale;
              const double err_2 = fabs(r2[m] - rk[m]) / scale;
              TEST_CHECK(err_1 <= 1.0e-12 && err_2 <= 1.0e-12);
              TEST_MSG(
                "%s: ker_ref finite mismatch rhs[%d] ker=%.17g m1=%.17g (%.3e) m2=%.17g (%.3e)",
                r1_cases[ic].name, m, rk[m], r1[m], err_1, r2[m], err_2
              );
            }
          }
          if (r1_cases[ic].check_all112_vs_sgpu) {
            const bool nf_g = colless2_is_ieee_nonfinite(rg[m]);
            if (nf_g) {
              TEST_CHECK(
                colless2_ieee_nonfin_class_eq(rg[m], r1[m]) &&
                colless2_ieee_nonfin_class_eq(rg[m], r2[m])
              );
              TEST_MSG(
                "%s: sgpu nonfinite mismatch rhs[%d] sgpu=%.17g m1=%.17g m2=%.17g",
                r1_cases[ic].name, m, rg[m], r1[m], r2[m]
              );
            } else {
              TEST_CHECK(!nf_1 && !nf_2);
              const double scale = (fabs(rg[m]) > 0.0) ? fabs(rg[m]) : 1.0;
              const double err_1 = fabs(r1[m] - rg[m]) / scale;
              const double err_2 = fabs(r2[m] - rg[m]) / scale;
              TEST_CHECK(err_1 <= 1.0e-12 && err_2 <= 1.0e-12);
              TEST_MSG(
                "%s: sgpu finite mismatch rhs[%d] sgpu=%.17g m1=%.17g (%.3e) m2=%.17g (%.3e)",
                r1_cases[ic].name, m, rg[m], r1[m], err_1, r2[m], err_2
              );
            }
          }
        }
      }

      if (r1_cases[ic].expect_all_finite) {
        struct gkyl_unit_array_diff d_m12 =
          gkyl_unit_array_compare(rhs_m1_h, rhs_m2_h, &prng_ext, &prng);
        struct gkyl_unit_array_diff d_m1_cpu =
          gkyl_unit_array_compare(rhs_cpu, rhs_m1_h, &prng_ext, &prng);
        struct gkyl_unit_array_diff d_m1_gpu =
          gkyl_unit_array_compare(rhs_sgpu_h, rhs_m1_h, &prng_ext, &prng);
        struct gkyl_unit_array_diff d_m2_cpu =
          gkyl_unit_array_compare(rhs_cpu, rhs_m2_h, &prng_ext, &prng);
        struct gkyl_unit_array_diff d_m2_gpu =
          gkyl_unit_array_compare(rhs_sgpu_h, rhs_m2_h, &prng_ext, &prng);
        TEST_CHECK(gkyl_unit_array_diff_ok(&d_m12, 1.0e-12));
        TEST_MSG(
          "%s M2 vs M1: rel_l2=%.3e max_abs=%.3e nonfin=%ld out=%ld", r1_cases[ic].name,
          d_m12.rel_l2, d_m12.max_abs, d_m12.nonfinite, d_m12.changed_outside
        );
        TEST_CHECK(gkyl_unit_array_diff_ok(&d_m1_cpu, 1.0e-12));
        TEST_MSG(
          "%s M1 vs stock CPU: rel_l2=%.3e max_abs=%.3e nonfin=%ld out=%ld", r1_cases[ic].name,
          d_m1_cpu.rel_l2, d_m1_cpu.max_abs, d_m1_cpu.nonfinite, d_m1_cpu.changed_outside
        );
        TEST_CHECK(gkyl_unit_array_diff_ok(&d_m1_gpu, 1.0e-12));
        TEST_MSG(
          "%s M1 vs stock GPU: rel_l2=%.3e max_abs=%.3e nonfin=%ld out=%ld", r1_cases[ic].name,
          d_m1_gpu.rel_l2, d_m1_gpu.max_abs, d_m1_gpu.nonfinite, d_m1_gpu.changed_outside
        );
        TEST_CHECK(gkyl_unit_array_diff_ok(&d_m2_cpu, 1.0e-12));
        TEST_MSG(
          "%s M2 vs stock CPU: rel_l2=%.3e max_abs=%.3e nonfin=%ld out=%ld", r1_cases[ic].name,
          d_m2_cpu.rel_l2, d_m2_cpu.max_abs, d_m2_cpu.nonfinite, d_m2_cpu.changed_outside
        );
        TEST_CHECK(gkyl_unit_array_diff_ok(&d_m2_gpu, 1.0e-12));
        TEST_MSG(
          "%s M2 vs stock GPU: rel_l2=%.3e max_abs=%.3e nonfin=%ld out=%ld", r1_cases[ic].name,
          d_m2_gpu.rel_l2, d_m2_gpu.max_abs, d_m2_gpu.nonfinite, d_m2_gpu.changed_outside
        );
      }
    }
  }

  // Crucible Round 2 regression suite (F-8, F-9, and proactive E_vol siblings):
  //   F-8: M2 B_vol routes f_has_nf_b unconditionally into colless2_bvol_band_peeled_struct so
  //        in-band B_m + OOB h/rdx + huge/tiny finite f with unrelated f[111]=NaN never overflows
  //        or underflows inside fast_b_mask (R2_A1, R2_A2, R2_A3).
  //   F-9: colless2_bvol_band_peeled_struct & M1 B_vol keep Phase-0 finite band peeling active on
  //        nonfinite f and/or nonfinite h, with normalized-finite Phase 1 so raw r_a * h never
  //        overflows/underflows finite modes (R2_B1, R2_B2, R2_B3, R2_B4).
  //   E_vol siblings: colless2_evol_band_peeled_dir & M1/M2 E_vol keep Phase-0 finite peeling
  //        active when f has nonfinite entries (same-u or cross-u) with normalized-E Phase 1.
  {
    const double sqrt3_half = 0.5 * sqrt(3.0);
    const double sqrt15_half = 0.5 * sqrt(15.0);
    const double sqrt3_5 = sqrt(3.0 / 5.0);
    const double c_bvol = 0.5 * sqrt(3.0) * 0.61237243569579452455;
    const double qnan = colless2_ieee_qnan();
    const double pos_inf = colless2_ieee_inf(false);
    const struct {
      const char *name;
      bool has_e;
      bool has_b;
      bool check_stock_ref;
      bool check_all112_vs_sgpu;
      double dx2;
      int n_h;
      int h_idx[4];
      double h_val[4];
      int n_q;
      int q_idx[4];
      double q_val[4];
      int n_f;
      int f_idx[4];
      double f_val[4];
      int fin_m;
      double fin_exp;
    } r2_f8_f9_cases[] = {
      {
        .name = "crucible_f8_m2_bvol_fast_overflow_f_nf",
        .has_e = false,
        .has_b = true,
        .check_stock_ref = true,
        .check_all112_vs_sgpu = false,
        .dx2 = 2.0,
        .n_h = 1,
        .h_idx = {2},
        .h_val = {ldexp(1.0, -500)},
        .n_q = 1,
        .q_idx = {40},
        .q_val = {ldexp(1.0, 200)},
        .n_f = 2,
        .f_idx = {0, 111},
        .f_val = {ldexp(1.0, 900), qnan},
        .fin_m = 3,
        .fin_exp = c_bvol * ldexp(1.0, 600),
      },
      {
        .name = "crucible_f8_m2_bvol_fast_underflow_f_nf",
        .has_e = false,
        .has_b = true,
        .check_stock_ref = true,
        .check_all112_vs_sgpu = false,
        .dx2 = 2.0,
        .n_h = 1,
        .h_idx = {2},
        .h_val = {ldexp(1.0, 500)},
        .n_q = 1,
        .q_idx = {40},
        .q_val = {ldexp(1.0, -200)},
        .n_f = 2,
        .f_idx = {0, 111},
        .f_val = {ldexp(1.0, -900), qnan},
        .fin_m = 3,
        .fin_exp = c_bvol * ldexp(1.0, -600),
      },
      {
        .name = "crucible_f8_m2_bvol_fast_rdx_oob_f_nf",
        .has_e = false,
        .has_b = true,
        .check_stock_ref = true,
        .check_all112_vs_sgpu = false,
        .dx2 = ldexp(1.0, 501),
        .n_h = 1,
        .h_idx = {2},
        .h_val = {1.0},
        .n_q = 1,
        .q_idx = {40},
        .q_val = {ldexp(1.0, 200)},
        .n_f = 2,
        .f_idx = {0, 111},
        .f_val = {ldexp(1.0, 900), qnan},
        .fin_m = 3,
        .fin_exp = c_bvol * ldexp(1.0, 600),
      },
      {
        .name = "crucible_f9_m1_bvol_h_nf_overflow",
        .has_e = false,
        .has_b = true,
        .check_stock_ref = true,
        .check_all112_vs_sgpu = false,
        .dx2 = ldexp(1.0, -700),
        .n_h = 2,
        .h_idx = {1, 2},
        .h_val = {pos_inf, ldexp(1.0, 500)},
        .n_q = 1,
        .q_idx = {40},
        .q_val = {ldexp(1.0, -700)},
        .n_f = 1,
        .f_idx = {0},
        .f_val = {1.0},
        .fin_m = 3,
        .fin_exp = c_bvol * ldexp(1.0, 501),
      },
      {
        .name = "crucible_f9_bvol_f_nf_overflow",
        .has_e = false,
        .has_b = true,
        .check_stock_ref = true,
        .check_all112_vs_sgpu = false,
        .dx2 = ldexp(1.0, -700),
        .n_h = 1,
        .h_idx = {2},
        .h_val = {ldexp(1.0, 500)},
        .n_q = 1,
        .q_idx = {40},
        .q_val = {ldexp(1.0, -700)},
        .n_f = 2,
        .f_idx = {0, 111},
        .f_val = {1.0, qnan},
        .fin_m = 3,
        .fin_exp = c_bvol * ldexp(1.0, 501),
      },
      {
        .name = "crucible_f9_bvol_f_nf_underflow",
        .has_e = false,
        .has_b = true,
        .check_stock_ref = true,
        .check_all112_vs_sgpu = false,
        .dx2 = ldexp(1.0, 702),
        .n_h = 1,
        .h_idx = {2},
        .h_val = {ldexp(1.0, -500)},
        .n_q = 1,
        .q_idx = {40},
        .q_val = {ldexp(1.0, 700)},
        .n_f = 2,
        .f_idx = {0, 111},
        .f_val = {1.0, qnan},
        .fin_m = 3,
        .fin_exp = c_bvol * ldexp(1.0, -501),
      },
      {
        .name = "crucible_f9_m1_bvol_h_nf_underflow",
        .has_e = false,
        .has_b = true,
        .check_stock_ref = true,
        .check_all112_vs_sgpu = false,
        .dx2 = ldexp(1.0, 702),
        .n_h = 2,
        .h_idx = {1, 2},
        .h_val = {pos_inf, ldexp(1.0, -500)},
        .n_q = 1,
        .q_idx = {40},
        .q_val = {ldexp(1.0, 700)},
        .n_f = 1,
        .f_idx = {0},
        .f_val = {1.0},
        .fin_m = 3,
        .fin_exp = c_bvol * ldexp(1.0, -501),
      },
      {
        .name = "crucible_f9_evol_same_u_f_nf_extreme",
        .has_e = true,
        .has_b = false,
        .check_stock_ref = true,
        .check_all112_vs_sgpu = true,
        .dx2 = ldexp(1.0, -700),
        .n_h = 0,
        .h_idx = {0},
        .h_val = {0.0},
        .n_q = 1,
        .q_idx = {0},
        .q_val = {ldexp(1.0, -700)},
        .n_f = 3,
        .f_idx = {0, 1, 3},
        .f_val = {ldexp(1.0, 500), qnan, ldexp(1.0, 500)},
        .fin_m = 18,
        .fin_exp = sqrt15_half * ldexp(1.0, 501),
      },
      {
        .name = "crucible_f9_evol_3mode_dblmax_f_nf",
        .has_e = true,
        .has_b = false,
        .check_stock_ref = false,
        .check_all112_vs_sgpu = false,
        .dx2 = 2.0,
        .n_h = 0,
        .h_idx = {0},
        .h_val = {0.0},
        .n_q = 3,
        .q_idx = {0, 4, 5},
        .q_val = {1.5e308, 1.5e308, 1.5e308},
        .n_f = 2,
        .f_idx = {6, 111},
        .f_val = {ldexp(1.0, -500), qnan},
        .fin_m = 21,
        .fin_exp = (sqrt3_half + 2.0 * sqrt3_5) * (1.5e308 * ldexp(1.0, -500)),
      },
    };

    for (size_t ic = 0; ic < sizeof(r2_f8_f9_cases) / sizeof(r2_f8_f9_cases[0]); ++ic) {
      double plo_c[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
      double phi_c[5] = {2.0, 2.0, r2_f8_f9_cases[ic].dx2, 2.0, 2.0};
      struct gkyl_rect_grid vgrid_c, pgrid_c;
      struct gkyl_range vrng_c, vrng_ext_c, prng_c, prng_ext_c;
      gkyl_rect_grid_init(&vgrid_c, vdim, plo_c + 2, phi_c + 2, cells + 2);
      gkyl_create_grid_ranges(&vgrid_c, vghost, &vrng_ext_c, &vrng_c);
      gkyl_rect_grid_init(&pgrid_c, pdim, plo_c, phi_c, cells);
      gkyl_create_grid_ranges(&pgrid_c, pghost, &prng_ext_c, &prng_c);

      struct gkyl_vlasov_velocity_map *vmap_hc =
        gkyl_vlasov_velocity_map_new(&vgrid_c, &vrng_c, &vbasis, vmap_inp, false, false);
      struct gkyl_vlasov_velocity_map *vmap_dc =
        gkyl_vlasov_velocity_map_new(&vgrid_c, &vrng_c, &vbasis, vmap_inp, false, true);

      gkyl_array_clear(hamil_h, 0.0);
      gkyl_array_clear(qmem_h, 0.0);
      gkyl_array_clear(fin_h, 0.0);
      gkyl_array_clear(rhs_ker_ref, 0.0);

      struct gkyl_range_iter it;
      if (r2_f8_f9_cases[ic].n_h > 0) {
        gkyl_range_iter_init(&it, &vrng_c);
        while (gkyl_range_iter_next(&it)) {
          double *h = (double *)gkyl_array_fetch(hamil_h, gkyl_range_idx(&vrng_c, it.idx));
          for (int k = 0; k < r2_f8_f9_cases[ic].n_h; ++k) {
            h[r2_f8_f9_cases[ic].h_idx[k]] = r2_f8_f9_cases[ic].h_val[k];
          }
        }
      }
      gkyl_range_iter_init(&it, &crng_ext);
      while (gkyl_range_iter_next(&it)) {
        double *q = (double *)gkyl_array_fetch(qmem_h, gkyl_range_idx(&crng_ext, it.idx));
        for (int k = 0; k < r2_f8_f9_cases[ic].n_q; ++k) {
          q[r2_f8_f9_cases[ic].q_idx[k]] = r2_f8_f9_cases[ic].q_val[k];
        }
      }
      gkyl_range_iter_init(&it, &prng_ext_c);
      while (gkyl_range_iter_next(&it)) {
        double *f = (double *)gkyl_array_fetch(fin_h, gkyl_range_idx(&prng_ext_c, it.idx));
        for (int k = 0; k < r2_f8_f9_cases[ic].n_f; ++k) {
          f[r2_f8_f9_cases[ic].f_idx[k]] = r2_f8_f9_cases[ic].f_val[k];
        }
      }
      gkyl_array_copy(hamil_d, hamil_h);
      gkyl_array_copy(qmem_d, qmem_h);
      gkyl_array_copy(fin_d, fin_h);

      gkyl_array_clear(cfl_cpu, 0.0);
      gkyl_array_clear(rhs_cpu, 0.0);
      gkyl_array_clear(cfl_sgpu_d, 0.0);
      gkyl_array_clear(rhs_sgpu_d, 0.0);
      gkyl_array_clear(cfl_m1_d, 0.0);
      gkyl_array_clear(rhs_m1_d, 0.0);
      gkyl_array_clear(cfl_m2_d, 0.0);
      gkyl_array_clear(rhs_m2_d, 0.0);

      // Direct stock C volume kernel reference matching M1/M2 active-B dispatch.
      {
        const double w_zero[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
        const double dx_arr[5] = {2.0, 2.0, r2_f8_f9_cases[ic].dx2, 2.0, 2.0};
        const double jp_id[6] = {1.0, 0.0, 0.0, 1.0, 0.0, 0.0};
        gkyl_range_iter_init(&it, &prng_c);
        while (gkyl_range_iter_next(&it)) {
          long plin = gkyl_range_idx(&prng_ext_c, it.idx);
          long clin = gkyl_range_idx(&crng_ext, it.idx);
          long vlin = gkyl_range_idx(&vrng_c, it.idx + 2);
          const double *jv_ptr = (const double *)gkyl_array_cfetch(vmap_hc->jacob_vel, vlin);
          const double *f_ptr = (const double *)gkyl_array_cfetch(fin_h, plin);
          const double *q_ptr = (const double *)gkyl_array_cfetch(qmem_h, clin);
          const double *h_ptr = (const double *)gkyl_array_cfetch(hamil_h, vlin);
          double *ref_ptr = (double *)gkyl_array_fetch(rhs_ker_ref, plin);
          vlasov_hamil_vel_sparse_vol_2x3v_ser_p2(
            w_zero, dx_arr, NULL, jp_id, jv_ptr, NULL, h_ptr, f_ptr, NULL, ref_ptr
          );
          if (r2_f8_f9_cases[ic].has_e) {
            vlasov_E_vol_2x3v_ser_p2(w_zero, dx_arr, jv_ptr, q_ptr, f_ptr, ref_ptr);
          }
          if (r2_f8_f9_cases[ic].has_b) {
            bool bx = false, by = false, bz = false;
            for (int c = 0; c < 8; ++c) {
              if (q_ptr[24 + c] != 0.0 || colless2_is_ieee_nonfinite(q_ptr[24 + c])) {
                bx = true;
              }
              if (q_ptr[32 + c] != 0.0 || colless2_is_ieee_nonfinite(q_ptr[32 + c])) {
                by = true;
              }
              if (q_ptr[40 + c] != 0.0 || colless2_is_ieee_nonfinite(q_ptr[40 + c])) {
                bz = true;
              }
            }
            if (bx) {
              vlasov_Bx_hamil_vel_sparse_vol_2x3v_ser_p2(
                w_zero, dx_arr, jv_ptr, h_ptr, q_ptr, f_ptr, ref_ptr
              );
            }
            if (by) {
              vlasov_By_hamil_vel_sparse_vol_2x3v_ser_p2(
                w_zero, dx_arr, jv_ptr, h_ptr, q_ptr, f_ptr, ref_ptr
              );
            }
            if (bz) {
              vlasov_Bz_hamil_vel_sparse_vol_2x3v_ser_p2(
                w_zero, dx_arr, jv_ptr, h_ptr, q_ptr, f_ptr, ref_ptr
              );
            }
          }
        }
      }

      struct gkyl_dg_vlasov_inp eqn_inp_hc = {
        .conf_basis = &cbasis,
        .phase_basis = &pbasis,
        .conf_range = &crng,
        .hamil_range = &vrng_c,
        .phase_range = &prng_c,
        .vel_map = vmap_hc,
        .pos_map = pmap_h,
        .skip_cell_thresh = 0.0,
        .model_id = GKYL_MODEL_DEFAULT,
        .hamil_id = GKYL_HAMIL_VEL_SPARSE,
        .has_E = r2_f8_f9_cases[ic].has_e,
        .has_phi = false,
        .has_B = r2_f8_f9_cases[ic].has_b,
        .has_rad = false,
        .poisson_tensor_conf = ptens_h,
        .hamil = hamil_h,
        .qmem = qmem_h,
        .pot_tot = NULL,
        .conf_flux_surf = NULL,
        .vel_flux_surf = vf_cpu,
        .f_no_J = NULL,
        .rad = NULL,
        .use_lo = false,
        .use_gpu = false,
      };
      struct gkyl_dg_vlasov_inp eqn_inp_dc = eqn_inp_hc;
      eqn_inp_dc.vel_map = vmap_dc;
      eqn_inp_dc.pos_map = pmap_d;
      eqn_inp_dc.poisson_tensor_conf = ptens_d;
      eqn_inp_dc.hamil = hamil_d;
      eqn_inp_dc.qmem = qmem_d;
      eqn_inp_dc.vel_flux_surf = vf_d;
      eqn_inp_dc.use_gpu = true;

      struct gkyl_dg_eqn *eqn_hc = gkyl_dg_vlasov_inew(&eqn_inp_hc);
      struct gkyl_dg_eqn *eqn_dc = gkyl_dg_vlasov_inew(&eqn_inp_dc);
      struct gkyl_hyper_dg *hdg_hc =
        gkyl_hyper_dg_new(&pgrid_c, &pbasis, eqn_hc, 0, up_dirs, zf, 1, false);
      struct gkyl_hyper_dg *hdg_dc =
        gkyl_hyper_dg_new(&pgrid_c, &pbasis, eqn_dc, 0, up_dirs, zf, 1, true);
      gkyl_hyper_dg_advance(hdg_hc, &prng_c, fin_h, cfl_cpu, rhs_cpu);
      gkyl_hyper_dg_advance(hdg_dc, &prng_c, fin_d, cfl_sgpu_d, rhs_sgpu_d);
      gkyl_hyper_dg_release(hdg_hc);
      gkyl_hyper_dg_release(hdg_dc);
      gkyl_dg_eqn_release(eqn_hc);
      gkyl_dg_eqn_release(eqn_dc);
      gkyl_array_copy(rhs_sgpu_h, rhs_sgpu_d);

      struct gkyl_dg_vlasov_colless_2x3v_p2_inp inp_c = {
        .phase_grid = &pgrid_c,
        .conf_range = &crng,
        .vel_range = &vrng_c,
        .hamil_range = &vrng_c,
        .phase_range = &prng_c,
        .hamil = hamil_d,
        .qmem = qmem_d,
        .jacob_pos = pmap_d->jacob_pos,
        .jacob_vel = vmap_dc->jacob_vel,
        .jacob_vel_surf = vmap_dc->jacob_vel_surf,
        .skip_cell_thresh = 0.0,
        .has_E = r2_f8_f9_cases[ic].has_e,
        .has_B = r2_f8_f9_cases[ic].has_b,
        .overwrite_rhs = true,
        .overwrite_cflrate = true,
      };
      memcpy(inp_c.zero_flux_flags, zf, sizeof(zf));
      gkyl_dg_vlasov_colless_2x3v_p2_hyper_dg_cu(&inp_c, fin_d, vf_d, cfl_m1_d, rhs_m1_d);
      gkyl_dg_vlasov_colless_2x3v_p2_fused_advance_cu(&inp_c, fin_d, cfl_m2_d, rhs_m2_d, NULL);
      gkyl_array_copy(rhs_m1_h, rhs_m1_d);
      gkyl_array_copy(rhs_m2_h, rhs_m2_d);

      gkyl_range_iter_init(&it, &prng_c);
      while (gkyl_range_iter_next(&it)) {
        long lin = gkyl_range_idx(&prng_ext_c, it.idx);
        const double *rk = (const double *)gkyl_array_cfetch(rhs_ker_ref, lin);
        const double *rc = (const double *)gkyl_array_cfetch(rhs_cpu, lin);
        const double *rg = (const double *)gkyl_array_cfetch(rhs_sgpu_h, lin);
        const double *r1 = (const double *)gkyl_array_cfetch(rhs_m1_h, lin);
        const double *r2 = (const double *)gkyl_array_cfetch(rhs_m2_h, lin);

        const int cm = r2_f8_f9_cases[ic].fin_m;
        const double exp_v = r2_f8_f9_cases[ic].fin_exp;
        TEST_CHECK(!colless2_is_ieee_nonfinite(r1[cm]) && !colless2_is_ieee_nonfinite(r2[cm]));
        const double rel_1 = fabs(r1[cm] - exp_v) / fabs(exp_v);
        const double rel_2 = fabs(r2[cm] - exp_v) / fabs(exp_v);
        TEST_CHECK(rel_1 <= 1.0e-12 && rel_2 <= 1.0e-12);
        TEST_MSG(
          "%s: rhs[%d] expected=%.17g m1=%.17g (%.3e) m2=%.17g (%.3e)", r2_f8_f9_cases[ic].name, cm,
          exp_v, r1[cm], rel_1, r2[cm], rel_2
        );
        if (r2_f8_f9_cases[ic].check_stock_ref) {
          TEST_CHECK(
            !colless2_is_ieee_nonfinite(rk[cm]) && !colless2_is_ieee_nonfinite(rc[cm]) &&
            !colless2_is_ieee_nonfinite(rg[cm])
          );
          const double rel_k = fabs(rk[cm] - exp_v) / fabs(exp_v);
          const double rel_c = fabs(rc[cm] - exp_v) / fabs(exp_v);
          const double rel_g = fabs(rg[cm] - exp_v) / fabs(exp_v);
          TEST_CHECK(rel_k <= 1.0e-12 && rel_c <= 1.0e-12 && rel_g <= 1.0e-12);
          TEST_MSG(
            "%s: stock rhs[%d] expected=%.17g ker=%.17g (%.3e) cpu=%.17g (%.3e) sgpu=%.17g (%.3e)",
            r2_f8_f9_cases[ic].name, cm, exp_v, rk[cm], rel_k, rc[cm], rel_c, rg[cm], rel_g
          );
        }

        for (int m = 0; m < pbasis.num_basis; ++m) {
          const bool nf_1 = colless2_is_ieee_nonfinite(r1[m]);
          const bool nf_2 = colless2_is_ieee_nonfinite(r2[m]);
          const bool nf_k = colless2_is_ieee_nonfinite(rk[m]);
          const bool nf_g = colless2_is_ieee_nonfinite(rg[m]);

          // M1 vs M2 must agree across all 112 modes (finite <= 1e-12, nonfinite exact class).
          TEST_CHECK(nf_1 == nf_2);
          if (nf_1) {
            TEST_CHECK(colless2_ieee_nonfin_class_eq(r1[m], r2[m]));
            TEST_MSG(
              "%s: M1 vs M2 nonfinite mismatch rhs[%d] m1=%.17g m2=%.17g", r2_f8_f9_cases[ic].name,
              m, r1[m], r2[m]
            );
          } else {
            const double scale12 = (fabs(r1[m]) > 0.0) ? fabs(r1[m]) : 1.0;
            const double err12 = fabs(r2[m] - r1[m]) / scale12;
            TEST_CHECK(err12 <= 1.0e-12);
            TEST_MSG(
              "%s: M1 vs M2 finite mismatch rhs[%d] m1=%.17g m2=%.17g (%.3e)",
              r2_f8_f9_cases[ic].name, m, r1[m], r2[m], err12
            );
          }

          if (r2_f8_f9_cases[ic].check_stock_ref) {
            // M1 & M2 vs direct stock C active-B kernel across all 112 modes.
            if (nf_k) {
              TEST_CHECK(
                colless2_ieee_nonfin_class_eq(rk[m], r1[m]) &&
                colless2_ieee_nonfin_class_eq(rk[m], r2[m])
              );
              TEST_MSG(
                "%s: ker_ref nonfinite mismatch rhs[%d] ker=%.17g m1=%.17g m2=%.17g",
                r2_f8_f9_cases[ic].name, m, rk[m], r1[m], r2[m]
              );
            } else {
              TEST_CHECK(!nf_1 && !nf_2);
              const double scale = (fabs(rk[m]) > 0.0) ? fabs(rk[m]) : 1.0;
              const double err_1 = fabs(r1[m] - rk[m]) / scale;
              const double err_2 = fabs(r2[m] - rk[m]) / scale;
              TEST_CHECK(err_1 <= 1.0e-12 && err_2 <= 1.0e-12);
              TEST_MSG(
                "%s: ker_ref finite mismatch rhs[%d] ker=%.17g m1=%.17g (%.3e) m2=%.17g (%.3e)",
                r2_f8_f9_cases[ic].name, m, rk[m], r1[m], err_1, r2[m], err_2
              );
            }
          } else {
            // Stock overflows intermediate 1.93649*1.5e308 while M1 & M2 stay 100% finite.
            TEST_CHECK(!nf_1 && !nf_2);
            TEST_MSG(
              "%s: unexpected nonfinite rhs[%d] m1=%.17g m2=%.17g", r2_f8_f9_cases[ic].name, m,
              r1[m], r2[m]
            );
          }

          // M1 & M2 vs stock GPU (full 112-mode class+value check when stock GPU has no inactive-B
          // 0*NaN/Inf pollution; and every finite stock GPU mode always verified to <= 1e-12).
          if (!nf_g) {
            TEST_CHECK(!nf_1 && !nf_2);
            const double scale = (fabs(rg[m]) > 0.0) ? fabs(rg[m]) : 1.0;
            const double err_1 = fabs(r1[m] - rg[m]) / scale;
            const double err_2 = fabs(r2[m] - rg[m]) / scale;
            TEST_CHECK(err_1 <= 1.0e-12 && err_2 <= 1.0e-12);
            TEST_MSG(
              "%s: sgpu finite mismatch rhs[%d] sgpu=%.17g m1=%.17g (%.3e) m2=%.17g (%.3e)",
              r2_f8_f9_cases[ic].name, m, rg[m], r1[m], err_1, r2[m], err_2
            );
          } else if (r2_f8_f9_cases[ic].check_all112_vs_sgpu) {
            TEST_CHECK(
              colless2_ieee_nonfin_class_eq(rg[m], r1[m]) &&
              colless2_ieee_nonfin_class_eq(rg[m], r2[m])
            );
            TEST_MSG(
              "%s: sgpu nonfinite mismatch rhs[%d] sgpu=%.17g m1=%.17g m2=%.17g",
              r2_f8_f9_cases[ic].name, m, rg[m], r1[m], r2[m]
            );
          }
        }
      }

      gkyl_vlasov_velocity_map_release(vmap_hc);
      gkyl_vlasov_velocity_map_release(vmap_dc);
    }
  }

  gkyl_vlasov_position_map_release(pmap_h);
  gkyl_vlasov_position_map_release(pmap_d);
  gkyl_vlasov_velocity_map_release(vmap_h);
  gkyl_vlasov_velocity_map_release(vmap_d);
  gkyl_array_release(hamil_h);
  gkyl_array_release(hamil_d);
  gkyl_array_release(ptens_h);
  gkyl_array_release(ptens_d);
  gkyl_array_release(qmem_h);
  gkyl_array_release(qmem_d);
  gkyl_array_release(fin_h);
  gkyl_array_release(fin_d);
  gkyl_array_release(vf_cpu);
  gkyl_array_release(vf_d);
  gkyl_array_release(cfl_cpu);
  gkyl_array_release(rhs_cpu);
  gkyl_array_release(rhs_ker_ref);
  gkyl_array_release(cfl_sgpu_d);
  gkyl_array_release(rhs_sgpu_d);
  gkyl_array_release(rhs_sgpu_h);
  gkyl_array_release(cfl_m1_d);
  gkyl_array_release(rhs_m1_d);
  gkyl_array_release(rhs_m1_h);
  gkyl_array_release(cfl_m2_d);
  gkyl_array_release(rhs_m2_d);
  gkyl_array_release(rhs_m2_h);
}

// End-to-end GPU updater regression suite covering all 4 reproducible NOV28_REVIEW.md
// arithmetic/sign findings plus dual/multi-mode/B_scale/E_vol hardening witnesses.
static void
test_t4_nov28_arithmetic_and_sign_witnesses(void)
{
  const uint64_t fp_ctrl_saved = colless2_host_ftz_daz_disable();

  // Finding 1a: Electric projection overflow (q[2] = 1.75e308, dx[2] = 8.0) -> finite CFL 8.1568e307
  // matching stock CPU/GPU vel_flux_surf and finite M1/M2 RHS (stock E_vol overflows 3.87*1.75e308
  // while M1 safe_mul3 and M2 E_exp stay 100% finite and match to <= 1e-12).
  {
    const int cells[5] = {2, 2, 2, 1, 1};
    const double dx[5] = {2.0, 2.0, 8.0, 2.0, 2.0};
    double q[48] = {0};
    q[2] = 1.75e308;
    const double hl[3] = {0.0, 0.0, 0.0}, hq[3] = {0.0, 0.0, 0.0};
    run_nov28_witness_case(
      "nov28_f1_electric_q2_1p75e308", cells, dx, q, hl, hq, false, true, false, false, true, true,
      8.156814771455892e+307, 0.0, 0.0, 0.0, 8401ULL
    );
  }

  // Finding 1b: Multi-mode cancelling electric field near DBL_MAX (exercises eval2d_8to16_safe
  // rescaling + E_exp exponent-separated E_vol): both a stock-finite multi-mode case and a
  // stronger cancelling case (q[0]=q[2]=1.75e308, q[5]=-1e308) where stock itself overflows +Inf
  // while M1 and M2 remain 100% finite and match to <= 1e-12.
  {
    const int cells[5] = {2, 2, 2, 1, 1};
    const double dx[5] = {2.0, 2.0, 8.0, 2.0, 2.0};
    double q_st[48] = {0};
    q_st[0] = 1.4e308;
    q_st[2] = 1.2e308;
    q_st[5] = -1.0e308;
    const double hl[3] = {0.0, 0.0, 0.0}, hq[3] = {0.0, 0.0, 0.0};
    run_nov28_witness_case(
      "nov28_f1_electric_multimode_stock_finite", cells, dx, q_st, hl, hq, false, true, false,
      false, true, true, 0.0, 0.0, 0.0, 0.0, 8402ULL
    );
    double q_hi[48] = {0};
    q_hi[0] = 1.75e308;
    q_hi[2] = 1.75e308;
    q_hi[5] = -1.0e308;
    run_nov28_witness_case(
      "nov28_f1_electric_multimode_dblmax", cells, dx, q_hi, hl, hq, false, false, false, false,
      true, true, 1.0971424399248073e+308, 0.0, 0.0, 0.0, 8414ULL
    );
  }

  // Finding 1c: Subnormal multi-mode electric field (2^-1025 < DBL_MIN) with large rdx ->
  // exercises subnormal rescaling in eval2d_8to16_safe & E_exp with exact stock CPU/GPU parity.
  {
    const int cells[5] = {2, 2, 2, 1, 1};
    const double dx[5] = {2.0, 2.0, ldexp(1.0, -500), 2.0, 2.0};
    double q[48] = {0};
    q[0] = ldexp(1.0, -1025);
    q[2] = ldexp(1.0, -1025);
    q[5] = -ldexp(1.0, -1026);
    const double hl[3] = {0.0, 0.0, 0.0}, hq[3] = {0.0, 0.0, 0.0};
    run_nov28_witness_case(
      "nov28_f1_electric_subnormal_multimode", cells, dx, q, hl, hq, true, true, true, false, true,
      true, 0.0, 0.0, 0.0, 0.0, 8403ULL
    );
  }

  // Finding 2a: Exact Codex near-zero electric field sign-flip witness (q[0..2] cancelling to
  // -3.47e-18 at node 0 vs old +6.94e-18 -> MUST reject const_sign via E_scale + 32*eps margin).
  {
    const int cells[5] = {2, 2, 2, 1, 1};
    const double dx[5] = {2.0, 2.0, 2.0, 2.0, 2.0};
    double q[48] = {0};
    q[0] = 0x1.ceb27047b8729p-4;
    q[1] = 0x1.642c8590b2164p-5;
    q[2] = 0x1.0842108421084p-5;
    const double hl[3] = {0.0, 0.0, 0.0}, hq[3] = {0.0, 0.0, 0.0};
    run_nov28_witness_case(
      "nov28_f2_near_zero_field_q012", cells, dx, q, hl, hq, false, true, true, false, true, true,
      0.0, 0.0, 0.0, 0.0, 8404ULL
    );
  }

  // Finding 2b: 8-mode near-zero electric field (adds diagonal-cancelling q[4..7] on top of
  // Codex's q[0..2] so node 0 stays exact -3.47e-18 while nodes 1..15 are strictly > +0.005).
  {
    const int cells[5] = {2, 2, 2, 1, 1};
    const double dx[5] = {2.0, 2.0, 2.0, 2.0, 2.0};
    double q[48] = {0};
    q[0] = 0x1.ceb27047b8729p-4;
    q[1] = 0x1.642c8590b2164p-5;
    q[2] = 0x1.0842108421084p-5;
    q[4] = 1.0e-2;
    q[5] = -1.0e-2;
    q[6] = 5.0e-3;
    q[7] = -5.0e-3;
    const double hl[3] = {0.0, 0.0, 0.0}, hq[3] = {0.0, 0.0, 0.0};
    run_nov28_witness_case(
      "nov28_f2_near_zero_8mode_eval", cells, dx, q, hl, hq, false, true, true, false, true, true,
      0.0, 0.0, 0.0, 0.0, 8405ULL
    );
  }

  // Finding 2c: Magnetic B_scale near-zero cancellation (E = 0, Bz cancels to -3.47e-18 at node 0
  // while nodes 1..15 are strictly > +0.005 -> MUST reject const_sign via B_scale[2]).
  {
    const int cells[5] = {2, 2, 2, 1, 1};
    const double dx[5] = {2.0, 2.0, 2.0, 2.0, 2.0};
    double q[48] = {0};
    q[40] = 0x1.ceb27047b8729p-4;
    q[41] = 0x1.642c8590b2164p-5;
    q[42] = 0x1.0842108421084p-5;
    q[44] = 1.0e-2;
    q[45] = -1.0e-2;
    q[46] = 5.0e-3;
    q[47] = -5.0e-3;
    const double hl[3] = {0.0, 1.0 / 0.61237243569579452455, 0.0};
    const double hq[3] = {0.0, 0.0, 0.0};
    run_nov28_witness_case(
      "nov28_f2_near_zero_b_scale_cancel", cells, dx, q, hl, hq, false, true, true, false, true,
      true, 0.0, 0.0, 0.0, 0.0, 8406ULL
    );
  }

  // Finding 3a: Exact Codex magnetic force cancellation overflow witness
  // (dxv[2]=2^101, h[2]=h[3]=1.79e308, q[0]=1.5e308, q[32]=q[40]=-2 -> finite CFL 1.4791e278
  // matching stock CPU/GPU vel_flux_surf + finite M1/M2 RHS; stock E_vol/B_vol overflows on
  // 3.87*1.5e308 while M1 and M2 remain 100% finite and match to <= 1e-12).
  {
    const int cells[5] = {2, 2, 2, 1, 1};
    const double dx[5] = {2.0, 2.0, ldexp(1.0, 101), 2.0, 2.0};
    double q[48] = {0};
    q[0] = 0x1.ab36d48e1acf0p+1023; // 1.5e308
    q[32] = -2.0; // By = -1
    q[40] = -2.0; // Bz = -1
    const double hl[3] = {0.0, 0x1.fdcf158adbb99p+1023, 0x1.fdcf158adbb99p+1023};
    const double hq[3] = {0.0, 0.0, 0.0};
    run_nov28_witness_case(
      "nov28_f3_mag_force_cancel_overflow", cells, dx, q, hl, hq, false, true, false, false, true,
      true, 1.479114197289397e+278, 0.0, 0.0, 0.0, 8407ULL
    );
  }

  // Finding 3b: Dual cancellation overflow where b_sum = Bz*vy - By*vz overflows +Inf (~2.192e308)
  // while Ex = -0.8e308 cancels it to finite +1.39229e308 (exercises 0.25/4.0 cold guard!).
  {
    const int cells[5] = {2, 2, 2, 1, 1};
    const double dx[5] = {2.0, 2.0, ldexp(1.0, 101), 2.0, 2.0};
    double q[48] = {0};
    q[0] = -1.6e308; // Ex = -0.8e308
    q[32] = -2.0; // By = -1 -> -By*vz = +1.096146e308
    q[40] = 2.0; // Bz = +1 -> +Bz*vy = +1.096146e308 (b_sum overflows +Inf!)
    const double hl[3] = {0.0, 0x1.fdcf158adbb99p+1023, 0x1.fdcf158adbb99p+1023};
    const double hq[3] = {0.0, 0.0, 0.0};
    const double v_mag = 0.61237243569579452455 * 0x1.fdcf158adbb99p+1023;
    const double exp_alpha = 4.0 * ((-0.2e308) + 0.5 * v_mag);
    const double exp_cfl = 2.5 * ldexp(1.0, -100) * exp_alpha;
    run_nov28_witness_case(
      "nov28_f3_dual_bsum_overflow_E_cancel", cells, dx, q, hl, hq, false, false, false, false,
      true, true, exp_cfl, 0.0, 0.0, 0.0, 8408ULL
    );
  }

  // Finding 4a: Exact Codex magnetic volume (B_vol) hoisting NaN witness
  // (dxv[2]=dxv[3]=2^-499, h[2]=2^100, q[40]=2^-100, f[0]=1 -> all 112 finite, rhs[3]=5.6825e300).
  {
    const int cells[5] = {2, 2, 1, 1, 1};
    const double dx[5] = {2.0, 2.0, ldexp(1.0, -499), ldexp(1.0, -499), 2.0};
    double q[48] = {0};
    q[40] = ldexp(1.0, -100);
    const double hl[3] = {0.0, ldexp(1.0, 100), 0.0};
    const double hq[3] = {0.0, 0.0, 0.0};
    run_nov28_witness_case(
      "nov28_f4_bvol_hoisting_nan", cells, dx, q, hl, hq, true, true, true, false, true, false, 0.0,
      0.0, 5.682532516808715e+300, 0.0, 8409ULL
    );
  }

  // Finding 4b: Dual B_vol witness (r_a=r_b=2^500, h[2]=2^-100, q[40]=2^100 -> rhs[3]=5.6825e300;
  // stock itself produces 92 NaNs while M1 and M2 stay 100% finite and exact!).
  {
    const int cells[5] = {2, 2, 1, 1, 1};
    const double dx[5] = {2.0, 2.0, ldexp(1.0, -499), ldexp(1.0, -499), 2.0};
    double q[48] = {0};
    q[40] = ldexp(1.0, 100);
    const double hl[3] = {0.0, ldexp(1.0, -100), 0.0};
    const double hq[3] = {0.0, 0.0, 0.0};
    run_nov28_witness_case(
      "nov28_f4_bvol_dual_B_huge_h_tiny", cells, dx, q, hl, hq, true, false, false, false, true,
      false, 0.0, 0.0, 5.682532516808715e+300, 0.0, 8410ULL
    );
  }

  // Finding 4c: Triple compensating B_vol witness (r_a=r_b=2^-500, h[2]=2^-100, q[40]=2^1000) ->
  // finite rhs[3]=4.183567e-31 matching stock CPU/GPU!
  {
    const int cells[5] = {2, 2, 1, 1, 1};
    const double dx[5] = {2.0, 2.0, ldexp(1.0, 501), ldexp(1.0, 501), 2.0};
    double q[48] = {0};
    q[40] = ldexp(1.0, 1000);
    const double hl[3] = {0.0, ldexp(1.0, -100), 0.0};
    const double hq[3] = {0.0, 0.0, 0.0};
    run_nov28_witness_case(
      "nov28_f4_bvol_triple_r_tiny_B_huge", cells, dx, q, hl, hq, true, true, true, false, true,
      false, 0.0, 0.0, 4.183566716210518e-31, 0.0, 8411ULL
    );
  }

  // Finding 4d: Quadruple compensating B_vol witness (r_a=r_b=2^600, h[2]=2^-600, q[40]=2^-600) ->
  // finite O(1) rhs[3]=0.5303300858899106 matching M1 and M2!
  {
    const int cells[5] = {2, 2, 1, 1, 1};
    const double dx[5] = {2.0, 2.0, ldexp(1.0, -599), ldexp(1.0, -599), 2.0};
    double q[48] = {0};
    q[40] = ldexp(1.0, -600);
    const double hl[3] = {0.0, ldexp(1.0, -600), 0.0};
    const double hq[3] = {0.0, 0.0, 0.0};
    run_nov28_witness_case(
      "nov28_f4_bvol_quad_r_huge_h_tiny_B_tiny", cells, dx, q, hl, hq, true, false, false, false,
      true, false, 0.0, 0.0, 0.5303300858899106, 0.0, 8412ULL
    );
  }

  // Finding 4e: Extreme compensating E_vol witness (rdx[2]=2^600, q[0]=2^-600, f[0]=1) ->
  // exercises colless2_evol_prep + E_exp exponent separation with exact stock CPU/GPU parity.
  {
    const int cells[5] = {2, 2, 1, 1, 1};
    const double dx[5] = {2.0, 2.0, ldexp(1.0, -599), 2.0, 2.0};
    double q[48] = {0};
    q[0] = ldexp(1.0, -600);
    const double hl[3] = {0.0, 0.0, 0.0};
    const double hq[3] = {0.0, 0.0, 0.0};
    run_nov28_witness_case(
      "nov28_f4_evol_extreme_cancel", cells, dx, q, hl, hq, true, true, true, false, true, false,
      0.0, 0.0, 0.8660254037844386, 0.0, 8413ULL
    );
  }

  // Gate-1 Bug 1: M2 B_vol orthogonal Hamiltonian axis dynamic-range witness (h[1]=2^600,
  // h[2]=2^-500 -> 1100-exponent span; midpoint centering preserves BOTH rhs[3] and rhs[4]).
  {
    const int cells[5] = {1, 1, 1, 1, 1};
    const double dx[5] = {2.0, 2.0, 2.0, 2.0, 2.0};
    double q[48] = {0};
    q[40] = 1.0;
    const double hl[3] = {ldexp(1.0, 600), ldexp(1.0, -500), 0.0};
    const double hq[3] = {0.0, 0.0, 0.0};
    const double exp_r3 = 0.5 * sqrt(3.0) * 0.61237243569579452455 * ldexp(1.0, -500);
    const double exp_r4 = -0.5 * sqrt(3.0) * 0.61237243569579452455 * ldexp(1.0, 600);
    run_nov28_witness_case(
      "nov28_g1_bvol_ortho_axis_span", cells, dx, q, hl, hq, true, true, true, false, true, false,
      0.0, 0.0, exp_r3, exp_r4, 8415ULL
    );
  }

  // Crucible F-1: M2 B_vol orthogonal Hamiltonian axis dynamic-range witness spanning 1500 binary
  // exponents (h[1]=2^800, h[2]=2^-700, q[40]=1.0, f[0]=1.0 -> exact rhs[3]=1.008206e-211 and
  // rhs[4]=-3.536249e+240 via band-peeled orthogonal axis scaling in colless2_bvol_prep_h).
  {
    const int cells[5] = {1, 1, 1, 1, 1};
    const double dx[5] = {2.0, 2.0, 2.0, 2.0, 2.0};
    double q[48] = {0};
    q[40] = 1.0;
    const double hl[3] = {ldexp(1.0, 800), ldexp(1.0, -700), 0.0};
    const double hq[3] = {0.0, 0.0, 0.0};
    const double exp_r3 = 0.5 * sqrt(3.0) * 0.61237243569579452455 * ldexp(1.0, -700);
    const double exp_r4 = -0.5 * sqrt(3.0) * 0.61237243569579452455 * ldexp(1.0, 800);
    run_nov28_witness_case(
      "nov28_f1_bvol_ortho_h_1500", cells, dx, q, hl, hq, true, true, true, false, true, false, 0.0,
      0.0, exp_r3, exp_r4, 8419ULL
    );
  }

  // Gate-1 Bug 2a, 2b & conf_surf_xy: M1/M2 hamil_vol + M1 B_vol + conf_surf_xy compensating
  // rdx_x / rdx_v / h / B witnesses (stock CPU/GPU nonfin=0 on volume-only 1^5; previously 64
  // NaNs in M2 and 104 NaNs in M1 from premature rdx_v*h, plus conf_surf_xy active on 2x2x1^3).
  {
    const int cells[5] = {1, 1, 1, 1, 1};
    const int cells_xy[5] = {2, 2, 1, 1, 1};
    const double dx_a[5] = {2.0, ldexp(1.0, 601), ldexp(1.0, 601), ldexp(1.0, -599), 2.0};
    double q_a[48] = {0};
    q_a[40] = ldexp(1.0, -600);
    const double hl_a[3] = {0.0, ldexp(1.0, 600), 0.0};
    const double hq[3] = {0.0, 0.0, 0.0};
    const double exp_r2_a = 1.0606601717798212 * ldexp(1.0, 600);
    run_nov28_witness_case(
      "nov28_g1_hvol_bvol_rdx_h_cancel_a", cells, dx_a, q_a, hl_a, hq, true, true, true, true, true,
      false, 0.0, exp_r2_a, 0.5303300858899106, 0.0, 8416ULL
    );
    // Active conf_surf_xy (2x2x1x1x1) where stock surfy overflows dv11*h[2]=2^1200 while M1/M2
    // conf_surf_xy folds rdx[1]*dv11*h[2]*c via safe_mul4/safe_hvol_fac -> 0 nonfinite, M1==M2.
    run_nov28_witness_case(
      "nov28_g1_conf_surf_xy_rdx_h_cancel", cells_xy, dx_a, q_a, hl_a, hq, false, false, false,
      false, true, false, 0.0, 0.0, 0.0, 0.0, 8418ULL
    );

    const double dx_b[5] = {2.0, ldexp(1.0, 601), ldexp(1.0, -499), ldexp(1.0, -499), 2.0};
    double q_b[48] = {0};
    q_b[40] = ldexp(1.0, -600);
    const double hl_b[3] = {0.0, ldexp(1.0, 550), 0.0};
    const double exp_r2_b = 1.0606601717798212 * ldexp(1.0, 450);
    const double exp_r3_b = 0.5 * sqrt(3.0) * 0.61237243569579452455 * ldexp(1.0, 950);
    run_nov28_witness_case(
      "nov28_g1_hvol_bvol_rdx_h_cancel_b2", cells, dx_b, q_b, hl_b, hq, true, true, true, true,
      true, false, 0.0, exp_r2_b, exp_r3_b, 0.0, 8417ULL
    );
  }

  // Gate-1 Bug 3: M2 DMMA/scalar E_vol large f_c near DBL_MAX with small C_E (both IN-BAND
  // q[0]=2^-100 and OOB q[0]=2^-600, including f[3]=1.0e308 where stock E_vol overflows
  // 1.93649*1e308 -> NaN while M1 & M2 remain 100% finite and match exact exp_r18!).
  {
    const struct {
      const char *name;
      int q0_exp;
      double f3_val;
      bool check_stock;
    } evol_cases[] = {
      {"nov28_g1_evol_dmma_large_f_inband", -100, 5.0e307, true},
      {"nov28_g1_evol_dmma_large_f_oob_5e307", -600, 5.0e307, true},
      {"nov28_g1_evol_dmma_large_f_oob_1e308", -600, 1.0e308, false}
    };
    const int cdim = 2, vdim = 3, pdim = 5;
    struct gkyl_basis cbasis, vbasis, pbasis;
    gkyl_cart_modal_serendip(&cbasis, cdim, 2);
    gkyl_cart_modal_serendip(&vbasis, vdim, 2);
    gkyl_cart_modal_serendip(&pbasis, pdim, 2);
    const int cells[5] = {1, 1, 1, 1, 1};
    double plo[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    double phi[5] = {2.0, 2.0, 2.0, 2.0, 2.0};
    int pghost[5] = {1, 1, 0, 0, 0};
    int cghost[2] = {1, 1};
    int vghost[3] = {0, 0, 0};
    int zf[2 * GKYL_MAX_DIM] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    int up_dirs[GKYL_MAX_DIM] = {0, 1, 2, 3, 4};

    struct gkyl_rect_grid cgrid, vgrid, pgrid;
    struct gkyl_range crng, crng_ext, vrng, vrng_ext, prng, prng_ext;
    gkyl_rect_grid_init(&cgrid, cdim, plo, phi, cells);
    gkyl_create_grid_ranges(&cgrid, cghost, &crng_ext, &crng);
    gkyl_rect_grid_init(&vgrid, vdim, plo + 2, phi + 2, cells + 2);
    gkyl_create_grid_ranges(&vgrid, vghost, &vrng_ext, &vrng);
    gkyl_rect_grid_init(&pgrid, pdim, plo, phi, cells);
    gkyl_create_grid_ranges(&pgrid, pghost, &prng_ext, &prng);

    struct gkyl_vlasov_position_map_inp pmap_inp[GKYL_MAX_CDIM] = {0};
    struct gkyl_vlasov_velocity_map_inp vmap_inp[GKYL_MAX_CDIM] = {0};
    struct gkyl_vlasov_position_map *pmap_h =
      gkyl_vlasov_position_map_new(&cgrid, &crng, &crng_ext, &cbasis, pmap_inp, false);
    struct gkyl_vlasov_position_map *pmap_d =
      gkyl_vlasov_position_map_new(&cgrid, &crng, &crng_ext, &cbasis, pmap_inp, true);
    struct gkyl_vlasov_velocity_map *vmap_h =
      gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_inp, false, false);
    struct gkyl_vlasov_velocity_map *vmap_d =
      gkyl_vlasov_velocity_map_new(&vgrid, &vrng, &vbasis, vmap_inp, false, true);

    struct gkyl_array *hamil_h = mkarr(false, vbasis.num_basis, vrng.volume);
    struct gkyl_array *hamil_d = mkarr(true, vbasis.num_basis, vrng.volume);
    struct gkyl_array *ptens_h = mkarr(false, cbasis.num_basis * 18, crng_ext.volume);
    struct gkyl_array *ptens_d = mkarr(true, cbasis.num_basis * 18, crng_ext.volume);
    struct gkyl_array *qmem_h = mkarr(false, 8 * cbasis.num_basis, crng_ext.volume);
    struct gkyl_array *qmem_d = mkarr(true, 8 * cbasis.num_basis, crng_ext.volume);
    struct gkyl_array *fin_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
    struct gkyl_array *fin_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
    struct gkyl_array *vf_cpu = mkarr(false, vdim * 48, prng_ext.volume);
    struct gkyl_array *vf_d = mkarr(true, vdim * 48, prng_ext.volume);
    struct gkyl_array *cfl_cpu = mkarr(false, 1, prng_ext.volume);
    struct gkyl_array *rhs_cpu = mkarr(false, pbasis.num_basis, prng_ext.volume);
    struct gkyl_array *cfl_sgpu_d = mkarr(true, 1, prng_ext.volume);
    struct gkyl_array *rhs_sgpu_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
    struct gkyl_array *rhs_sgpu_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
    struct gkyl_array *cfl_m1_d = mkarr(true, 1, prng_ext.volume);
    struct gkyl_array *rhs_m1_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
    struct gkyl_array *rhs_m1_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
    struct gkyl_array *cfl_m2_d = mkarr(true, 1, prng_ext.volume);
    struct gkyl_array *rhs_m2_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
    struct gkyl_array *rhs_m2_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
    gkyl_array_clear(hamil_h, 0.0);
    gkyl_array_clear(hamil_d, 0.0);
    gkyl_array_clear(ptens_h, 0.0);
    gkyl_array_clear(ptens_d, 0.0);
    gkyl_array_clear(vf_cpu, 0.0);
    gkyl_array_clear(vf_d, 0.0);

    for (size_t ic = 0; ic < sizeof(evol_cases) / sizeof(evol_cases[0]); ++ic) {
      gkyl_array_clear(qmem_h, 0.0);
      gkyl_array_clear(fin_h, 0.0);
      struct gkyl_range_iter it;
      gkyl_range_iter_init(&it, &crng_ext);
      while (gkyl_range_iter_next(&it)) {
        double *q = (double *)gkyl_array_fetch(qmem_h, gkyl_range_idx(&crng_ext, it.idx));
        q[0] = ldexp(1.0, evol_cases[ic].q0_exp);
      }
      gkyl_range_iter_init(&it, &prng_ext);
      while (gkyl_range_iter_next(&it)) {
        double *f = (double *)gkyl_array_fetch(fin_h, gkyl_range_idx(&prng_ext, it.idx));
        f[3] = evol_cases[ic].f3_val;
      }
      gkyl_array_copy(qmem_d, qmem_h);
      gkyl_array_copy(fin_d, fin_h);
      gkyl_array_clear(cfl_cpu, 0.0);
      gkyl_array_clear(rhs_cpu, 0.0);
      gkyl_array_clear(cfl_sgpu_d, 0.0);
      gkyl_array_clear(rhs_sgpu_d, 0.0);
      gkyl_array_clear(cfl_m1_d, 0.0);
      gkyl_array_clear(rhs_m1_d, 0.0);
      gkyl_array_clear(cfl_m2_d, 0.0);
      gkyl_array_clear(rhs_m2_d, 0.0);

      struct gkyl_dg_vlasov_inp eqn_inp_h = {
        .conf_basis = &cbasis,
        .phase_basis = &pbasis,
        .conf_range = &crng,
        .hamil_range = &vrng,
        .phase_range = &prng,
        .vel_map = vmap_h,
        .pos_map = pmap_h,
        .skip_cell_thresh = 0.0,
        .model_id = GKYL_MODEL_DEFAULT,
        .hamil_id = GKYL_HAMIL_VEL_SPARSE,
        .has_E = true,
        .has_phi = false,
        .has_B = false,
        .has_rad = false,
        .poisson_tensor_conf = ptens_h,
        .hamil = hamil_h,
        .qmem = qmem_h,
        .pot_tot = NULL,
        .conf_flux_surf = NULL,
        .vel_flux_surf = vf_cpu,
        .f_no_J = NULL,
        .rad = NULL,
        .use_lo = false,
        .use_gpu = false,
      };
      struct gkyl_dg_vlasov_inp eqn_inp_d = eqn_inp_h;
      eqn_inp_d.vel_map = vmap_d;
      eqn_inp_d.pos_map = pmap_d;
      eqn_inp_d.poisson_tensor_conf = ptens_d;
      eqn_inp_d.hamil = hamil_d;
      eqn_inp_d.qmem = qmem_d;
      eqn_inp_d.vel_flux_surf = vf_d;
      eqn_inp_d.use_gpu = true;

      struct gkyl_dg_eqn *eqn_h = gkyl_dg_vlasov_inew(&eqn_inp_h);
      struct gkyl_dg_eqn *eqn_d = gkyl_dg_vlasov_inew(&eqn_inp_d);
      struct gkyl_hyper_dg *hdg_h =
        gkyl_hyper_dg_new(&pgrid, &pbasis, eqn_h, 0, up_dirs, zf, 1, false);
      struct gkyl_hyper_dg *hdg_d =
        gkyl_hyper_dg_new(&pgrid, &pbasis, eqn_d, 0, up_dirs, zf, 1, true);
      gkyl_hyper_dg_advance(hdg_h, &prng, fin_h, cfl_cpu, rhs_cpu);
      gkyl_hyper_dg_advance(hdg_d, &prng, fin_d, cfl_sgpu_d, rhs_sgpu_d);
      gkyl_hyper_dg_release(hdg_h);
      gkyl_hyper_dg_release(hdg_d);
      gkyl_dg_eqn_release(eqn_h);
      gkyl_dg_eqn_release(eqn_d);

      struct gkyl_dg_vlasov_colless_2x3v_p2_inp inp = {
        .phase_grid = &pgrid,
        .conf_range = &crng,
        .vel_range = &vrng,
        .hamil_range = &vrng,
        .phase_range = &prng,
        .hamil = hamil_d,
        .qmem = qmem_d,
        .jacob_pos = pmap_d->jacob_pos,
        .jacob_vel = vmap_d->jacob_vel,
        .jacob_vel_surf = vmap_d->jacob_vel_surf,
        .skip_cell_thresh = 0.0,
        .has_E = true,
        .has_B = false,
        .overwrite_rhs = true,
        .overwrite_cflrate = true,
      };
      memcpy(inp.zero_flux_flags, zf, sizeof(zf));
      gkyl_dg_vlasov_colless_2x3v_p2_hyper_dg_cu(&inp, fin_d, vf_d, cfl_m1_d, rhs_m1_d);
      gkyl_dg_vlasov_colless_2x3v_p2_fused_advance_cu(&inp, fin_d, cfl_m2_d, rhs_m2_d, NULL);

      gkyl_array_copy(rhs_sgpu_h, rhs_sgpu_d);
      gkyl_array_copy(rhs_m1_h, rhs_m1_d);
      gkyl_array_copy(rhs_m2_h, rhs_m2_d);

      const double exp_r18 = ldexp(sqrt(15.0), evol_cases[ic].q0_exp - 1) * evol_cases[ic].f3_val;
      gkyl_range_iter_init(&it, &prng);
      while (gkyl_range_iter_next(&it)) {
        long lin = gkyl_range_idx(&prng_ext, it.idx);
        const double *r1 = (const double *)gkyl_array_cfetch(rhs_m1_h, lin);
        const double *r2 = (const double *)gkyl_array_cfetch(rhs_m2_h, lin);
        for (int m = 0; m < pbasis.num_basis; ++m) {
          TEST_CHECK(!colless2_is_ieee_nonfinite(r1[m]) && !colless2_is_ieee_nonfinite(r2[m]));
          TEST_MSG("%s: nonfinite rhs[%d] r1=%.17g r2=%.17g", evol_cases[ic].name, m, r1[m], r2[m]);
        }
        TEST_CHECK(
          fabs(r1[18] - exp_r18) <= 1.0e-12 * fabs(exp_r18) &&
          fabs(r2[18] - exp_r18) <= 1.0e-12 * fabs(exp_r18)
        );
        TEST_MSG(
          "%s: rhs[18] expected=%.17g got r1=%.17g r2=%.17g", evol_cases[ic].name, exp_r18, r1[18],
          r2[18]
        );
      }
      struct gkyl_unit_array_diff d_m12 =
        gkyl_unit_array_compare(rhs_m1_h, rhs_m2_h, &prng_ext, &prng);
      TEST_CHECK(gkyl_unit_array_diff_ok(&d_m12, 1.0e-12));
      TEST_MSG(
        "%s rhs M2 vs M1: rel_l2=%.3e max_abs=%.3e nonfin=%ld out=%ld", evol_cases[ic].name,
        d_m12.rel_l2, d_m12.max_abs, d_m12.nonfinite, d_m12.changed_outside
      );
      if (evol_cases[ic].check_stock) {
        struct gkyl_unit_array_diff d_cpu =
          gkyl_unit_array_compare(rhs_cpu, rhs_m2_h, &prng_ext, &prng);
        struct gkyl_unit_array_diff d_gpu =
          gkyl_unit_array_compare(rhs_sgpu_h, rhs_m2_h, &prng_ext, &prng);
        TEST_CHECK(gkyl_unit_array_diff_ok(&d_cpu, 1.0e-12));
        TEST_MSG(
          "%s rhs M2 vs stock CPU: rel_l2=%.3e max_abs=%.3e nonfin=%ld out=%ld",
          evol_cases[ic].name, d_cpu.rel_l2, d_cpu.max_abs, d_cpu.nonfinite, d_cpu.changed_outside
        );
        TEST_CHECK(gkyl_unit_array_diff_ok(&d_gpu, 1.0e-12));
        TEST_MSG(
          "%s rhs M2 vs stock GPU: rel_l2=%.3e max_abs=%.3e nonfin=%ld out=%ld",
          evol_cases[ic].name, d_gpu.rel_l2, d_gpu.max_abs, d_gpu.nonfinite, d_gpu.changed_outside
        );
      }
    }

    gkyl_vlasov_position_map_release(pmap_h);
    gkyl_vlasov_position_map_release(pmap_d);
    gkyl_vlasov_velocity_map_release(vmap_h);
    gkyl_vlasov_velocity_map_release(vmap_d);
    gkyl_array_release(hamil_h);
    gkyl_array_release(hamil_d);
    gkyl_array_release(ptens_h);
    gkyl_array_release(ptens_d);
    gkyl_array_release(qmem_h);
    gkyl_array_release(qmem_d);
    gkyl_array_release(fin_h);
    gkyl_array_release(fin_d);
    gkyl_array_release(vf_cpu);
    gkyl_array_release(vf_d);
    gkyl_array_release(cfl_cpu);
    gkyl_array_release(rhs_cpu);
    gkyl_array_release(cfl_sgpu_d);
    gkyl_array_release(rhs_sgpu_d);
    gkyl_array_release(rhs_sgpu_h);
    gkyl_array_release(cfl_m1_d);
    gkyl_array_release(rhs_m1_d);
    gkyl_array_release(rhs_m1_h);
    gkyl_array_release(cfl_m2_d);
    gkyl_array_release(rhs_m2_d);
    gkyl_array_release(rhs_m2_h);
  }

  run_t4_evol_bvol_scaling_and_span_witnesses();

  colless2_host_ftz_daz_restore(fp_ctrl_saved);
}

#else

static void
test_no_cuda_stub(void)
{
  TEST_CHECK(!gkyl_dg_vlasov_colless_2x3v_p2_supported(
    NULL, NULL, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, NULL, NULL, true, true,
    false, false, false, NULL, false
  ));
}

#endif

TEST_LIST = {
#ifdef GKYL_HAVE_CUDA
  {"comparator_self_test", test_comparator_self_test},
  {"supported_gates", test_supported_gates},
  {"m1_random_amplitudes_zero_and_nonzero_rhs", test_m1_random_amplitudes_zero_and_nonzero_rhs},
  {"m1_smooth_and_b_paths", test_m1_smooth_and_b_paths},
  {"m1_boundaries_packed_and_skip", test_m1_boundaries_packed_and_skip},
  {"m2_fused_amplitudes_and_overwrite", test_m2_fused_amplitudes_and_overwrite},
  {"m2_fused_partial_tiles_and_edges", test_m2_fused_partial_tiles_and_edges},
  {"m2_fused_physics_b_packed_and_skip", test_m2_fused_physics_b_packed_and_skip},
  {"conf_unit_dim_boundaries", test_conf_unit_dim_boundaries},
  {"t4_modal_dmma_edge_cases", test_t4_modal_dmma_edge_cases},
  {"t4_const_sign_subnormal_domain_guard", test_t4_const_sign_subnormal_domain_guard},
  {"t4_nov28_arithmetic_and_sign_witnesses", test_t4_nov28_arithmetic_and_sign_witnesses},
#else
  {"no_cuda_stub", test_no_cuda_stub},
#endif
  {NULL, NULL}
};
