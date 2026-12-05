// Tests of the device kernels specialized for 3x2v p1 gyrokinetics (gk_collisionless_flux_3x2v_cu.cu,
// dg_updater_gyrokinetic_3x2v_cu.cu, dg_updater_lbo_gyrokinetic_3x2v_cu.cu) against the generic device
// path (generic kernels, hyper-DG passes) on the same inputs, over a geometry with all magnetic field
// components and both velocity maps, and agreement with the host path to roundoff:
// - the specialized kernels restructure the generated kernels (statement order, memory barriers, and for
//   the surface fluxes a sum-factorized evaluation of the distribution function at the surface nodes),
//   which changes FMA contraction and rounding, so the surface fluxes and the DG and LBO RHS must match
//   the generic ones to a relative L2 error below 1e-12 with finite values and the same zero pattern
//   (upwind ties: a node whose phase-space velocity is zero has zero flux on both paths; near ties: the
//   relative L2 error over the near-tie surfaces stays below 1e-12);
// - the CFL rates must be the generic ones bit for bit (their expressions are the generated ones);
// - the LBO cases also run on a grid of GK3X2V_WIDE_NMU mu cells, whose shared-memory copy of f does not
//   fit an A100 block, so the unstaged identity-map LBO kernel runs there;
// - on an empty range (volume 0) each specialized launcher launches nothing and leaves its outputs
//   unchanged, and the surface fluxes of a phase range one vpar cell wide (empty vpar-surface range)
//   match the generic ones.
// Each collisionless and LBO case prints the line "fastpath_checksum <case> <16 hex digits>": the
// 64-bit FNV-1a hash of the bytes of the specialized path's RHS and then CFL-rate arrays (host copies,
// whole extended range). Every case reseeds the random inputs and the kernels use no atomics, so the
// line depends only on the kernels' arithmetic: the same test file built against two trees gives equal
// lines exactly when the specialized outputs are equal bit for bit, whichever cases run and whether
// acutest runs them in child processes.
// The relative L2 error is accumulated with dynamic scaling and checked by a self-test.

#include <acutest.h>

#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_geom.h>
#include <gkyl_dg_gyrokinetic.h>
#include <gkyl_dg_lbo_gyrokinetic_diff.h>
#include <gkyl_dg_lbo_gyrokinetic_drag.h>
#include <gkyl_dg_updater_gyrokinetic.h>
#include <gkyl_dg_updater_gyrokinetic_priv.h>
#include <gkyl_dg_updater_lbo_gyrokinetic.h>
#include <gkyl_dg_updater_lbo_gyrokinetic_priv.h>
#include <gkyl_gk_collisionless_flux.h>
#include <gkyl_gk_collisionless_flux_priv.h>
#include <gkyl_gk_dg_geom.h>
#include <gkyl_gk_geometry.h>
#include <gkyl_gk_geometry_mapc2p.h>
#include <gkyl_hyper_dg.h>
#include <gkyl_position_map.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_velocity_map.h>

#include <float.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#ifdef GKYL_HAVE_CUDA

// Deterministic pseudorandom numbers (xorshift64*), reseeded with GK3X2V_RNG_SEED at the start of each
// checksummed case.
#define GK3X2V_RNG_SEED 0x9e3779b97f4a7c15ull
static uint64_t gk3x2v_rng = GK3X2V_RNG_SEED;

static double
gk3x2v_rand(double lo, double hi)
{
  gk3x2v_rng ^= gk3x2v_rng >> 12;
  gk3x2v_rng ^= gk3x2v_rng << 25;
  gk3x2v_rng ^= gk3x2v_rng >> 27;
  uint64_t r = gk3x2v_rng * 0x2545f4914f6cdd1dull;
  return lo + (hi - lo) * (double)(r >> 11) * 0x1.0p-53;
}

// Host array with ncomp components of size cells, every value from [lo, hi).
static struct gkyl_array *
gk3x2v_random_array(long ncomp, long size, double lo, double hi)
{
  struct gkyl_array *arr = gkyl_array_new(GKYL_DOUBLE, ncomp, size);
  double *d = arr->data;
  for (long i = 0; i < ncomp * size; ++i) {
    d[i] = gk3x2v_rand(lo, hi);
  }
  return arr;
}

// Fails the test binary on an execution error of the kernels launched before it, or a launch error
// this executable's CUDA runtime recorded (the zero/ launchers do not check; see
// gk3x2v_check_empty_launch for launch errors inside the library).
static void
gk3x2v_check_launch(void)
{
  checkCuda(cudaGetLastError());
  checkCuda(cudaDeviceSynchronize());
}

// Copy of a host array on the device.
static struct gkyl_array *
gk3x2v_to_device(const struct gkyl_array *arr_ho)
{
  struct gkyl_array *arr = gkyl_array_cu_dev_new(GKYL_DOUBLE, arr_ho->ncomp, arr_ho->size);
  gkyl_array_copy(arr, arr_ho);
  return arr;
}

// Copy of an array on the host.
static struct gkyl_array *
gk3x2v_to_host(const struct gkyl_array *arr)
{
  struct gkyl_array *arr_ho = gkyl_array_new(GKYL_DOUBLE, arr->ncomp, arr->size);
  gkyl_array_copy(arr_ho, arr);
  return arr_ho;
}

// 64-bit FNV-1a hash of the bytes of the host copy of arr, continuing from hash.
static uint64_t
gk3x2v_fnv1a(uint64_t hash, const struct gkyl_array *arr)
{
  struct gkyl_array *arr_ho = gk3x2v_to_host(arr);
  const unsigned char *bytes = arr_ho->data;
  for (size_t i = 0; i < arr_ho->size * arr_ho->esznc; ++i) {
    hash = (hash ^ bytes[i]) * 0x100000001b3ull;
  }
  gkyl_array_release(arr_ho);
  return hash;
}

// Prints "fastpath_checksum <name> <16 hex digits>": the FNV-1a hash of the bytes of rhs and then
// cflrate (gk3x2v_fnv1a from the FNV offset basis), for comparing the specialized outputs across trees.
static void
gk3x2v_print_checksum(
  const char *name, const struct gkyl_array *rhs, const struct gkyl_array *cflrate
)
{
  uint64_t hash = gk3x2v_fnv1a(gk3x2v_fnv1a(0xcbf29ce484222325ull, rhs), cflrate);
  printf("\nfastpath_checksum %s %016" PRIx64 "\n", name, hash);
}

// Number of values of two arrays (one of them may be on the device) that differ in any bit.
static long
gk3x2v_num_bit_diffs(const struct gkyl_array *a, const struct gkyl_array *b)
{
  struct gkyl_array *a_ho = gk3x2v_to_host(a), *b_ho = gk3x2v_to_host(b);
  const double *ad = a_ho->data, *bd = b_ho->data;
  long ndiff = 0;
  for (long i = 0; i < a_ho->ncomp * a_ho->size; ++i) {
    ndiff += memcmp(&ad[i], &bd[i], sizeof(double)) != 0;
  }
  gkyl_array_release(a_ho);
  gkyl_array_release(b_ho);
  return ndiff;
}

// Value of the comparisons below for results that are not comparable (a nonfinite value or difference,
// or a zero reference with a nonzero difference). It is finite and fails every tolerance check: the
// default build compiles this file with fast math (-ffinite-math-only), under which the compiler may
// fold isfinite() to true and a comparison with INFINITY to false, so neither can carry this result.
static const double gk3x2v_not_comparable = DBL_MAX;

// True if x is finite, read from the exponent field of its bit pattern (all ones for infinities and
// NaNs), which fast math cannot fold away.
static bool
gk3x2v_is_finite(double x)
{
  uint64_t bits;
  memcpy(&bits, &x, sizeof(bits));
  return ((bits >> 52) & 0x7ff) != 0x7ff;
}

// Largest |a - b| over the arrays, relative to the largest |b|; gk3x2v_not_comparable if any value or
// difference is not finite or every b is zero, so a comparison of NaNs cannot pass.
static double
gk3x2v_max_rel_diff(const struct gkyl_array *a, const struct gkyl_array *b)
{
  struct gkyl_array *a_ho = gk3x2v_to_host(a), *b_ho = gk3x2v_to_host(b);
  const double *ad = a_ho->data, *bd = b_ho->data;
  double max_diff = 0.0, max_b = 0.0;
  bool finite = true;
  for (long i = 0; i < a_ho->ncomp * a_ho->size; ++i) {
    double diff = ad[i] - bd[i];
    finite = finite && gk3x2v_is_finite(ad[i]) && gk3x2v_is_finite(bd[i]) && gk3x2v_is_finite(diff);
    if (finite) {
      max_diff = fmax(max_diff, fabs(diff));
      max_b = fmax(max_b, fabs(bd[i]));
    }
  }
  gkyl_array_release(a_ho);
  gkyl_array_release(b_ho);
  return finite && max_b > 0.0 ? max_diff / max_b : gk3x2v_not_comparable;
}

// Relative L2 error ||actual - ref|| / ||ref|| over pairs of values, each norm accumulated with
// dynamic scaling as scale*sqrt(ssq) with every |x| <= scale (LAPACK dlassq), so no square overflows
// or underflows for finite values of any magnitude. A nonfinite value or difference makes the error
// gk3x2v_not_comparable; a zero reference gives 0 for a zero difference and gk3x2v_not_comparable
// otherwise.
struct gk3x2v_rel_l2 {
  double diff_scale, diff_ssq, ref_scale, ref_ssq;
  bool finite;
};

static const struct gk3x2v_rel_l2 gk3x2v_rel_l2_zero = {0.0, 0.0, 0.0, 0.0, true};

// Adds x^2 to the scaled sum of squares (scale, ssq).
static void
gk3x2v_ssq_add(double *scale, double *ssq, double x)
{
  double ax = fabs(x);
  if (ax == 0.0) {
    return;
  }
  if (*scale < ax) {
    double ratio = *scale / ax;
    *ssq = 1.0 + *ssq * ratio * ratio;
    *scale = ax;
  } else {
    double ratio = ax / *scale;
    *ssq += ratio * ratio;
  }
}

static void
gk3x2v_rel_l2_add(struct gk3x2v_rel_l2 *acc, double actual, double ref)
{
  double diff = actual - ref;
  acc->finite = acc->finite && gk3x2v_is_finite(actual) && gk3x2v_is_finite(ref) &&
                gk3x2v_is_finite(diff);
  if (acc->finite) {
    gk3x2v_ssq_add(&acc->diff_scale, &acc->diff_ssq, diff);
    gk3x2v_ssq_add(&acc->ref_scale, &acc->ref_ssq, ref);
  }
}

static double
gk3x2v_rel_l2_value(const struct gk3x2v_rel_l2 *acc)
{
  if (!acc->finite) {
    return gk3x2v_not_comparable;
  }
  if (acc->ref_scale == 0.0) {
    return acc->diff_scale == 0.0 ? 0.0 : gk3x2v_not_comparable;
  }
  double rel = (acc->diff_scale / acc->ref_scale) * sqrt(acc->diff_ssq / acc->ref_ssq);
  return gk3x2v_is_finite(rel) ? rel : gk3x2v_not_comparable;
}

// Relative L2 error of n values of actual against ref.
static double
gk3x2v_rel_l2_of(const double *actual, const double *ref, long n)
{
  struct gk3x2v_rel_l2 acc = gk3x2v_rel_l2_zero;
  for (long i = 0; i < n; ++i) {
    gk3x2v_rel_l2_add(&acc, actual[i], ref[i]);
  }
  return gk3x2v_rel_l2_value(&acc);
}

// Self-test of the relative L2 error: a 1% error at magnitudes whose squares overflow (1e155) or
// underflow (1e-160) in binary64, a zero reference, nonfinite values in either array, and finite
// values whose difference overflows.
static void
gk3x2v_check_rel_l2(void)
{
  enum { NUM = 4 };
  double ref[NUM], actual[NUM];
  const double scales[] = {1e155, 1e-160};
  for (int s = 0; s < 2; ++s) {
    for (int i = 0; i < NUM; ++i) {
      ref[i] = (i + 1) * scales[s];
      actual[i] = 1.01 * ref[i];
    }
    double rel = gk3x2v_rel_l2_of(actual, ref, NUM);
    TEST_CHECK(fabs(rel - 0.01) < 1e-12);
    TEST_MSG("relative L2 error of a 1%% error at scale %g: %g", scales[s], rel);
  }

  const double zero[NUM] = {0.0, -0.0, 0.0, 0.0}, small[NUM] = {0.0, 1e-300, 0.0, 0.0};
  TEST_CHECK(gk3x2v_rel_l2_of(zero, zero, NUM) == 0.0);
  TEST_CHECK(gk3x2v_rel_l2_of(small, zero, NUM) == gk3x2v_not_comparable);

  const double bad[] = {NAN, INFINITY, -INFINITY};
  for (int b = 0; b < 3; ++b) {
    for (int i = 0; i < NUM; ++i) {
      ref[i] = i + 1.0;
      actual[i] = ref[i];
    }
    actual[2] = bad[b];
    TEST_CHECK(gk3x2v_rel_l2_of(actual, ref, NUM) == gk3x2v_not_comparable);
    TEST_MSG("a nonfinite actual value (%g) is not rejected", bad[b]);
    actual[2] = ref[2];
    ref[1] = bad[b];
    TEST_CHECK(gk3x2v_rel_l2_of(actual, ref, NUM) == gk3x2v_not_comparable);
    TEST_MSG("a nonfinite reference value (%g) is not rejected", bad[b]);
  }

  for (int i = 0; i < NUM; ++i) {
    ref[i] = i + 1.0;
    actual[i] = ref[i];
  }
  actual[3] = DBL_MAX;
  ref[3] = -DBL_MAX;
  TEST_CHECK(gk3x2v_rel_l2_of(actual, ref, NUM) == gk3x2v_not_comparable);
  TEST_MSG("an overflowing difference of finite values is not rejected");
}

// Comparison of specialized results (spec) with the generic ones (gen) over the components
// [comp_lo, comp_hi) either path wrote (values differing from the initial values init): relative L2
// error (gk3x2v_rel_l2: gk3x2v_not_comparable if any value is not finite), number of values zero on
// one path only, and number of values zero on both.
struct gk3x2v_cmp {
  double rel_l2;
  long zero_mismatch, zero_both;
};

static struct gk3x2v_cmp
gk3x2v_compare(
  const struct gkyl_array *spec, const struct gkyl_array *gen, const struct gkyl_array *init_ho,
  long comp_lo, long comp_hi
)
{
  struct gkyl_array *s_ho = gk3x2v_to_host(spec), *g_ho = gk3x2v_to_host(gen);
  const double *sd = s_ho->data, *gd = g_ho->data, *id = init_ho->data;
  struct gk3x2v_rel_l2 acc = gk3x2v_rel_l2_zero;
  struct gk3x2v_cmp cmp = {0.0, 0, 0};
  for (long i = 0; i < g_ho->ncomp * g_ho->size; ++i) {
    long comp = i % g_ho->ncomp;
    if (comp < comp_lo || comp >= comp_hi) {
      continue;
    }
    if (memcmp(&sd[i], &id[i], sizeof(double)) == 0 &&
        memcmp(&gd[i], &id[i], sizeof(double)) == 0) {
      continue; // written by neither path
    }
    gk3x2v_rel_l2_add(&acc, sd[i], gd[i]);
    cmp.zero_mismatch += (sd[i] == 0.0) != (gd[i] == 0.0);
    cmp.zero_both += (sd[i] == 0.0) && (gd[i] == 0.0);
  }
  cmp.rel_l2 = gk3x2v_rel_l2_value(&acc);
  gkyl_array_release(s_ho);
  gkyl_array_release(g_ho);
  return cmp;
}

// Largest |spec - gen|/|gen| over the values the generic path wrote nonzero (gk3x2v_not_comparable if
// any value is not finite). A diagnostic only: a flux alpha*avg - |alpha|*jump cancels when one side's nodal value is
// much smaller than the other's, which amplifies a value's relative error for any evaluation order (the
// unchanged generic kernels exceed 1e-12 against exact arithmetic there).
static double
gk3x2v_flux_max_rel(
  const struct gkyl_array *spec, const struct gkyl_array *gen, const struct gkyl_array *init_ho
)
{
  struct gkyl_array *s_ho = gk3x2v_to_host(spec), *g_ho = gk3x2v_to_host(gen);
  const double *sd = s_ho->data, *gd = g_ho->data, *id = init_ho->data;
  double max_rel = 0.0;
  for (long i = 0; i < g_ho->ncomp * g_ho->size; ++i) {
    if (!gk3x2v_is_finite(sd[i]) || !gk3x2v_is_finite(gd[i])) {
      max_rel = gk3x2v_not_comparable;
    } else if (memcmp(&gd[i], &id[i], sizeof(double)) != 0 && gd[i] != 0.0) {
      max_rel = fmax(max_rel, fabs(sd[i] - gd[i]) / fabs(gd[i]));
    }
  }
  gkyl_array_release(s_ho);
  gkyl_array_release(g_ho);
  return max_rel;
}

// Geometries of the tests: sheared and toroidally curved (below), or Cartesian with a uniform field
// along z, where the phase-space velocities vanish exactly on some surfaces for suitable potentials.
enum gk3x2v_geom { GK3X2V_GEOM_SHEARED, GK3X2V_GEOM_STRAIGHT };

// Potentials of the collisionless tests: random, varying along x only (so the E x B velocity has no x
// component: upwind ties on the x surfaces), or that plus a y variation 1e-13 times smaller (near ties).
enum gk3x2v_phi { GK3X2V_PHI_RANDOM, GK3X2V_PHI_X, GK3X2V_PHI_X_NEAR_TIE };

// Identity map and uniform unit field along z.
static void
gk3x2v_mapc2p_straight(double t, const double *xc, double *GKYL_RESTRICT xp, void *ctx)
{
  xp[0] = xc[0];
  xp[1] = xc[1];
  xp[2] = xc[2];
}

static void
gk3x2v_bfield_straight(double t, const double *xc, double *GKYL_RESTRICT fout, void *ctx)
{
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = 1.0;
}

// A sheared, toroidally curved, right-handed geometry (Jacobian x/2) with non-orthogonal
// coordinates, so the field-aligned direction e_3 has nonzero projections on e_1 and e_2.
static void
gk3x2v_mapc2p(double t, const double *xc, double *GKYL_RESTRICT xp, void *ctx)
{
  xp[0] = xc[0] * cos(0.5 * xc[2]);
  xp[1] = xc[0] * sin(0.5 * xc[2]);
  xp[2] = 0.2 * xc[0] - xc[1] + 0.1 * xc[2];
}

// Magnetic field along e_3 (field-aligned coordinates), of magnitude 1 + 0.1 x.
static void
gk3x2v_bfield(double t, const double *xc, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xc[0], phi = 0.5 * xc[2];
  double e3[3] = {-0.5 * x * sin(phi), 0.5 * x * cos(phi), 0.1};
  double e3_norm = sqrt(e3[0] * e3[0] + e3[1] * e3[1] + e3[2] * e3[2]);
  for (int i = 0; i < 3; ++i) {
    fout[i] = (1.0 + 0.1 * x) * e3[i] / e3_norm;
  }
}

// Nonuniform velocity grid: quadratic in vpar and mu.
static void
gk3x2v_vel_map(double t, const double *vc, double *GKYL_RESTRICT vp, void *ctx)
{
  vp[0] = (vc[0] < 0.0 ? -2.0 : 2.0) * vc[0] * vc[0];
  vp[1] = 1.5 * vc[1] * vc[1];
}

// Mu cells of the default grid (3 x 4 x 5 x 6 x GK3X2V_NMU).
enum { GK3X2V_NMU = 4 };

// Mu cells of the wide-mu LBO grid: the staged identity-map LBO launch needs (256 + 2 Nmu) x 400 B of
// shared memory per block (dg_updater_lbo_gyrokinetic_3x2v_cu.cu), 167,200 B at Nmu = 81, more than an
// A100 block's opt-in limit of 166,912 B, so the launcher runs the unstaged instance on an A100. A
// device with a larger limit (e.g. H100) still runs the staged one; the test prints which.
enum { GK3X2V_WIDE_NMU = 81 };

// Grids, ranges, bases, and host and device geometry and velocity map of the tests.
struct gk3x2v_setup {
  struct gkyl_rect_grid conf_grid, phase_grid, vel_grid;
  struct gkyl_range conf_local, conf_local_ext, phase_local, phase_local_ext, vel_local,
    vel_local_ext;
  struct gkyl_basis conf_basis, phase_basis;
  struct gkyl_position_map *pmap;
  struct gk_geometry *gk_geom_ho, *gk_geom;
  struct gkyl_dg_geom *dg_geom_ho, *dg_geom;
  struct gkyl_gk_dg_geom *gk_dg_geom_ho, *gk_dg_geom;
  struct gkyl_velocity_map *vel_map_ho, *vel_map;
};

// The setup with nmu mu cells.
static void
gk3x2v_setup_init(struct gk3x2v_setup *s, bool mapped_vel, enum gk3x2v_geom geom, int nmu)
{
  const int cdim = 3, vdim = 2, pdim = cdim + vdim;
  int cells[] = {3, 4, 5, 6, nmu};
  int ghost[] = {1, 1, 1, 0, 0};
  double lower[] = {0.5, -0.5, -1.0, -1.0, 0.0};
  double upper[] = {1.0, 0.5, 1.0, 1.0, 1.0};

  gkyl_rect_grid_init(&s->conf_grid, cdim, lower, upper, cells);
  gkyl_create_grid_ranges(&s->conf_grid, ghost, &s->conf_local_ext, &s->conf_local);
  gkyl_rect_grid_init(&s->phase_grid, pdim, lower, upper, cells);
  gkyl_create_grid_ranges(&s->phase_grid, ghost, &s->phase_local_ext, &s->phase_local);
  int vel_ghost[] = {0, 0};
  gkyl_rect_grid_init(&s->vel_grid, vdim, &lower[cdim], &upper[cdim], &cells[cdim]);
  gkyl_create_grid_ranges(&s->vel_grid, vel_ghost, &s->vel_local_ext, &s->vel_local);

  gkyl_cart_modal_serendip(&s->conf_basis, cdim, 1);
  gkyl_cart_modal_gkhybrid(&s->phase_basis, cdim, vdim);

  s->pmap = gkyl_position_map_null_new();
  struct gkyl_gk_geometry_inp geometry_inp = {
    .geometry_id = GKYL_GEOMETRY_MAPC2P,
    .world = {0.0, 0.0},
    .mapc2p = geom == GK3X2V_GEOM_SHEARED ? gk3x2v_mapc2p : gk3x2v_mapc2p_straight,
    .c2p_ctx = 0,
    .bfield_func = geom == GK3X2V_GEOM_SHEARED ? gk3x2v_bfield : gk3x2v_bfield_straight,
    .bfield_ctx = 0,
    .position_map = s->pmap,
    .grid = s->conf_grid,
    .local = s->conf_local,
    .local_ext = s->conf_local_ext,
    .global = s->conf_local,
    .global_ext = s->conf_local_ext,
    .basis = s->conf_basis,
    .geo_grid = s->conf_grid,
    .geo_local = s->conf_local,
    .geo_local_ext = s->conf_local_ext,
    .geo_global = s->conf_local,
    .geo_global_ext = s->conf_local_ext,
    .geo_basis = s->conf_basis,
  };
  s->gk_geom_ho = gkyl_gk_geometry_mapc2p_new(&geometry_inp);
  s->gk_geom = gkyl_gk_geometry_new(s->gk_geom_ho, &geometry_inp, true);

  // The DG geometry at quadrature nodes, as the app builds it.
  const struct gkyl_dg_geom_inp dg_geom_inp = {
    .grid = &s->conf_grid,
    .range = &s->conf_local_ext,
    .nquad = 2,
  };
  const struct gkyl_gk_dg_geom_inp gk_dg_geom_inp = {
    .grid = &s->conf_grid,
    .range = &s->conf_local_ext,
    .nquad = 2,
  };
  s->dg_geom_ho = gkyl_dg_geom_new(&dg_geom_inp);
  s->gk_dg_geom_ho = gkyl_gk_dg_geom_new(&gk_dg_geom_inp);
  gkyl_gk_dg_geom_populate_vol(s->dg_geom_ho, s->gk_dg_geom_ho, s->gk_geom_ho);
  gkyl_gk_dg_geom_populate_surf(s->dg_geom_ho, s->gk_dg_geom_ho, s->gk_geom_ho);
  s->dg_geom = gkyl_dg_geom_new_from_host(&dg_geom_inp, s->dg_geom_ho, true);
  s->gk_dg_geom = gkyl_gk_dg_geom_new_from_host(&gk_dg_geom_inp, s->gk_dg_geom_ho, true);

  struct gkyl_mapc2p_inp vel_c2p = {};
  if (mapped_vel) {
    vel_c2p.mapping = gk3x2v_vel_map;
  }
  s->vel_map_ho = gkyl_velocity_map_new(
    vel_c2p, s->phase_grid, s->vel_grid, s->phase_local, s->phase_local_ext, s->vel_local,
    s->vel_local_ext, false
  );
  s->vel_map = gkyl_velocity_map_new(
    vel_c2p, s->phase_grid, s->vel_grid, s->phase_local, s->phase_local_ext, s->vel_local,
    s->vel_local_ext, true
  );
}

static void
gk3x2v_setup_release(struct gk3x2v_setup *s)
{
  gkyl_velocity_map_release(s->vel_map);
  gkyl_velocity_map_release(s->vel_map_ho);
  gkyl_gk_dg_geom_release(s->gk_dg_geom);
  gkyl_gk_dg_geom_release(s->gk_dg_geom_ho);
  gkyl_dg_geom_release(s->dg_geom);
  gkyl_dg_geom_release(s->dg_geom_ho);
  gkyl_gk_geometry_release(s->gk_geom);
  gkyl_gk_geometry_release(s->gk_geom_ho);
  gkyl_position_map_release(s->pmap);
}

// Surface fluxes, RHS and CFL rates of the collisionless terms from the same inputs (random f, potential
// of kind phi_kind): the specialized device kernels against the generic device kernels (fluxes and RHS
// to relative L2 1e-12 with the same zero pattern, CFL rates bit for bit) and the host.
static void
test_collisionless(
  const char *name, enum gkyl_gk_collisionless_type type, bool mapped_vel, const bool *zero_flux,
  enum gk3x2v_geom geom, enum gk3x2v_phi phi_kind
)
{
  gk3x2v_rng = GK3X2V_RNG_SEED;
  gk3x2v_check_rel_l2();
  struct gk3x2v_setup s;
  gk3x2v_setup_init(&s, mapped_vel, geom, GK3X2V_NMU);
  const int pdim = 5;
  const double charge = -1.0, mass = 0.5;

  // Inputs and initial outputs on the host: the outputs start from random values, so a value a path
  // writes and the other does not shows up as a difference.
  struct gkyl_array *fin_ho =
    gk3x2v_random_array(s.phase_basis.num_basis, s.phase_local_ext.volume, -1.0, 1.0);
  struct gkyl_array *phi_ho =
    gk3x2v_random_array(s.conf_basis.num_basis, s.conf_local_ext.volume, -0.5, 0.5);
  if (phi_kind != GK3X2V_PHI_RANDOM) {
    // Keep the constant and x coefficients (modes 0 and 1); a near tie adds a tiny y slope (mode 2).
    for (long c = 0; c < s.conf_local_ext.volume; ++c) {
      double *phi_c = gkyl_array_fetch(phi_ho, c);
      for (int m = 2; m < s.conf_basis.num_basis; ++m) {
        phi_c[m] = 0.0;
      }
      if (phi_kind == GK3X2V_PHI_X_NEAR_TIE) {
        phi_c[2] = 1e-13 * phi_c[1];
      }
    }
  }
  const long flux_ncomp = 3 * 24 + 16; // conf surfaces (hybrid 2x2v basis) and vpar surface
  struct gkyl_array *flux0_ho =
    gk3x2v_random_array(flux_ncomp, s.phase_local_ext.volume, -1.0, 1.0);
  struct gkyl_array *cfl0_ho = gk3x2v_random_array(1, s.phase_local_ext.volume, 0.0, 1.0);
  struct gkyl_array *rhs0_ho =
    gk3x2v_random_array(s.phase_basis.num_basis, s.phase_local_ext.volume, -1.0, 1.0);

  struct gkyl_array *fin = gk3x2v_to_device(fin_ho), *phi = gk3x2v_to_device(phi_ho);

  enum gkyl_gyrokinetic_bc_type bctype_conf[2 * GKYL_MAX_CDIM];
  for (int i = 0; i < 2 * GKYL_MAX_CDIM; ++i) {
    bctype_conf[i] = GKYL_BC_GK_SPECIES_ABSORB;
  }

  // Surface fluxes: specialized and generic kernels of the same device updater.
  struct gkyl_gk_collisionless_flux *flux_op = gkyl_gk_collisionless_flux_new(
    &s.phase_grid, &s.conf_basis, &s.phase_basis, charge, mass, type, s.gk_geom, s.dg_geom,
    s.gk_dg_geom, s.vel_map, bctype_conf, true
  );
  TEST_CHECK(flux_op->surf_cu != gkyl_gk_collisionless_flux_surf_cu);
  struct gkyl_array *flux_spec = gk3x2v_to_device(flux0_ho), *cfl_spec = gk3x2v_to_device(cfl0_ho);
  struct gkyl_array *flux_gen = gk3x2v_to_device(flux0_ho), *cfl_gen = gk3x2v_to_device(cfl0_ho);
  gkyl_gk_collisionless_flux_surf(
    flux_op, &s.conf_local, &s.phase_local, &s.conf_local_ext, &s.phase_local_ext, phi, fin,
    flux_spec, cfl_spec
  );
  gk3x2v_check_launch();
  gkyl_gk_collisionless_flux_surf_cu(
    flux_op, &s.conf_local, &s.phase_local, &s.conf_local_ext, &s.phase_local_ext, phi, fin,
    flux_gen, cfl_gen
  );
  gk3x2v_check_launch();
  struct gk3x2v_cmp flux_cmp = gk3x2v_compare(flux_spec, flux_gen, flux0_ho, 0, flux_ncomp);
  long cfl_flux_diffs = gk3x2v_num_bit_diffs(cfl_spec, cfl_gen);
  printf(
    "\n  specialized vs generic surface fluxes: relative L2 %.2e, zero on both %ld, on one %ld",
    flux_cmp.rel_l2, flux_cmp.zero_both, flux_cmp.zero_mismatch
  );
  TEST_CHECK(flux_cmp.rel_l2 < 1e-12);
  TEST_MSG(
    "specialized surface fluxes differ from the generic ones by %g (relative L2)", flux_cmp.rel_l2
  );
  TEST_CHECK(flux_cmp.zero_mismatch == 0);
  TEST_MSG("%ld surface flux values are zero on one path only", flux_cmp.zero_mismatch);
  if (phi_kind == GK3X2V_PHI_X) {
    TEST_CHECK(flux_cmp.zero_both > 0); // the fixture has ties
  }
  if (phi_kind == GK3X2V_PHI_X_NEAR_TIE) {
    // The near-tie surfaces are the x surfaces (components 0 to 23).
    struct gk3x2v_cmp tie_cmp = gk3x2v_compare(flux_spec, flux_gen, flux0_ho, 0, 24);
    printf(
      "\n  near ties: x-surface fluxes relative L2 %.2e, largest relative difference of a value %.2e",
      tie_cmp.rel_l2, gk3x2v_flux_max_rel(flux_spec, flux_gen, flux0_ho)
    );
    TEST_CHECK(tie_cmp.rel_l2 < 1e-12);
    TEST_MSG("near ties: x-surface fluxes differ by %g (relative L2)", tie_cmp.rel_l2);
  }
  TEST_CHECK(cfl_flux_diffs == 0);
  TEST_MSG("specialized flux CFL rates differ from the generic ones in %ld cells", cfl_flux_diffs);

  // RHS: the specialized updater against the hyper-DG solver of its own equation.
  struct gkyl_dg_gyrokinetic_auxfields aux = {
    .flux_surf = flux_spec,
    .phi = phi,
    .apar = phi,
    .apardot = phi,
  };
  struct gkyl_dg_updater_gyrokinetic *slvr = gkyl_dg_updater_gyrokinetic_new(
    &s.phase_grid, &s.conf_basis, &s.phase_basis, &s.conf_local, &s.phase_local, zero_flux, charge,
    mass, type, s.gk_geom, s.vel_map, &aux, true
  );
  TEST_CHECK(
    slvr->advance == gkyl_dg_updater_gyrokinetic_3x2v_select_cu(&s.conf_basis, &s.phase_basis, type)
  );
  struct gkyl_array *rhs_spec = gk3x2v_to_device(rhs0_ho), *rhs_gen = gk3x2v_to_device(rhs0_ho);
  gkyl_array_copy(cfl_gen, cfl_spec);
  gkyl_dg_updater_gyrokinetic_advance(slvr, &s.phase_local, fin, cfl_spec, rhs_spec);
  gk3x2v_check_launch();
  gk3x2v_print_checksum(name, rhs_spec, cfl_spec);

  struct gkyl_dg_eqn *eqn = gkyl_dg_updater_gyrokinetic_acquire_eqn(slvr);
  int up_dirs[GKYL_MAX_DIM] = {0, 1, 2, 3};
  struct gkyl_hyper_dg *hdg = gkyl_hyper_dg_new(
    &s.phase_grid, &s.phase_basis, eqn, 4, up_dirs, slvr->zero_flux_flags, 1, true
  );
  gkyl_hyper_dg_advance(hdg, &s.phase_local, fin, cfl_gen, rhs_gen);
  gk3x2v_check_launch();
  struct gk3x2v_cmp rhs_cmp =
    gk3x2v_compare(rhs_spec, rhs_gen, rhs0_ho, 0, s.phase_basis.num_basis);
  long cfl_diffs = gk3x2v_num_bit_diffs(cfl_spec, cfl_gen);
  printf(
    "\n  specialized vs hyper-DG RHS: relative L2 %.2e, zero on one path %ld", rhs_cmp.rel_l2,
    rhs_cmp.zero_mismatch
  );
  TEST_CHECK(rhs_cmp.rel_l2 < 1e-12);
  TEST_MSG("specialized RHS differs from the hyper-DG one by %g (relative L2)", rhs_cmp.rel_l2);
  TEST_CHECK(rhs_cmp.zero_mismatch == 0);
  TEST_MSG("%ld RHS values are zero on one path only", rhs_cmp.zero_mismatch);
  TEST_CHECK(cfl_diffs == 0);
  TEST_MSG("specialized CFL rates differ from the hyper-DG ones in %ld cells", cfl_diffs);

  // The host path from the same inputs.
  struct gkyl_gk_collisionless_flux *flux_op_ho = gkyl_gk_collisionless_flux_new(
    &s.phase_grid, &s.conf_basis, &s.phase_basis, charge, mass, type, s.gk_geom_ho, s.dg_geom_ho,
    s.gk_dg_geom_ho, s.vel_map_ho, bctype_conf, false
  );
  struct gkyl_array *flux_ho = gkyl_array_new(GKYL_DOUBLE, flux_ncomp, s.phase_local_ext.volume);
  struct gkyl_array *cfl_ho = gkyl_array_new(GKYL_DOUBLE, 1, s.phase_local_ext.volume);
  struct gkyl_array *rhs_ho =
    gkyl_array_new(GKYL_DOUBLE, s.phase_basis.num_basis, s.phase_local_ext.volume);
  gkyl_array_copy(flux_ho, flux0_ho);
  gkyl_array_copy(cfl_ho, cfl0_ho);
  gkyl_array_copy(rhs_ho, rhs0_ho);
  gkyl_gk_collisionless_flux_surf(
    flux_op_ho, &s.conf_local, &s.phase_local, &s.conf_local_ext, &s.phase_local_ext, phi_ho,
    fin_ho, flux_ho, cfl_ho
  );
  struct gkyl_dg_gyrokinetic_auxfields aux_ho = {
    .flux_surf = flux_ho,
    .phi = phi_ho,
    .apar = phi_ho,
    .apardot = phi_ho,
  };
  struct gkyl_dg_updater_gyrokinetic *slvr_ho = gkyl_dg_updater_gyrokinetic_new(
    &s.phase_grid, &s.conf_basis, &s.phase_basis, &s.conf_local, &s.phase_local, zero_flux, charge,
    mass, type, s.gk_geom_ho, s.vel_map_ho, &aux_ho, false
  );
  gkyl_dg_updater_gyrokinetic_advance(slvr_ho, &s.phase_local, fin_ho, cfl_ho, rhs_ho);
  double flux_rel = gk3x2v_max_rel_diff(flux_spec, flux_ho);
  double rhs_rel = gk3x2v_max_rel_diff(rhs_spec, rhs_ho);
  double cfl_rel = gk3x2v_max_rel_diff(cfl_spec, cfl_ho);
  printf(
    "\n  device vs host: surface fluxes %.2e, RHS %.2e, CFL rates %.2e of the largest", flux_rel,
    rhs_rel, cfl_rel
  );
  TEST_CHECK(flux_rel < 1e-12);
  TEST_MSG("device and host surface fluxes differ by %g of the largest", flux_rel);
  TEST_CHECK(rhs_rel < 1e-12);
  TEST_MSG("device and host RHS differ by %g of the largest", rhs_rel);
  TEST_CHECK(cfl_rel < 1e-12);
  TEST_MSG("device and host CFL rates differ by %g of the largest", cfl_rel);

  gkyl_dg_updater_gyrokinetic_release(slvr_ho);
  gkyl_gk_collisionless_flux_release(flux_op_ho);
  gkyl_array_release(rhs_ho);
  gkyl_array_release(cfl_ho);
  gkyl_array_release(flux_ho);
  gkyl_hyper_dg_release(hdg);
  gkyl_dg_eqn_release(eqn);
  gkyl_dg_updater_gyrokinetic_release(slvr);
  gkyl_gk_collisionless_flux_release(flux_op);
  gkyl_array_release(rhs_gen);
  gkyl_array_release(rhs_spec);
  gkyl_array_release(cfl_gen);
  gkyl_array_release(flux_gen);
  gkyl_array_release(cfl_spec);
  gkyl_array_release(flux_spec);
  gkyl_array_release(phi);
  gkyl_array_release(fin);
  gkyl_array_release(rhs0_ho);
  gkyl_array_release(cfl0_ho);
  gkyl_array_release(flux0_ho);
  gkyl_array_release(phi_ho);
  gkyl_array_release(fin_ho);
  gk3x2v_setup_release(&s);
}

static void
test_collisionless_es(void)
{
  bool zero_flux[2 * GKYL_MAX_DIM] = {false};
  test_collisionless(
    "collisionless_es", GKYL_GK_COLLISIONLESS_ES, false, zero_flux, GK3X2V_GEOM_SHEARED,
    GK3X2V_PHI_RANDOM
  );
}

static void
test_collisionless_es_no_by(void)
{
  bool zero_flux[2 * GKYL_MAX_DIM] = {false};
  test_collisionless(
    "collisionless_es_no_by", GKYL_GK_COLLISIONLESS_ES_NO_BY, false, zero_flux, GK3X2V_GEOM_SHEARED,
    GK3X2V_PHI_RANDOM
  );
}

static void
test_collisionless_es_mapped_vel(void)
{
  bool zero_flux[2 * GKYL_MAX_DIM] = {false};
  test_collisionless(
    "collisionless_es_mapped_vel", GKYL_GK_COLLISIONLESS_ES, true, zero_flux, GK3X2V_GEOM_SHEARED,
    GK3X2V_PHI_RANDOM
  );
}

static void
test_collisionless_es_zero_flux_conf(void)
{
  // Zero-flux faces: both z faces and the lower x face (index d lower, d + pdim upper).
  const int pdim = 5;
  bool zero_flux[2 * GKYL_MAX_DIM] = {false};
  zero_flux[0] = true;
  zero_flux[2] = true;
  zero_flux[2 + pdim] = true;
  test_collisionless(
    "collisionless_es_zero_flux_conf/es_mapped_vel", GKYL_GK_COLLISIONLESS_ES, true, zero_flux,
    GK3X2V_GEOM_SHEARED, GK3X2V_PHI_RANDOM
  );
  test_collisionless(
    "collisionless_es_zero_flux_conf/es_no_by", GKYL_GK_COLLISIONLESS_ES_NO_BY, false, zero_flux,
    GK3X2V_GEOM_SHEARED, GK3X2V_PHI_RANDOM
  );
}

// Upwind ties: a straight uniform field and a potential varying along x only, so the phase-space
// velocity is exactly zero on surfaces where the generated expressions cancel (e.g. the x surfaces);
// then near ties, with a y variation 1e-13 times the x one.
static void
test_collisionless_es_ties(void)
{
  bool zero_flux[2 * GKYL_MAX_DIM] = {false};
  test_collisionless(
    "collisionless_es_ties/es_straight_x", GKYL_GK_COLLISIONLESS_ES, false, zero_flux,
    GK3X2V_GEOM_STRAIGHT, GK3X2V_PHI_X
  );
  test_collisionless(
    "collisionless_es_ties/es_no_by_mapped_vel_straight_x", GKYL_GK_COLLISIONLESS_ES_NO_BY, true,
    zero_flux, GK3X2V_GEOM_STRAIGHT, GK3X2V_PHI_X
  );
  test_collisionless(
    "collisionless_es_ties/es_straight_near_tie", GKYL_GK_COLLISIONLESS_ES, false, zero_flux,
    GK3X2V_GEOM_STRAIGHT, GK3X2V_PHI_X_NEAR_TIE
  );
  test_collisionless(
    "collisionless_es_ties/es_mapped_vel_sheared_near_tie", GKYL_GK_COLLISIONLESS_ES, true,
    zero_flux, GK3X2V_GEOM_SHEARED, GK3X2V_PHI_X_NEAR_TIE
  );
}

// LBO RHS and CFL rates from the same random inputs, where some cells fail the admission of the
// drag or the diffusion term: the specialized device kernel against the drag and diffusion hyper-DG
// passes (RHS to relative L2 1e-12 with the same zero pattern, CFL rates bit for bit) and the host, on
// a grid of nmu mu cells.
static void
test_lbo(const char *name, bool mapped_vel, int nmu)
{
  gk3x2v_rng = GK3X2V_RNG_SEED;
  gk3x2v_check_rel_l2();
  struct gk3x2v_setup s;
  gk3x2v_setup_init(&s, mapped_vel, GK3X2V_GEOM_SHEARED, nmu);
  if (!mapped_vel) {
    // Whether the launcher's staged copy of f fits a block of this device (its own test, repeated
    // here so the log shows which identity-map instance ran).
    int dev, smem_optin;
    checkCuda(cudaGetDevice(&dev));
    checkCuda(cudaDeviceGetAttribute(&smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
    const long stage_bytes =
      (256L + 2L * nmu) *
      ((s.phase_basis.num_basis + 1L) * (long)sizeof(double) + (long)sizeof(long));
    printf(
      "\n  Nmu %d: staged LBO copy %ld B, device opt-in limit %d B: %s instance", nmu, stage_bytes,
      smem_optin, stage_bytes <= smem_optin ? "staged" : "unstaged"
    );
  }
  const double mass = 0.5;
  const int num_cbasis = s.conf_basis.num_basis;
  const long conf_vol = s.conf_local_ext.volume;

  // Collision frequencies and moments; each term has its own, and some cells fail an admission
  // test (temperature not positive, M2 not positive, or mean flow beyond the grid).
  struct gkyl_array *nu_sum_ho[2], *nu_prim_ho[2], *m2self_ho[2];
  for (int term = 0; term < 2; ++term) {
    nu_sum_ho[term] = gk3x2v_random_array(num_cbasis, conf_vol, -0.1, 0.1);
    nu_prim_ho[term] = gk3x2v_random_array(2 * num_cbasis, conf_vol, -0.1, 0.1);
    m2self_ho[term] = gk3x2v_random_array(num_cbasis, conf_vol, -0.1, 0.1);
    for (long c = 0; c < conf_vol; ++c) {
      double *nu_sum = gkyl_array_fetch(nu_sum_ho[term], c);
      double *nu_prim = gkyl_array_fetch(nu_prim_ho[term], c);
      double *m2self = gkyl_array_fetch(m2self_ho[term], c);
      nu_sum[0] = gk3x2v_rand(0.5, 1.5);
      nu_prim[0] = gk3x2v_rand(-0.3, 0.3) * nu_sum[0];
      nu_prim[num_cbasis] = gk3x2v_rand(0.2, 0.6) * nu_sum[0];
      m2self[0] = gk3x2v_rand(0.5, 1.5);
      if ((c + term) % 5 == 0) {
        nu_prim[num_cbasis] = -0.1;
      }
      if ((c + 2 * term) % 7 == 3) {
        m2self[0] = -1.0;
      }
      if ((c + term) % 11 == 1) {
        nu_prim[0] = 10.0 * nu_sum[0];
      }
    }
  }
  struct gkyl_array *fin_ho =
    gk3x2v_random_array(s.phase_basis.num_basis, s.phase_local_ext.volume, -1.0, 1.0);
  struct gkyl_array *cfl0_ho = gk3x2v_random_array(1, s.phase_local_ext.volume, 0.0, 1.0);
  struct gkyl_array *rhs0_ho =
    gk3x2v_random_array(s.phase_basis.num_basis, s.phase_local_ext.volume, -1.0, 1.0);

  struct gkyl_array *nu_sum[2], *nu_prim[2], *m2self[2];
  for (int term = 0; term < 2; ++term) {
    nu_sum[term] = gk3x2v_to_device(nu_sum_ho[term]);
    nu_prim[term] = gk3x2v_to_device(nu_prim_ho[term]);
    m2self[term] = gk3x2v_to_device(m2self_ho[term]);
  }
  struct gkyl_array *fin = gk3x2v_to_device(fin_ho);
  struct gkyl_dg_lbo_gyrokinetic_drag_auxfields drag_aux = {
    .nuSum = nu_sum[0],
    .nuPrimMomsSum = nu_prim[0],
    .m2self = m2self[0],
  };
  struct gkyl_dg_lbo_gyrokinetic_diff_auxfields diff_aux = {
    .nuSum = nu_sum[1],
    .nuPrimMomsSum = nu_prim[1],
    .m2self = m2self[1],
  };

  // Specialized updater.
  struct gkyl_dg_updater_collisions *lbo = gkyl_dg_updater_lbo_gyrokinetic_new(
    &s.phase_grid, &s.conf_basis, &s.phase_basis, &s.conf_local, &drag_aux, &diff_aux, mass,
    s.gk_geom, s.vel_map, true
  );
  struct gkyl_array *rhs_spec = gk3x2v_to_device(rhs0_ho), *cfl_spec = gk3x2v_to_device(cfl0_ho);
  gkyl_dg_updater_lbo_gyrokinetic_advance(lbo, &s.phase_local, fin, cfl_spec, rhs_spec);
  gk3x2v_check_launch();
  gk3x2v_print_checksum(name, rhs_spec, cfl_spec);

  // The drag and diffusion hyper-DG passes.
  struct gkyl_dg_eqn *drag = gkyl_dg_lbo_gyrokinetic_drag_new(
    &s.conf_basis, &s.phase_basis, &s.conf_local, &s.phase_grid, mass, s.gk_geom, s.vel_map, true
  );
  gkyl_lbo_gyrokinetic_drag_set_auxfields(drag, drag_aux);
  struct gkyl_dg_eqn *diff = gkyl_dg_lbo_gyrokinetic_diff_new(
    &s.conf_basis, &s.phase_basis, &s.conf_local, &s.phase_grid, mass, s.gk_geom, s.vel_map, true
  );
  gkyl_lbo_gyrokinetic_diff_set_auxfields(diff, diff_aux);
  int up_dirs[GKYL_MAX_DIM] = {3, 4};
  int zero_flux_flags[2 * GKYL_MAX_DIM] = {0};
  for (int d = 3; d < 5; ++d) {
    zero_flux_flags[d] = zero_flux_flags[d + 5] = 1;
  }
  struct gkyl_hyper_dg *hdg_drag =
    gkyl_hyper_dg_new(&s.phase_grid, &s.phase_basis, drag, 2, up_dirs, zero_flux_flags, 1, true);
  struct gkyl_hyper_dg *hdg_diff =
    gkyl_hyper_dg_new(&s.phase_grid, &s.phase_basis, diff, 2, up_dirs, zero_flux_flags, 1, true);
  struct gkyl_array *rhs_gen = gk3x2v_to_device(rhs0_ho), *cfl_gen = gk3x2v_to_device(cfl0_ho);
  gkyl_hyper_dg_advance(hdg_drag, &s.phase_local, fin, cfl_gen, rhs_gen);
  gkyl_hyper_dg_advance(hdg_diff, &s.phase_local, fin, cfl_gen, rhs_gen);
  gk3x2v_check_launch();

  struct gk3x2v_cmp rhs_cmp =
    gk3x2v_compare(rhs_spec, rhs_gen, rhs0_ho, 0, s.phase_basis.num_basis);
  long cfl_diffs = gk3x2v_num_bit_diffs(cfl_spec, cfl_gen);
  printf(
    "\n  specialized vs hyper-DG LBO RHS: relative L2 %.2e, zero on one path %ld", rhs_cmp.rel_l2,
    rhs_cmp.zero_mismatch
  );
  TEST_CHECK(rhs_cmp.rel_l2 < 1e-12);
  TEST_MSG(
    "specialized LBO RHS differs from the hyper-DG passes by %g (relative L2)", rhs_cmp.rel_l2
  );
  TEST_CHECK(rhs_cmp.zero_mismatch == 0);
  TEST_MSG("%ld LBO RHS values are zero on one path only", rhs_cmp.zero_mismatch);
  TEST_CHECK(cfl_diffs == 0);
  TEST_MSG("specialized LBO CFL rates differ from the hyper-DG passes in %ld cells", cfl_diffs);

  // The host path.
  struct gkyl_dg_lbo_gyrokinetic_drag_auxfields drag_aux_ho = {
    .nuSum = nu_sum_ho[0],
    .nuPrimMomsSum = nu_prim_ho[0],
    .m2self = m2self_ho[0],
  };
  struct gkyl_dg_lbo_gyrokinetic_diff_auxfields diff_aux_ho = {
    .nuSum = nu_sum_ho[1],
    .nuPrimMomsSum = nu_prim_ho[1],
    .m2self = m2self_ho[1],
  };
  struct gkyl_dg_updater_collisions *lbo_ho = gkyl_dg_updater_lbo_gyrokinetic_new(
    &s.phase_grid, &s.conf_basis, &s.phase_basis, &s.conf_local, &drag_aux_ho, &diff_aux_ho, mass,
    s.gk_geom_ho, s.vel_map_ho, false
  );
  struct gkyl_array *rhs_ho =
    gkyl_array_new(GKYL_DOUBLE, s.phase_basis.num_basis, s.phase_local_ext.volume);
  struct gkyl_array *cfl_ho = gkyl_array_new(GKYL_DOUBLE, 1, s.phase_local_ext.volume);
  gkyl_array_copy(rhs_ho, rhs0_ho);
  gkyl_array_copy(cfl_ho, cfl0_ho);
  gkyl_dg_updater_lbo_gyrokinetic_advance(lbo_ho, &s.phase_local, fin_ho, cfl_ho, rhs_ho);
  double rhs_rel = gk3x2v_max_rel_diff(rhs_spec, rhs_ho);
  double cfl_rel = gk3x2v_max_rel_diff(cfl_spec, cfl_ho);
  printf("\n  device vs host: LBO RHS %.2e, CFL rates %.2e of the largest", rhs_rel, cfl_rel);
  TEST_CHECK(rhs_rel < 1e-12);
  TEST_MSG("device and host LBO RHS differ by %g of the largest", rhs_rel);
  TEST_CHECK(cfl_rel < 1e-12);
  TEST_MSG("device and host LBO CFL rates differ by %g of the largest", cfl_rel);

  gkyl_dg_updater_lbo_gyrokinetic_release(lbo_ho);
  gkyl_array_release(cfl_ho);
  gkyl_array_release(rhs_ho);
  gkyl_hyper_dg_release(hdg_diff);
  gkyl_hyper_dg_release(hdg_drag);
  gkyl_dg_eqn_release(diff);
  gkyl_dg_eqn_release(drag);
  gkyl_array_release(cfl_gen);
  gkyl_array_release(rhs_gen);
  gkyl_array_release(cfl_spec);
  gkyl_array_release(rhs_spec);
  gkyl_dg_updater_lbo_gyrokinetic_release(lbo);
  gkyl_array_release(fin);
  for (int term = 0; term < 2; ++term) {
    gkyl_array_release(m2self[term]);
    gkyl_array_release(nu_prim[term]);
    gkyl_array_release(nu_sum[term]);
    gkyl_array_release(m2self_ho[term]);
    gkyl_array_release(nu_prim_ho[term]);
    gkyl_array_release(nu_sum_ho[term]);
  }
  gkyl_array_release(rhs0_ho);
  gkyl_array_release(cfl0_ho);
  gkyl_array_release(fin_ho);
  gk3x2v_setup_release(&s);
}

static void
test_lbo_identity_vel(void)
{
  test_lbo("lbo_identity_vel", false, GK3X2V_NMU);
}

static void
test_lbo_mapped_vel(void)
{
  test_lbo("lbo_mapped_vel", true, GK3X2V_NMU);
}

static void
test_lbo_identity_vel_wide_mu(void)
{
  test_lbo("lbo_identity_vel_wide_mu", false, GK3X2V_WIDE_NMU);
}

static void
test_lbo_mapped_vel_wide_mu(void)
{
  test_lbo("lbo_mapped_vel_wide_mu", true, GK3X2V_WIDE_NMU);
}

// Fails the test (without exiting) on a launch error of the kernels launched before it on an empty
// range of the operator what, then on an execution error. The CUDA runtime is linked statically into
// each library and into this executable, each copy with its own last error, so cudaGetLastError here
// sees launch errors of this executable's runtime only; a zero-block launch inside the library (an
// invalid configuration) is caught by running this test under compute-sanitizer, which reports the
// failed cudaLaunchKernel of every runtime copy (e.g. memcheck --error-exitcode 99).
static void
gk3x2v_check_empty_launch(const char *what)
{
  cudaError_t err = cudaGetLastError();
  TEST_CHECK(err == cudaSuccess);
  TEST_MSG("%s on an empty range: %s", what, cudaGetErrorString(err));
  checkCuda(cudaDeviceSynchronize());
}

// Empty update ranges: a constructor-built phase subrange with lower > upper in x (volume 0, its
// cached nblocks 1). Each specialized launcher (surface fluxes, DG RHS, LBO RHS) must launch nothing,
// since a launch of zero blocks is an invalid configuration, and leave its outputs unchanged bit for
// bit. Run for both template instances of each launcher (ES with the identity velocity map, ES without
// by with the mapped one).
static void
test_empty_range_one(enum gkyl_gk_collisionless_type type, bool mapped_vel)
{
  struct gk3x2v_setup s;
  gk3x2v_setup_init(&s, mapped_vel, GK3X2V_GEOM_SHEARED, GK3X2V_NMU);
  const int pdim = 5;
  const double charge = -1.0, mass = 0.5;
  int lower[GKYL_MAX_DIM], upper[GKYL_MAX_DIM];
  for (int d = 0; d < pdim; ++d) {
    lower[d] = upper[d] = s.phase_local.lower[d];
  }
  lower[0] = upper[0] + 1;
  struct gkyl_range empty;
  gkyl_sub_range_init(&empty, &s.phase_local_ext, lower, upper);
  TEST_CHECK(empty.volume == 0 && empty.nblocks == 1);

  const int num_cbasis = s.conf_basis.num_basis, num_basis = s.phase_basis.num_basis;
  const long conf_vol = s.conf_local_ext.volume, phase_vol = s.phase_local_ext.volume;
  const long flux_ncomp = 3 * 24 + 16; // conf surfaces (hybrid 2x2v basis) and vpar surface
  struct gkyl_array *fin_ho = gk3x2v_random_array(num_basis, phase_vol, -1.0, 1.0);
  struct gkyl_array *phi_ho = gk3x2v_random_array(num_cbasis, conf_vol, -0.5, 0.5);
  struct gkyl_array *flux0_ho = gk3x2v_random_array(flux_ncomp, phase_vol, -1.0, 1.0);
  struct gkyl_array *cfl0_ho = gk3x2v_random_array(1, phase_vol, 0.0, 1.0);
  struct gkyl_array *rhs0_ho = gk3x2v_random_array(num_basis, phase_vol, -1.0, 1.0);
  struct gkyl_array *coll_ho[3] = {
    gk3x2v_random_array(num_cbasis, conf_vol, 0.5, 1.5),
    gk3x2v_random_array(2 * num_cbasis, conf_vol, 0.2, 0.6),
    gk3x2v_random_array(num_cbasis, conf_vol, 0.5, 1.5)
  };
  struct gkyl_array *fin = gk3x2v_to_device(fin_ho), *phi = gk3x2v_to_device(phi_ho);
  struct gkyl_array *flux = gk3x2v_to_device(flux0_ho), *cfl = gk3x2v_to_device(cfl0_ho);
  struct gkyl_array *rhs = gk3x2v_to_device(rhs0_ho);
  struct gkyl_array *coll[3];
  for (int k = 0; k < 3; ++k) {
    coll[k] = gk3x2v_to_device(coll_ho[k]);
  }
  gk3x2v_check_launch();

  enum gkyl_gyrokinetic_bc_type bctype_conf[2 * GKYL_MAX_CDIM];
  for (int i = 0; i < 2 * GKYL_MAX_CDIM; ++i) {
    bctype_conf[i] = GKYL_BC_GK_SPECIES_ABSORB;
  }
  struct gkyl_gk_collisionless_flux *flux_op = gkyl_gk_collisionless_flux_new(
    &s.phase_grid, &s.conf_basis, &s.phase_basis, charge, mass, type, s.gk_geom, s.dg_geom,
    s.gk_dg_geom, s.vel_map, bctype_conf, true
  );
  TEST_CHECK(flux_op->surf_cu != gkyl_gk_collisionless_flux_surf_cu);
  gkyl_gk_collisionless_flux_surf(
    flux_op, &s.conf_local, &empty, &s.conf_local_ext, &s.phase_local_ext, phi, fin, flux, cfl
  );
  gk3x2v_check_empty_launch("specialized surface fluxes");

  bool zero_flux[2 * GKYL_MAX_DIM] = {false};
  struct gkyl_dg_gyrokinetic_auxfields aux = {
    .flux_surf = flux,
    .phi = phi,
    .apar = phi,
    .apardot = phi,
  };
  struct gkyl_dg_updater_gyrokinetic *slvr = gkyl_dg_updater_gyrokinetic_new(
    &s.phase_grid, &s.conf_basis, &s.phase_basis, &s.conf_local, &s.phase_local, zero_flux, charge,
    mass, type, s.gk_geom, s.vel_map, &aux, true
  );
  TEST_CHECK(
    slvr->advance == gkyl_dg_updater_gyrokinetic_3x2v_select_cu(&s.conf_basis, &s.phase_basis, type)
  );
  gkyl_dg_updater_gyrokinetic_advance(slvr, &empty, fin, cfl, rhs);
  gk3x2v_check_empty_launch("specialized DG RHS");

  struct gkyl_dg_lbo_gyrokinetic_drag_auxfields drag_aux = {
    .nuSum = coll[0],
    .nuPrimMomsSum = coll[1],
    .m2self = coll[2],
  };
  struct gkyl_dg_lbo_gyrokinetic_diff_auxfields diff_aux = {
    .nuSum = coll[0],
    .nuPrimMomsSum = coll[1],
    .m2self = coll[2],
  };
  struct gkyl_dg_updater_collisions *lbo = gkyl_dg_updater_lbo_gyrokinetic_new(
    &s.phase_grid, &s.conf_basis, &s.phase_basis, &s.conf_local, &drag_aux, &diff_aux, mass,
    s.gk_geom, s.vel_map, true
  );
  struct dg_updater_lbo_gyrokinetic_3x2v_inp inp_3x2v;
  TEST_CHECK(
    container_of(lbo, struct dg_updater_lbo_gyrokinetic, coll)->advance ==
    gkyl_dg_updater_lbo_gyrokinetic_3x2v_select_cu(
      &s.conf_basis, &s.phase_basis, &s.conf_local, &drag_aux, &diff_aux, mass, s.gk_geom,
      s.vel_map, &inp_3x2v
    )
  );
  gkyl_dg_updater_lbo_gyrokinetic_advance(lbo, &empty, fin, cfl, rhs);
  gk3x2v_check_empty_launch("specialized LBO RHS");

  long flux_diffs = gk3x2v_num_bit_diffs(flux, flux0_ho);
  long cfl_diffs = gk3x2v_num_bit_diffs(cfl, cfl0_ho);
  long rhs_diffs = gk3x2v_num_bit_diffs(rhs, rhs0_ho);
  TEST_CHECK(flux_diffs == 0 && cfl_diffs == 0 && rhs_diffs == 0);
  TEST_MSG(
    "an empty range changed %ld surface flux, %ld CFL rate and %ld RHS values", flux_diffs,
    cfl_diffs, rhs_diffs
  );

  gkyl_dg_updater_lbo_gyrokinetic_release(lbo);
  gkyl_dg_updater_gyrokinetic_release(slvr);
  gkyl_gk_collisionless_flux_release(flux_op);
  for (int k = 0; k < 3; ++k) {
    gkyl_array_release(coll[k]);
    gkyl_array_release(coll_ho[k]);
  }
  gkyl_array_release(rhs);
  gkyl_array_release(cfl);
  gkyl_array_release(flux);
  gkyl_array_release(phi);
  gkyl_array_release(fin);
  gkyl_array_release(rhs0_ho);
  gkyl_array_release(cfl0_ho);
  gkyl_array_release(flux0_ho);
  gkyl_array_release(phi_ho);
  gkyl_array_release(fin_ho);
  gk3x2v_setup_release(&s);
}

static void
test_empty_range(void)
{
  test_empty_range_one(GKYL_GK_COLLISIONLESS_ES, false);
  test_empty_range_one(GKYL_GK_COLLISIONLESS_ES_NO_BY, true);
}

// A phase range one vpar cell wide: its vpar-surface range (the phase range without its lowest vpar
// layer) is empty, while the configuration-space surfaces are not. The specialized surface fluxes must
// launch only the configuration-space kernel and match the generic ones (relative L2 1e-12, same zero
// pattern, CFL rates bit for bit), writing some values.
static void
test_empty_vpar_surface_range(void)
{
  struct gk3x2v_setup s;
  gk3x2v_setup_init(&s, false, GK3X2V_GEOM_SHEARED, GK3X2V_NMU);
  const double charge = -1.0, mass = 0.5;
  int lower[GKYL_MAX_DIM], upper[GKYL_MAX_DIM];
  for (int d = 0; d < 5; ++d) {
    lower[d] = s.phase_local.lower[d];
    upper[d] = s.phase_local.upper[d];
  }
  lower[3] = upper[3] = s.phase_local.lower[3] + 2;
  struct gkyl_range one_vpar, vpar_range;
  gkyl_sub_range_init(&one_vpar, &s.phase_local_ext, lower, upper);
  gk_collisionless_flux_vpar_range(&vpar_range, &one_vpar, &s.phase_local_ext, 3);
  TEST_CHECK(one_vpar.volume > 0 && vpar_range.volume == 0);

  const long flux_ncomp = 3 * 24 + 16;
  struct gkyl_array *fin_ho =
    gk3x2v_random_array(s.phase_basis.num_basis, s.phase_local_ext.volume, -1.0, 1.0);
  struct gkyl_array *phi_ho =
    gk3x2v_random_array(s.conf_basis.num_basis, s.conf_local_ext.volume, -0.5, 0.5);
  struct gkyl_array *flux0_ho =
    gk3x2v_random_array(flux_ncomp, s.phase_local_ext.volume, -1.0, 1.0);
  struct gkyl_array *cfl0_ho = gk3x2v_random_array(1, s.phase_local_ext.volume, 0.0, 1.0);
  struct gkyl_array *fin = gk3x2v_to_device(fin_ho), *phi = gk3x2v_to_device(phi_ho);
  struct gkyl_array *flux_spec = gk3x2v_to_device(flux0_ho), *cfl_spec = gk3x2v_to_device(cfl0_ho);
  struct gkyl_array *flux_gen = gk3x2v_to_device(flux0_ho), *cfl_gen = gk3x2v_to_device(cfl0_ho);
  gk3x2v_check_launch();

  enum gkyl_gyrokinetic_bc_type bctype_conf[2 * GKYL_MAX_CDIM];
  for (int i = 0; i < 2 * GKYL_MAX_CDIM; ++i) {
    bctype_conf[i] = GKYL_BC_GK_SPECIES_ABSORB;
  }
  struct gkyl_gk_collisionless_flux *flux_op = gkyl_gk_collisionless_flux_new(
    &s.phase_grid, &s.conf_basis, &s.phase_basis, charge, mass, GKYL_GK_COLLISIONLESS_ES, s.gk_geom,
    s.dg_geom, s.gk_dg_geom, s.vel_map, bctype_conf, true
  );
  TEST_CHECK(flux_op->surf_cu != gkyl_gk_collisionless_flux_surf_cu);
  gkyl_gk_collisionless_flux_surf(
    flux_op, &s.conf_local, &one_vpar, &s.conf_local_ext, &s.phase_local_ext, phi, fin, flux_spec,
    cfl_spec
  );
  gk3x2v_check_empty_launch("specialized vpar-surface fluxes");
  gkyl_gk_collisionless_flux_surf_cu(
    flux_op, &s.conf_local, &one_vpar, &s.conf_local_ext, &s.phase_local_ext, phi, fin, flux_gen,
    cfl_gen
  );
  gk3x2v_check_launch();

  struct gk3x2v_cmp flux_cmp = gk3x2v_compare(flux_spec, flux_gen, flux0_ho, 0, flux_ncomp);
  long written = gk3x2v_num_bit_diffs(flux_spec, flux0_ho);
  long cfl_diffs = gk3x2v_num_bit_diffs(cfl_spec, cfl_gen);
  TEST_CHECK(written > 0);
  TEST_CHECK(flux_cmp.rel_l2 < 1e-12 && flux_cmp.zero_mismatch == 0);
  TEST_MSG(
    "one vpar cell: surface fluxes differ by %g (relative L2), %ld zero on one path only",
    flux_cmp.rel_l2, flux_cmp.zero_mismatch
  );
  TEST_CHECK(cfl_diffs == 0);
  TEST_MSG("one vpar cell: CFL rates differ in %ld cells", cfl_diffs);

  gkyl_gk_collisionless_flux_release(flux_op);
  gkyl_array_release(cfl_gen);
  gkyl_array_release(flux_gen);
  gkyl_array_release(cfl_spec);
  gkyl_array_release(flux_spec);
  gkyl_array_release(phi);
  gkyl_array_release(fin);
  gkyl_array_release(cfl0_ho);
  gkyl_array_release(flux0_ho);
  gkyl_array_release(phi_ho);
  gkyl_array_release(fin_ho);
  gk3x2v_setup_release(&s);
}

// The specializations apply to 3x2v p1 with a serendipity configuration basis and the hybrid phase
// basis, to the electrostatic models, and (surface fluxes) without SKIP BCs; anything else keeps the
// generic path.
static void
test_selection(void)
{
  struct gkyl_basis cbasis3, pbasis3, cbasis2, pbasis2;
  gkyl_cart_modal_serendip(&cbasis3, 3, 1);
  gkyl_cart_modal_gkhybrid(&pbasis3, 3, 2);
  gkyl_cart_modal_serendip(&cbasis2, 2, 1);
  gkyl_cart_modal_gkhybrid(&pbasis2, 2, 2);

  enum gkyl_gyrokinetic_bc_type bctype_conf[2 * GKYL_MAX_CDIM];
  for (int i = 0; i < 2 * GKYL_MAX_CDIM; ++i) {
    bctype_conf[i] = GKYL_BC_GK_SPECIES_ABSORB;
  }
  TEST_CHECK(
    gkyl_gk_collisionless_flux_3x2v_select_cu(
      &cbasis3, &pbasis3, GKYL_GK_COLLISIONLESS_ES, bctype_conf
    ) != 0
  );
  TEST_CHECK(!gkyl_gk_collisionless_flux_3x2v_select_cu(
    &cbasis2, &pbasis2, GKYL_GK_COLLISIONLESS_ES, bctype_conf
  ));
  TEST_CHECK(!gkyl_gk_collisionless_flux_3x2v_select_cu(
    &cbasis3, &pbasis3, GKYL_GK_COLLISIONLESS_EM_BPERP, bctype_conf
  ));
  bctype_conf[GKYL_MAX_CDIM + 2] = GKYL_BC_GK_SKIP;
  TEST_CHECK(!gkyl_gk_collisionless_flux_3x2v_select_cu(
    &cbasis3, &pbasis3, GKYL_GK_COLLISIONLESS_ES, bctype_conf
  ));

  TEST_CHECK(
    gkyl_dg_updater_gyrokinetic_3x2v_select_cu(&cbasis3, &pbasis3, GKYL_GK_COLLISIONLESS_ES_NO_BY) !=
    0
  );
  TEST_CHECK(
    !gkyl_dg_updater_gyrokinetic_3x2v_select_cu(&cbasis2, &pbasis2, GKYL_GK_COLLISIONLESS_ES)
  );
  TEST_CHECK(
    !gkyl_dg_updater_gyrokinetic_3x2v_select_cu(&cbasis3, &pbasis3, GKYL_GK_COLLISIONLESS_PASSIVE)
  );
}

#endif

TEST_LIST = {
#ifdef GKYL_HAVE_CUDA
  {"rel_l2_self_test", gk3x2v_check_rel_l2},
  {"collisionless_es", test_collisionless_es},
  {"collisionless_es_no_by", test_collisionless_es_no_by},
  {"collisionless_es_mapped_vel", test_collisionless_es_mapped_vel},
  {"collisionless_es_zero_flux_conf", test_collisionless_es_zero_flux_conf},
  {"collisionless_es_ties", test_collisionless_es_ties},
  {"lbo_identity_vel", test_lbo_identity_vel},
  {"lbo_mapped_vel", test_lbo_mapped_vel},
  {"lbo_identity_vel_wide_mu", test_lbo_identity_vel_wide_mu},
  {"lbo_mapped_vel_wide_mu", test_lbo_mapped_vel_wide_mu},
  {"empty_range", test_empty_range},
  {"empty_vpar_surface_range", test_empty_vpar_surface_range},
  {"selection", test_selection},
#endif
  {NULL, NULL}
};
