// Single-warp batched LU solve of gkyl_nmat_linsolve_lu_pa on the GPU (systems with nr <= 32,
// core/zero/gkyl_mat_warp_lu_priv.h), checked against an independent binary128 Gaussian
// elimination with LAPACK dgetrf pivoting (the FS-AC-13 contract):
// - forward error < 1e-13 and scaled backward residual <= 64 N u for kappa_2(A) <= 1e3, and the
//   rho_N-scaled bounds for kappa_2(A) = 1e8;
// - pivot rows equal to the oracle's and to cublasDgetrfBatched's wherever the column maxima are
//   distinct, and to the oracle's and host LAPACKE_dgetrf's on exact magnitude ties;
// - info = k + 1 at the first exactly zero pivot, with that system left unsolved and the call
//   reporting failure; a NaN or an infinity in a system (in its matrix, or produced by its
//   elimination) is not a failure (info 0, as cuBLAS getrf), and every solution column of that
//   system is NaN; a NaN or an infinity in a right-hand side alone leaves that column non-finite;
// - batches whose last 4-warp block is partial;
// - no cuBLAS handle for nr <= 32.
// The default build compiles this file with fast math (-ffinite-math-only), under which the compiler
// may fold isnan(), isinf() and isfinite() to constants and a comparison with INFINITY to false, so
// nonfinite values are classified from their bit pattern and a result that cannot be compared is a
// finite sentinel that fails every tolerance check.
#include <acutest.h>

#include <gkyl_alloc.h>
#include <gkyl_mat.h>
#include <gkyl_mat_priv.h>
#include <gkyl_util.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

// The binary128 oracle's type: gcc's __float128 where the compiler has it (__SIZEOF_FLOAT128__, as
// on x86-64), else long double where that is binary128 (LDBL_MANT_DIG 113, as on aarch64 Linux,
// where gcc has no __float128). Without either, the cases are not built.
#if defined(__SIZEOF_FLOAT128__)
typedef __float128 qreal;
#define WARP_LU_HAVE_BINARY128
#elif LDBL_MANT_DIG == 113
typedef long double qreal;
#define WARP_LU_HAVE_BINARY128
#endif

#if defined(GKYL_HAVE_CUDA) && defined(WARP_LU_HAVE_BINARY128)
#define WARP_LU_HAVE_CASES

#include <cublas_v2.h>

#if !defined(GKYL_HAVE_LAPACK_LITE) && !defined(GKYL_USING_FRAMEWORK_ACCELERATE)
#include <lapacke.h>
#define WARP_LU_HAVE_LAPACKE
#endif

static const double unit_roundoff = 0x1p-53;

// Largest system size of the oracle, and of the generated matrices (one beyond the warp path).
#define WARP_LU_MAX_N 32
#define WARP_LU_MAX_GEN_N 33

// Deterministic xorshift64* generator.
static uint64_t
rng_next(uint64_t *state)
{
  *state ^= *state >> 12;
  *state ^= *state << 25;
  *state ^= *state >> 27;
  return *state * 0x2545F4914F6CDD1DULL;
}

// Uniform in [-1, 1).
static double
rng_uniform(uint64_t *state)
{
  return 2.0 * ((rng_next(state) >> 11) * 0x1p-53) - 1.0;
}

// Value of forward_error and backward_residual for a result with a nonfinite entry: finite, and
// above every tolerance.
static const double warp_lu_not_comparable = DBL_MAX;

// True if x is finite, read from the exponent field of its bit pattern (all ones for infinities and
// NaNs), which fast math cannot fold away.
static bool
warp_lu_is_finite(double x)
{
  uint64_t bits;
  memcpy(&bits, &x, sizeof(bits));
  return ((bits >> 52) & 0x7ff) != 0x7ff;
}

// True if x is a NaN, from its bit pattern: exponent field all ones and a nonzero fraction.
static bool
warp_lu_is_nan(double x)
{
  uint64_t bits;
  memcpy(&bits, &x, sizeof(bits));
  return !warp_lu_is_finite(x) && (bits & 0xfffffffffffffULL) != 0;
}

// Pivot magnitude the oracle gives an entry that is not finite in binary64 (a NaN, an infinity, or
// a __float128 value beyond the binary64 range): finite in __float128 and larger than every finite
// binary64 magnitude, so that it wins every pivot search as the device's +infinity does.
static qreal
warp_lu_nonfinite_mag(void)
{
  return (qreal)DBL_MAX * 4;
}

static qreal
qabs(qreal v)
{
  return v < 0 ? -v : v;
}

// Square root of v >= 0 in __float128 (no libquadmath): v scaled by an even power of two into the
// binary64 range, a binary64 seed, two Newton steps (53 -> 106 -> more than 113 bits), and the
// root scaled back, so that sums of squares beyond the binary64 range keep their root.
static qreal
qsqrt(qreal v)
{
  if (v == 0) {
    return 0;
  }
  const qreal step = 0x1p512, root_step = 0x1p256;
  qreal root_scale = 1;
  while (v > step) {
    v /= step;
    root_scale *= root_step;
  }
  while (v < 1 / step) {
    v *= step;
    root_scale /= root_step;
  }
  qreal root = sqrt((double)v);
  root = 0.5 * (root + v / root);
  root = 0.5 * (root + v / root);
  return root * root_scale;
}

// Result of the oracle elimination of one system.
struct lu_oracle {
  int info; // 0, or k + 1 at the first exactly zero pivot
  bool nonfinite; // a pivot column (rows k..n-1) held a NaN or an infinity before any zero pivot
  int piv[WARP_LU_MAX_N]; // pivot row (from 0) of each completed step
  double gap[WARP_LU_MAX_N]; // (max - runner-up) / max of the pivot column magnitudes per step
  int nties; // steps whose pivot magnitude was attained by more than one row
  bool exact; // every intermediate value, and every pivot's reciprocal, was a double (any binary64
    // elimination, by division or by reciprocal, agrees exactly)
  double rho; // pivot growth max |U| / max |A|
  qreal x[WARP_LU_MAX_N]; // solution when info == 0
};

static bool
qreal_is_double(qreal v)
{
  return (qreal)(double)v == v;
}

// Gaussian elimination of a x = b in binary128 with partial pivoting as LAPACK dgetrf: the pivot of
// step k is the smallest row p >= k of largest |a(p, k)|. A column whose rows k..n-1 hold a NaN or
// an infinity (a value non-finite in binary64, warp_lu_nonfinite_mag) ends the elimination with
// nonfinite set and info 0; else a zero pivot ends it with info = k + 1. a is column-major n x n.
static void
lu_oracle_solve(int n, const double *a_in, const double *b_in, struct lu_oracle *o)
{
  qreal a[WARP_LU_MAX_N * WARP_LU_MAX_N], b[WARP_LU_MAX_N];
  qreal amax = 0, umax = 0;
  for (int i = 0; i < n * n; ++i) {
    a[i] = a_in[i];
    if (qabs(a[i]) > amax) {
      amax = qabs(a[i]);
    }
  }
  for (int i = 0; i < n; ++i) {
    b[i] = b_in[i];
  }
  o->info = 0;
  o->nonfinite = false;
  o->nties = 0;
  o->exact = true;
  for (int k = 0; k < n; ++k) {
    int p = k;
    qreal best = -1, second = -1;
    for (int i = k; i < n; ++i) {
      double v = (double)a[k * n + i];
      qreal mag = warp_lu_is_finite(v) ? qabs(a[k * n + i]) : warp_lu_nonfinite_mag();
      if (mag > best) {
        second = best;
        best = mag;
        p = i;
      } else if (mag > second) {
        second = mag;
      }
    }
    o->piv[k] = p;
    o->gap[k] = second < 0 ? 1.0 : (double)((best - second) / best);
    if (second == best) {
      o->nties += 1;
    }
    if (best == warp_lu_nonfinite_mag()) {
      o->nonfinite = true;
      return;
    }
    if (best == 0) {
      o->info = k + 1;
      return;
    }
    for (int j = 0; j < n; ++j) {
      qreal t = a[j * n + k];
      a[j * n + k] = a[j * n + p];
      a[j * n + p] = t;
    }
    o->exact = o->exact && qreal_is_double(1 / a[k * n + k]);
    for (int i = k + 1; i < n; ++i) {
      qreal l = a[k * n + i] / a[k * n + k];
      o->exact = o->exact && qreal_is_double(l);
      a[k * n + i] = l;
      for (int j = k + 1; j < n; ++j) {
        a[j * n + i] -= l * a[j * n + k];
        o->exact = o->exact && qreal_is_double(l * a[j * n + k]) && qreal_is_double(a[j * n + i]);
      }
    }
  }
  for (int k = 0; k < n; ++k) {
    for (int j = k; j < n; ++j) {
      if (qabs(a[j * n + k]) > umax) {
        umax = qabs(a[j * n + k]);
      }
    }
  }
  o->rho = (double)(umax / amax);
  // Solve with the permutation applied in pivot order.
  qreal y[WARP_LU_MAX_N];
  for (int i = 0; i < n; ++i) {
    y[i] = b[i];
  }
  for (int k = 0; k < n; ++k) {
    qreal t = y[k];
    y[k] = y[o->piv[k]];
    y[o->piv[k]] = t;
  }
  for (int k = 0; k < n; ++k) {
    for (int i = k + 1; i < n; ++i) {
      y[i] -= a[k * n + i] * y[k];
    }
  }
  for (int k = n - 1; k >= 0; --k) {
    y[k] /= a[k * n + k];
    for (int i = 0; i < k; ++i) {
      y[i] -= a[k * n + i] * y[k];
    }
  }
  for (int i = 0; i < n; ++i) {
    o->x[i] = y[i];
  }
}

// ||x - x_ref||_2 / ||x_ref||_2, or warp_lu_not_comparable if x has a non-finite entry.
static double
forward_error(int n, const double *x, const qreal *x_ref)
{
  qreal num = 0, den = 0;
  for (int i = 0; i < n; ++i) {
    if (!warp_lu_is_finite(x[i])) {
      return warp_lu_not_comparable;
    }
    qreal d = (qreal)x[i] - x_ref[i];
    num += d * d;
    den += x_ref[i] * x_ref[i];
  }
  return sqrt((double)(num / den));
}

// ||a x - b||_2 / (||a||_F ||x||_2 + ||b||_2), the sums, roots and ratio in __float128 (no binary64
// intermediate overflows or underflows at any matrix scale), or warp_lu_not_comparable if x has a
// non-finite entry.
static double
backward_residual(int n, const double *a, const double *x, const double *b)
{
  qreal r2 = 0, a2 = 0, x2 = 0, b2 = 0;
  for (int i = 0; i < n; ++i) {
    if (!warp_lu_is_finite(x[i])) {
      return warp_lu_not_comparable;
    }
    qreal r = -(qreal)b[i];
    for (int j = 0; j < n; ++j) {
      r += (qreal)a[j * n + i] * x[j];
      a2 += (qreal)a[j * n + i] * a[j * n + i];
    }
    r2 += r * r;
    x2 += (qreal)x[i] * x[i];
    b2 += (qreal)b[i] * b[i];
  }
  return (double)(qsqrt(r2) / (qsqrt(a2) * qsqrt(x2) + qsqrt(b2)));
}

// Output of one batched device solve.
struct warp_lu_run {
  bool status; // return value of gkyl_nmat_linsolve_lu_pa
  double *x; // num * n * nrhs solutions (or untouched right-hand sides)
  double *lu; // num * n * n factors
  int *ipiv; // num * n pivots (1-based)
  int *info; // num infos
};

// Solves the num column-major n x n systems a with nrhs right-hand sides b on the GPU through
// gkyl_nmat_linsolve_lu_pa and copies back the solutions, factors, pivots and infos.
static struct warp_lu_run
warp_lu_run_new(int n, int num, int nrhs, const double *a, const double *b)
{
  struct gkyl_nmat *As = gkyl_nmat_new(num, n, n), *xs = gkyl_nmat_new(num, n, nrhs);
  memcpy(As->data, a, sizeof(double[num * n * n]));
  memcpy(xs->data, b, sizeof(double[num * n * nrhs]));
  struct gkyl_nmat *As_d = gkyl_nmat_cu_dev_new(num, n, n),
                   *xs_d = gkyl_nmat_cu_dev_new(num, n, nrhs);
  gkyl_nmat_copy(As_d, As);
  gkyl_nmat_copy(xs_d, xs);

  gkyl_nmat_mem *mem = gkyl_nmat_linsolve_lu_cu_dev_new(num, n);
  struct warp_lu_run run;
  run.status = gkyl_nmat_linsolve_lu_pa(mem, As_d, xs_d);
  checkCuda(cudaGetLastError());
  run.x = gkyl_malloc(sizeof(double[num * n * nrhs]));
  run.lu = gkyl_malloc(sizeof(double[num * n * n]));
  run.ipiv = gkyl_malloc(sizeof(int[num * n]));
  run.info = gkyl_malloc(sizeof(int[num]));
  gkyl_nmat_copy(xs, xs_d);
  gkyl_nmat_copy(As, As_d);
  memcpy(run.x, xs->data, sizeof(double[num * n * nrhs]));
  memcpy(run.lu, As->data, sizeof(double[num * n * n]));
  gkyl_cu_memcpy(run.ipiv, mem->ipiv_cu, sizeof(int[num * n]), GKYL_CU_MEMCPY_D2H);
  gkyl_cu_memcpy(run.info, mem->infos_cu, sizeof(int[num]), GKYL_CU_MEMCPY_D2H);

  gkyl_nmat_linsolve_lu_release(mem);
  gkyl_nmat_release(As);
  gkyl_nmat_release(xs);
  gkyl_nmat_release(As_d);
  gkyl_nmat_release(xs_d);
  return run;
}

static void
warp_lu_run_release(struct warp_lu_run *run)
{
  gkyl_free(run->x);
  gkyl_free(run->lu);
  gkyl_free(run->ipiv);
  gkyl_free(run->info);
}

// Pivots (1-based) of cublasDgetrfBatched for the num column-major n x n systems a.
static int *
cublas_pivots_new(int n, int num, const double *a)
{
  struct gkyl_nmat *As = gkyl_nmat_new(num, n, n);
  memcpy(As->data, a, sizeof(double[num * n * n]));
  struct gkyl_nmat *As_d = gkyl_nmat_cu_dev_new(num, n, n);
  gkyl_nmat_copy(As_d, As);
  int *ipiv_d = gkyl_cu_malloc(sizeof(int[num * n])), *info_d = gkyl_cu_malloc(sizeof(int[num]));
  cublasHandle_t cuh;
  cublasCreate_v2(&cuh);
  cublasStatus_t stat = cublasDgetrfBatched(cuh, n, As_d->mptr, n, ipiv_d, info_d, num);
  TEST_CHECK(stat == CUBLAS_STATUS_SUCCESS);
  int *ipiv = gkyl_malloc(sizeof(int[num * n]));
  gkyl_cu_memcpy(ipiv, ipiv_d, sizeof(int[num * n]), GKYL_CU_MEMCPY_D2H);
  cublasDestroy(cuh);
  gkyl_cu_free(ipiv_d);
  gkyl_cu_free(info_d);
  gkyl_nmat_release(As);
  gkyl_nmat_release(As_d);
  return ipiv;
}

// Column-major n x n matrix Q1 diag(s) Q2 with Q1, Q2 products of n random Householder reflections
// and singular values s_i = kappa^(-i / (n - 1)), so kappa_2 = kappa (before rounding to double).
static void
conditioned_matrix(int n, double kappa, uint64_t *state, double *a)
{
  qreal m[WARP_LU_MAX_GEN_N * WARP_LU_MAX_GEN_N];
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < n; ++i) {
      m[j * n + i] = 0;
    }
    m[j * n + j] = n == 1 ? 1 : (qreal)pow(kappa, -(double)j / (n - 1));
  }
  for (int side = 0; side < 2; ++side) {
    for (int h = 0; h < n; ++h) {
      qreal v[WARP_LU_MAX_GEN_N], vv = 0;
      for (int i = 0; i < n; ++i) {
        v[i] = rng_uniform(state);
        vv += v[i] * v[i];
      }
      if (side == 0) { // m = (I - 2 v v^T / vv) m
        for (int j = 0; j < n; ++j) {
          qreal dot = 0;
          for (int i = 0; i < n; ++i) {
            dot += v[i] * m[j * n + i];
          }
          for (int i = 0; i < n; ++i) {
            m[j * n + i] -= 2 * v[i] * dot / vv;
          }
        }
      } else { // m = m (I - 2 v v^T / vv)
        for (int i = 0; i < n; ++i) {
          qreal dot = 0;
          for (int j = 0; j < n; ++j) {
            dot += m[j * n + i] * v[j];
          }
          for (int j = 0; j < n; ++j) {
            m[j * n + i] -= 2 * dot * v[j] / vv;
          }
        }
      }
    }
  }
  for (int i = 0; i < n * n; ++i) {
    a[i] = (double)m[i];
  }
}

// Steps whose pivot is compared against an independent elimination: those before the first step
// whose two largest column magnitudes are within this relative gap (where roundoff may decide).
static const double distinct_gap = 1e-8;

// Well-conditioned (kappa_2 = 10^3) and ill-conditioned (kappa_2 = 10^8) random systems of every
// size: forward error, backward residual, and pivots against the oracle and cublasDgetrfBatched.
static void
check_conditioned(int n, double kappa, int num, uint64_t seed)
{
  uint64_t state = seed;
  double *a = gkyl_malloc(sizeof(double[num * n * n])), *b = gkyl_malloc(sizeof(double[num * n]));
  for (int s = 0; s < num; ++s) {
    conditioned_matrix(n, kappa, &state, a + s * n * n);
    for (int i = 0; i < n; ++i) {
      b[s * n + i] = rng_uniform(&state);
    }
  }
  struct warp_lu_run run = warp_lu_run_new(n, num, 1, a, b);
  int *cublas_ipiv = cublas_pivots_new(n, num, a);
  TEST_CHECK(run.status);

  double worst_fwd = 0, worst_bwd = 0;
  int compared = 0, steps = 0, oracle_mismatch = 0, cublas_mismatch = 0;
  for (int s = 0; s < num; ++s) {
    struct lu_oracle o;
    lu_oracle_solve(n, a + s * n * n, b + s * n, &o);
    TEST_CHECK(o.info == 0 && run.info[s] == 0);
    double rho = fmax(1.0, o.rho);
    double fwd = forward_error(n, run.x + s * n, o.x);
    double bwd = backward_residual(n, a + s * n * n, run.x + s * n, b + s * n);
    double fwd_tol = kappa <= 1e3 ? 1e-13 : 64 * rho * n * kappa * unit_roundoff;
    double bwd_tol = 64 * (kappa <= 1e3 && o.rho <= 1 ? 1.0 : rho) * n * unit_roundoff;
    TEST_CHECK(fwd < fwd_tol);
    TEST_MSG("n=%d kappa=%g system %d: forward error %.3e >= %.3e", n, kappa, s, fwd, fwd_tol);
    TEST_CHECK(bwd <= bwd_tol);
    TEST_MSG("n=%d kappa=%g system %d: backward residual %.3e > %.3e", n, kappa, s, bwd, bwd_tol);
    worst_fwd = fmax(worst_fwd, fwd);
    worst_bwd = fmax(worst_bwd, bwd / (n * unit_roundoff));
    for (int k = 0; k < n; ++k) {
      steps += 1;
      if (o.gap[k] <= distinct_gap) {
        break;
      }
      compared += 1;
      oracle_mismatch += run.ipiv[s * n + k] != o.piv[k] + 1;
      cublas_mismatch += run.ipiv[s * n + k] != cublas_ipiv[s * n + k];
    }
  }
  TEST_CHECK(oracle_mismatch == 0);
  TEST_MSG("n=%d kappa=%g: %d pivots differ from the oracle", n, kappa, oracle_mismatch);
  TEST_CHECK(cublas_mismatch == 0);
  TEST_MSG("n=%d kappa=%g: %d pivots differ from cublasDgetrfBatched", n, kappa, cublas_mismatch);
  TEST_CHECK(compared >= 0.9 * steps);
  printf(
    "\n  n=%2d kappa=%.0e: max forward error %.3e, max backward residual %.2f N u, pivots compared "
    "%d/%d",
    n, kappa, worst_fwd, worst_bwd, compared, steps
  );

  warp_lu_run_release(&run);
  gkyl_free(cublas_ipiv);
  gkyl_free(a);
  gkyl_free(b);
}

static const int warp_lu_sizes[] = {1, 2, 3, 4, 5, 8, 12, 16, 20, 24, 27, 31, 32};

void
test_warp_lu_well_conditioned(void)
{
  for (int i = 0; i < sizeof(warp_lu_sizes) / sizeof(warp_lu_sizes[0]); ++i) {
    check_conditioned(warp_lu_sizes[i], 1e3, 256, 0x9E3779B97F4A7C15ULL + i);
  }
}

void
test_warp_lu_ill_conditioned(void)
{
  for (int i = 0; i < sizeof(warp_lu_sizes) / sizeof(warp_lu_sizes[0]); ++i) {
    if (warp_lu_sizes[i] >= 2) {
      check_conditioned(warp_lu_sizes[i], 1e8, 64, 0xD1B54A32D192ED03ULL + i);
    }
  }
}

// Block-diagonal matrix of Sylvester Hadamard blocks (orders the binary digits of n), with rows
// permuted and sign-flipped and columns permuted and scaled by 1/2, 1 or 2: every column holds
// entries of equal magnitude, and the elimination stays exact.
static void
hadamard_block_matrix(int n, uint64_t *state, double *a)
{
  int row_perm[WARP_LU_MAX_N], col_perm[WARP_LU_MAX_N], block_start[WARP_LU_MAX_N];
  for (int i = 0; i < n; ++i) {
    row_perm[i] = col_perm[i] = i;
  }
  for (int i = n - 1; i > 0; --i) {
    int j = rng_next(state) % (i + 1), t = row_perm[i];
    row_perm[i] = row_perm[j];
    row_perm[j] = t;
    j = rng_next(state) % (i + 1);
    t = col_perm[i];
    col_perm[i] = col_perm[j];
    col_perm[j] = t;
  }
  // block_start[i]: first index of the block of index i.
  for (int start = 0; start < n;) {
    int order = 1 << (31 - __builtin_clz(n - start));
    for (int i = start; i < start + order; ++i) {
      block_start[i] = start;
    }
    start += order;
  }
  double row_sign[WARP_LU_MAX_N], col_scale[WARP_LU_MAX_N];
  for (int i = 0; i < n; ++i) {
    row_sign[i] = rng_next(state) % 2 ? -1.0 : 1.0;
    col_scale[i] = ldexp(1.0, (int)(rng_next(state) % 3) - 1);
  }
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < n; ++i) {
      int r = row_perm[i], c = col_perm[j];
      double v = 0.0;
      if (block_start[r] == block_start[c]) {
        int rr = r - block_start[r], cc = c - block_start[c];
        v = __builtin_popcount(rr & cc) % 2 ? -1.0 : 1.0;
      }
      a[j * n + i] = row_sign[i] * col_scale[j] * v;
    }
  }
}

// Systems whose elimination is exact in binary64 and meets exact magnitude ties: block Hadamard
// matrices (hadamard_block_matrix) and random matrices with entries in {-2, -1, 0, 1, 2} (kept when exact, nonsingular and
// tied). On these every binary64 dgetrf agrees on the values, so the pivot rows are the tie rule's
// alone: they must equal the oracle's and host LAPACKE_dgetrf's.
void
test_warp_lu_ties(void)
{
  uint64_t state = 0xA0761D6478BD642FULL;
  const int sizes[] = {2, 3, 4, 5, 8, 16, 20, 24, 27, 32};
  for (int si = 0; si < sizeof(sizes) / sizeof(sizes[0]); ++si) {
    int n = sizes[si], num = 0, capacity = 64;
    double *a = gkyl_malloc(sizeof(double[capacity * n * n]));
    double *b = gkyl_malloc(sizeof(double[capacity * n]));
    int tied_steps = 0;
    // A first column (1, -4, 4, 2, ...) ties -4 against 4: the smaller row wins.
    if (n >= 3) {
      double *as = a + num * n * n;
      for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
          as[j * n + i] = i == j ? 8.0 : 0.0;
        }
      }
      const double col0[] = {1.0, -4.0, 4.0, 2.0};
      for (int i = 0; i < n && i < 4; ++i) {
        as[i] = col0[i];
      }
      num += 1;
    }
    for (int attempt = 0; attempt < 4000 && num < capacity; ++attempt) {
      double *as = a + num * n * n;
      if (attempt < 48) {
        hadamard_block_matrix(n, &state, as);
      } else {
        for (int i = 0; i < n * n; ++i) {
          as[i] = (double)((int)(rng_next(&state) % 5) - 2);
        }
      }
      struct lu_oracle o;
      double zero[WARP_LU_MAX_N] = {0};
      lu_oracle_solve(n, as, zero, &o);
      if (o.info == 0 && o.exact && o.nties > 0) {
        num += 1;
      }
    }
    for (int i = 0; i < num * n; ++i) {
      b[i] = rng_uniform(&state);
    }
    struct warp_lu_run run = warp_lu_run_new(n, num, 1, a, b);
    TEST_CHECK(run.status);
    int mismatch_oracle = 0, mismatch_lapack = 0;
    for (int s = 0; s < num; ++s) {
      struct lu_oracle o;
      lu_oracle_solve(n, a + s * n * n, b + s * n, &o);
      tied_steps += o.nties;
#ifdef WARP_LU_HAVE_LAPACKE
      double lapack_a[WARP_LU_MAX_N * WARP_LU_MAX_N];
      lapack_int lapack_ipiv[WARP_LU_MAX_N];
      memcpy(lapack_a, a + s * n * n, sizeof(double[n * n]));
      lapack_int lapack_info = LAPACKE_dgetrf(LAPACK_COL_MAJOR, n, n, lapack_a, n, lapack_ipiv);
      TEST_CHECK(lapack_info == 0);
#endif
      for (int k = 0; k < n; ++k) {
        mismatch_oracle += run.ipiv[s * n + k] != o.piv[k] + 1;
#ifdef WARP_LU_HAVE_LAPACKE
        mismatch_lapack += run.ipiv[s * n + k] != lapack_ipiv[k];
#endif
      }
    }
    TEST_CHECK(num >= 2);
    TEST_CHECK(tied_steps > 0);
    TEST_CHECK(mismatch_oracle == 0);
    TEST_MSG("n=%d: %d tie-broken pivots differ from the oracle", n, mismatch_oracle);
    TEST_CHECK(mismatch_lapack == 0);
    TEST_MSG("n=%d: %d tie-broken pivots differ from LAPACKE_dgetrf", n, mismatch_lapack);
    printf("\n  n=%2d: %d exact tie systems, %d tied steps", n, num, tied_steps);
    warp_lu_run_release(&run);
    gkyl_free(a);
    gkyl_free(b);
  }
}

// True if every one of the n values of x is a NaN (bit pattern).
static bool
warp_lu_all_nan(int n, const double *x)
{
  bool all = true;
  for (int i = 0; i < n; ++i) {
    all = all && warp_lu_is_nan(x[i]);
  }
  return all;
}

// True if no one of the n values of x is finite (bit pattern).
static bool
warp_lu_all_nonfinite(int n, const double *x)
{
  bool all = true;
  for (int i = 0; i < n; ++i) {
    all = all && !warp_lu_is_finite(x[i]);
  }
  return all;
}

// A batch mixing exactly singular systems (a zero column, two equal rows, a zero matrix) and
// systems with a NaN or an infinity with regular ones: the singular systems have info = k + 1 at
// the oracle's first zero pivot and keep their right-hand sides, the call reports failure; the
// non-finite systems have info 0 and NaN solutions; the regular ones are solved.
void
test_warp_lu_singular(void)
{
  uint64_t state = 0x6A09E667F3BCC909ULL;
  const int sizes[] = {1, 2, 4, 8, 16, 24, 32};
  for (int si = 0; si < sizeof(sizes) / sizeof(sizes[0]); ++si) {
    int n = sizes[si], num = 12;
    double *a = gkyl_malloc(sizeof(double[num * n * n])), *b = gkyl_malloc(sizeof(double[num * n]));
    for (int s = 0; s < num; ++s) {
      conditioned_matrix(n, 10.0, &state, a + s * n * n);
      for (int i = 0; i < n; ++i) {
        b[s * n + i] = rng_uniform(&state);
      }
    }
    int k = n / 2;
    for (int i = 0; i < n; ++i) { // system 1: column k is zero
      a[1 * n * n + k * n + i] = 0.0;
    }
    for (int j = 0; j < n; ++j) { // system 3: the last row equals the first
      a[3 * n * n + j * n + (n - 1)] = a[3 * n * n + j * n];
    }
    a[5 * n * n + k * n + (n - 1)] = NAN; // system 5: a NaN in column k
    a[7 * n * n + (n - 1) * n] = INFINITY; // system 7: an infinity in the last column
    for (int i = 0; i < n * n; ++i) { // system 9: zero matrix
      a[9 * n * n + i] = 0.0;
    }

    struct warp_lu_run run = warp_lu_run_new(n, num, 1, a, b);
    TEST_CHECK(!run.status);
    for (int s = 0; s < num; ++s) {
      struct lu_oracle o;
      lu_oracle_solve(n, a + s * n * n, b + s * n, &o);
      TEST_CHECK(run.info[s] == o.info);
      TEST_MSG("n=%d system %d: info %d, oracle %d", n, s, run.info[s], o.info);
      TEST_CHECK(o.nonfinite == (s == 5 || s == 7));
      if (o.nonfinite) {
        TEST_CHECK(warp_lu_all_nan(n, run.x + s * n));
        TEST_MSG("n=%d system %d: the solution of a non-finite system is not NaN", n, s);
      } else if (o.info == 0) {
        TEST_CHECK(forward_error(n, run.x + s * n, o.x) < 1e-13);
      } else {
        TEST_CHECK(memcmp(run.x + s * n, b + s * n, sizeof(double[n])) == 0);
        TEST_MSG("n=%d system %d: the unsolved right-hand side changed", n, s);
      }
    }
    TEST_CHECK(run.info[1] > 0 && run.info[9] == 1);
    TEST_CHECK(n == 1 || run.info[3] > 0);
    TEST_CHECK(run.info[0] == 0 && run.info[2] == 0 && run.info[5] == 0 && run.info[7] == 0);
    warp_lu_run_release(&run);
    gkyl_free(a);
    gkyl_free(b);
  }
}

// Systems with a NaN or an infinity and no zero pivot, two right-hand sides each, between regular
// ones: the call reports success and every info is 0 (as cuBLAS getrf); a system whose matrix holds
// a NaN or an infinity, or whose elimination overflows, has every value of both solution columns
// NaN; a NaN or an infinity in one right-hand side alone makes every value of that solution column
// non-finite and leaves the other column solved. Checked from bit patterns.
void
test_warp_lu_nonfinite(void)
{
  uint64_t state = 0x510E527FADE682D1ULL;
  const int sizes[] = {1, 2, 5, 16, 32}, nrhs = 2;
  enum {
    REGULAR_0,
    MAT_NAN_LAST_PIVOT, // NaN at (n-1, n-1): met only at the last step
    MAT_INF_FIRST_PIVOT, // +inf at (0, 0)
    MAT_NEG_INF_UPPER, // -inf at (0, n-1), in the first row of the last column
    MAT_OVERFLOW, // finite matrix whose elimination overflows (n >= 2)
    RHS_NAN, // NaN in right-hand side 0
    RHS_INF, // +inf in right-hand side 1
    REGULAR_1,
    NUM_SYSTEMS
  };
  for (int si = 0; si < sizeof(sizes) / sizeof(sizes[0]); ++si) {
    const int n = sizes[si], num = NUM_SYSTEMS;
    double *a = gkyl_malloc(sizeof(double[num * n * n]));
    double *b = gkyl_malloc(sizeof(double[num * n * nrhs]));
    for (int s = 0; s < num; ++s) {
      conditioned_matrix(n, 10.0, &state, a + s * n * n);
    }
    for (int i = 0; i < num * n * nrhs; ++i) {
      b[i] = rng_uniform(&state);
    }
    a[MAT_NAN_LAST_PIVOT * n * n + (n - 1) * n + (n - 1)] = NAN;
    a[MAT_INF_FIRST_PIVOT * n * n] = INFINITY;
    a[MAT_NEG_INF_UPPER * n * n + (n - 1) * n] = -INFINITY;
    if (n >= 2) {
      // Columns 0 and 1 of rows 0 and 1: (1, 1) and (DBL_MAX, -DBL_MAX); step 0 keeps row 0 (exact
      // tie), and row 1 becomes -DBL_MAX - DBL_MAX = -infinity in column 1. Identity elsewhere.
      double *as = a + MAT_OVERFLOW * n * n;
      for (int i = 0; i < n * n; ++i) {
        as[i] = 0.0;
      }
      for (int i = 2; i < n; ++i) {
        as[i * n + i] = 1.0;
      }
      as[0] = as[1] = 1.0;
      as[n] = DBL_MAX;
      as[n + 1] = -DBL_MAX;
    }
    b[(RHS_NAN * nrhs + 0) * n + (n - 1)] = NAN;
    b[(RHS_INF * nrhs + 1) * n] = INFINITY;

    struct warp_lu_run run = warp_lu_run_new(n, num, nrhs, a, b);
    TEST_CHECK(run.status);
    TEST_MSG("n=%d: a batch without a zero pivot reported failure", n);
    for (int s = 0; s < num; ++s) {
      const bool mat_nonfinite = s == MAT_NAN_LAST_PIVOT || s == MAT_INF_FIRST_PIVOT ||
                                 s == MAT_NEG_INF_UPPER || (s == MAT_OVERFLOW && n >= 2);
      TEST_CHECK(run.info[s] == 0);
      TEST_MSG("n=%d system %d: info %d", n, s, run.info[s]);
      for (int r = 0; r < nrhs; ++r) {
        const double *x = run.x + (s * nrhs + r) * n;
        struct lu_oracle o;
        lu_oracle_solve(n, a + s * n * n, b + (s * nrhs + r) * n, &o);
        TEST_CHECK(o.info == 0 && o.nonfinite == mat_nonfinite);
        const bool rhs_nonfinite = (s == RHS_NAN && r == 0) || (s == RHS_INF && r == 1);
        if (mat_nonfinite) {
          TEST_CHECK(warp_lu_all_nan(n, x));
          TEST_MSG("n=%d system %d column %d: not every value is NaN", n, s, r);
        } else if (rhs_nonfinite) {
          TEST_CHECK(warp_lu_all_nonfinite(n, x));
          TEST_MSG("n=%d system %d column %d: a finite value hides the right side's NaN", n, s, r);
        } else {
          TEST_CHECK(forward_error(n, x, o.x) < 1e-13);
          TEST_MSG("n=%d system %d column %d: forward error", n, s, r);
        }
      }
    }
    warp_lu_run_release(&run);
    gkyl_free(a);
    gkyl_free(b);
  }
}

// A batch of 4097 systems (from 4096 systems the solve runs 4-warp CTAs, so the last CTA holds one
// system): every system solved, against the binary128 oracle for n = 6 and by its backward residual
// for n = 32. Diagonally dominant random matrices, distinct per system.
void
test_warp_lu_ragged_batch(void)
{
  uint64_t state = 0x1F83D9ABFB41BD6BULL;
  const int sizes[] = {6, 32}, num = 4097;
  for (int si = 0; si < sizeof(sizes) / sizeof(sizes[0]); ++si) {
    const int n = sizes[si];
    double *a = gkyl_malloc(sizeof(double[num * n * n])), *b = gkyl_malloc(sizeof(double[num * n]));
    for (int s = 0; s < num; ++s) {
      for (int i = 0; i < n * n; ++i) {
        a[s * n * n + i] = rng_uniform(&state);
      }
      for (int i = 0; i < n; ++i) {
        a[s * n * n + i * n + i] += 2.0 * n;
        b[s * n + i] = rng_uniform(&state);
      }
    }
    struct warp_lu_run run = warp_lu_run_new(n, num, 1, a, b);
    TEST_CHECK(run.status);
    int bad = 0, first_bad = -1;
    for (int s = 0; s < num; ++s) {
      bool ok = run.info[s] == 0;
      if (n <= 8) {
        struct lu_oracle o;
        lu_oracle_solve(n, a + s * n * n, b + s * n, &o);
        ok = ok && forward_error(n, run.x + s * n, o.x) < 1e-13;
      } else {
        ok = ok && backward_residual(n, a + s * n * n, run.x + s * n, b + s * n) <=
                     64 * n * unit_roundoff;
      }
      if (!ok && first_bad < 0) {
        first_bad = s;
      }
      bad += !ok;
    }
    TEST_CHECK(bad == 0);
    TEST_MSG("n=%d, %d systems: %d not solved, the first is system %d", n, num, bad, first_bad);
    warp_lu_run_release(&run);
    gkyl_free(a);
    gkyl_free(b);
  }
}

// Several right-hand sides per system are solved column by column.
void
test_warp_lu_multi_rhs(void)
{
  uint64_t state = 0xBB67AE8584CAA73BULL;
  int n = 20, num = 40, nrhs = 3;
  double *a = gkyl_malloc(sizeof(double[num * n * n]));
  double *b = gkyl_malloc(sizeof(double[num * n * nrhs]));
  for (int s = 0; s < num; ++s) {
    conditioned_matrix(n, 100.0, &state, a + s * n * n);
  }
  for (int i = 0; i < num * n * nrhs; ++i) {
    b[i] = rng_uniform(&state);
  }
  struct warp_lu_run run = warp_lu_run_new(n, num, nrhs, a, b);
  TEST_CHECK(run.status);
  for (int s = 0; s < num; ++s) {
    for (int r = 0; r < nrhs; ++r) {
      struct lu_oracle o;
      lu_oracle_solve(n, a + s * n * n, b + (s * nrhs + r) * n, &o);
      TEST_CHECK(forward_error(n, run.x + (s * nrhs + r) * n, o.x) < 1e-13);
    }
  }
  warp_lu_run_release(&run);
  gkyl_free(a);
  gkyl_free(b);
}

// The comparators reject non-finite results and errors above their bounds, and the oracle
// treats a non-finite pivot as singular.
void
test_warp_lu_comparators(void)
{
  double a[] = {2.0, 0.0, 0.0, 4.0}, b[] = {1.0, 2.0}, x[] = {0.5, 0.5};
  qreal x_ref[] = {0.5, 0.5};
  TEST_CHECK(forward_error(2, x, x_ref) == 0.0);
  TEST_CHECK(backward_residual(2, a, x, b) == 0.0);
  x[1] = 0.5 * (1 + 4e-13);
  TEST_CHECK(!(forward_error(2, x, x_ref) < 1e-13));
  TEST_CHECK(!(backward_residual(2, a, x, b) <= 64 * 2 * unit_roundoff));
  x[1] = NAN;
  TEST_CHECK(forward_error(2, x, x_ref) == warp_lu_not_comparable);
  TEST_CHECK(backward_residual(2, a, x, b) == warp_lu_not_comparable);
  x[1] = INFINITY;
  TEST_CHECK(forward_error(2, x, x_ref) == warp_lu_not_comparable);
  TEST_CHECK(backward_residual(2, a, x, b) == warp_lu_not_comparable);
  x[1] = -INFINITY;
  TEST_CHECK(forward_error(2, x, x_ref) == warp_lu_not_comparable);

  // The backward residual is scale invariant: the same system scaled by 2^600 (squares beyond
  // binary64) and by 2^-600 (squares below its subnormals) has the same residual as unscaled.
  x[1] = 0.5 * (1 + 4e-13);
  const double unscaled = backward_residual(2, a, x, b);
  const double scales[] = {0x1p600, 0x1p-600};
  for (int k = 0; k < 2; ++k) {
    double as[4], bs[2];
    for (int i = 0; i < 4; ++i) {
      as[i] = a[i] * scales[k];
    }
    for (int i = 0; i < 2; ++i) {
      bs[i] = b[i] * scales[k];
    }
    const double scaled = backward_residual(2, as, x, bs);
    TEST_CHECK(warp_lu_is_finite(scaled) && fabs(scaled - unscaled) <= 1e-15 * unscaled);
    TEST_MSG("scale %g: residual %.17g, unscaled %.17g", scales[k], scaled, unscaled);
  }
  TEST_CHECK(fabs(qsqrt(2) * qsqrt(2) - 2) < 1e-32);

  // The oracle stops at a NaN or infinite pivot (nonfinite, info 0) and at a zero pivot (info 1),
  // whatever fast math assumes; the NaN classifier tells NaNs from infinities.
  const double nonfinite[] = {NAN, INFINITY, -INFINITY};
  for (int k = 0; k < 3; ++k) {
    double a1[] = {nonfinite[k]}, b1[] = {1.0};
    struct lu_oracle o;
    lu_oracle_solve(1, a1, b1, &o);
    TEST_CHECK(o.nonfinite && o.info == 0);
    TEST_MSG("nonfinite pivot %d: oracle info %d, nonfinite %d", k, o.info, (int)o.nonfinite);
    TEST_CHECK(!warp_lu_is_finite(nonfinite[k]));
    TEST_CHECK(warp_lu_is_nan(nonfinite[k]) == (k == 0));
  }
  double a0[] = {0.0}, b0[] = {1.0};
  struct lu_oracle o0;
  lu_oracle_solve(1, a0, b0, &o0);
  TEST_CHECK(!o0.nonfinite && o0.info == 1);
  TEST_CHECK(!warp_lu_is_nan(1.0) && !warp_lu_is_nan(DBL_MAX));
}

// The device LU memory holds a cuBLAS handle only for systems the single-warp path cannot solve
// (nr > 32), which still solve correctly through cuBLAS.
void
test_warp_lu_no_cublas_handle(void)
{
  for (int n = 1; n <= 33; ++n) {
    gkyl_nmat_mem *mem = gkyl_nmat_linsolve_lu_cu_dev_new(5, n);
    TEST_CHECK((mem->cuh == 0) == (n <= 32));
    TEST_MSG("nr=%d: cuBLAS handle %p", n, (void *)mem->cuh);
    gkyl_nmat_linsolve_lu_release(mem);
  }
  uint64_t state = 0x3C6EF372FE94F82BULL;
  int n = 33, num = 4;
  double *a = gkyl_malloc(sizeof(double[num * n * n])), *b = gkyl_malloc(sizeof(double[num * n]));
  for (int s = 0; s < num; ++s) {
    conditioned_matrix(n, 100.0, &state, a + s * n * n);
    for (int i = 0; i < n; ++i) {
      b[s * n + i] = rng_uniform(&state);
    }
  }
  struct warp_lu_run run = warp_lu_run_new(n, num, 1, a, b);
  TEST_CHECK(run.status);
  for (int s = 0; s < num; ++s) {
    // The oracle holds up to 32 rows; check the residual instead.
    TEST_CHECK(
      backward_residual(n, a + s * n * n, run.x + s * n, b + s * n) <= 64 * n * unit_roundoff
    );
  }
  warp_lu_run_release(&run);
  gkyl_free(a);
  gkyl_free(b);
}

#endif

TEST_LIST = {
#ifdef WARP_LU_HAVE_CASES
  {"warp_lu_comparators", test_warp_lu_comparators},
  {"warp_lu_well_conditioned", test_warp_lu_well_conditioned},
  {"warp_lu_ill_conditioned", test_warp_lu_ill_conditioned},
  {"warp_lu_ties", test_warp_lu_ties},
  {"warp_lu_singular", test_warp_lu_singular},
  {"warp_lu_nonfinite", test_warp_lu_nonfinite},
  {"warp_lu_ragged_batch", test_warp_lu_ragged_batch},
  {"warp_lu_multi_rhs", test_warp_lu_multi_rhs},
  {"warp_lu_no_cublas_handle", test_warp_lu_no_cublas_handle},
#endif
  {NULL, NULL}
};
