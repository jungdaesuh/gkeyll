// Test construction of the gyrokinetic LBO primitive-moment type object.
// Verifies that the returned gkyl_prim_lbo_type has the expected dimension,
// basis-count and udim fields for a variety of (cdim, vdim, poly_order)
// configurations, and that acquire/release reference counting works.
// On the GPU, the self- and cross-primitive-moment updaters of every basis
// match the host updaters. The cross-primitive moments of a species pair
// conserve the pair's momentum and energy in every cell, with every cross
// kernel, including the cells where the kernels take their cell-average branch.
#include <acutest.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_bin_ops.h>
#include <gkyl_prim_lbo_calc.h>
#include <gkyl_prim_lbo_calc_priv.h>
#include <gkyl_prim_lbo_cross_calc.h>
#include <gkyl_prim_lbo_cross_calc_priv.h>
#include <gkyl_prim_lbo_gyrokinetic.h>
#include <gkyl_prim_lbo_type.h>
#include <gkyl_proj_on_basis.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#ifdef GKYL_HAVE_CUDA
#include <gkyl_gpu_arch_priv.h>
#include <gkyl_prim_lbo_gyrokinetic_priv.h>
#endif

static void
check_prim(int cdim, int vdim, int poly_order)
{
  int pdim = cdim + vdim;

  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, poly_order);
  // Gyrokinetic phase space uses the gkhybrid basis at p=1, serendip otherwise.
  if (poly_order == 1) {
    gkyl_cart_modal_gkhybrid(&pbasis, cdim, vdim);
  } else {
    gkyl_cart_modal_serendip(&pbasis, pdim, poly_order);
  }

  struct gkyl_prim_lbo_type *prim = gkyl_prim_lbo_gyrokinetic_new(&cbasis, &pbasis, false);

  TEST_CHECK(prim != NULL);
  TEST_CHECK(prim->cdim == cdim);
  TEST_CHECK(prim->pdim == pdim);
  TEST_CHECK(prim->poly_order == poly_order);
  TEST_CHECK(prim->num_config == cbasis.num_basis);
  TEST_CHECK(prim->num_phase == pbasis.num_basis);
  // Gyrokinetic flow has a single (parallel) velocity component.
  TEST_CHECK(prim->udim == 1);
  // Kernels must be wired up.
  TEST_CHECK(prim->self_prim != NULL);
  TEST_CHECK(prim->cross_prim != NULL);

  gkyl_prim_lbo_type_release(prim);
}

void
test_prim_ctor_1x1v_p1()
{
  check_prim(1, 1, 1);
}
void
test_prim_ctor_1x2v_p1()
{
  check_prim(1, 2, 1);
}
void
test_prim_ctor_2x2v_p1()
{
  check_prim(2, 2, 1);
}
void
test_prim_ctor_3x2v_p1()
{
  check_prim(3, 2, 1);
}
void
test_prim_ctor_1x1v_p2()
{
  check_prim(1, 1, 2);
}
void
test_prim_ctor_2x2v_p2()
{
  check_prim(2, 2, 2);
}

void
test_prim_ctor_acquire()
{
  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, 1, 1);
  gkyl_cart_modal_gkhybrid(&pbasis, 1, 2);

  struct gkyl_prim_lbo_type *prim = gkyl_prim_lbo_gyrokinetic_new(&cbasis, &pbasis, false);

  // Acquire a second reference; the underlying object must survive the first
  // release, and report identical fields.
  struct gkyl_prim_lbo_type *prim2 = gkyl_prim_lbo_type_acquire(prim);
  TEST_CHECK(prim2 == prim);

  gkyl_prim_lbo_type_release(prim);

  TEST_CHECK(prim2->cdim == 1);
  TEST_CHECK(prim2->pdim == 3);
  TEST_CHECK(prim2->udim == 1);

  gkyl_prim_lbo_type_release(prim2);
}

static struct gkyl_array *
mkarr(long nc, long size)
{
  return gkyl_array_new(GKYL_DOUBLE, nc, size);
}

// Projection of eval (ncomp components) on the basis over rng, exact for polynomials of degree up to 2p+1.
static struct gkyl_array *
prim_rows_project(
  const struct gkyl_rect_grid *grid, const struct gkyl_basis *basis, const struct gkyl_range *rng,
  int ncomp, evalf_t eval, void *ctx
)
{
  struct gkyl_array *arr = mkarr(ncomp * basis->num_basis, rng->volume);
  gkyl_proj_on_basis *proj =
    gkyl_proj_on_basis_new(grid, basis, basis->poly_order + 1, ncomp, eval, ctx);
  gkyl_proj_on_basis_advance(proj, 0.0, rng, arr);
  gkyl_proj_on_basis_release(proj);
  return arr;
}

// Value of the outputs before the updaters run: their ghost cells must keep it.
static const double prim_rows_sentinel = -7.5;

// Value of prim_rows_rel_l2 for results that cannot be compared (a nonfinite value or difference,
// or a zero reference with a nonzero difference): finite, and above every tolerance. The default
// build compiles this file with fast math (-ffinite-math-only), under which the compiler may fold
// isfinite() to true and a comparison with INFINITY to false, so neither can carry this result.
static const double prim_rows_not_comparable = DBL_MAX;

// True if x is finite, read from the exponent field of its bit pattern (all ones for infinities and
// NaNs), which fast math cannot fold away.
static bool
prim_rows_is_finite(double x)
{
  uint64_t bits;
  memcpy(&bits, &x, sizeof(bits));
  return ((bits >> 52) & 0x7ff) != 0x7ff;
}

#ifdef GKYL_HAVE_CUDA
static struct gkyl_array *
mkarr_cu(long nc, long size)
{
  return gkyl_array_cu_dev_new(GKYL_DOUBLE, nc, size);
}

// Primitive-moment systems of every gyrokinetic serendipity basis from smooth synthetic moments: the
// GPU updaters against the host updaters (LAPACK), on a proper sub-range so that ghost cells must
// keep their value. N = 2 * num_config <= 32 uses the single-warp LU in one launch; 3x2v p2 (N = 40)
// keeps the generic set kernel and batched cuBLAS LU.

// Synthetic configuration-space fields of a species: density, flow, thermal speed squared, collision
// frequency and boundary corrections, varying along every configuration direction with a phase.
struct prim_rows_species {
  int cdim, udim;
  double n0, u0[3], vt20, nu0, phase;
};

static double
prim_rows_wave(const struct prim_rows_species *sp, const double *xn, int k)
{
  double w = 0.0;
  for (int d = 0; d < sp->cdim; ++d) {
    w += cos(2.0 * M_PI * (d + 1) * xn[d] + sp->phase + 0.7 * k);
  }
  return w / sp->cdim;
}

// Moments M0, M1 (udim components), M2 of the species.
static void
prim_rows_moms(double t, const double *xn, double *fout, void *ctx)
{
  const struct prim_rows_species *sp = ctx;
  double n = sp->n0 * (1.0 + 0.2 * prim_rows_wave(sp, xn, 0));
  double vt2 = sp->vt20 * (1.0 + 0.1 * prim_rows_wave(sp, xn, 1));
  double u2 = 0.0;
  fout[0] = n;
  for (int d = 0; d < sp->udim; ++d) {
    double u = sp->u0[d] * (1.0 + 0.3 * prim_rows_wave(sp, xn, 2 + d));
    fout[1 + d] = n * u;
    u2 += u * u;
  }
  fout[1 + sp->udim] = n * (u2 + sp->udim * vt2);
}

// Flow (udim components) and thermal speed squared of the species.
static void
prim_rows_prim(double t, const double *xn, double *fout, void *ctx)
{
  const struct prim_rows_species *sp = ctx;
  for (int d = 0; d < sp->udim; ++d) {
    fout[d] = sp->u0[d] * (1.0 + 0.3 * prim_rows_wave(sp, xn, 2 + d));
  }
  fout[sp->udim] = sp->vt20 * (1.0 + 0.1 * prim_rows_wave(sp, xn, 1));
}

// Momentum (udim components) and energy boundary corrections of the species.
static void
prim_rows_bcorr(double t, const double *xn, double *fout, void *ctx)
{
  const struct prim_rows_species *sp = ctx;
  for (int d = 0; d <= sp->udim; ++d) {
    fout[d] = 0.01 * sp->n0 * prim_rows_wave(sp, xn, 5 + d);
  }
}

// Collision frequency (or Greene factor) of the species.
static void
prim_rows_nu(double t, const double *xn, double *fout, void *ctx)
{
  const struct prim_rows_species *sp = ctx;
  fout[0] = sp->nu0 * (1.0 + 0.25 * prim_rows_wave(sp, xn, 9));
}

static struct gkyl_array *
prim_rows_to_dev(const struct gkyl_array *host)
{
  return gkyl_array_copy(mkarr_cu(host->ncomp, host->size), host);
}

static struct gkyl_array *
prim_rows_to_host(const struct gkyl_array *dev)
{
  return gkyl_array_copy(mkarr(dev->ncomp, dev->size), dev);
}

// ||gpu - host||_2 / ||host||_2 over the interior cells (norms accumulated with dynamic scaling), or
// prim_rows_not_comparable if a value or difference is not finite. Clears *ghosts_kept unless every
// ghost value of both arrays still holds the sentinel.
static double
prim_rows_rel_l2(
  const struct gkyl_range *local, const struct gkyl_range *local_ext, const struct gkyl_array *host,
  const struct gkyl_array *gpu, bool *ghosts_kept
)
{
  double scale_d = 0.0, sum_d = 1.0, scale_h = 0.0, sum_h = 1.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, local_ext);
  while (gkyl_range_iter_next(&iter)) {
    long lidx = gkyl_range_idx(local_ext, iter.idx);
    const double *h = gkyl_array_cfetch(host, lidx), *g = gkyl_array_cfetch(gpu, lidx);
    bool interior = gkyl_range_contains_idx(local, iter.idx);
    for (int k = 0; k < host->ncomp; ++k) {
      if (!interior) {
        if (h[k] != prim_rows_sentinel || g[k] != prim_rows_sentinel) {
          *ghosts_kept = false;
        }
        continue;
      }
      double diff = g[k] - h[k];
      if (!prim_rows_is_finite(h[k]) || !prim_rows_is_finite(g[k]) || !prim_rows_is_finite(diff)) {
        return prim_rows_not_comparable;
      }
      double vals[2] = {fabs(diff), fabs(h[k])};
      double *scale[2] = {&scale_d, &scale_h}, *sum[2] = {&sum_d, &sum_h};
      for (int j = 0; j < 2; ++j) {
        if (vals[j] > *scale[j]) {
          *sum[j] = 1.0 + *sum[j] * (*scale[j] / vals[j]) * (*scale[j] / vals[j]);
          *scale[j] = vals[j];
        } else if (vals[j] > 0.0) {
          *sum[j] += (vals[j] / *scale[j]) * (vals[j] / *scale[j]);
        }
      }
    }
  }
  double norm_d = scale_d * sqrt(sum_d), norm_h = scale_h * sqrt(sum_h);
  return norm_h > 0.0 ? norm_d / norm_h : (norm_d == 0.0 ? 0.0 : prim_rows_not_comparable);
}

// Self-test of prim_rows_rel_l2: equal arrays give 0, a 1e-3 relative error gives 1e-3, and a NaN
// or an infinity on either side gives prim_rows_not_comparable, whatever fast math assumes.
void
test_prim_rows_rel_l2_self()
{
  int lower[] = {0}, upper[] = {3}, sub_lower[] = {1}, sub_upper[] = {2};
  struct gkyl_range ext, inner;
  gkyl_range_init(&ext, 1, lower, upper);
  gkyl_sub_range_init(&inner, &ext, sub_lower, sub_upper);
  struct gkyl_array *h = mkarr(2, ext.volume), *g = mkarr(2, ext.volume);
  gkyl_array_clear(h, prim_rows_sentinel);
  gkyl_array_clear(g, prim_rows_sentinel);
  for (long i = 1; i <= 2; ++i) {
    double *hd = gkyl_array_fetch(h, i), *gd = gkyl_array_fetch(g, i);
    hd[0] = gd[0] = 1.5 * i;
    hd[1] = gd[1] = -0.25 * i;
  }
  bool kept = true;
  TEST_CHECK(prim_rows_rel_l2(&inner, &ext, h, g, &kept) == 0.0 && kept);
  double *g1 = gkyl_array_fetch(g, 1);
  const double h1 = g1[0];
  g1[0] = h1 * (1.0 + 1e-3);
  double rel = prim_rows_rel_l2(&inner, &ext, h, g, &kept);
  // ||g - h|| / ||h|| = 1.5e-3 / sqrt(1.5^2 + 0.25^2 + 3^2 + 0.5^2) = 4.4112e-4.
  TEST_CHECK(rel > 4.40e-4 && rel < 4.42e-4);
  TEST_MSG("rel L2 of a 1e-3 error in one of 4 values: %.3e", rel);
  const double nonfinite[] = {NAN, INFINITY, -INFINITY};
  for (int k = 0; k < 3; ++k) {
    g1[0] = nonfinite[k];
    TEST_CHECK(prim_rows_rel_l2(&inner, &ext, h, g, &kept) == prim_rows_not_comparable);
    g1[0] = h1;
    double *h1d = gkyl_array_fetch(h, 1);
    h1d[0] = nonfinite[k];
    TEST_CHECK(prim_rows_rel_l2(&inner, &ext, h, g, &kept) == prim_rows_not_comparable);
    h1d[0] = h1;
  }
  gkyl_array_release(h);
  gkyl_array_release(g);
}

// One row: a configuration-space dimension, velocity dimension, polynomial order, grid, and whether
// its type keeps the generic advance (N > 32).
struct prim_rows_case {
  int cdim, vdim, poly_order, cells[3];
  bool generic;
};

// Where the GPU updaters assemble and solve a row's systems.
enum prim_rows_path {
  PRIM_ROWS_TILES, // single-warp advance, systems in shared-memory tiles
  PRIM_ROWS_STAGED, // single-warp advance, systems staged in global memory (As, xs)
  PRIM_ROWS_GENERIC // generic advance: set kernel, batched LU (gkyl_nmat_linsolve_lu_pa), copy
};

// The GPU self- and cross-primitive-moment updaters of row rc against the host updaters, with every
// dynamic shared-memory admission limited to optin_bytes per CTA (gpu_arch_admit_test_optin_bytes;
// 0 for the device's own limit); path is where the updaters must have assembled the systems. When
// self_out and cross_out are not null they receive host copies of the GPU results (released by the
// caller).
static void
prim_rows_check(
  const struct prim_rows_case *rc, size_t optin_bytes, enum prim_rows_path path,
  struct gkyl_array **self_out, struct gkyl_array **cross_out
)
{
  int cdim = rc->cdim, vdim = rc->vdim, pdim = cdim + vdim, udim = 1;
  double lower[6], upper[6];
  int pcells[6], ghost[3] = {1, 1, 1};
  for (int d = 0; d < pdim; ++d) {
    lower[d] = d < cdim ? 0.0 : -3.0;
    upper[d] = d < cdim ? 1.0 : 3.0;
    pcells[d] = d < cdim ? rc->cells[d] : 2;
  }
  struct gkyl_rect_grid conf_grid, grid;
  gkyl_rect_grid_init(&conf_grid, cdim, lower, upper, rc->cells);
  gkyl_rect_grid_init(&grid, pdim, lower, upper, pcells);
  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, rc->poly_order);
  if (rc->poly_order == 1) {
    gkyl_cart_modal_gkhybrid(&pbasis, cdim, vdim);
  } else {
    gkyl_cart_modal_serendip(&pbasis, pdim, rc->poly_order);
  }
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&conf_grid, ghost, &local_ext, &local);
  int nc = cbasis.num_basis, N = nc * (udim + 1);

  struct prim_rows_species sp[2] = {
    {cdim, udim, 1.0, {0.4, -0.3, 0.2}, 0.9, 1.0, 0.0},
    {cdim, udim, 0.7, {-0.2, 0.5, 0.1}, 0.6, 0.8, 1.3}
  };
  struct gkyl_array *moms[2], *bcorr[2], *nu[2], *prim[2];
  for (int s = 0; s < 2; ++s) {
    moms[s] = prim_rows_project(&conf_grid, &cbasis, &local_ext, udim + 2, prim_rows_moms, &sp[s]);
    bcorr[s] =
      prim_rows_project(&conf_grid, &cbasis, &local_ext, udim + 1, prim_rows_bcorr, &sp[s]);
    nu[s] = prim_rows_project(&conf_grid, &cbasis, &local_ext, 1, prim_rows_nu, &sp[s]);
    prim[s] = prim_rows_project(&conf_grid, &cbasis, &local_ext, udim + 1, prim_rows_prim, &sp[s]);
  }
  struct gkyl_array *greene =
    prim_rows_project(&conf_grid, &cbasis, &local_ext, 1, prim_rows_nu, &sp[1]);

  // Host reference.
  gkyl_prim_lbo_calc *pcalc_h =
    gkyl_prim_lbo_gyrokinetic_calc_new(&grid, &cbasis, &pbasis, &local, false);
  gkyl_prim_lbo_cross_calc *ccalc_h =
    gkyl_prim_lbo_gyrokinetic_cross_calc_new(&grid, &cbasis, &pbasis, &local, false);
  struct gkyl_array *self_h = mkarr(N, local_ext.volume), *cross_h = mkarr(N, local_ext.volume);
  gkyl_array_clear(self_h, prim_rows_sentinel);
  gkyl_array_clear(cross_h, prim_rows_sentinel);
  gkyl_prim_lbo_calc_advance(pcalc_h, &local, moms[0], bcorr[0], nu[0], self_h);
  gkyl_prim_lbo_cross_calc_advance(
    ccalc_h, &local, greene, 1.0, moms[0], prim[0], 2.5, moms[1], prim[1], bcorr[0], nu[0], cross_h
  );

  // GPU.
  gpu_arch_admit_test_optin_bytes = optin_bytes;
  gkyl_prim_lbo_calc *pcalc =
    gkyl_prim_lbo_gyrokinetic_calc_new(&grid, &cbasis, &pbasis, &local, true);
  gkyl_prim_lbo_cross_calc *ccalc =
    gkyl_prim_lbo_gyrokinetic_cross_calc_new(&grid, &cbasis, &pbasis, &local, true);
  struct gkyl_array *moms_d[2], *prim_d[2], *bcorr_d = prim_rows_to_dev(bcorr[0]);
  struct gkyl_array *nu_d = prim_rows_to_dev(nu[0]), *greene_d = prim_rows_to_dev(greene);
  for (int s = 0; s < 2; ++s) {
    moms_d[s] = prim_rows_to_dev(moms[s]);
    prim_d[s] = prim_rows_to_dev(prim[s]);
  }
  struct gkyl_array *self_d = mkarr_cu(N, local_ext.volume),
                    *cross_d = mkarr_cu(N, local_ext.volume);
  gkyl_array_clear(self_d, prim_rows_sentinel);
  gkyl_array_clear(cross_d, prim_rows_sentinel);
  gkyl_prim_lbo_calc_advance(pcalc, &local, moms_d[0], bcorr_d, nu_d, self_d);
  gkyl_prim_lbo_cross_calc_advance(
    ccalc, &local, greene_d, 1.0, moms_d[0], prim_d[0], 2.5, moms_d[1], prim_d[1], bcorr_d, nu_d,
    cross_d
  );
  checkCuda(cudaGetLastError());
  struct gkyl_array *self_g = prim_rows_to_host(self_d), *cross_g = prim_rows_to_host(cross_d);

  bool ghosts_kept = true;
  double rel_self = prim_rows_rel_l2(&local, &local_ext, self_h, self_g, &ghosts_kept);
  double rel_cross = prim_rows_rel_l2(&local, &local_ext, cross_h, cross_g, &ghosts_kept);
  printf(
    "\n  gk %dx%dv p%d (N=%d, %ld cells): self rel L2 %.3e, cross rel L2 %.3e", cdim, vdim,
    rc->poly_order, N, local.volume, rel_self, rel_cross
  );
  TEST_CHECK(rel_self < 1e-13);
  TEST_MSG("%dx%dv p%d: self-primitive moments rel L2 %.3e", cdim, vdim, rc->poly_order, rel_self);
  TEST_CHECK(rel_cross < 1e-13);
  TEST_MSG("%dx%dv p%d: cross-primitive moments rel L2 %.3e", cdim, vdim, rc->poly_order, rel_cross);
  TEST_CHECK(ghosts_kept);

  // Resource contract: only the generic advance (types with N > 32, or a device that admits no
  // single-warp launch) allocates batched-LU memory; only global staging and the generic advance
  // allocate As and xs, staging for at least the range's cells.
  // Wave 6 replaces 3x2v p=2 self with the 5-part zero-stack direct batched-LU fast path while
  // keeping As/mem allocation and cross on the generic fallback.
  const bool self_3x2v_p2_fast = (cdim == 3 && vdim == 2 && rc->poly_order == 2);
  if (self_3x2v_p2_fast) {
    TEST_CHECK(pcalc->advance_cu == gkyl_prim_lbo_gyrokinetic_self_3x2v_p2_advance_cu);
  } else {
    TEST_CHECK((pcalc->advance_cu == prim_lbo_calc_advance_generic_cu) == rc->generic);
  }
  TEST_CHECK((ccalc->advance_cu == prim_lbo_cross_calc_advance_generic_cu) == rc->generic);
  TEST_CHECK((pcalc->mem != 0) == (path == PRIM_ROWS_GENERIC));
  TEST_CHECK((ccalc->mem != 0) == (path == PRIM_ROWS_GENERIC));
  TEST_CHECK((pcalc->As != 0) == (path != PRIM_ROWS_TILES));
  TEST_CHECK((ccalc->As != 0) == (path != PRIM_ROWS_TILES));
  TEST_MSG(
    "%dx%dv p%d, admission limit %zu B: expected path %d, self As %p mem %p, cross As %p mem %p",
    cdim, vdim, rc->poly_order, optin_bytes, (int)path, (void *)pcalc->As, (void *)pcalc->mem,
    (void *)ccalc->As, (void *)ccalc->mem
  );
  if (path == PRIM_ROWS_STAGED) {
    TEST_CHECK(pcalc->As->num >= local.volume && ccalc->As->num >= local.volume);
  }

  // The cross updater the gyrokinetic app builds (from vdim, for a kinetic species and for a fluid
  // one, num_phase 0) takes the same advance and gives the same solutions, bit for bit.
  const int num_phase[2] = {pbasis.num_basis, 0};
  for (int f = 0; f < 2; ++f) {
    gkyl_prim_lbo_cross_calc *vcalc =
      gkyl_prim_lbo_gyrokinetic_cross_calc_new_with_vdim(&grid, &cbasis, vdim, num_phase[f], true);
    TEST_CHECK(vcalc->advance_cu == ccalc->advance_cu);
    struct gkyl_array *vcross_d = mkarr_cu(N, local_ext.volume);
    gkyl_array_clear(vcross_d, prim_rows_sentinel);
    gkyl_prim_lbo_cross_calc_advance(
      vcalc, &local, greene_d, 1.0, moms_d[0], prim_d[0], 2.5, moms_d[1], prim_d[1], bcorr_d, nu_d,
      vcross_d
    );
    checkCuda(cudaGetLastError());
    struct gkyl_array *vcross_g = prim_rows_to_host(vcross_d);
    TEST_CHECK(memcmp(vcross_g->data, cross_g->data, sizeof(double) * N * local_ext.volume) == 0);
    TEST_MSG(
      "%dx%dv p%d: vdim updater (num_phase %d) differs from the phase-basis one", cdim, vdim,
      rc->poly_order, num_phase[f]
    );
    gkyl_prim_lbo_cross_calc_release(vcalc);
    gkyl_array_release(vcross_d);
    gkyl_array_release(vcross_g);
  }
  gpu_arch_admit_test_optin_bytes = 0;
  if (self_out) {
    *self_out = gkyl_array_acquire(self_g);
    *cross_out = gkyl_array_acquire(cross_g);
  }

  gkyl_prim_lbo_calc_release(pcalc_h);
  gkyl_prim_lbo_cross_calc_release(ccalc_h);
  gkyl_prim_lbo_calc_release(pcalc);
  gkyl_prim_lbo_cross_calc_release(ccalc);
  struct gkyl_array *arrs[] = {self_h,    cross_h,   self_d,    cross_d,  self_g,  cross_g,
                               bcorr_d,   nu_d,      greene_d,  greene,   moms[0], moms[1],
                               bcorr[0],  bcorr[1],  nu[0],     nu[1],    prim[0], prim[1],
                               moms_d[0], moms_d[1], prim_d[0], prim_d[1]};
  for (int i = 0; i < sizeof(arrs) / sizeof(arrs[0]); ++i) {
    gkyl_array_release(arrs[i]);
  }
}

void
test_prim_gyrokinetic_warp_lu_rows_dev()
{
  const struct prim_rows_case rows[] = {
    {1, 1, 1, {9}, false},
    {1, 1, 2, {9}, false},
    {1, 2, 1, {7}, false},
    {1, 2, 2, {7}, false},
    {2, 2, 1, {5, 3}, false},
    {2, 2, 2, {5, 3}, false},
    {3, 2, 1, {3, 2, 5}, false},
    {3, 2, 2, {2, 2, 3}, true},
    // At least 4096 cells: 8-warp CTAs of 32 cells (4335 = 135 * 32 + 15: a partial last group).
    {3, 2, 1, {16, 16, 16}, false},
    {3, 2, 1, {17, 17, 15}, false}
  };
  for (int i = 0; i < sizeof(rows) / sizeof(rows[0]); ++i) {
    prim_rows_check(&rows[i], 0, rows[i].generic ? PRIM_ROWS_GENERIC : PRIM_ROWS_TILES, 0, 0);
  }
}

// The launch layouts of the single-warp advances (3x2v p1, N = 16, 4335 cells: 32 tiles of 289
// doubles are 73,984 B per CTA) on a device with less shared memory per CTA, simulated with the
// admission's test seam gpu_arch_admit_test_optin_bytes: with a 64 KiB limit (sm_75's) the advances
// stage the systems in global memory, with 16 KiB they run the generic advance. Each run matches
// the host updaters, and the staged results equal the shared-tile ones bit for bit (the same
// inlined set kernel and warp LU on the same values; only where the system is assembled differs).
void
test_prim_gyrokinetic_warp_lu_layouts_dev()
{
  const struct prim_rows_case rc = {3, 2, 1, {17, 17, 15}, false};
  struct gkyl_array *self[2], *cross[2];
  prim_rows_check(&rc, 0, PRIM_ROWS_TILES, &self[0], &cross[0]);
  prim_rows_check(&rc, 64 * 1024, PRIM_ROWS_STAGED, &self[1], &cross[1]);
  const size_t bytes = sizeof(double) * self[0]->ncomp * self[0]->size;
  TEST_CHECK(memcmp(self[0]->data, self[1]->data, bytes) == 0);
  TEST_MSG("self-primitive moments: staged results differ from the shared-tile ones");
  TEST_CHECK(memcmp(cross[0]->data, cross[1]->data, bytes) == 0);
  TEST_MSG("cross-primitive moments: staged results differ from the shared-tile ones");
  prim_rows_check(&rc, 16 * 1024, PRIM_ROWS_GENERIC, 0, 0);
  for (int i = 0; i < 2; ++i) {
    gkyl_array_release(self[i]);
    gkyl_array_release(cross[i]);
  }
}

// A cell whose self-primitive-moment system is exactly singular or holds a NaN or an infinity, on
// the single-warp advance: one-warp CTAs, 32-cell CTAs with the cell last in the partial last
// group, and global staging (64 KiB admission limit). Every other cell is bit for bit the same as
// without it (each cell is solved on its own). Singular (M0 = M1 = 0 and M2 = 1.25 constant in the
// cell: the flow columns of its matrix vanish): the cell holds its unsolved right-hand side, 1.25
// in coefficient num_config and 0 elsewhere. M0[0] NaN or +infinity (a non-finite matrix): every
// coefficient of the cell is NaN. M2[0] NaN (the right-hand side only): no coefficient is finite.
// Checked from bit patterns.
void
test_prim_gyrokinetic_warp_lu_singular_cell_dev()
{
  enum { CLEAN, SINGULAR, M0_NAN, M0_INF, M2_NAN, NUM_RUNS };
  const struct {
    struct prim_rows_case rc;
    size_t optin_bytes;
  } rows[] = {
    {{1, 1, 1, {9}, false}, 0},
    {{2, 2, 2, {5, 3}, false}, 0},
    {{3, 2, 1, {3, 2, 5}, false}, 0},
    {{3, 2, 1, {17, 17, 15}, false}, 0},
    {{3, 2, 1, {17, 17, 15}, false}, 64 * 1024}
  };
  for (int row_idx = 0; row_idx < sizeof(rows) / sizeof(rows[0]); ++row_idx) {
    const struct prim_rows_case *rc = &rows[row_idx].rc;
    int cdim = rc->cdim, vdim = rc->vdim, pdim = cdim + vdim, udim = 1;
    double lower[6], upper[6];
    int pcells[6], ghost[3] = {1, 1, 1};
    for (int d = 0; d < pdim; ++d) {
      lower[d] = d < cdim ? 0.0 : -3.0;
      upper[d] = d < cdim ? 1.0 : 3.0;
      pcells[d] = d < cdim ? rc->cells[d] : 2;
    }
    struct gkyl_rect_grid conf_grid, grid;
    gkyl_rect_grid_init(&conf_grid, cdim, lower, upper, rc->cells);
    gkyl_rect_grid_init(&grid, pdim, lower, upper, pcells);
    struct gkyl_basis cbasis, pbasis;
    gkyl_cart_modal_serendip(&cbasis, cdim, rc->poly_order);
    if (rc->poly_order == 1) {
      gkyl_cart_modal_gkhybrid(&pbasis, cdim, vdim);
    } else {
      gkyl_cart_modal_serendip(&pbasis, pdim, rc->poly_order);
    }
    struct gkyl_range local, local_ext;
    gkyl_create_grid_ranges(&conf_grid, ghost, &local_ext, &local);
    int nc = cbasis.num_basis, N = nc * (udim + 1);

    struct prim_rows_species sp = {cdim, udim, 1.0, {0.4, -0.3, 0.2}, 0.9, 1.0, 0.0};
    struct gkyl_array *moms =
      prim_rows_project(&conf_grid, &cbasis, &local_ext, udim + 2, prim_rows_moms, &sp);
    struct gkyl_array *bcorr =
      prim_rows_project(&conf_grid, &cbasis, &local_ext, udim + 1, prim_rows_bcorr, &sp);
    struct gkyl_array *nu =
      prim_rows_project(&conf_grid, &cbasis, &local_ext, 1, prim_rows_nu, &sp);
    gpu_arch_admit_test_optin_bytes = rows[row_idx].optin_bytes;
    gkyl_prim_lbo_calc *pcalc =
      gkyl_prim_lbo_gyrokinetic_calc_new(&grid, &cbasis, &pbasis, &local, true);
    struct gkyl_array *bcorr_d = prim_rows_to_dev(bcorr), *nu_d = prim_rows_to_dev(nu);
    const long cell = gkyl_range_idx(&local, local.upper);
    struct gkyl_array *out[NUM_RUNS];
    for (int run = 0; run < NUM_RUNS; ++run) {
      struct gkyl_array *moms_run = mkarr(moms->ncomp, moms->size);
      gkyl_array_copy(moms_run, moms);
      double *m = gkyl_array_fetch(moms_run, cell);
      if (run == SINGULAR) {
        for (int k = 0; k < (udim + 2) * nc; ++k) {
          m[k] = k == (udim + 1) * nc ? 1.25 : 0.0;
        }
      } else if (run == M0_NAN) {
        m[0] = NAN;
      } else if (run == M0_INF) {
        m[0] = INFINITY;
      } else if (run == M2_NAN) {
        m[(udim + 1) * nc] = NAN;
      }
      struct gkyl_array *moms_d = prim_rows_to_dev(moms_run),
                        *out_d = mkarr_cu(N, local_ext.volume);
      gkyl_array_clear(out_d, prim_rows_sentinel);
      gkyl_prim_lbo_calc_advance(pcalc, &local, moms_d, bcorr_d, nu_d, out_d);
      checkCuda(cudaGetLastError());
      out[run] = prim_rows_to_host(out_d);
      gkyl_array_release(moms_run);
      gkyl_array_release(moms_d);
      gkyl_array_release(out_d);
    }
    TEST_CHECK(pcalc->mem == 0 && (pcalc->As != 0) == (rows[row_idx].optin_bytes != 0));
    gpu_arch_admit_test_optin_bytes = 0;

    for (int run = SINGULAR; run < NUM_RUNS; ++run) {
      int others_changed = 0, cell_wrong = 0;
      for (long lidx = 0; lidx < local_ext.volume; ++lidx) {
        const double *o0 = gkyl_array_cfetch(out[CLEAN], lidx),
                     *o = gkyl_array_cfetch(out[run], lidx);
        for (int k = 0; k < N; ++k) {
          if (lidx != cell) {
            others_changed += memcmp(&o0[k], &o[k], sizeof(double)) != 0;
            continue;
          }
          uint64_t bits;
          memcpy(&bits, &o[k], sizeof(bits));
          const bool is_nan = !prim_rows_is_finite(o[k]) && (bits & 0xfffffffffffffULL) != 0;
          bool ok;
          if (run == SINGULAR) {
            const double rhs = k == nc ? 1.25 : 0.0;
            ok = memcmp(&o[k], &rhs, sizeof(double)) == 0;
          } else if (run == M2_NAN) {
            ok = !prim_rows_is_finite(o[k]);
          } else {
            ok = is_nan;
          }
          cell_wrong += !ok;
        }
      }
      TEST_CHECK(cell_wrong == 0);
      TEST_MSG(
        "%dx%dv p%d (%ld cells, limit %zu B) run %d: %d of the cell's %d values wrong", cdim, vdim,
        rc->poly_order, local.volume, rows[row_idx].optin_bytes, run, cell_wrong, N
      );
      TEST_CHECK(others_changed == 0);
      TEST_MSG(
        "%dx%dv p%d run %d: %d values of other cells changed", cdim, vdim, rc->poly_order, run,
        others_changed
      );
    }
    gkyl_prim_lbo_calc_release(pcalc);
    struct gkyl_array *arrs[] = {moms, bcorr, nu, bcorr_d, nu_d};
    for (int i = 0; i < sizeof(arrs) / sizeof(arrs[0]); ++i) {
      gkyl_array_release(arrs[i]);
    }
    for (int run = 0; run < NUM_RUNS; ++run) {
      gkyl_array_release(out[run]);
    }
  }
}
#endif

// Pair conservation of the cross-primitive moments of every gyrokinetic cross kernel, in its full, cell-average
// and dummy branches. Each species' kernel gets the other species' nu-weighted moments, as the gyrokinetic app
// passes them. The cells along x cycle through three classes:
// - clean: smooth fields; both species take the full branch;
// - steep: species 1's collision frequency and density are steep in x and positive in the cell, but their weak
//   product (its nu-weighted M0 and M2) has a negative corner, so both species take the cell-average branch;
// - dummy: no collisions (nu = 0); both species take the dummy branch.
// The momentum and energy each species' LBO applies with its solved cross fields (u_sr, vtsq_sr) are, per unit
// mass, with the full nu-weighted moments wM0, wM1, wM2 and corrections wcM, wcE (orthonormal coefficients,
// reference cell, V = 1 for vdim = 1 and V = 3 for vdim = 2):
//   P = sum_k wM0_k u_k - sum_k wcM_k vtsq_k - wM1_0 / psi0,
//   E = sum_k wM1_k u_k + sum_k (V wM0_k - wcE_k) vtsq_k - wM2_0 / psi0,
// and m_s P_s + m_r P_r, m_s E_s + m_r E_r must vanish to roundoff in every collisional cell
// (a SymPy derivation from the kernels gives these). Checks:
// - steep cells: each species' solution equals, bit for bit, the solution of the same kernel given the cell
//   averages of all its inputs (which takes the full branch), so the cell-average branch ran and averaged every
//   input; the pair balance holds to cross_pair_tol_avg of the sum of the absolute values of its terms;
// - clean cells: no solution equals the cell-average one; the pair balance holds to 1e-12 of the exchange;
// - dummy cells: the solutions are finite;
// - control: given species 1's unweighted moments (its input before 3b23d96a0), species 0 takes the full branch
//   in the steep cells, and the pair balance must fail there.

// Pair balance bound in the cell-average branch, relative to the sum of the absolute values of the balance's
// terms. Every input is a cell average there, so each species solves one 2x2 system (rows 0 and num_config), with
// no row exchange in these fixtures (|wM1 - wM0 (u_s + u_r) / 2| < |wM0|); the evaluation of the right side,
// the LU solve and the test's contraction cost each balance at most about 40 roundoffs (gamma_40 = 4.4e-15). The
// bound allows a further factor of 4.5 for the device paths.
static const double cross_pair_tol_avg = 2e-14;

struct cross_pair_case {
  int cdim, vdim, poly_order;
};

// Cell classes, by cell index along x modulo 3.
enum cross_pair_class { CROSS_PAIR_DUMMY = 0, CROSS_PAIR_CLEAN = 1, CROSS_PAIR_STEEP = 2 };

// Equality of a cell's solution with the same kernel's solution on the cell averages. A host build that keeps IEEE
// evaluation order (no -ffast-math) reproduces it bit for bit. Upstream's default host build uses -ffast-math, under
// which the compiler may evaluate the fallback branch and the cell-average run in different orders, so there the two
// must agree to 1e-12 of the solution's largest coefficient instead: far below the gap to a solution that did not take
// the cell-average branch (the control's steep cells miss the pair balance at the 1e-5 level of the exchange). NaN
// never compares equal either way.
#ifdef __FAST_MATH__
#define CROSS_PAIR_EQ_TOL 1.0e-12
#else
#define CROSS_PAIR_EQ_TOL 0.0
#endif

// A species of the pair: its index, flow, thermal speed squared and V, the polynomial order and the grid.
struct cross_pair_species {
  const struct gkyl_rect_grid *grid;
  int species, poly_order;
  double upar, vtsq, vfac;
};

// Class of the cell holding the point xn, and the reference coordinate z of xn along x in that cell.
static enum cross_pair_class
cross_pair_cell(const struct gkyl_rect_grid *grid, const double *xn, double *z)
{
  int i = (int)floor((xn[0] - grid->lower[0]) / grid->dx[0]);
  *z = 2.0 * (xn[0] - grid->lower[0]) / grid->dx[0] - (2 * i + 1);
  return (enum cross_pair_class)((i + 1) % 3);
}

// Profile of a species' density and collision frequency. Species 1 is steep in the steep cells: positive in the
// cell, but the weak product of two such profiles has a negative corner. At p = 1, 1 + 0.85 z (product corner
// -0.46); at p = 2, where the product of two linear profiles is exact, 1 + 0.5 z - 0.45 z^2 (minimum 0.05,
// product corner -0.22).
static double
cross_pair_profile(const struct cross_pair_species *sp, enum cross_pair_class cls, double z)
{
  if (sp->species == 1 && cls == CROSS_PAIR_STEEP) {
    return sp->poly_order == 1 ? 1.0 + 0.85 * z : 1.0 + 0.5 * z - 0.45 * z * z;
  }
  return 1.0 + 0.05 * (sp->species + 1) * z;
}

// Collision frequency, zero in the dummy cells.
static void
cross_pair_nu(double t, const double *xn, double *fout, void *ctx)
{
  const struct cross_pair_species *sp = ctx;
  double z;
  enum cross_pair_class cls = cross_pair_cell(sp->grid, xn, &z);
  fout[0] = cls == CROSS_PAIR_DUMMY ? 0.0 :
                                      (1.0 + 0.5 * sp->species) * cross_pair_profile(sp, cls, z);
}

// Moments M0, M1 = upar M0 and M2 = (upar^2 + V vtsq) M0.
static void
cross_pair_moms(double t, const double *xn, double *fout, void *ctx)
{
  const struct cross_pair_species *sp = ctx;
  double z;
  enum cross_pair_class cls = cross_pair_cell(sp->grid, xn, &z);
  double n = cross_pair_profile(sp, cls, z);
  fout[0] = n;
  fout[1] = sp->upar * n;
  fout[2] = (sp->upar * sp->upar + sp->vfac * sp->vtsq) * n;
}

// Flow and thermal speed squared, with small slopes.
static void
cross_pair_prim(double t, const double *xn, double *fout, void *ctx)
{
  const struct cross_pair_species *sp = ctx;
  double z;
  cross_pair_cell(sp->grid, xn, &z);
  fout[0] = sp->upar * (1.0 + 0.02 * z);
  fout[1] = sp->vtsq * (1.0 - 0.03 * z);
}

// Momentum and energy boundary corrections, a few percent of the moments.
static void
cross_pair_bcorr(double t, const double *xn, double *fout, void *ctx)
{
  const struct cross_pair_species *sp = ctx;
  double z;
  cross_pair_cell(sp->grid, xn, &z);
  fout[0] = 0.01 * (1.0 + 0.1 * z);
  fout[1] = 0.02 * (1.0 - 0.1 * z);
}

// Morse's alpha_E.
static void
cross_pair_alpha_E(double t, const double *xn, double *fout, void *ctx)
{
  const struct cross_pair_species *sp = ctx;
  double z;
  cross_pair_cell(sp->grid, xn, &z);
  fout[0] = 0.5 * (1.0 + 0.04 * z);
}

// Smallest corner value of the first component of a configuration field in a cell.
static double
cross_pair_min_corner(const struct gkyl_basis *cbasis, int cdim, const double *f)
{
  double zmin = INFINITY;
  for (int corner = 0; corner < (1 << cdim); ++corner) {
    double z[3];
    for (int d = 0; d < cdim; ++d) {
      z[d] = (corner >> d) & 1 ? 1.0 : -1.0;
    }
    zmin = fmin(zmin, cbasis->eval_expand(z, f));
  }
  return zmin;
}

// Copy of a configuration field that keeps only the cell average (coefficient 0) of every component.
static struct gkyl_array *
cross_pair_average(const struct gkyl_array *f, int nc)
{
  struct gkyl_array *avg = gkyl_array_copy(mkarr(f->ncomp, f->size), f);
  for (long i = 0; i < avg->size; ++i) {
    double *a = gkyl_array_fetch(avg, i);
    for (int k = 0; k < avg->ncomp; ++k) {
      if (k % nc != 0) {
        a[k] = 0.0;
      }
    }
  }
  return avg;
}

// Host inputs of the kernels of a pair: alpha_E and, per species, its collision frequency, nu-weighted moments,
// primitive moments, nu-weighted boundary corrections, and the moments it is given as the other species'.
struct cross_pair_inputs {
  const struct gkyl_array *alpha_E, *nu[2], *wmoms[2], *prim[2], *wbcorr[2], *other_moms[2];
};

// Cross-primitive moments of both species of the pair (on the GPU if use_gpu), returned in new host arrays that
// hold prim_rows_sentinel outside the local range.
static void
cross_pair_advance(
  const struct gkyl_rect_grid *grid, const struct gkyl_basis *cbasis,
  const struct gkyl_basis *pbasis, const struct gkyl_range *local, long size, const double mass[2],
  const struct cross_pair_inputs *in, bool use_gpu, struct gkyl_array *out_h[2]
)
{
  enum { NIN = 7 };
  int nc = cbasis->num_basis;
  gkyl_prim_lbo_cross_calc *calc =
    gkyl_prim_lbo_gyrokinetic_cross_calc_new(grid, cbasis, pbasis, local, use_gpu);
  for (int j = 0; j < 2; ++j) {
    int o = 1 - j;
    const struct gkyl_array *in_h[NIN] = {in->alpha_E,       in->wmoms[j], in->prim[j],
                                          in->other_moms[j], in->prim[o],  in->wbcorr[j],
                                          in->nu[j]};
    const struct gkyl_array *arg[NIN];
    struct gkyl_array *out = use_gpu ? 0 : mkarr(2 * nc, size);
#ifdef GKYL_HAVE_CUDA
    struct gkyl_array *in_d[NIN];
    if (use_gpu) {
      out = mkarr_cu(2 * nc, size);
    }
#endif
    for (int a = 0; a < NIN; ++a) {
      arg[a] = in_h[a];
#ifdef GKYL_HAVE_CUDA
      if (use_gpu) {
        in_d[a] = prim_rows_to_dev(in_h[a]);
        arg[a] = in_d[a];
      }
#endif
    }
    gkyl_array_clear(out, prim_rows_sentinel);
    gkyl_prim_lbo_cross_calc_advance(
      calc, local, arg[0], mass[j], arg[1], arg[2], mass[o], arg[3], arg[4], arg[5], arg[6], out
    );
    out_h[j] = out;
#ifdef GKYL_HAVE_CUDA
    if (use_gpu) {
      checkCuda(cudaGetLastError());
      out_h[j] = prim_rows_to_host(out);
      gkyl_array_release(out);
      for (int a = 0; a < NIN; ++a) {
        gkyl_array_release(in_d[a]);
      }
    }
#endif
  }
  gkyl_prim_lbo_cross_calc_release(calc);
}

// Pair balance and branches of a run: the largest pair imbalances of momentum and energy in the steep cells
// (relative to the sum of the absolute values of the balance's terms) and in the clean cells (relative to the
// exchange), the number of cells of each class where each species' solution equals its cell-average solution
// bit for bit, whether every solution in the steep cells is constant in the cell, and whether every solution is
// finite.
struct cross_pair_result {
  double steep_p, steep_e, clean_p, clean_e;
  long nequal[2][3];
  bool constant, finite;
};

static struct cross_pair_result
cross_pair_measure(
  int cdim, int nc, double vfac, const struct gkyl_range *local, const double mass[2],
  const struct cross_pair_inputs *in, struct gkyl_array *const out[2],
  struct gkyl_array *const out_avg[2]
)
{
  double inv_psi0 = pow(2.0, 0.5 * cdim), msum = mass[0] + mass[1];
  struct cross_pair_result res = {.constant = true, .finite = true};
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, local);
  while (gkyl_range_iter_next(&iter)) {
    long lidx = gkyl_range_idx(local, iter.idx);
    enum cross_pair_class cls = (enum cross_pair_class)(iter.idx[0] % 3);
    double pmom[2], pen[2], scale_p = 0.0, scale_e = 0.0;
    for (int j = 0; j < 2; ++j) {
      int o = 1 - j;
      const double *wm = gkyl_array_cfetch(in->wmoms[j], lidx);
      const double *wb = gkyl_array_cfetch(in->wbcorr[j], lidx);
      const double *ps = gkyl_array_cfetch(in->prim[j], lidx);
      const double *po = gkyl_array_cfetch(in->prim[o], lidx);
      const double *ae = gkyl_array_cfetch(in->alpha_E, lidx);
      const double *x = gkyl_array_cfetch(out[j], lidx);
      const double *xa = gkyl_array_cfetch(out_avg[j], lidx);
      // Bit for bit unless the host build reassociates (see CROSS_PAIR_EQ_TOL).
      double xa_max = 0.0;
      for (int k = 0; k < 2 * nc; ++k) {
        xa_max = fmax(xa_max, fabs(xa[k]));
      }
      bool equal = true;
      for (int k = 0; k < 2 * nc; ++k) {
        equal = equal && fabs(x[k] - xa[k]) <= CROSS_PAIR_EQ_TOL * xa_max;
        res.finite = res.finite && prim_rows_is_finite(x[k]);
        if (cls == CROSS_PAIR_STEEP && k % nc != 0) {
          res.constant = res.constant && x[k] == 0.0;
        }
      }
      res.nequal[j][cls] += equal;
      double p = -wm[nc] * inv_psi0, e = -wm[2 * nc] * inv_psi0;
      double sp = fabs(p), se = fabs(e);
      for (int k = 0; k < nc; ++k) {
        double tp[2] = {wm[k] * x[k], -wb[k] * x[nc + k]};
        double te[3] = {wm[nc + k] * x[k], vfac * wm[k] * x[nc + k], -wb[nc + k] * x[nc + k]};
        p += tp[0] + tp[1];
        e += te[0] + te[1] + te[2];
        sp += fabs(tp[0]) + fabs(tp[1]);
        se += fabs(te[0]) + fabs(te[1]) + fabs(te[2]);
      }
      // Morse's exchange terms on cell averages (the steep cells' scale): integrals of products of constants.
      double us = fabs(ps[0]), uo = fabs(po[0]);
      sp += msum / (2.0 * mass[j]) * fabs(ae[0]) * (us + uo);
      se += fabs(ae[0]) / mass[j] *
            ((0.25 * msum * (us * us + uo * uo) +
              0.25 * fabs(mass[o] - mass[j]) * (us + uo) * (us + uo)) /
               inv_psi0 +
             0.5 * vfac * (mass[o] * fabs(po[nc]) + mass[j] * fabs(ps[nc])));
      pmom[j] = mass[j] * p;
      pen[j] = mass[j] * e;
      scale_p += mass[j] * sp;
      scale_e += mass[j] * se;
    }
    if (cls == CROSS_PAIR_STEEP) {
      res.steep_p = fmax(res.steep_p, fabs(pmom[0] + pmom[1]) / scale_p);
      res.steep_e = fmax(res.steep_e, fabs(pen[0] + pen[1]) / scale_e);
    } else if (cls == CROSS_PAIR_CLEAN) {
      res.clean_p = fmax(res.clean_p, fabs(pmom[0] + pmom[1]) / (fabs(pmom[0]) + fabs(pmom[1])));
      res.clean_e = fmax(res.clean_e, fabs(pen[0] + pen[1]) / (fabs(pen[0]) + fabs(pen[1])));
    }
  }
  return res;
}

static void
cross_pair_check(const struct cross_pair_case *cc, bool use_gpu)
{
  int cdim = cc->cdim, vdim = cc->vdim, pdim = cdim + vdim, poly_order = cc->poly_order;
  double lower[5], upper[5];
  int cells[3] = {6, 2, 2}, pcells[5], ghost[3] = {1, 1, 1};
  for (int d = 0; d < pdim; ++d) {
    lower[d] = d < cdim ? 0.0 : -3.0;
    upper[d] = d < cdim ? 1.0 : 3.0;
    pcells[d] = d < cdim ? cells[d] : 2;
  }
  struct gkyl_rect_grid conf_grid, grid;
  gkyl_rect_grid_init(&conf_grid, cdim, lower, upper, cells);
  gkyl_rect_grid_init(&grid, pdim, lower, upper, pcells);
  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, poly_order);
  if (poly_order == 1) {
    gkyl_cart_modal_gkhybrid(&pbasis, cdim, vdim);
  } else {
    gkyl_cart_modal_serendip(&pbasis, pdim, poly_order);
  }
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&conf_grid, ghost, &local_ext, &local);
  int nc = cbasis.num_basis;
  long size = local_ext.volume;
  double vfac = vdim == 1 ? 1.0 : 3.0;

  // Species 0: m = 1, u = 0.3, vtsq = 1; species 1: m = 4, u = -0.2, vtsq = 0.5.
  const double mass[2] = {1.0, 4.0};
  struct cross_pair_species sp[2] = {
    {&conf_grid, 0, poly_order, 0.3, 1.0, vfac}, {&conf_grid, 1, poly_order, -0.2, 0.5, vfac}
  };
  struct gkyl_array *nu[2], *moms[2], *prim[2], *bcorr[2], *wmoms[2], *wbcorr[2];
  for (int j = 0; j < 2; ++j) {
    nu[j] = prim_rows_project(&conf_grid, &cbasis, &local_ext, 1, cross_pair_nu, &sp[j]);
    moms[j] = prim_rows_project(&conf_grid, &cbasis, &local_ext, 3, cross_pair_moms, &sp[j]);
    prim[j] = prim_rows_project(&conf_grid, &cbasis, &local_ext, 2, cross_pair_prim, &sp[j]);
    bcorr[j] = prim_rows_project(&conf_grid, &cbasis, &local_ext, 2, cross_pair_bcorr, &sp[j]);
    wmoms[j] = mkarr(3 * nc, size);
    wbcorr[j] = mkarr(2 * nc, size);
    for (int d = 0; d < 3; ++d) {
      gkyl_dg_mul_op(&cbasis, d, wmoms[j], d, moms[j], 0, nu[j]);
    }
    for (int d = 0; d < 2; ++d) {
      gkyl_dg_mul_op(&cbasis, d, wbcorr[j], d, bcorr[j], 0, nu[j]);
    }
  }
  struct gkyl_array *alpha_E =
    prim_rows_project(&conf_grid, &cbasis, &local_ext, 1, cross_pair_alpha_E, &sp[0]);

  // The steep cells are the cells where species 1's nu-weighted M0 has a negative corner, and its unweighted
  // M0 does not.
  long nsteep = 0, nneg_weighted = 0, nneg_raw = 0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    long lidx = gkyl_range_idx(&local, iter.idx);
    nsteep += iter.idx[0] % 3 == CROSS_PAIR_STEEP;
    nneg_weighted += cross_pair_min_corner(&cbasis, cdim, gkyl_array_cfetch(wmoms[1], lidx)) < 0.0;
    nneg_raw += cross_pair_min_corner(&cbasis, cdim, gkyl_array_cfetch(moms[1], lidx)) < 0.0;
  }
  TEST_CHECK(nsteep > 0 && nneg_weighted == nsteep && nneg_raw == 0);
  TEST_MSG(
    "%dx%dv p%d: %ld steep cells, %ld negative weighted corners, %ld negative raw corners", cdim,
    vdim, poly_order, nsteep, nneg_weighted, nneg_raw
  );

  // Three runs: the app's inputs; the cell averages of the app's inputs; the control, where species 0 gets
  // species 1's unweighted moments.
  const struct cross_pair_inputs app = {
    alpha_E,
    {nu[0], nu[1]},
    {wmoms[0], wmoms[1]},
    {prim[0], prim[1]},
    {wbcorr[0], wbcorr[1]},
    {wmoms[1], wmoms[0]}
  };
  struct cross_pair_inputs control = app;
  control.other_moms[0] = moms[1];
  struct gkyl_array *avg_arrs[9] = {
    cross_pair_average(alpha_E, nc),  cross_pair_average(nu[0], nc),
    cross_pair_average(nu[1], nc),    cross_pair_average(wmoms[0], nc),
    cross_pair_average(wmoms[1], nc), cross_pair_average(prim[0], nc),
    cross_pair_average(prim[1], nc),  cross_pair_average(wbcorr[0], nc),
    cross_pair_average(wbcorr[1], nc)
  };
  const struct cross_pair_inputs avg = {
    avg_arrs[0],
    {avg_arrs[1], avg_arrs[2]},
    {avg_arrs[3], avg_arrs[4]},
    {avg_arrs[5], avg_arrs[6]},
    {avg_arrs[7], avg_arrs[8]},
    {avg_arrs[4], avg_arrs[3]}
  };
  struct gkyl_array *out_app[2], *out_avg[2], *out_control[2];
  cross_pair_advance(&grid, &cbasis, &pbasis, &local, size, mass, &avg, use_gpu, out_avg);
  cross_pair_advance(&grid, &cbasis, &pbasis, &local, size, mass, &app, use_gpu, out_app);
  cross_pair_advance(&grid, &cbasis, &pbasis, &local, size, mass, &control, use_gpu, out_control);
  struct cross_pair_result res =
    cross_pair_measure(cdim, nc, vfac, &local, mass, &app, out_app, out_avg);
  struct cross_pair_result ctl =
    cross_pair_measure(cdim, nc, vfac, &local, mass, &control, out_control, out_avg);

  const char *dev = use_gpu ? "GPU" : "CPU";
  printf(
    "\n  cross pair %dx%dv p%d %s: steep %ld, cell-average solutions (s, r) steep %ld %ld clean %ld %ld; "
    "balance steep P %.3e E %.3e, clean P %.3e E %.3e; control steep %ld %ld, P %.3e E %.3e",
    cdim, vdim, poly_order, dev, nsteep, res.nequal[0][CROSS_PAIR_STEEP],
    res.nequal[1][CROSS_PAIR_STEEP], res.nequal[0][CROSS_PAIR_CLEAN],
    res.nequal[1][CROSS_PAIR_CLEAN], res.steep_p, res.steep_e, res.clean_p, res.clean_e,
    ctl.nequal[0][CROSS_PAIR_STEEP], ctl.nequal[1][CROSS_PAIR_STEEP], ctl.steep_p, ctl.steep_e
  );
  for (int j = 0; j < 2; ++j) {
    TEST_CHECK(res.nequal[j][CROSS_PAIR_STEEP] == nsteep && res.nequal[j][CROSS_PAIR_CLEAN] == 0);
    TEST_MSG(
      "%dx%dv p%d %s species %d: %ld of %ld steep and %ld clean cells take the cell-average branch",
      cdim, vdim, poly_order, dev, j, res.nequal[j][CROSS_PAIR_STEEP], nsteep,
      res.nequal[j][CROSS_PAIR_CLEAN]
    );
  }
  TEST_CHECK(res.constant && res.finite);
  TEST_MSG(
    "%dx%dv p%d %s: constant cell-average solutions %d, finite solutions %d", cdim, vdim,
    poly_order, dev, res.constant, res.finite
  );
  TEST_CHECK(res.steep_p < cross_pair_tol_avg && res.steep_e < cross_pair_tol_avg);
  TEST_MSG(
    "%dx%dv p%d %s: cell-average pair momentum %.3e, energy %.3e (limit %.0e)", cdim, vdim,
    poly_order, dev, res.steep_p, res.steep_e, cross_pair_tol_avg
  );
  TEST_CHECK(res.clean_p < 1e-12 && res.clean_e < 1e-12);
  TEST_MSG(
    "%dx%dv p%d %s: full-branch pair momentum %.3e, energy %.3e (limit 1e-12)", cdim, vdim,
    poly_order, dev, res.clean_p, res.clean_e
  );
  TEST_CHECK(ctl.nequal[0][CROSS_PAIR_STEEP] == 0 && ctl.steep_p > 1e-6 && ctl.steep_e > 1e-6);
  TEST_MSG(
    "%dx%dv p%d %s control: %ld cell-average cells of species 0, pair momentum %.3e, energy %.3e (must exceed "
    "1e-6)",
    cdim, vdim, poly_order, dev, ctl.nequal[0][CROSS_PAIR_STEEP], ctl.steep_p, ctl.steep_e
  );

#ifdef GKYL_HAVE_CUDA
  // The device solutions match the host solutions.
  if (use_gpu) {
    struct gkyl_array *out_host[2];
    cross_pair_advance(&grid, &cbasis, &pbasis, &local, size, mass, &app, false, out_host);
    for (int j = 0; j < 2; ++j) {
      bool ghosts_kept = true;
      double rel = prim_rows_rel_l2(&local, &local_ext, out_host[j], out_app[j], &ghosts_kept);
      printf("; species %d GPU vs CPU rel L2 %.3e", j, rel);
      TEST_CHECK(rel < 1e-13 && ghosts_kept);
      TEST_MSG("%dx%dv p%d species %d: GPU vs CPU rel L2 %.3e", cdim, vdim, poly_order, j, rel);
      gkyl_array_release(out_host[j]);
    }
  }
#endif

  for (int j = 0; j < 2; ++j) {
    struct gkyl_array *arrs[] = {nu[j],     moms[j],    prim[j],    bcorr[j],      wmoms[j],
                                 wbcorr[j], out_app[j], out_avg[j], out_control[j]};
    for (int a = 0; a < sizeof(arrs) / sizeof(arrs[0]); ++a) {
      gkyl_array_release(arrs[a]);
    }
  }
  for (int a = 0; a < 9; ++a) {
    gkyl_array_release(avg_arrs[a]);
  }
  gkyl_array_release(alpha_E);
}

// Every gyrokinetic cross kernel.
static const struct cross_pair_case cross_pair_cases[] = {{1, 1, 1}, {1, 1, 2}, {1, 2, 1},
                                                          {1, 2, 2}, {2, 2, 1}, {2, 2, 2},
                                                          {3, 2, 1}, {3, 2, 2}};

void
test_cross_pair_conservation()
{
  for (int i = 0; i < sizeof(cross_pair_cases) / sizeof(cross_pair_cases[0]); ++i) {
    cross_pair_check(&cross_pair_cases[i], false);
  }
}

#ifdef GKYL_HAVE_CUDA
void
test_cross_pair_conservation_dev()
{
  for (int i = 0; i < sizeof(cross_pair_cases) / sizeof(cross_pair_cases[0]); ++i) {
    cross_pair_check(&cross_pair_cases[i], true);
  }
}
#endif

TEST_LIST = {
  {"prim_ctor_1x1v_p1", test_prim_ctor_1x1v_p1},
  {"prim_ctor_1x2v_p1", test_prim_ctor_1x2v_p1},
  {"prim_ctor_2x2v_p1", test_prim_ctor_2x2v_p1},
  {"prim_ctor_3x2v_p1", test_prim_ctor_3x2v_p1},
  {"prim_ctor_1x1v_p2", test_prim_ctor_1x1v_p2},
  {"prim_ctor_2x2v_p2", test_prim_ctor_2x2v_p2},
  {"prim_ctor_acquire", test_prim_ctor_acquire},
  {"cross_pair_conservation", test_cross_pair_conservation},
#ifdef GKYL_HAVE_CUDA
  {"prim_rows_rel_l2_self", test_prim_rows_rel_l2_self},
  {"prim_gyrokinetic_warp_lu_rows_dev", test_prim_gyrokinetic_warp_lu_rows_dev},
  {"prim_gyrokinetic_warp_lu_layouts_dev", test_prim_gyrokinetic_warp_lu_layouts_dev},
  {"prim_gyrokinetic_warp_lu_singular_cell_dev", test_prim_gyrokinetic_warp_lu_singular_cell_dev},
  {"cross_pair_conservation_dev", test_cross_pair_conservation_dev},
#endif
  {NULL, NULL}
};
