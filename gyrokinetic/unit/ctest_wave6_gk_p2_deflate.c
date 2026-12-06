// Wave 6 gyrokinetic fast-path tests: deflate_zsurf p1/p2, prim_lbo_gyrokinetic 3x2v p2 self
// (with 3x2v p2 cross fallback verification), and dg_diffusion_gyrokinetic p1/p2. Positive and
// negative activation probes, CPU-vs-GPU parity, and empty-range no-ops.

#include <acutest.h>
#include <math.h>
#include <string.h>

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_deflate_zsurf.h>
#include <gkyl_deflate_zsurf_priv.h>
#include <gkyl_dg_diffusion_gyrokinetic.h>
#include <gkyl_dg_diffusion_gyrokinetic_priv.h>
#include <gkyl_dg_updater_diffusion_gyrokinetic.h>
#include <gkyl_dg_updater_diffusion_gyrokinetic_priv.h>
#include <gkyl_hyper_dg.h>
#include <gkyl_hyper_dg_priv.h>
#include <gkyl_mat.h>
#include <gkyl_prim_lbo_calc.h>
#include <gkyl_prim_lbo_cross_calc.h>
#include <gkyl_prim_lbo_gyrokinetic.h>
#include <gkyl_prim_lbo_gyrokinetic_priv.h>
#include <gkyl_proj_on_basis.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>

#ifdef GKYL_HAVE_CUDA

static struct gkyl_array *
mkarr(bool use_gpu, long nc, long size)
{
  return use_gpu ? gkyl_array_cu_dev_new(GKYL_DOUBLE, nc, size) :
                   gkyl_array_new(GKYL_DOUBLE, nc, size);
}

static double
rel_l2_range(const struct gkyl_array *a, const struct gkyl_array *b, const struct gkyl_range *rng)
{
  double num = 0.0, den = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, rng);
  while (gkyl_range_iter_next(&iter)) {
    const long l = gkyl_range_idx(rng, iter.idx);
    const double *ad = (const double *)gkyl_array_cfetch(a, l);
    const double *bd = (const double *)gkyl_array_cfetch(b, l);
    for (size_t k = 0; k < a->ncomp; ++k) {
      const double d = ad[k] - bd[k];
      num += d * d;
      den += bd[k] * bd[k];
    }
  }
  return sqrt(num) / (sqrt(den) > 0.0 ? sqrt(den) : 1.0);
}

static void
fill_seq(struct gkyl_array *a, double seed)
{
  const size_t n = a->size * a->ncomp;
  double *d = (double *)a->data;
  for (size_t i = 0; i < n; ++i) {
    d[i] = 0.3 * sin(0.11 * (double)(i + 1) + seed) + 0.05 * cos(0.03 * (double)i);
  }
}

#endif

static void
test_predicates(void)
{
#ifdef GKYL_HAVE_CUDA
  // deflate_zsurf: 2x/3x serendipity p=1,2 lower/upper; negatives: p=3, tensor, cdim=1.
  for (int cdim = 2; cdim <= 3; ++cdim) {
    for (int edge = 0; edge <= 1; ++edge) {
      for (int p = 1; p <= 2; ++p) {
        TEST_CHECK(gkyl_deflate_zsurf_has_fast_cu(GKYL_BASIS_MODAL_SERENDIPITY, cdim, edge, p));
      }
    }
  }
  TEST_CHECK(!gkyl_deflate_zsurf_has_fast_cu(GKYL_BASIS_MODAL_SERENDIPITY, 2, 0, 3));
  TEST_CHECK(!gkyl_deflate_zsurf_has_fast_cu(GKYL_BASIS_MODAL_TENSOR, 2, 0, 1));
  TEST_CHECK(!gkyl_deflate_zsurf_has_fast_cu(GKYL_BASIS_MODAL_SERENDIPITY, 1, 0, 1));

  // prim_lbo_gyrokinetic: self covers all 1x1v..3x2v p=1,2 (including 3x2v p=2 5-part 0-spill);
  // cross covers all except 3x2v p=2 (excluded: single output entry spills 168 B sm_80 / 200 B
  // sm_120 in unmodified Maxima kernel).
  for (int p = 1; p <= 2; ++p) {
    TEST_CHECK(gkyl_prim_lbo_gyrokinetic_self_has_fast_cu(1, 1, p));
    TEST_CHECK(gkyl_prim_lbo_gyrokinetic_self_has_fast_cu(1, 2, p));
    TEST_CHECK(gkyl_prim_lbo_gyrokinetic_self_has_fast_cu(2, 2, p));
    TEST_CHECK(gkyl_prim_lbo_gyrokinetic_self_has_fast_cu(3, 2, p));
    TEST_CHECK(gkyl_prim_lbo_gyrokinetic_cross_has_fast_cu(1, 1, p));
    TEST_CHECK(gkyl_prim_lbo_gyrokinetic_cross_has_fast_cu(1, 2, p));
    TEST_CHECK(gkyl_prim_lbo_gyrokinetic_cross_has_fast_cu(2, 2, p));
    TEST_CHECK(gkyl_prim_lbo_gyrokinetic_has_fast_cu(1, 1, p));
    TEST_CHECK(gkyl_prim_lbo_gyrokinetic_has_fast_cu(1, 2, p));
    TEST_CHECK(gkyl_prim_lbo_gyrokinetic_has_fast_cu(2, 2, p));
  }
  TEST_CHECK(gkyl_prim_lbo_gyrokinetic_cross_has_fast_cu(3, 2, 1));
  TEST_CHECK(gkyl_prim_lbo_gyrokinetic_has_fast_cu(3, 2, 1));
  TEST_CHECK(!gkyl_prim_lbo_gyrokinetic_cross_has_fast_cu(3, 2, 2));
  TEST_CHECK(!gkyl_prim_lbo_gyrokinetic_has_fast_cu(3, 2, 2));
  TEST_CHECK(!gkyl_prim_lbo_gyrokinetic_self_has_fast_cu(3, 2, 3));
  TEST_CHECK(!gkyl_prim_lbo_gyrokinetic_self_has_fast_cu(4, 2, 1));
  TEST_CHECK(!gkyl_prim_lbo_gyrokinetic_has_fast_cu(3, 2, 3));
  TEST_CHECK(!gkyl_prim_lbo_gyrokinetic_has_fast_cu(4, 2, 1));
#else
  // CPU-only build sanity check: private headers compile cleanly with zero CUDA symbols.
  struct gkyl_basis b;
  gkyl_cart_modal_serendip(&b, 3, 2);
  TEST_CHECK(b.num_basis == 20);
#endif
}

#ifdef GKYL_HAVE_CUDA
static void
deflate_case(int cdim, int poly_order)
{
  double lower[GKYL_MAX_CDIM] = {0.0, 0.0, 0.0};
  double upper[GKYL_MAX_CDIM] = {1.0, 1.0, 1.0};
  int cells[GKYL_MAX_CDIM] = {3, 4, 3};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_range local, local_ext;
  int ghost[GKYL_MAX_CDIM] = {1, 1, 1};
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, cdim, poly_order);

  struct gkyl_array *field = mkarr(false, basis.num_basis, local_ext.volume);
  struct gkyl_array *field_d = mkarr(true, basis.num_basis, local_ext.volume);
  fill_seq(field, 0.2);
  gkyl_array_copy(field_d, field);

  double dlower[GKYL_MAX_CDIM] = {0.0, 0.0, 0.0};
  double dupper[GKYL_MAX_CDIM] = {1.0, 1.0, 1.0};
  int dcells[GKYL_MAX_CDIM] = {3, 4, 3};
  struct gkyl_rect_grid dgrid;
  gkyl_rect_grid_init(&dgrid, cdim - 1, dlower, dupper, dcells);
  struct gkyl_range dlocal, dlocal_ext;
  int dghost[GKYL_MAX_CDIM] = {1, 1, 1};
  gkyl_create_grid_ranges(&dgrid, dghost, &dlocal_ext, &dlocal);
  struct gkyl_basis dbasis;
  gkyl_cart_modal_serendip(&dbasis, cdim - 1, poly_order);

  struct gkyl_deflate_zsurf *dlo_h = gkyl_deflate_zsurf_new(&basis, &dbasis, 0, false);
  struct gkyl_deflate_zsurf *dlo_d = gkyl_deflate_zsurf_new(&basis, &dbasis, 0, true);
  struct gkyl_deflate_zsurf *dhi_h = gkyl_deflate_zsurf_new(&basis, &dbasis, 1, false);
  struct gkyl_deflate_zsurf *dhi_d = gkyl_deflate_zsurf_new(&basis, &dbasis, 1, true);

  struct gkyl_array *def_h = mkarr(false, dbasis.num_basis, dlocal_ext.volume);
  struct gkyl_array *def_d = mkarr(true, dbasis.num_basis, dlocal_ext.volume);
  struct gkyl_array *def_g = mkarr(false, dbasis.num_basis, dlocal_ext.volume);
  for (int edge = 0; edge <= 1; ++edge) {
    struct gkyl_deflate_zsurf *dh = edge ? dhi_h : dlo_h;
    struct gkyl_deflate_zsurf *dd = edge ? dhi_d : dlo_d;
    gkyl_array_clear(def_h, 0.0);
    gkyl_array_clear(def_d, 0.0);
    gkyl_deflate_zsurf_advance(dh, 2, &local, &dlocal, field, def_h, 1);
    gkyl_deflate_zsurf_advance(dd, 2, &local, &dlocal, field_d, def_d, 1);
    gkyl_array_copy(def_g, def_d);
    const double err = rel_l2_range(def_g, def_h, &dlocal);
    TEST_CHECK(err < 1e-12);
    TEST_MSG("deflate cdim=%d p=%d edge=%d err=%.3e", cdim, poly_order, edge, err);

    struct gkyl_range empty = dlocal;
    empty.volume = 0;
    gkyl_array_clear(def_d, 55.0);
    gkyl_deflate_zsurf_advance_cu(dd, 2, &local, &empty, field_d, def_d, 1);
    gkyl_array_copy(def_g, def_d);
    for (size_t i = 0; i < def_g->size * def_g->ncomp; ++i) {
      TEST_CHECK(((double *)def_g->data)[i] == 55.0);
    }
  }

  gkyl_deflate_zsurf_release(dlo_h);
  gkyl_deflate_zsurf_release(dlo_d);
  gkyl_deflate_zsurf_release(dhi_h);
  gkyl_deflate_zsurf_release(dhi_d);
  gkyl_array_release(field);
  gkyl_array_release(field_d);
  gkyl_array_release(def_h);
  gkyl_array_release(def_d);
  gkyl_array_release(def_g);
}

static void
test_deflate(void)
{
  deflate_case(2, 1);
  deflate_case(2, 2);
  deflate_case(3, 1);
  deflate_case(3, 2);
}

// Primitive-moment inputs. Only the leading udim+2 moments are used (udim = 1).
struct lbo_ctx {
  int cdim;
  double n0, u0, vt20;
};

static void
lbo_moms(double t, const double *xn, double *fout, void *ctx)
{
  (void)t;
  struct lbo_ctx *c = (struct lbo_ctx *)ctx;
  double w = 0.0;
  for (int d = 0; d < c->cdim; ++d) {
    w += cos(2.0 * M_PI * (d + 1) * xn[d]);
  }
  w /= c->cdim;
  const double n = c->n0 * (1.0 + 0.2 * w);
  const double u = c->u0 * (1.0 + 0.3 * w);
  fout[0] = n;
  fout[1] = n * u;
  fout[2] = n * (u * u + c->vt20 * (1.0 + 0.1 * w));
}

static void
lbo_prim(double t, const double *xn, double *fout, void *ctx)
{
  (void)t;
  struct lbo_ctx *c = (struct lbo_ctx *)ctx;
  double w = 0.0;
  for (int d = 0; d < c->cdim; ++d) {
    w += cos(2.0 * M_PI * (d + 1) * xn[d]);
  }
  w /= c->cdim;
  fout[0] = c->u0 * (1.0 + 0.3 * w);
  fout[1] = c->vt20 * (1.0 + 0.1 * w);
}

static void
lbo_bcorr(double t, const double *xn, double *fout, void *ctx)
{
  (void)t;
  struct lbo_ctx *c = (struct lbo_ctx *)ctx;
  double w = 0.0;
  for (int d = 0; d < c->cdim; ++d) {
    w += cos(2.0 * M_PI * (d + 1) * xn[d]);
  }
  fout[0] = 0.01 * c->n0 * w / c->cdim;
  fout[1] = 0.01 * c->n0 * w / c->cdim;
}

static void
lbo_nu(double t, const double *xn, double *fout, void *ctx)
{
  (void)t;
  struct lbo_ctx *c = (struct lbo_ctx *)ctx;
  double w = 0.0;
  for (int d = 0; d < c->cdim; ++d) {
    w += cos(2.0 * M_PI * (d + 1) * xn[d]);
  }
  fout[0] = (1.0 + 0.25 * w / c->cdim);
}

static struct gkyl_array *
project(const struct gkyl_rect_grid *grid, const struct gkyl_basis *basis,
  const struct gkyl_range *rng, int ncomp, evalf_t eval, void *ctx)
{
  struct gkyl_array *arr = mkarr(false, ncomp * basis->num_basis, rng->volume);
  gkyl_proj_on_basis *proj =
    gkyl_proj_on_basis_new(grid, basis, basis->poly_order + 1, ncomp, eval, ctx);
  gkyl_proj_on_basis_advance(proj, 0.0, rng, arr);
  gkyl_proj_on_basis_release(proj);
  return arr;
}

static void
lbo_case(int cdim, int vdim, int poly_order)
{
  int pdim = cdim + vdim;
  double lower[6], upper[6];
  int pcells[6], cghost[3] = {1, 1, 1};
  for (int d = 0; d < pdim; ++d) {
    lower[d] = d < cdim ? 0.0 : -3.0;
    upper[d] = d < cdim ? 1.0 : 3.0;
    pcells[d] = d < cdim ? 3 : 2;
  }
  struct gkyl_rect_grid cgrid, pgrid;
  gkyl_rect_grid_init(&cgrid, cdim, lower, upper, pcells);
  gkyl_rect_grid_init(&pgrid, pdim, lower, upper, pcells);
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&cgrid, cghost, &local_ext, &local);
  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, poly_order);
  if (poly_order == 1) {
    gkyl_cart_modal_gkhybrid(&pbasis, cdim, vdim);
  } else {
    gkyl_cart_modal_serendip(&pbasis, pdim, poly_order);
  }

  struct lbo_ctx ctx0 = {cdim, 1.0, 0.4, 0.9};
  struct lbo_ctx ctx1 = {cdim, 0.7, -0.2, 0.6};
  struct gkyl_array *moms0 = project(&cgrid, &cbasis, &local_ext, 3, lbo_moms, &ctx0);
  struct gkyl_array *moms1 = project(&cgrid, &cbasis, &local_ext, 3, lbo_moms, &ctx1);
  struct gkyl_array *prim0 = project(&cgrid, &cbasis, &local_ext, 2, lbo_prim, &ctx0);
  struct gkyl_array *prim1 = project(&cgrid, &cbasis, &local_ext, 2, lbo_prim, &ctx1);
  struct gkyl_array *bcorr = project(&cgrid, &cbasis, &local_ext, 2, lbo_bcorr, &ctx0);
  struct gkyl_array *nu = project(&cgrid, &cbasis, &local_ext, 1, lbo_nu, &ctx0);
  struct gkyl_array *greene = project(&cgrid, &cbasis, &local_ext, 1, lbo_nu, &ctx1);

  int N = 2 * cbasis.num_basis;
  gkyl_prim_lbo_calc *calc_h =
    gkyl_prim_lbo_gyrokinetic_calc_new(&pgrid, &cbasis, &pbasis, &local, false);
  gkyl_prim_lbo_cross_calc *cross_h =
    gkyl_prim_lbo_gyrokinetic_cross_calc_new(&pgrid, &cbasis, &pbasis, &local, false);
  gkyl_prim_lbo_calc *calc_d =
    gkyl_prim_lbo_gyrokinetic_calc_new(&pgrid, &cbasis, &pbasis, &local, true);
  gkyl_prim_lbo_cross_calc *cross_d =
    gkyl_prim_lbo_gyrokinetic_cross_calc_new(&pgrid, &cbasis, &pbasis, &local, true);

  struct gkyl_array *self_h = mkarr(false, N, local_ext.volume);
  struct gkyl_array *self_d = mkarr(true, N, local_ext.volume);
  struct gkyl_array *self_g = mkarr(false, N, local_ext.volume);
  struct gkyl_array *cross_a = mkarr(false, N, local_ext.volume);
  struct gkyl_array *cross_da = mkarr(true, N, local_ext.volume);
  struct gkyl_array *cross_g = mkarr(false, N, local_ext.volume);
  gkyl_array_clear(self_h, 0.0);
  gkyl_array_clear(self_d, 0.0);
  gkyl_array_clear(cross_a, 0.0);
  gkyl_array_clear(cross_da, 0.0);

  gkyl_prim_lbo_calc_advance(calc_h, &local, moms0, bcorr, nu, self_h);
  gkyl_prim_lbo_cross_calc_advance(
    cross_h, &local, greene, 1.0, moms0, prim0, 2.5, moms1, prim1, bcorr, nu, cross_a
  );

  struct gkyl_array *moms0_d = mkarr(true, moms0->ncomp, moms0->size);
  struct gkyl_array *moms1_d = mkarr(true, moms1->ncomp, moms1->size);
  struct gkyl_array *prim0_d = mkarr(true, prim0->ncomp, prim0->size);
  struct gkyl_array *prim1_d = mkarr(true, prim1->ncomp, prim1->size);
  struct gkyl_array *bcorr_d = mkarr(true, bcorr->ncomp, bcorr->size);
  struct gkyl_array *nu_d = mkarr(true, nu->ncomp, nu->size);
  struct gkyl_array *greene_d = mkarr(true, greene->ncomp, greene->size);
  gkyl_array_copy(moms0_d, moms0);
  gkyl_array_copy(moms1_d, moms1);
  gkyl_array_copy(prim0_d, prim0);
  gkyl_array_copy(prim1_d, prim1);
  gkyl_array_copy(bcorr_d, bcorr);
  gkyl_array_copy(nu_d, nu);
  gkyl_array_copy(greene_d, greene);
  gkyl_prim_lbo_calc_advance(calc_d, &local, moms0_d, bcorr_d, nu_d, self_d);
  gkyl_prim_lbo_cross_calc_advance(
    cross_d, &local, greene_d, 1.0, moms0_d, prim0_d, 2.5, moms1_d, prim1_d, bcorr_d, nu_d,
    cross_da
  );
  gkyl_array_copy(self_g, self_d);
  gkyl_array_copy(cross_g, cross_da);
  double err = rel_l2_range(self_g, self_h, &local);
  TEST_CHECK(err < 1e-12);
  TEST_MSG("prim self %dx%dv p%d err=%.3e", cdim, vdim, poly_order, err);
  err = rel_l2_range(cross_g, cross_a, &local);
  TEST_CHECK(err < 1e-12);
  TEST_MSG("prim cross %dx%dv p%d err=%.3e", cdim, vdim, poly_order, err);

  // Empty range: results untouched.
  struct gkyl_range empty = local;
  empty.volume = 0;
  gkyl_array_clear(self_d, 66.0);
  gkyl_prim_lbo_calc_advance(calc_d, &empty, moms0_d, bcorr_d, nu_d, self_d);
  gkyl_array_copy(self_g, self_d);
  for (size_t i = 0; i < self_g->size * self_g->ncomp; ++i) {
    TEST_CHECK(((double *)self_g->data)[i] == 66.0);
  }

  gkyl_prim_lbo_calc_release(calc_h);
  gkyl_prim_lbo_cross_calc_release(cross_h);
  gkyl_prim_lbo_calc_release(calc_d);
  gkyl_prim_lbo_cross_calc_release(cross_d);
  gkyl_array_release(moms0);
  gkyl_array_release(moms1);
  gkyl_array_release(prim0);
  gkyl_array_release(prim1);
  gkyl_array_release(bcorr);
  gkyl_array_release(nu);
  gkyl_array_release(greene);
  gkyl_array_release(moms0_d);
  gkyl_array_release(moms1_d);
  gkyl_array_release(prim0_d);
  gkyl_array_release(prim1_d);
  gkyl_array_release(bcorr_d);
  gkyl_array_release(nu_d);
  gkyl_array_release(greene_d);
  gkyl_array_release(self_h);
  gkyl_array_release(self_d);
  gkyl_array_release(self_g);
  gkyl_array_release(cross_a);
  gkyl_array_release(cross_da);
  gkyl_array_release(cross_g);
}

static void
test_prim_lbo(void)
{
  lbo_case(2, 2, 1);
  lbo_case(3, 2, 2);
}

static void
diffusion_case(int cdim, int vdim, int poly_order, bool const_coeff, bool expect_fast)
{
  int pdim = cdim + vdim;
  double lower[GKYL_MAX_DIM], upper[GKYL_MAX_DIM];
  int pcells[GKYL_MAX_DIM], cghost[GKYL_MAX_CDIM] = {1, 1, 1}, pghost[GKYL_MAX_DIM] = {0};
  for (int d = 0; d < pdim; ++d) {
    lower[d] = d < cdim ? 0.0 : -2.0;
    upper[d] = d < cdim ? 1.0 : 2.0;
    pcells[d] = d < cdim ? 3 : 2;
    pghost[d] = d < cdim ? 1 : 0;
  }
  struct gkyl_rect_grid cgrid, pgrid;
  gkyl_rect_grid_init(&cgrid, cdim, lower, upper, pcells);
  gkyl_rect_grid_init(&pgrid, pdim, lower, upper, pcells);
  struct gkyl_range crng, crng_ext, prng, prng_ext;
  gkyl_create_grid_ranges(&cgrid, cghost, &crng_ext, &crng);
  gkyl_create_grid_ranges(&pgrid, pghost, &prng_ext, &prng);
  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, poly_order);
  if (poly_order == 1) {
    gkyl_cart_modal_gkhybrid(&pbasis, cdim, vdim);
  } else {
    gkyl_cart_modal_serendip(&pbasis, pdim, poly_order);
  }

  struct gkyl_array *coeff = mkarr(false, cbasis.num_basis, crng_ext.volume);
  struct gkyl_array *jinv = mkarr(false, cbasis.num_basis, crng_ext.volume);
  struct gkyl_array *coeff_d = mkarr(true, cbasis.num_basis, crng_ext.volume);
  struct gkyl_array *jinv_d = mkarr(true, cbasis.num_basis, crng_ext.volume);
  fill_seq(coeff, 0.2);
  fill_seq(jinv, 0.5);
  gkyl_array_copy(coeff_d, coeff);
  gkyl_array_copy(jinv_d, jinv);

  bool is_zero_flux[2 * GKYL_MAX_DIM] = {false};
  for (int d = 0; d < cdim; ++d) {
    is_zero_flux[d] = true;
    is_zero_flux[d + pdim] = true;
  }
  const bool *diff_in_dir = NULL;
  struct gkyl_dg_updater_diffusion_gyrokinetic *up_h =
    gkyl_dg_updater_diffusion_gyrokinetic_new(
      &pgrid, &pbasis, &cbasis, const_coeff, diff_in_dir, 2, &crng_ext, is_zero_flux, coeff, jinv,
      false
    );
  struct gkyl_dg_updater_diffusion_gyrokinetic *up_d =
    gkyl_dg_updater_diffusion_gyrokinetic_new(
      &pgrid, &pbasis, &cbasis, const_coeff, diff_in_dir, 2, &crng_ext, is_zero_flux, coeff_d,
      jinv_d, true
    );
  TEST_CHECK(gkyl_dg_diffusion_gyrokinetic_is_fast_cu(up_d->dgeqn) == expect_fast);
  TEST_CHECK(!gkyl_dg_diffusion_gyrokinetic_is_fast_cu(up_h->dgeqn));
  gkyl_hyper_dg_set_fast_cu(up_d->hyperdg, gkyl_dg_diffusion_gyrokinetic_try_fast_cu);
  TEST_CHECK(gkyl_hyper_dg_is_fast_cu(up_d->hyperdg));

  struct gkyl_array *fin_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *fin_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *rhs_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *rhs_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *rhs_g = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *cfl_h = mkarr(false, 1, prng_ext.volume);
  struct gkyl_array *cfl_d = mkarr(true, 1, prng_ext.volume);
  struct gkyl_array *cfl_g = mkarr(false, 1, prng_ext.volume);
  fill_seq(fin_h, 0.7);
  gkyl_array_copy(fin_d, fin_h);
  gkyl_array_clear(rhs_h, 0.0);
  gkyl_array_clear(rhs_d, 0.0);
  gkyl_array_clear(cfl_h, 0.0);
  gkyl_array_clear(cfl_d, 0.0);

  gkyl_dg_updater_diffusion_gyrokinetic_advance(up_h, &prng, fin_h, cfl_h, rhs_h);
  gkyl_dg_updater_diffusion_gyrokinetic_advance(up_d, &prng, fin_d, cfl_d, rhs_d);
  gkyl_array_copy(rhs_g, rhs_d);
  gkyl_array_copy(cfl_g, cfl_d);
  double err = rel_l2_range(rhs_g, rhs_h, &prng);
  TEST_CHECK(err < 1e-12);
  TEST_MSG("diffusion %dx%dv p%d const=%d fast=%d rhs err=%.3e", cdim, vdim, poly_order,
    (int)const_coeff, (int)expect_fast, err);
  err = rel_l2_range(cfl_g, cfl_h, &prng);
  TEST_CHECK(err < 1e-12);
  TEST_MSG("diffusion %dx%dv p%d const=%d fast=%d cfl err=%.3e", cdim, vdim, poly_order,
    (int)const_coeff, (int)expect_fast, err);

  struct gkyl_range empty = prng;
  empty.volume = 0;
  gkyl_array_clear(rhs_d, 88.0);
  gkyl_dg_updater_diffusion_gyrokinetic_advance(up_d, &empty, fin_d, cfl_d, rhs_d);
  gkyl_array_copy(rhs_g, rhs_d);
  for (size_t i = 0; i < rhs_g->size * rhs_g->ncomp; ++i) {
    TEST_CHECK(((double *)rhs_g->data)[i] == 88.0);
  }

  gkyl_dg_updater_diffusion_gyrokinetic_release(up_h);
  gkyl_dg_updater_diffusion_gyrokinetic_release(up_d);
  gkyl_array_release(coeff);
  gkyl_array_release(jinv);
  gkyl_array_release(coeff_d);
  gkyl_array_release(jinv_d);
  gkyl_array_release(fin_h);
  gkyl_array_release(fin_d);
  gkyl_array_release(rhs_h);
  gkyl_array_release(rhs_d);
  gkyl_array_release(rhs_g);
  gkyl_array_release(cfl_h);
  gkyl_array_release(cfl_d);
  gkyl_array_release(cfl_g);
}

static void
test_diffusion(void)
{
  // Zero-spill fast-path coverage.
  diffusion_case(1, 1, 2, false, true);
  diffusion_case(1, 2, 1, true, true);
  diffusion_case(1, 2, 2, false, true);
  diffusion_case(2, 2, 1, false, true);
  diffusion_case(2, 2, 2, true, true);
  diffusion_case(3, 2, 1, true, true);

  // Documented register-spill exclusions: assert is_fast_cu == false and fallback parity.
  diffusion_case(3, 2, 1, false, false);
  diffusion_case(2, 2, 2, false, false);
  diffusion_case(3, 2, 2, true, false);
  diffusion_case(3, 2, 2, false, false);
}

// Independent closed-form exact-rational singleton diffusion test:
// 1x1v ser p=1 const-coeff, nx=1, dx=2 (rdx2Sq=1), D=1, constant modes (left, skin, right)=(1, 2, 4).
// Exact updates on mode 0:
//   (zf_lo=0, zf_up=1): edge=+1 (left neighbor)  -> 9/16 * (1 - 2) = -0.5625
//   (zf_lo=1, zf_up=0): edge=-1 (right neighbor) -> 9/16 * (4 - 2) = +1.125
//   (zf_lo=1, zf_up=1): both zero-flux           -> 0.0
//   (zf_lo=0, zf_up=0): interior both faces      -> 9/16 * ((4-2) + (1-2)) = +0.5625
static void
test_diffusion_singleton_exact(void)
{
  const struct {
    bool zf_lo;
    bool zf_up;
    double expected_rhs0;
    const char *label;
  } cases[4] = {
    {false, true,  -0.5625, "upper-only zero-flux (edge=+1, left neighbor)"},
    {true,  false, +1.125,  "lower-only zero-flux (edge=-1, right neighbor)"},
    {true,  true,   0.0,    "both-edge zero-flux (singleton skip)"},
    {false, false, +0.5625, "interior open faces (sum = +1.125 - 0.5625)"},
  };

  double lower[2] = {0.0, -1.0}, upper[2] = {2.0, 1.0};
  int cells[2] = {1, 1}, cghost[1] = {1}, pghost[2] = {1, 0};
  struct gkyl_rect_grid cgrid, pgrid;
  gkyl_rect_grid_init(&cgrid, 1, lower, upper, cells);
  gkyl_rect_grid_init(&pgrid, 2, lower, upper, cells);
  struct gkyl_range crng, crng_ext, prng, prng_ext;
  gkyl_create_grid_ranges(&cgrid, cghost, &crng_ext, &crng);
  gkyl_create_grid_ranges(&pgrid, pghost, &prng_ext, &prng);
  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, 1, 1);
  gkyl_cart_modal_gkhybrid(&pbasis, 1, 1);

  struct gkyl_array *coeff_h = mkarr(false, cbasis.num_basis, crng_ext.volume);
  struct gkyl_array *jinv_h = mkarr(false, cbasis.num_basis, crng_ext.volume);
  struct gkyl_array *coeff_d = mkarr(true, cbasis.num_basis, crng_ext.volume);
  struct gkyl_array *jinv_d = mkarr(true, cbasis.num_basis, crng_ext.volume);
  gkyl_array_clear(coeff_h, 0.0);
  gkyl_array_clear(jinv_h, 0.0);
  for (long i = 0; i < crng_ext.volume; ++i) {
    ((double *)gkyl_array_fetch(coeff_h, i))[0] = 1.0;
    ((double *)gkyl_array_fetch(jinv_h, i))[0] = 1.0;
  }
  gkyl_array_copy(coeff_d, coeff_h);
  gkyl_array_copy(jinv_d, jinv_h);

  struct gkyl_array *fin_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *fin_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  gkyl_array_clear(fin_h, 0.0);
  int idx_l[2] = {0, 1}, idx_c[2] = {1, 1}, idx_r[2] = {2, 1};
  ((double *)gkyl_array_fetch(fin_h, gkyl_range_idx(&prng_ext, idx_l)))[0] = 1.0;
  ((double *)gkyl_array_fetch(fin_h, gkyl_range_idx(&prng_ext, idx_c)))[0] = 2.0;
  ((double *)gkyl_array_fetch(fin_h, gkyl_range_idx(&prng_ext, idx_r)))[0] = 4.0;
  gkyl_array_copy(fin_d, fin_h);

  struct gkyl_array *rhs_h = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *rhs_d = mkarr(true, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *rhs_fb = mkarr(true, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *rhs_g = mkarr(false, pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *cfl_h = mkarr(false, 1, prng_ext.volume);
  struct gkyl_array *cfl_d = mkarr(true, 1, prng_ext.volume);

  const long lin_c = gkyl_range_idx(&prng, idx_c);
  for (int ci = 0; ci < 4; ++ci) {
    bool is_zero_flux[2 * GKYL_MAX_DIM] = {false};
    is_zero_flux[0] = cases[ci].zf_lo;
    is_zero_flux[2] = cases[ci].zf_up;

    struct gkyl_dg_updater_diffusion_gyrokinetic *up_h =
      gkyl_dg_updater_diffusion_gyrokinetic_new(
        &pgrid, &pbasis, &cbasis, true, NULL, 2, &crng_ext, is_zero_flux, coeff_h, jinv_h, false
      );
    struct gkyl_dg_updater_diffusion_gyrokinetic *up_d =
      gkyl_dg_updater_diffusion_gyrokinetic_new(
        &pgrid, &pbasis, &cbasis, true, NULL, 2, &crng_ext, is_zero_flux, coeff_d, jinv_d, true
      );
    TEST_CHECK(gkyl_dg_diffusion_gyrokinetic_is_fast_cu(up_d->dgeqn));
    TEST_CHECK(gkyl_hyper_dg_is_fast_cu(up_d->hyperdg));

    gkyl_array_clear(rhs_h, 0.0);
    gkyl_array_clear(rhs_d, 0.0);
    gkyl_array_clear(rhs_fb, 0.0);
    gkyl_array_clear(cfl_h, 0.0);
    gkyl_array_clear(cfl_d, 0.0);

    // 1. CPU hyper_dg
    gkyl_dg_updater_diffusion_gyrokinetic_advance(up_h, &prng, fin_h, cfl_h, rhs_h);
    const double val_cpu = ((const double *)gkyl_array_cfetch(rhs_h, lin_c))[0];
    TEST_CHECK(fabs(val_cpu - cases[ci].expected_rhs0) < 1e-14);
    TEST_MSG("singleton CPU %s: got %.15g expected %.15g", cases[ci].label, val_cpu,
      cases[ci].expected_rhs0);

    // 2. Wave 6 fast GPU path
    gkyl_dg_updater_diffusion_gyrokinetic_advance(up_d, &prng, fin_d, cfl_d, rhs_d);
    gkyl_array_copy(rhs_g, rhs_d);
    const double val_fast = ((const double *)gkyl_array_cfetch(rhs_g, lin_c))[0];
    TEST_CHECK(fabs(val_fast - cases[ci].expected_rhs0) < 1e-14);
    TEST_MSG("singleton GPU-fast %s: got %.15g expected %.15g", cases[ci].label, val_fast,
      cases[ci].expected_rhs0);
    TEST_CHECK(rel_l2_range(rhs_g, rhs_h, &prng) < 1e-14);

    // 3. Stock GPU hyper_dg_cu fallback path (disable fast hook temporarily)
    gkyl_hyper_dg_set_fast_cu(up_d->hyperdg, NULL);
    gkyl_array_clear(cfl_d, 0.0);
    gkyl_dg_updater_diffusion_gyrokinetic_advance(up_d, &prng, fin_d, cfl_d, rhs_fb);
    gkyl_array_copy(rhs_g, rhs_fb);
    const double val_fb = ((const double *)gkyl_array_cfetch(rhs_g, lin_c))[0];
    TEST_CHECK(fabs(val_fb - cases[ci].expected_rhs0) < 1e-14);
    TEST_MSG("singleton GPU-fallback %s: got %.15g expected %.15g", cases[ci].label, val_fb,
      cases[ci].expected_rhs0);
    TEST_CHECK(rel_l2_range(rhs_g, rhs_h, &prng) < 1e-14);

    // NULL update_range no-op on both fast and fallback paths.
    gkyl_array_clear(rhs_d, 42.5);
    gkyl_hyper_dg_set_fast_cu(up_d->hyperdg, gkyl_dg_diffusion_gyrokinetic_try_fast_cu);
    gkyl_dg_updater_diffusion_gyrokinetic_advance(up_d, NULL, fin_d, cfl_d, rhs_d);
    gkyl_array_copy(rhs_g, rhs_d);
    TEST_CHECK(((const double *)gkyl_array_cfetch(rhs_g, lin_c))[0] == 42.5);

    gkyl_dg_updater_diffusion_gyrokinetic_release(up_h);
    gkyl_dg_updater_diffusion_gyrokinetic_release(up_d);
  }

  // Higher-mode both-zero-flux singleton exact checks (R3-M1):
  // fIn = (4, 1, 0, ...), D = 1, dx = 2, zf_lo = zf_up = true:
  // canonical inclusion-exclusion gives rhs[0] = 0 and rhs[1] = -2 (p=1) or -2.5 (p=2)
  // for BOTH constant and variable coefficient implementations, and preserves nonzero initial rhs.
  const int p_orders[2] = {1, 2};
  const double exp_rhs1[2] = {-2.0, -2.5};
  for (int pi = 0; pi < 2; ++pi) {
    const int po = p_orders[pi];
    struct gkyl_basis cb_p, pb_p;
    gkyl_cart_modal_serendip(&cb_p, 1, po);
    if (po == 1) {
      gkyl_cart_modal_gkhybrid(&pb_p, 1, 1);
    } else {
      gkyl_cart_modal_serendip(&pb_p, 2, po);
    }
    for (int is_const = 1; is_const >= 0; --is_const) {
      struct gkyl_array *c_h = mkarr(false, cb_p.num_basis, crng_ext.volume);
      struct gkyl_array *j_h = mkarr(false, cb_p.num_basis, crng_ext.volume);
      struct gkyl_array *c_d = mkarr(true, cb_p.num_basis, crng_ext.volume);
      struct gkyl_array *j_d = mkarr(true, cb_p.num_basis, crng_ext.volume);
      gkyl_array_clear(c_h, 0.0);
      gkyl_array_clear(j_h, 0.0);
      const double scale = is_const ? 1.0 : sqrt(2.0);
      for (long i = 0; i < crng_ext.volume; ++i) {
        ((double *)gkyl_array_fetch(c_h, i))[0] = scale;
        ((double *)gkyl_array_fetch(j_h, i))[0] = scale;
      }
      gkyl_array_copy(c_d, c_h);
      gkyl_array_copy(j_d, j_h);

      struct gkyl_array *f_h = mkarr(false, pb_p.num_basis, prng_ext.volume);
      struct gkyl_array *f_d = mkarr(true, pb_p.num_basis, prng_ext.volume);
      gkyl_array_clear(f_h, 0.0);
      // Put distinct nonzero values in ghost cells to verify zero ghost pollution too.
      ((double *)gkyl_array_fetch(f_h, gkyl_range_idx(&prng_ext, idx_l)))[0] = 13.0;
      ((double *)gkyl_array_fetch(f_h, gkyl_range_idx(&prng_ext, idx_r)))[0] = 29.0;
      double *fc_p = (double *)gkyl_array_fetch(f_h, gkyl_range_idx(&prng_ext, idx_c));
      fc_p[0] = 4.0;
      fc_p[1] = 1.0;
      gkyl_array_copy(f_d, f_h);

      struct gkyl_array *rh_h = mkarr(false, pb_p.num_basis, prng_ext.volume);
      struct gkyl_array *rh_d = mkarr(true, pb_p.num_basis, prng_ext.volume);
      struct gkyl_array *rh_fb = mkarr(true, pb_p.num_basis, prng_ext.volume);
      struct gkyl_array *rh_g = mkarr(false, pb_p.num_basis, prng_ext.volume);
      struct gkyl_array *cf_h = mkarr(false, 1, prng_ext.volume);
      struct gkyl_array *cf_d = mkarr(true, 1, prng_ext.volume);

      bool zf_both[2 * GKYL_MAX_DIM] = {false};
      zf_both[0] = true;
      zf_both[2] = true;
      struct gkyl_dg_updater_diffusion_gyrokinetic *u_h =
        gkyl_dg_updater_diffusion_gyrokinetic_new(
          &pgrid, &pb_p, &cb_p, is_const != 0, NULL, 2, &crng_ext, zf_both, c_h, j_h, false
        );
      struct gkyl_dg_updater_diffusion_gyrokinetic *u_d =
        gkyl_dg_updater_diffusion_gyrokinetic_new(
          &pgrid, &pb_p, &cb_p, is_const != 0, NULL, 2, &crng_ext, zf_both, c_d, j_d, true
        );
      TEST_CHECK(gkyl_dg_diffusion_gyrokinetic_is_fast_cu(u_d->dgeqn));
      TEST_CHECK(gkyl_hyper_dg_is_fast_cu(u_d->hyperdg));

      const double init_rhs = 7.25;
      gkyl_array_clear(rh_h, init_rhs);
      gkyl_array_clear(rh_d, init_rhs);
      gkyl_array_clear(rh_fb, init_rhs);
      gkyl_array_clear(cf_h, 0.0);
      gkyl_array_clear(cf_d, 0.0);

      gkyl_dg_updater_diffusion_gyrokinetic_advance(u_h, &prng, f_h, cf_h, rh_h);
      const double *rcpu = (const double *)gkyl_array_cfetch(rh_h, lin_c);
      TEST_CHECK(fabs((rcpu[0] - init_rhs) - 0.0) < 1e-13);
      TEST_CHECK(fabs((rcpu[1] - init_rhs) - exp_rhs1[pi]) < 1e-13);
      TEST_MSG("higher-mode CPU p=%d const=%d: drhs0=%.15g drhs1=%.15g exp=%.15g", po, is_const,
        rcpu[0] - init_rhs, rcpu[1] - init_rhs, exp_rhs1[pi]);

      gkyl_dg_updater_diffusion_gyrokinetic_advance(u_d, &prng, f_d, cf_d, rh_d);
      gkyl_array_copy(rh_g, rh_d);
      const double *rfast = (const double *)gkyl_array_cfetch(rh_g, lin_c);
      TEST_CHECK(fabs((rfast[0] - init_rhs) - 0.0) < 1e-13);
      TEST_CHECK(fabs((rfast[1] - init_rhs) - exp_rhs1[pi]) < 1e-13);
      TEST_CHECK(rel_l2_range(rh_g, rh_h, &prng) < 1e-13);

      gkyl_hyper_dg_set_fast_cu(u_d->hyperdg, NULL);
      gkyl_array_clear(cf_d, 0.0);
      gkyl_dg_updater_diffusion_gyrokinetic_advance(u_d, &prng, f_d, cf_d, rh_fb);
      gkyl_array_copy(rh_g, rh_fb);
      const double *rfb = (const double *)gkyl_array_cfetch(rh_g, lin_c);
      TEST_CHECK(fabs((rfb[0] - init_rhs) - 0.0) < 1e-13);
      TEST_CHECK(fabs((rfb[1] - init_rhs) - exp_rhs1[pi]) < 1e-13);
      TEST_CHECK(rel_l2_range(rh_g, rh_h, &prng) < 1e-13);

      // Advisory A1 hardening: randomized all-mode fIn and spatially varying non-constant
      // D and J^-1 (exercising coefficient gradients, p=2 quadratic mode, and transverse modes)
      // on the same both-zero-flux singleton across CPU, fast GPU, and fallback GPU.
      for (long i = 0; i < crng_ext.volume; ++i) {
        double *cp = (double *)gkyl_array_fetch(c_h, i);
        double *jp = (double *)gkyl_array_fetch(j_h, i);
        for (int k = 0; k < cb_p.num_basis; ++k) {
          cp[k] = (k == 0 ? 1.5 : 0.23 * (double)(k + 1) * ((k % 2) ? 1.0 : -1.0));
          jp[k] = (k == 0 ? 1.2 : 0.17 * (double)(k + 1) * ((k % 2) ? -1.0 : 1.0));
        }
      }
      gkyl_array_copy(c_d, c_h);
      gkyl_array_copy(j_d, j_h);
      for (int k = 0; k < pb_p.num_basis; ++k) {
        fc_p[k] = 0.5 + 0.31 * (double)(k + 1) * ((k % 2) ? 1.0 : -1.0);
      }
      gkyl_array_copy(f_d, f_h);

      struct gkyl_dg_updater_diffusion_gyrokinetic *u2_h =
        gkyl_dg_updater_diffusion_gyrokinetic_new(
          &pgrid, &pb_p, &cb_p, is_const != 0, NULL, 2, &crng_ext, zf_both, c_h, j_h, false
        );
      struct gkyl_dg_updater_diffusion_gyrokinetic *u2_d =
        gkyl_dg_updater_diffusion_gyrokinetic_new(
          &pgrid, &pb_p, &cb_p, is_const != 0, NULL, 2, &crng_ext, zf_both, c_d, j_d, true
        );
      TEST_CHECK(gkyl_hyper_dg_is_fast_cu(u2_d->hyperdg));
      gkyl_array_clear(rh_h, init_rhs);
      gkyl_array_clear(rh_d, init_rhs);
      gkyl_array_clear(rh_fb, init_rhs);
      gkyl_array_clear(cf_h, 0.0);
      gkyl_array_clear(cf_d, 0.0);
      gkyl_dg_updater_diffusion_gyrokinetic_advance(u2_h, &prng, f_h, cf_h, rh_h);
      gkyl_dg_updater_diffusion_gyrokinetic_advance(u2_d, &prng, f_d, cf_d, rh_d);
      gkyl_array_copy(rh_g, rh_d);
      TEST_CHECK(rel_l2_range(rh_g, rh_h, &prng) < 1e-13);
      TEST_MSG("all-mode varcoeff fast vs CPU p=%d const=%d rel_l2=%.3e", po, is_const,
        rel_l2_range(rh_g, rh_h, &prng));
      gkyl_hyper_dg_set_fast_cu(u2_d->hyperdg, NULL);
      gkyl_array_clear(cf_d, 0.0);
      gkyl_dg_updater_diffusion_gyrokinetic_advance(u2_d, &prng, f_d, cf_d, rh_fb);
      gkyl_array_copy(rh_g, rh_fb);
      TEST_CHECK(rel_l2_range(rh_g, rh_h, &prng) < 1e-13);
      TEST_MSG("all-mode varcoeff fallback vs CPU p=%d const=%d rel_l2=%.3e", po, is_const,
        rel_l2_range(rh_g, rh_h, &prng));
      gkyl_dg_updater_diffusion_gyrokinetic_release(u2_h);
      gkyl_dg_updater_diffusion_gyrokinetic_release(u2_d);

      gkyl_dg_updater_diffusion_gyrokinetic_release(u_h);
      gkyl_dg_updater_diffusion_gyrokinetic_release(u_d);
      gkyl_array_release(c_h);
      gkyl_array_release(j_h);
      gkyl_array_release(c_d);
      gkyl_array_release(j_d);
      gkyl_array_release(f_h);
      gkyl_array_release(f_d);
      gkyl_array_release(rh_h);
      gkyl_array_release(rh_d);
      gkyl_array_release(rh_fb);
      gkyl_array_release(rh_g);
      gkyl_array_release(cf_h);
      gkyl_array_release(cf_d);
    }
  }

  gkyl_array_release(coeff_h);
  gkyl_array_release(jinv_h);
  gkyl_array_release(coeff_d);
  gkyl_array_release(jinv_d);
  gkyl_array_release(fin_h);
  gkyl_array_release(fin_d);
  gkyl_array_release(rhs_h);
  gkyl_array_release(rhs_d);
  gkyl_array_release(rhs_fb);
  gkyl_array_release(rhs_g);
  gkyl_array_release(cfl_h);
  gkyl_array_release(cfl_d);
}
#endif

TEST_LIST = {
  {"predicates", test_predicates},
#ifdef GKYL_HAVE_CUDA
  {"deflate_zsurf", test_deflate},
  {"prim_lbo_gyrokinetic", test_prim_lbo},
  {"dg_diffusion_gyrokinetic", test_diffusion},
  {"dg_diffusion_singleton_exact", test_diffusion_singleton_exact},
#endif
  {NULL, NULL},
};
