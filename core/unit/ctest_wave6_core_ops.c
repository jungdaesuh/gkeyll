// Wave 6 core/zero fast-path tests: dg_interpolate, nodal_ops, dg_basis_ops, dg_differentiate and
// dg_eval_at_coord_proj. Positive/negative activation probes, CPU-vs-GPU parity for every
// supported basis family/order used by the fast paths, and empty-range no-ops.

#include <acutest.h>
#include <math.h>
#include <string.h>

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_basis_ops.h>
#include <gkyl_dg_basis_ops_priv.h>
#include <gkyl_dg_differentiate.h>
#include <gkyl_dg_differentiate_priv.h>
#include <gkyl_dg_eval_at_coord_proj.h>
#include <gkyl_dg_eval_at_coord_proj_priv.h>
#include <gkyl_dg_interpolate.h>
#include <gkyl_dg_interpolate_priv.h>
#include <gkyl_nodal_ops.h>
#include <gkyl_nodal_ops_priv.h>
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
    d[i] = 0.25 * sin(0.17 * (double)(i + 1) + seed) + 0.1 * cos(0.07 * (double)i);
  }
}

static void
proj_1x(double t, const double *xn, double *fout, void *ctx)
{
  (void)t;
  (void)ctx;
  fout[0] = 1.0 + 2.0 * xn[0] + 0.3 * xn[0] * xn[0];
}

static void
proj_2x(double t, const double *xn, double *fout, void *ctx)
{
  (void)t;
  (void)ctx;
  fout[0] = 1.0 + 2.0 * xn[0] - 3.0 * xn[1] + 0.4 * xn[0] * xn[1] + 0.2 * xn[0] * xn[0];
}

static void
proj_3x(double t, const double *xn, double *fout, void *ctx)
{
  (void)t;
  (void)ctx;
  fout[0] = 1.0 + 2.0 * xn[0] - 3.0 * xn[1] + 0.5 * xn[2] + 0.4 * xn[0] * xn[1] +
            0.3 * xn[1] * xn[2] + 0.2 * xn[0] * xn[0];
}

static void
proj_4d(double t, const double *xn, double *fout, void *ctx)
{
  (void)t;
  (void)ctx;
  fout[0] = 1.0 + 0.7 * xn[0] - 0.5 * xn[1] + 0.4 * xn[2] + 0.25 * xn[2] * xn[2] -
            0.3 * xn[3] + 0.2 * xn[0] * xn[2];
}

#endif

static void
test_predicates(void)
{
#ifdef GKYL_HAVE_CUDA
  // dg_interpolate: serendipity p1/p2 1x-3x; negatives are tensor/p3/out-of-range.
  for (int nd = 1; nd <= 3; ++nd) {
    for (int p = 1; p <= 2; ++p) {
      for (int dir = 0; dir < nd; ++dir) {
        TEST_CHECK(gkyl_dg_interpolate_has_fast_cu(GKYL_BASIS_MODAL_SERENDIPITY, nd, nd, p, dir));
      }
    }
    TEST_CHECK(!gkyl_dg_interpolate_has_fast_cu(GKYL_BASIS_MODAL_TENSOR, nd, nd, 2, 0));
    TEST_CHECK(!gkyl_dg_interpolate_has_fast_cu(GKYL_BASIS_MODAL_SERENDIPITY, nd, nd, 3, 0));
    TEST_CHECK(!gkyl_dg_interpolate_has_fast_cu(GKYL_BASIS_MODAL_SERENDIPITY, nd, nd, 2, nd));
  }

  // nodal_ops: ser p1/p2, gkhyb p1, and hyb p1 (3x2v hyb p1 excluded from n2m due to 208 B sm_120
  // register spill, kept on m2n and m2n_deflated where stack/spill are 0 B).
  int ser_nb[3][3] = {{2, 3, 0}, {4, 8, 0}, {8, 20, 0}};
  for (int nd = 1; nd <= 3; ++nd) {
    for (int p = 1; p <= 2; ++p) {
      TEST_CHECK(gkyl_nodal_ops_n2m_has_fast_cu(
        GKYL_BASIS_MODAL_SERENDIPITY, nd, p, ser_nb[nd - 1][p - 1]
      ));
      TEST_CHECK(gkyl_nodal_ops_m2n_has_fast_cu(
        GKYL_BASIS_MODAL_SERENDIPITY, nd, p, ser_nb[nd - 1][p - 1]
      ));
      TEST_CHECK(gkyl_nodal_ops_m2n_deflated_has_fast_cu(
        GKYL_BASIS_MODAL_SERENDIPITY, nd, p, ser_nb[nd - 1][p - 1]
      ));
    }
    TEST_CHECK(!gkyl_nodal_ops_n2m_has_fast_cu(GKYL_BASIS_MODAL_SERENDIPITY, nd, 0, 1));
    TEST_CHECK(!gkyl_nodal_ops_n2m_has_fast_cu(GKYL_BASIS_MODAL_SERENDIPITY, nd, 3, 4));
    TEST_CHECK(!gkyl_nodal_ops_n2m_has_fast_cu(GKYL_BASIS_MODAL_TENSOR, nd, 1, 1 << nd));
  }
  TEST_CHECK(gkyl_nodal_ops_n2m_has_fast_cu(GKYL_BASIS_MODAL_GKHYBRID, 2, 1, 6));
  TEST_CHECK(gkyl_nodal_ops_n2m_has_fast_cu(GKYL_BASIS_MODAL_GKHYBRID, 5, 1, 48));
  TEST_CHECK(gkyl_nodal_ops_n2m_has_fast_cu(GKYL_BASIS_MODAL_HYBRID, 4, 1, 36));
  TEST_CHECK(!gkyl_nodal_ops_n2m_has_fast_cu(GKYL_BASIS_MODAL_HYBRID, 5, 1, 72));
  TEST_CHECK(gkyl_nodal_ops_m2n_has_fast_cu(GKYL_BASIS_MODAL_GKHYBRID, 2, 1, 6));
  TEST_CHECK(gkyl_nodal_ops_m2n_has_fast_cu(GKYL_BASIS_MODAL_GKHYBRID, 5, 1, 48));
  TEST_CHECK(gkyl_nodal_ops_m2n_has_fast_cu(GKYL_BASIS_MODAL_HYBRID, 4, 1, 36));
  TEST_CHECK(gkyl_nodal_ops_m2n_has_fast_cu(GKYL_BASIS_MODAL_HYBRID, 5, 1, 72));
  TEST_CHECK(gkyl_nodal_ops_m2n_deflated_has_fast_cu(GKYL_BASIS_MODAL_HYBRID, 5, 1, 72));
  TEST_CHECK(!gkyl_nodal_ops_m2n_has_fast_cu(GKYL_BASIS_MODAL_HYBRID, 4, 1, 32));

  // dg_basis_ops: ser p0/p1/p2 and gkhyb p1; negatives tensor, p3.
  for (int nd = 1; nd <= 3; ++nd) {
    int nb[3] = {1, 1 << nd, nd == 1 ? 3 : (nd == 2 ? 8 : 20)};
    for (int p = 0; p <= 2; ++p) {
      TEST_CHECK(gkyl_dg_basis_ops_eval_array_at_coord_comp_has_fast_cu(
        GKYL_BASIS_MODAL_SERENDIPITY, nd, p, nb[p]
      ));
    }
    TEST_CHECK(!gkyl_dg_basis_ops_eval_array_at_coord_comp_has_fast_cu(
      GKYL_BASIS_MODAL_TENSOR, nd, 1, 1 << nd
    ));
  }
  TEST_CHECK(gkyl_dg_basis_ops_eval_array_at_coord_comp_has_fast_cu(
    GKYL_BASIS_MODAL_GKHYBRID, 2, 1, 6
  ));
  TEST_CHECK(gkyl_dg_basis_ops_eval_array_at_coord_comp_has_fast_cu(
    GKYL_BASIS_MODAL_GKHYBRID, 5, 1, 48
  ));

  // dg_differentiate: ser 1x/2x p1,p2 and 3x p1; negatives 3x p2/tensor.
  for (int nd = 1; nd <= 2; ++nd) {
    for (int p = 1; p <= 2; ++p) {
      for (int dir = 0; dir < nd; ++dir) {
        TEST_CHECK(gkyl_dg_differentiate_has_fast_cu(
          GKYL_BASIS_MODAL_SERENDIPITY, nd, p, dir, 1
        ));
        TEST_CHECK(gkyl_dg_differentiate_has_fast_cu(
          GKYL_BASIS_MODAL_SERENDIPITY, nd, p, dir, 2
        ));
      }
    }
  }
  for (int dir = 0; dir < 3; ++dir) {
    TEST_CHECK(gkyl_dg_differentiate_has_fast_cu(GKYL_BASIS_MODAL_SERENDIPITY, 3, 1, dir, 1));
    TEST_CHECK(gkyl_dg_differentiate_has_fast_cu(GKYL_BASIS_MODAL_SERENDIPITY, 3, 1, dir, 2));
  }
  TEST_CHECK(!gkyl_dg_differentiate_has_fast_cu(GKYL_BASIS_MODAL_SERENDIPITY, 3, 2, 0, 1));
  TEST_CHECK(!gkyl_dg_differentiate_has_fast_cu(GKYL_BASIS_MODAL_TENSOR, 2, 1, 0, 1));

  // dg_eval_at_coord_proj: ser p1/p2 masks and gkhyb p1; negatives p0/tensor/duplicate dirs.
  int dirs0[] = {0};
  int dirs01[] = {0, 1};
  int dirs02[] = {0, 2};
  int dup[] = {0, 0};
  TEST_CHECK(gkyl_dg_eval_at_coord_proj_has_fast_cu(
    GKYL_BASIS_MODAL_SERENDIPITY, 1, 2, 3, 1, dirs0
  ));
  TEST_CHECK(gkyl_dg_eval_at_coord_proj_has_fast_cu(
    GKYL_BASIS_MODAL_SERENDIPITY, 2, 2, 8, 1, dirs0
  ));
  TEST_CHECK(gkyl_dg_eval_at_coord_proj_has_fast_cu(
    GKYL_BASIS_MODAL_SERENDIPITY, 2, 2, 8, 2, dirs01
  ));
  TEST_CHECK(gkyl_dg_eval_at_coord_proj_has_fast_cu(
    GKYL_BASIS_MODAL_SERENDIPITY, 3, 2, 20, 2, dirs02
  ));
  TEST_CHECK(gkyl_dg_eval_at_coord_proj_has_fast_cu(
    GKYL_BASIS_MODAL_GKHYBRID, 4, 1, 24, 2, dirs01
  ));
  TEST_CHECK(gkyl_dg_eval_at_coord_proj_has_fast_cu(
    GKYL_BASIS_MODAL_GKHYBRID, 5, 1, 48, 2, dirs01
  ));
  TEST_CHECK(!gkyl_dg_eval_at_coord_proj_has_fast_cu(
    GKYL_BASIS_MODAL_SERENDIPITY, 1, 0, 1, 1, dirs0
  ));
  TEST_CHECK(!gkyl_dg_eval_at_coord_proj_has_fast_cu(
    GKYL_BASIS_MODAL_TENSOR, 2, 1, 4, 1, dirs0
  ));
  TEST_CHECK(!gkyl_dg_eval_at_coord_proj_has_fast_cu(
    GKYL_BASIS_MODAL_SERENDIPITY, 2, 1, 4, 2, dup
  ));
#else
  // CPU-only build sanity check: private headers compile cleanly with zero CUDA symbols.
  struct gkyl_basis b;
  gkyl_cart_modal_serendip(&b, 2, 2);
  TEST_CHECK(b.num_basis == 8);
#endif
}

#ifdef GKYL_HAVE_CUDA
static void
test_interpolate_p2(void)
{
  // 1D refinement and coarsening.
  for (int refine = 1; refine >= 0; --refine) {
    double lower[] = {0.0}, upper[] = {1.0};
    int cells_do[] = {refine ? 4 : 6}, cells_tar[] = {refine ? 8 : 4};
    struct gkyl_rect_grid gdo, gtar;
    gkyl_rect_grid_init(&gdo, 1, lower, upper, cells_do);
    gkyl_rect_grid_init(&gtar, 1, lower, upper, cells_tar);

    struct gkyl_range rdo, rdo_ext, rtar, rtar_ext;
    int ghost[] = {0};
    gkyl_create_grid_ranges(&gdo, ghost, &rdo_ext, &rdo);
    gkyl_create_grid_ranges(&gtar, ghost, &rtar_ext, &rtar);

    struct gkyl_basis basis;
    gkyl_cart_modal_serendip(&basis, 1, 2);

    struct gkyl_dg_interpolate *up_h =
      gkyl_dg_interpolate_new(1, &basis, &gdo, &gtar, &rdo, &rtar, ghost, false);
    struct gkyl_dg_interpolate *up_d =
      gkyl_dg_interpolate_new(1, &basis, &gdo, &gtar, &rdo, &rtar, ghost, true);

    struct gkyl_array *fdo = mkarr(false, basis.num_basis, rdo_ext.volume);
    struct gkyl_array *fdo_d = mkarr(true, basis.num_basis, rdo_ext.volume);
    struct gkyl_array *ftar_h = mkarr(false, basis.num_basis, rtar_ext.volume);
    struct gkyl_array *ftar_d = mkarr(true, basis.num_basis, rtar_ext.volume);
    struct gkyl_array *ftar_g = mkarr(false, basis.num_basis, rtar_ext.volume);
    gkyl_proj_on_basis *proj = gkyl_proj_on_basis_new(&gdo, &basis, 3, 1, proj_1x, NULL);
    gkyl_proj_on_basis_advance(proj, 0.0, &rdo, fdo);
    gkyl_array_copy(fdo_d, fdo);

    gkyl_dg_interpolate_advance(up_h, fdo, ftar_h);
    gkyl_dg_interpolate_advance(up_d, fdo_d, ftar_d);
    gkyl_array_copy(ftar_g, ftar_d);
    const double err = rel_l2_range(ftar_g, ftar_h, &rtar);
    TEST_CHECK(err < 1e-12);
    TEST_MSG("interp 1x p2 %s err=%.3e", refine ? "refine" : "coarsen", err);

    // Empty donor range: clean no-op, target untouched.
    struct gkyl_range empty_do = rdo;
    empty_do.volume = 0;
    gkyl_array_clear(ftar_d, 77.0);
    gkyl_dg_interpolate_advance_1x_cu(up_d, &empty_do, &rtar, fdo_d, ftar_d);
    gkyl_array_copy(ftar_g, ftar_d);
    for (size_t i = 0; i < ftar_g->size * ftar_g->ncomp; ++i) {
      TEST_CHECK(((double *)ftar_g->data)[i] == 77.0);
    }

    gkyl_dg_interpolate_release(up_h);
    gkyl_dg_interpolate_release(up_d);
    gkyl_proj_on_basis_release(proj);
    gkyl_array_release(fdo);
    gkyl_array_release(fdo_d);
    gkyl_array_release(ftar_h);
    gkyl_array_release(ftar_d);
    gkyl_array_release(ftar_g);
  }

  // 2D p2 in the second direction.
  {
    double lower[] = {0.0, 0.0}, upper[] = {1.0, 1.0};
    int cells_do[] = {4, 3}, cells_tar[] = {4, 6};
    struct gkyl_rect_grid gdo, gtar;
    gkyl_rect_grid_init(&gdo, 2, lower, upper, cells_do);
    gkyl_rect_grid_init(&gtar, 2, lower, upper, cells_tar);
    struct gkyl_range rdo, rdo_ext, rtar, rtar_ext;
    int ghost[] = {0, 0};
    gkyl_create_grid_ranges(&gdo, ghost, &rdo_ext, &rdo);
    gkyl_create_grid_ranges(&gtar, ghost, &rtar_ext, &rtar);
    struct gkyl_basis basis;
    gkyl_cart_modal_serendip(&basis, 2, 2);
    struct gkyl_dg_interpolate *up_h =
      gkyl_dg_interpolate_new(2, &basis, &gdo, &gtar, &rdo, &rtar, ghost, false);
    struct gkyl_dg_interpolate *up_d =
      gkyl_dg_interpolate_new(2, &basis, &gdo, &gtar, &rdo, &rtar, ghost, true);
    struct gkyl_array *fdo = mkarr(false, basis.num_basis, rdo_ext.volume);
    struct gkyl_array *fdo_d = mkarr(true, basis.num_basis, rdo_ext.volume);
    struct gkyl_array *ftar_h = mkarr(false, basis.num_basis, rtar_ext.volume);
    struct gkyl_array *ftar_d = mkarr(true, basis.num_basis, rtar_ext.volume);
    struct gkyl_array *ftar_g = mkarr(false, basis.num_basis, rtar_ext.volume);
    gkyl_proj_on_basis *proj = gkyl_proj_on_basis_new(&gdo, &basis, 3, 1, proj_2x, NULL);
    gkyl_proj_on_basis_advance(proj, 0.0, &rdo, fdo);
    gkyl_array_copy(fdo_d, fdo);
    gkyl_dg_interpolate_advance(up_h, fdo, ftar_h);
    gkyl_dg_interpolate_advance(up_d, fdo_d, ftar_d);
    gkyl_array_copy(ftar_g, ftar_d);
    const double err = rel_l2_range(ftar_g, ftar_h, &rtar);
    TEST_CHECK(err < 1e-12);
    TEST_MSG("interp 2x p2 y err=%.3e", err);
    gkyl_dg_interpolate_release(up_h);
    gkyl_dg_interpolate_release(up_d);
    gkyl_proj_on_basis_release(proj);
    gkyl_array_release(fdo);
    gkyl_array_release(fdo_d);
    gkyl_array_release(ftar_h);
    gkyl_array_release(ftar_d);
    gkyl_array_release(ftar_g);
  }

  // 3D p2 in the third direction.
  {
    double lower[] = {0.0, 0.0, 0.0}, upper[] = {1.0, 1.0, 1.0};
    int cells_do[] = {2, 2, 3}, cells_tar[] = {2, 2, 5};
    struct gkyl_rect_grid gdo, gtar;
    gkyl_rect_grid_init(&gdo, 3, lower, upper, cells_do);
    gkyl_rect_grid_init(&gtar, 3, lower, upper, cells_tar);
    struct gkyl_range rdo, rdo_ext, rtar, rtar_ext;
    int ghost[] = {0, 0, 0};
    gkyl_create_grid_ranges(&gdo, ghost, &rdo_ext, &rdo);
    gkyl_create_grid_ranges(&gtar, ghost, &rtar_ext, &rtar);
    struct gkyl_basis basis;
    gkyl_cart_modal_serendip(&basis, 3, 2);
    struct gkyl_dg_interpolate *up_h =
      gkyl_dg_interpolate_new(3, &basis, &gdo, &gtar, &rdo, &rtar, ghost, false);
    struct gkyl_dg_interpolate *up_d =
      gkyl_dg_interpolate_new(3, &basis, &gdo, &gtar, &rdo, &rtar, ghost, true);
    struct gkyl_array *fdo = mkarr(false, basis.num_basis, rdo_ext.volume);
    struct gkyl_array *fdo_d = mkarr(true, basis.num_basis, rdo_ext.volume);
    struct gkyl_array *ftar_h = mkarr(false, basis.num_basis, rtar_ext.volume);
    struct gkyl_array *ftar_d = mkarr(true, basis.num_basis, rtar_ext.volume);
    struct gkyl_array *ftar_g = mkarr(false, basis.num_basis, rtar_ext.volume);
    gkyl_proj_on_basis *proj = gkyl_proj_on_basis_new(&gdo, &basis, 3, 1, proj_3x, NULL);
    gkyl_proj_on_basis_advance(proj, 0.0, &rdo, fdo);
    gkyl_array_copy(fdo_d, fdo);
    gkyl_dg_interpolate_advance(up_h, fdo, ftar_h);
    gkyl_dg_interpolate_advance(up_d, fdo_d, ftar_d);
    gkyl_array_copy(ftar_g, ftar_d);
    const double err = rel_l2_range(ftar_g, ftar_h, &rtar);
    TEST_CHECK(err < 1e-12);
    TEST_MSG("interp 3x p2 z err=%.3e", err);
    gkyl_dg_interpolate_release(up_h);
    gkyl_dg_interpolate_release(up_d);
    gkyl_proj_on_basis_release(proj);
    gkyl_array_release(fdo);
    gkyl_array_release(fdo_d);
    gkyl_array_release(ftar_h);
    gkyl_array_release(ftar_d);
    gkyl_array_release(ftar_g);
  }
}

static void
test_nodal_ops(void)
{
  // 2D serendipity p1 m2n and n2m via public entry points.
  {
    double lower[] = {0.0, 0.0}, upper[] = {1.0, 1.0};
    int cells[] = {3, 4};
    struct gkyl_rect_grid grid;
    gkyl_rect_grid_init(&grid, 2, lower, upper, cells);
    struct gkyl_range local, local_ext;
    int ghost[] = {1, 1};
    gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);
    struct gkyl_basis basis;
    gkyl_cart_modal_serendip(&basis, 2, 1);
    struct gkyl_basis *basis_d = gkyl_cart_modal_serendip_cu_dev_new(2, 1);

    int nodes[2] = {cells[0] + 1, cells[1] + 1};
    struct gkyl_range nrange;
    gkyl_range_init_from_shape(&nrange, 2, nodes);

    struct gkyl_nodal_ops *n2m_h = gkyl_nodal_ops_new(&basis, &grid, false);
    struct gkyl_nodal_ops *n2m_d = gkyl_nodal_ops_new(&basis, &grid, true);

    struct gkyl_array *modal_h = mkarr(false, basis.num_basis, local_ext.volume);
    struct gkyl_array *modal_d = mkarr(true, basis.num_basis, local_ext.volume);
    struct gkyl_array *modal_g = mkarr(false, basis.num_basis, local_ext.volume);
    struct gkyl_array *nodal_h = mkarr(false, 1, nrange.volume);
    struct gkyl_array *nodal_d = mkarr(true, 1, nrange.volume);
    struct gkyl_array *nodal_g = mkarr(false, 1, nrange.volume);
    fill_seq(modal_h, 0.2);
    gkyl_array_copy(modal_d, modal_h);
    gkyl_array_clear(nodal_h, 0.0);
    gkyl_array_clear(nodal_d, 0.0);

    gkyl_nodal_ops_m2n(n2m_h, &basis, &grid, &nrange, &local, 1, nodal_h, modal_h, false);
    gkyl_nodal_ops_m2n(n2m_d, basis_d, &grid, &nrange, &local, 1, nodal_d, modal_d, false);
    gkyl_array_copy(nodal_g, nodal_d);
    double err = rel_l2_range(nodal_g, nodal_h, &nrange);
    TEST_CHECK(err < 1e-12);
    TEST_MSG("nodal m2n 2x p1 err=%.3e", err);

    fill_seq(nodal_h, 0.6);
    gkyl_array_copy(nodal_d, nodal_h);
    gkyl_array_clear(modal_h, 0.0);
    gkyl_array_clear(modal_d, 0.0);
    gkyl_nodal_ops_n2m(n2m_h, &basis, &grid, &nrange, &local, 1, nodal_h, modal_h, false);
    gkyl_nodal_ops_n2m(n2m_d, basis_d, &grid, &nrange, &local, 1, nodal_d, modal_d, false);
    gkyl_array_copy(modal_g, modal_d);
    err = rel_l2_range(modal_g, modal_h, &local);
    TEST_CHECK(err < 1e-12);
    TEST_MSG("nodal n2m 2x p1 err=%.3e", err);

    gkyl_nodal_ops_release(n2m_h);
    gkyl_nodal_ops_release(n2m_d);
    gkyl_cart_modal_basis_release_cu(basis_d);
    gkyl_array_release(modal_h);
    gkyl_array_release(modal_d);
    gkyl_array_release(modal_g);
    gkyl_array_release(nodal_h);
    gkyl_array_release(nodal_d);
    gkyl_array_release(nodal_g);
  }

  // 2D serendipity p2 m2n (direct _cu path; stock nodal_ops.c asserts p!=2 on GPU wrapper) and
  // n2m (public entry point).
  {
    double lower[] = {0.0, 0.0}, upper[] = {1.0, 1.0};
    int cells[] = {3, 4};
    struct gkyl_rect_grid grid;
    gkyl_rect_grid_init(&grid, 2, lower, upper, cells);
    struct gkyl_range local, local_ext;
    int ghost[] = {1, 1};
    gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);
    struct gkyl_basis basis;
    gkyl_cart_modal_serendip(&basis, 2, 2);
    struct gkyl_basis *basis_d = gkyl_cart_modal_serendip_cu_dev_new(2, 2);

    int nodes[2] = {2 * cells[0] + 1, 2 * cells[1] + 1};
    struct gkyl_range nrange;
    gkyl_range_init_from_shape(&nrange, 2, nodes);

    struct gkyl_nodal_ops *n2m_h = gkyl_nodal_ops_new(&basis, &grid, false);
    struct gkyl_nodal_ops *n2m_d = gkyl_nodal_ops_new(&basis, &grid, true);

    struct gkyl_array *modal_h = mkarr(false, basis.num_basis, local_ext.volume);
    struct gkyl_array *modal_d = mkarr(true, basis.num_basis, local_ext.volume);
    struct gkyl_array *modal_g = mkarr(false, basis.num_basis, local_ext.volume);
    struct gkyl_array *nodal_h = mkarr(false, 1, nrange.volume);
    struct gkyl_array *nodal_d = mkarr(true, 1, nrange.volume);
    struct gkyl_array *nodal_g = mkarr(false, 1, nrange.volume);
    fill_seq(modal_h, 0.3);
    gkyl_array_copy(modal_d, modal_h);
    gkyl_array_clear(nodal_h, 0.0);
    gkyl_array_clear(nodal_d, 0.0);

    gkyl_nodal_ops_m2n(n2m_h, &basis, &grid, &nrange, &local, 1, nodal_h, modal_h, false);
    gkyl_nodal_ops_m2n_cu(n2m_d, basis_d, &grid, &nrange, &local, 1, nodal_d, modal_d);
    gkyl_array_copy(nodal_g, nodal_d);
    double err = rel_l2_range(nodal_g, nodal_h, &nrange);
    TEST_CHECK(err < 1e-12);
    TEST_MSG("nodal m2n 2x p2 err=%.3e", err);

    fill_seq(nodal_h, 0.7);
    gkyl_array_copy(nodal_d, nodal_h);
    gkyl_array_clear(modal_h, 0.0);
    gkyl_array_clear(modal_d, 0.0);
    gkyl_nodal_ops_n2m(n2m_h, &basis, &grid, &nrange, &local, 1, nodal_h, modal_h, false);
    gkyl_nodal_ops_n2m(n2m_d, basis_d, &grid, &nrange, &local, 1, nodal_d, modal_d, false);
    gkyl_array_copy(modal_g, modal_d);
    err = rel_l2_range(modal_g, modal_h, &local);
    TEST_CHECK(err < 1e-12);
    TEST_MSG("nodal n2m 2x p2 err=%.3e", err);

    // Empty update range: no-op and no output write.
    struct gkyl_range empty = local;
    empty.volume = 0;
    gkyl_array_clear(nodal_d, 42.0);
    gkyl_nodal_ops_m2n_cu(n2m_d, basis_d, &grid, &nrange, &empty, 1, nodal_d, modal_d);
    gkyl_array_copy(nodal_g, nodal_d);
    for (size_t i = 0; i < nodal_g->size * nodal_g->ncomp; ++i) {
      TEST_CHECK(((double *)nodal_g->data)[i] == 42.0);
    }

    gkyl_nodal_ops_release(n2m_h);
    gkyl_nodal_ops_release(n2m_d);
    gkyl_cart_modal_basis_release_cu(basis_d);
    gkyl_array_release(modal_h);
    gkyl_array_release(modal_d);
    gkyl_array_release(modal_g);
    gkyl_array_release(nodal_h);
    gkyl_array_release(nodal_d);
    gkyl_array_release(nodal_g);
  }

  // 2D -> 1D deflated m2n p1 via public entry point (CPU vs GPU).
  {
    double dlower[] = {0.0}, dupper[] = {1.0};
    int dcells[] = {3};
    struct gkyl_rect_grid dgrid;
    gkyl_rect_grid_init(&dgrid, 1, dlower, dupper, dcells);
    struct gkyl_range dlocal, dlocal_ext;
    int dghost[] = {1};
    gkyl_create_grid_ranges(&dgrid, dghost, &dlocal_ext, &dlocal);
    struct gkyl_basis dbasis;
    gkyl_cart_modal_serendip(&dbasis, 1, 1);
    struct gkyl_basis *dbasis_d = gkyl_cart_modal_serendip_cu_dev_new(1, 1);

    int nodes[2] = {dcells[0] + 1, 5};
    int dnodes[1] = {dcells[0] + 1};
    struct gkyl_range nrange, dnrange;
    gkyl_range_init_from_shape(&nrange, 2, nodes);
    gkyl_range_init_from_shape(&dnrange, 1, dnodes);

    struct gkyl_nodal_ops *n2m_h = gkyl_nodal_ops_new(&dbasis, &dgrid, false);
    struct gkyl_nodal_ops *n2m_d = gkyl_nodal_ops_new(&dbasis, &dgrid, true);
    struct gkyl_array *dmodal_h = mkarr(false, dbasis.num_basis, dlocal_ext.volume);
    struct gkyl_array *dmodal_d = mkarr(true, dbasis.num_basis, dlocal_ext.volume);
    struct gkyl_array *nodal_h = mkarr(false, 1, nrange.volume);
    struct gkyl_array *nodal_d = mkarr(true, 1, nrange.volume);
    struct gkyl_array *nodal_g = mkarr(false, 1, nrange.volume);
    fill_seq(dmodal_h, 0.45);
    gkyl_array_copy(dmodal_d, dmodal_h);
    gkyl_array_clear(nodal_h, 0.0);
    gkyl_array_clear(nodal_d, 0.0);

    gkyl_nodal_ops_m2n_deflated(
      n2m_h, &dbasis, &dgrid, &nrange, &dnrange, &dlocal, 1, nodal_h, dmodal_h, 2
    );
    gkyl_nodal_ops_m2n_deflated(
      n2m_d, dbasis_d, &dgrid, &nrange, &dnrange, &dlocal, 1, nodal_d, dmodal_d, 2
    );
    gkyl_array_copy(nodal_g, nodal_d);
    const double err = rel_l2_range(nodal_g, nodal_h, &nrange);
    TEST_CHECK(err < 1e-12);
    TEST_MSG("nodal m2n_deflated p1 err=%.3e", err);

    gkyl_nodal_ops_release(n2m_h);
    gkyl_nodal_ops_release(n2m_d);
    gkyl_cart_modal_basis_release_cu(dbasis_d);
    gkyl_array_release(dmodal_h);
    gkyl_array_release(dmodal_d);
    gkyl_array_release(nodal_h);
    gkyl_array_release(nodal_d);
    gkyl_array_release(nodal_g);
  }

  // 2D -> 1D deflated m2n p2: verify GPU fast path against 1D CPU m2n on the target slice
  // (stock CPU gkyl_nodal_ops_m2n_deflated only implements p=1 indexing).
  {
    double dlower[] = {0.0}, dupper[] = {1.0};
    int dcells[] = {3};
    struct gkyl_rect_grid dgrid;
    gkyl_rect_grid_init(&dgrid, 1, dlower, dupper, dcells);
    struct gkyl_range dlocal, dlocal_ext;
    int dghost[] = {1};
    gkyl_create_grid_ranges(&dgrid, dghost, &dlocal_ext, &dlocal);
    struct gkyl_basis dbasis;
    gkyl_cart_modal_serendip(&dbasis, 1, 2);
    struct gkyl_basis *dbasis_d = gkyl_cart_modal_serendip_cu_dev_new(1, 2);

    int nodes[2] = {2 * dcells[0] + 1, 5};
    int dnodes[1] = {2 * dcells[0] + 1};
    struct gkyl_range nrange, dnrange;
    gkyl_range_init_from_shape(&nrange, 2, nodes);
    gkyl_range_init_from_shape(&dnrange, 1, dnodes);

    struct gkyl_nodal_ops *n2m_h = gkyl_nodal_ops_new(&dbasis, &dgrid, false);
    struct gkyl_nodal_ops *n2m_d = gkyl_nodal_ops_new(&dbasis, &dgrid, true);
    struct gkyl_array *dmodal_h = mkarr(false, dbasis.num_basis, dlocal_ext.volume);
    struct gkyl_array *dmodal_d = mkarr(true, dbasis.num_basis, dlocal_ext.volume);
    struct gkyl_array *dnodal_ref = mkarr(false, 1, dnrange.volume);
    struct gkyl_array *nodal_d = mkarr(true, 1, nrange.volume);
    struct gkyl_array *nodal_g = mkarr(false, 1, nrange.volume);
    fill_seq(dmodal_h, 0.5);
    gkyl_array_copy(dmodal_d, dmodal_h);
    gkyl_array_clear(dnodal_ref, 0.0);
    gkyl_array_clear(nodal_d, 0.0);

    const int extra_idx = 2;
    gkyl_nodal_ops_m2n(n2m_h, &dbasis, &dgrid, &dnrange, &dlocal, 1, dnodal_ref, dmodal_h, false);
    gkyl_nodal_ops_m2n_deflated_cu(
      n2m_d, dbasis_d, &dgrid, &nrange, &dnrange, &dlocal, 1, nodal_d, dmodal_d, extra_idx
    );
    gkyl_array_copy(nodal_g, nodal_d);

    double max_err = 0.0;
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &nrange);
    while (gkyl_range_iter_next(&iter)) {
      const long l2d = gkyl_range_idx(&nrange, iter.idx);
      const double got = ((const double *)gkyl_array_cfetch(nodal_g, l2d))[0];
      double expect = 0.0;
      if (iter.idx[1] == extra_idx) {
        int i1d[1] = {iter.idx[0]};
        const long l1d = gkyl_range_idx(&dnrange, i1d);
        expect = ((const double *)gkyl_array_cfetch(dnodal_ref, l1d))[0];
      }
      const double d = fabs(got - expect);
      if (d > max_err) {
        max_err = d;
      }
    }
    TEST_CHECK(max_err < 1e-12);
    TEST_MSG("nodal m2n_deflated p2 max_err=%.3e", max_err);

    gkyl_nodal_ops_release(n2m_h);
    gkyl_nodal_ops_release(n2m_d);
    gkyl_cart_modal_basis_release_cu(dbasis_d);
    gkyl_array_release(dmodal_h);
    gkyl_array_release(dmodal_d);
    gkyl_array_release(dnodal_ref);
    gkyl_array_release(nodal_d);
    gkyl_array_release(nodal_g);
  }
}

static void
test_basis_ops(void)
{
  // serendipity p2 2D and gkhyb 1x1v p1.
  for (int gk = 0; gk <= 1; ++gk) {
    int ndim = 2;
    double lower[] = {0.0, 0.0}, upper[] = {1.0, 1.0};
    int cells[] = {3, 4};
    struct gkyl_rect_grid grid;
    gkyl_rect_grid_init(&grid, ndim, lower, upper, cells);
    struct gkyl_range local, local_ext;
    int ghost[] = {1, 1};
    gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);
    struct gkyl_basis basis;
    if (gk) {
      gkyl_cart_modal_gkhybrid(&basis, 1, 1);
    } else {
      gkyl_cart_modal_serendip(&basis, 2, 2);
    }
    struct gkyl_array *arr = mkarr(false, basis.num_basis, local_ext.volume);
    struct gkyl_array *arr_d = mkarr(true, basis.num_basis, local_ext.volume);
    fill_seq(arr, 0.4);
    gkyl_array_copy(arr_d, arr);

    double coord_ho[] = {0.4, 0.6};
    double *coord = (double *)gkyl_cu_malloc(ndim * sizeof(double));
    double *out_d = (double *)gkyl_cu_malloc(sizeof(double));
    gkyl_cu_memcpy(coord, coord_ho, ndim * sizeof(double), GKYL_CU_MEMCPY_H2D);
    struct gkyl_basis *basis_d = gk ? gkyl_cart_modal_gkhybrid_cu_dev_new(1, 1) :
                                      gkyl_cart_modal_serendip_cu_dev_new(2, 2);
    gkyl_dg_basis_ops_eval_array_at_coord_comp(arr_d, coord, basis_d, &grid, &local, out_d);
    double out_gpu = 0.0;
    gkyl_cu_memcpy(&out_gpu, out_d, sizeof(double), GKYL_CU_MEMCPY_D2H);
    double out_cpu = 0.0;
    gkyl_dg_basis_ops_eval_array_at_coord_comp(arr, coord_ho, &basis, &grid, &local, &out_cpu);
    TEST_CHECK(fabs(out_gpu - out_cpu) < 1e-12);
    TEST_MSG("basis eval gk=%d cpu=%.15e gpu=%.15e", gk, out_cpu, out_gpu);

    // Empty range: clean no-op, output untouched.
    struct gkyl_range empty = local;
    empty.volume = 0;
    double sentinel = 5.0;
    gkyl_cu_memcpy(out_d, &sentinel, sizeof(double), GKYL_CU_MEMCPY_H2D);
    gkyl_dg_basis_ops_eval_array_at_coord_comp_cu(arr_d, coord, basis_d, &grid, &empty, out_d);
    gkyl_cu_memcpy(&out_gpu, out_d, sizeof(double), GKYL_CU_MEMCPY_D2H);
    TEST_CHECK(out_gpu == sentinel);

    gkyl_cu_free(coord);
    gkyl_cu_free(out_d);
    gkyl_cart_modal_basis_release_cu(basis_d);
    gkyl_array_release(arr);
    gkyl_array_release(arr_d);
  }
}

static void
test_differentiate(void)
{
  // serendipity p2 2D dir1 order1 and p1 3D dir2 order2.
  for (int nd = 2; nd <= 3; ++nd) {
    int p = nd == 2 ? 2 : 1;
    double lower[3] = {0.0, 0.0, 0.0}, upper[3] = {1.0, 1.0, 1.0};
    int cells[3] = {3, 4, 2};
    struct gkyl_rect_grid grid;
    gkyl_rect_grid_init(&grid, nd, lower, upper, cells);
    struct gkyl_range local, local_ext;
    int ghost[3] = {1, 1, 1};
    gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);
    struct gkyl_basis basis;
    gkyl_cart_modal_serendip(&basis, nd, p);
    struct gkyl_array *inp = mkarr(false, basis.num_basis, local_ext.volume);
    struct gkyl_array *inp_d = mkarr(true, basis.num_basis, local_ext.volume);
    struct gkyl_array *out_h = mkarr(false, basis.num_basis, local_ext.volume);
    struct gkyl_array *out_d = mkarr(true, basis.num_basis, local_ext.volume);
    struct gkyl_array *out_g = mkarr(false, basis.num_basis, local_ext.volume);
    fill_seq(inp, 0.2);
    gkyl_array_copy(inp_d, inp);
    const int dir = nd - 1;
    const int order = nd == 2 ? 1 : 2;
    gkyl_dg_differentiate_op_local(&basis, dir, order, 1.0 / cells[dir], 0, out_h, 0, inp);
    gkyl_dg_differentiate_op_local(&basis, dir, order, 1.0 / cells[dir], 0, out_d, 0, inp_d);
    gkyl_array_copy(out_g, out_d);
    const double err = rel_l2_range(out_g, out_h, &local);
    TEST_CHECK(err < 1e-12);
    TEST_MSG("differentiate nd=%d p=%d dir=%d order=%d err=%.3e", nd, p, dir, order, err);

    // Range variant on a non-unit interior sub-range.
    struct gkyl_range sub, empty;
    int lo[3] = {1, 1, 1}, hi[3] = {2, 2, 2};
    gkyl_sub_range_init(&sub, &local_ext, lo, hi);
    gkyl_array_clear(out_h, 0.0);
    gkyl_array_clear(out_d, 0.0);
    gkyl_dg_differentiate_op_local_range(&basis, dir, order, 1.0 / cells[dir], 0, out_h, 0, inp, &sub);
    gkyl_dg_differentiate_op_local_range(&basis, dir, order, 1.0 / cells[dir], 0, out_d, 0, inp_d, &sub);
    gkyl_array_copy(out_g, out_d);
    const double err_sub = rel_l2_range(out_g, out_h, &sub);
    TEST_CHECK(err_sub < 1e-12);
    TEST_MSG("differentiate range nd=%d err=%.3e", nd, err_sub);

    // Empty range: untouched output.
    empty = sub;
    empty.volume = 0;
    gkyl_array_clear(out_d, 33.0);
    gkyl_dg_differentiate_op_local_range_cu(
      &basis, dir, order, 1.0 / cells[dir], 0, out_d, 0, inp_d, &empty
    );
    gkyl_array_copy(out_g, out_d);
    for (size_t i = 0; i < out_g->size * out_g->ncomp; ++i) {
      TEST_CHECK(((double *)out_g->data)[i] == 33.0);
    }

    gkyl_array_release(inp);
    gkyl_array_release(inp_d);
    gkyl_array_release(out_h);
    gkyl_array_release(out_d);
    gkyl_array_release(out_g);
  }
}

static void
test_eval_at_coord_proj(void)
{
  // 1D serendipity p2 -> scalar (exercises ND_TAR == 0 target indexing).
  {
    const int ndim_do = 1;
    double lower[] = {0.0}, upper[] = {1.0};
    int cells[] = {4};
    struct gkyl_rect_grid grid;
    gkyl_rect_grid_init(&grid, ndim_do, lower, upper, cells);
    struct gkyl_range local, local_ext;
    int ghost[] = {1};
    gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);
    struct gkyl_basis basis;
    gkyl_cart_modal_serendip(&basis, ndim_do, 2);

    struct gkyl_array *fdo = mkarr(false, basis.num_basis, local_ext.volume);
    struct gkyl_array *fdo_d = mkarr(true, basis.num_basis, local_ext.volume);
    gkyl_proj_on_basis *proj = gkyl_proj_on_basis_new(&grid, &basis, 3, 1, proj_1x, NULL);
    gkyl_proj_on_basis_advance(proj, 0.0, &local, fdo);
    gkyl_array_copy(fdo_d, fdo);

    int lo_tar[] = {1}, hi_tar[] = {1};
    struct gkyl_range tar;
    gkyl_range_init(&tar, 1, lo_tar, hi_tar);
    struct gkyl_array *ftar_h = mkarr(false, 1, tar.volume);
    struct gkyl_array *ftar_d = mkarr(true, 1, tar.volume);
    struct gkyl_array *ftar_g = mkarr(false, 1, tar.volume);

    int eval_dirs[] = {0};
    struct gkyl_dg_eval_at_coord_proj *up_h =
      gkyl_dg_eval_at_coord_proj_new(ndim_do, &basis, 1, eval_dirs, false);
    struct gkyl_dg_eval_at_coord_proj *up_d =
      gkyl_dg_eval_at_coord_proj_new(ndim_do, &basis, 1, eval_dirs, true);
    double eval_coords[] = {0.75};
    bool pick_lower[] = {false};
    int known_index[] = {-1};
    gkyl_dg_eval_at_coord_proj_advance(
      up_h, eval_coords, &grid, pick_lower, known_index, &local, &tar, fdo, ftar_h
    );
    gkyl_dg_eval_at_coord_proj_advance(
      up_d, eval_coords, &grid, pick_lower, known_index, &local, &tar, fdo_d, ftar_d
    );
    gkyl_array_copy(ftar_g, ftar_d);
    double err = rel_l2_range(ftar_g, ftar_h, &tar);
    TEST_CHECK(err < 1e-12);
    TEST_MSG("evproj 1x p2 err=%.3e", err);

    // Empty target range: clean no-op, output untouched.
    struct gkyl_range empty_tar = tar;
    empty_tar.volume = 0;
    gkyl_array_clear(ftar_d, 91.0);
    gkyl_dg_eval_at_coord_proj_advance(
      up_d, eval_coords, &grid, pick_lower, known_index, &local, &empty_tar, fdo_d, ftar_d
    );
    gkyl_array_copy(ftar_g, ftar_d);
    for (size_t i = 0; i < ftar_g->size * ftar_g->ncomp; ++i) {
      TEST_CHECK(((double *)ftar_g->data)[i] == 91.0);
    }

    gkyl_dg_eval_at_coord_proj_release(up_h);
    gkyl_dg_eval_at_coord_proj_release(up_d);
    gkyl_proj_on_basis_release(proj);
    gkyl_array_release(fdo);
    gkyl_array_release(fdo_d);
    gkyl_array_release(ftar_h);
    gkyl_array_release(ftar_d);
    gkyl_array_release(ftar_g);
  }

  // 2D serendipity p2 -> 1D serendipity p2 (eval_dirs = {0}).
  {
    double lower[] = {0.0, 0.0}, upper[] = {1.0, 1.0};
    int cells[] = {3, 4};
    struct gkyl_rect_grid grid;
    gkyl_rect_grid_init(&grid, 2, lower, upper, cells);
    struct gkyl_range local, local_ext;
    int ghost[] = {1, 1};
    gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);
    struct gkyl_basis basis;
    gkyl_cart_modal_serendip(&basis, 2, 2);

    struct gkyl_array *fdo = mkarr(false, basis.num_basis, local_ext.volume);
    struct gkyl_array *fdo_d = mkarr(true, basis.num_basis, local_ext.volume);
    gkyl_proj_on_basis *proj = gkyl_proj_on_basis_new(&grid, &basis, 3, 1, proj_2x, NULL);
    gkyl_proj_on_basis_advance(proj, 0.0, &local, fdo);
    gkyl_array_copy(fdo_d, fdo);

    int eval_dirs[] = {0};
    struct gkyl_dg_eval_at_coord_proj *up_h =
      gkyl_dg_eval_at_coord_proj_new(2, &basis, 1, eval_dirs, false);
    struct gkyl_dg_eval_at_coord_proj *up_d =
      gkyl_dg_eval_at_coord_proj_new(2, &basis, 1, eval_dirs, true);
    int tcdim = 0, tndim = 0, tpoly = 0, tnb = 0;
    enum gkyl_basis_type tbtype = GKYL_BASIS_MODAL_SERENDIPITY;
    gkyl_dg_eval_at_coord_proj_target_basis(up_h, &tcdim, &tndim, &tbtype, &tpoly, &tnb);
    TEST_CHECK(tnb == 3);

    int lo_tar[] = {1}, hi_tar[] = {cells[1]};
    struct gkyl_range tar;
    gkyl_range_init(&tar, 1, lo_tar, hi_tar);
    struct gkyl_array *ftar_h = mkarr(false, tnb, tar.volume);
    struct gkyl_array *ftar_d = mkarr(true, tnb, tar.volume);
    struct gkyl_array *ftar_g = mkarr(false, tnb, tar.volume);

    double eval_coords[] = {0.42};
    bool pick_lower[] = {false, false};
    int known_index[] = {-1, -1};
    gkyl_dg_eval_at_coord_proj_advance(
      up_h, eval_coords, &grid, pick_lower, known_index, &local, &tar, fdo, ftar_h
    );
    gkyl_dg_eval_at_coord_proj_advance(
      up_d, eval_coords, &grid, pick_lower, known_index, &local, &tar, fdo_d, ftar_d
    );
    gkyl_array_copy(ftar_g, ftar_d);
    double err = rel_l2_range(ftar_g, ftar_h, &tar);
    TEST_CHECK(err < 1e-12);
    TEST_MSG("evproj 2x p2 eval0 err=%.3e", err);

    gkyl_dg_eval_at_coord_proj_release(up_h);
    gkyl_dg_eval_at_coord_proj_release(up_d);
    gkyl_proj_on_basis_release(proj);
    gkyl_array_release(fdo);
    gkyl_array_release(fdo_d);
    gkyl_array_release(ftar_h);
    gkyl_array_release(ftar_d);
    gkyl_array_release(ftar_g);
  }

  // 3D serendipity p2 -> 1D serendipity p2 (eval_dirs = {0, 2}).
  {
    double lower[] = {0.0, 0.0, 0.0}, upper[] = {1.0, 1.0, 1.0};
    int cells[] = {2, 3, 2};
    struct gkyl_rect_grid grid;
    gkyl_rect_grid_init(&grid, 3, lower, upper, cells);
    struct gkyl_range local, local_ext;
    int ghost[] = {1, 1, 1};
    gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);
    struct gkyl_basis basis;
    gkyl_cart_modal_serendip(&basis, 3, 2);

    struct gkyl_array *fdo = mkarr(false, basis.num_basis, local_ext.volume);
    struct gkyl_array *fdo_d = mkarr(true, basis.num_basis, local_ext.volume);
    gkyl_proj_on_basis *proj = gkyl_proj_on_basis_new(&grid, &basis, 3, 1, proj_3x, NULL);
    gkyl_proj_on_basis_advance(proj, 0.0, &local, fdo);
    gkyl_array_copy(fdo_d, fdo);

    int eval_dirs[] = {0, 2};
    struct gkyl_dg_eval_at_coord_proj *up_h =
      gkyl_dg_eval_at_coord_proj_new(3, &basis, 2, eval_dirs, false);
    struct gkyl_dg_eval_at_coord_proj *up_d =
      gkyl_dg_eval_at_coord_proj_new(3, &basis, 2, eval_dirs, true);
    int tcdim = 0, tndim = 0, tpoly = 0, tnb = 0;
    enum gkyl_basis_type tbtype = GKYL_BASIS_MODAL_SERENDIPITY;
    gkyl_dg_eval_at_coord_proj_target_basis(up_h, &tcdim, &tndim, &tbtype, &tpoly, &tnb);
    TEST_CHECK(tnb == 3);

    int lo_tar[] = {1}, hi_tar[] = {cells[1]};
    struct gkyl_range tar;
    gkyl_range_init(&tar, 1, lo_tar, hi_tar);
    struct gkyl_array *ftar_h = mkarr(false, tnb, tar.volume);
    struct gkyl_array *ftar_d = mkarr(true, tnb, tar.volume);
    struct gkyl_array *ftar_g = mkarr(false, tnb, tar.volume);

    double eval_coords[] = {0.35, 0.65};
    bool pick_lower[] = {false, false, false};
    int known_index[] = {-1, -1, -1};
    gkyl_dg_eval_at_coord_proj_advance(
      up_h, eval_coords, &grid, pick_lower, known_index, &local, &tar, fdo, ftar_h
    );
    gkyl_dg_eval_at_coord_proj_advance(
      up_d, eval_coords, &grid, pick_lower, known_index, &local, &tar, fdo_d, ftar_d
    );
    gkyl_array_copy(ftar_g, ftar_d);
    double err = rel_l2_range(ftar_g, ftar_h, &tar);
    TEST_CHECK(err < 1e-12);
    TEST_MSG("evproj 3x p2 eval02 err=%.3e", err);

    gkyl_dg_eval_at_coord_proj_release(up_h);
    gkyl_dg_eval_at_coord_proj_release(up_d);
    gkyl_proj_on_basis_release(proj);
    gkyl_array_release(fdo);
    gkyl_array_release(fdo_d);
    gkyl_array_release(ftar_h);
    gkyl_array_release(ftar_d);
    gkyl_array_release(ftar_g);
  }

  // 2x2v gkhyb p1 -> 2v (eval_dirs = {0, 1}, exercises 4D phase-space GPU path).
  {
    double lower[] = {0.0, 0.0, -2.0, 0.0}, upper[] = {1.0, 1.0, 2.0, 2.0};
    int cells[] = {2, 2, 2, 2};
    struct gkyl_rect_grid grid;
    gkyl_rect_grid_init(&grid, 4, lower, upper, cells);
    struct gkyl_range local, local_ext;
    int ghost[] = {1, 1, 0, 0};
    gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);
    struct gkyl_basis basis;
    gkyl_cart_modal_gkhybrid(&basis, 2, 2);

    struct gkyl_array *fdo = mkarr(false, basis.num_basis, local_ext.volume);
    struct gkyl_array *fdo_d = mkarr(true, basis.num_basis, local_ext.volume);
    gkyl_proj_on_basis *proj = gkyl_proj_on_basis_new(&grid, &basis, 3, 1, proj_4d, NULL);
    gkyl_proj_on_basis_advance(proj, 0.0, &local, fdo);
    gkyl_array_copy(fdo_d, fdo);

    int eval_dirs[] = {0, 1};
    struct gkyl_dg_eval_at_coord_proj *up_h =
      gkyl_dg_eval_at_coord_proj_new(2, &basis, 2, eval_dirs, false);
    struct gkyl_dg_eval_at_coord_proj *up_d =
      gkyl_dg_eval_at_coord_proj_new(2, &basis, 2, eval_dirs, true);
    int tcdim = 0, tndim = 0, tpoly = 0, tnb = 0;
    enum gkyl_basis_type tbtype = GKYL_BASIS_MODAL_SERENDIPITY;
    gkyl_dg_eval_at_coord_proj_target_basis(up_h, &tcdim, &tndim, &tbtype, &tpoly, &tnb);
    TEST_CHECK(tnb == 6);

    int lo_tar[] = {1, 1}, hi_tar[] = {cells[2], cells[3]};
    struct gkyl_range tar;
    gkyl_range_init(&tar, 2, lo_tar, hi_tar);
    struct gkyl_array *ftar_h = mkarr(false, tnb, tar.volume);
    struct gkyl_array *ftar_d = mkarr(true, tnb, tar.volume);
    struct gkyl_array *ftar_g = mkarr(false, tnb, tar.volume);

    double eval_coords[] = {0.3, 0.7};
    bool pick_lower[] = {false, false, false, false};
    int known_index[] = {-1, -1, -1, -1};
    gkyl_dg_eval_at_coord_proj_advance(
      up_h, eval_coords, &grid, pick_lower, known_index, &local, &tar, fdo, ftar_h
    );
    gkyl_dg_eval_at_coord_proj_advance(
      up_d, eval_coords, &grid, pick_lower, known_index, &local, &tar, fdo_d, ftar_d
    );
    gkyl_array_copy(ftar_g, ftar_d);
    double err = rel_l2_range(ftar_g, ftar_h, &tar);
    TEST_CHECK(err < 1e-12);
    TEST_MSG("evproj 2x2v gkhyb eval01 err=%.3e", err);

    gkyl_dg_eval_at_coord_proj_release(up_h);
    gkyl_dg_eval_at_coord_proj_release(up_d);
    gkyl_proj_on_basis_release(proj);
    gkyl_array_release(fdo);
    gkyl_array_release(fdo_d);
    gkyl_array_release(ftar_h);
    gkyl_array_release(ftar_d);
    gkyl_array_release(ftar_g);
  }
}
#endif

TEST_LIST = {
  {"predicates", test_predicates},
#ifdef GKYL_HAVE_CUDA
  {"interpolate_p2", test_interpolate_p2},
  {"nodal_ops", test_nodal_ops},
  {"basis_ops", test_basis_ops},
  {"differentiate", test_differentiate},
  {"eval_at_coord_proj", test_eval_at_coord_proj},
#endif
  {NULL, NULL},
};
