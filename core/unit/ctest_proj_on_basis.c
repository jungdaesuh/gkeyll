#include <acutest.h>

#include <gkyl_array_ops.h>
#include <gkyl_proj_on_basis.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <math.h>

void
evalFunc(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0];
  fout[0] = x * x;
}

void
test_proj_on_basis_1_ho()
{
  int poly_order = 1;
  double lower[] = {-2.0}, upper[] = {2.0};
  int cells[] = {2};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 1, lower, upper, cells);

  // basis functions
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, 1, poly_order);

  // projection updater for dist-function
  gkyl_proj_on_basis *projDistf =
    gkyl_proj_on_basis_new(&grid, &basis, poly_order + 1, 1, evalFunc, NULL);

  // create array range: no ghost-cells
  int nghost[GKYL_MAX_DIM] = {0};
  struct gkyl_range arr_range, arr_ext_range;
  gkyl_create_grid_ranges(&grid, nghost, &arr_ext_range, &arr_range);

  // create distribution function
  struct gkyl_array *distf = gkyl_array_new(GKYL_DOUBLE, basis.num_basis, arr_range.volume);

  // project distribution function on basis
  gkyl_proj_on_basis_advance(projDistf, 0.0, &arr_range, distf);

  // left cell
  double *dfl = gkyl_array_fetch(distf, 0);
  TEST_CHECK(gkyl_compare(1.885618083164127, dfl[0], 1e-12));
  TEST_CHECK(gkyl_compare(-1.632993161855453, dfl[1], 1e-12));

  // right cell
  double *dfr = gkyl_array_fetch(distf, 1);
  TEST_CHECK(gkyl_compare(1.885618083164127, dfr[0], 1e-12));
  TEST_CHECK(gkyl_compare(1.632993161855453, dfr[1], 1e-12));

  gkyl_proj_on_basis_release(projDistf);
  gkyl_array_release(distf);
}

void
test_proj_on_basis_2_ho()
{
  int poly_order = 1;
  double lower[] = {-2.0}, upper[] = {2.0};
  int cells[] = {2};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 1, lower, upper, cells);

  // basis functions
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, 1, poly_order);

  gkyl_proj_on_basis *projDistf = gkyl_proj_on_basis_inew(&(struct gkyl_proj_on_basis_inp){
    .grid = &grid,
    .basis = &basis,
    .qtype = GKYL_GAUSS_LOBATTO_QUAD,
    .num_quad = 3,
    .num_ret_vals = 1,
    .eval = evalFunc,
  });

  // create array range: no ghost-cells
  int nghost[GKYL_MAX_DIM] = {0};
  struct gkyl_range arr_range, arr_ext_range;
  gkyl_create_grid_ranges(&grid, nghost, &arr_ext_range, &arr_range);

  // create distribution function
  struct gkyl_array *distf = gkyl_array_new(GKYL_DOUBLE, basis.num_basis, arr_range.volume);

  // project distribution function on basis
  gkyl_proj_on_basis_advance(projDistf, 0.0, &arr_range, distf);

  // left cell
  double *dfl = gkyl_array_fetch(distf, 0);
  TEST_CHECK(gkyl_compare(1.885618083164127, dfl[0], 1e-12));
  TEST_CHECK(gkyl_compare(-1.632993161855453, dfl[1], 1e-12));

  // right cell
  double *dfr = gkyl_array_fetch(distf, 1);
  TEST_CHECK(gkyl_compare(1.885618083164127, dfr[0], 1e-12));
  TEST_CHECK(gkyl_compare(1.632993161855453, dfr[1], 1e-12));

  gkyl_proj_on_basis_release(projDistf);
  gkyl_array_release(distf);
}

void
test_proj_on_basis_2_2d_ho()
{
  int poly_order = 1;
  double lower[] = {-2.0, -2.0}, upper[] = {2.0, 2.0};
  int cells[] = {2, 2};
  int ndim = sizeof(cells) / sizeof(cells[0]);
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, ndim, lower, upper, cells);

  // basis functions
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, ndim, poly_order);

  gkyl_proj_on_basis *projDistf = gkyl_proj_on_basis_inew(&(struct gkyl_proj_on_basis_inp){
    .grid = &grid,
    .basis = &basis,
    .qtype = GKYL_GAUSS_LOBATTO_QUAD,
    .num_quad = poly_order + 1,
    .num_ret_vals = 1,
    .eval = evalFunc,
  });

  // create array range: no ghost-cells
  int nghost[GKYL_MAX_DIM] = {0};
  struct gkyl_range arr_range, arr_ext_range;
  gkyl_create_grid_ranges(&grid, nghost, &arr_ext_range, &arr_range);

  // create distribution function
  struct gkyl_array *distf = gkyl_array_new(GKYL_DOUBLE, basis.num_basis, arr_range.volume);

  // project distribution function on basis
  gkyl_proj_on_basis_advance(projDistf, 0.0, &arr_range, distf);

  double xval, xc, dx, xlog, basisval, fval, dgval;
  dx = 2.;

  // left cell
  double *dfl = gkyl_array_fetch(distf, 0);
  xval = -2.;
  basisval = 1. / pow(sqrt(2.), ndim);
  fval = pow(xval, 2);
  dgval = 2. * fval * basisval;
  TEST_CHECK(gkyl_compare(dgval, dfl[0], 1e-12));
  TEST_MSG("Expected: %.13e | Produced: %.13e", dgval, dfl[0]);

  xc = -1.;
  xlog = (xval - xc) / (dx / 2.);
  basisval = (sqrt(3.) / pow(sqrt(2.), ndim)) * xlog;
  fval = pow(xval, 2);
  dgval = 2. * fval * basisval;
  TEST_CHECK(gkyl_compare(dgval, dfl[1], 1e-12));
  TEST_MSG("Expected: %.13e | Produced: %.13e", dgval, dfl[1]);

  dgval = 0.;
  TEST_CHECK(gkyl_compare(dgval, dfl[2], 1e-12));
  TEST_MSG("Expected: %.13e | Produced: %.13e", dgval, dfl[2]);
  TEST_CHECK(gkyl_compare(dgval, dfl[3], 1e-12));
  TEST_MSG("Expected: %.13e | Produced: %.13e", dgval, dfl[3]);

  // right cell
  double *dfr = gkyl_array_fetch(distf, 2);
  xval = 2.;
  basisval = 1. / pow(sqrt(2.), ndim);
  fval = pow(xval, 2);
  dgval = 2. * fval * basisval;
  TEST_CHECK(gkyl_compare(dgval, dfr[0], 1e-12));
  TEST_MSG("Expected: %.13e | Produced: %.13e", dgval, dfr[0]);

  xc = 1.;
  xlog = (xval - xc) / (dx / 2.);
  basisval = (sqrt(3.) / pow(sqrt(2.), ndim)) * xlog;
  fval = pow(xval, 2);
  dgval = 2. * fval * basisval;
  TEST_CHECK(gkyl_compare(dgval, dfr[1], 1e-12));
  TEST_MSG("Expected: %.13e | Produced: %.13e", dgval, dfr[1]);

  dgval = 0.;
  TEST_CHECK(gkyl_compare(dgval, dfr[2], 1e-12));
  TEST_MSG("Expected: %.13e | Produced: %.13e", dgval, dfr[2]);
  TEST_CHECK(gkyl_compare(dgval, dfr[3], 1e-12));
  TEST_MSG("Expected: %.13e | Produced: %.13e", dgval, dfr[3]);

  gkyl_proj_on_basis_release(projDistf);
  gkyl_array_release(distf);
}

void
test_proj_on_basis_2_3d_ho()
{
  int poly_order = 1;
  double lower[] = {-2.0, -2.0, -2.0}, upper[] = {2.0, 2.0, 2.0};
  int cells[] = {2, 2, 2};
  int ndim = sizeof(cells) / sizeof(cells[0]);
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, ndim, lower, upper, cells);

  // basis functions
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, ndim, poly_order);

  gkyl_proj_on_basis *projDistf = gkyl_proj_on_basis_inew(&(struct gkyl_proj_on_basis_inp){
    .grid = &grid,
    .basis = &basis,
    .qtype = GKYL_GAUSS_LOBATTO_QUAD,
    .num_quad = poly_order + 1,
    .num_ret_vals = 1,
    .eval = evalFunc,
  });

  // create array range: no ghost-cells
  int nghost[GKYL_MAX_DIM] = {0};
  struct gkyl_range arr_range, arr_ext_range;
  gkyl_create_grid_ranges(&grid, nghost, &arr_ext_range, &arr_range);

  // create distribution function
  struct gkyl_array *distf = gkyl_array_new(GKYL_DOUBLE, basis.num_basis, arr_range.volume);

  // project distribution function on basis
  gkyl_proj_on_basis_advance(projDistf, 0.0, &arr_range, distf);

  double xval, xc, dx, xlog, basisval, fval, dgval;
  dx = 2.;

  // left cell
  double *dfl = gkyl_array_fetch(distf, 0);
  xval = -2.;
  basisval = 1. / pow(sqrt(2.), ndim);
  fval = pow(xval, 2);
  dgval = 4. * fval * basisval;
  TEST_CHECK(gkyl_compare(dgval, dfl[0], 1e-12));
  TEST_MSG("Expected: %.13e | Produced: %.13e", dgval, dfl[0]);

  xc = -1.;
  xlog = (xval - xc) / (dx / 2.);
  basisval = (sqrt(3.) / pow(sqrt(2.), ndim)) * xlog;
  fval = pow(xval, 2);
  dgval = 4. * fval * basisval;
  TEST_CHECK(gkyl_compare(dgval, dfl[1], 1e-12));
  TEST_MSG("Expected: %.13e | Produced: %.13e", dgval, dfl[1]);

  dgval = 0.;
  TEST_CHECK(gkyl_compare(dgval, dfl[2], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfl[3], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfl[4], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfl[5], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfl[6], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfl[7], 1e-12));

  // right cell
  double *dfr = gkyl_array_fetch(distf, 4);
  xval = 2.;
  basisval = 1. / pow(sqrt(2.), ndim);
  fval = pow(xval, 2);
  dgval = 4. * fval * basisval;
  TEST_CHECK(gkyl_compare(dgval, dfr[0], 1e-12));
  TEST_MSG("Expected: %.13e | Produced: %.13e", dgval, dfr[0]);

  xc = 1.;
  xlog = (xval - xc) / (dx / 2.);
  basisval = (sqrt(3.) / pow(sqrt(2.), ndim)) * xlog;
  fval = pow(xval, 2);
  dgval = 4. * fval * basisval;
  TEST_CHECK(gkyl_compare(dgval, dfr[1], 1e-12));
  TEST_MSG("Expected: %.13e | Produced: %.13e", dgval, dfr[1]);

  dgval = 0.;
  TEST_CHECK(gkyl_compare(dgval, dfr[2], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfr[3], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfr[4], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfr[5], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfr[6], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfr[7], 1e-12));

  gkyl_proj_on_basis_release(projDistf);
  gkyl_array_release(distf);
}

void
evalFuncP(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0], y = xn[1], z = xn[2];
  fout[0] = z * z;
}

void
test_proj_on_basis_3_3d_ho()
{
  int poly_order = 1;
  double lower[] = {-2.0, -2.0, -2.0}, upper[] = {2.0, 2.0, 2.0};
  int cells[] = {2, 2, 2};
  int ndim = sizeof(cells) / sizeof(cells[0]);
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, ndim, lower, upper, cells);

  // basis functions
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, ndim, poly_order);

  gkyl_proj_on_basis *projDistf = gkyl_proj_on_basis_inew(&(struct gkyl_proj_on_basis_inp){
    .grid = &grid,
    .basis = &basis,
    .qtype = GKYL_GAUSS_LOBATTO_QUAD,
    .num_quad = poly_order + 1,
    .num_ret_vals = 1,
    .eval = evalFuncP,
  });

  // create array range: no ghost-cells
  int nghost[GKYL_MAX_DIM] = {0};
  struct gkyl_range arr_range, arr_ext_range;
  gkyl_create_grid_ranges(&grid, nghost, &arr_ext_range, &arr_range);

  // create distribution function
  struct gkyl_array *distf = gkyl_array_new(GKYL_DOUBLE, basis.num_basis, arr_range.volume);

  // project distribution function on basis
  gkyl_proj_on_basis_advance(projDistf, 0.0, &arr_range, distf);

  double xval, xc, dx, xlog, basisval, fval, dgval;
  dx = 2.;

  // left cell
  double *dfl = gkyl_array_fetch(distf, 0);
  xval = -2.;
  basisval = 1. / pow(sqrt(2.), ndim);
  fval = pow(xval, 2);
  dgval = 4. * fval * basisval;
  TEST_CHECK(gkyl_compare(dgval, dfl[0], 1e-12));
  TEST_MSG("Expected: %.13e | Produced: %.13e", dgval, dfl[0]);

  xc = -1.;
  xlog = (xval - xc) / (dx / 2.);
  basisval = (sqrt(3.) / pow(sqrt(2.), ndim)) * xlog;
  fval = pow(xval, 2);
  dgval = 4. * fval * basisval;
  TEST_CHECK(gkyl_compare(dgval, dfl[3], 1e-12));
  TEST_MSG("Expected: %.13e | Produced: %.13e", dgval, dfl[3]);

  dgval = 0.;
  TEST_CHECK(gkyl_compare(dgval, dfl[1], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfl[2], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfl[4], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfl[5], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfl[6], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfl[7], 1e-12));

  // right cell
  double *dfr = gkyl_array_fetch(distf, 1);
  xval = 2.;
  basisval = 1. / pow(sqrt(2.), ndim);
  fval = pow(xval, 2);
  dgval = 4. * fval * basisval;
  TEST_CHECK(gkyl_compare(dgval, dfr[0], 1e-12));
  TEST_MSG("Expected: %.13e | Produced: %.13e", dgval, dfr[0]);

  xc = 1.;
  xlog = (xval - xc) / (dx / 2.);
  basisval = (sqrt(3.) / pow(sqrt(2.), ndim)) * xlog;
  fval = pow(xval, 2);
  dgval = 4. * fval * basisval;
  TEST_CHECK(gkyl_compare(dgval, dfr[3], 1e-12));
  TEST_MSG("Expected: %.13e | Produced: %.13e", dgval, dfr[3]);

  dgval = 0.;
  TEST_CHECK(gkyl_compare(dgval, dfr[1], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfr[2], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfr[4], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfr[5], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfr[6], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfr[7], 1e-12));

  gkyl_proj_on_basis_release(projDistf);
  gkyl_array_release(distf);
}

// Three components, polynomial in every direction, and the sequence of nodes the
// callback sees (the projection must call it cell by cell and node by node, in the order
// of the update range).
struct batch_ctx {
  long num_calls;
  double sum_order; // sum over calls of (call index)*(first coordinate): order-sensitive
};

static void
eval_three(double t, const double *xn, double *restrict fout, void *ctx)
{
  struct batch_ctx *bc = ctx;
  bc->sum_order += bc->num_calls * xn[0];
  bc->num_calls += 1;
  fout[0] = 1.0 + xn[0] * xn[1] - 0.5 * xn[2];
  fout[1] = xn[0] * xn[0] * xn[2];
  fout[2] = sin(xn[0]) + cos(xn[1] * xn[2]);
}

// Reference: the projection of one cell with gkyl_proj_on_basis_quad.
static void
reference_cell(
  const gkyl_proj_on_basis *proj, const struct gkyl_rect_grid *grid, const int *idx, int num_ret,
  struct batch_ctx *ctx, double *out
)
{
  int tot_quad = gkyl_proj_on_basis_get_tot_quad(proj);
  struct gkyl_array *fun = gkyl_array_new(GKYL_DOUBLE, num_ret, tot_quad);
  double xc[GKYL_MAX_DIM], xmu[GKYL_MAX_DIM];
  gkyl_rect_grid_cell_center(grid, idx, xc);
  for (int i = 0; i < tot_quad; ++i) {
    const double *eta = gkyl_proj_on_basis_fetch_ordinate(proj, i);
    for (int d = 0; d < grid->ndim; ++d) {
      xmu[d] = xc[d] + 0.5 * grid->dx[d] * eta[d];
    }
    eval_three(0.0, xmu, gkyl_array_fetch(fun, i), ctx);
  }
  gkyl_proj_on_basis_quad(proj, fun, out);
  gkyl_array_release(fun);
}

void
test_proj_on_basis_batched_ho(void)
{
  // 3x p2 on 9x8x7 cells (> one batch of cells), into a wider array (4 extra components
  // left untouched) over a sub-range of the extended range (not contiguous in memory).
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(
    &grid, 3, (double[]){-1.0, 0.0, -2.0}, (double[]){1.0, 2.0, 1.0}, (int[]){9, 8, 7}
  );
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, 3, 2);
  int nghost[GKYL_MAX_DIM] = {1, 1, 1};
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, nghost, &local_ext, &local);

  int num_ret = 3, ncoeff = num_ret * basis.num_basis;
  struct batch_ctx ctx = {0}, ctx_ref = {0};
  gkyl_proj_on_basis *proj = gkyl_proj_on_basis_new(&grid, &basis, 3, num_ret, eval_three, &ctx);

  struct gkyl_range sub;
  gkyl_sub_range_init(&sub, &local_ext, (int[]){0, 2, 1}, (int[]){9, 8, 8});
  struct gkyl_array *arr = gkyl_array_new(GKYL_DOUBLE, ncoeff + 4, local_ext.volume);
  gkyl_array_clear(arr, -9.0);
  gkyl_proj_on_basis_advance(proj, 0.0, &sub, arr);

  double ref[ncoeff];
  double err = 0.0, scale = 0.0;
  bool untouched = true;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local_ext);
  while (gkyl_range_iter_next(&iter)) {
    const double *a = gkyl_array_cfetch(arr, gkyl_range_idx(&local_ext, iter.idx));
    bool in = gkyl_range_contains_idx(&sub, iter.idx);
    for (int k = in ? ncoeff : 0; k < ncoeff + 4; ++k) {
      untouched = untouched && a[k] == -9.0;
    }
  }
  gkyl_range_iter_init(&iter, &sub);
  while (gkyl_range_iter_next(&iter)) {
    reference_cell(proj, &grid, iter.idx, num_ret, &ctx_ref, ref);
    const double *a = gkyl_array_cfetch(arr, gkyl_range_idx(&sub, iter.idx));
    for (int k = 0; k < ncoeff; ++k) {
      err = fmax(err, fabs(a[k] - ref[k]));
      scale = fmax(scale, fabs(ref[k]));
    }
  }
  TEST_CHECK(err <= 1e-14 * scale);
  TEST_MSG("max difference %.3e (scale %.3e)", err, scale);
  TEST_CHECK(untouched);
  // The callback saw the same nodes in the same order as the cell-by-cell reference.
  TEST_CHECK(ctx.num_calls == ctx_ref.num_calls);
  TEST_CHECK(ctx.sum_order == ctx_ref.sum_order);

  gkyl_array_release(arr);
  gkyl_proj_on_basis_release(proj);
}

// Projecting more values than the array holds keeps the leading coefficients of every
// cell (as the serial loop left them) and writes nothing past the array.
void
test_proj_on_basis_narrow_ho(void)
{
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(
    &grid, 3, (double[]){-1.0, 0.0, -2.0}, (double[]){1.0, 2.0, 1.0}, (int[]){3, 2, 2}
  );
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, 3, 1);
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, (int[]){0, 0, 0}, &local_ext, &local);
  struct batch_ctx ctx = {0};
  gkyl_proj_on_basis *proj3 = gkyl_proj_on_basis_new(&grid, &basis, 2, 3, eval_three, &ctx);
  struct gkyl_array *wide = gkyl_array_new(GKYL_DOUBLE, 3 * basis.num_basis, local.volume);
  struct gkyl_array *narrow = gkyl_array_new(GKYL_DOUBLE, basis.num_basis, local.volume);
  gkyl_proj_on_basis_advance(proj3, 0.0, &local, wide);
  gkyl_proj_on_basis_advance(proj3, 0.0, &local, narrow); // the last cell ends the array
  bool same = true;
  for (long i = 0; i < local.volume; ++i) {
    const double *w = gkyl_array_cfetch(wide, i), *n = gkyl_array_cfetch(narrow, i);
    for (int k = 0; k < basis.num_basis; ++k) {
      same = same && w[k] == n[k];
    }
  }
  TEST_CHECK(same);
  gkyl_array_release(wide);
  gkyl_array_release(narrow);
  gkyl_proj_on_basis_release(proj3);
}

TEST_LIST = {
  {"test_proj_on_basis_1_ho", test_proj_on_basis_1_ho},
  {"test_proj_on_basis_2_ho", test_proj_on_basis_2_ho},
  {"test_proj_on_basis_2_2d_ho", test_proj_on_basis_2_2d_ho},
  {"test_proj_on_basis_2_3d_ho", test_proj_on_basis_2_3d_ho},
  {"test_proj_on_basis_3_3d_ho", test_proj_on_basis_3_3d_ho},
  {"test_proj_on_basis_batched_ho", test_proj_on_basis_batched_ho},
  {"test_proj_on_basis_narrow_ho", test_proj_on_basis_narrow_ho},
  {NULL, NULL}
};
