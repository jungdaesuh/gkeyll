#include <acutest.h>
#include <unistd.h>
#include <mpack.h>

#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_array_rio.h>
#include <gkyl_array_rio_format_desc.h>
#include <gkyl_array_rio_priv.h>
#include <gkyl_elem_type_priv.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>

static void
set_array_to_zero_ho(struct gkyl_array *arr)
{
  double *arr_d = arr->data;
  for (unsigned i = 0; i < arr->size; ++i) {
    arr_d[i] = 0.0;
  }
}

void
test_array_0_ho()
{
  struct gkyl_array *arr = gkyl_array_new(GKYL_DOUBLE, 1, 200);
  gkyl_array_release(arr);
}

void
test_array_base_ho()
{
  struct gkyl_array *arr = gkyl_array_new(GKYL_DOUBLE, 1, 200);

  TEST_CHECK(gkyl_array_is_using_buffer(arr) == false);

  TEST_CHECK(arr->type = GKYL_DOUBLE);
  TEST_CHECK(arr->elemsz == sizeof(double));
  TEST_CHECK(arr->ncomp == 1);
  TEST_CHECK(arr->size == 20 * 10);
  TEST_CHECK(arr->ref_count.count == 1);

  TEST_CHECK(arr->on_dev == arr);

  TEST_CHECK(gkyl_array_is_cu_dev(arr) == false);

  double *arrData = arr->data;
  for (unsigned i = 0; i < arr->size; ++i) {
    TEST_CHECK(arrData[i] == 0.);
    arrData[i] = (i + 0.5) * 0.1;
  }

  // clone array
  struct gkyl_array *brr = gkyl_array_clone(arr);

  TEST_CHECK(brr->elemsz == sizeof(double));
  TEST_CHECK(arr->ncomp == 1);
  TEST_CHECK(brr->size == 20 * 10);
  TEST_CHECK(brr->ref_count.count == 1);

  double *brrData = brr->data;
  for (unsigned i = 0; i < brr->size; ++i) {
    TEST_CHECK(brrData[i] == arrData[i]);
  }

  // reset values in brr
  for (unsigned i = 0; i < brr->size; ++i) {
    brrData[i] = (i - 0.5) * 0.5;
  }

  gkyl_array_copy(arr, brr);

  for (unsigned i = 0; i < arr->size; ++i) {
    TEST_CHECK(arrData[i] == brrData[i]);
  }

  // acquire pointer
  struct gkyl_array *crr = gkyl_array_acquire(arr);

  TEST_CHECK(crr->ref_count.count == 2);
  TEST_CHECK(arr->ref_count.count == 2);

  struct gkyl_array *drr = gkyl_array_acquire(crr);

  TEST_CHECK(drr->ref_count.count == 3);
  TEST_CHECK(crr->ref_count.count == 3);
  TEST_CHECK(arr->ref_count.count == 3);

  gkyl_array_release(crr);
  TEST_CHECK(arr->ref_count.count == 2);
  gkyl_array_release(drr);
  TEST_CHECK(arr->ref_count.count == 1);

  gkyl_array_release(arr);
  gkyl_array_release(brr);
}

void
test_array_fetch_ho()
{
  struct gkyl_array *arr = gkyl_array_new(GKYL_DOUBLE, 1, 20);

  double *arrData = arr->data;
  for (unsigned i = 0; i < arr->size; ++i) {
    arrData[i] = (i + 0.5) * 0.1;
  }

  double *arrDataLh = gkyl_array_fetch(arr, 0);
  TEST_CHECK(arrDataLh[0] == 0.05);

  double *arrDataUh = gkyl_array_fetch(arr, 10);
  TEST_CHECK(arrDataUh[0] == (10 + 0.5) * 0.1);

  gkyl_array_release(arr);
}

void
test_array_non_numeric_ho()
{
  struct euler {
    double rho, u, E;
  };
  struct gkyl_array *arr = gkyl_array_new(GKYL_USER, sizeof(struct euler), 10);

  for (unsigned i = 0; i < arr->size; ++i) {
    struct euler *e = gkyl_array_fetch(arr, i);
    e->rho = 1.0;
    e->u = 0.0;
    e->E = 100.5;
  }

  struct gkyl_array *brr = gkyl_array_new(GKYL_USER, sizeof(struct euler), 10);
  gkyl_array_copy(brr, arr);

  for (unsigned i = 0; i < arr->size; ++i) {
    struct euler *e = gkyl_array_fetch(brr, i);
    TEST_CHECK(e->rho == 1.0);
    TEST_CHECK(e->u == 0.0);
    TEST_CHECK(e->E == 100.5);
  }

  gkyl_array_release(arr);
  gkyl_array_release(brr);
}

void
test_grid_sub_array_read_1_ho()
{
  double lower[] = {1.0, 1.0}, upper[] = {2.5, 5.0};
  int cells[] = {20, 60};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 2, lower, upper, cells);

  int nghost[] = {1, 2};
  struct gkyl_range range, ext_range;
  gkyl_create_grid_ranges(&grid, nghost, &ext_range, &range);

  struct gkyl_array *arr = gkyl_array_new(GKYL_DOUBLE, 2, ext_range.volume);
  set_array_to_zero_ho(arr);

  // set some values in array
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&range, iter.idx);

    double *d = gkyl_array_fetch(arr, loc);
    for (int k = 0; k < 2; ++k) {
      d[k] = (10.5 * iter.idx[0] + 220.5 * iter.idx[1]) * (k + 0.5);
    }
  }

  gkyl_grid_sub_array_write(&grid, &range, 0, arr, "ctest_grid_sub_array_1.gkyl");

  struct gkyl_array *arr2 = gkyl_array_new(GKYL_DOUBLE, 2, ext_range.volume);
  set_array_to_zero_ho(arr2);

  struct gkyl_rect_grid grid2;

  // read just header
  FILE *fp;
  with_file(fp, "ctest_grid_sub_array_1.gkyl", "r")
  {
    struct gkyl_array_header_info hdr;

    int status = gkyl_grid_sub_array_header_read_fp(&grid2, &hdr, fp);
    TEST_CHECK(status == 0);

    TEST_CHECK(hdr.file_type == 1);
    TEST_CHECK(hdr.etype == GKYL_DOUBLE);

    long tot_cells = 1L;
    TEST_CHECK(grid.ndim == grid2.ndim);
    for (int d = 0; d < grid.ndim; ++d) {
      TEST_CHECK(grid.lower[d] == grid2.lower[d]);
      TEST_CHECK(grid.upper[d] == grid2.upper[d]);
      TEST_CHECK(grid.cells[d] == grid2.cells[d]);
      TEST_CHECK(grid.dx[d] == grid2.dx[d]);

      tot_cells *= grid.cells[d];
    }
    TEST_CHECK(grid.cellVolume == grid2.cellVolume);

    TEST_CHECK(hdr.esznc = arr->esznc);
    TEST_CHECK(hdr.tot_cells == tot_cells);

    TEST_CHECK(0 == hdr.meta_size);
    TEST_CHECK(1 == hdr.nrange);
  }

  int file_type = gkyl_get_gkyl_file_type("ctest_grid_sub_array_1.gkyl");
  TEST_CHECK(1 == file_type);

  // read back the grid and the array
  int err = gkyl_grid_sub_array_read(&grid2, &range, arr2, "ctest_grid_sub_array_1.gkyl");

  TEST_CHECK(err < 1);

  if (err < 1) {
    TEST_CHECK(grid.ndim == grid2.ndim);
    for (int d = 0; d < grid.ndim; ++d) {
      TEST_CHECK(grid.lower[d] == grid2.lower[d]);
      TEST_CHECK(grid.upper[d] == grid2.upper[d]);
      TEST_CHECK(grid.cells[d] == grid2.cells[d]);
      TEST_CHECK(grid.dx[d] == grid2.dx[d]);
    }
    TEST_CHECK(grid.cellVolume == grid2.cellVolume);

    gkyl_range_iter_init(&iter, &range);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&range, iter.idx);

      const double *rhs = gkyl_array_cfetch(arr, loc);
      const double *lhs = gkyl_array_cfetch(arr2, loc);
      for (int k = 0; k < 2; ++k) {
        TEST_CHECK(lhs[k] == rhs[k]);
      }
    }
  }

  gkyl_array_release(arr);
  gkyl_array_release(arr2);
}

void
test_grid_sub_array_read_2_ho()
{
  double lower[] = {1.0, 1.0}, upper[] = {2.5, 5.0};
  int cells[] = {20, 60};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 2, lower, upper, cells);

  int nghost[] = {1, 2};
  struct gkyl_range range, ext_range;
  gkyl_create_grid_ranges(&grid, nghost, &ext_range, &range);

  struct gkyl_array *arr = gkyl_array_new(GKYL_DOUBLE, 2, ext_range.volume);
  set_array_to_zero_ho(arr);

  // set some values in array
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&range, iter.idx);

    double *d = gkyl_array_fetch(arr, loc);
    for (int k = 0; k < 2; ++k) {
      d[k] = (10.5 * iter.idx[0] + 220.5 * iter.idx[1]) * (k + 0.5);
    }
  }

  gkyl_grid_sub_array_write(&grid, &range, 0, arr, "ctest_grid_sub_array_2.gkyl");

  struct gkyl_rect_grid grid2;

  struct gkyl_range srange;
  gkyl_range_init(&srange, grid.ndim, (int[]){5, 5}, (int[]){10, 15});

  struct gkyl_array *arr2 = gkyl_array_new(GKYL_DOUBLE, 2, srange.volume);
  set_array_to_zero_ho(arr2);

  // read back the grid and the array
  int err = gkyl_grid_sub_array_read(&grid2, &srange, arr2, "ctest_grid_sub_array_2.gkyl");

  TEST_CHECK(err < 1);

  if (err < 1) {
    TEST_CHECK(grid.ndim == grid2.ndim);
    for (int d = 0; d < grid.ndim; ++d) {
      TEST_CHECK(grid.lower[d] == grid2.lower[d]);
      TEST_CHECK(grid.upper[d] == grid2.upper[d]);
      TEST_CHECK(grid.cells[d] == grid2.cells[d]);
      TEST_CHECK(grid.dx[d] == grid2.dx[d]);
    }
    TEST_CHECK(grid.cellVolume == grid2.cellVolume);

    gkyl_range_iter_init(&iter, &srange);
    while (gkyl_range_iter_next(&iter)) {
      const double *rhs = gkyl_array_cfetch(arr, gkyl_range_idx(&range, iter.idx));
      const double *lhs = gkyl_array_cfetch(arr2, gkyl_range_idx(&srange, iter.idx));
      for (int k = 0; k < 2; ++k) {
        TEST_CHECK(lhs[k] == rhs[k]);
      }
    }
  }

  gkyl_array_release(arr);
  gkyl_array_release(arr2);
}

void
test_grid_array_new_from_file_1_ho()
{
  double lower[] = {1.0, 1.0}, upper[] = {2.5, 5.0};
  int cells[] = {20, 60};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 2, lower, upper, cells);

  int nghost[] = {1, 2};
  struct gkyl_range range, ext_range;
  gkyl_create_grid_ranges(&grid, nghost, &ext_range, &range);

  struct gkyl_array *arr = gkyl_array_new(GKYL_DOUBLE, 2, ext_range.volume);
  set_array_to_zero_ho(arr);

  // set some values in array
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&range, iter.idx);

    double *d = gkyl_array_fetch(arr, loc);
    for (int k = 0; k < 2; ++k) {
      d[k] = (10.5 * iter.idx[0] + 220.5 * iter.idx[1]) * (k + 0.5);
    }
  }

  gkyl_grid_sub_array_write(&grid, &range, 0, arr, "ctest_grid_array_new_from_file_1.gkyl");

  struct gkyl_rect_grid grid2;
  struct gkyl_array *arr2 =
    gkyl_grid_array_new_from_file(&grid2, "ctest_grid_array_new_from_file_1.gkyl");

  TEST_CHECK(arr2->type == GKYL_DOUBLE);

  TEST_CHECK(grid.ndim == grid2.ndim);
  for (int d = 0; d < grid.ndim; ++d) {
    TEST_CHECK(grid.lower[d] == grid2.lower[d]);
    TEST_CHECK(grid.upper[d] == grid2.upper[d]);
    TEST_CHECK(grid.cells[d] == grid2.cells[d]);
    TEST_CHECK(grid.dx[d] == grid2.dx[d]);
  }
  TEST_CHECK(grid.cellVolume == grid2.cellVolume);

  // NOTE: array read from file is not the same shape as "arr". This
  // is because the new_from_file does not read ghost cells.
  long lhs_loc = 0;
  gkyl_range_iter_init(&iter, &range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&range, iter.idx);

    const double *rhs = gkyl_array_cfetch(arr, loc);
    const double *lhs = gkyl_array_cfetch(arr2, lhs_loc++);
    for (int k = 0; k < 2; ++k) {
      TEST_CHECK(lhs[k] == rhs[k]);
    }
  }

  gkyl_array_release(arr);
  gkyl_array_release(arr2);
}

void
test_grid_array_new_from_file_bad_cell_count(void)
{
  // Write only two cells of a four-cell grid: the full-grid reader must
  // reject the mismatch between the header's cell count and the grid.
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 1, (double[]){0.0}, (double[]){1.0}, (int[]){4});
  struct gkyl_range range;
  gkyl_range_init_from_shape1(&range, 1, (int[]){2});

  struct gkyl_array *arr = gkyl_array_new(GKYL_DOUBLE, 1, range.volume);
  for (long i = 0; i < range.volume; ++i) {
    double *values = gkyl_array_fetch(arr, i);
    values[0] = i + 1.0;
  }

  const char *fname = "ctest_grid_array_bad_cell_count.gkyl";
  int status = gkyl_grid_sub_array_write(&grid, &range, 0, arr, fname);
  gkyl_array_release(arr);
  TEST_ASSERT(status == GKYL_ARRAY_RIO_SUCCESS);

  struct gkyl_array *arr2 = gkyl_grid_array_new_from_file(&grid, fname);
  TEST_CHECK(arr2 == NULL);
  if (arr2) {
    gkyl_array_release(arr2);
  }
  remove(fname);
}

void
test_grid_array_read_p1_ho(void)
{
  // read just header
  struct gkyl_rect_grid grid;
  struct gkyl_array_header_info hdr;
  FILE *fp = 0;
  with_file(fp, "core/data/unit/ser-euler_riem_2d_hllc-euler_1.gkyl", "r")
  {
    int status = gkyl_grid_sub_array_header_read_fp(&grid, &hdr, fp);
    TEST_CHECK(status == 0);

    TEST_CHECK(hdr.file_type == gkyl_file_type_int[GKYL_FIELD_DATA_FILE]);
    TEST_CHECK(hdr.etype == GKYL_DOUBLE);

    TEST_CHECK(hdr.esznc = 5 * sizeof(double));
    TEST_CHECK(50 * 50 == hdr.tot_cells);

    TEST_CHECK(50 == grid.cells[0]);
    TEST_CHECK(50 == grid.cells[1]);

    TEST_CHECK(0.0 == grid.lower[0]);
    TEST_CHECK(0.0 == grid.lower[1]);

    TEST_CHECK(1.0 == grid.upper[0]);
    TEST_CHECK(1.0 == grid.upper[1]);

    TEST_CHECK(1 == hdr.nrange);

    TEST_CHECK(hdr.meta_size > 0);

    mpack_tree_t tree;
    mpack_tree_init_data(&tree, hdr.meta, hdr.meta_size);
    mpack_tree_parse(&tree);

    mpack_node_t root = mpack_tree_root(&tree);
    TEST_CHECK(mpack_node_type(root) == mpack_type_map);

    mpack_node_t tm_node = mpack_node_map_cstr(root, "time");
    TEST_CHECK(mpack_node_double(tm_node) > 0.80675);

    mpack_node_t fr_node = mpack_node_map_cstr(root, "frame");
    TEST_CHECK(mpack_node_i64(fr_node) == 1);

    status = mpack_tree_destroy(&tree);
    TEST_CHECK(mpack_ok == status);

    gkyl_free(hdr.meta);
  }

  size_t nc = hdr.esznc / gkyl_elem_type_size[hdr.etype];

  int nghost[] = {1, 2};
  struct gkyl_range range, ext_range;
  gkyl_create_grid_ranges(&grid, nghost, &ext_range, &range);

  // read serial data for comparison
  struct gkyl_rect_grid s_grid;
  struct gkyl_array *s_arr = gkyl_array_new(hdr.etype, nc, ext_range.volume);
  int s_status = gkyl_grid_sub_array_read(
    &s_grid, &range, s_arr, "core/data/unit/ser-euler_riem_2d_hllc-euler_1.gkyl"
  );

  // read parallel data (whole domain)
  do {
    struct gkyl_rect_grid p_grid;
    struct gkyl_array *p_arr = gkyl_array_new(hdr.etype, nc, ext_range.volume);
    int p_status = gkyl_grid_sub_array_read(
      &p_grid, &range, p_arr, "core/data/unit/euler_riem_2d_hllc-euler_1.gkyl"
    );

    TEST_CHECK(0 == p_status);

    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &range);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&range, iter.idx);
      const double *s_dat = gkyl_array_fetch(s_arr, loc);
      const double *p_dat = gkyl_array_fetch(p_arr, loc);

      for (int c = 0; c < nc; ++c) {
        TEST_CHECK(gkyl_compare_double(s_dat[c], p_dat[c], 1e-15));
      }
    }
    gkyl_array_release(p_arr);
  } while (0);

  // read parallel data (partial domain)
  do {
    struct gkyl_range prange;
    gkyl_range_init(&prange, 2, (int[]){10, 10}, (int[]){30, 40});

    struct gkyl_rect_grid p_grid;
    struct gkyl_array *p_arr = gkyl_array_new(hdr.etype, nc, prange.volume);
    int p_status = gkyl_grid_sub_array_read(
      &p_grid, &prange, p_arr, "core/data/unit/euler_riem_2d_hllc-euler_1.gkyl"
    );

    TEST_CHECK(0 == p_status);

    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &prange);
    while (gkyl_range_iter_next(&iter)) {
      const double *s_dat = gkyl_array_fetch(s_arr, gkyl_range_idx(&range, iter.idx));
      const double *p_dat = gkyl_array_fetch(p_arr, gkyl_range_idx(&prange, iter.idx));

      for (int c = 0; c < nc; ++c) {
        TEST_CHECK(gkyl_compare_double(s_dat[c], p_dat[c], 1e-15));
      }
    }
    gkyl_array_release(p_arr);
  } while (0);

  // read parallel data (partial domain)
  do {
    struct gkyl_range prange;
    gkyl_range_init(&prange, 2, (int[]){4, 5}, (int[]){10, 10});

    struct gkyl_rect_grid p_grid;
    struct gkyl_array *p_arr = gkyl_array_new(hdr.etype, nc, prange.volume);
    int p_status = gkyl_grid_sub_array_read(
      &p_grid, &prange, p_arr, "core/data/unit/euler_riem_2d_hllc-euler_1.gkyl"
    );

    TEST_CHECK(0 == p_status);

    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &prange);
    while (gkyl_range_iter_next(&iter)) {
      const double *s_dat = gkyl_array_fetch(s_arr, gkyl_range_idx(&range, iter.idx));
      const double *p_dat = gkyl_array_fetch(p_arr, gkyl_range_idx(&prange, iter.idx));

      for (int c = 0; c < nc; ++c) {
        TEST_CHECK(gkyl_compare_double(s_dat[c], p_dat[c], 1e-15));
      }
    }
    gkyl_array_release(p_arr);
  } while (0);

  gkyl_array_release(s_arr);
}

// Value stored in component k of the cell at idx by the sub-slice read tests.
static double
rio_test_val(const int *idx, int ndim, int k)
{
  double v = k + 1.0;
  for (int d = 0; d < ndim; ++d) {
    v = 100.0 * v + idx[d];
  }
  return v;
}

static void
rio_test_fill(struct gkyl_array *arr, const struct gkyl_range *range, int ndim)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, range);
  while (gkyl_range_iter_next(&iter)) {
    double *d = gkyl_array_fetch(arr, gkyl_range_idx(range, iter.idx));
    for (int k = 0; k < arr->ncomp; ++k) {
      d[k] = rio_test_val(iter.idx, ndim, k);
    }
  }
}

static void
rio_test_set(struct gkyl_array *arr, double val)
{
  double *d = arr->data;
  for (long i = 0; i < arr->size * arr->ncomp; ++i) {
    d[i] = val;
  }
}

// Check that arr (indexed as parent) holds, in the first ncomp_file components, the
// file values on the cells of target inside grid_rng, and the sentinel everywhere else.
static bool
rio_test_check(
  const struct gkyl_array *arr, const struct gkyl_range *parent, const struct gkyl_range *target,
  const struct gkyl_range *grid_rng, int ncomp_file, double sentinel
)
{
  bool ok = true;
  struct gkyl_range inter;
  int has_inter = gkyl_range_intersect(&inter, target, grid_rng);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, parent);
  while (gkyl_range_iter_next(&iter)) {
    const double *d = gkyl_array_cfetch(arr, gkyl_range_idx(parent, iter.idx));
    bool in = has_inter && gkyl_range_contains_idx(&inter, iter.idx);
    for (int k = 0; k < arr->ncomp; ++k) {
      double expect = (in && k < ncomp_file) ? rio_test_val(iter.idx, parent->ndim, k) : sentinel;
      ok = ok && (d[k] == expect);
    }
  }
  return ok;
}

// Write a 3D array over the grid and read it back into sub-slices of an array with ghost
// cells, so that runs along the innermost direction are strict sub-slices in the target,
// in the file, or in both.
void
test_grid_sub_array_read_slices_ho(void)
{
  int ndim = 3;
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, ndim, (double[]){0, 0, 0}, (double[]){1, 1, 1}, (int[]){6, 5, 7});
  int nghost[] = {1, 2, 3};
  struct gkyl_range range, ext_range;
  gkyl_create_grid_ranges(&grid, nghost, &ext_range, &range);

  const char *fname = "ctest_grid_sub_array_slices.gkyl";
  struct gkyl_array *arr = gkyl_array_new(GKYL_DOUBLE, 2, ext_range.volume);
  rio_test_set(arr, 0.0);
  rio_test_fill(arr, &range, ndim);
  TEST_ASSERT(GKYL_ARRAY_RIO_SUCCESS == gkyl_grid_sub_array_write(&grid, &range, 0, arr, fname));
  gkyl_array_release(arr);

  double sentinel = -12345.0;
  struct gkyl_rect_grid grid2;

  // Targets that are sub-ranges of the extended range (the array is laid out as it).
  int sub_lo[][3] = {{1, 1, 1},   {2, 1, 1}, {1, 2, 3}, {3, 1, 2},
                     {0, -1, -2}, {6, 5, 7}, {0, 0, 0}, {2, 3, 1}};
  int sub_up[][3] = {{6, 5, 7},  {4, 5, 7},  {6, 4, 5}, {3, 5, 6},
                     {7, 7, 10}, {7, 7, 10}, {1, 1, 1}, {2, 3, 7}};
  int nsub = sizeof(sub_lo) / sizeof(sub_lo[0]);
  for (int s = 0; s < nsub; ++s) {
    struct gkyl_range sub;
    gkyl_sub_range_init(&sub, &ext_range, sub_lo[s], sub_up[s]);

    struct gkyl_array *arr2 = gkyl_array_new(GKYL_DOUBLE, 2, ext_range.volume);
    rio_test_set(arr2, sentinel);
    int err = gkyl_grid_sub_array_read(&grid2, &sub, arr2, fname);
    TEST_CHECK(err == GKYL_ARRAY_RIO_SUCCESS);
    TEST_CHECK(rio_test_check(arr2, &ext_range, &sub, &range, 2, sentinel));
    TEST_MSG("sub-range %d", s);
    gkyl_array_release(arr2);
  }

  // Targets with their own layout: contiguous in the target, a strict sub-slice in the
  // file (and a single run when the inner directions are full).
  for (int s = 0; s < 4; ++s) {
    struct gkyl_range own;
    gkyl_range_init(&own, ndim, sub_lo[s], sub_up[s]);
    struct gkyl_array *arr2 = gkyl_array_new(GKYL_DOUBLE, 2, own.volume);
    rio_test_set(arr2, sentinel);
    int err = gkyl_grid_sub_array_read(&grid2, &own, arr2, fname);
    TEST_CHECK(err == GKYL_ARRAY_RIO_SUCCESS);
    TEST_CHECK(rio_test_check(arr2, &own, &own, &range, 2, sentinel));
    TEST_MSG("own range %d", s);
    gkyl_array_release(arr2);
  }

  // Wider array than stored in the file: the leading components are read.
  do {
    struct gkyl_array *arr3 = gkyl_array_new(GKYL_DOUBLE, 3, ext_range.volume);
    rio_test_set(arr3, sentinel);
    int err = gkyl_grid_sub_array_read(&grid2, &range, arr3, fname);
    TEST_CHECK(err == GKYL_ARRAY_RIO_SUCCESS);
    TEST_CHECK(rio_test_check(arr3, &ext_range, &range, &range, 2, sentinel));
    gkyl_array_release(arr3);
  } while (0);

  // Narrower array than stored in the file: rejected (it would overflow the elements).
  do {
    struct gkyl_array *arr1 = gkyl_array_new(GKYL_DOUBLE, 1, ext_range.volume);
    rio_test_set(arr1, sentinel);
    int err = gkyl_grid_sub_array_read(&grid2, &range, arr1, fname);
    TEST_CHECK(err == GKYL_ARRAY_RIO_DATA_MISMATCH);
    gkyl_array_release(arr1);
  } while (0);

  // A truncated file fails, also when the cells read are all present (the block is
  // checked whole, as when it was read in one go).
  do {
    FILE *fp = fopen(fname, "r+");
    TEST_ASSERT(fp != NULL);
    fseek(fp, 0, SEEK_END);
    long fsz = ftell(fp);
    fclose(fp);
    TEST_ASSERT(0 == truncate(fname, fsz - sizeof(double)));

    struct gkyl_range first;
    gkyl_sub_range_init(&first, &ext_range, (int[]){1, 1, 1}, (int[]){1, 1, 2});
    struct gkyl_array *arr2 = gkyl_array_new(GKYL_DOUBLE, 2, ext_range.volume);
    TEST_CHECK(GKYL_ARRAY_RIO_FREAD_FAILED == gkyl_grid_sub_array_read(&grid2, &range, arr2, fname));
    TEST_CHECK(GKYL_ARRAY_RIO_FREAD_FAILED == gkyl_grid_sub_array_read(&grid2, &first, arr2, fname));
    gkyl_array_release(arr2);
  } while (0);

  TEST_CHECK(
    GKYL_ARRAY_RIO_FOPEN_FAILED ==
    gkyl_grid_sub_array_read(&grid2, &range, 0, "ctest_no_such_file.gkyl")
  );
  remove(fname);
}

// Multi-block (file type 3) reads into a sub-range of an array with ghost cells: every
// block is a strict sub-slice of the target and the other way around.
void
test_grid_sub_array_read_slices_ft3_ho(void)
{
  const char *sname = "core/data/unit/ser-euler_riem_2d_hllc-euler_1.gkyl";
  const char *pname = "core/data/unit/euler_riem_2d_hllc-euler_1.gkyl";
  struct gkyl_rect_grid grid;
  struct gkyl_array_header_info hdr;
  TEST_ASSERT(0 == gkyl_grid_sub_array_header_read(&grid, &hdr, sname));
  gkyl_grid_sub_array_header_release(&hdr);
  size_t nc = hdr.esznc / gkyl_elem_type_size[hdr.etype];

  int nghost[] = {2, 1};
  struct gkyl_range range, ext_range;
  gkyl_create_grid_ranges(&grid, nghost, &ext_range, &range);

  struct gkyl_rect_grid s_grid, p_grid;
  struct gkyl_array *s_arr = gkyl_array_new(hdr.etype, nc, ext_range.volume);
  TEST_ASSERT(0 == gkyl_grid_sub_array_read(&s_grid, &range, s_arr, sname));

  int lo[][2] = {{1, 1}, {3, 7}, {20, 1}, {-1, 0}, {26, 24}};
  int up[][2] = {{50, 50}, {29, 44}, {31, 50}, {52, 51}, {26, 27}};
  for (int s = 0; s < 5; ++s) {
    struct gkyl_range sub;
    gkyl_sub_range_init(&sub, &ext_range, lo[s], up[s]);
    struct gkyl_array *p_arr = gkyl_array_new(hdr.etype, nc, ext_range.volume);
    rio_test_set(p_arr, -7.0);
    TEST_CHECK(0 == gkyl_grid_sub_array_read(&p_grid, &sub, p_arr, pname));

    bool ok = true;
    struct gkyl_range inter;
    gkyl_range_intersect(&inter, &sub, &range);
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &ext_range);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&ext_range, iter.idx);
      const double *s_dat = gkyl_array_cfetch(s_arr, loc);
      const double *p_dat = gkyl_array_cfetch(p_arr, loc);
      bool in = gkyl_range_contains_idx(&inter, iter.idx);
      for (int c = 0; c < nc; ++c) {
        ok = ok && (p_dat[c] == (in ? s_dat[c] : -7.0));
      }
    }
    TEST_CHECK(ok);
    TEST_MSG("sub-range %d", s);
    gkyl_array_release(p_arr);
  }
  gkyl_array_release(s_arr);
}

static void
test_array_from_buff_ho(void)
{
  double *buff = gkyl_malloc(sizeof(double[400]));

  struct gkyl_array *arr = gkyl_array_new_from_buff(GKYL_DOUBLE, 1, 200, buff);

  TEST_CHECK(gkyl_array_is_using_buffer(arr) == true);

  TEST_CHECK(arr->type = GKYL_DOUBLE);
  TEST_CHECK(arr->elemsz == sizeof(double));
  TEST_CHECK(arr->ncomp == 1);
  TEST_CHECK(arr->size == 20 * 10);
  TEST_CHECK(arr->ref_count.count == 1);

  TEST_CHECK(arr->on_dev == arr);

  TEST_CHECK(gkyl_array_is_cu_dev(arr) == false);

  set_array_to_zero_ho(arr);

  double *arrData = arr->data;
  for (unsigned i = 0; i < arr->size; ++i) {
    TEST_CHECK(arrData[i] == 0.);
    arrData[i] = (i + 0.5) * 0.1;
  }

  // clone array
  struct gkyl_array *brr = gkyl_array_clone(arr);

  TEST_CHECK(brr->elemsz == sizeof(double));
  TEST_CHECK(arr->ncomp == 1);
  TEST_CHECK(brr->size == 20 * 10);
  TEST_CHECK(brr->ref_count.count == 1);

  double *brrData = brr->data;
  for (unsigned i = 0; i < brr->size; ++i) {
    TEST_CHECK(brrData[i] == arrData[i]);
  }

  // reset values in brr
  for (unsigned i = 0; i < brr->size; ++i) {
    brrData[i] = (i - 0.5) * 0.5;
  }

  gkyl_array_copy(arr, brr);

  for (unsigned i = 0; i < arr->size; ++i) {
    TEST_CHECK(arrData[i] == brrData[i]);
  }

  // acquire pointer
  struct gkyl_array *crr = gkyl_array_acquire(arr);

  TEST_CHECK(crr->ref_count.count == 2);
  TEST_CHECK(arr->ref_count.count == 2);

  struct gkyl_array *drr = gkyl_array_acquire(crr);

  TEST_CHECK(drr->ref_count.count == 3);
  TEST_CHECK(crr->ref_count.count == 3);
  TEST_CHECK(arr->ref_count.count == 3);

  gkyl_array_release(crr);
  TEST_CHECK(arr->ref_count.count == 2);
  gkyl_array_release(drr);
  TEST_CHECK(arr->ref_count.count == 1);

  gkyl_free(buff);

  gkyl_array_release(arr);
  gkyl_array_release(brr);
}

// Check numeric values as well as positive floating zero; the host copy is poisoned
// before each device read so an omitted copy cannot pass on host constructor zeros.
static void
check_numeric_zero(const struct gkyl_array *arr)
{
  for (size_t i = 0; i < arr->size * arr->ncomp; ++i) {
    switch (arr->type) {
      case GKYL_INT:
        TEST_CHECK(((const int *)arr->data)[i] == 0);
        break;
      case GKYL_LONG:
        TEST_CHECK(((const long *)arr->data)[i] == 0);
        break;
      case GKYL_FLOAT:
        TEST_CHECK(((const float *)arr->data)[i] == 0.0f);
        TEST_CHECK(!signbit(((const float *)arr->data)[i]));
        break;
      case GKYL_DOUBLE:
        TEST_CHECK(((const double *)arr->data)[i] == 0.0);
        TEST_CHECK(!signbit(((const double *)arr->data)[i]));
        break;
      default:
        TEST_CHECK(false);
        break;
    }
  }
}

static void
test_array_numeric_zero_ho(void)
{
  const enum gkyl_elem_type types[] = {GKYL_INT, GKYL_LONG, GKYL_FLOAT, GKYL_DOUBLE};
  const size_t sizes[] = {0, 1, 257, 4099}, ncomp[] = {1, 3, 17};
  for (size_t t = 0; t < sizeof(types) / sizeof(types[0]); ++t) {
    for (size_t s = 0; s < sizeof(sizes) / sizeof(sizes[0]); ++s) {
      for (size_t c = 0; c < sizeof(ncomp) / sizeof(ncomp[0]); ++c) {
        TEST_CASE_("type=%d size=%zu ncomp=%zu", types[t], sizes[s], ncomp[c]);
        // Owning host arrays cannot release a zero-length aligned allocation.
        // The external-buffer path supports an empty array without freeing data.
        struct gkyl_array *arr = sizes[s] == 0 ?
                                   gkyl_array_new_from_buff(types[t], ncomp[c], 0, 0) :
                                   gkyl_array_new(types[t], ncomp[c], sizes[s]);
        TEST_CHECK(gkyl_array_is_using_buffer(arr) == (sizes[s] == 0));
        check_numeric_zero(arr);
        gkyl_array_release(arr);
      }
    }
  }
}

// Cuda specific tests
#ifdef GKYL_HAVE_CUDA

/* Function signatures of kernel calls */
int cu_array_test_and_flip_sign(struct gkyl_array *arr);

// Leaves device memory that the next allocation of nbytes most likely reuses filled with 0xa5, so a constructor that
// skipped zeroing would hand back those bytes instead of the zero pages of a fresh context. Returns the freed block's
// address, for counting reuse.
static void *
poison_next_dev_alloc(size_t nbytes)
{
  void *blk = gkyl_cu_malloc(nbytes);
  gkyl_cu_memset(blk, 0xa5, nbytes);
  gkyl_cu_free(blk);
  return blk;
}

static void
test_array_numeric_zero_dev(void)
{
  int num_poisoned = 0, num_reused = 0;
  const enum gkyl_elem_type types[] = {GKYL_INT, GKYL_LONG, GKYL_FLOAT, GKYL_DOUBLE};
  const size_t sizes[] = {0, 1, 257, 4099}, ncomp[] = {1, 3, 17};
  for (size_t t = 0; t < sizeof(types) / sizeof(types[0]); ++t) {
    for (size_t s = 0; s < sizeof(sizes) / sizeof(sizes[0]); ++s) {
      for (size_t c = 0; c < sizeof(ncomp) / sizeof(ncomp[0]); ++c) {
        TEST_CASE_("type=%d size=%zu ncomp=%zu", types[t], sizes[s], ncomp[c]);
        // Keep the empty host placeholder external; the device constructor and
        // its release are still exercised at size zero on every stream path.
        struct gkyl_array *arr = sizes[s] == 0 ?
                                   gkyl_array_new_from_buff(types[t], ncomp[c], 0, 0) :
                                   gkyl_array_new(types[t], ncomp[c], sizes[s]);
        void *dirty = sizes[s] > 0 ? poison_next_dev_alloc(sizes[s] * arr->esznc) : 0;
        struct gkyl_array *dev = gkyl_array_cu_dev_new(types[t], ncomp[c], sizes[s]);
        num_poisoned += dirty != 0;
        num_reused += dirty != 0 && dev->data == dirty;
        TEST_CHECK(dev->size == sizes[s]);
        TEST_CHECK(dev->ncomp == ncomp[c]);
        if (sizes[s] > 0) {
          memset(arr->data, 0xa5, arr->size * arr->esznc);
          gkyl_array_copy(arr, dev);
          check_numeric_zero(arr);
        }
        gkyl_array_release(dev);

        // A fresh constructor for each path avoids a preceding synchronous read
        // accidentally establishing readiness for the stream under test.
        void *pinned = sizes[s] > 0 ? gkyl_cu_malloc_host(arr->size * arr->esznc) : 0;
        struct gkyl_array *async_host =
          gkyl_array_new_from_buff(types[t], ncomp[c], sizes[s], pinned);
        dirty = sizes[s] > 0 ? poison_next_dev_alloc(sizes[s] * arr->esznc) : 0;
        dev = gkyl_array_cu_dev_new(types[t], ncomp[c], sizes[s]);
        num_poisoned += dirty != 0;
        num_reused += dirty != 0 && dev->data == dirty;
        if (sizes[s] > 0) {
          memset(pinned, 0xa5, arr->size * arr->esznc);
          gkyl_array_copy_async(async_host, dev);
          TEST_CHECK(cudaStreamSynchronize(dev->iostream) == cudaSuccess);
          check_numeric_zero(async_host);
        }
        gkyl_array_release(dev);
        gkyl_array_release(async_host);
        if (sizes[s] > 0) {
          gkyl_cu_free_host(pinned);
        }

        struct gkyl_array *copy = gkyl_array_cu_dev_new(types[t], ncomp[c], sizes[s]);
        if (sizes[s] > 0) {
          gkyl_cu_memset(copy->data, 0x5a, copy->size * copy->esznc);
        }
        dirty = sizes[s] > 0 ? poison_next_dev_alloc(sizes[s] * arr->esznc) : 0;
        dev = gkyl_array_cu_dev_new(types[t], ncomp[c], sizes[s]);
        num_poisoned += dirty != 0;
        num_reused += dirty != 0 && dev->data == dirty;
        if (sizes[s] > 0) {
          gkyl_array_copy(copy, dev);
          memset(arr->data, 0xa5, arr->size * arr->esznc);
          gkyl_array_copy(arr, copy);
          check_numeric_zero(arr);
        }
        gkyl_array_release(copy);
        gkyl_array_release(dev);
        gkyl_array_release(arr);
      }
    }
  }
  // Informational: the zero checks above are only as strong as this reuse.
  printf(
    "\n  array_numeric_zero_dev: %d of %d device arrays reused a poisoned block\n", num_reused,
    num_poisoned
  );
}

static void
test_array_zero_immediate_op_dev(void)
{
  struct gkyl_array *dev = gkyl_array_cu_dev_new(GKYL_DOUBLE, 1, 257);
  gkyl_array_shiftc(dev, 1.0, 0);
  struct gkyl_array *arr = gkyl_array_new(GKYL_DOUBLE, 1, 257);
  gkyl_array_copy(arr, dev);
  for (size_t i = 0; i < arr->size; ++i) {
    TEST_CHECK(((const double *)arr->data)[i] == 1.0);
  }
  gkyl_array_release(arr);
  gkyl_array_release(dev);
}

static void
test_array_user_written_dev(void)
{
  // USER construction promises no initialization. Read only after an explicit write.
  struct gkyl_array *dev = gkyl_array_cu_dev_new(GKYL_USER, 7, 19);
  struct gkyl_array *arr = gkyl_array_new(GKYL_USER, 7, 19);
  memset(arr->data, 0x5a, arr->size * arr->esznc);
  gkyl_array_copy(dev, arr);
  memset(arr->data, 0xa5, arr->size * arr->esznc);
  gkyl_array_copy(arr, dev);
  for (size_t i = 0; i < arr->size * arr->esznc; ++i) {
    TEST_CHECK(((const unsigned char *)arr->data)[i] == 0x5a);
  }
  gkyl_array_release(arr);
  gkyl_array_release(dev);
}

void
test_array_base_dev()
{
  struct gkyl_array *arr_cu = gkyl_array_cu_dev_new(GKYL_DOUBLE, 1, 200);

  TEST_CHECK(arr_cu->type = GKYL_DOUBLE);
  TEST_CHECK(arr_cu->elemsz == sizeof(double));
  TEST_CHECK(arr_cu->ncomp == 1);
  TEST_CHECK(arr_cu->size == 20 * 10);
  TEST_CHECK(arr_cu->ref_count.count == 1);

  TEST_CHECK(gkyl_array_is_cu_dev(arr_cu) == true);

  // create host array and initialize it
  struct gkyl_array *arr = gkyl_array_new(GKYL_DOUBLE, 1, 200);

  gkyl_array_copy(arr, arr_cu);

  double *arrData = arr->data;
  for (unsigned i = 0; i < arr->size; ++i) {
    TEST_CHECK(arrData[i] == 0.);
    arrData[i] = (i + 0.5) * 0.1;
  }

  // copy to device
  gkyl_array_copy(arr_cu, arr);

  // reset host array
  for (unsigned i = 0; i < arr->size; ++i) {
    arrData[i] = 0.0;
  }

  // copy from device and check if things are ok
  gkyl_array_copy(arr, arr_cu);

  for (unsigned i = 0; i < arr->size; ++i) {
    TEST_CHECK(arrData[i] == (i + 0.5) * 0.1);
  }

  gkyl_array_release(arr);
  gkyl_array_release(arr_cu);
}

void
test_array_kernel_dev()
{
  // create a host array struct containing device data
  struct gkyl_array *arr_cu = gkyl_array_cu_dev_new(GKYL_DOUBLE, 1, 20);

  TEST_CHECK(arr_cu->type = GKYL_DOUBLE);
  TEST_CHECK(arr_cu->elemsz == sizeof(double));
  TEST_CHECK(arr_cu->ncomp == 1);
  TEST_CHECK(arr_cu->size == 20);
  TEST_CHECK(arr_cu->ref_count.count == 1);
  TEST_CHECK(gkyl_array_is_cu_dev(arr_cu) == true);

  // create host array and initialize it
  struct gkyl_array *arr = gkyl_array_new(GKYL_DOUBLE, arr_cu->ncomp, arr_cu->size);

  double *arrData = arr->data;
  for (unsigned i = 0; i < arr->size; ++i) {
    arrData[i] = (i + 0.5) * 0.1;
  }

  // copy arr data to device data in arr_cu
  gkyl_array_copy(arr_cu, arr);

  // create new struct arr_cu_cl that is a clone of arr_cu
  struct gkyl_array *arr_cu_cl = gkyl_array_clone(arr_cu);

  // check arr_cu on device and flip sign
  int nfail = cu_array_test_and_flip_sign(arr_cu->on_dev);
  TEST_CHECK(nfail == 0);

  // restore arr_cu by copying from arr_cu_cl, and test again
  gkyl_array_copy(arr_cu, arr_cu_cl);
  nfail = cu_array_test_and_flip_sign(arr_cu->on_dev);
  TEST_CHECK(nfail == 0);

  // check arr_cu_cl on device and flip sign
  nfail = cu_array_test_and_flip_sign(arr_cu_cl->on_dev);
  TEST_CHECK(nfail == 0);

  // copy arr_cu back to host and check
  gkyl_array_copy(arr, arr_cu);
  for (unsigned i = 0; i < arr->size; ++i) {
    TEST_CHECK(arrData[i] == -(i + 0.5) * 0.1);
  }

  // copy arr_cu_cl back to host and check
  // zero out arr first (no cheating)
  set_array_to_zero_ho(arr);
  gkyl_array_copy(arr, arr_cu_cl);
  for (unsigned i = 0; i < arr->size; ++i) {
    TEST_CHECK(arrData[i] == -(i + 0.5) * 0.1);
  }

  // release all data
  gkyl_array_release(arr_cu_cl);
  gkyl_array_release(arr);
  gkyl_array_release(arr_cu);
}

#endif

void
test_array_grid_stride_nblocks()
{
  // Element counts around and above 2^31 (no allocation): the exact ceiling below the cap.
  TEST_CHECK(gkyl_array_grid_stride_nblocks(0, 256) == 0);
  TEST_CHECK(gkyl_array_grid_stride_nblocks(1, 256) == 1);
  TEST_CHECK(gkyl_array_grid_stride_nblocks(2136866816, 256) == 8347136);
  TEST_CHECK(gkyl_array_grid_stride_nblocks(2152464384, 256) == 8408064);
  TEST_CHECK(gkyl_array_grid_stride_nblocks(2152464385, 256) == 8408065);
  // Above 2^32 elements the count is capped so that nblocks*nthreads stays below 2^32.
  int nblocks = gkyl_array_grid_stride_nblocks((size_t)1 << 40, 256);
  TEST_CHECK(nblocks == UINT32_MAX / 256);
  TEST_CHECK((uint64_t)nblocks * 256 <= UINT32_MAX);
  TEST_CHECK(gkyl_array_grid_stride_nblocks((size_t)1 << 40, 1) == INT_MAX);
}

#ifdef GKYL_HAVE_CUDA
// Read into a device array, through the pinned staging buffers: enough data that both
// buffers are filled and reused, a target with ghost cells (strict sub-slices), a
// partial sub-range, and a wider array than stored (strided copies).
void
test_grid_sub_array_read_dev(void)
{
  int ndim = 3;
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, ndim, (double[]){0, 0, 0}, (double[]){1, 1, 1}, (int[]){40, 40, 48});
  int nghost[] = {1, 2, 0};
  struct gkyl_range range, ext_range;
  gkyl_create_grid_ranges(&grid, nghost, &ext_range, &range);

  int ncomp = 64; // 40*40*48 cells * 64 * 8 B ~ 39 MB: more than both staging buffers
  const char *fname = "ctest_grid_sub_array_dev.gkyl";
  struct gkyl_array *arr = gkyl_array_new(GKYL_DOUBLE, ncomp, ext_range.volume);
  rio_test_set(arr, 0.0);
  rio_test_fill(arr, &range, ndim);
  TEST_ASSERT(GKYL_ARRAY_RIO_SUCCESS == gkyl_grid_sub_array_write(&grid, &range, 0, arr, fname));
  gkyl_array_release(arr);

  double sentinel = -3.5;
  struct gkyl_rect_grid grid2;
  struct gkyl_range sub;
  gkyl_sub_range_init(&sub, &ext_range, (int[]){5, 0, 3}, (int[]){30, 41, 47});
  const struct gkyl_range *targets[] = {&range, &sub, &ext_range};
  for (int t = 0; t < 3; ++t) {
    for (int wide = 0; wide < 2; ++wide) {
      int nc = ncomp + wide;
      struct gkyl_array *ho = gkyl_array_new(GKYL_DOUBLE, nc, ext_range.volume);
      struct gkyl_array *dev = gkyl_array_cu_dev_new(GKYL_DOUBLE, nc, ext_range.volume);
      rio_test_set(ho, sentinel);
      gkyl_array_copy(dev, ho);
      int err = gkyl_grid_sub_array_read(&grid2, targets[t], dev, fname);
      TEST_CHECK(err == GKYL_ARRAY_RIO_SUCCESS);
      gkyl_array_copy(ho, dev);
      TEST_CHECK(rio_test_check(ho, &ext_range, targets[t], &range, ncomp, sentinel));
      TEST_MSG("target %d, wide %d", t, wide);
      gkyl_array_release(dev);
      gkyl_array_release(ho);
    }
  }
  remove(fname);
}
#endif

TEST_LIST = {
  {"array_0_ho", test_array_0_ho},
  {"array_base_ho", test_array_base_ho},
  {"array_numeric_zero_ho", test_array_numeric_zero_ho},
  {"array_fetch_ho", test_array_fetch_ho},
  {"array_non_numeric_ho", test_array_non_numeric_ho},
  {"grid_sub_array_read_1_ho", test_grid_sub_array_read_1_ho},
  {"grid_sub_array_read_2_ho", test_grid_sub_array_read_2_ho},
  {"grid_sub_array_read_slices_ho", test_grid_sub_array_read_slices_ho},
  {"grid_sub_array_read_slices_ft3_ho", test_grid_sub_array_read_slices_ft3_ho},
  {"grid_array_new_from_file_1_ho", test_grid_array_new_from_file_1_ho},
  {"grid_array_new_from_file_bad_cell_count", test_grid_array_new_from_file_bad_cell_count},
  {"grid_array_read_p1_ho", test_grid_array_read_p1_ho},
  {"array_from_buff_ho", test_array_from_buff_ho},
  {"array_grid_stride_nblocks", test_array_grid_stride_nblocks},
#ifdef GKYL_HAVE_CUDA
  {"array_base_dev", test_array_base_dev},
  {"array_numeric_zero_dev", test_array_numeric_zero_dev},
  {"array_zero_immediate_op_dev", test_array_zero_immediate_op_dev},
  {"array_user_written_dev", test_array_user_written_dev},
  {"array_kernel_dev", test_array_kernel_dev},
  {"grid_sub_array_read_dev", test_grid_sub_array_read_dev},
#endif
  {NULL, NULL}
};
