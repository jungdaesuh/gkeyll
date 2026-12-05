// Reads of array files (gkyl_grid_sub_array_read) into ranges whose innermost direction
// is not contiguous in memory: a range deflated from a parent keeps the strides of the
// parent, so adjacent cells of the range are not adjacent elements of the array. The
// cells read must land in their own elements, and the elements between them (outside
// the range) must be left untouched. Both single-block (file type 1) and multi-block
// (file type 3) files are read.
#include <acutest.h>

#include <stdint.h>
#include <stdio.h>

#include <gkyl_array.h>
#include <gkyl_array_rio.h>
#include <gkyl_array_rio_priv.h>
#include <gkyl_elem_type_priv.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>

static const double sentinel = -1.0;

// Value stored in component k of the file cell at idx.
static double
val_of(const int *idx, int ndim, int k)
{
  double v = 10.0 + k;
  for (int d = 0; d < ndim; ++d) {
    v = 100.0 * v + idx[d];
  }
  return v;
}

// An array over 'range' (laid out as its own range) filled with val_of.
static struct gkyl_array *
file_array_new(const struct gkyl_range *range, int ncomp)
{
  struct gkyl_array *arr = gkyl_array_new(GKYL_DOUBLE, ncomp, range->volume);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, range);
  while (gkyl_range_iter_next(&iter)) {
    double *d = gkyl_array_fetch(arr, gkyl_range_idx(range, iter.idx));
    for (int k = 0; k < ncomp; ++k) {
      d[k] = val_of(iter.idx, range->ndim, k);
    }
  }
  return arr;
}

// Write the cells of 'range' of arr (laid out as range) as a file of two blocks split
// along the first direction, laid out as a parallel write on two ranks lays it out.
static void
write_two_blocks(
  const struct gkyl_rect_grid *grid, const struct gkyl_range *range, const struct gkyl_array *arr,
  const char *fname
)
{
  FILE *fp = fopen(fname, "wb");
  TEST_ASSERT(fp != NULL);
  gkyl_grid_sub_array_header_write_fp(
    grid,
    &(struct gkyl_array_header_info){
      .file_type = gkyl_file_type_int[GKYL_MULTI_RANGE_DATA_FILE],
      .etype = arr->type,
      .esznc = arr->esznc,
      .tot_cells = range->volume,
    },
    fp
  );
  uint64_t nrange = 2;
  fwrite(&nrange, sizeof(uint64_t), 1, fp);
  int mid = (range->lower[0] + range->upper[0]) / 2;
  for (int b = 0; b < 2; ++b) {
    int lo[GKYL_MAX_DIM], up[GKYL_MAX_DIM];
    for (int d = 0; d < range->ndim; ++d) {
      lo[d] = range->lower[d];
      up[d] = range->upper[d];
    }
    if (b == 0) {
      up[0] = mid;
    } else {
      lo[0] = mid + 1;
    }
    struct gkyl_range blk;
    gkyl_sub_range_init(&blk, range, lo, up);
    uint64_t loidx[GKYL_MAX_DIM], upidx[GKYL_MAX_DIM], sz = blk.volume;
    for (int d = 0; d < range->ndim; ++d) {
      loidx[d] = lo[d];
      upidx[d] = up[d];
    }
    fwrite(loidx, sizeof(uint64_t), range->ndim, fp);
    fwrite(upidx, sizeof(uint64_t), range->ndim, fp);
    fwrite(&sz, sizeof(uint64_t), 1, fp);
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &blk);
    while (gkyl_range_iter_next(&iter)) {
      fwrite(gkyl_array_cfetch(arr, gkyl_range_idx(&blk, iter.idx)), arr->esznc, 1, fp);
    }
  }
  fclose(fp);
}

// Read fname into the slice of an array laid out as parent (on the host or the device)
// whose elements all hold the sentinel, and check every element: the file values on the
// cells of the slice, the sentinel everywhere else.
static void
check_slice_read(
  const char *fname, const struct gkyl_range *parent, const struct gkyl_range *slice, int ncomp,
  bool use_gpu, const char *label
)
{
  struct gkyl_array *dest_ho = gkyl_array_new(GKYL_DOUBLE, ncomp, parent->volume);
  struct gkyl_array *expect = gkyl_array_new(GKYL_DOUBLE, ncomp, parent->volume);
  for (long i = 0; i < parent->volume * ncomp; ++i) {
    ((double *)dest_ho->data)[i] = sentinel;
    ((double *)expect->data)[i] = sentinel;
  }
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, slice);
  while (gkyl_range_iter_next(&iter)) {
    double *e = gkyl_array_fetch(expect, gkyl_range_idx(slice, iter.idx));
    for (int k = 0; k < ncomp; ++k) {
      e[k] = val_of(iter.idx, slice->ndim, k);
    }
  }

  struct gkyl_array *dest = dest_ho;
  if (use_gpu) {
    dest = gkyl_array_cu_dev_new(GKYL_DOUBLE, ncomp, parent->volume);
    gkyl_array_copy(dest, dest_ho);
  }
  struct gkyl_rect_grid fgrid;
  int status = gkyl_grid_sub_array_read(&fgrid, slice, dest, fname);
  TEST_CHECK(status == GKYL_ARRAY_RIO_SUCCESS);
  TEST_MSG("%s: status %d", label, status);
  if (use_gpu) {
    gkyl_array_copy(dest_ho, dest);
    gkyl_array_release(dest);
  }

  long wrong = 0, wrong_outside = 0;
  for (long i = 0; i < parent->volume * ncomp; ++i) {
    double v = ((const double *)dest_ho->data)[i], e = ((const double *)expect->data)[i];
    wrong += v != e;
    wrong_outside += v != e && e == sentinel;
  }
  TEST_CHECK(wrong == 0);
  TEST_MSG("%s: %ld wrong elements, %ld of them outside the slice", label, wrong, wrong_outside);

  gkyl_array_release(expect);
  gkyl_array_release(dest_ho);
}

// The case of the review: four cells read into a 1D slice of stride three (the second
// column of a 4x3 parent), with sentinel neighbors on both sides of every cell.
static void
check_stride3_1d(bool use_gpu)
{
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 1, (double[]){0}, (double[]){4}, (int[]){4});
  struct gkyl_range file_range, parent, slice;
  gkyl_range_init_from_shape1(&file_range, 1, (int[]){4});
  gkyl_range_init_from_shape1(&parent, 2, (int[]){4, 3});
  gkyl_range_deflate(&slice, &parent, (int[]){0, 1}, (int[]){0, 2});
  TEST_CHECK(slice.ndim == 1 && slice.volume == 4);

  for (int ncomp = 1; ncomp <= 2; ++ncomp) {
    struct gkyl_array *src = file_array_new(&file_range, ncomp);
    const char *f1 = "ctest_array_rio_stride_ft1.gkyl";
    const char *f3 = "ctest_array_rio_stride_ft3.gkyl";
    TEST_CHECK(0 == gkyl_grid_sub_array_write(&grid, &file_range, 0, src, f1));
    write_two_blocks(&grid, &file_range, src, f3);
    check_slice_read(f1, &parent, &slice, ncomp, use_gpu, "1D stride 3, single block");
    check_slice_read(f3, &parent, &slice, ncomp, use_gpu, "1D stride 3, two blocks");
    remove(f1);
    remove(f3);
    gkyl_array_release(src);
  }
}

// A 2D slice (3x4) of a 3D parent (3x4x5) deflated at the innermost direction: innermost
// stride 5, outer stride 20. Also a slice deflated at the middle direction (innermost
// stride 1, outer stride 20): runs along the innermost direction, never merged across
// the outer one. And a sub-range of the 2D slice, read from a file of the whole slice.
static void
check_strided_2d(bool use_gpu)
{
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 2, (double[]){0, 0}, (double[]){1, 1}, (int[]){3, 4});
  struct gkyl_range file_range, parent, slice_in, parent_mid, slice_mid;
  gkyl_range_init_from_shape1(&file_range, 2, (int[]){3, 4});
  gkyl_range_init_from_shape1(&parent, 3, (int[]){3, 4, 5});
  gkyl_range_deflate(&slice_in, &parent, (int[]){0, 0, 1}, (int[]){0, 0, 3});
  gkyl_range_init_from_shape1(&parent_mid, 3, (int[]){3, 5, 4});
  gkyl_range_deflate(&slice_mid, &parent_mid, (int[]){0, 1, 0}, (int[]){0, 2, 0});
  TEST_CHECK(slice_in.volume == 12 && slice_mid.volume == 12);

  struct gkyl_range sub;
  gkyl_sub_range_init(&sub, &slice_in, (int[]){2, 2}, (int[]){3, 3});

  struct gkyl_array *src = file_array_new(&file_range, 3);
  const char *f1 = "ctest_array_rio_stride2d_ft1.gkyl";
  const char *f3 = "ctest_array_rio_stride2d_ft3.gkyl";
  TEST_CHECK(0 == gkyl_grid_sub_array_write(&grid, &file_range, 0, src, f1));
  write_two_blocks(&grid, &file_range, src, f3);
  check_slice_read(f1, &parent, &slice_in, 3, use_gpu, "2D inner stride 5, single block");
  check_slice_read(f3, &parent, &slice_in, 3, use_gpu, "2D inner stride 5, two blocks");
  check_slice_read(f1, &parent_mid, &slice_mid, 3, use_gpu, "2D outer stride 20, single block");
  check_slice_read(f3, &parent_mid, &slice_mid, 3, use_gpu, "2D outer stride 20, two blocks");
  check_slice_read(f1, &parent, &sub, 3, use_gpu, "2D strided sub-range, single block");
  check_slice_read(f3, &parent, &sub, 3, use_gpu, "2D strided sub-range, two blocks");
  remove(f1);
  remove(f3);
  gkyl_array_release(src);
}

static void
test_strided_read_ho(void)
{
  check_stride3_1d(false);
  check_strided_2d(false);
}

#ifdef GKYL_HAVE_CUDA
static void
test_strided_read_dev(void)
{
  check_stride3_1d(true);
  check_strided_2d(true);
}
#endif

TEST_LIST = {
  {"strided_read_ho", test_strided_read_ho},
#ifdef GKYL_HAVE_CUDA
  {"strided_read_dev", test_strided_read_dev},
#endif
  {NULL, NULL}
};
