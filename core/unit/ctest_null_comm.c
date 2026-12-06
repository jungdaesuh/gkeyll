#include <acutest.h>

#include <gkyl_array_rio.h>
#include <gkyl_comm_io.h>
#include <gkyl_elem_type_priv.h>
#include <gkyl_alloc.h>
#include <gkyl_array_ops.h>
#include <gkyl_null_comm.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>

#include <string.h>

void
test_null_comm_1d_ho()
{
  struct gkyl_range range;
  gkyl_range_init(&range, 1, (int[]){1}, (int[]){100});

  int cuts[] = {1};
  struct gkyl_rect_decomp *decomp = gkyl_rect_decomp_new_from_cuts(range.ndim, cuts, &range);

  struct gkyl_comm *comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.decomp = decomp});

  TEST_CHECK(strcmp(comm->id, "null_comm") == 0);
  TEST_CHECK(comm->has_decomp);

  int rank;
  gkyl_comm_get_rank(comm, &rank);
  TEST_CHECK(rank == 0);

  int sz;
  gkyl_comm_get_size(comm, &sz);
  TEST_CHECK(sz == 1);

  double out[3], inp[3] = {2.0, 4.0, 8.0};
  gkyl_comm_allreduce(comm, GKYL_DOUBLE, GKYL_MIN, 3, inp, out);

  for (int i = 0; i < 3; ++i) {
    TEST_CHECK(out[i] == inp[i]);
  }

  int nghost[] = {1};
  struct gkyl_range local, local_ext;
  gkyl_create_ranges(&decomp->ranges[rank], nghost, &local_ext, &local);

  struct gkyl_array *arr = gkyl_array_new(GKYL_DOUBLE, range.ndim, local_ext.volume);
  gkyl_array_clear(arr, 200005);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    long idx = gkyl_range_idx(&local, iter.idx);
    double *f = gkyl_array_fetch(arr, idx);
    f[0] = iter.idx[0];
  }

  int per_dirs[] = {0};
  gkyl_comm_array_per_sync(comm, &local, &local_ext, 1, per_dirs, arr);

  int idx[GKYL_MAX_DIM] = {0};

  for (int d = 0; d < local.ndim; ++d) {
    int ncell = gkyl_range_shape(&local, d);

    gkyl_range_iter_init(&iter, &local_ext);
    while (gkyl_range_iter_next(&iter)) {
      if (!gkyl_range_contains_idx(&local, iter.idx)) {
        long lidx = gkyl_range_idx(&local_ext, iter.idx);

        for (int n = 0; n < local.ndim; ++n) {
          idx[n] = iter.idx[n];
        }
        if (idx[d] > local.upper[d]) {
          idx[d] = idx[d] - ncell;
        } else {
          idx[d] = idx[d] + ncell;
        }

        const double *f = gkyl_array_cfetch(arr, lidx);
        TEST_CHECK(idx[0] == f[0]);
      }
    }
  }

  gkyl_rect_decomp_release(decomp);
  gkyl_comm_release(comm);
  gkyl_array_release(arr);
}

void
test_null_comm_allgather_1d_ho()
{
  struct gkyl_range range;
  gkyl_range_init(&range, 1, (int[]){1}, (int[]){100});

  int cuts[] = {1};
  struct gkyl_rect_decomp *decomp = gkyl_rect_decomp_new_from_cuts(range.ndim, cuts, &range);

  struct gkyl_comm *comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.decomp = decomp});

  int rank, sz;
  gkyl_comm_get_rank(comm, &rank);
  gkyl_comm_get_size(comm, &sz);

  int nghost[] = {1};
  struct gkyl_range local, local_ext;
  gkyl_create_ranges(&decomp->ranges[rank], nghost, &local_ext, &local);

  struct gkyl_array *arr = gkyl_array_new(GKYL_DOUBLE, range.ndim, local_ext.volume);
  gkyl_array_clear(arr, 200005);

  struct gkyl_range_iter iter;

  // Test gkyl_comm_array_allgather

  struct gkyl_array *arr_recv = gkyl_array_new(GKYL_DOUBLE, range.ndim, local_ext.volume);
  gkyl_comm_array_allgather(comm, &local, &local, arr, arr_recv);

  for (int d = 0; d < local.ndim; ++d) {
    gkyl_range_iter_init(&iter, &local_ext);
    while (gkyl_range_iter_next(&iter)) {
      long lidx = gkyl_range_idx(&local_ext, iter.idx);
      const double *arr_c = gkyl_array_cfetch(arr, lidx);
      const double *arr_recv_c = gkyl_array_cfetch(arr_recv, lidx);
      TEST_CHECK(arr_c[d] == arr_recv_c[d]);
    }
  }

  // Test gkyl_comm_array_allgather_host

  gkyl_array_clear(arr_recv, 0);
  gkyl_comm_array_allgather_host(comm, &local, &local, arr, arr_recv);
  for (int d = 0; d < local.ndim; ++d) {
    gkyl_range_iter_init(&iter, &local_ext);
    while (gkyl_range_iter_next(&iter)) {
      long lidx = gkyl_range_idx(&local_ext, iter.idx);
      const double *arr_c = gkyl_array_cfetch(arr, lidx);
      const double *arr_recv_c = gkyl_array_cfetch(arr_recv, lidx);
      TEST_CHECK(arr_c[d] == arr_recv_c[d]);
    }
  }

  gkyl_rect_decomp_release(decomp);
  gkyl_comm_release(comm);
  gkyl_array_release(arr);
  gkyl_array_release(arr_recv);
}

void
test_null_comm_bcast_1d_ho()
{
  struct gkyl_range range;
  gkyl_range_init(&range, 1, (int[]){1}, (int[]){100});

  int cuts[] = {1};
  struct gkyl_rect_decomp *decomp = gkyl_rect_decomp_new_from_cuts(range.ndim, cuts, &range);

  struct gkyl_comm *comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.decomp = decomp});

  int rank, sz;
  gkyl_comm_get_rank(comm, &rank);
  gkyl_comm_get_size(comm, &sz);

  int nghost[] = {1};
  struct gkyl_range local, local_ext;
  gkyl_create_ranges(&decomp->ranges[rank], nghost, &local_ext, &local);

  struct gkyl_array *arr = gkyl_array_new(GKYL_DOUBLE, range.ndim, local_ext.volume);
  struct gkyl_array *arr_recv = gkyl_array_new(GKYL_DOUBLE, range.ndim, local_ext.volume);

  gkyl_array_clear(arr, 200005);

  struct gkyl_range_iter iter;
  // Test gkyl_comm_array_bcast
  int bcast_rank = 0;
  gkyl_array_clear(arr_recv, 0);
  gkyl_comm_array_bcast(comm, arr, arr_recv, bcast_rank);
  for (int d = 0; d < local.ndim; ++d) {
    gkyl_range_iter_init(&iter, &local_ext);
    while (gkyl_range_iter_next(&iter)) {
      long lidx = gkyl_range_idx(&local_ext, iter.idx);
      const double *arr_c = gkyl_array_cfetch(arr, lidx);
      const double *arr_recv_c = gkyl_array_cfetch(arr_recv, lidx);
      TEST_CHECK(arr_c[d] == arr_recv_c[d]);
    }
  }

  // Test gkyl_comm_array_bcast_host

  gkyl_array_clear(arr_recv, 0);
  gkyl_comm_array_bcast_host(comm, arr, arr_recv, bcast_rank);
  for (int d = 0; d < local.ndim; ++d) {
    gkyl_range_iter_init(&iter, &local_ext);
    while (gkyl_range_iter_next(&iter)) {
      long lidx = gkyl_range_idx(&local_ext, iter.idx);
      const double *arr_c = gkyl_array_cfetch(arr, lidx);
      const double *arr_recv_c = gkyl_array_cfetch(arr_recv, lidx);
      TEST_CHECK(arr_c[d] == arr_recv_c[d]);
    }
  }

  gkyl_rect_decomp_release(decomp);
  gkyl_comm_release(comm);
  gkyl_array_release(arr);
  gkyl_array_release(arr_recv);
}

void
test_null_comm_2d_ho()
{
  struct gkyl_range range;
  gkyl_range_init(&range, 2, (int[]){1, 1}, (int[]){4, 4});

  int cuts[] = {1, 1};
  struct gkyl_rect_decomp *decomp = gkyl_rect_decomp_new_from_cuts(range.ndim, cuts, &range);

  struct gkyl_comm *comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.decomp = decomp});

  int rank;
  gkyl_comm_get_rank(comm, &rank);

  int nghost[] = {1, 1};
  struct gkyl_range local, local_ext;
  gkyl_create_ranges(&decomp->ranges[rank], nghost, &local_ext, &local);

  struct gkyl_range local_x[2], local_ext_x[2];
  gkyl_create_ranges(&decomp->ranges[rank], (int[]){nghost[0], 0}, &local_ext_x[0], &local_x[0]);

  gkyl_create_ranges(&decomp->ranges[rank], (int[]){0, nghost[1]}, &local_ext_x[1], &local_x[1]);

  struct gkyl_array *arr = gkyl_array_new(GKYL_DOUBLE, range.ndim, local_ext.volume);
  gkyl_array_clear(arr, 200005);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    long idx = gkyl_range_idx(&local, iter.idx);
    double *f = gkyl_array_fetch(arr, idx);

    for (int d = 0; d < local.ndim; ++d) {
      f[d] = iter.idx[d];
    }
  }

  int per_dirs[] = {0, 1};
  gkyl_comm_array_per_sync(comm, &local, &local_ext, 2, per_dirs, arr);

  int idx[GKYL_MAX_DIM] = {0};
  int count = 0;

  for (int d = 0; d < local.ndim; ++d) {
    int ncell = gkyl_range_shape(&local, d);

    gkyl_range_iter_init(&iter, &local_ext_x[d]);
    while (gkyl_range_iter_next(&iter)) {
      if (!gkyl_range_contains_idx(&local, iter.idx)) {
        long lidx = gkyl_range_idx(&local_ext, iter.idx);

        for (int n = 0; n < local.ndim; ++n) {
          idx[n] = iter.idx[n];
        }
        if (idx[d] > local.upper[d]) {
          idx[d] = idx[d] - ncell;
        } else {
          idx[d] = idx[d] + ncell;
        }

        const double *f = gkyl_array_cfetch(arr, lidx);
        for (int n = 0; n < local.ndim; ++n) {
          TEST_CHECK(idx[n] == f[n]);
        }
      }
    }
  }

  gkyl_rect_decomp_release(decomp);
  gkyl_comm_release(comm);
  gkyl_array_release(arr);
}

void
test_null_comm_bcast_2d_ho()
{
  struct gkyl_range range;
  gkyl_range_init(&range, 2, (int[]){1, 1}, (int[]){4, 4});

  int cuts[] = {1, 1};
  struct gkyl_rect_decomp *decomp = gkyl_rect_decomp_new_from_cuts(range.ndim, cuts, &range);

  struct gkyl_comm *comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.decomp = decomp});

  int rank;
  gkyl_comm_get_rank(comm, &rank);

  int nghost[] = {1, 1};
  struct gkyl_range local, local_ext;
  gkyl_create_ranges(&decomp->ranges[rank], nghost, &local_ext, &local);

  struct gkyl_range local_x[2], local_ext_x[2];
  gkyl_create_ranges(&decomp->ranges[rank], (int[]){nghost[0], 0}, &local_ext_x[0], &local_x[0]);

  gkyl_create_ranges(&decomp->ranges[rank], (int[]){0, nghost[1]}, &local_ext_x[1], &local_x[1]);

  struct gkyl_array *arr = gkyl_array_new(GKYL_DOUBLE, range.ndim, local_ext.volume);
  struct gkyl_array *arr_recv = gkyl_array_new(GKYL_DOUBLE, range.ndim, local_ext.volume);
  gkyl_array_clear(arr, 200005);

  struct gkyl_range_iter iter;
  // Test gkyl_comm_array_bcast
  int bcast_rank = 0;
  gkyl_array_clear(arr_recv, 0);
  gkyl_comm_array_bcast(comm, arr, arr_recv, bcast_rank);
  for (int d = 0; d < local.ndim; ++d) {
    gkyl_range_iter_init(&iter, &local_ext);
    while (gkyl_range_iter_next(&iter)) {
      long lidx = gkyl_range_idx(&local_ext, iter.idx);
      const double *arr_c = gkyl_array_cfetch(arr, lidx);
      const double *arr_recv_c = gkyl_array_cfetch(arr_recv, lidx);
      TEST_CHECK(arr_c[d] == arr_recv_c[d]);
    }
  }

  // Test gkyl_comm_array_bcast_host

  gkyl_array_clear(arr_recv, 0);
  gkyl_comm_array_bcast_host(comm, arr, arr_recv, bcast_rank);
  for (int d = 0; d < local.ndim; ++d) {
    gkyl_range_iter_init(&iter, &local_ext);
    while (gkyl_range_iter_next(&iter)) {
      long lidx = gkyl_range_idx(&local_ext, iter.idx);
      const double *arr_c = gkyl_array_cfetch(arr, lidx);
      const double *arr_recv_c = gkyl_array_cfetch(arr_recv, lidx);
      TEST_CHECK(arr_c[d] == arr_recv_c[d]);
    }
  }

  gkyl_rect_decomp_release(decomp);
  gkyl_comm_release(comm);
  gkyl_array_release(arr);
  gkyl_array_release(arr_recv);
}

void
test_null_comm_allgather_2d_ho()
{
  struct gkyl_range range;
  gkyl_range_init(&range, 2, (int[]){1, 1}, (int[]){4, 4});

  int cuts[] = {1, 1};
  struct gkyl_rect_decomp *decomp = gkyl_rect_decomp_new_from_cuts(range.ndim, cuts, &range);

  struct gkyl_comm *comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.decomp = decomp});

  int rank;
  gkyl_comm_get_rank(comm, &rank);

  int nghost[] = {1, 1};
  struct gkyl_range local, local_ext;
  gkyl_create_ranges(&decomp->ranges[rank], nghost, &local_ext, &local);

  struct gkyl_range local_x[2], local_ext_x[2];
  gkyl_create_ranges(&decomp->ranges[rank], (int[]){nghost[0], 0}, &local_ext_x[0], &local_x[0]);

  gkyl_create_ranges(&decomp->ranges[rank], (int[]){0, nghost[1]}, &local_ext_x[1], &local_x[1]);

  struct gkyl_array *arr = gkyl_array_new(GKYL_DOUBLE, range.ndim, local_ext.volume);
  struct gkyl_array *arr_recv = gkyl_array_new(GKYL_DOUBLE, range.ndim, local_ext.volume);
  gkyl_array_clear(arr, 200005);

  struct gkyl_range_iter iter;

  // Test gkyl_comm_array_allgather

  gkyl_comm_array_allgather(comm, &local, &local, arr, arr_recv);

  for (int d = 0; d < local.ndim; ++d) {
    gkyl_range_iter_init(&iter, &local_ext);
    while (gkyl_range_iter_next(&iter)) {
      long lidx = gkyl_range_idx(&local_ext, iter.idx);
      const double *arr_c = gkyl_array_cfetch(arr, lidx);
      const double *arr_recv_c = gkyl_array_cfetch(arr_recv, lidx);
      TEST_CHECK(arr_c[d] == arr_recv_c[d]);
    }
  }

  // Test gkyl_comm_array_allgather_host

  gkyl_array_clear(arr_recv, 0);
  gkyl_comm_array_allgather_host(comm, &local, &local, arr, arr_recv);
  for (int d = 0; d < local.ndim; ++d) {
    gkyl_range_iter_init(&iter, &local_ext);
    while (gkyl_range_iter_next(&iter)) {
      long lidx = gkyl_range_idx(&local_ext, iter.idx);
      const double *arr_c = gkyl_array_cfetch(arr, lidx);
      const double *arr_recv_c = gkyl_array_cfetch(arr_recv, lidx);
      TEST_CHECK(arr_c[d] == arr_recv_c[d]);
    }
  }

  gkyl_rect_decomp_release(decomp);
  gkyl_comm_release(comm);
  gkyl_array_release(arr);
  gkyl_array_release(arr_recv);
}

void
test_null_comm_io_2d_ho()
{
  int cells[] = {32, 32};
  struct gkyl_range range;
  gkyl_range_init_from_shape1(&range, 2, cells);

  int cuts[] = {1, 1};
  struct gkyl_rect_decomp *decomp = gkyl_rect_decomp_new_from_cuts(range.ndim, cuts, &range);

  struct gkyl_comm *comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.decomp = decomp});

  double lower[] = {0.0, 0.5}, upper[] = {1.0, 2.5};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 2, lower, upper, cells);

  int rank;
  gkyl_comm_get_rank(comm, &rank);

  int nghost[] = {1, 1};
  struct gkyl_range local, local_ext;
  gkyl_create_ranges(&decomp->ranges[rank], nghost, &local_ext, &local);

  struct gkyl_array *arr = gkyl_array_new(GKYL_DOUBLE, range.ndim, local_ext.volume);
  gkyl_array_clear(arr, 1.5);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    long idx = gkyl_range_idx(&local, iter.idx);
    double *f = gkyl_array_fetch(arr, idx);

    double xc[GKYL_MAX_DIM] = {0.0};
    gkyl_rect_grid_cell_center(&grid, iter.idx, xc);
    f[0] = sin(2 * M_PI * xc[0]) * sin(2 * M_PI * xc[1]);
    f[1] = cos(2 * M_PI * xc[0]) * sin(2 * M_PI * xc[1]);
  }

  int status;
  status = gkyl_comm_array_write(comm, &grid, &local, 0, arr, "ctest_null_comm_io_2d.gkyl");

  struct gkyl_array *arr_rw = gkyl_array_new(GKYL_DOUBLE, range.ndim, local_ext.volume);
  status = gkyl_comm_array_read(comm, &grid, &local, arr_rw, "ctest_null_comm_io_2d.gkyl");
  TEST_CHECK(status == 0);

  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    long idx = gkyl_range_idx(&local, iter.idx);
    const double *f = gkyl_array_cfetch(arr, idx);
    const double *frw = gkyl_array_cfetch(arr_rw, idx);

    TEST_CHECK(gkyl_compare_double(f[0], frw[0], 1e-15));
    TEST_CHECK(gkyl_compare_double(f[1], frw[1], 1e-15));
  }

  gkyl_rect_decomp_release(decomp);
  gkyl_comm_release(comm);
  gkyl_array_release(arr);
  gkyl_array_release(arr_rw);
}

void
test_null_comm_io_p1_p4_ho(void)
{
  struct gkyl_rect_grid grid;
  struct gkyl_array_header_info hdr;
  gkyl_grid_sub_array_header_read(&grid, &hdr, "core/data/unit/ser-euler_riem_2d_hllc-euler_1.gkyl");

  size_t nc = hdr.esznc / gkyl_elem_type_size[hdr.etype];

  int nghost[] = {1, 2};
  struct gkyl_range range, ext_range;
  gkyl_create_grid_ranges(&grid, nghost, &ext_range, &range);

  int cuts[] = {1, 1};
  struct gkyl_rect_decomp *decomp = gkyl_rect_decomp_new_from_cuts(range.ndim, cuts, &range);

  struct gkyl_comm *comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.decomp = decomp});

  struct gkyl_array *s_arr = gkyl_array_new(hdr.etype, nc, ext_range.volume);
  gkyl_array_clear(s_arr, 0.0);

  int status;
  status = gkyl_grid_sub_array_read(
    &grid, &range, s_arr, "core/data/unit/ser-euler_riem_2d_hllc-euler_1.gkyl"
  );

  TEST_CHECK(0 == status);

  struct gkyl_array *p_arr = gkyl_array_new(hdr.etype, nc, ext_range.volume);
  gkyl_array_clear(p_arr, 0.0);

  status = gkyl_comm_array_read(
    comm, &grid, &range, p_arr, "core/data/unit/euler_riem_2d_hllc-euler_1.gkyl"
  );

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &range);
  while (gkyl_range_iter_next(&iter)) {
    const double *s_dat = gkyl_array_cfetch(s_arr, gkyl_range_idx(&range, iter.idx));
    const double *p_dat = gkyl_array_cfetch(p_arr, gkyl_range_idx(&range, iter.idx));

    for (int c = 0; c < nc; ++c) {
      TEST_CHECK(gkyl_compare_double(s_dat[c], p_dat[c], 1e-14));
    }
  }

  TEST_CHECK(0 == status);

  gkyl_array_header_info_release(&hdr);
  gkyl_rect_decomp_release(decomp);
  gkyl_comm_release(comm);
  gkyl_array_release(s_arr);
  gkyl_array_release(p_arr);
}

// The former periodic sync of every direction of an array, in order, each skin copied through a
// buffer into the opposite ghost; with_corners selects the skin/ghost ranges that include corners.
static void
null_comm_per_sync_buffered_ref(
  struct gkyl_array *arr, const struct gkyl_range *local_ext, const int *nghost, bool with_corners
)
{
  char *buff = gkyl_malloc(local_ext->volume * arr->esznc);
  for (int d = 0; d < local_ext->ndim; ++d) {
    struct gkyl_range lower_skin, lower_ghost, upper_skin, upper_ghost;
    if (with_corners) {
      gkyl_skin_ghost_with_corners_ranges(
        &lower_skin, &lower_ghost, d, GKYL_LOWER_EDGE, local_ext, nghost
      );
      gkyl_skin_ghost_with_corners_ranges(
        &upper_skin, &upper_ghost, d, GKYL_UPPER_EDGE, local_ext, nghost
      );
    } else {
      gkyl_skin_ghost_ranges(&lower_skin, &lower_ghost, d, GKYL_LOWER_EDGE, local_ext, nghost);
      gkyl_skin_ghost_ranges(&upper_skin, &upper_ghost, d, GKYL_UPPER_EDGE, local_ext, nghost);
    }
    gkyl_array_copy_to_buffer(buff, arr, &lower_skin);
    gkyl_array_copy_from_buffer(arr, buff, &upper_ghost);
    gkyl_array_copy_to_buffer(buff, arr, &upper_skin);
    gkyl_array_copy_from_buffer(arr, buff, &lower_ghost);
  }
  gkyl_free(buff);
}

// The value of component comp in the cell idx before the sync, distinct for every cell and
// component of the test grids: 10^6 comp + the digits of idx in base 100 (100 i + j in 2-D,
// 10^4 i + 100 j + k in 3-D).
static double
null_comm_per_sync_value(int ndim, const int *idx, int comp)
{
  double val = 0.0;
  for (int d = 0; d < ndim; ++d) {
    val = 100.0 * val + idx[d];
  }
  return 1.0e6 * comp + val;
}

// The periodic sync written out cell by cell, for grids with at least as many cells as ghost
// layers in every direction: a ghost cell outside the local range in one direction holds the value
// of the cell its index wraps to; a ghost cell outside it in several directions (an edge or corner
// ghost) does so only with corners, and otherwise keeps its value.
static void
null_comm_per_sync_wrapped_ref(
  struct gkyl_array *arr, const struct gkyl_range *local, const struct gkyl_range *local_ext,
  bool with_corners
)
{
  int ndim = local_ext->ndim;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, local_ext);
  while (gkyl_range_iter_next(&iter)) {
    int wrapped[GKYL_MAX_DIM];
    int nout = 0;
    for (int d = 0; d < ndim; ++d) {
      int ncells = local->upper[d] - local->lower[d] + 1;
      wrapped[d] = iter.idx[d];
      if (iter.idx[d] < local->lower[d]) {
        wrapped[d] += ncells;
        nout += 1;
      } else if (iter.idx[d] > local->upper[d]) {
        wrapped[d] -= ncells;
        nout += 1;
      }
    }
    const int *src = (nout == 1 || (nout > 1 && with_corners)) ? wrapped : iter.idx;
    double *val = gkyl_array_fetch(arr, gkyl_range_idx(local_ext, iter.idx));
    for (int c = 0; c < arr->ncomp; ++c) {
      val[c] = null_comm_per_sync_value(ndim, src, c);
    }
  }
}

// Periodic sync in every direction of a grid with the given cells and ghost layers and an array
// with ncomp components, against the former copies through a buffer, which read each skin as it
// was before the sync: a direction with fewer cells than ghost layers, where a skin reaches into
// the opposite ghost, must give the same values; a direction with as many ghost layers as cells is
// synced by direct copies. With sync_corners the communicator also runs the pass over the ranges
// with corners, which fills the edge and corner ghosts. Where every direction has at least as many
// cells as ghost layers, the result is also compared with the cell-by-cell periodic values.
static void
null_comm_per_sync_check(
  int ndim, const int *cells, const int *nghost, int ncomp, bool sync_corners, bool use_gpu
)
{
  int lower[GKYL_MAX_DIM], cuts[GKYL_MAX_DIM], per_dirs[GKYL_MAX_DIM];
  bool wraps_once = true;
  for (int d = 0; d < ndim; ++d) {
    lower[d] = 1;
    cuts[d] = 1;
    per_dirs[d] = d;
    wraps_once = wraps_once && cells[d] >= nghost[d];
  }
  struct gkyl_range range;
  gkyl_range_init(&range, ndim, lower, cells);
  struct gkyl_rect_decomp *decomp = gkyl_rect_decomp_new_from_cuts(ndim, cuts, &range);
  struct gkyl_comm *comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){
    .decomp = decomp,
    .use_gpu = use_gpu,
    .sync_corners = sync_corners,
  });
  struct gkyl_range local, local_ext;
  gkyl_create_ranges(&decomp->ranges[0], nghost, &local_ext, &local);

  struct gkyl_array *arr_h = gkyl_array_new(GKYL_DOUBLE, ncomp, local_ext.volume);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local_ext);
  while (gkyl_range_iter_next(&iter)) {
    double *val = gkyl_array_fetch(arr_h, gkyl_range_idx(&local_ext, iter.idx));
    for (int c = 0; c < ncomp; ++c) {
      val[c] = null_comm_per_sync_value(ndim, iter.idx, c);
    }
  }
  size_t nbytes = local_ext.volume * arr_h->esznc;

  // The former sync: the pass without corners, then (sync_corners) the pass with corners.
  struct gkyl_array *expected = gkyl_array_new(GKYL_DOUBLE, ncomp, local_ext.volume);
  gkyl_array_copy(expected, arr_h);
  null_comm_per_sync_buffered_ref(expected, &local_ext, nghost, false);
  if (sync_corners) {
    null_comm_per_sync_buffered_ref(expected, &local_ext, nghost, true);
  }

  struct gkyl_array *arr = arr_h;
#ifdef GKYL_HAVE_CUDA
  if (use_gpu) {
    arr = gkyl_array_cu_dev_new(GKYL_DOUBLE, ncomp, local_ext.volume);
    gkyl_array_copy(arr, arr_h);
  }
#endif
  gkyl_comm_array_per_sync(comm, &local, &local_ext, ndim, per_dirs, arr);
#ifdef GKYL_HAVE_CUDA
  if (use_gpu) {
    gkyl_array_copy(arr_h, arr);
    gkyl_array_release(arr);
  }
#endif
  TEST_CHECK(memcmp(arr_h->data, expected->data, nbytes) == 0);
  TEST_MSG(
    "%d-D, cells {%d, %d, %d}, ghosts {%d, %d, %d} (first %d used), %d components, %s, %s", ndim,
    cells[0], cells[1], ndim > 2 ? cells[2] : 0, nghost[0], nghost[1], ndim > 2 ? nghost[2] : 0,
    ndim, ncomp, sync_corners ? "with corners" : "without corners", use_gpu ? "device" : "host"
  );

  if (wraps_once) {
    struct gkyl_array *wrapped = gkyl_array_new(GKYL_DOUBLE, ncomp, local_ext.volume);
    null_comm_per_sync_wrapped_ref(wrapped, &local, &local_ext, sync_corners);
    TEST_CHECK(memcmp(arr_h->data, wrapped->data, nbytes) == 0);
    TEST_MSG(
      "cell-by-cell periodic values: %d-D, %d components, %s, %s", ndim, ncomp,
      sync_corners ? "with corners" : "without corners", use_gpu ? "device" : "host"
    );
    gkyl_array_release(wrapped);
  }

  gkyl_array_release(expected);
  gkyl_array_release(arr_h);
  gkyl_rect_decomp_release(decomp);
  gkyl_comm_release(comm);
}

// 2-D cases with one component: x buffered and y direct; both direct (as many cells as ghosts in
// x); x direct and y buffered; both direct with one ghost layer, as in the apps. 3-D cases with
// three components, all three directions periodic: all direct, with two ghost layers in y and z
// (as many as cells in z); x and y direct and z buffered. Each without and with corners.
static void
null_comm_per_sync_cases(bool use_gpu)
{
  for (int corners = 0; corners < 2; ++corners) {
    null_comm_per_sync_check(2, (int[]){1, 4}, (int[]){2, 2}, 1, corners, use_gpu);
    null_comm_per_sync_check(2, (int[]){2, 5}, (int[]){2, 2}, 1, corners, use_gpu);
    null_comm_per_sync_check(2, (int[]){3, 1}, (int[]){1, 3}, 1, corners, use_gpu);
    null_comm_per_sync_check(2, (int[]){4, 3}, (int[]){1, 1}, 1, corners, use_gpu);
    null_comm_per_sync_check(3, (int[]){3, 4, 2}, (int[]){1, 2, 2}, 3, corners, use_gpu);
    null_comm_per_sync_check(3, (int[]){3, 2, 1}, (int[]){1, 1, 2}, 3, corners, use_gpu);
  }
}

void
test_null_comm_per_sync_thin_ho()
{
  null_comm_per_sync_cases(false);
}

#ifdef GKYL_HAVE_CUDA
void
test_null_comm_per_sync_thin_dev()
{
  null_comm_per_sync_cases(true);
}
#endif

TEST_LIST = {
  {"test_null_comm_1d_ho", test_null_comm_1d_ho},
  {"test_null_comm_allgather_1d_ho", test_null_comm_allgather_1d_ho},
  {"test_null_comm_bcast_1d_ho", test_null_comm_bcast_1d_ho},
  {"test_null_comm_2d_ho", test_null_comm_2d_ho},
  {"test_null_comm_allgather_2d_ho", test_null_comm_allgather_2d_ho},
  {"test_null_comm_bcast_2d_ho", test_null_comm_bcast_2d_ho},
  {"test_null_comm_io_2d_ho", test_null_comm_io_2d_ho},
  {"test_null_comm_io_p1_p4_ho", test_null_comm_io_p1_p4_ho},
  {"test_null_comm_per_sync_thin_ho", test_null_comm_per_sync_thin_ho},
#ifdef GKYL_HAVE_CUDA
  {"test_null_comm_per_sync_thin_dev", test_null_comm_per_sync_thin_dev},
#endif
  {NULL, NULL}
};
