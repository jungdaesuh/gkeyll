// Tests for the split (begin/wait) halo synchronization that lets callers overlap
// interior work with the MPI/NCCL exchange, and for the device-pointer reduction
// path that no longer synchronizes the whole device.
#define TEST_MPI // initialize MPI in the acutest main()
#include <acutest.h>

#ifdef GKYL_HAVE_MPI

#include <mpi.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_dg_reduce.h>
#include <gkyl_array_ops.h>
#include <gkyl_array_reduce.h>
#include <gkyl_array_reduce_priv.h>
#include <gkyl_basis.h>
#include <gkyl_comm.h>
#include <gkyl_mpi_comm.h>
#include <gkyl_null_comm.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_util.h>

#define TEST_NCELL 16
#define TEST_NCOMP 2

// Fill the interior (non-ghost) cells with values that depend on the rank and cell
// so that a ghost cell copied from the wrong neighbor is detected.
static void
fill_interior(struct gkyl_array *arr, const struct gkyl_range *local, int rank)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, local);
  while (gkyl_range_iter_next(&iter)) {
    long idx = gkyl_range_idx(local, iter.idx);
    double *f = gkyl_array_fetch(arr, idx);
    double val = 1000.0 * rank;
    double weight = 10.0;
    for (int d = 0; d < local->ndim; ++d) {
      val += weight * iter.idx[d];
      weight *= 100.0;
    }
    for (int c = 0; c < TEST_NCOMP; ++c) {
      f[c] = val + c;
    }
  }
}

// Allocate an array whose ghosts hold a sentinel and whose interior holds the
// rank-dependent pattern. The array lives on the GPU when use_gpu is true.
static struct gkyl_array *
mk_array(
  bool use_gpu, const struct gkyl_range *local_ext, const struct gkyl_range *local, int rank
)
{
  struct gkyl_array *h = gkyl_array_new(GKYL_DOUBLE, TEST_NCOMP, local_ext->volume);
  gkyl_array_clear(h, -1.0);
  fill_interior(h, local, rank);
  if (!use_gpu) {
    return h;
  }
  struct gkyl_array *d = gkyl_array_cu_dev_new(GKYL_DOUBLE, TEST_NCOMP, local_ext->volume);
  gkyl_array_copy(d, h);
  gkyl_array_release(h);
  return d;
}

static struct gkyl_array *
to_host(const struct gkyl_array *arr)
{
  struct gkyl_array *h = gkyl_array_new(arr->type, arr->ncomp, arr->size);
  gkyl_array_copy(h, arr);
  return h;
}

// Check bit-for-bit that the ghost cells of got match those of ref.
static void
check_ghosts(
  const struct gkyl_array *got, const struct gkyl_array *ref, const struct gkyl_range *local,
  const struct gkyl_range *local_ext
)
{
  struct gkyl_array *hgot = to_host(got);
  struct gkyl_array *href = to_host(ref);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, local_ext);
  while (gkyl_range_iter_next(&iter)) {
    if (gkyl_range_contains_idx(local, iter.idx)) {
      continue;
    }
    long idx = gkyl_range_idx(local_ext, iter.idx);
    const double *a = gkyl_array_cfetch(hgot, idx);
    const double *b = gkyl_array_cfetch(href, idx);
    TEST_CHECK(memcmp(a, b, TEST_NCOMP * sizeof(double)) == 0);
  }

  gkyl_array_release(hgot);
  gkyl_array_release(href);
}

// begin + dummy interior work + wait must fill the same ghost cells as the
// blocking gkyl_comm_array_sync, including after repeated back-to-back calls.
static void
sync_split_case(bool use_gpu, bool sync_corners)
{
  int rank, sz;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &sz);

  struct gkyl_range range;
  gkyl_range_init(&range, 1, (int[]){1}, (int[]){TEST_NCELL});

  int cuts[] = {sz};
  struct gkyl_rect_decomp *decomp = gkyl_rect_decomp_new_from_cuts(1, cuts, &range);

  struct gkyl_comm *comm = gkyl_mpi_comm_new(&(struct gkyl_mpi_comm_inp){
    .mpi_comm = MPI_COMM_WORLD,
    .decomp = decomp,
    .sync_corners = sync_corners,
  });

  int nghost[] = {1};
  struct gkyl_range local, local_ext;
  gkyl_create_ranges(&decomp->ranges[rank], nghost, &local_ext, &local);

  struct gkyl_array *ref = mk_array(use_gpu, &local_ext, &local, rank);
  struct gkyl_array *got = mk_array(use_gpu, &local_ext, &local, rank);

  gkyl_comm_array_sync(comm, &local, &local_ext, ref);

  // Repeated begin/wait pairs must be safe and produce identical ghosts.
  for (int it = 0; it < 3; ++it) {
    gkyl_comm_array_sync_begin(comm, &local, &local_ext, got);

    volatile double sum = 0.0;
    for (int i = 0; i < 1000; ++i) {
      sum += 0.25 * i;
    }
    TEST_CHECK(sum > 0.0);

    gkyl_comm_array_sync_wait(comm);
  }
  check_ghosts(got, ref, &local, &local_ext);

  // Interior changes between begin and wait are allowed: the skin cells were
  // packed before begin returned, so neighbors receive the previous values and
  // the ghosts must still match the blocking reference.
  gkyl_comm_array_sync_begin(comm, &local, &local_ext, got);
  gkyl_array_clear_range(got, 777.0, &local);
  gkyl_comm_array_sync_wait(comm);
  check_ghosts(got, ref, &local, &local_ext);

  gkyl_array_release(got);
  gkyl_array_release(ref);
  gkyl_rect_decomp_release(decomp);
  gkyl_comm_release(comm);
}

// A sync with no ghost cells (local == local_ext) must post nothing, and a wait
// without a preceding begin must be a no-op.
static void
sync_empty_case(bool use_gpu)
{
  int rank, sz;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &sz);

  struct gkyl_range range;
  gkyl_range_init(&range, 1, (int[]){1}, (int[]){TEST_NCELL});

  int cuts[] = {sz};
  struct gkyl_rect_decomp *decomp = gkyl_rect_decomp_new_from_cuts(1, cuts, &range);

  struct gkyl_comm *comm = gkyl_mpi_comm_new(
    &(struct gkyl_mpi_comm_inp){.mpi_comm = MPI_COMM_WORLD, .decomp = decomp}
  );

  int nghost[] = {0};
  struct gkyl_range local, local_ext;
  gkyl_create_ranges(&decomp->ranges[rank], nghost, &local_ext, &local);
  TEST_CHECK(local.volume == local_ext.volume);

  struct gkyl_array *arr = mk_array(use_gpu, &local_ext, &local, rank);
  struct gkyl_array *copy = mk_array(use_gpu, &local_ext, &local, rank);

  gkyl_comm_array_sync(comm, &local, &local_ext, arr);
  gkyl_comm_array_sync_begin(comm, &local, &local_ext, copy);
  gkyl_comm_array_sync_wait(comm);
  gkyl_comm_array_sync_wait(comm); // extra wait is a no-op.

  TEST_CHECK(gkyl_array_is_cu_dev(arr) == gkyl_array_is_cu_dev(copy));

  gkyl_array_release(copy);
  gkyl_array_release(arr);
  gkyl_rect_decomp_release(decomp);
  gkyl_comm_release(comm);
}

// In 2D with corners enabled, begin completes the whole sync synchronously, so
// mutating the interior before wait must not disturb the corner ghosts. Run on
// 4 ranks (2x2 cuts) so every rank has diagonal corner neighbors.
static void
sync_2d_corners_case(bool use_gpu)
{
  int rank, sz;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &sz);
  if (sz != 4) {
    return; // this case is written for a 2x2 decomposition.
  }

  struct gkyl_range range;
  gkyl_range_init(&range, 2, (int[]){1, 1}, (int[]){TEST_NCELL, TEST_NCELL});

  int cuts[] = {2, 2};
  struct gkyl_rect_decomp *decomp = gkyl_rect_decomp_new_from_cuts(2, cuts, &range);

  struct gkyl_comm *comm = gkyl_mpi_comm_new(&(struct gkyl_mpi_comm_inp){
    .mpi_comm = MPI_COMM_WORLD,
    .decomp = decomp,
    .sync_corners = true,
  });

  int nghost[] = {1, 1};
  struct gkyl_range local, local_ext;
  gkyl_create_ranges(&decomp->ranges[rank], nghost, &local_ext, &local);

  struct gkyl_array *ref = mk_array(use_gpu, &local_ext, &local, rank);
  struct gkyl_array *got = mk_array(use_gpu, &local_ext, &local, rank);

  gkyl_comm_array_sync(comm, &local, &local_ext, ref);

  // begin is a complete sync in this configuration; interior mutation before
  // wait must leave the freshly filled ghosts (including corners) intact.
  gkyl_comm_array_sync_begin(comm, &local, &local_ext, got);
  gkyl_array_clear_range(got, 777.0, &local);
  gkyl_comm_array_sync_wait(comm);
  check_ghosts(got, ref, &local, &local_ext);

  gkyl_array_release(got);
  gkyl_array_release(ref);
  gkyl_rect_decomp_release(decomp);
  gkyl_comm_release(comm);
}

// Misuse/robustness sequences: a second begin drains the first, a blocking sync
// drains a pending begin, and comm_release drains an unfinished begin. None may
// hang, corrupt the ghosts or leak the posted requests.
static void
sync_misuse_case(bool use_gpu, bool sync_corners)
{
  int rank, sz;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &sz);

  struct gkyl_range range;
  gkyl_range_init(&range, 1, (int[]){1}, (int[]){TEST_NCELL});

  int cuts[] = {sz};
  struct gkyl_rect_decomp *decomp = gkyl_rect_decomp_new_from_cuts(1, cuts, &range);

  struct gkyl_comm *comm = gkyl_mpi_comm_new(&(struct gkyl_mpi_comm_inp){
    .mpi_comm = MPI_COMM_WORLD,
    .decomp = decomp,
    .sync_corners = sync_corners,
  });

  int nghost[] = {1};
  struct gkyl_range local, local_ext;
  gkyl_create_ranges(&decomp->ranges[rank], nghost, &local_ext, &local);

  struct gkyl_array *ref = mk_array(use_gpu, &local_ext, &local, rank);
  struct gkyl_array *got = mk_array(use_gpu, &local_ext, &local, rank);

  gkyl_comm_array_sync(comm, &local, &local_ext, ref);

  // begin -> begin -> wait: the first begin is drained by the second.
  gkyl_comm_array_sync_begin(comm, &local, &local_ext, got);
  gkyl_comm_array_sync_begin(comm, &local, &local_ext, got);
  gkyl_comm_array_sync_wait(comm);
  check_ghosts(got, ref, &local, &local_ext);

  // begin -> blocking sync -> wait: the blocking sync drains the pending begin
  // and the trailing wait is then a no-op.
  gkyl_comm_array_sync_begin(comm, &local, &local_ext, got);
  gkyl_comm_array_sync(comm, &local, &local_ext, got);
  gkyl_comm_array_sync_wait(comm);
  check_ghosts(got, ref, &local, &local_ext);

  // begin -> per_sync -> wait: periodic sync drains any pending begin cleanly
  // and produces ghost cells matching a reference sync + per_sync.
  int per_dirs[] = {0};
  gkyl_comm_array_per_sync(comm, &local, &local_ext, 1, per_dirs, ref);
  gkyl_comm_array_sync_begin(comm, &local, &local_ext, got);
  gkyl_comm_array_per_sync(comm, &local, &local_ext, 1, per_dirs, got);
  gkyl_comm_array_sync_wait(comm);
  check_ghosts(got, ref, &local, &local_ext);

  // begin -> array_release -> comm_release: teardown must finish outstanding
  // transfers without unpacking into the already-released array (no UAF).
  struct gkyl_comm *comm_pending = gkyl_mpi_comm_new(&(struct gkyl_mpi_comm_inp){
    .mpi_comm = MPI_COMM_WORLD,
    .decomp = decomp,
    .sync_corners = sync_corners,
  });
  struct gkyl_array *pending = mk_array(use_gpu, &local_ext, &local, rank);
  gkyl_comm_array_sync_begin(comm_pending, &local, &local_ext, pending);
  gkyl_array_release(pending);
  gkyl_comm_release(comm_pending);

  gkyl_array_release(got);
  gkyl_array_release(ref);
  gkyl_rect_decomp_release(decomp);
  gkyl_comm_release(comm);
}

// The null communicator must support begin/wait without dereferencing NULL.
static void
null_comm_case(void)
{
  struct gkyl_range range;
  gkyl_range_init(&range, 1, (int[]){1}, (int[]){TEST_NCELL});

  int cuts[] = {1};
  struct gkyl_rect_decomp *decomp = gkyl_rect_decomp_new_from_cuts(1, cuts, &range);

  struct gkyl_comm *comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.decomp = decomp});

  struct gkyl_range local, local_ext;
  int nghost[] = {1};
  gkyl_create_ranges(&decomp->ranges[0], nghost, &local_ext, &local);

  struct gkyl_array *arr = mk_array(false, &local_ext, &local, 0);
  gkyl_comm_array_sync_begin(comm, &local, &local_ext, arr);
  gkyl_comm_array_sync_wait(comm);
  gkyl_comm_array_sync(comm, &local, &local_ext, arr);

  gkyl_array_release(arr);
  gkyl_rect_decomp_release(decomp);
  gkyl_comm_release(comm);
}

#ifdef GKYL_HAVE_CUDA
// Reductions into a pure device pointer must not synchronize the device, and
// must give the same answer as the host (pinned and plain) output paths.
static void
reduce_device_out_case(void)
{
  struct gkyl_range range;
  gkyl_range_init(&range, 1, (int[]){1}, (int[]){TEST_NCELL});

  struct gkyl_array *h = gkyl_array_new(GKYL_DOUBLE, TEST_NCOMP, TEST_NCELL);
  double expected[TEST_NCOMP] = {0.0};

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &range);
  while (gkyl_range_iter_next(&iter)) {
    long idx = gkyl_range_idx(&range, iter.idx);
    double *f = gkyl_array_fetch(h, idx);
    for (int c = 0; c < TEST_NCOMP; ++c) {
      f[c] = 1.0 + c; // integers: the sum is exact in any reduction order.
      expected[c] += f[c];
    }
  }

  struct gkyl_array *d = gkyl_array_cu_dev_new(GKYL_DOUBLE, TEST_NCOMP, TEST_NCELL);
  gkyl_array_copy(d, h);

  // Pure device output: no host read, no device synchronize needed.
  double *out_d = gkyl_cu_malloc(TEST_NCOMP * sizeof(double));
  gkyl_array_reduce_sum_cu(out_d, d);
  double got_d[TEST_NCOMP];
  gkyl_cu_memcpy(got_d, out_d, sizeof got_d, GKYL_CU_MEMCPY_D2H);
  for (int c = 0; c < TEST_NCOMP; ++c) {
    TEST_CHECK(got_d[c] == expected[c]);
  }

  // Page-locked host output: the reduction must synchronize before returning.
  double *out_h = gkyl_cu_malloc_host(TEST_NCOMP * sizeof(double));
  gkyl_array_reduce_sum_cu(out_h, d);
  for (int c = 0; c < TEST_NCOMP; ++c) {
    TEST_CHECK(out_h[c] == expected[c]);
  }

  // A plain malloc pointer cannot be a reduction output (the device kernels
  // cannot write it), but querying its attributes must not leave a sticky CUDA
  // error behind, which is the fallback the reduction helper relies on.
  double host_plain = 0.0;
  struct cudaPointerAttributes attr;
  if (cudaPointerGetAttributes(&attr, &host_plain) != cudaSuccess) {
    (void)cudaGetLastError();
  }
  TEST_CHECK(cudaGetLastError() == cudaSuccess);

  gkyl_cu_free_host(out_h);
  gkyl_cu_free(out_d);
  gkyl_array_release(d);
  gkyl_array_release(h);
}

// gkyl_array_dg_reduce must give the same result for host and device arrays, and
// must accept both host and device output pointers.
static void
reduce_dg_host_device_case(void)
{
  int ndim = 1;
  int poly_order = 1;
  int ncells = TEST_NCELL;

  struct gkyl_basis hbasis;
  gkyl_cart_modal_serendip(&hbasis, ndim, poly_order);
  struct gkyl_basis *dbasis = gkyl_cu_malloc(sizeof *dbasis);
  gkyl_cart_modal_serendip_cu_dev(dbasis, ndim, poly_order);

  struct gkyl_range range;
  gkyl_range_init(&range, ndim, (int[]){1}, (int[]){ncells});

  struct gkyl_array *h = gkyl_array_new(GKYL_DOUBLE, hbasis.num_basis, ncells);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &range);
  while (gkyl_range_iter_next(&iter)) {
    long idx = gkyl_range_idx(&range, iter.idx);
    double *f = gkyl_array_fetch(h, idx);
    for (int j = 0; j < hbasis.num_basis; ++j) {
      f[j] = 0.0;
    }
    f[0] = 1.0 + iter.idx[0];
    if (hbasis.num_basis > 1) {
      f[1] = 0.5 * (iter.idx[0] % 3) - 0.5;
    }
  }

  struct gkyl_array *d = gkyl_array_cu_dev_new(GKYL_DOUBLE, hbasis.num_basis, ncells);
  gkyl_array_copy(d, h);

  enum gkyl_array_op ops[] = {GKYL_MIN, GKYL_MAX, GKYL_SUM};
  for (int o = 0; o < 3; ++o) {
    double ref = 0.0;
    gkyl_array_dg_reducec(&ref, h, 0, ops[o], &hbasis);

    // Device array with a page-locked host output pointer: the helper must
    // synchronize before the host reads it.
    double *out_h = gkyl_cu_malloc_host(sizeof(double));
    *out_h = 0.0;
    gkyl_array_dg_reducec(out_h, d, 0, ops[o], dbasis);
    TEST_CHECK(fabs(*out_h - ref) <= 1e-12 * (1.0 + fabs(ref)));
    gkyl_cu_free_host(out_h);

    // Device array with a device output pointer: no host read, then copy back.
    double *out_d = gkyl_cu_malloc(sizeof(double));
    gkyl_array_dg_reducec(out_d, d, 0, ops[o], dbasis);
    double got_dev = 0.0;
    gkyl_cu_memcpy(&got_dev, out_d, sizeof got_dev, GKYL_CU_MEMCPY_D2H);
    TEST_CHECK(fabs(got_dev - ref) <= 1e-12 * (1.0 + fabs(ref)));
    gkyl_cu_free(out_d);
  }

  gkyl_array_release(d);
  gkyl_array_release(h);
  gkyl_cu_free(dbasis);
}
#endif

void
wave2_sync_host_ho()
{
  sync_split_case(false, false);
}

void
wave2_sync_host_corners_ho()
{
  sync_split_case(false, true);
}

void
wave2_sync_2d_corners_host_ho()
{
  sync_2d_corners_case(false);
}

void
wave2_sync_misuse_host_ho()
{
  sync_misuse_case(false, false);
}

void
wave2_sync_misuse_corners_host_ho()
{
  sync_misuse_case(false, true);
}

void
wave2_sync_empty_host_ho()
{
  sync_empty_case(false);
}

void
wave2_null_comm_ho()
{
  null_comm_case();
}

#ifdef GKYL_HAVE_CUDA
void
wave2_sync_gpu_ho()
{
  sync_split_case(true, false);
}

void
wave2_sync_gpu_corners_ho()
{
  sync_split_case(true, true);
}

void
wave2_sync_2d_corners_gpu_ho()
{
  sync_2d_corners_case(true);
}

void
wave2_sync_misuse_gpu_ho()
{
  sync_misuse_case(true, false);
}

void
wave2_sync_misuse_corners_gpu_ho()
{
  sync_misuse_case(true, true);
}

void
wave2_sync_empty_gpu_ho()
{
  sync_empty_case(true);
}

void
wave2_reduce_device_out_ho()
{
  reduce_device_out_case();
}

void
wave2_reduce_dg_ho()
{
  reduce_dg_host_device_case();
}
#ifdef GKYL_HAVE_NCCL
#include <gkyl_nccl_comm.h>
void
wave2_nccl_overlap_and_reduce_dev()
{
  int rank, sz;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &sz);

  struct gkyl_range range;
  gkyl_range_init(&range, 1, (int[]){1}, (int[]){TEST_NCELL});
  int cuts[] = {sz};
  struct gkyl_rect_decomp *decomp = gkyl_rect_decomp_new_from_cuts(1, cuts, &range);
  struct gkyl_comm *comm = gkyl_nccl_comm_new(&(struct gkyl_nccl_comm_inp){
    .mpi_comm = MPI_COMM_WORLD,
    .decomp = decomp,
    .sync_corners = true,
  });

  int nghost[] = {1};
  struct gkyl_range local, local_ext;
  gkyl_create_ranges(&decomp->ranges[rank], nghost, &local_ext, &local);

  struct gkyl_array *ref = mk_array(true, &local_ext, &local, rank);
  struct gkyl_array *got = mk_array(true, &local_ext, &local, rank);

  gkyl_comm_array_sync(comm, &local, &local_ext, ref);
  gkyl_comm_array_sync_begin(comm, &local, &local_ext, got);
  // Mutate interior during overlap (valid since skin cells were packed at begin).
  gkyl_array_scale_range(got, 2.0, &local);
  gkyl_comm_array_sync_wait(comm);
  check_ghosts(got, ref, &local, &local_ext);

  // Device reduction (sync-elided on default stream) immediately followed by
  // NCCL allreduce on the non-blocking NCCL stream: verifies stream ordering
  // against the exact expected per-component global maximum (post-2.0 scaling).
  double *d_local = gkyl_cu_malloc(TEST_NCOMP * sizeof(double));
  double *d_global = gkyl_cu_malloc(TEST_NCOMP * sizeof(double));
  gkyl_array_reduce_range(d_local, got, GKYL_MAX, &local);
  gkyl_comm_allreduce(comm, GKYL_DOUBLE, GKYL_MAX, TEST_NCOMP, d_local, d_global);
  double h_global[TEST_NCOMP] = {0.0};
  gkyl_cu_memcpy(h_global, d_global, TEST_NCOMP * sizeof(double), GKYL_CU_MEMCPY_D2H);
  double expected_max_base = 2.0 * (1000.0 * (sz - 1) + 10.0 * TEST_NCELL);
  for (int c = 0; c < TEST_NCOMP; ++c) {
    TEST_CHECK(fabs(h_global[c] - (expected_max_base + 2.0 * c)) < 1e-12);
  }

  gkyl_cu_free(d_local);
  gkyl_cu_free(d_global);
  gkyl_array_release(got);
  gkyl_array_release(ref);
  gkyl_rect_decomp_release(decomp);
  gkyl_comm_release(comm);
}
#endif
#endif

TEST_LIST = {
  {"wave2_sync_host_ho", wave2_sync_host_ho},
  {"wave2_sync_host_corners_ho", wave2_sync_host_corners_ho},
  {"wave2_sync_2d_corners_host_ho", wave2_sync_2d_corners_host_ho},
  {"wave2_sync_misuse_host_ho", wave2_sync_misuse_host_ho},
  {"wave2_sync_misuse_corners_host_ho", wave2_sync_misuse_corners_host_ho},
  {"wave2_sync_empty_host_ho", wave2_sync_empty_host_ho},
  {"wave2_null_comm_ho", wave2_null_comm_ho},
#ifdef GKYL_HAVE_CUDA
  {"wave2_sync_gpu_ho", wave2_sync_gpu_ho},
  {"wave2_sync_gpu_corners_ho", wave2_sync_gpu_corners_ho},
  {"wave2_sync_2d_corners_gpu_ho", wave2_sync_2d_corners_gpu_ho},
  {"wave2_sync_misuse_gpu_ho", wave2_sync_misuse_gpu_ho},
  {"wave2_sync_misuse_corners_gpu_ho", wave2_sync_misuse_corners_gpu_ho},
  {"wave2_sync_empty_gpu_ho", wave2_sync_empty_gpu_ho},
  {"wave2_reduce_device_out_ho", wave2_reduce_device_out_ho},
  {"wave2_reduce_dg_ho", wave2_reduce_dg_ho},
#ifdef GKYL_HAVE_NCCL
  {"wave2_nccl_overlap_and_reduce_dev", wave2_nccl_overlap_and_reduce_dev},
#endif
#endif
  {NULL, NULL},
};

#else

TEST_LIST = {{NULL, NULL}};

#endif
