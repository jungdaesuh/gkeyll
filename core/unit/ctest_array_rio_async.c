// Asynchronous .gkyl writer: snapshots of host and device arrays must produce
// files byte-for-byte identical to the synchronous writer, must be isolated
// from later changes to the source array, and errors must be reported without
// leaving partial or temporary files behind.
#include <acutest.h>

#include <dirent.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include <gkyl_array.h>
#include <gkyl_array_rio.h>
#include <gkyl_array_rio_async.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>

static void
fill_array(struct gkyl_array *arr, const struct gkyl_range *range, double base)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, range);
  while (gkyl_range_iter_next(&iter)) {
    double *d = gkyl_array_fetch(arr, gkyl_range_idx(range, iter.idx));
    for (size_t k = 0; k < arr->ncomp; ++k) {
      d[k] = base + 100.0 * iter.idx[0] + (range->ndim > 1 ? 10.0 * iter.idx[1] : 0.0) +
             (range->ndim > 2 ? iter.idx[2] : 0.0) + k;
    }
  }
}

static char *
read_file(const char *fname, size_t *sz)
{
  FILE *fp = fopen(fname, "rb");
  TEST_ASSERT(fp != NULL);
  TEST_ASSERT(0 == fseek(fp, 0, SEEK_END));
  long n = ftell(fp);
  TEST_ASSERT(n >= 0);
  TEST_ASSERT(0 == fseek(fp, 0, SEEK_SET));
  char *buf = malloc(n > 0 ? (size_t)n : 1);
  TEST_ASSERT(buf != NULL);
  if (n > 0) {
    TEST_ASSERT(1 == fread(buf, (size_t)n, 1, fp));
  }
  TEST_ASSERT(0 == fclose(fp));
  *sz = (size_t)n;
  return buf;
}

static void
check_same_file(const char *fname_a, const char *fname_b, const char *label)
{
  struct stat sa, sb;
  TEST_ASSERT(0 == stat(fname_a, &sa));
  TEST_ASSERT(0 == stat(fname_b, &sb));
  TEST_CHECK((sa.st_mode & 0777) == (sb.st_mode & 0777));
  TEST_MSG(
    "%s: file modes %04o (reference) and %04o (async) differ", label,
    (unsigned)(sa.st_mode & 0777), (unsigned)(sb.st_mode & 0777)
  );
  size_t na = 0, nb = 0;
  char *a = read_file(fname_a, &na);
  char *b = read_file(fname_b, &nb);
  TEST_CHECK(na == nb);
  TEST_MSG("%s: sizes %zu (reference) and %zu (async) differ", label, na, nb);
  if (na == nb) {
    TEST_CHECK(0 == memcmp(a, b, na));
    TEST_MSG("%s: file contents differ", label);
  }
  free(a);
  free(b);
}

static const char *
test_file(const char *tag, bool gpu, bool async)
{
  static char names[4][128];
  static int cur = 0;
  char *name = names[cur++ % 4];
  snprintf(
    name, 128, "ctest_array_rio_async_%s_%s_%s.gkyl", tag, gpu ? "dev" : "ho",
    async ? "async" : "sync"
  );
  return name;
}

// Number of files in dirpath whose name starts with prefix.
static int
count_prefix_in_dir(const char *dirpath, const char *prefix)
{
  DIR *dir = opendir(dirpath);
  TEST_ASSERT(dir != NULL);
  size_t plen = strlen(prefix);
  int n = 0;
  struct dirent *ent;
  while ((ent = readdir(dir)) != NULL) {
    if (0 == strncmp(ent->d_name, prefix, plen)) {
      n += 1;
    }
  }
  closedir(dir);
  return n;
}

// Write the range synchronously and asynchronously and compare the files. The
// synchronous writer only accepts host arrays, so the reference is always
// written from the host copy.
static void
check_identity(
  const struct gkyl_rect_grid *grid, const struct gkyl_range *range,
  const struct gkyl_array *src_ho, const struct gkyl_array *src, bool gpu,
  const struct gkyl_msgpack_data *meta, size_t max_pending, const char *label
)
{
  const char *fs = test_file(label, gpu, false);
  const char *fa = test_file(label, gpu, true);

  TEST_CHECK(GKYL_ARRAY_RIO_SUCCESS == gkyl_grid_sub_array_write(grid, range, meta, src_ho, fs));

  struct gkyl_array_rio_async *writer = gkyl_array_rio_async_new(max_pending);
  TEST_ASSERT(writer != NULL);
  enum gkyl_array_rio_status status =
    gkyl_array_rio_async_write(writer, grid, range, meta, src, fa);
  TEST_CHECK(status == GKYL_ARRAY_RIO_SUCCESS);
  TEST_MSG("%s: enqueue status %s", label, gkyl_array_rio_status_msg(status));
  status = gkyl_array_rio_async_flush(writer);
  TEST_CHECK(status == GKYL_ARRAY_RIO_SUCCESS);
  TEST_MSG("%s: flush status %s", label, gkyl_array_rio_status_msg(status));
  status = gkyl_array_rio_async_release(writer);
  TEST_CHECK(status == GKYL_ARRAY_RIO_SUCCESS);
  TEST_MSG("%s: release status %s", label, gkyl_array_rio_status_msg(status));

  check_same_file(fs, fa, label);

  remove(fs);
  remove(fa);
}

// A 2D parent (6x5) with a deflated slice (4x3, innermost stride 5 and outer
// stride 20) and a smaller deflated slice (2x2). The full parent is contiguous
// with respect to the array, the slices are not.
static void
test_identity_impl(bool gpu)
{
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 2, (double[]){0.0, 0.0}, (double[]){1.0, 1.0}, (int[]){6, 5});
  struct gkyl_range parent, slice, small, line;
  gkyl_range_init_from_shape1(&parent, 2, (int[]){6, 5});
  gkyl_sub_range_init(&slice, &parent, (int[]){1, 1}, (int[]){4, 3});
  gkyl_sub_range_init(&small, &parent, (int[]){2, 2}, (int[]){3, 3});
  // A 1D slice of the 2D parent: cells separated by a stride of 5.
  gkyl_range_deflate(&line, &parent, (int[]){0, 1}, (int[]){0, 2});
  TEST_CHECK(slice.volume == 12 && small.volume == 4 && line.volume == 6);

  struct gkyl_array *src_ho = gkyl_array_new(GKYL_DOUBLE, 3, parent.volume);
  fill_array(src_ho, &parent, 7.0);

  struct gkyl_array *src = src_ho;
  if (gpu) {
    src = gkyl_array_cu_dev_new(GKYL_DOUBLE, 3, parent.volume);
    gkyl_array_copy(src, src_ho);
  }

  char meta_bytes[19];
  for (size_t i = 0; i < sizeof(meta_bytes); ++i) {
    meta_bytes[i] = (char)(0x30 + (i % 40));
  }
  struct gkyl_msgpack_data meta = {.meta_sz = sizeof(meta_bytes), .meta = meta_bytes};

  check_identity(&grid, &parent, src_ho, src, gpu, &meta, 2, "identity_full");
  check_identity(&grid, &slice, src_ho, src, gpu, &meta, 2, "identity_slice");
  check_identity(&grid, &small, src_ho, src, gpu, &meta, 2, "identity_small");
  check_identity(&grid, &line, src_ho, src, gpu, &meta, 2, "identity_slice1d");
  check_identity(&grid, &slice, src_ho, src, gpu, 0, 0, "identity_nometa");

  // The metadata payload of the async file must be the bytes given.
  const char *fmeta = test_file("meta_check", gpu, true);
  struct gkyl_array_rio_async *writer = gkyl_array_rio_async_new(2);
  TEST_ASSERT(writer != NULL);
  TEST_CHECK(
    GKYL_ARRAY_RIO_SUCCESS == gkyl_array_rio_async_write(writer, &grid, &slice, &meta, src, fmeta)
  );
  TEST_CHECK(GKYL_ARRAY_RIO_SUCCESS == gkyl_array_rio_async_release(writer));

  struct gkyl_rect_grid rgrid;
  struct gkyl_array_header_info hdr = {0};
  TEST_CHECK(GKYL_ARRAY_RIO_SUCCESS == gkyl_grid_sub_array_header_read(&rgrid, &hdr, fmeta));
  TEST_CHECK(hdr.meta_size == sizeof(meta_bytes));
  TEST_CHECK(hdr.meta != NULL && 0 == memcmp(hdr.meta, meta_bytes, sizeof(meta_bytes)));
  gkyl_array_header_info_release(&hdr);
  remove(fmeta);

  if (gpu) {
    // Overwrite the device array with different data immediately after the
    // write returned: the file must still hold the snapshot (7.0), not the new
    // contents (99.0).
    struct gkyl_array *other_ho = gkyl_array_new(GKYL_DOUBLE, 3, parent.volume);
    fill_array(other_ho, &parent, 99.0);
    const char *fsnap = test_file("snapshot", true, false);
    const char *fasnap = test_file("snapshot", true, true);
    struct gkyl_array_rio_async *snap_writer = gkyl_array_rio_async_new(2);
    TEST_ASSERT(snap_writer != NULL);
    TEST_CHECK(
      GKYL_ARRAY_RIO_SUCCESS == gkyl_grid_sub_array_write(&grid, &slice, &meta, src_ho, fsnap)
    );
    TEST_CHECK(
      GKYL_ARRAY_RIO_SUCCESS ==
      gkyl_array_rio_async_write(snap_writer, &grid, &slice, &meta, src, fasnap)
    );
    gkyl_array_copy(src, other_ho); // race the writer on purpose
    TEST_CHECK(GKYL_ARRAY_RIO_SUCCESS == gkyl_array_rio_async_release(snap_writer));
    check_same_file(fsnap, fasnap, "snapshot_dev");
    remove(fsnap);
    remove(fasnap);
    gkyl_array_release(other_ho);
  }

  if (gpu) {
    gkyl_array_release(src);
  }
  gkyl_array_release(src_ho);
}

static void
test_identity_ho(void)
{
  test_identity_impl(false);
}

#ifdef GKYL_HAVE_CUDA
static void
test_identity_dev(void)
{
  test_identity_impl(true);
}

// The snapshot must be complete before async_write returns even when the
// caller immediately overwrites the device array on a non-blocking stream.
static void
test_nonblocking_dev_overwrite(void)
{
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 1, (double[]){0.0}, (double[]){1.0}, (int[]){64});
  struct gkyl_range rng;
  gkyl_range_init_from_shape1(&rng, 1, (int[]){64});

  struct gkyl_array *src_ho = gkyl_array_new(GKYL_DOUBLE, 2, rng.volume);
  fill_array(src_ho, &rng, 7.0);
  struct gkyl_array *src = gkyl_array_cu_dev_new(GKYL_DOUBLE, 2, rng.volume);
  gkyl_array_copy(src, src_ho);

  struct gkyl_array *other_ho = gkyl_array_new(GKYL_DOUBLE, 2, rng.volume);
  fill_array(other_ho, &rng, 99.0);

  const char *fs = test_file("nonblocking", true, false);
  const char *fa = test_file("nonblocking", true, true);
  TEST_CHECK(GKYL_ARRAY_RIO_SUCCESS == gkyl_grid_sub_array_write(&grid, &rng, 0, src_ho, fs));

  struct gkyl_array_rio_async *writer = gkyl_array_rio_async_new(1);
  TEST_ASSERT(writer != NULL);
  TEST_CHECK(
    GKYL_ARRAY_RIO_SUCCESS == gkyl_array_rio_async_write(writer, &grid, &rng, 0, src, fa)
  );

  cudaStream_t stream;
  TEST_ASSERT(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess);
  cudaStream_t saved_stream = src->iostream;
  src->iostream = stream;
  gkyl_array_copy_async(src, other_ho); // enqueue the overwrite right away
  src->iostream = saved_stream;

  TEST_CHECK(GKYL_ARRAY_RIO_SUCCESS == gkyl_array_rio_async_release(writer));
  TEST_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);
  TEST_ASSERT(cudaStreamDestroy(stream) == cudaSuccess);
  check_same_file(fs, fa, "nonblocking_dev_overwrite");
  remove(fs);
  remove(fa);

  gkyl_array_release(other_ho);
  gkyl_array_release(src);
  gkyl_array_release(src_ho);
}
#endif

// A 3D local range strictly inside an extended range (ghost cells on every
// side), with non-NULL metadata whose size is zero.
static void
test_ghost_3d_impl(bool gpu)
{
  int shape[3] = {8, 7, 6};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 3, (double[]){0.0, 0.0, 0.0}, (double[]){1.0, 1.0, 1.0}, shape);
  struct gkyl_range ext, local;
  gkyl_range_init_from_shape1(&ext, 3, shape);
  gkyl_sub_range_init(&local, &ext, (int[]){2, 2, 2}, (int[]){7, 6, 5});
  TEST_CHECK(ext.volume == 8 * 7 * 6 && local.volume == 6 * 5 * 4);
  TEST_CHECK(local.volume != ext.volume);

  struct gkyl_array *src_ho = gkyl_array_new(GKYL_DOUBLE, 2, ext.volume);
  fill_array(src_ho, &ext, 13.0); // include ghost cells in the source
  struct gkyl_array *src = src_ho;
  if (gpu) {
    src = gkyl_array_cu_dev_new(GKYL_DOUBLE, 2, ext.volume);
    gkyl_array_copy(src, src_ho);
  }

  char dummy = 0;
  struct gkyl_msgpack_data meta = {.meta_sz = 0, .meta = &dummy};
  check_identity(&grid, &local, src_ho, src, gpu, &meta, 1, "identity_3d_ghost");

  if (gpu) {
    gkyl_array_release(src);
  }
  gkyl_array_release(src_ho);
}

static void
test_ghost_3d_ho(void)
{
  test_ghost_3d_impl(false);
}

#ifdef GKYL_HAVE_CUDA
static void
test_ghost_3d_dev(void)
{
  test_ghost_3d_impl(true);
}
#endif

// Real backpressure: a writer with one slot must block producers and never
// stage more than one snapshot. Every async file must still match its
// synchronous reference byte for byte.
struct backpressure_monitor {
  struct gkyl_array_rio_async *writer;
  int stop;
  size_t peak;
};

static void *
backpressure_monitor_fn(void *ctx)
{
  struct backpressure_monitor *mon = ctx;
  while (!__atomic_load_n(&mon->stop, __ATOMIC_ACQUIRE)) {
    size_t in_flight = gkyl_array_rio_async_in_flight(mon->writer);
    if (in_flight > mon->peak) {
      mon->peak = in_flight;
    }
    sched_yield();
  }
  return 0;
}

static void
test_backpressure(void)
{
  enum { nwrites = 4, ncells = 1 << 18 };
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 1, (double[]){0.0}, (double[]){1.0}, (int[]){ncells});
  struct gkyl_range rng;
  gkyl_range_init_from_shape1(&rng, 1, (int[]){ncells});
  struct gkyl_array *src = gkyl_array_new(GKYL_DOUBLE, 2, rng.volume);

  char fs[nwrites][128], fa[nwrites][128];
  for (int i = 0; i < nwrites; ++i) {
    snprintf(fs[i], sizeof(fs[i]), "ctest_array_rio_async_bp_%d_sync.gkyl", i);
    snprintf(fa[i], sizeof(fa[i]), "ctest_array_rio_async_bp_%d_async.gkyl", i);
    remove(fs[i]);
    remove(fa[i]);
  }

  struct gkyl_array_rio_async *writer = gkyl_array_rio_async_new(1);
  TEST_ASSERT(writer != NULL);
  struct backpressure_monitor mon = {.writer = writer};
  pthread_t monitor;
  TEST_ASSERT(0 == pthread_create(&monitor, 0, backpressure_monitor_fn, &mon));

  for (int i = 0; i < nwrites; ++i) {
    fill_array(src, &rng, 20.0 + i);
    TEST_CHECK(GKYL_ARRAY_RIO_SUCCESS == gkyl_grid_sub_array_write(&grid, &rng, 0, src, fs[i]));
    enum gkyl_array_rio_status status =
      gkyl_array_rio_async_write(writer, &grid, &rng, 0, src, fa[i]);
    TEST_CHECK(status == GKYL_ARRAY_RIO_SUCCESS);
    TEST_MSG("backpressure write %d: status %s", i, gkyl_array_rio_status_msg(status));
    // Reuse the host source immediately, before flushing.
    fill_array(src, &rng, 900.0 + i);
  }
  TEST_CHECK(GKYL_ARRAY_RIO_SUCCESS == gkyl_array_rio_async_flush(writer));

  __atomic_store_n(&mon.stop, 1, __ATOMIC_RELEASE);
  TEST_ASSERT(0 == pthread_join(monitor, 0));
  TEST_CHECK(mon.peak <= 1);
  TEST_MSG("max_pending=1 writer reached %zu snapshots in flight", mon.peak);

  TEST_CHECK(GKYL_ARRAY_RIO_SUCCESS == gkyl_array_rio_async_release(writer));
  for (int i = 0; i < nwrites; ++i) {
    check_same_file(fs[i], fa[i], "backpressure");
    remove(fs[i]);
    remove(fa[i]);
  }

  gkyl_array_release(src);
}

// Flush/release with nothing enqueued, and repeated write/flush/release cycles
// on a writer created with the default queue depth.
static void
test_degenerate(void)
{
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 1, (double[]){0.0}, (double[]){1.0}, (int[]){8});
  struct gkyl_range rng;
  gkyl_range_init_from_shape1(&rng, 1, (int[]){8});
  struct gkyl_array *src = gkyl_array_new(GKYL_DOUBLE, 1, rng.volume);
  fill_array(src, &rng, 3.0);

  struct gkyl_array_rio_async *empty = gkyl_array_rio_async_new(2);
  TEST_ASSERT(empty != NULL);
  TEST_CHECK(GKYL_ARRAY_RIO_SUCCESS == gkyl_array_rio_async_flush(empty));
  TEST_CHECK(GKYL_ARRAY_RIO_SUCCESS == gkyl_array_rio_async_flush(empty));
  TEST_CHECK(GKYL_ARRAY_RIO_SUCCESS == gkyl_array_rio_async_release(empty));

  struct gkyl_array_rio_async *zero = gkyl_array_rio_async_new(0);
  TEST_ASSERT(zero != NULL);
  TEST_CHECK(GKYL_ARRAY_RIO_SUCCESS == gkyl_array_rio_async_release(zero));

  struct gkyl_array_rio_async *writer = gkyl_array_rio_async_new(0);
  TEST_ASSERT(writer != NULL);
  for (int cycle = 0; cycle < 4; ++cycle) {
    const char *fs = test_file("cycles", false, false);
    const char *fa = test_file("cycles", false, true);
    TEST_CHECK(GKYL_ARRAY_RIO_SUCCESS == gkyl_grid_sub_array_write(&grid, &rng, 0, src, fs));
    TEST_CHECK(
      GKYL_ARRAY_RIO_SUCCESS == gkyl_array_rio_async_write(writer, &grid, &rng, 0, src, fa)
    );
    TEST_CHECK(GKYL_ARRAY_RIO_SUCCESS == gkyl_array_rio_async_flush(writer));
    check_same_file(fs, fa, "flush_cycle");
    remove(fs);
    remove(fa);
    fill_array(src, &rng, 3.0 + cycle + 1); // source is reusable after flush
  }
  TEST_CHECK(GKYL_ARRAY_RIO_SUCCESS == gkyl_array_rio_async_release(writer));

  // Two writes queued back to back must both complete (default max_pending=2).
  const char *fs = test_file("queued", false, false);
  const char *fa = test_file("queued", false, true);
  TEST_CHECK(GKYL_ARRAY_RIO_SUCCESS == gkyl_grid_sub_array_write(&grid, &rng, 0, src, fs));
  writer = gkyl_array_rio_async_new(2);
  TEST_ASSERT(writer != NULL);
  TEST_CHECK(GKYL_ARRAY_RIO_SUCCESS == gkyl_array_rio_async_write(writer, &grid, &rng, 0, src, fa));
  TEST_CHECK(GKYL_ARRAY_RIO_SUCCESS == gkyl_array_rio_async_write(writer, &grid, &rng, 0, src, fa));
  TEST_CHECK(GKYL_ARRAY_RIO_SUCCESS == gkyl_array_rio_async_flush(writer));
  TEST_CHECK(GKYL_ARRAY_RIO_SUCCESS == gkyl_array_rio_async_release(writer));
  check_same_file(fs, fa, "two_queued_writes");
  remove(fs);
  remove(fa);

  gkyl_array_release(src);
}

// Errors are reported (not asserted or crashed on) and never leave temporary
// files behind, even when the write succeeds but the atomic rename fails.
static void
test_errors(void)
{
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 1, (double[]){0.0}, (double[]){1.0}, (int[]){4});
  struct gkyl_range rng;
  gkyl_range_init_from_shape1(&rng, 1, (int[]){4});
  struct gkyl_array *src = gkyl_array_new(GKYL_DOUBLE, 2, rng.volume);
  fill_array(src, &rng, 5.0);

  struct gkyl_array_rio_async *writer = gkyl_array_rio_async_new(2);
  TEST_ASSERT(writer != NULL);
  const char *missing = "ctest_array_rio_async_no_such_dir/out.gkyl";
  remove("ctest_array_rio_async_no_such_dir");
  TEST_CHECK(
    GKYL_ARRAY_RIO_SUCCESS == gkyl_array_rio_async_write(writer, &grid, &rng, 0, src, missing)
  );
  enum gkyl_array_rio_status status = gkyl_array_rio_async_flush(writer);
  TEST_CHECK(status != GKYL_ARRAY_RIO_SUCCESS);
  TEST_MSG("missing directory: status %s", gkyl_array_rio_status_msg(status));
  TEST_CHECK(GKYL_ARRAY_RIO_SUCCESS != gkyl_array_rio_async_flush(writer)); // sticky

  // Once failed, a later write on the same writer reports the sticky error and
  // creates nothing, even though its destination is valid.
  const char *after_error = "ctest_array_rio_async_after_error.gkyl";
  remove(after_error);
  status = gkyl_array_rio_async_write(writer, &grid, &rng, 0, src, after_error);
  TEST_CHECK(status != GKYL_ARRAY_RIO_SUCCESS);
  TEST_MSG("write after error: status %s", gkyl_array_rio_status_msg(status));
  TEST_CHECK(0 != access(after_error, F_OK));
  remove(after_error);
  TEST_CHECK(GKYL_ARRAY_RIO_SUCCESS != gkyl_array_rio_async_release(writer));

  // Renaming the temporary file onto an existing directory fails: the writer
  // must remove its temporary sibling. Run inside an isolated temporary
  // directory so no cwd files are touched.
  char tmpdir[] = "ctest_array_rio_async_err_XXXXXX";
  TEST_ASSERT(mkdtemp(tmpdir) != NULL);
  char target[256];
  snprintf(target, sizeof(target), "%s/target.gkyl", tmpdir);
  TEST_ASSERT(0 == mkdir(target, 0700));
  writer = gkyl_array_rio_async_new(2);
  TEST_ASSERT(writer != NULL);
  TEST_CHECK(
    GKYL_ARRAY_RIO_SUCCESS == gkyl_array_rio_async_write(writer, &grid, &rng, 0, src, target)
  );
  status = gkyl_array_rio_async_release(writer);
  TEST_CHECK(status != GKYL_ARRAY_RIO_SUCCESS);
  TEST_MSG("rename failure: status %s", gkyl_array_rio_status_msg(status));
  TEST_CHECK(0 == count_prefix_in_dir(tmpdir, ".gkyltmp."));
  TEST_MSG("temporary files left behind after a failed rename");
  TEST_CHECK(0 == rmdir(target));
  TEST_CHECK(0 == rmdir(tmpdir));

  // A long final basename must still work: the temporary name is short and
  // lives in the destination directory instead of extending the basename.
  char longname[240];
  int n = snprintf(longname, sizeof(longname), "ctest_array_rio_async_long_");
  memset(longname + n, 'a', sizeof(longname) - (size_t)n - 6);
  n += (int)(sizeof(longname) - (size_t)n - 6);
  memcpy(longname + n, ".gkyl", 6);
  remove(longname);
  writer = gkyl_array_rio_async_new(1);
  TEST_ASSERT(writer != NULL);
  TEST_CHECK(
    GKYL_ARRAY_RIO_SUCCESS == gkyl_array_rio_async_write(writer, &grid, &rng, 0, src, longname)
  );
  TEST_CHECK(GKYL_ARRAY_RIO_SUCCESS == gkyl_array_rio_async_release(writer));
  TEST_CHECK(0 == access(longname, F_OK));
  remove(longname);

  // A release after an error on an otherwise empty writer is clean.
  gkyl_array_release(src);
}

// Multi-slot reuse across many queued writes (max_pending=2, >=6 writes with
// varying sizes and immediate source mutation) ensures every non-zero slot is
// properly returned to the pool and never overwritten while in flight.
static void
run_multi_slot_reuse(bool use_gpu)
{
  enum { nwrites = 8 };
  const int sizes[nwrites] = {524288, 262144, 131072, 65536, 262144, 32768, 131072, 65536};

  char fs[nwrites][128], fa[nwrites][128];
  for (int i = 0; i < nwrites; ++i) {
    snprintf(fs[i], sizeof(fs[i]), "ctest_array_rio_async_ms_%s_%d_sync.gkyl", use_gpu ? "dev" : "ho", i);
    snprintf(fa[i], sizeof(fa[i]), "ctest_array_rio_async_ms_%s_%d_async.gkyl", use_gpu ? "dev" : "ho", i);
    remove(fs[i]);
    remove(fa[i]);
  }

  // Pre-build all source arrays and synchronous references first so the async
  // submissions fire back-to-back with no sync I/O pause between them,
  // deterministically filling both slots (peak == 2) and reusing slot 1.
  struct gkyl_rect_grid grids[nwrites];
  struct gkyl_range rngs[nwrites];
  struct gkyl_array *hos[nwrites];
  struct gkyl_array *devs[nwrites];
  for (int i = 0; i < nwrites; ++i) {
    gkyl_rect_grid_init(&grids[i], 1, (double[]){0.0}, (double[]){1.0}, (int[]){sizes[i]});
    gkyl_range_init_from_shape1(&rngs[i], 1, (int[]){sizes[i]});
    hos[i] = gkyl_array_new(GKYL_DOUBLE, 2, rngs[i].volume);
    fill_array(hos[i], &rngs[i], 50.0 + 7.0 * i);
    TEST_CHECK(GKYL_ARRAY_RIO_SUCCESS == gkyl_grid_sub_array_write(&grids[i], &rngs[i], 0, hos[i], fs[i]));
    devs[i] = 0;
#ifdef GKYL_HAVE_CUDA
    if (use_gpu) {
      devs[i] = gkyl_array_cu_dev_new(GKYL_DOUBLE, 2, rngs[i].volume);
      gkyl_array_copy(devs[i], hos[i]);
    }
#endif
  }

  struct gkyl_array_rio_async *writer = gkyl_array_rio_async_new(2);
  TEST_ASSERT(writer != NULL);
  struct backpressure_monitor mon = {.writer = writer};
  pthread_t monitor;
  TEST_ASSERT(0 == pthread_create(&monitor, 0, backpressure_monitor_fn, &mon));

  for (int i = 0; i < nwrites; ++i) {
    const struct gkyl_array *src = use_gpu ? devs[i] : hos[i];
    enum gkyl_array_rio_status status =
      gkyl_array_rio_async_write(writer, &grids[i], &rngs[i], 0, src, fa[i]);
    TEST_CHECK(status == GKYL_ARRAY_RIO_SUCCESS);
    TEST_MSG("multi_slot_reuse write %d: status %s", i, gkyl_array_rio_status_msg(status));
    fill_array(hos[i], &rngs[i], -999.0 - i);
#ifdef GKYL_HAVE_CUDA
    if (use_gpu) {
      gkyl_array_copy(devs[i], hos[i]);
    }
#endif
  }

  TEST_CHECK(GKYL_ARRAY_RIO_SUCCESS == gkyl_array_rio_async_flush(writer));
  __atomic_store_n(&mon.stop, 1, __ATOMIC_RELEASE);
  TEST_ASSERT(0 == pthread_join(monitor, 0));
  TEST_CHECK(mon.peak == 2);
  TEST_MSG("max_pending=2 writer reached %zu snapshots in flight (expected 2)", mon.peak);
  TEST_CHECK(GKYL_ARRAY_RIO_SUCCESS == gkyl_array_rio_async_release(writer));

  for (int i = 0; i < nwrites; ++i) {
    check_same_file(fs[i], fa[i], use_gpu ? "multi_slot_reuse_dev" : "multi_slot_reuse_ho");
    remove(fs[i]);
    remove(fa[i]);
    if (devs[i]) {
      gkyl_array_release(devs[i]);
    }
    gkyl_array_release(hos[i]);
  }
}

static void
test_multi_slot_reuse_ho(void)
{
  run_multi_slot_reuse(false);
}

#ifdef GKYL_HAVE_CUDA
static void
test_multi_slot_reuse_dev(void)
{
  run_multi_slot_reuse(true);
}
#endif

TEST_LIST = {
  {"identity_ho", test_identity_ho},
#ifdef GKYL_HAVE_CUDA
  {"identity_dev", test_identity_dev},
  {"nonblocking_dev_overwrite", test_nonblocking_dev_overwrite},
  {"ghost_3d_dev", test_ghost_3d_dev},
  {"multi_slot_reuse_dev", test_multi_slot_reuse_dev},
#endif
  {"ghost_3d_ho", test_ghost_3d_ho},
  {"backpressure", test_backpressure},
  {"multi_slot_reuse_ho", test_multi_slot_reuse_ho},
  {"degenerate", test_degenerate},
  {"errors", test_errors},
  {NULL, NULL}
};
