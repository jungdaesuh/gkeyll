// Wave-3 positive activation and byte-parity test for the asynchronous .gkyl
// writer in the Vlasov species output path.
//
// A single-rank GPU app writes several frames of f and diagnostic moments (more
// than the writer's two staging slots), which must activate the asynchronous
// path. A second GPU app with the same input runs the synchronous path (its
// null communicator id is changed only to disable activation), and every species
// .gkyl file must be byte-for-byte identical. Releasing the first app exercises
// the flush barrier.
#include <acutest.h>

#include <glob.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <gkyl_array_rio_async.h>
#include <gkyl_null_comm.h>
#include <gkyl_vlasov_priv.h>

#ifdef GKYL_HAVE_CUDA
static void
eval_maxwellian(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xn[0], v = xn[1];
  fout[0] = (1.0 + 0.1 * cos(2.0 * M_PI * x)) * exp(-0.5 * v * v) / sqrt(2.0 * M_PI);
}

static struct gkyl_vm
wave3_inp(struct gkyl_comm *comm, bool use_gpu)
{
  return (struct gkyl_vm){
    .name = "ctest_vlasov_wave3_async_io",
    .cdim = 1,
    .vdim = 1,
    .lower = {0.0},
    .upper = {1.0},
    .cells = {4},
    .poly_order = 1,
    .basis_type = GKYL_BASIS_MODAL_SERENDIPITY,
    .num_periodic_dir = 1,
    .periodic_dirs = {0},
    .skip_field = true,
    .num_species = 1,
    .species[0] =
      {
        .name = "elc",
        .charge = -1.0,
        .mass = 1.0,
        .type = GKYL_SPECIES_VLASOV,
        .kinetic =
          {
            .lower = {-4.0},
            .upper = {4.0},
            .cells = {8},
            .num_init = 1,
            .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = eval_maxwellian},
            .num_diag_moments = 2,
            .diag_moments = {GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1},
          },
      },
    .parallelism = {.use_gpu = use_gpu, .cuts = {1}, .comm = comm},
  };
}

static bool
files_identical(const char *a, const char *b)
{
  FILE *fa = fopen(a, "rb"), *fb = fopen(b, "rb");
  bool same = fa && fb;
  unsigned char ba[1 << 16], bb[1 << 16];
  while (same) {
    size_t na = fread(ba, 1, sizeof ba, fa);
    size_t nb = fread(bb, 1, sizeof bb, fb);
    same = na == nb && memcmp(ba, bb, na) == 0;
    if (na < sizeof ba || nb < sizeof bb) {
      break;
    }
  }
  if (fa) {
    fclose(fa);
  }
  if (fb) {
    fclose(fb);
  }
  return same;
}

static void
check_readable(const char *fname)
{
  struct gkyl_rect_grid grid;
  struct gkyl_array *arr = gkyl_grid_array_new_from_file(&grid, fname);
  TEST_CHECK(arr != NULL);
  if (arr) {
    gkyl_array_release(arr);
  }
}

static void
run_app(const char *dir, const char *cwd, bool force_sync)
{
  TEST_ASSERT(0 == chdir(dir));
  struct gkyl_comm *comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.use_gpu = true});
  struct gkyl_vm inp = wave3_inp(comm, true);
  gkyl_vlasov_app *app = gkyl_vlasov_app_new(&inp);
  if (force_sync) {
    // Keep the null communicators' single-block file format but disable the
    // asynchronous fast path, giving a synchronous reference from the same
    // deterministic GPU app. The species comm is an extension of app->comm.
    snprintf(app->comm->id, sizeof app->comm->id, "%s", "sync_reference");
    for (int i = 0; i < app->num_species; ++i) {
      if (app->species[i].kinetic) {
        snprintf(app->species[i].kinetic->comm->id,
          sizeof app->species[i].kinetic->comm->id, "%s", "sync_reference");
      }
    }
  }
  gkyl_vlasov_app_apply_ic(app, 0.0);

  for (int frame = 0; frame < 3; ++frame) {
    gkyl_vlasov_app_write(app, 0.1 * frame, frame);
    gkyl_vlasov_app_write_mom(app, 0.1 * frame, frame);
    struct vm_species *vms = app->species[0].kinetic;
    if (!force_sync) {
      int max_q = 3 + vms->info.num_diag_moments;
      if (max_q < 4) {
        max_q = 4;
      }
      TEST_CHECK(vms->n_async_writes > 0);
      TEST_CHECK(gkyl_array_rio_async_in_flight(vms->async_rio) <= (size_t)max_q);
    }
  }
  struct vm_species *vms = app->species[0].kinetic;
  if (force_sync) {
    TEST_CHECK(vms->n_async_writes == 0);
  } else {
    TEST_CHECK(vms->n_async_writes >= 9); // f + two moments per frame.
    // Immediate in-process read-back must flush pending async writes before
    // reading the header.
    struct gkyl_app_restart_status rstat =
      gkyl_vlasov_app_from_file_species(app, 0, "ctest_vlasov_wave3_async_io-elc_2.gkyl");
    TEST_CHECK(rstat.io_status == GKYL_ARRAY_RIO_SUCCESS);
    TEST_CHECK(rstat.frame == 2);
    TEST_CHECK(fabs(rstat.stime - 0.2) < 1e-12);
    TEST_CHECK(gkyl_array_rio_async_in_flight(vms->async_rio) == 0);
  }

  // The release flush barrier must leave every file complete.
  gkyl_vlasov_app_release(app);
  gkyl_comm_release(comm);
  TEST_ASSERT(0 == chdir(cwd));
}

static void
remove_gkyl_files(const char *dir)
{
  char pattern[PATH_MAX];
  snprintf(pattern, sizeof pattern, "%s/*.gkyl", dir);
  glob_t g;
  if (0 == glob(pattern, 0, 0, &g)) {
    for (size_t i = 0; i < g.gl_pathc; ++i) {
      remove(g.gl_pathv[i]);
    }
    globfree(&g);
  }
  rmdir(dir);
}

static void
test_async_io_dev(void)
{
  char cwd[PATH_MAX];
  TEST_ASSERT(getcwd(cwd, sizeof cwd) != NULL);

  char async_dir[] = "ctest_vlasov_wave3_async_XXXXXX";
  char sync_dir[] = "ctest_vlasov_wave3_sync_XXXXXX";
  TEST_ASSERT(mkdtemp(async_dir) != NULL);
  TEST_ASSERT(mkdtemp(sync_dir) != NULL);

  run_app(async_dir, cwd, false);
  run_app(sync_dir, cwd, true);

  char pattern[PATH_MAX];
  snprintf(pattern, sizeof pattern, "%s/*-elc*.gkyl", async_dir);
  glob_t g;
  TEST_ASSERT(0 == glob(pattern, 0, 0, &g));
  TEST_CHECK(g.gl_pathc >= 9); // f + two moments for each of three frames.
  for (size_t i = 0; i < g.gl_pathc; ++i) {
    const char *base = strrchr(g.gl_pathv[i], '/');
    base = base ? base + 1 : g.gl_pathv[i];
    char ref[PATH_MAX];
    snprintf(ref, sizeof ref, "%s/%s", sync_dir, base);
    TEST_MSG("comparing %s", base);
    TEST_CHECK(files_identical(g.gl_pathv[i], ref));
    check_readable(g.gl_pathv[i]);
  }
  globfree(&g);

  remove_gkyl_files(async_dir);
  remove_gkyl_files(sync_dir);
}
#else
static void
test_async_io_stub(void)
{
  // The asynchronous writer is a GPU fast path; CPU builds have nothing to run.
  TEST_CHECK(1);
}
#endif

TEST_LIST = {
#ifdef GKYL_HAVE_CUDA
  {"test_async_io_dev", test_async_io_dev},
#else
  {"test_async_io_stub", test_async_io_stub},
#endif
  {NULL, NULL}
};
