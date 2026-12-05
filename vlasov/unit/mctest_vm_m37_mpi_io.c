// Multi-rank CPU/GPU Vlasov transactional checkpoint read consensus tests for
// Move 37 hardening.
#define TEST_MPI

#include <acutest.h>

#include <glob.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#endif

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_array_rio.h>
#include <gkyl_vlasov_comms.h>
#include <gkyl_vlasov_priv.h>

static void
comm_barrier(void)
{
#ifdef GKYL_HAVE_MPI
  MPI_Barrier(MPI_COMM_WORLD);
#endif
}

static void
get_mpi_info(int *rank, int *nranks, bool *use_mpi)
{
  *rank = 0;
  *nranks = 1;
  *use_mpi = false;
#ifdef GKYL_HAVE_MPI
  MPI_Comm_rank(MPI_COMM_WORLD, rank);
  MPI_Comm_size(MPI_COMM_WORLD, nranks);
  *use_mpi = true;
#endif
}

static void
remove_pattern(const char *pattern)
{
  glob_t g;
  if (0 == glob(pattern, 0, 0, &g)) {
    for (size_t i = 0; i < g.gl_pathc; ++i) {
      remove(g.gl_pathv[i]);
    }
    globfree(&g);
  }
}

static void
cleanup_prefix(const char *prefix)
{
  char pat[512];
  snprintf(pat, sizeof pat, "%s*", prefix);
  remove_pattern(pat);
}

static void
truncate_one_byte(const char *fname)
{
  struct stat st;
  TEST_ASSERT(0 == stat(fname, &st) && st.st_size > 0);
  TEST_ASSERT(0 == truncate(fname, st.st_size - 1));
}

static struct gkyl_array *
host_copy(const struct gkyl_array *arr)
{
  struct gkyl_array *ho = gkyl_array_new(arr->type, arr->ncomp, arr->size);
  gkyl_array_copy(ho, arr);
  return ho;
}

static bool
same_as_host(const struct gkyl_array *arr, const struct gkyl_array *ref)
{
  struct gkyl_array *ho = host_copy(arr);
  bool same = ho->size == ref->size && ho->ncomp == ref->ncomp &&
              0 == memcmp(ho->data, ref->data, ho->esznc * ho->size);
  gkyl_array_release(ho);
  return same;
}

static bool
same_on_range(const struct gkyl_array *a, const struct gkyl_array *b, const struct gkyl_range *rng)
{
  struct gkyl_array *ah = host_copy(a);
  struct gkyl_array *bh = host_copy(b);
  bool ok = ah->ncomp == bh->ncomp;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, rng);
  while (ok && gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(rng, iter.idx);
    const double *da = gkyl_array_cfetch(ah, loc);
    const double *db = gkyl_array_cfetch(bh, loc);
    for (int k = 0; k < ah->ncomp; ++k) {
      ok = ok && da[k] == db[k];
    }
  }
  gkyl_array_release(ah);
  gkyl_array_release(bh);
  return ok;
}

static void
eval_vm_maxwellian(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xn[0], v = xn[1];
  fout[0] = (1.0 + 0.1 * sin(2.0 * M_PI * x)) * exp(-0.5 * v * v) / sqrt(2.0 * M_PI);
}

static void
run_vlasov_trunc_read(bool use_gpu)
{
  int rank, nranks;
  bool use_mpi;
  get_mpi_info(&rank, &nranks, &use_mpi);
  TEST_ASSERT(8 % nranks == 0);

  char prefix[64];
  snprintf(prefix, sizeof prefix, "mctest_m37_vl_tr_%s_n%d", use_gpu ? "dev" : "ho", nranks);
  if (rank == 0) {
    cleanup_prefix(prefix);
  }
  comm_barrier();

  struct gkyl_comm *comm = gkyl_vlasov_comms_new(use_mpi, use_gpu, stderr);
  struct gkyl_vm *inp = gkyl_calloc(1, sizeof(*inp));
  snprintf(inp->name, sizeof inp->name, "%s", prefix);
  inp->cdim = 1;
  inp->vdim = 1;
  inp->lower[0] = 0.0;
  inp->upper[0] = 1.0;
  inp->cells[0] = 8;
  inp->poly_order = 1;
  inp->basis_type = GKYL_BASIS_MODAL_SERENDIPITY;
  inp->num_periodic_dir = 1;
  inp->periodic_dirs[0] = 0;
  inp->skip_field = true;
  inp->num_species = 1;
  inp->species[0] = (struct gkyl_vlasov_species){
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
        .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = eval_vm_maxwellian},
      },
  };
  inp->parallelism =
    (struct gkyl_app_parallelism_inp){.use_gpu = use_gpu, .cuts = {nranks}, .comm = comm};

  gkyl_vlasov_app *app = gkyl_vlasov_app_new(inp);
  struct vm_species *vms = app->species[0].kinetic;
  gkyl_vlasov_app_apply_ic(app, 0.0);
  struct gkyl_update_status st = gkyl_vlasov_update(app, 1.0e-3);
  TEST_CHECK(st.success);
  gkyl_vlasov_app_write(app, app->tcurr, 1);
  comm_barrier();

  struct gkyl_array *f0 = host_copy(vms->f);
  long nonzero = 0;
  for (size_t i = 0; i < f0->size * f0->ncomp; ++i) {
    nonzero += ((const double *)f0->data)[i] != 0.0;
  }
  TEST_CHECK(nonzero > 0);

  char fname[256];
  snprintf(fname, sizeof fname, "%s-elc_1.gkyl", prefix);

  // Positive control: complete multi-rank checkpoint restores cleanly on every rank.
  gkyl_array_clear(vms->f, 0.0);
  struct gkyl_app_restart_status rstat = gkyl_vlasov_app_from_file_species(app, 0, fname);
  TEST_CHECK(rstat.io_status == GKYL_ARRAY_RIO_SUCCESS);
  TEST_CHECK(same_on_range(vms->f, f0, &vms->local));

  // Negative control: last-byte truncation fails on EVERY rank and keeps live f intact.
  gkyl_array_scale(vms->f, 3.0);
  struct gkyl_array *f_before = host_copy(vms->f);
  comm_barrier();
  if (rank == 0) {
    truncate_one_byte(fname);
  }
  comm_barrier();

  rstat = gkyl_vlasov_app_from_file_species(app, 0, fname);
  TEST_CHECK_(
    rstat.io_status != GKYL_ARRAY_RIO_SUCCESS, "rank %d/%d got status=%d on truncated Vlasov read",
    rank, nranks, (int)rstat.io_status
  );
  TEST_CHECK_(
    same_as_host(vms->f, f_before), "rank %d/%d live f changed on truncated Vlasov read", rank,
    nranks
  );

  comm_barrier();
  if (rank == 0) {
    cleanup_prefix(prefix);
  }
  comm_barrier();

  gkyl_array_release(f_before);
  gkyl_array_release(f0);
  gkyl_vlasov_app_release(app);
  gkyl_free(inp);
  gkyl_vlasov_comms_release(comm);
}

static void
test_vlasov_trunc_read_ho(void)
{
  run_vlasov_trunc_read(false);
}

#if defined(GKYL_HAVE_CUDA) && (!defined(GKYL_HAVE_MPI) || defined(GKYL_HAVE_NCCL))
static void
test_vlasov_trunc_read_dev(void)
{
  run_vlasov_trunc_read(true);
}
#endif

TEST_LIST = {
  {"vlasov_trunc_read_ho", test_vlasov_trunc_read_ho},
#if defined(GKYL_HAVE_CUDA) && (!defined(GKYL_HAVE_MPI) || defined(GKYL_HAVE_NCCL))
  {"vlasov_trunc_read_dev", test_vlasov_trunc_read_dev},
#endif
  {NULL, NULL}
};
