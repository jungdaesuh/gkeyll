// Multi-rank CPU/GPU gyrokinetic transactional checkpoint read consensus and
// geometry bundle consensus tests for Move 37 hardening.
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
#include <gkyl_gk_species_priv.h>
#include <gkyl_gyrokinetic_comms.h>
#include <gkyl_gyrokinetic_priv.h>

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
same_arrays(const struct gkyl_array *a, const struct gkyl_array *b)
{
  struct gkyl_array *ah = host_copy(a);
  bool same = same_as_host(b, ah);
  gkyl_array_release(ah);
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

static bool
same_grid(const struct gkyl_rect_grid *a, const struct gkyl_rect_grid *b)
{
  bool same = a->ndim == b->ndim && a->cellVolume == b->cellVolume;
  for (int d = 0; same && d < a->ndim; ++d) {
    same = a->lower[d] == b->lower[d] && a->upper[d] == b->upper[d] && a->cells[d] == b->cells[d] &&
           a->dx[d] == b->dx[d];
  }
  return same;
}

static bool
file_exists(const char *fname)
{
  FILE *fp = fopen(fname, "rb");
  if (fp) {
    fclose(fp);
    return true;
  }
  return false;
}

static void
eval_gk_maxwellian(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xn[0], vpar = xn[1], mu = xn[2];
  fout[0] = (1.0 + 0.1 * cos(2.0 * M_PI * x)) * exp(-0.5 * vpar * vpar - mu);
}

static void
mapc2p_1d(double t, const double *GKYL_RESTRICT zc, double *GKYL_RESTRICT xp, void *ctx)
{
  xp[0] = zc[0];
  xp[1] = zc[1];
  xp[2] = zc[2];
}

static void
bfield_1d(double t, const double *GKYL_RESTRICT zc, double *GKYL_RESTRICT fout, void *ctx)
{
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = 1.0;
}

static struct gkyl_gk *
make_gk_1x2v_inp(struct gkyl_comm *comm, int nranks, bool use_gpu, const char *name)
{
  struct gkyl_gk *inp = gkyl_calloc(1, sizeof(*inp));
  snprintf(inp->name, sizeof inp->name, "%s", name);
  inp->cdim = 1;
  inp->lower[0] = 0.0;
  inp->upper[0] = 1.0;
  inp->cells[0] = 8;
  inp->poly_order = 1;
  inp->basis_type = GKYL_BASIS_MODAL_SERENDIPITY;
  inp->cfl_frac = 1.0;
  inp->geometry = (struct gkyl_gyrokinetic_geometry){
    .geometry_id = GKYL_GEOMETRY_MAPC2P,
    .world = {0.0, 0.0},
    .mapc2p = mapc2p_1d,
    .bfield_func = bfield_1d,
  };
  inp->num_periodic_dir = 1;
  inp->periodic_dirs[0] = 0;
  inp->num_species = 1;
  inp->species[0] = (struct gkyl_gyrokinetic_species){
    .name = "ion",
    .charge = 1.0,
    .mass = 1.0,
    .vdim = 2,
    .lower = {-4.0, 0.0},
    .upper = {4.0, 4.0},
    .cells = {8, 4},
    .polarization_density = 1.0,
    .projection = {.proj_id = GKYL_PROJ_FUNC, .func = eval_gk_maxwellian},
    .collisionless = {.type = GKYL_GK_COLLISIONLESS_ES},
  };
  inp->field = (struct gkyl_gyrokinetic_field){
    .gkfield_id = GKYL_GK_FIELD_BOLTZMANN,
    .electron_mass = 1.0,
    .electron_charge = -1.0,
    .electron_temp = 1.0,
    .zero_init_field = true,
    .is_static = true,
  };
  inp->parallelism =
    (struct gkyl_app_parallelism_inp){.use_gpu = use_gpu, .cuts = {nranks}, .comm = comm};
  return inp;
}

static void
run_gk_trunc_read(bool use_gpu)
{
  int rank, nranks;
  bool use_mpi;
  get_mpi_info(&rank, &nranks, &use_mpi);
  TEST_ASSERT(8 % nranks == 0);

  char prefix[64];
  snprintf(prefix, sizeof prefix, "mctest_m37_gk_tr_%s_n%d", use_gpu ? "dev" : "ho", nranks);
  if (rank == 0) {
    cleanup_prefix(prefix);
  }
  comm_barrier();

  struct gkyl_comm *comm = gkyl_gyrokinetic_comms_new(use_mpi, use_gpu, stderr);
  struct gkyl_gk *inp = make_gk_1x2v_inp(comm, nranks, use_gpu, prefix);
  inp->geometry.skip_write_geometry = true;

  gkyl_gyrokinetic_app *app = gkyl_gyrokinetic_app_new(inp);
  struct gk_species *gks = &app->species[0];
  gkyl_gyrokinetic_app_apply_ic(app, 0.0);

  struct gkyl_array *f0 = host_copy(gks->f);
  long nonzero = 0;
  for (size_t i = 0; i < f0->size * f0->ncomp; ++i) {
    nonzero += ((const double *)f0->data)[i] != 0.0;
  }
  TEST_CHECK(nonzero > 0);

  gk_species_write_dynamic(app, gks, 0.0, 0);
  comm_barrier();

  char fname[256];
  snprintf(fname, sizeof fname, "%s-ion_0.gkyl", prefix);

  // Positive control: complete multi-rank checkpoint restores cleanly on every rank.
  gkyl_array_clear(gks->f, 0.0);
  enum gkyl_array_rio_status status = gk_species_read(app, gks, fname);
  TEST_CHECK(status == GKYL_ARRAY_RIO_SUCCESS);
  TEST_CHECK(same_on_range(gks->f, f0, &gks->local));

  // Negative control: truncating the last byte (in the last rank's block) must fail
  // on ALL ranks and leave EVERY rank's live array untouched bit-for-bit.
  gkyl_array_scale(gks->f, 3.0);
  struct gkyl_array *f_before = host_copy(gks->f);
  comm_barrier();
  if (rank == 0) {
    truncate_one_byte(fname);
  }
  comm_barrier();

  status = gk_species_read(app, gks, fname);
  TEST_CHECK_(
    status != GKYL_ARRAY_RIO_SUCCESS, "rank %d/%d got status=%d on truncated GK read", rank, nranks,
    (int)status
  );
  TEST_CHECK_(
    same_as_host(gks->f, f_before), "rank %d/%d live f changed on truncated GK read", rank, nranks
  );

  comm_barrier();
  if (rank == 0) {
    cleanup_prefix(prefix);
  }
  comm_barrier();

  gkyl_array_release(f_before);
  gkyl_array_release(f0);
  gkyl_gyrokinetic_app_release(app);
  gkyl_free(inp);
  gkyl_gyrokinetic_comms_release(comm);
}

static void
run_gk_geo_bundle_mpi(bool use_gpu)
{
  int rank, nranks;
  bool use_mpi;
  get_mpi_info(&rank, &nranks, &use_mpi);
  TEST_ASSERT(8 % nranks == 0);

  char prefix[64], bundle_base[128], my_bundle[256];
  snprintf(prefix, sizeof prefix, "mctest_m37_geo_%s_n%d", use_gpu ? "dev" : "ho", nranks);
  snprintf(bundle_base, sizeof bundle_base, "%s_bundle", prefix);
  snprintf(my_bundle, sizeof my_bundle, "%s.r%d-of-%d.gkylgeo", bundle_base, rank, nranks);
  if (rank == 0) {
    cleanup_prefix(prefix);
  }
  comm_barrier();

  struct gkyl_comm *comm = gkyl_gyrokinetic_comms_new(use_mpi, use_gpu, stderr);
  struct gkyl_gk *inp = make_gk_1x2v_inp(comm, nranks, use_gpu, prefix);
  struct gkyl_gk *inp_ff = gkyl_calloc(1, sizeof(*inp_ff));

  // 1. Write legacy geometry files on [0, 1] with 8 cells (dx = 0.125).
  gkyl_gyrokinetic_app *app_ref = gkyl_gyrokinetic_app_new(inp);
  TEST_ASSERT(app_ref != NULL);
  gkyl_gyrokinetic_app_release(app_ref);
  comm_barrier();

  // 2. Legacy read with mismatched input upper=2.0 -> must snap to file grid upper=1.0, dx=0.125.
  *inp_ff = *inp;
  inp_ff->upper[0] = 2.0;
  inp_ff->geometry.geometry_id = GKYL_GEOMETRY_FROMFILE;
  inp_ff->geometry.skip_write_geometry = true;
  gkyl_gyrokinetic_app *app_legacy = gkyl_gyrokinetic_app_new(inp_ff);
  TEST_CHECK(app_legacy->grid.upper[0] == 1.0 && app_legacy->grid.dx[0] == 0.125);

  // 3. Cold bundle write with tag, still snapping to file grid (dx=0.125).
  snprintf(inp_ff->geometry.bundle_file, sizeof inp_ff->geometry.bundle_file, "%s", bundle_base);
  snprintf(inp_ff->geometry.bundle_tag, sizeof inp_ff->geometry.bundle_tag, "%s", "m37-geo-tag");
  gkyl_gyrokinetic_app *app_cold = gkyl_gyrokinetic_app_new(inp_ff);
  comm_barrier();
  TEST_CHECK(file_exists(my_bundle));
  TEST_CHECK(same_grid(&app_legacy->grid, &app_cold->grid));
  TEST_CHECK(same_arrays(app_legacy->gk_geom->geo_int.jacobgeo, app_cold->gk_geom->geo_int.jacobgeo)
  );

  // 4. Warm hit with bundle_required=true must preserve file grid dx=0.125 and geometry.
  inp_ff->geometry.bundle_required = true;
  gkyl_gyrokinetic_app *app_warm = gkyl_gyrokinetic_app_new(inp_ff);
  TEST_CHECK(same_grid(&app_cold->grid, &app_warm->grid));
  TEST_CHECK(same_arrays(app_cold->gk_geom->geo_int.jacobgeo, app_warm->gk_geom->geo_int.jacobgeo));
  gkyl_gyrokinetic_app_release(app_warm);
  comm_barrier();

  // 5. Mixed rank hit/miss consensus (or single-rank tag mismatch fallback):
  //    rank 0 removes the last rank's shard while keeping rank 0's shard valid.
  inp_ff->geometry.bundle_required = false;
  if (nranks >= 2) {
    char victim[256];
    snprintf(victim, sizeof victim, "%s.r%d-of-%d.gkylgeo", bundle_base, nranks - 1, nranks);
    if (rank == 0) {
      remove(victim);
    }
  } else {
    snprintf(inp_ff->geometry.bundle_tag, sizeof inp_ff->geometry.bundle_tag, "%s", "m37-tag-2");
  }
  comm_barrier();

  gkyl_gyrokinetic_app *app_mixed = gkyl_gyrokinetic_app_new(inp_ff);
  comm_barrier();
  TEST_CHECK(file_exists(my_bundle));
  TEST_CHECK(same_grid(&app_cold->grid, &app_mixed->grid));
  TEST_CHECK(same_arrays(app_cold->gk_geom->geo_int.jacobgeo, app_mixed->gk_geom->geo_int.jacobgeo)
  );
  gkyl_gyrokinetic_app_release(app_mixed);

  comm_barrier();
  if (rank == 0) {
    cleanup_prefix(prefix);
  }
  comm_barrier();

  gkyl_gyrokinetic_app_release(app_cold);
  gkyl_gyrokinetic_app_release(app_legacy);
  gkyl_free(inp_ff);
  gkyl_free(inp);
  gkyl_gyrokinetic_comms_release(comm);
}

static void
test_gk_trunc_read_ho(void)
{
  run_gk_trunc_read(false);
}

static void
test_gk_geo_bundle_mpi_ho(void)
{
  run_gk_geo_bundle_mpi(false);
}

#if defined(GKYL_HAVE_CUDA) && (!defined(GKYL_HAVE_MPI) || defined(GKYL_HAVE_NCCL))
static void
test_gk_trunc_read_dev(void)
{
  run_gk_trunc_read(true);
}

static void
test_gk_geo_bundle_mpi_dev(void)
{
  run_gk_geo_bundle_mpi(true);
}
#endif

TEST_LIST = {
  {"gk_trunc_read_ho", test_gk_trunc_read_ho},
  {"gk_geo_bundle_mpi_ho", test_gk_geo_bundle_mpi_ho},
#if defined(GKYL_HAVE_CUDA) && (!defined(GKYL_HAVE_MPI) || defined(GKYL_HAVE_NCCL))
  {"gk_trunc_read_dev", test_gk_trunc_read_dev},
  {"gk_geo_bundle_mpi_dev", test_gk_geo_bundle_mpi_dev},
#endif
  {NULL, NULL}
};
