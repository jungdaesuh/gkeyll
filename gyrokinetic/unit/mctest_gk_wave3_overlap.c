// Wave 3 Track A positive activation test: batched device CFL reductions in
// gyrokinetic_dfdt and non-blocking halo overlap in
// gyrokinetic_calc_field_and_apply_bc, exercised through the multi-species
// gyrokinetic SSP-RK3 app on CPU and GPU (MPI/NCCL when available).
#define TEST_MPI

#include <acutest.h>

#include <math.h>
#include <stdio.h>
#include <string.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#endif

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_gyrokinetic_comms.h>
#include <gkyl_gyrokinetic_priv.h>

static void
mapc2p(double t, const double *GKYL_RESTRICT zc, double *GKYL_RESTRICT xp, void *ctx)
{
  xp[0] = zc[0];
  xp[1] = zc[1];
  xp[2] = zc[2];
}

static void
bfield_func(double t, const double *GKYL_RESTRICT zc, double *GKYL_RESTRICT fout, void *ctx)
{
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = 1.0;
}

static void
eval_density(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double sign = *(const double *)ctx;
  fout[0] = 1.0 + sign * 0.1 * cos(2.0 * M_PI * xn[0]);
}

static void
eval_upar(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  fout[0] = 0.0;
}

static void
eval_temp(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  fout[0] = 1.0;
}

static struct gkyl_gyrokinetic_species
make_species(const char *name, double charge, double mass, const double *sign)
{
  double vmax = 4.0;
  double mu_max = mass * vmax * vmax / 2.0; // B = 1.
  struct gkyl_gyrokinetic_species s = {
    .charge = charge,
    .mass = mass,
    .vdim = 2,
    .lower = {-vmax, 0.0},
    .upper = {vmax, mu_max},
    .cells = {4, 2},
    .polarization_density = 1.0,
    .projection =
      {
        .proj_id = GKYL_PROJ_MAXWELLIAN_PRIM,
        .density = eval_density,
        .ctx_density = (void *)sign,
        .upar = eval_upar,
        .temp = eval_temp,
      },
    .collisionless = {.type = GKYL_GK_COLLISIONLESS_ES},
  };
  snprintf(s.name, sizeof s.name, "%s", name);
  return s;
}

static void
init_inp(struct gkyl_gk *inp, bool use_gpu, int nranks)
{
  static const double elc_sign = 1.0, ion_sign = -1.0;
  memset(inp, 0, sizeof(*inp));
  snprintf(inp->name, sizeof(inp->name), "%s", "mctest_gk_wave3_overlap");
  inp->cdim = 1;
  inp->lower[0] = 0.0;
  inp->upper[0] = 1.0;
  inp->cells[0] = 8;
  inp->poly_order = 1;
  inp->basis_type = GKYL_BASIS_MODAL_SERENDIPITY;
  inp->cfl_frac = 1.0;
  inp->geometry.geometry_id = GKYL_GEOMETRY_MAPC2P;
  inp->geometry.world[0] = 0.0;
  inp->geometry.world[1] = 0.0;
  inp->geometry.mapc2p = mapc2p;
  inp->geometry.bfield_func = bfield_func;
  inp->geometry.skip_write_geometry = true;
  inp->num_periodic_dir = 1;
  inp->periodic_dirs[0] = 0;
  inp->num_species = 2;
  inp->field.gkfield_id = GKYL_GK_FIELD_ES;
  inp->field.kperpSq = 1.0;
  inp->parallelism.use_gpu = use_gpu;
  inp->parallelism.cuts[0] = nranks;
  inp->species[0] = make_species("elc", -1.0, 1.0, &elc_sign);
  inp->species[1] = make_species("ion", 1.0, 4.0, &ion_sign);
}

static double
rel_l2(const struct gkyl_array *a, const struct gkyl_array *b, const struct gkyl_range *rng)
{
  struct gkyl_array *ah = gkyl_array_new(a->type, a->ncomp, a->size);
  struct gkyl_array *bh = gkyl_array_new(b->type, b->ncomp, b->size);
  gkyl_array_copy(ah, a);
  gkyl_array_copy(bh, b);

  double num = 0.0, den = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, rng);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(rng, iter.idx);
    const double *da = gkyl_array_cfetch(ah, loc);
    const double *db = gkyl_array_cfetch(bh, loc);
    int ncomp = a->ncomp;
    for (int k = 0; k < ncomp; ++k) {
      double d = da[k] - db[k];
      num += d * d;
      den += db[k] * db[k];
    }
  }
  gkyl_array_release(ah);
  gkyl_array_release(bh);
  return den > 0.0 ? sqrt(num / den) : (num == 0.0 ? 0.0 : INFINITY);
}

static void
run_overlap(bool use_gpu)
{
  int nranks = 1;
#ifdef GKYL_HAVE_MPI
  MPI_Comm_size(MPI_COMM_WORLD, &nranks);
#endif
  bool use_mpi = nranks > 1;

  struct gkyl_comm *comm = gkyl_gyrokinetic_comms_new(use_mpi, use_gpu, stderr);
  struct gkyl_comm *comm_ref = gkyl_gyrokinetic_comms_new(use_mpi, false, stderr);

  struct gkyl_gk *inp = gkyl_calloc(1, sizeof(*inp));
  struct gkyl_gk *inp_ref = gkyl_calloc(1, sizeof(*inp_ref));
  init_inp(inp, use_gpu, nranks);
  inp->parallelism.comm = comm;
  init_inp(inp_ref, false, nranks);
  inp_ref->parallelism.comm = comm_ref;

  gkyl_gyrokinetic_app *app = gkyl_gyrokinetic_app_new(inp);
  gkyl_gyrokinetic_app *ref = gkyl_gyrokinetic_app_new(inp_ref);
  gkyl_free(inp);
  gkyl_free(inp_ref);
  gkyl_gyrokinetic_app_apply_ic(app, 0.0);
  gkyl_gyrokinetic_app_apply_ic(ref, 0.0);

  // Five SSP-RK3 steps with a dt below the CFL limit, so both apps take the
  // same dt sequence regardless of where their CFL reduction is rounded.
  for (int step = 0; step < 5; ++step) {
    gkyl_gyrokinetic_update(app, 1.0e-4);
    gkyl_gyrokinetic_update(ref, 1.0e-4);
  }

  if (use_gpu) {
    TEST_CHECK(app->n_wave3_batched_cfl_reduce > 0);
    TEST_MSG(
      "batched CFL reductions not activated (counter = %ld)", app->n_wave3_batched_cfl_reduce
    );
  } else {
    TEST_CHECK(app->n_wave3_batched_cfl_reduce == 0);
  }
  if (app->comm->array_sync_begin != 0) {
    TEST_CHECK(app->n_wave3_async_sync > 0);
    TEST_MSG("non-blocking halo sync not activated (counter = %ld)", app->n_wave3_async_sync);
  }

  for (int s = 0; s < app->num_species; ++s) {
    double err = rel_l2(app->species[s].f, ref->species[s].f, &app->species[s].local_ext);
    TEST_CHECK(err < 1e-11);
    TEST_MSG(
      "%s distribution %s vs CPU reference: rel_l2 = %.3e (bound 1e-11)",
      app->species[s].info.name, use_gpu ? "GPU" : "CPU", err
    );
  }
  double err_phi = rel_l2(app->field->phi_smooth, ref->field->phi_smooth, &app->local_ext);
  TEST_CHECK(err_phi < 1e-11);
  TEST_MSG(
    "field %s vs CPU reference: rel_l2 = %.3e (bound 1e-11)", use_gpu ? "GPU" : "CPU", err_phi
  );

  gkyl_gyrokinetic_app_release(app);
  gkyl_gyrokinetic_app_release(ref);
  gkyl_gyrokinetic_comms_release(comm);
  gkyl_gyrokinetic_comms_release(comm_ref);
}

static void
test_wave3_overlap_ho(void)
{
  run_overlap(false);
}

#ifdef GKYL_HAVE_CUDA
static void
test_wave3_overlap_dev(void)
{
#ifndef GKYL_HAVE_NCCL
  int nranks = 1;
#ifdef GKYL_HAVE_MPI
  MPI_Comm_size(MPI_COMM_WORLD, &nranks);
#endif
  if (nranks > 1) {
    return; // Multi-rank GPU requires NCCL (exercised on NCCL builds).
  }
#endif
  run_overlap(true);
}
#endif

TEST_LIST = {
  {"test_wave3_overlap_ho", test_wave3_overlap_ho},
#ifdef GKYL_HAVE_CUDA
  {"test_wave3_overlap_dev", test_wave3_overlap_dev},
#endif
  {NULL, NULL}
};
