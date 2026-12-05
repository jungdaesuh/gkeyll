// Test that the integrated positivity diagnostic of a gyrokinetic species reports the change the
// positivity shift (and, if enabled, the quasineutrality rescale) made to f, for one or more species.
#include <acutest.h>

#include <math.h>

#include <gkyl_gyrokinetic_comms.h>
#include <gkyl_gyrokinetic_priv.h>

struct pos_diag_ctx {
  double n0; // Top hat density.
  double v0; // Top hat half width in vpar.
};

static void
eval_top_hat(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  // A top hat in vpar: its projection has negative nodes near the discontinuities.
  const struct pos_diag_ctx *tc = ctx;
  fout[0] = fabs(xn[1]) < tc->v0 ? tc->n0 / (2.0 * tc->v0) : 0.0;
}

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

static struct gkyl_gyrokinetic_species
make_species(const char *name, double charge, bool quasineut_rescale, struct pos_diag_ctx *ctx)
{
  double vt = 1.0 / 3.0;
  struct gkyl_gyrokinetic_species s = {
    .charge = charge,
    .mass = 1.0,
    .vdim = 2,
    .lower = {-8.0 * vt, 0.0},
    .upper = {8.0 * vt, 0.5 * pow(3.5 * vt, 2.0)},
    .cells = {16, 4},
    .polarization_density = ctx->n0,
    .projection = {.proj_id = GKYL_PROJ_FUNC, .func = eval_top_hat, .ctx_func = ctx},
    .collisionless = {.type = GKYL_GK_COLLISIONLESS_ES},
    .positivity =
      {
        .type = GKYL_GK_POSITIVITY_SHIFT,
        .quasineutrality_rescale = quasineut_rescale,
        .write_diagnostics = true,
      },
  };
  snprintf(s.name, sizeof(s.name), "%s", name);
  return s;
}

// Integrated M0M1M2PARM2PERP moments of df over the local range, on the host.
static void
integrated_moms_of(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, const struct gkyl_array *df, double *out
)
{
  struct gk_positivity *pos = &gks->positivity;
  int num_mom = pos->integ_moms.num_mom;
  gk_species_moment_calc(app, &pos->integ_moms, gks->local, app->local, df);
  gkyl_array_reduce_range(pos->red_integ_diag, pos->integ_moms.marr, GKYL_SUM, &app->local);
  if (app->use_gpu) {
    gkyl_cu_memcpy(out, pos->red_integ_diag, sizeof(double[num_mom]), GKYL_CU_MEMCPY_D2H);
  } else {
    memcpy(out, pos->red_integ_diag, sizeof(double[num_mom]));
  }
}

static void
test_pos_diag(int num_species, bool quasineut_rescale, bool use_gpu)
{
  struct pos_diag_ctx ctx = {.n0 = 1.0, .v0 = sqrt(3.0) / 3.0};
  struct gkyl_comm *comm = gkyl_gyrokinetic_comms_new(false, use_gpu, stderr);

  struct gkyl_gk app_inp = {
    .name = "ctest_gk_species_positivity_diag",
    .cdim = 1,
    .lower = {0.0},
    .upper = {1.0},
    .cells = {2},
    .poly_order = 1,
    .basis_type = GKYL_BASIS_MODAL_SERENDIPITY,
    .cfl_frac = 1.0,
    .geometry =
      {
        .geometry_id = GKYL_GEOMETRY_MAPC2P,
        .world = {0.0, 0.0},
        .mapc2p = mapc2p,
        .bfield_func = bfield_func,
      },
    .num_periodic_dir = 1,
    .periodic_dirs = {0},
    .num_species = num_species,
    .field =
      {
        .gkfield_id = GKYL_GK_FIELD_BOLTZMANN,
        .electron_mass = 1.0,
        .electron_charge = -1.0,
        .electron_temp = 1.0 / 9.0,
        .zero_init_field = true,
        .is_static = true,
      },
    .parallelism = {.use_gpu = use_gpu, .cuts = {1}, .comm = comm},
  };
  const char *names[] = {"ion", "elc"};
  const double charges[] = {1.0, -1.0};
  for (int i = 0; i < num_species; ++i) {
    app_inp.species[i] = make_species(names[i], charges[i], quasineut_rescale, &ctx);
  }

  gkyl_gyrokinetic_app *app = gkyl_gyrokinetic_app_new(&app_inp);
  gkyl_gyrokinetic_app_apply_ic(app, 0.0);
  TEST_CHECK(app->post_positivity_quasineut == (quasineut_rescale && num_species > 1));

  struct gkyl_array *f_pre[num_species], *df[num_species];
  struct gkyl_array *fout[num_species];
  for (int i = 0; i < num_species; ++i) {
    struct gk_species *gks = &app->species[i];
    f_pre[i] = mkarr(use_gpu, gks->f->ncomp, gks->f->size);
    df[i] = mkarr(use_gpu, gks->f->ncomp, gks->f->size);
    gkyl_array_copy(f_pre[i], gks->f);
    // The first integrated diagnostic of the run (t = 0) reports zero, as in the app.
    gk_species_positivity_calc_integrated_diags(app, gks, &gks->positivity, 0.0);
  }

  // One positivity application, the way gyrokinetic_update_ssp_rk3.c does it.
  for (int i = 0; i < num_species; ++i) {
    struct gk_species *gks = &app->species[i];
    gk_species_positivity_apply(app, gks, &gks->positivity, gks->fnew, gks->f);
    fout[i] = gks->f;
  }
  gyrokinetic_post_positivity_quasineut(app, fout);

  for (int i = 0; i < num_species; ++i) {
    struct gk_species *gks = &app->species[i];
    struct gk_positivity *pos = &gks->positivity;
    int num_mom = pos->integ_moms.num_mom;

    gk_species_positivity_calc_integrated_diags(app, gks, pos, 1.0);
    TEST_CHECK(gkyl_dynvec_size(pos->integ_diag) == 2);
    double diag[num_mom];
    gkyl_dynvec_getlast(pos->integ_diag, diag);

    // Reference: integrated moments of f_after - f_before, and of f_before.
    gkyl_array_set(df[i], 1.0, gks->f);
    gkyl_array_accumulate(df[i], -1.0, f_pre[i]);
    double dmom[num_mom], mom_pre[num_mom];
    integrated_moms_of(app, gks, df[i], dmom);
    integrated_moms_of(app, gks, f_pre[i], mom_pre);

    // The shift keeps each cell's M0 but raises the energy; it must have changed this species, or
    // the test proves nothing.
    TEST_CHECK(fabs(dmom[2]) > 1e-8 * fabs(mom_pre[2]));
    TEST_MSG("%s: shift changed M2 by %.6e of %.6e", gks->info.name, dmom[2], mom_pre[2]);
    // The diagnostic and the reference sum the same integrand in orders that need not agree (GPU
    // atomics change the order from run to run), so they may differ by a few ulps of the
    // integrand's magnitude, int |w_k f|, not of the moment itself. The weights of M0, M2par and
    // M2perp are non-negative, so for f >= 0 (up to the projection's small negative lobes) their
    // own values are that magnitude. M1 = int vpar f is zero here by symmetry, so |M1| is roundoff
    // and bounds nothing; Cauchy-Schwarz gives int |vpar| f <= sqrt(M0 * M2par), a scale
    // independent of M1's value.
    double scale[num_mom];
    for (int k = 0; k < num_mom; ++k) {
      scale[k] = fabs(mom_pre[k]);
    }
    scale[1] = sqrt(fabs(mom_pre[0] * mom_pre[2]));
    for (int k = 0; k < num_mom; ++k) {
      TEST_CHECK(fabs(diag[k] - dmom[k]) <= 1e-12 * scale[k]);
      TEST_MSG(
        "%s mom %d: diagnostic %.15e, change %.15e, before %.15e, scale %.15e", gks->info.name, k,
        diag[k], dmom[k], mom_pre[k], scale[k]
      );
    }
  }

  for (int i = 0; i < num_species; ++i) {
    gkyl_array_release(f_pre[i]);
    gkyl_array_release(df[i]);
  }
  gkyl_gyrokinetic_app_release(app);
  gkyl_gyrokinetic_comms_release(comm);
}

static void
test_pos_diag_one_species_ho(void)
{
  test_pos_diag(1, false, false);
}

static void
test_pos_diag_two_species_ho(void)
{
  test_pos_diag(2, false, false);
}

static void
test_pos_diag_two_species_quasineut_ho(void)
{
  test_pos_diag(2, true, false);
}

#ifdef GKYL_HAVE_CUDA
static void
test_pos_diag_one_species_dev(void)
{
  test_pos_diag(1, false, true);
}

static void
test_pos_diag_two_species_dev(void)
{
  test_pos_diag(2, false, true);
}

static void
test_pos_diag_two_species_quasineut_dev(void)
{
  test_pos_diag(2, true, true);
}
#endif

TEST_LIST = {
  {"test_pos_diag_one_species_ho", test_pos_diag_one_species_ho},
  {"test_pos_diag_two_species_ho", test_pos_diag_two_species_ho},
  {"test_pos_diag_two_species_quasineut_ho", test_pos_diag_two_species_quasineut_ho},
#ifdef GKYL_HAVE_CUDA
  {"test_pos_diag_one_species_dev", test_pos_diag_one_species_dev},
  {"test_pos_diag_two_species_dev", test_pos_diag_two_species_dev},
  {"test_pos_diag_two_species_quasineut_dev", test_pos_diag_two_species_quasineut_dev},
#endif
  {NULL, NULL}
};
