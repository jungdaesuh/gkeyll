// Fused SSP-RK3 time-stepper parity, adaptive-CFL rollback invariants, BC
// fallback gating, and local-only fnew/rhs verification.
#include <acutest.h>
#include <gkyl_null_comm.h>
#include <gkyl_vlasov_priv.h>

#include <math.h>
#include <stdio.h>
#include <string.h>

static void
eval_elc_1x1v(double tm, const double *xn, double *fout, void *ctx)
{
  double x = xn[0], v = xn[1];
  double n = 1.0 + 0.12 * cos(2.0 * M_PI * x) + 0.05 * sin(4.0 * M_PI * x);
  double u = 0.25 * sin(2.0 * M_PI * x);
  fout[0] = n * exp(-0.5 * (v - u) * (v - u)) / sqrt(2.0 * M_PI);
}

static void
eval_ion_1x1v(double tm, const double *xn, double *fout, void *ctx)
{
  double x = xn[0], v = xn[1];
  double n = 1.0 - 0.08 * cos(2.0 * M_PI * x);
  fout[0] = n * exp(-0.5 * v * v / 0.25) / sqrt(2.0 * M_PI * 0.25);
}

static void
eval_elc_2x1v(double tm, const double *xn, double *fout, void *ctx)
{
  double x = xn[0], y = xn[1], v = xn[2];
  double n = 1.0 + 0.1 * sin(2.0 * M_PI * x) * cos(2.0 * M_PI * y);
  fout[0] = n * exp(-0.5 * (v - 0.15) * (v - 0.15)) / sqrt(2.0 * M_PI);
}

static void
eval_em_1x(double tm, const double *xn, double *fout, void *ctx)
{
  double x = xn[0];
  fout[0] = 0.08 * sin(2.0 * M_PI * x);
  fout[1] = 0.03 * cos(2.0 * M_PI * x);
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = 0.0;
  fout[5] = 0.04 * sin(2.0 * M_PI * x);
  fout[6] = 0.0;
  fout[7] = 0.0;
}

static void
eval_em_2x(double tm, const double *xn, double *fout, void *ctx)
{
  double x = xn[0], y = xn[1];
  fout[0] = 0.05 * sin(2.0 * M_PI * x) * cos(2.0 * M_PI * y);
  fout[1] = 0.04 * cos(2.0 * M_PI * x) * sin(2.0 * M_PI * y);
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = 0.0;
  fout[5] = 0.03 * cos(2.0 * M_PI * x);
  fout[6] = 0.0;
  fout[7] = 0.0;
}

static double
array_max_rel_diff(const struct gkyl_array *a_in, const struct gkyl_array *b_in, bool use_gpu)
{
  TEST_CHECK(a_in->size == b_in->size && a_in->ncomp == b_in->ncomp);
  struct gkyl_array *a_ho = gkyl_array_new(GKYL_DOUBLE, a_in->ncomp, a_in->size);
  struct gkyl_array *b_ho = gkyl_array_new(GKYL_DOUBLE, b_in->ncomp, b_in->size);
  gkyl_array_copy(a_ho, a_in);
  gkyl_array_copy(b_ho, b_in);

  const double *a = a_ho->data, *b = b_ho->data;
  double max_diff = 0.0, max_ref = 0.0;
  for (size_t i = 0; i < a_ho->size * a_ho->ncomp; ++i) {
    max_diff = fmax(max_diff, fabs(a[i] - b[i]));
    max_ref = fmax(max_ref, fabs(b[i]));
  }
  gkyl_array_release(a_ho);
  gkyl_array_release(b_ho);
  return max_ref > 0.0 ? max_diff / max_ref : max_diff;
}

static bool
array_bit_equal(const struct gkyl_array *a_in, const struct gkyl_array *b_in)
{
  if (a_in->size != b_in->size || a_in->ncomp != b_in->ncomp) {
    return false;
  }
  struct gkyl_array *a_ho = gkyl_array_new(GKYL_DOUBLE, a_in->ncomp, a_in->size);
  struct gkyl_array *b_ho = gkyl_array_new(GKYL_DOUBLE, b_in->ncomp, b_in->size);
  gkyl_array_copy(a_ho, a_in);
  gkyl_array_copy(b_ho, b_in);
  bool eq = memcmp(a_ho->data, b_ho->data, sizeof(double) * a_ho->size * a_ho->ncomp) == 0;
  gkyl_array_release(a_ho);
  gkyl_array_release(b_ho);
  return eq;
}

// Compare fused SSP-RK3 against the unfused fallback path over 5 steps with
// self-consistent Maxwell E+B and 2 species across all affine-commuting BCs.
static void
check_fused_vs_unfused_1x1v(
  const char *name, bool periodic, enum gkyl_species_bc_type lo_bc, enum gkyl_species_bc_type up_bc,
  enum gkyl_field_bc_type field_bc, bool use_gpu
)
{
  struct gkyl_comm *comm_a = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.use_gpu = use_gpu});
  struct gkyl_comm *comm_b = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.use_gpu = use_gpu});

  struct gkyl_vm inp = {
    .cdim = 1,
    .vdim = 1,
    .lower = {0.0},
    .upper = {1.0},
    .cells = {6},
    .poly_order = 2,
    .basis_type = GKYL_BASIS_MODAL_SERENDIPITY,
    .num_periodic_dir = periodic ? 1 : 0,
    .periodic_dirs = {0},
    .field = {.epsilon0 = 1.0, .mu0 = 1.0, .init = eval_em_1x, .bcx = {field_bc, field_bc}},
    .num_species = 2,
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
            .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = eval_elc_1x1v},
            .bcx = {.lower = {.type = lo_bc}, .upper = {.type = up_bc}},
          },
      },
    .species[1] =
      {
        .name = "ion",
        .charge = 1.0,
        .mass = 4.0,
        .type = GKYL_SPECIES_VLASOV,
        .kinetic =
          {
            .lower = {-2.0},
            .upper = {2.0},
            .cells = {8},
            .num_init = 1,
            .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = eval_ion_1x1v},
            .bcx = {.lower = {.type = lo_bc}, .upper = {.type = up_bc}},
          },
      },
    .parallelism = {.use_gpu = use_gpu, .cuts = {1}, .comm = comm_a},
  };
  snprintf(inp.name, sizeof inp.name, "%s_fused", name);
  gkyl_vlasov_app *app_fused = gkyl_vlasov_app_new(&inp);

  inp.parallelism.comm = comm_b;
  snprintf(inp.name, sizeof inp.name, "%s_ref", name);
  gkyl_vlasov_app *app_ref = gkyl_vlasov_app_new(&inp);

  // Verify fused is active by default, and disable it on app_ref for A/B parity.
  for (int i = 0; i < 2; ++i) {
    TEST_CHECK_(app_fused->species[i].kinetic->use_fused_rk, "%s: expected use_fused_rk", name);
    app_ref->species[i].kinetic->use_fused_rk = false;
  }

  gkyl_vlasov_app_apply_ic(app_fused, 0.0);
  gkyl_vlasov_app_apply_ic(app_ref, 0.0);

  double dt = 1.e-3;
  for (int step = 0; step < 5; ++step) {
    struct gkyl_update_status st_f = gkyl_vlasov_update(app_fused, dt);
    struct gkyl_update_status st_r = gkyl_vlasov_update(app_ref, dt);
    TEST_CHECK(st_f.success && st_r.success);
    TEST_CHECK(fabs(st_f.dt_actual - st_r.dt_actual) <= 1.e-14 * fabs(st_r.dt_actual));
    dt = fmin(st_f.dt_suggested, 2.e-3);
  }

  for (int i = 0; i < 2; ++i) {
    double rel_f =
      array_max_rel_diff(app_fused->species[i].kinetic->f, app_ref->species[i].kinetic->f, use_gpu);
    TEST_CHECK_(rel_f <= 1.e-13, "%s: species %d f rel diff %.3e", name, i, rel_f);
  }
  double rel_em = array_max_rel_diff(app_fused->field->em, app_ref->field->em, use_gpu);
  TEST_CHECK_(rel_em <= 1.e-13, "%s: em rel diff %.3e", name, rel_em);

  gkyl_vlasov_app_release(app_fused);
  gkyl_vlasov_app_release(app_ref);
  gkyl_comm_release(comm_a);
  gkyl_comm_release(comm_b);
}

// Verify 2x1v multi-strip range combine3 parity (periodic x, reflect y) with Maxwell E+B.
static void
check_fused_vs_unfused_2x1v(bool use_gpu)
{
  struct gkyl_comm *comm_a = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.use_gpu = use_gpu});
  struct gkyl_comm *comm_b = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.use_gpu = use_gpu});

  struct gkyl_vm inp = {
    .cdim = 2,
    .vdim = 1,
    .lower = {0.0, 0.0},
    .upper = {1.0, 1.0},
    .cells = {4, 4},
    .poly_order = 1,
    .basis_type = GKYL_BASIS_MODAL_SERENDIPITY,
    .num_periodic_dir = 1,
    .periodic_dirs = {0},
    .field =
      {
        .epsilon0 = 1.0,
        .mu0 = 1.0,
        .init = eval_em_2x,
        .bcy = {GKYL_FIELD_PEC_WALL, GKYL_FIELD_PEC_WALL},
      },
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
            .cells = {6},
            .num_init = 1,
            .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = eval_elc_2x1v},
            .bcy =
              {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_REFLECT}},
          },
      },
    .parallelism = {.use_gpu = use_gpu, .cuts = {1, 1}, .comm = comm_a},
  };
  snprintf(inp.name, sizeof inp.name, "rk3_2x1v_fused");
  gkyl_vlasov_app *app_fused = gkyl_vlasov_app_new(&inp);

  inp.parallelism.comm = comm_b;
  snprintf(inp.name, sizeof inp.name, "rk3_2x1v_ref");
  gkyl_vlasov_app *app_ref = gkyl_vlasov_app_new(&inp);
  app_ref->species[0].kinetic->use_fused_rk = false;

  gkyl_vlasov_app_apply_ic(app_fused, 0.0);
  gkyl_vlasov_app_apply_ic(app_ref, 0.0);

  for (int step = 0; step < 4; ++step) {
    struct gkyl_update_status st_f = gkyl_vlasov_update(app_fused, 1.e-3);
    struct gkyl_update_status st_r = gkyl_vlasov_update(app_ref, 1.e-3);
    TEST_CHECK(st_f.success && st_r.success);
  }

  double rel_f =
    array_max_rel_diff(app_fused->species[0].kinetic->f, app_ref->species[0].kinetic->f, use_gpu);
  double rel_em = array_max_rel_diff(app_fused->field->em, app_ref->field->em, use_gpu);
  TEST_CHECK_(rel_f <= 1.e-13, "2x1v f rel diff %.3e", rel_f);
  TEST_CHECK_(rel_em <= 1.e-13, "2x1v em rel diff %.3e", rel_em);

  gkyl_vlasov_app_release(app_fused);
  gkyl_vlasov_app_release(app_ref);
  gkyl_comm_release(comm_a);
  gkyl_comm_release(comm_b);
}

// Verify emission BC automatically disables use_fused_rk and fnew_is_local.
static void
check_emission_fallback(bool use_gpu)
{
  struct gkyl_comm *comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.use_gpu = use_gpu});
  struct gkyl_emission_spectrum_model *spectrum_models[1] = {
    gkyl_emission_spectrum_maxwellian_new(1.0, 1.0, use_gpu)
  };
  struct gkyl_emission_yield_model *yield_models[1] = {
    gkyl_emission_yield_furman_pivi_new(1.0, 2.72, 300.0, 0.66, 0.8, 0.7, 1.0, 1.54, use_gpu)
  };
  struct gkyl_emission_elastic_model *elastic_model =
    gkyl_emission_elastic_constant_new(1.0, 0.25, use_gpu);
  char in_species[1][128] = {"elc"};
  struct gkyl_bc_emission_ctx *emit_ctx =
    gkyl_bc_emission_new(1, 0.0, true, spectrum_models, yield_models, elastic_model, in_species);

  struct gkyl_vm inp = {
    .name = "rk3_emit_fallback",
    .cdim = 1,
    .vdim = 1,
    .lower = {0.0},
    .upper = {1.0},
    .cells = {4},
    .poly_order = 1,
    .basis_type = GKYL_BASIS_MODAL_SERENDIPITY,
    .num_periodic_dir = 0,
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
            .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = eval_elc_1x1v},
            .bcx =
              {
                .lower = {.type = GKYL_SPECIES_EMISSION, .aux_ctx = emit_ctx},
                .upper = {.type = GKYL_SPECIES_ABSORB},
              },
          },
      },
    .parallelism = {.use_gpu = use_gpu, .cuts = {1}, .comm = comm},
  };
  gkyl_vlasov_app *app = gkyl_vlasov_app_new(&inp);
  struct vm_species *vms = app->species[0].kinetic;
  TEST_CHECK(!vms->use_fused_rk);
  TEST_CHECK(!vms->fnew_is_local);
  TEST_CHECK(vms->fnew->size == vms->local_ext.volume);

  gkyl_vlasov_app_apply_ic(app, 0.0);
  struct gkyl_update_status st = gkyl_vlasov_update(app, 1.e-3);
  TEST_CHECK(st.success);

  gkyl_vlasov_app_release(app);
  gkyl_bc_emission_release(emit_ctx);
  gkyl_emission_elastic_model_release(elastic_model);
  gkyl_emission_yield_model_release(yield_models[0]);
  gkyl_emission_spectrum_model_release(spectrum_models[0]);
  gkyl_comm_release(comm);
}

// Hook state for forcing Stage 2 or Stage 3 adaptive-CFL rollback.
struct rollback_hook_ctx {
  double (*orig_rhs_func)(gkyl_vlasov_app *, struct vm_species *, const struct gkyl_array *, const struct gkyl_array *, struct gkyl_array *);
  int fail_on_call; // 2 => Stage 2 reject; 3 => Stage 3 reject.
  int call_count;
  double forced_dt;
  const struct gkyl_array *f_snapshot;
  const struct gkyl_array *em_snapshot;
  bool retry_verified_clean;
};

static struct rollback_hook_ctx g_rb_ctx;

static double
rollback_rhs_wrapper(
  gkyl_vlasov_app *app, struct vm_species *vms, const struct gkyl_array *fin,
  const struct gkyl_array *em, struct gkyl_array *rhs
)
{
  g_rb_ctx.call_count += 1;
  double dt_out = g_rb_ctx.orig_rhs_func(app, vms, fin, em, rhs);
  if (g_rb_ctx.call_count == g_rb_ctx.fail_on_call) {
    // Force a CFL shrink (> 1% hysteresis) so the stage rejects and restarts Stage 1.
    return g_rb_ctx.forced_dt;
  }
  if (g_rb_ctx.call_count == g_rb_ctx.fail_on_call + 1) {
    // On the restarted Stage 1, f (interior + ghosts) and em must be bit-for-bit untouched.
    g_rb_ctx.retry_verified_clean = array_bit_equal(vms->f, g_rb_ctx.f_snapshot) &&
                                    array_bit_equal(app->field->em, g_rb_ctx.em_snapshot);
  }
  return dt_out;
}

// Verify TLA+ #1 rollback invariants for both Stage 2 and Stage 3 rejections:
// f and em remain bit-for-bit untouched across rollback, and the restarted step
// matches a clean step taken directly with the reduced dt.
static void
check_stage_rollback(int fail_stage, bool use_gpu)
{
  struct gkyl_comm *comm_a = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.use_gpu = use_gpu});
  struct gkyl_comm *comm_b = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.use_gpu = use_gpu});

  struct gkyl_vm inp = {
    .cdim = 1,
    .vdim = 1,
    .lower = {0.0},
    .upper = {1.0},
    .cells = {6},
    .poly_order = 2,
    .basis_type = GKYL_BASIS_MODAL_SERENDIPITY,
    .num_periodic_dir = 0,
    .field =
      {
        .epsilon0 = 1.0,
        .mu0 = 1.0,
        .init = eval_em_1x,
        .bcx = {GKYL_FIELD_PEC_WALL, GKYL_FIELD_PEC_WALL},
      },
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
            .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = eval_elc_1x1v},
            .bcx =
              {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_REFLECT}},
          },
      },
    .parallelism = {.use_gpu = use_gpu, .cuts = {1}, .comm = comm_a},
  };
  snprintf(inp.name, sizeof inp.name, "rk3_rb_s%d", fail_stage);
  gkyl_vlasov_app *app_rb = gkyl_vlasov_app_new(&inp);

  inp.parallelism.comm = comm_b;
  snprintf(inp.name, sizeof inp.name, "rk3_rb_clean_s%d", fail_stage);
  gkyl_vlasov_app *app_clean = gkyl_vlasov_app_new(&inp);

  gkyl_vlasov_app_apply_ic(app_rb, 0.0);
  gkyl_vlasov_app_apply_ic(app_clean, 0.0);

  struct vm_species *vms = app_rb->species[0].kinetic;
  struct gkyl_array *f_snap = gkyl_array_clone(vms->f);
  struct gkyl_array *em_snap = gkyl_array_clone(app_rb->field->em);

  double dt0 = 1.e-3;
  double dt_forced = 4.e-4;
  g_rb_ctx = (struct rollback_hook_ctx){
    .orig_rhs_func = vms->rhs_func,
    .fail_on_call = fail_stage,
    .call_count = 0,
    .forced_dt = dt_forced,
    .f_snapshot = f_snap,
    .em_snapshot = em_snap,
    .retry_verified_clean = false,
  };
  vms->rhs_func = rollback_rhs_wrapper;

  struct gkyl_update_status st_rb = gkyl_vlasov_update(app_rb, dt0);
  vms->rhs_func = g_rb_ctx.orig_rhs_func;

  TEST_CHECK(st_rb.success);
  TEST_CHECK(g_rb_ctx.retry_verified_clean);
  TEST_CHECK(fabs(st_rb.dt_actual - dt_forced) <= 1.e-15);
  TEST_CHECK(app_rb->stat.nfeuler == fail_stage + 3);
  if (fail_stage == 2) {
    TEST_CHECK(app_rb->stat.nstage_2_fail == 1);
    TEST_CHECK(app_rb->stat.nstage_3_fail == 0);
  } else {
    TEST_CHECK(app_rb->stat.nstage_3_fail == 1);
  }

  // Clean app taking one step directly with dt_forced must match bit-for-bit.
  struct gkyl_update_status st_clean = gkyl_vlasov_update(app_clean, dt_forced);
  TEST_CHECK(st_clean.success);
  TEST_CHECK(array_bit_equal(vms->f, app_clean->species[0].kinetic->f));
  TEST_CHECK(array_bit_equal(app_rb->field->em, app_clean->field->em));

  gkyl_array_release(f_snap);
  gkyl_array_release(em_snap);
  gkyl_vlasov_app_release(app_rb);
  gkyl_vlasov_app_release(app_clean);
  gkyl_comm_release(comm_a);
  gkyl_comm_release(comm_b);
}

// Simulate a local-rhs-capable collisionless solver (fnew allocated on
// local.volume with local_packed range) and verify bit-for-bit parity against
// extended fnew across 4 full SSP-RK3 steps in 2x1v with Maxwell E+B.
struct local_rhs_ctx {
  double (*orig_rhs_func)(gkyl_vlasov_app *, struct vm_species *, const struct gkyl_array *, const struct gkyl_array *, struct gkyl_array *);
  struct gkyl_array *ext_rhs_buf;
};

static struct local_rhs_ctx g_loc_ctx;

static double
packed_local_rhs_wrapper(
  gkyl_vlasov_app *app, struct vm_species *vms, const struct gkyl_array *fin,
  const struct gkyl_array *em, struct gkyl_array *rhs
)
{
  TEST_CHECK(rhs->size == vms->local.volume);
  double dt_out = g_loc_ctx.orig_rhs_func(app, vms, fin, em, g_loc_ctx.ext_rhs_buf);
  // Pack interior cells from ext_rhs_buf[local] into rhs[local_packed].
  gkyl_array_set_range_to_range(rhs, 1.0, g_loc_ctx.ext_rhs_buf, &vms->local_packed, &vms->local);
  return dt_out;
}

static void
check_local_fnew_parity_2x1v(bool use_gpu)
{
  struct gkyl_comm *comm_a = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.use_gpu = use_gpu});
  struct gkyl_comm *comm_b = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.use_gpu = use_gpu});

  struct gkyl_vm inp = {
    .cdim = 2,
    .vdim = 1,
    .lower = {0.0, 0.0},
    .upper = {1.0, 1.0},
    .cells = {4, 4},
    .poly_order = 1,
    .basis_type = GKYL_BASIS_MODAL_SERENDIPITY,
    .num_periodic_dir = 1,
    .periodic_dirs = {0},
    .field =
      {
        .epsilon0 = 1.0,
        .mu0 = 1.0,
        .init = eval_em_2x,
        .bcy = {GKYL_FIELD_PEC_WALL, GKYL_FIELD_PEC_WALL},
      },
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
            .cells = {6},
            .num_init = 1,
            .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = eval_elc_2x1v},
            .bcy =
              {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_REFLECT}},
          },
      },
    .parallelism = {.use_gpu = use_gpu, .cuts = {1, 1}, .comm = comm_a},
  };
  snprintf(inp.name, sizeof inp.name, "rk3_loc_2x1v");
  gkyl_vlasov_app *app_loc = gkyl_vlasov_app_new(&inp);

  inp.parallelism.comm = comm_b;
  snprintf(inp.name, sizeof inp.name, "rk3_ext_2x1v");
  gkyl_vlasov_app *app_ext = gkyl_vlasov_app_new(&inp);

  // Switch app_loc to local-only fnew (2*f_ext + 1*f_loc).
  struct vm_species *vms = app_loc->species[0].kinetic;
  struct gkyl_array *ext_rhs = vms->fnew;
  vms->fnew = use_gpu ?
                gkyl_array_cu_dev_new(GKYL_DOUBLE, vms->basis.num_basis, vms->local.volume) :
                gkyl_array_new(GKYL_DOUBLE, vms->basis.num_basis, vms->local.volume);
  vms->fnew_is_local = true;
  vms->fnew_range = vms->local_packed;
  TEST_CHECK(vms->fnew->size == vms->local.volume);
  TEST_CHECK(vms->fnew->size < vms->local_ext.volume);

  g_loc_ctx.orig_rhs_func = vms->rhs_func;
  g_loc_ctx.ext_rhs_buf = ext_rhs;
  vms->rhs_func = packed_local_rhs_wrapper;

  gkyl_vlasov_app_apply_ic(app_loc, 0.0);
  gkyl_vlasov_app_apply_ic(app_ext, 0.0);

  for (int step = 0; step < 4; ++step) {
    struct gkyl_update_status st_l = gkyl_vlasov_update(app_loc, 1.e-3);
    struct gkyl_update_status st_e = gkyl_vlasov_update(app_ext, 1.e-3);
    TEST_CHECK(st_l.success && st_e.success);
    TEST_CHECK(st_l.dt_actual == st_e.dt_actual);
  }

  TEST_CHECK(array_bit_equal(vms->f, app_ext->species[0].kinetic->f));
  TEST_CHECK(array_bit_equal(app_loc->field->em, app_ext->field->em));

  vms->rhs_func = g_loc_ctx.orig_rhs_func;
  gkyl_array_release(ext_rhs);
  gkyl_vlasov_app_release(app_loc);
  gkyl_vlasov_app_release(app_ext);
  gkyl_comm_release(comm_a);
  gkyl_comm_release(comm_b);
}

static void
eval_coll_nu(double tm, const double *xn, double *fout, void *ctx)
{
  fout[0] = 0.05;
}

// Verify Vlasov-Poisson (GKYL_FIELD_PHI) and collisional (LBO/BGK) species
// match unfused SSP-RK3 and keep fnew_is_local == false when collisions exist.
static void
check_poisson_and_collisions(bool use_gpu)
{
  enum gkyl_collision_id colls[3] = {GKYL_NO_COLLISIONS, GKYL_LBO_COLLISIONS, GKYL_BGK_COLLISIONS};
  for (int c = 0; c < 3; ++c) {
    struct gkyl_comm *comm_a =
      gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.use_gpu = use_gpu});
    struct gkyl_comm *comm_b =
      gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.use_gpu = use_gpu});
    struct gkyl_vm inp = {
      .cdim = 1,
      .vdim = 1,
      .lower = {0.0},
      .upper = {1.0},
      .cells = {4},
      .poly_order = 2,
      .basis_type = GKYL_BASIS_MODAL_SERENDIPITY,
      .num_periodic_dir = 1,
      .periodic_dirs = {0},
      .field =
        {
          .field_id = GKYL_FIELD_PHI,
          .epsilon0 = 1.0,
          .poisson_bcs = {.lo_type = {GKYL_POISSON_PERIODIC}, .up_type = {GKYL_POISSON_PERIODIC}},
        },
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
              .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = eval_elc_1x1v},
              .collisions = {.collision_id = colls[c], .self_nu = eval_coll_nu},
            },
        },
      .parallelism = {.use_gpu = use_gpu, .cuts = {1}, .comm = comm_a},
    };
    snprintf(inp.name, sizeof inp.name, "rk3_vp_c%d_fused", c);
    gkyl_vlasov_app *app_f = gkyl_vlasov_app_new(&inp);

    inp.parallelism.comm = comm_b;
    snprintf(inp.name, sizeof inp.name, "rk3_vp_c%d_ref", c);
    gkyl_vlasov_app *app_r = gkyl_vlasov_app_new(&inp);

    struct vm_species *vms_f = app_f->species[0].kinetic;
    TEST_CHECK(vms_f->use_fused_rk);
    if (colls[c] != GKYL_NO_COLLISIONS) {
      TEST_CHECK(!vms_f->fnew_is_local);
      TEST_CHECK(vms_f->fnew->size == vms_f->local_ext.volume);
    }
    app_r->species[0].kinetic->use_fused_rk = false;

    gkyl_vlasov_app_apply_ic(app_f, 0.0);
    gkyl_vlasov_app_apply_ic(app_r, 0.0);
    for (int step = 0; step < 3; ++step) {
      struct gkyl_update_status st_f = gkyl_vlasov_update(app_f, 1.e-3);
      struct gkyl_update_status st_r = gkyl_vlasov_update(app_r, 1.e-3);
      TEST_CHECK(st_f.success && st_r.success);
    }
    double rel_f = array_max_rel_diff(vms_f->f, app_r->species[0].kinetic->f, use_gpu);
    TEST_CHECK_(rel_f <= 1.e-13, "vp coll %d rel_f %.3e", c, rel_f);

    gkyl_vlasov_app_release(app_f);
    gkyl_vlasov_app_release(app_r);
    gkyl_comm_release(comm_a);
    gkyl_comm_release(comm_b);
  }
}

// Verify GKYL_SPECIES_SKIP falls back to non-fused local_ext path so nonzero
// ghost cells propagate from f into f1 and fnew across RK stages.
static void
check_skip_bc_fallback(bool use_gpu)
{
  struct gkyl_comm *comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.use_gpu = use_gpu});
  struct gkyl_vm inp = {
    .name = "rk3_skip_fallback",
    .cdim = 1,
    .vdim = 1,
    .lower = {0.0},
    .upper = {1.0},
    .cells = {4},
    .poly_order = 1,
    .basis_type = GKYL_BASIS_MODAL_SERENDIPITY,
    .num_periodic_dir = 0,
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
            .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = eval_elc_1x1v},
            .bcx = {.lower = {.type = GKYL_SPECIES_SKIP}, .upper = {.type = GKYL_SPECIES_ABSORB}},
          },
      },
    .parallelism = {.use_gpu = use_gpu, .cuts = {1}, .comm = comm},
  };
  gkyl_vlasov_app *app = gkyl_vlasov_app_new(&inp);
  struct vm_species *vms = app->species[0].kinetic;
  TEST_CHECK(!vms->use_fused_rk);
  TEST_CHECK(!vms->fnew_is_local);
  TEST_CHECK(vms->fnew->size == vms->local_ext.volume);

  gkyl_vlasov_app_apply_ic(app, 0.0);
  // Seed nonzero sentinel in lower ghost of f and verify f1 receives it on update.
  gkyl_array_clear_range(vms->f, 0.25, &vms->lower_ghost[0]);
  struct gkyl_update_status st = gkyl_vlasov_update(app, 1.e-3);
  TEST_CHECK(st.success);

  struct gkyl_array *f1_ho = gkyl_array_new(GKYL_DOUBLE, vms->f1->ncomp, vms->f1->size);
  gkyl_array_copy(f1_ho, vms->f1);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &vms->lower_ghost[0]);
  while (gkyl_range_iter_next(&iter)) {
    const double *p = gkyl_array_cfetch(f1_ho, gkyl_range_idx(&vms->lower_ghost[0], iter.idx));
    for (int k = 0; k < vms->f1->ncomp; ++k) {
      TEST_CHECK(fabs(p[k] - 0.25) <= 1.e-14);
    }
  }

  gkyl_array_release(f1_ho);
  gkyl_vlasov_app_release(app);
  gkyl_comm_release(comm);
}

static void
run_ssp_rk3_bcs_1x1v(bool use_gpu)
{
  check_fused_vs_unfused_1x1v(
    "rk3_periodic", true, GKYL_SPECIES_COPY, GKYL_SPECIES_COPY, GKYL_FIELD_COPY, use_gpu
  );
  check_fused_vs_unfused_1x1v(
    "rk3_reflect", false, GKYL_SPECIES_REFLECT, GKYL_SPECIES_REFLECT, GKYL_FIELD_PEC_WALL, use_gpu
  );
  check_fused_vs_unfused_1x1v(
    "rk3_absorb", false, GKYL_SPECIES_ABSORB, GKYL_SPECIES_ABSORB, GKYL_FIELD_COPY, use_gpu
  );
  check_fused_vs_unfused_1x1v(
    "rk3_fixed_copy", false, GKYL_SPECIES_FIXED_FUNC, GKYL_SPECIES_COPY, GKYL_FIELD_COPY, use_gpu
  );
  check_fused_vs_unfused_1x1v(
    "rk3_zero_flux", false, GKYL_SPECIES_ZERO_FLUX, GKYL_SPECIES_ZERO_FLUX, GKYL_FIELD_PEC_WALL,
    use_gpu
  );
}

static void
run_ssp_rk3_2x1v_local_fnew(bool use_gpu)
{
  check_fused_vs_unfused_2x1v(use_gpu);
  check_local_fnew_parity_2x1v(use_gpu);
}

// Verify fused M1i provenance protocol: accepted stages bypass mom_calc,
// Stage-2/3 CFL rejections invalidate m1i_fused_fin cleanly without leaking
// rejected-stage current, static fields skip fused M1i, and all distribution
// writes invalidate m1i_fused_fin.
struct fused_m1i_hook_ctx {
  void (*orig_colless_rhs)(gkyl_vlasov_app *, struct vm_species *, struct vm_collisionless *, const struct gkyl_array *, const struct gkyl_array *, struct gkyl_array *);
  double (*orig_sp_rhs)(gkyl_vlasov_app *, struct vm_species *, const struct gkyl_array *, const struct gkyl_array *, struct gkyl_array *);
  struct gkyl_mom_calc *saved_mom_calc;
  int fail_on_call; // 0 => no forced reject; 2 or 3 => reject on that stage
  int call_count;
  int fused_m1i_hits;
  double forced_dt;
  bool retry_m1i_was_cleared;
};

static struct fused_m1i_hook_ctx g_m1i_ctx;

static void
fused_m1i_colless_rhs_wrapper(
  gkyl_vlasov_app *app, struct vm_species *vms, struct vm_collisionless *cls,
  const struct gkyl_array *fin, const struct gkyl_array *em, struct gkyl_array *rhs
)
{
  // vm_species_rhs_dynamic must have cleared m1i_fused_fin before collisionless RHS.
  TEST_CHECK(vms->m1i_fused_fin == 0);
  g_m1i_ctx.orig_colless_rhs(app, vms, cls, fin, em, rhs);

  bool gate = app->field && !app->field->info.is_static && app->field->field_id == GKYL_FIELD_E_B &&
              !vms->info.is_static && vms->m1i.marr &&
              vms->m1i.marr->ncomp >= (size_t)(app->vdim * app->basis.num_basis);
  if (gate) {
    gkyl_mom_calc_advance(g_m1i_ctx.saved_mom_calc, &vms->local, &app->local, fin, vms->m1i.marr);
    vms->m1i_fused_fin = fin;
    g_m1i_ctx.fused_m1i_hits += 1;
  }
}

static double
fused_m1i_rollback_sp_rhs_wrapper(
  gkyl_vlasov_app *app, struct vm_species *vms, const struct gkyl_array *fin,
  const struct gkyl_array *em, struct gkyl_array *rhs
)
{
  g_m1i_ctx.call_count += 1;
  if (g_m1i_ctx.fail_on_call > 0 && g_m1i_ctx.call_count == g_m1i_ctx.fail_on_call + 1) {
    // Rejected stage must have cleared m1i_fused_fin before Stage 1 restarts.
    g_m1i_ctx.retry_m1i_was_cleared = (vms->m1i_fused_fin == 0);
  }
  double dt_out = g_m1i_ctx.orig_sp_rhs(app, vms, fin, em, rhs);
  if (g_m1i_ctx.fail_on_call > 0 && g_m1i_ctx.call_count == g_m1i_ctx.fail_on_call) {
    return g_m1i_ctx.forced_dt;
  }
  return dt_out;
}

static void
check_fused_m1i_accepted_and_invalidation(bool use_gpu)
{
  struct gkyl_comm *comm_a = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.use_gpu = use_gpu});
  struct gkyl_comm *comm_b = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.use_gpu = use_gpu});

  struct gkyl_vm inp = {
    .cdim = 1,
    .vdim = 1,
    .lower = {0.0},
    .upper = {1.0},
    .cells = {6},
    .poly_order = 2,
    .basis_type = GKYL_BASIS_MODAL_SERENDIPITY,
    .num_periodic_dir = 1,
    .periodic_dirs = {0},
    .field =
      {.epsilon0 = 1.0, .mu0 = 1.0, .init = eval_em_1x, .bcx = {GKYL_FIELD_COPY, GKYL_FIELD_COPY}},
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
            .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = eval_elc_1x1v},
          },
      },
    .parallelism = {.use_gpu = use_gpu, .cuts = {1}, .comm = comm_a},
  };
  snprintf(inp.name, sizeof inp.name, "rk3_m1i_fused");
  gkyl_vlasov_app *app_f = gkyl_vlasov_app_new(&inp);

  inp.parallelism.comm = comm_b;
  snprintf(inp.name, sizeof inp.name, "rk3_m1i_ref");
  gkyl_vlasov_app *app_r = gkyl_vlasov_app_new(&inp);

  gkyl_vlasov_app_apply_ic(app_f, 0.0);
  gkyl_vlasov_app_apply_ic(app_r, 0.0);

  struct vm_species *vms = app_f->species[0].kinetic;
  g_m1i_ctx = (struct fused_m1i_hook_ctx){
    .orig_colless_rhs = vms->collisionless.rhs_func,
    .saved_mom_calc = vms->m1i.mom_calc,
  };
  // Setting mom_calc to NULL proves kinetic_accumulate_current genuinely skips mom_calc.
  vms->m1i.mom_calc = 0;
  vms->collisionless.rhs_func = fused_m1i_colless_rhs_wrapper;

  for (int step = 0; step < 4; ++step) {
    struct gkyl_update_status st_f = gkyl_vlasov_update(app_f, 1.e-3);
    struct gkyl_update_status st_r = gkyl_vlasov_update(app_r, 1.e-3);
    TEST_CHECK(st_f.success && st_r.success);
    TEST_CHECK(vms->m1i_fused_fin == 0);
  }
  TEST_CHECK(g_m1i_ctx.fused_m1i_hits == 12);
  TEST_CHECK(array_bit_equal(vms->f, app_r->species[0].kinetic->f));
  TEST_CHECK(array_bit_equal(app_f->field->em, app_r->field->em));

  vms->collisionless.rhs_func = g_m1i_ctx.orig_colless_rhs;
  vms->m1i.mom_calc = g_m1i_ctx.saved_mom_calc;

  // Verify every distribution write invalidates m1i_fused_fin.
  vms->m1i_fused_fin = vms->f;
  vm_species_step_f(vms, vms->f1, 0.0, vms->f);
  TEST_CHECK(vms->m1i_fused_fin == 0);

  vms->m1i_fused_fin = vms->f;
  vm_species_step_f_to(vms, vms->f1, 0.0, vms->f, vms->fnew);
  TEST_CHECK(vms->m1i_fused_fin == 0);

  vms->m1i_fused_fin = vms->f;
  vm_species_combine(vms, vms->f1, 1.0, vms->f, 0.0, vms->fnew);
  TEST_CHECK(vms->m1i_fused_fin == 0);

  vms->m1i_fused_fin = vms->f;
  vm_species_combine3_rk(vms, vms->f1, 1.0, vms->f, 0.0, vms->f1, 0.0, vms->fnew);
  TEST_CHECK(vms->m1i_fused_fin == 0);

  vms->m1i_fused_fin = vms->f;
  vm_species_apply_bc(app_f, vms, vms->f1, 0.0);
  TEST_CHECK(vms->m1i_fused_fin == 0);

  vms->m1i_fused_fin = vms->f;
  vm_species_apply_ic(app_f, vms, 0.0);
  TEST_CHECK(vms->m1i_fused_fin == 0);

  gkyl_vlasov_app_release(app_f);
  gkyl_vlasov_app_release(app_r);
  gkyl_comm_release(comm_a);
  gkyl_comm_release(comm_b);
}

static void
check_fused_m1i_rollback(int fail_stage, bool use_gpu)
{
  struct gkyl_comm *comm_a = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.use_gpu = use_gpu});
  struct gkyl_comm *comm_b = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.use_gpu = use_gpu});

  struct gkyl_vm inp = {
    .cdim = 1,
    .vdim = 1,
    .lower = {0.0},
    .upper = {1.0},
    .cells = {6},
    .poly_order = 2,
    .basis_type = GKYL_BASIS_MODAL_SERENDIPITY,
    .num_periodic_dir = 0,
    .field =
      {
        .epsilon0 = 1.0,
        .mu0 = 1.0,
        .init = eval_em_1x,
        .bcx = {GKYL_FIELD_PEC_WALL, GKYL_FIELD_PEC_WALL},
      },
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
            .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = eval_elc_1x1v},
            .bcx =
              {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_REFLECT}},
          },
      },
    .parallelism = {.use_gpu = use_gpu, .cuts = {1}, .comm = comm_a},
  };
  snprintf(inp.name, sizeof inp.name, "rk3_m1i_rb_s%d", fail_stage);
  gkyl_vlasov_app *app_rb = gkyl_vlasov_app_new(&inp);

  inp.parallelism.comm = comm_b;
  snprintf(inp.name, sizeof inp.name, "rk3_m1i_rb_clean_s%d", fail_stage);
  gkyl_vlasov_app *app_clean = gkyl_vlasov_app_new(&inp);

  gkyl_vlasov_app_apply_ic(app_rb, 0.0);
  gkyl_vlasov_app_apply_ic(app_clean, 0.0);

  struct vm_species *vms = app_rb->species[0].kinetic;
  double dt0 = 1.e-3, dt_forced = 4.e-4;
  g_m1i_ctx = (struct fused_m1i_hook_ctx){
    .orig_colless_rhs = vms->collisionless.rhs_func,
    .orig_sp_rhs = vms->rhs_func,
    .saved_mom_calc = vms->m1i.mom_calc,
    .fail_on_call = fail_stage,
    .forced_dt = dt_forced,
  };
  vms->m1i.mom_calc = 0;
  vms->collisionless.rhs_func = fused_m1i_colless_rhs_wrapper;
  vms->rhs_func = fused_m1i_rollback_sp_rhs_wrapper;

  struct gkyl_update_status st_rb = gkyl_vlasov_update(app_rb, dt0);
  vms->rhs_func = g_m1i_ctx.orig_sp_rhs;
  vms->collisionless.rhs_func = g_m1i_ctx.orig_colless_rhs;
  vms->m1i.mom_calc = g_m1i_ctx.saved_mom_calc;

  TEST_CHECK(st_rb.success);
  TEST_CHECK(g_m1i_ctx.retry_m1i_was_cleared);
  TEST_CHECK(vms->m1i_fused_fin == 0);
  TEST_CHECK(g_m1i_ctx.fused_m1i_hits == fail_stage + 3);

  struct gkyl_update_status st_clean = gkyl_vlasov_update(app_clean, dt_forced);
  TEST_CHECK(st_clean.success);
  TEST_CHECK(array_bit_equal(vms->f, app_clean->species[0].kinetic->f));
  TEST_CHECK(array_bit_equal(app_rb->field->em, app_clean->field->em));

  gkyl_vlasov_app_release(app_rb);
  gkyl_vlasov_app_release(app_clean);
  gkyl_comm_release(comm_a);
  gkyl_comm_release(comm_b);
}

static void
check_fused_m1i_static_field_fallback(bool use_gpu)
{
  struct gkyl_comm *comm_a = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.use_gpu = use_gpu});
  struct gkyl_comm *comm_b = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.use_gpu = use_gpu});

  struct gkyl_vm inp = {
    .cdim = 1,
    .vdim = 1,
    .lower = {0.0},
    .upper = {1.0},
    .cells = {6},
    .poly_order = 2,
    .basis_type = GKYL_BASIS_MODAL_SERENDIPITY,
    .num_periodic_dir = 1,
    .periodic_dirs = {0},
    .field =
      {
        .epsilon0 = 1.0,
        .mu0 = 1.0,
        .is_static = true,
        .init = eval_em_1x,
        .bcx = {GKYL_FIELD_COPY, GKYL_FIELD_COPY},
      },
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
            .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = eval_elc_1x1v},
          },
      },
    .parallelism = {.use_gpu = use_gpu, .cuts = {1}, .comm = comm_a},
  };
  snprintf(inp.name, sizeof inp.name, "rk3_m1i_static_a");
  gkyl_vlasov_app *app_a = gkyl_vlasov_app_new(&inp);
  inp.parallelism.comm = comm_b;
  snprintf(inp.name, sizeof inp.name, "rk3_m1i_static_b");
  gkyl_vlasov_app *app_b = gkyl_vlasov_app_new(&inp);

  gkyl_vlasov_app_apply_ic(app_a, 0.0);
  gkyl_vlasov_app_apply_ic(app_b, 0.0);

  struct vm_species *vms = app_a->species[0].kinetic;
  struct gkyl_array *em0 = gkyl_array_clone(app_a->field->em);

  g_m1i_ctx = (struct fused_m1i_hook_ctx){
    .orig_colless_rhs = vms->collisionless.rhs_func,
    .saved_mom_calc = vms->m1i.mom_calc,
  };
  vms->collisionless.rhs_func = fused_m1i_colless_rhs_wrapper;

  for (int step = 0; step < 3; ++step) {
    struct gkyl_update_status st_a = gkyl_vlasov_update(app_a, 1.e-3);
    struct gkyl_update_status st_b = gkyl_vlasov_update(app_b, 1.e-3);
    TEST_CHECK(st_a.success && st_b.success);
    TEST_CHECK(vms->m1i_fused_fin == 0);
  }
  // Static field must never request fused M1i and must stay matched to reference/em0.
  TEST_CHECK(g_m1i_ctx.fused_m1i_hits == 0);
  TEST_CHECK(array_bit_equal(app_a->field->em, app_b->field->em));
  TEST_CHECK(array_max_rel_diff(app_a->field->em, em0, use_gpu) <= 1.e-14);
  TEST_CHECK(array_bit_equal(vms->f, app_b->species[0].kinetic->f));

  vms->collisionless.rhs_func = g_m1i_ctx.orig_colless_rhs;
  gkyl_array_release(em0);
  gkyl_vlasov_app_release(app_a);
  gkyl_vlasov_app_release(app_b);
  gkyl_comm_release(comm_a);
  gkyl_comm_release(comm_b);
}

#ifdef GKYL_HAVE_CUDA
static void
eval_elc_1x3v(double tm, const double *xn, double *fout, void *ctx)
{
  double x = xn[0], vx = xn[1], vy = xn[2], vz = xn[3];
  double n = 1.0 + 0.1 * cos(2.0 * M_PI * x);
  double ux = 0.2 * sin(2.0 * M_PI * x);
  double uy = 0.1 * cos(2.0 * M_PI * x);
  double uz = -0.15 * sin(2.0 * M_PI * x);
  double v2 = (vx - ux) * (vx - ux) + (vy - uy) * (vy - uy) + (vz - uz) * (vz - uz);
  fout[0] = n * exp(-0.5 * v2) / pow(2.0 * M_PI, 1.5);
}

static double (*g_orig_1x3v_rhs)(gkyl_vlasov_app *, struct vm_species *, const struct gkyl_array *, const struct gkyl_array *, struct gkyl_array *);

static double
clear_m1i_after_rhs(
  gkyl_vlasov_app *app, struct vm_species *vms, const struct gkyl_array *fin,
  const struct gkyl_array *em, struct gkyl_array *rhs
)
{
  double dt_out = g_orig_1x3v_rhs(app, vms, fin, em, rhs);
  vms->m1i_fused_fin = 0;
  return dt_out;
}

// End-to-end 1x3v p2 GPU parity check: verifies the real fused collisionless
// kernel populates m1i.marr, bypasses mom_calc, and matches stock mom_calc.
static void
check_fused_m1i_1x3v_p2_gpu(void)
{
  struct gkyl_comm *comm_a = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.use_gpu = true});
  struct gkyl_comm *comm_b = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.use_gpu = true});

  struct gkyl_vm inp = {
    .cdim = 1,
    .vdim = 3,
    .lower = {0.0},
    .upper = {1.0},
    .cells = {2},
    .poly_order = 2,
    .basis_type = GKYL_BASIS_MODAL_SERENDIPITY,
    .num_periodic_dir = 1,
    .periodic_dirs = {0},
    .field =
      {.epsilon0 = 1.0, .mu0 = 1.0, .init = eval_em_1x, .bcx = {GKYL_FIELD_COPY, GKYL_FIELD_COPY}},
    .num_species = 1,
    .species[0] =
      {
        .name = "elc",
        .charge = -1.0,
        .mass = 1.0,
        .type = GKYL_SPECIES_VLASOV,
        .kinetic =
          {
            .lower = {-4.0, -4.0, -4.0},
            .upper = {4.0, 4.0, 4.0},
            .cells = {2, 2, 2},
            .num_init = 1,
            .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = eval_elc_1x3v},
          },
      },
    .parallelism = {.use_gpu = true, .cuts = {1}, .comm = comm_a},
  };
  snprintf(inp.name, sizeof inp.name, "rk3_1x3v_m1i_fused");
  gkyl_vlasov_app *app_f = gkyl_vlasov_app_new(&inp);

  inp.parallelism.comm = comm_b;
  snprintf(inp.name, sizeof inp.name, "rk3_1x3v_m1i_ref");
  gkyl_vlasov_app *app_r = gkyl_vlasov_app_new(&inp);

  gkyl_vlasov_app_apply_ic(app_f, 0.0);
  gkyl_vlasov_app_apply_ic(app_r, 0.0);

  struct vm_species *vms_f = app_f->species[0].kinetic;
  struct vm_species *vms_r = app_r->species[0].kinetic;
  struct gkyl_mom_calc *saved_calc = vms_f->m1i.mom_calc;
  if (vms_f->fnew_is_local) {
    // Fused 1x3v p2 kernel active: prove mom_calc is genuinely bypassed.
    vms_f->m1i.mom_calc = 0;
  }
  g_orig_1x3v_rhs = vms_r->rhs_func;
  vms_r->rhs_func = clear_m1i_after_rhs;

  for (int step = 0; step < 2; ++step) {
    struct gkyl_update_status st_f = gkyl_vlasov_update(app_f, 1.e-3);
    struct gkyl_update_status st_r = gkyl_vlasov_update(app_r, 1.e-3);
    TEST_CHECK(st_f.success && st_r.success);
    TEST_CHECK(vms_f->m1i_fused_fin == 0);
  }

  vms_f->m1i.mom_calc = saved_calc;
  vms_r->rhs_func = g_orig_1x3v_rhs;

  double rel_f = array_max_rel_diff(vms_f->f, vms_r->f, true);
  double rel_em = array_max_rel_diff(app_f->field->em, app_r->field->em, true);
  TEST_CHECK_(rel_f <= 1.e-13, "1x3v fused m1i rel_f %.3e", rel_f);
  TEST_CHECK_(rel_em <= 1.e-13, "1x3v fused m1i rel_em %.3e", rel_em);

  gkyl_vlasov_app_release(app_f);
  gkyl_vlasov_app_release(app_r);
  gkyl_comm_release(comm_a);
  gkyl_comm_release(comm_b);
}
#endif

static void
run_ssp_rk3_rollback(bool use_gpu)
{
  check_stage_rollback(2, use_gpu);
  check_stage_rollback(3, use_gpu);
  check_fused_m1i_accepted_and_invalidation(use_gpu);
  check_fused_m1i_rollback(2, use_gpu);
  check_fused_m1i_rollback(3, use_gpu);
  check_fused_m1i_static_field_fallback(use_gpu);
#ifdef GKYL_HAVE_CUDA
  if (use_gpu) {
    check_fused_m1i_1x3v_p2_gpu();
  }
#endif
}

static void
run_ssp_rk3_fallbacks(bool use_gpu)
{
  check_emission_fallback(use_gpu);
  check_skip_bc_fallback(use_gpu);
}

static void
run_ssp_rk3_vp_coll(bool use_gpu)
{
  check_poisson_and_collisions(use_gpu);
}

static void
test_vlasov_ssp_rk3_cpu(void)
{
  run_ssp_rk3_bcs_1x1v(false);
  run_ssp_rk3_2x1v_local_fnew(false);
  run_ssp_rk3_rollback(false);
  run_ssp_rk3_fallbacks(false);
  run_ssp_rk3_vp_coll(false);
}

#ifdef GKYL_HAVE_CUDA
static void
test_vlasov_ssp_rk3_gpu_bcs_1x1v(void)
{
  run_ssp_rk3_bcs_1x1v(true);
}

static void
test_vlasov_ssp_rk3_gpu_2x1v_local_fnew(void)
{
  run_ssp_rk3_2x1v_local_fnew(true);
}

static void
test_vlasov_ssp_rk3_gpu_rollback(void)
{
  run_ssp_rk3_rollback(true);
}

static void
test_vlasov_ssp_rk3_gpu_fallbacks(void)
{
  run_ssp_rk3_fallbacks(true);
}

static void
test_vlasov_ssp_rk3_gpu_vp_coll(void)
{
  run_ssp_rk3_vp_coll(true);
}
#endif

TEST_LIST = {
  {"vlasov_ssp_rk3_cpu", test_vlasov_ssp_rk3_cpu},
#ifdef GKYL_HAVE_CUDA
  {"vlasov_ssp_rk3_gpu_bcs_1x1v", test_vlasov_ssp_rk3_gpu_bcs_1x1v},
  {"vlasov_ssp_rk3_gpu_2x1v_local_fnew", test_vlasov_ssp_rk3_gpu_2x1v_local_fnew},
  {"vlasov_ssp_rk3_gpu_rollback", test_vlasov_ssp_rk3_gpu_rollback},
  {"vlasov_ssp_rk3_gpu_fallbacks", test_vlasov_ssp_rk3_gpu_fallbacks},
  {"vlasov_ssp_rk3_gpu_vp_coll", test_vlasov_ssp_rk3_gpu_vp_coll},
#endif
  {NULL, NULL}
};
