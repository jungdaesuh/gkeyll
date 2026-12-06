// Per-species buffer allocation ownership and non-regression for BCs, L2
// diagnostics, and collisionless capability queries.
#include <acutest.h>
#include <gkyl_array_rio_priv.h>
#include <gkyl_elem_type_priv.h>
#include <gkyl_null_comm.h>
#include <gkyl_vlasov_priv.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static void
eval_maxwellian_1x1v(double tm, const double *xn, double *fout, void *ctx)
{
  double x = xn[0], v = xn[1];
  double n = 1.0 + 0.1 * sin(2.0 * M_PI * x);
  fout[0] = n * exp(-0.5 * v * v) / sqrt(2.0 * M_PI);
}

static void
eval_maxwellian_2x1v(double tm, const double *xn, double *fout, void *ctx)
{
  double x = xn[0], y = xn[1], v = xn[2];
  double n = 1.0 + 0.1 * cos(2.0 * M_PI * x) * cos(2.0 * M_PI * y);
  fout[0] = n * exp(-0.5 * v * v) / sqrt(2.0 * M_PI);
}

static void
eval_em_1x(double tm, const double *xn, double *fout, void *ctx)
{
  double x = xn[0];
  fout[0] = 0.05 * cos(2.0 * M_PI * x);
  for (int i = 1; i < 8; ++i) {
    fout[i] = 0.0;
  }
}

static double
get_last_dynvec_val(gkyl_dynvec dv, int comp)
{
  size_t n = gkyl_dynvec_size(dv);
  TEST_CHECK(n > 0);
  double vals[8] = {0.0};
  gkyl_dynvec_get(dv, n - 1, vals);
  return vals[comp];
}

// Check conditional allocation of bc_buffer, bc_buffer_{lo,up}_fixed, and
// non-regression of periodic, reflect, absorb, copy, zero-flux, and fixed-func
// BCs in 1x1v.
static void
check_bc_case_1x1v(
  const char *name, bool periodic, enum gkyl_species_bc_type lo_bc, enum gkyl_species_bc_type up_bc,
  bool expect_bc_buf, bool expect_lo_fix, bool expect_up_fix, bool use_gpu
)
{
  struct gkyl_comm *comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.use_gpu = use_gpu});
  struct gkyl_vm inp = {
    .cdim = 1,
    .vdim = 1,
    .lower = {0.0},
    .upper = {1.0},
    .cells = {4},
    .poly_order = 2,
    .basis_type = GKYL_BASIS_MODAL_SERENDIPITY,
    .num_periodic_dir = periodic ? 1 : 0,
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
            .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = eval_maxwellian_1x1v},
            .bcx = {.lower = {.type = lo_bc}, .upper = {.type = up_bc}},
          },
      },
    .parallelism = {.use_gpu = use_gpu, .cuts = {1}, .comm = comm},
  };
  snprintf(inp.name, sizeof inp.name, "%s", name);

  gkyl_vlasov_app *app = gkyl_vlasov_app_new(&inp);
  struct vm_species *vms = app->species[0].kinetic;

  TEST_CHECK_((vms->bc_buffer != 0) == expect_bc_buf, "%s: bc_buffer ownership mismatch", name);
  TEST_CHECK_(
    (vms->bc_buffer_lo_fixed != 0) == expect_lo_fix, "%s: bc_buffer_lo_fixed ownership mismatch",
    name
  );
  TEST_CHECK_(
    (vms->bc_buffer_up_fixed != 0) == expect_up_fix, "%s: bc_buffer_up_fixed ownership mismatch",
    name
  );
  TEST_CHECK_(vms->L2_f == 0, "%s: L2_f must not be allocated at init", name);

  if (expect_bc_buf) {
    TEST_CHECK(vms->bc_buffer->size == vms->lower_skin[0].volume);
  }
  if (expect_lo_fix) {
    TEST_CHECK(vms->bc_buffer_lo_fixed->size == vms->lower_skin[0].volume);
  }
  if (expect_up_fix) {
    TEST_CHECK(vms->bc_buffer_up_fixed->size == vms->upper_skin[0].volume);
  }

  gkyl_vlasov_app_apply_ic(app, 0.0);

  // Snapshot initial ghost cells for fixed-function BC verification.
  struct gkyl_array *f_ic_ho = gkyl_array_new(GKYL_DOUBLE, vms->f->ncomp, vms->f->size);
  gkyl_array_copy(f_ic_ho, vms->f);

  gkyl_vlasov_app_calc_integrated_mom(app, 0.0);
  double m0_init = get_last_dynvec_val(vms->integ_diag, 0);

  for (int step = 0; step < 3; ++step) {
    struct gkyl_update_status st = gkyl_vlasov_update(app, 1.e-3);
    TEST_CHECK_(st.success, "%s: step %d failed", name, step);
  }

  gkyl_vlasov_app_calc_integrated_mom(app, 3.e-3);
  double m0_end = get_last_dynvec_val(vms->integ_diag, 0);

  // Periodic, reflecting, and zero-flux BCs conserve total particle number.
  if (periodic || (lo_bc == GKYL_SPECIES_REFLECT && up_bc == GKYL_SPECIES_REFLECT) ||
      (lo_bc == GKYL_SPECIES_ZERO_FLUX && up_bc == GKYL_SPECIES_ZERO_FLUX)) {
    TEST_CHECK_(
      fabs(m0_end - m0_init) <= 1.e-11 * fabs(m0_init), "%s: mass conservation drift %.3e", name,
      fabs(m0_end - m0_init)
    );
  }
  // Absorbing BCs lose particles out of the domain.
  if (!periodic && lo_bc == GKYL_SPECIES_ABSORB && up_bc == GKYL_SPECIES_ABSORB) {
    TEST_CHECK_(m0_end < m0_init, "%s: absorbing BC should lose particles", name);
  }

  // Fixed-function BC ghost cells must remain fixed to their IC values.
  if (!periodic && (lo_bc == GKYL_SPECIES_FIXED_FUNC || up_bc == GKYL_SPECIES_FIXED_FUNC)) {
    struct gkyl_array *f_end_ho = gkyl_array_new(GKYL_DOUBLE, vms->f->ncomp, vms->f->size);
    gkyl_array_copy(f_end_ho, vms->f);
    if (lo_bc == GKYL_SPECIES_FIXED_FUNC) {
      struct gkyl_range_iter iter;
      gkyl_range_iter_init(&iter, &vms->lower_ghost[0]);
      while (gkyl_range_iter_next(&iter)) {
        long idx = gkyl_range_idx(&vms->lower_ghost[0], iter.idx);
        const double *a = gkyl_array_cfetch(f_ic_ho, idx);
        const double *b = gkyl_array_cfetch(f_end_ho, idx);
        for (int k = 0; k < vms->f->ncomp; ++k) {
          TEST_CHECK(fabs(a[k] - b[k]) <= 1.e-14);
        }
      }
    }
    if (up_bc == GKYL_SPECIES_FIXED_FUNC) {
      struct gkyl_range_iter iter;
      gkyl_range_iter_init(&iter, &vms->upper_ghost[0]);
      while (gkyl_range_iter_next(&iter)) {
        long idx = gkyl_range_idx(&vms->upper_ghost[0], iter.idx);
        const double *a = gkyl_array_cfetch(f_ic_ho, idx);
        const double *b = gkyl_array_cfetch(f_end_ho, idx);
        for (int k = 0; k < vms->f->ncomp; ++k) {
          TEST_CHECK(fabs(a[k] - b[k]) <= 1.e-14);
        }
      }
    }
    gkyl_array_release(f_end_ho);
  }

  gkyl_array_release(f_ic_ho);
  gkyl_vlasov_app_release(app);
  gkyl_comm_release(comm);
}

// Check 2x1v mixed-BC sizing: bc_buffer and fixed-func buffers must size only to
// the non-periodic directions that actually use them.
static void
check_bc_mixed_2x1v(bool use_gpu)
{
  struct gkyl_comm *comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.use_gpu = use_gpu});
  // Non-square grid (nx=2, ny=6) so x-skin volume (6*nv) != y-skin volume (2*nv).
  struct gkyl_vm inp = {
    .name = "alloc_2x1v_mixed",
    .cdim = 2,
    .vdim = 1,
    .lower = {0.0, 0.0},
    .upper = {1.0, 1.0},
    .cells = {2, 6},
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
            .cells = {4},
            .num_init = 1,
            .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = eval_maxwellian_2x1v},
            .bcx =
              {
                .lower = {.type = GKYL_SPECIES_FIXED_FUNC},
                .upper = {.type = GKYL_SPECIES_ZERO_FLUX},
              },
            .bcy = {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_ABSORB}},
          },
      },
    .parallelism = {.use_gpu = use_gpu, .cuts = {1, 1}, .comm = comm},
  };

  gkyl_vlasov_app *app = gkyl_vlasov_app_new(&inp);
  struct vm_species *vms = app->species[0].kinetic;

  // Only y uses bc_buffer -> sized to y-skin volume, strictly smaller than x-skin volume.
  TEST_CHECK(vms->bc_buffer != 0);
  TEST_CHECK(vms->bc_buffer->size == vms->lower_skin[1].volume);
  TEST_CHECK(vms->lower_skin[1].volume < vms->lower_skin[0].volume);
  // Only lower x uses FIXED_FUNC -> lo_fixed sized to x-skin, up_fixed is NULL.
  TEST_CHECK(vms->bc_buffer_lo_fixed != 0);
  TEST_CHECK(vms->bc_buffer_lo_fixed->size == vms->lower_skin[0].volume);
  TEST_CHECK(vms->bc_buffer_up_fixed == 0);

  gkyl_vlasov_app_apply_ic(app, 0.0);
  struct gkyl_update_status st = gkyl_vlasov_update(app, 1.e-3);
  TEST_CHECK(st.success);

  gkyl_vlasov_app_release(app);
  gkyl_comm_release(comm);
}

// Check that GKYL_SPECIES_EMISSION still allocates bc_buffer (used by elastic
// emission) and does not allocate fixed-func buffers.
static void
check_bc_emission(bool use_gpu)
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
    .name = "alloc_emission",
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
            .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = eval_maxwellian_1x1v},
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

  TEST_CHECK(vms->bc_buffer != 0);
  TEST_CHECK(vms->bc_buffer_lo_fixed == 0);
  TEST_CHECK(vms->bc_buffer_up_fixed == 0);
  TEST_CHECK(vms->calc_bflux);
  TEST_CHECK(vms->collisionless.eqn != 0);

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

// Check L2_f elimination: reuse cflrate when write_omega_cfl == false, lazily
// allocate L2_f when write_omega_cfl == true so cflrate is preserved bit-for-bit.
static void
check_L2_diagnostics(bool use_gpu)
{
  double L2_vals[2][2] = {{0.0}};

  for (int mode = 0; mode < 2; ++mode) {
    bool write_cfl = (mode == 1);
    struct gkyl_comm *comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.use_gpu = use_gpu});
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
      .field = {.epsilon0 = 1.0, .mu0 = 1.0, .init = eval_em_1x},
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
              .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = eval_maxwellian_1x1v},
              .write_omega_cfl = write_cfl,
            },
        },
      .parallelism = {.use_gpu = use_gpu, .cuts = {1}, .comm = comm},
    };
    snprintf(inp.name, sizeof inp.name, "alloc_l2_%d", mode);

    gkyl_vlasov_app *app = gkyl_vlasov_app_new(&inp);
    struct vm_species *vms = app->species[0].kinetic;

    // Never allocated at construction.
    TEST_CHECK(vms->L2_f == 0);

    gkyl_vlasov_app_apply_ic(app, 0.0);
    struct gkyl_update_status st = gkyl_vlasov_update(app, 1.e-3);
    TEST_CHECK(st.success);

    // Snapshot cflrate before calling L2 diagnostic.
    struct gkyl_array *cfl_before =
      gkyl_array_new(GKYL_DOUBLE, vms->cflrate->ncomp, vms->cflrate->size);
    gkyl_array_copy(cfl_before, vms->cflrate);

    gkyl_vlasov_app_calc_integrated_L2_f(app, st.dt_actual);
    L2_vals[mode][0] = get_last_dynvec_val(vms->integ_L2_f, 0);
    TEST_CHECK(L2_vals[mode][0] > 0.0);

    if (write_cfl) {
      // Lazy allocation preserves cflrate bit-for-bit.
      TEST_CHECK(vms->L2_f != 0);
      struct gkyl_array *cfl_after =
        gkyl_array_new(GKYL_DOUBLE, vms->cflrate->ncomp, vms->cflrate->size);
      gkyl_array_copy(cfl_after, vms->cflrate);
      TEST_CHECK(memcmp(cfl_before->data, cfl_after->data, sizeof(double) * cfl_before->size) == 0);
      gkyl_array_release(cfl_after);
    } else {
      // Reuses cflrate with zero L2_f allocation.
      TEST_CHECK(vms->L2_f == 0);
    }

    // Second step and second L2 calculation must succeed cleanly.
    struct gkyl_update_status st2 = gkyl_vlasov_update(app, 1.e-3);
    TEST_CHECK(st2.success);
    gkyl_vlasov_app_calc_integrated_L2_f(app, st.dt_actual + st2.dt_actual);
    L2_vals[mode][1] = get_last_dynvec_val(vms->integ_L2_f, 0);
    TEST_CHECK(L2_vals[mode][1] > 0.0);

    gkyl_array_release(cfl_before);
    gkyl_vlasov_app_release(app);
    gkyl_comm_release(comm);
  }

  // Both paths must produce identical L2 values.
  TEST_CHECK(fabs(L2_vals[0][0] - L2_vals[1][0]) <= 1.e-14 * fabs(L2_vals[0][0]));
  TEST_CHECK(fabs(L2_vals[0][1] - L2_vals[1][1]) <= 1.e-14 * fabs(L2_vals[0][1]));
}

// Check collisionless capability query and vel_flux_surf allocation across
// active, no_collisionless_terms, static (no bflux), and static (bflux provider).
static void
check_collisionless_alloc(bool use_gpu)
{
  // Case 1: standard active dynamic species -> stock EXT vel_flux_surf.
  {
    struct gkyl_comm *comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.use_gpu = use_gpu});
    struct gkyl_vm inp = {
      .name = "alloc_colless_active",
      .cdim = 1,
      .vdim = 1,
      .lower = {0.0},
      .upper = {1.0},
      .cells = {4},
      .poly_order = 2,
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
              .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = eval_maxwellian_1x1v},
            },
        },
      .parallelism = {.use_gpu = use_gpu, .cuts = {1}, .comm = comm},
    };
    gkyl_vlasov_app *app = gkyl_vlasov_app_new(&inp);
    struct vm_species *vms = app->species[0].kinetic;
    struct vm_colless_caps caps = vm_species_collisionless_caps(&vms->collisionless);
    TEST_CHECK(caps.vel_flux_mode == VM_COLLESS_VEL_FLUX_EXT);
    TEST_CHECK(vms->collisionless.vel_flux_surf != 0);
    TEST_CHECK(vms->collisionless.vel_flux_surf->size == vms->local_ext.volume);
    TEST_CHECK(vms->collisionless.eqn != 0);
    TEST_CHECK(vms->collisionless.slvr != 0);
    gkyl_vlasov_app_release(app);
    gkyl_comm_release(comm);
  }

  // Case 2: no_collisionless_terms (no bflux) -> vel_flux_surf, eqn, slvr all NULL.
  {
    struct gkyl_comm *comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.use_gpu = use_gpu});
    struct gkyl_vm inp = {
      .name = "alloc_colless_disabled",
      .cdim = 1,
      .vdim = 1,
      .lower = {0.0},
      .upper = {1.0},
      .cells = {4},
      .poly_order = 2,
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
              .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = eval_maxwellian_1x1v},
              .no_collisionless_terms = true,
            },
        },
      .parallelism = {.use_gpu = use_gpu, .cuts = {1}, .comm = comm},
    };
    gkyl_vlasov_app *app = gkyl_vlasov_app_new(&inp);
    struct vm_species *vms = app->species[0].kinetic;
    struct vm_colless_caps caps = vm_species_collisionless_caps(&vms->collisionless);
    TEST_CHECK(caps.vel_flux_mode == VM_COLLESS_VEL_FLUX_NONE);
    TEST_CHECK(caps.supports_local_rhs);
    TEST_CHECK(vms->use_fused_rk);
    TEST_CHECK(vms->fnew_is_local);
    TEST_CHECK(vms->fnew->size == vms->local.volume);
    TEST_CHECK(vms->fnew->size < vms->local_ext.volume);
    TEST_CHECK(vms->collisionless.vel_flux_surf == 0);
    TEST_CHECK(vms->collisionless.calc_vel_flux == 0);
    TEST_CHECK(vms->collisionless.eqn == 0);
    TEST_CHECK(vms->collisionless.slvr == 0);

    gkyl_vlasov_app_apply_ic(app, 0.0);
    struct gkyl_array *f_before = gkyl_array_new(GKYL_DOUBLE, vms->f->ncomp, vms->f->size);
    gkyl_array_copy(f_before, vms->f);
    struct gkyl_update_status st = gkyl_vlasov_update(app, 1.e-3);
    TEST_CHECK(st.success);
    struct gkyl_array *f_after = gkyl_array_new(GKYL_DOUBLE, vms->f->ncomp, vms->f->size);
    gkyl_array_copy(f_after, vms->f);
    const double *fa = f_before->data, *fb = f_after->data;
    for (size_t i = 0; i < f_before->size * f_before->ncomp; ++i) {
      TEST_CHECK(fabs(fa[i] - fb[i]) <= 1.e-15 * fmax(1.0, fabs(fa[i])));
    }

    gkyl_array_release(f_before);
    gkyl_array_release(f_after);
    gkyl_vlasov_app_release(app);
    gkyl_comm_release(comm);
  }

  // Case 3: static species without bflux -> vel_flux_surf, eqn, slvr all NULL.
  {
    struct gkyl_comm *comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.use_gpu = use_gpu});
    struct gkyl_vm inp = {
      .name = "alloc_colless_static",
      .cdim = 1,
      .vdim = 1,
      .lower = {0.0},
      .upper = {1.0},
      .cells = {4},
      .poly_order = 2,
      .basis_type = GKYL_BASIS_MODAL_SERENDIPITY,
      .num_periodic_dir = 1,
      .periodic_dirs = {0},
      .skip_field = true,
      .num_species = 1,
      .species[0] =
        {
          .name = "ion",
          .charge = 1.0,
          .mass = 1836.0,
          .type = GKYL_SPECIES_VLASOV,
          .kinetic =
            {
              .lower = {-4.0},
              .upper = {4.0},
              .cells = {8},
              .num_init = 1,
              .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = eval_maxwellian_1x1v},
              .is_static = true,
            },
        },
      .parallelism = {.use_gpu = use_gpu, .cuts = {1}, .comm = comm},
    };
    gkyl_vlasov_app *app = gkyl_vlasov_app_new(&inp);
    struct vm_species *vms = app->species[0].kinetic;
    struct vm_colless_caps caps = vm_species_collisionless_caps(&vms->collisionless);
    TEST_CHECK(caps.vel_flux_mode == VM_COLLESS_VEL_FLUX_NONE);
    TEST_CHECK(vms->collisionless.vel_flux_surf == 0);
    TEST_CHECK(vms->collisionless.eqn == 0);
    TEST_CHECK(vms->collisionless.slvr == 0);

    gkyl_vlasov_app_apply_ic(app, 0.0);
    struct gkyl_update_status st = gkyl_vlasov_update(app, 1.e-3);
    TEST_CHECK(st.success);

    gkyl_vlasov_app_release(app);
    gkyl_comm_release(comm);
  }

  // Case 4: static species that provides bflux to a BFLUX_SOURCE must retain eqn.
  {
    struct gkyl_comm *comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.use_gpu = use_gpu});
    struct gkyl_vm inp = {
      .name = "alloc_colless_static_bflux",
      .cdim = 1,
      .vdim = 1,
      .lower = {0.0},
      .upper = {1.0},
      .cells = {4},
      .poly_order = 1,
      .basis_type = GKYL_BASIS_MODAL_SERENDIPITY,
      .num_periodic_dir = 0,
      .skip_field = true,
      .num_species = 2,
      .species[0] =
        {
          .name = "ion",
          .charge = 1.0,
          .mass = 1836.0,
          .type = GKYL_SPECIES_VLASOV,
          .kinetic =
            {
              .lower = {-4.0},
              .upper = {4.0},
              .cells = {8},
              .num_init = 1,
              .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = eval_maxwellian_1x1v},
              .bcx =
                {.lower = {.type = GKYL_SPECIES_ABSORB}, .upper = {.type = GKYL_SPECIES_ABSORB}},
              .is_static = true,
            },
        },
      .species[1] =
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
              .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = eval_maxwellian_1x1v},
              .bcx =
                {.lower = {.type = GKYL_SPECIES_ABSORB}, .upper = {.type = GKYL_SPECIES_ABSORB}},
              .source =
                {
                  .source_id = GKYL_BFLUX_SOURCE,
                  .source_length = 1.0,
                  .source_species = "ion",
                  .num_sources = 1,
                  .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = eval_maxwellian_1x1v},
                },
            },
        },
      .parallelism = {.use_gpu = use_gpu, .cuts = {1}, .comm = comm},
    };
    gkyl_vlasov_app *app = gkyl_vlasov_app_new(&inp);
    struct vm_species *ion = app->species[0].kinetic;
    TEST_CHECK(ion->calc_bflux);
    TEST_CHECK(ion->collisionless.eqn != 0);
    TEST_CHECK(ion->collisionless.vel_flux_surf != 0);

    gkyl_vlasov_app_apply_ic(app, 0.0);
    struct gkyl_update_status st = gkyl_vlasov_update(app, 1.e-3);
    TEST_CHECK(st.success);

    gkyl_vlasov_app_release(app);
    gkyl_comm_release(comm);
  }
}

static void
run_all_alloc_tests(bool use_gpu)
{
  check_bc_case_1x1v(
    "alloc_periodic", true, GKYL_SPECIES_COPY, GKYL_SPECIES_COPY, false, false, false, use_gpu
  );
  check_bc_case_1x1v(
    "alloc_zero_flux", false, GKYL_SPECIES_ZERO_FLUX, GKYL_SPECIES_ZERO_FLUX, false, false, false,
    use_gpu
  );
  check_bc_case_1x1v(
    "alloc_fixed_lo", false, GKYL_SPECIES_FIXED_FUNC, GKYL_SPECIES_ZERO_FLUX, false, true, false,
    use_gpu
  );
  check_bc_case_1x1v(
    "alloc_fixed_up", false, GKYL_SPECIES_ZERO_FLUX, GKYL_SPECIES_FIXED_FUNC, false, false, true,
    use_gpu
  );
  check_bc_case_1x1v(
    "alloc_fixed_both", false, GKYL_SPECIES_FIXED_FUNC, GKYL_SPECIES_FIXED_FUNC, false, true, true,
    use_gpu
  );
  check_bc_case_1x1v(
    "alloc_reflect", false, GKYL_SPECIES_REFLECT, GKYL_SPECIES_REFLECT, true, false, false, use_gpu
  );
  check_bc_case_1x1v(
    "alloc_absorb", false, GKYL_SPECIES_ABSORB, GKYL_SPECIES_ABSORB, true, false, false, use_gpu
  );
  check_bc_case_1x1v(
    "alloc_copy", false, GKYL_SPECIES_COPY, GKYL_SPECIES_COPY, true, false, false, use_gpu
  );

  check_bc_mixed_2x1v(use_gpu);
  check_bc_emission(use_gpu);
  check_L2_diagnostics(use_gpu);
  check_collisionless_alloc(use_gpu);
}

static void
test_vlasov_alloc_cpu(void)
{
  run_all_alloc_tests(false);
}

#ifdef GKYL_HAVE_CUDA
static void
test_vlasov_alloc_gpu(void)
{
  run_all_alloc_tests(true);
}
#endif

// Initial condition that counts its evaluations, to tell whether a restart projected
// the initial condition.
struct restart_ic_ctx {
  long num_evals;
};

static void
eval_counted_maxwellian_1x1v(double tm, const double *xn, double *fout, void *ctx)
{
  struct restart_ic_ctx *ic = ctx;
  ic->num_evals += 1;
  eval_maxwellian_1x1v(tm, xn, fout, 0);
}

static void
eval_counted_maxwellian_2x1v(double tm, const double *xn, double *fout, void *ctx)
{
  struct restart_ic_ctx *ic = ctx;
  ic->num_evals += 1;
  eval_maxwellian_2x1v(tm, xn, fout, 0);
}

static void
eval_nu_1x(double tm, const double *xn, double *fout, void *ctx)
{
  fout[0] = 1.0;
}

static struct gkyl_array *
restart_ho_copy(const struct gkyl_array *arr)
{
  struct gkyl_array *ho = gkyl_array_new(arr->type, arr->ncomp, arr->size);
  gkyl_array_copy(ho, arr);
  return ho;
}

static bool
restart_arrays_equal(
  const struct gkyl_array *a, const struct gkyl_array *b, const struct gkyl_range *rng
)
{
  struct gkyl_array *a_ho = restart_ho_copy(a), *b_ho = restart_ho_copy(b);
  bool ok = a->ncomp == b->ncomp;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, rng);
  while (ok && gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(rng, iter.idx);
    const double *da = gkyl_array_cfetch(a_ho, loc), *db = gkyl_array_cfetch(b_ho, loc);
    for (int k = 0; k < a->ncomp; ++k) {
      ok = ok && da[k] == db[k];
    }
  }
  gkyl_array_release(a_ho);
  gkyl_array_release(b_ho);
  return ok;
}

enum restart_case {
  RESTART_NORMAL,
  RESTART_FIXED_FUNC_X,
  RESTART_FIXED_FUNC_Y, // a fixed-function BC in the second direction only
  RESTART_BGK_FIXED_TEMP,
  RESTART_STATIC
};

static struct gkyl_vm
restart_case_inp(
  enum restart_case rc, struct restart_ic_ctx *ic, struct gkyl_comm *comm, bool use_gpu
)
{
  bool two_d = rc == RESTART_FIXED_FUNC_Y;
  struct gkyl_vm inp = {
    .cdim = two_d ? 2 : 1,
    .vdim = 1,
    .lower = {0.0, 0.0},
    .upper = {1.0, 1.0},
    .cells = {4, 3},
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
            .projection[0] =
              {
                .proj_id = GKYL_PROJ_FUNC,
                .func = two_d ? eval_counted_maxwellian_2x1v : eval_counted_maxwellian_1x1v,
                .ctx_func = ic,
              },
            .is_static = rc == RESTART_STATIC,
          },
      },
    .parallelism = {.use_gpu = use_gpu, .cuts = {1, 1}, .comm = comm},
  };
  struct gkyl_vlasov_kinetic_species *kin = &inp.species[0].kinetic;
  if (rc == RESTART_FIXED_FUNC_X) {
    inp.num_periodic_dir = 0;
    kin->bcx.lower.type = GKYL_SPECIES_FIXED_FUNC;
    kin->bcx.upper.type = GKYL_SPECIES_ZERO_FLUX;
  }
  if (rc == RESTART_FIXED_FUNC_Y) {
    kin->bcy.lower.type = GKYL_SPECIES_ZERO_FLUX;
    kin->bcy.upper.type = GKYL_SPECIES_FIXED_FUNC;
  }
  if (rc == RESTART_BGK_FIXED_TEMP) {
    kin->collisions = (struct gkyl_vlasov_collisions){
      .collision_id = GKYL_BGK_COLLISIONS,
      .self_nu = eval_nu_1x,
      .fixed_temp_relax = true,
    };
  }
  snprintf(inp.name, sizeof inp.name, "restart_gate_%d", (int)rc);
  return inp;
}

// Restart a species from a frame written after a step (so that f differs from the
// initial condition) and check that the initial condition is projected exactly when the
// restart needs it (fixed-function BC buffers, the BGK fixed temperature, a static
// species), that what it rebuilds matches the run that wrote the frame, and that f is
// the frame.
static void
check_restart_ic_gate(enum restart_case rc, bool use_gpu)
{
  struct gkyl_comm *comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.use_gpu = use_gpu});
  struct restart_ic_ctx ic0 = {0}, ic1 = {0};

  // Run that writes the frame.
  struct gkyl_vm inp0 = restart_case_inp(rc, &ic0, comm, use_gpu);
  gkyl_vlasov_app *app0 = gkyl_vlasov_app_new(&inp0);
  struct vm_species *vms0 = app0->species[0].kinetic;
  gkyl_vlasov_app_apply_ic(app0, 0.0);
  TEST_CHECK(ic0.num_evals > 0);
  if (rc != RESTART_STATIC) {
    struct gkyl_update_status st = gkyl_vlasov_update(app0, 1.e-3);
    TEST_CHECK(st.success);
  }
  double tm = app0->tcurr;
  gkyl_vlasov_app_write(app0, tm, 1);
  if (use_gpu) {
    if (rc != RESTART_STATIC) {
      TEST_CHECK(vms0->f_host != 0); // allocated by the write
    } else {
      TEST_CHECK(vms0->f_host == 0); // static species write is a no-op
    }
  }

  // Restarted run.
  struct gkyl_vm inp1 = restart_case_inp(rc, &ic1, comm, use_gpu);
  gkyl_vlasov_app *app1 = gkyl_vlasov_app_new(&inp1);
  struct vm_species *vms1 = app1->species[0].kinetic;
  TEST_CHECK(ic1.num_evals == 0);
  TEST_CHECK_((vms1->f_host == 0) == use_gpu, "case %d: host f allocated at init", rc);

  struct gkyl_app_restart_status rstat = gkyl_vlasov_app_read_from_frame(app1, 1);
  TEST_CHECK(rstat.io_status == GKYL_ARRAY_RIO_SUCCESS);
  bool needs_ic = rc != RESTART_NORMAL;
  TEST_CHECK_((ic1.num_evals > 0) == needs_ic, "case %d: IC evaluations %ld", rc, ic1.num_evals);
  if (use_gpu) {
    TEST_CHECK_(vms1->f_host == 0, "case %d: restart allocated the host f", rc);
  }
  if (rc != RESTART_STATIC) {
    TEST_CHECK(rstat.stime == tm);
    TEST_CHECK(app1->tcurr == tm);
  }

  // f is the frame (on the local range; the ghost cells are rebuilt by the BCs).
  TEST_CHECK_(restart_arrays_equal(vms0->f, vms1->f, &vms0->local), "case %d: f differs", rc);
  if (rc == RESTART_FIXED_FUNC_X) {
    struct gkyl_range brng;
    gkyl_range_init(&brng, 1, (int[]){0}, (int[]){vms0->bc_buffer_lo_fixed->size - 1});
    TEST_CHECK(restart_arrays_equal(vms0->bc_buffer_lo_fixed, vms1->bc_buffer_lo_fixed, &brng));
    TEST_CHECK(restart_arrays_equal(vms0->f, vms1->f, &vms0->lower_ghost[0]));
  }
  if (rc == RESTART_FIXED_FUNC_Y) {
    struct gkyl_range brng;
    gkyl_range_init(&brng, 1, (int[]){0}, (int[]){vms0->bc_buffer_up_fixed->size - 1});
    TEST_CHECK(restart_arrays_equal(vms0->bc_buffer_up_fixed, vms1->bc_buffer_up_fixed, &brng));
    TEST_CHECK(restart_arrays_equal(vms0->f, vms1->f, &vms0->upper_ghost[1]));
  }
  if (rc == RESTART_BGK_FIXED_TEMP) {
    TEST_CHECK(restart_arrays_equal(vms0->bgk.fixed_temp, vms1->bgk.fixed_temp, &app0->local));
  }

  // Both runs step identically from here.
  if (rc != RESTART_STATIC) {
    struct gkyl_update_status st0 = gkyl_vlasov_update(app0, 1.e-3);
    struct gkyl_update_status st1 = gkyl_vlasov_update(app1, 1.e-3);
    TEST_CHECK(st0.success && st1.success);
    TEST_CHECK_(restart_arrays_equal(vms0->f, vms1->f, &vms0->local), "case %d: step differs", rc);
  }

  gkyl_vlasov_app_release(app1);
  gkyl_vlasov_app_release(app0);
  char fname[256];
  snprintf(fname, sizeof fname, "%s-elc_1.gkyl", inp0.name);
  remove(fname);
  gkyl_comm_release(comm);
}

// An app released without initial conditions, restart or output: the lazily allocated
// host buffers are never allocated and the release is clean.
static void
check_app_new_release(bool use_gpu)
{
  struct gkyl_comm *comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.use_gpu = use_gpu});
  struct restart_ic_ctx ic = {0};
  struct gkyl_vm inp = restart_case_inp(RESTART_NORMAL, &ic, comm, use_gpu);
  gkyl_vlasov_app *app = gkyl_vlasov_app_new(&inp);
  struct vm_species *vms = app->species[0].kinetic;
  TEST_CHECK((vms->f_host == 0) == use_gpu);
  // The helper is idempotent.
  struct gkyl_array *f_host = vm_species_ensure_f_host(app, vms);
  TEST_CHECK(f_host != 0 && f_host == vm_species_ensure_f_host(app, vms));
  TEST_CHECK(!gkyl_array_is_cu_dev(f_host));
  TEST_CHECK(f_host->size == vms->f->size && f_host->ncomp == vms->f->ncomp);
  gkyl_vlasov_app_release(app);

  app = gkyl_vlasov_app_new(&inp);
  gkyl_vlasov_app_release(app);
  TEST_CHECK(ic.num_evals == 0);
  gkyl_comm_release(comm);
}

// Whether a (host or device) array is bit for bit the host array ref, ghost cells included.
static bool
restart_same_as_host(const struct gkyl_array *arr, const struct gkyl_array *ref)
{
  struct gkyl_array *ho = restart_ho_copy(arr);
  bool same = ho->size == ref->size && ho->ncomp == ref->ncomp &&
              0 == memcmp(ho->data, ref->data, ho->esznc * ho->size);
  gkyl_array_release(ho);
  return same;
}

// Shorten a file by one byte.
static void
truncate_one_byte(const char *fname)
{
  struct stat st;
  TEST_ASSERT(0 == stat(fname, &st) && st.st_size > 0);
  TEST_ASSERT(0 == truncate(fname, st.st_size - 1));
}

// Write the cells of 'local' of the host array f_ho to fname as a multi-block (file
// type 3) file of two blocks split along the first direction, laid out as a parallel
// write on two ranks lays it out.
static void
write_two_block_file(
  const struct gkyl_rect_grid *grid, const struct gkyl_range *local, const struct gkyl_array *f_ho,
  const char *fname
)
{
  FILE *fp = fopen(fname, "wb");
  TEST_ASSERT(fp != NULL);
  gkyl_grid_sub_array_header_write_fp(
    grid,
    &(struct gkyl_array_header_info){
      .file_type = gkyl_file_type_int[GKYL_MULTI_RANGE_DATA_FILE],
      .etype = f_ho->type,
      .esznc = f_ho->esznc,
      .tot_cells = local->volume,
    },
    fp
  );
  uint64_t nrange = 2;
  fwrite(&nrange, sizeof(uint64_t), 1, fp);
  int mid = (local->lower[0] + local->upper[0]) / 2;
  for (int b = 0; b < 2; ++b) {
    int lo[GKYL_MAX_DIM], up[GKYL_MAX_DIM];
    for (int d = 0; d < local->ndim; ++d) {
      lo[d] = local->lower[d];
      up[d] = local->upper[d];
    }
    if (b == 0) {
      up[0] = mid;
    } else {
      lo[0] = mid + 1;
    }
    struct gkyl_range blk;
    gkyl_sub_range_init(&blk, local, lo, up);
    uint64_t loidx[GKYL_MAX_DIM], upidx[GKYL_MAX_DIM], sz = blk.volume;
    for (int d = 0; d < local->ndim; ++d) {
      loidx[d] = lo[d];
      upidx[d] = up[d];
    }
    fwrite(loidx, sizeof(uint64_t), local->ndim, fp);
    fwrite(upidx, sizeof(uint64_t), local->ndim, fp);
    fwrite(&sz, sizeof(uint64_t), 1, fp);
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &blk);
    while (gkyl_range_iter_next(&iter)) {
      fwrite(gkyl_array_cfetch(f_ho, gkyl_range_idx(&blk, iter.idx)), f_ho->esznc, 1, fp);
    }
  }
  fclose(fp);
}

// A failed read of a species (a valid single-block frame or multi-block file shortened by
// one byte) returns an error and leaves the live f of a running app bit for bit as it
// was, ghost cells included; a complete multi-block file is read.
static void
check_truncated_read(bool use_gpu)
{
  struct gkyl_comm *comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.use_gpu = use_gpu});
  struct restart_ic_ctx ic = {0};
  struct gkyl_vm inp = restart_case_inp(RESTART_NORMAL, &ic, comm, use_gpu);
  snprintf(inp.name, sizeof inp.name, "%s", "restart_truncated");
  gkyl_vlasov_app *app = gkyl_vlasov_app_new(&inp);
  struct vm_species *vms = app->species[0].kinetic;
  gkyl_vlasov_app_apply_ic(app, 0.0);
  struct gkyl_update_status st = gkyl_vlasov_update(app, 1.e-3);
  TEST_CHECK(st.success);
  gkyl_vlasov_app_write(app, app->tcurr, 1);
  struct gkyl_array *f_host = vms->f_host;

  // Single block (file type 1): the frame the app wrote.
  struct gkyl_array *f0 = restart_ho_copy(vms->f);
  const char *fname = "restart_truncated-elc_1.gkyl";
  truncate_one_byte(fname);
  struct gkyl_app_restart_status rstat = gkyl_vlasov_app_from_file_species(app, 0, fname);
  TEST_CHECK(rstat.io_status != GKYL_ARRAY_RIO_SUCCESS);
  TEST_CHECK_(restart_same_as_host(vms->f, f0), "single block: a failed read changed f");
  remove(fname);

  // Two blocks (file type 3): complete, it is read; the live f is changed first so that a
  // partial read would show.
  const char *mname = "restart_truncated-elc_mb.gkyl";
  write_two_block_file(&vms->grid, &vms->local, f0, mname);
  gkyl_array_clear(vms->f, 0.0);
  rstat = gkyl_vlasov_app_from_file_species(app, 0, mname);
  TEST_CHECK(rstat.io_status == GKYL_ARRAY_RIO_SUCCESS);
  TEST_CHECK(restart_arrays_equal(vms->f, f0, &vms->local));
  gkyl_array_scale(vms->f, 3.0);
  struct gkyl_array *f1 = restart_ho_copy(vms->f);
  truncate_one_byte(mname);
  rstat = gkyl_vlasov_app_from_file_species(app, 0, mname);
  TEST_CHECK(rstat.io_status != GKYL_ARRAY_RIO_SUCCESS);
  TEST_CHECK_(restart_same_as_host(vms->f, f1), "two blocks: a failed read changed f");
  remove(mname);

  // The reads stage in a temporary: the lazy host copy (allocated by the write) is kept.
  TEST_CHECK(vms->f_host == f_host);

  gkyl_array_release(f1);
  gkyl_array_release(f0);
  gkyl_vlasov_app_release(app);
  gkyl_comm_release(comm);
}

static void
run_all_restart_tests(bool use_gpu)
{
  check_truncated_read(use_gpu);
  check_restart_ic_gate(RESTART_NORMAL, use_gpu);
  check_restart_ic_gate(RESTART_FIXED_FUNC_X, use_gpu);
  check_restart_ic_gate(RESTART_FIXED_FUNC_Y, use_gpu);
  check_restart_ic_gate(RESTART_BGK_FIXED_TEMP, use_gpu);
  check_restart_ic_gate(RESTART_STATIC, use_gpu);
  check_app_new_release(use_gpu);
}

static void
test_vlasov_restart_cpu(void)
{
  run_all_restart_tests(false);
}

#ifdef GKYL_HAVE_CUDA
static void
test_vlasov_restart_gpu(void)
{
  run_all_restart_tests(true);
}
#endif

TEST_LIST = {
  {"vlasov_alloc_cpu", test_vlasov_alloc_cpu},
  {"vlasov_restart_cpu", test_vlasov_restart_cpu},
#ifdef GKYL_HAVE_CUDA
  {"vlasov_alloc_gpu", test_vlasov_alloc_gpu},
  {"vlasov_restart_gpu", test_vlasov_restart_gpu},
#endif
  {NULL, NULL}
};
