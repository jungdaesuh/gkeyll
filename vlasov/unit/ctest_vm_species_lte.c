// Runtime LTE ownership, including moments-only collision consumers.
#include <acutest.h>
#include <gkyl_null_comm.h>
#include <gkyl_vlasov_priv.h>

#include <math.h>
#include <stdio.h>

static void
init_distribution(double tm, const double *xn, double *fout, void *ctx)
{
  fout[0] = exp(-0.5 * xn[1] * xn[1]) / sqrt(2.0 * M_PI);
}

static void
collision_frequency(double tm, const double *xn, double *fout, void *ctx)
{
  fout[0] = 0.1;
}

static int
check_condition(bool condition, const char *case_name, const char *requirement)
{
  TEST_CHECK_(condition, "%s: %s", case_name, requirement);
  return !condition;
}

// Modes: 0 none, 1 explicit cross, 2 computed cross, 3 static BGK partner,
// 4 uncoupled BGK/LBO species (mixed collision models cannot cross-collide).
static int
check_allocation(
  const char *case_name, enum gkyl_collision_id collision_id, bool output_lte,
  bool correct_all_moms, bool is_static, int cross_mode, bool use_gpu
)
{
  struct gkyl_comm *comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.use_gpu = use_gpu});
  struct gkyl_vlasov_kinetic_species kinetic = {
    .lower = {-6.0},
    .upper = {6.0},
    .cells = {16},
    .num_init = 1,
    .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = init_distribution},
    .is_static = is_static,
    .collisions = {.collision_id = collision_id, .self_nu = collision_frequency},
    .correct =
      {
        .output_f_lte = output_lte,
        .correct_all_moms = correct_all_moms,
        .iter_eps = 1.e-12,
        .max_iter = 20,
        .use_last_converged = true,
      },
  };
  struct gkyl_vm inp = {
    .cdim = 1,
    .vdim = 1,
    .lower = {0.0},
    .upper = {1.0},
    .cells = {2},
    .poly_order = 2,
    .basis_type = GKYL_BASIS_MODAL_SERENDIPITY,
    .num_periodic_dir = 1,
    .periodic_dirs = {0},
    .skip_field = true,
    .num_species = cross_mode ? 2 : 1,
    .species[0] = {.name = "first", .charge = -1.0, .mass = 1.0, .type = GKYL_SPECIES_VLASOV},
    .species[1] = {.name = "second", .charge = 1.0, .mass = 1.0, .type = GKYL_SPECIES_VLASOV},
    .parallelism = {.use_gpu = use_gpu, .cuts = {1}, .comm = comm},
  };
  snprintf(inp.name, sizeof inp.name, "%s", case_name);
  inp.species[0].kinetic = kinetic;
  inp.species[1].kinetic = kinetic;
  if (cross_mode == 3) {
    inp.species[1].kinetic.is_static = true;
  }
  if (cross_mode == 4) {
    inp.species[1].kinetic.collisions.collision_id = GKYL_LBO_COLLISIONS;
  }
  if (cross_mode && cross_mode != 4) {
    for (int i = 0; i < 2; ++i) {
      inp.species[i].kinetic.collisions.num_cross_collisions = 1;
      snprintf(
        inp.species[i].kinetic.collisions.collide_with[0],
        sizeof inp.species[i].kinetic.collisions.collide_with[0], "%s", i == 0 ? "second" : "first"
      );
      inp.species[i].kinetic.collisions.cross_nu[0] = cross_mode != 2 ? collision_frequency : 0;
    }
  }

  gkyl_vlasov_app *app = gkyl_vlasov_app_new(&inp);
  int failures = 0;
  for (int i = 0; i < inp.num_species; ++i) {
    struct vm_species *species = app->species[i].kinetic;
    struct vm_lte *lte = &species->lte;
    bool needs_distribution = species->info.collisions.collision_id == GKYL_BGK_COLLISIONS ||
                              (output_lte && !species->info.is_static);
    if (cross_mode && cross_mode < 4 && collision_id == GKYL_BGK_COLLISIONS) {
      failures += check_condition(
        species->bgk.other_prim_moms[0] == app->species[1 - i].kinetic->lte.moms.marr, case_name,
        "cross BGK must read partner LTE moments"
      );
    }
    failures +=
      check_condition(lte->moms.marr != 0, case_name, "LTE moments must remain allocated");
    failures += check_condition(
      (lte->f_lte != 0) == needs_distribution, case_name, "runtime distribution ownership differs"
    );
    failures += check_condition(
      (lte->proj_lte != 0) == needs_distribution, case_name, "runtime projector ownership differs"
    );
    failures += check_condition(
      (lte->corr_lte != 0) == (needs_distribution && correct_all_moms), case_name,
      "runtime corrector ownership differs"
    );
    failures += check_condition(
      lte->num_corr == 0 && lte->n_iter == 0 && lte->num_corr_channels >= 1, case_name,
      "correction counters and diagnostic channel must be initialized"
    );
  }

  // Failed ownership preconditions must not dereference absent consumer storage.
  if (failures) {
    gkyl_vlasov_app_release(app);
    gkyl_comm_release(comm);
    return failures;
  }

  gkyl_vlasov_app_apply_ic(app, 0.0);
  // Exercise moments-only use for collisionless species; collision cases must
  // stage their own and partner moments through the public update path.
  for (int i = 0; i < inp.num_species; ++i) {
    struct vm_species *species = app->species[i].kinetic;
    if (species->info.collisions.collision_id == 0) {
      vm_species_lte_moms(app, species, &species->lte, species->f);
    }
  }
  struct gkyl_update_status status = gkyl_vlasov_update(app, 1.e-3);
  failures += check_condition(status.success, case_name, "one public update must succeed");
  if (output_lte) {
    // Public output dispatch must use the retained projector, or skip static species.
    gkyl_vlasov_app_write(app, status.dt_actual, 0);
  }
  for (int i = 0; i < inp.num_species; ++i) {
    vm_species_lte_calc_corr_status(app, &app->species[i].kinetic->lte, status.dt_actual);
  }
  gkyl_vlasov_app_release(app);
  gkyl_comm_release(comm);
  return failures;
}

static void
test_allocation(bool use_gpu)
{
  int failures = 0;
  failures += check_allocation("lte_unused", 0, false, false, false, false, use_gpu);
  failures += check_allocation("lte_unused_correct", 0, false, true, false, false, use_gpu);
  failures += check_allocation("lte_lbo", GKYL_LBO_COLLISIONS, false, true, false, false, use_gpu);
  failures += check_allocation("lte_output", 0, true, false, false, false, use_gpu);
  failures += check_allocation("lte_output_correct", 0, true, true, false, false, use_gpu);
  failures += check_allocation("lte_bgk", GKYL_BGK_COLLISIONS, false, false, false, false, use_gpu);
  failures +=
    check_allocation("lte_bgk_cross", GKYL_BGK_COLLISIONS, false, true, false, true, use_gpu);
  failures +=
    check_allocation("lte_lbo_cross", GKYL_LBO_COLLISIONS, false, true, false, true, use_gpu);
  failures +=
    check_allocation("lte_lbo_computed_cross", GKYL_LBO_COLLISIONS, false, true, false, 2, use_gpu);
  failures += check_allocation("lte_static_output", 0, true, true, true, false, use_gpu);
  failures +=
    check_allocation("lte_static_bgk", GKYL_BGK_COLLISIONS, false, true, true, false, use_gpu);
  failures +=
    check_allocation("lte_bgk_static_partner", GKYL_BGK_COLLISIONS, false, true, false, 3, use_gpu);
  failures +=
    check_allocation("lte_bgk_lbo_uncoupled", GKYL_BGK_COLLISIONS, false, true, false, 4, use_gpu);
  TEST_CHECK(failures == 0);
}

static void
test_allocation_cpu(void)
{
  test_allocation(false);
}

#ifdef GKYL_HAVE_CUDA
static void
test_allocation_cuda(void)
{
  test_allocation(true);
}
#endif

TEST_LIST = {
  {"vm_species_lte_cpu", test_allocation_cpu},
#ifdef GKYL_HAVE_CUDA
  {"vm_species_lte_cuda", test_allocation_cuda},
#endif
  {NULL, NULL}
};
