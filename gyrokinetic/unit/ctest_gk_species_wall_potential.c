#include <acutest.h>

#include <math.h>

#include <gkyl_gyrokinetic_priv.h>

struct wall_profile_ctx {
  double offset;
  double time_slope;
  double space_slope;
};

static void
wall_profile(double t, const double *xn, double *fout, void *ctx)
{
  const struct wall_profile_ctx *profile = ctx;
  // Linear in every direction (the last one, along the field, at the wall only).
  fout[0] = profile->offset + profile->time_slope * t + profile->space_slope * xn[0];
}

// A minimal app: grid, basis, ranges and the skin/ghost ranges of each direction.
static gkyl_gyrokinetic_app
make_app(int cdim, bool use_gpu)
{
  gkyl_gyrokinetic_app app = {.cdim = cdim, .use_gpu = use_gpu};
  double lower[] = {-1.0, -2.0}, upper[] = {1.0, 2.0};
  int cells[] = {4, 3}, ghost[] = {1, 1};

  gkyl_rect_grid_init(&app.grid, app.cdim, lower, upper, cells);
  gkyl_cart_modal_serendip(&app.basis, app.cdim, 1);
  gkyl_create_grid_ranges(&app.grid, ghost, &app.local_ext, &app.local);
  for (int dir = 0; dir < cdim; ++dir) {
    gkyl_skin_ghost_ranges(
      &app.local_lower_skin[dir], &app.local_lower_ghost[dir], dir, GKYL_LOWER_EDGE, &app.local_ext,
      ghost
    );
    gkyl_skin_ghost_ranges(
      &app.local_upper_skin[dir], &app.local_upper_ghost[dir], dir, GKYL_UPPER_EDGE, &app.local_ext,
      ghost
    );
  }
  return app;
}

// The wall potential matches the profile at the nodes of the cells of skin, and is zero
// everywhere else (no other cell is read).
static void
check_profile(
  const gkyl_gyrokinetic_app *app, const struct gkyl_array *phi, const struct gkyl_range *skin,
  const struct wall_profile_ctx *profile, double tm
)
{
  struct gkyl_array *phi_ho = gkyl_array_new(GKYL_DOUBLE, phi->ncomp, phi->size);
  gkyl_array_copy(phi_ho, phi);

  int cdim = app->cdim, num_nodes = 1;
  for (int d = 0; d < cdim; ++d) {
    num_nodes *= 2;
  }
  bool ok_skin = true, ok_zero = true;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &app->local_ext);
  while (gkyl_range_iter_next(&iter)) {
    long lidx = gkyl_range_idx(&app->local_ext, iter.idx);
    const double *phi_c = gkyl_array_cfetch(phi_ho, lidx);
    if (!gkyl_range_contains_idx(skin, iter.idx)) {
      for (int k = 0; k < app->basis.num_basis; ++k) {
        ok_zero = ok_zero && phi_c[k] == 0.0;
      }
      continue;
    }
    double xc[GKYL_MAX_DIM];
    gkyl_rect_grid_cell_center(&app->grid, iter.idx, xc);
    for (int n = 0; n < num_nodes; ++n) {
      double eta[GKYL_MAX_DIM];
      for (int d = 0; d < cdim; ++d) {
        eta[d] = (n >> d) & 1 ? 1.0 : -1.0;
      }
      double x = xc[0] + 0.5 * app->grid.dx[0] * eta[0];
      double expected = profile->offset + profile->time_slope * tm + profile->space_slope * x;
      ok_skin = ok_skin && fabs(app->basis.eval_expand(eta, phi_c) - expected) < 1e-12;
    }
  }
  TEST_CHECK(ok_skin);
  TEST_CHECK(ok_zero);
  gkyl_array_release(phi_ho);
}

static void
check_species_wall_profiles(int cdim, bool use_gpu)
{
  // A linear profile lies exactly in the P1 basis. Compare its DG expansion at the cell
  // nodes of the wall skin with the closed-form profile, first at t=0 and then after
  // advancing each wall independently to t=0.625. In 2x the skin (along the last
  // direction, the innermost one) is not contiguous in memory.
  gkyl_gyrokinetic_app app = make_app(cdim, use_gpu);
  int zdir = cdim - 1;
  struct wall_profile_ctx lower_ctx = {.offset = 1.5, .time_slope = 2.0, .space_slope = -0.25};
  struct wall_profile_ctx upper_ctx = {.offset = -0.5, .time_slope = -1.0, .space_slope = 0.75};
  struct gk_species species = {
    .lower_bc[0] =
      {
        .dir = zdir,
        .edge = GKYL_LOWER_EDGE,
        .type = GKYL_BC_GK_SPECIES_SHEATH_CONDUCTING,
        .aux_profile = wall_profile,
        .aux_ctx = &lower_ctx,
      },
    .upper_bc[0] =
      {
        .dir = zdir,
        .edge = GKYL_UPPER_EDGE,
        .type = GKYL_BC_GK_SPECIES_SHEATH_SURROGATE,
        .aux_profile = wall_profile,
        .aux_ctx = &upper_ctx,
      },
  };
  const struct gkyl_range *skin_lo = &app.local_lower_skin[zdir];
  const struct gkyl_range *skin_up = &app.local_upper_skin[zdir];

  gk_species_phi_wall_init(&app, &species.lower_bc[0], &species.phi_wall_lo);
  gk_species_phi_wall_init(&app, &species.upper_bc[0], &species.phi_wall_up);
  TEST_ASSERT(species.phi_wall_lo.phi != 0);
  TEST_ASSERT(species.phi_wall_up.phi != 0);
  TEST_ASSERT(species.phi_wall_lo.projector != 0);
  TEST_ASSERT(species.phi_wall_up.projector != 0);
  TEST_ASSERT(species.phi_wall_lo.advance_func != 0);
  TEST_ASSERT(species.phi_wall_up.advance_func != 0);
  check_profile(&app, species.phi_wall_lo.phi, skin_lo, &lower_ctx, 0.0);
  check_profile(&app, species.phi_wall_up.phi, skin_up, &upper_ctx, 0.0);

  double tm = 0.625;
  gk_species_phi_wall_advance(&app, &species.phi_wall_lo, tm);
  check_profile(&app, species.phi_wall_lo.phi, skin_lo, &lower_ctx, tm);
  check_profile(&app, species.phi_wall_up.phi, skin_up, &upper_ctx, 0.0);
  gk_species_phi_wall_advance(&app, &species.phi_wall_up, tm);
  check_profile(&app, species.phi_wall_up.phi, skin_up, &upper_ctx, tm);

  gk_species_phi_wall_release(&app, &species.phi_wall_lo);
  gk_species_phi_wall_release(&app, &species.phi_wall_up);
}

static void
check_static_wall_profile(int cdim, bool use_gpu)
{
  // A profile declared static is evaluated once: advancing keeps its t=0 values and
  // the projector is released at init.
  gkyl_gyrokinetic_app app = make_app(cdim, use_gpu);
  int zdir = cdim - 1;
  struct wall_profile_ctx ctx = {.offset = 0.5, .time_slope = 3.0, .space_slope = 0.5};
  struct gk_species species = {
    .upper_bc[0] =
      {
        .dir = zdir,
        .edge = GKYL_UPPER_EDGE,
        .type = GKYL_BC_GK_SPECIES_SHEATH_CONDUCTING,
        .aux_profile = wall_profile,
        .aux_ctx = &ctx,
        .aux_profile_static = true,
      },
  };
  gk_species_phi_wall_init(&app, &species.upper_bc[0], &species.phi_wall_up);
  TEST_ASSERT(species.phi_wall_up.phi != 0);
  TEST_CHECK(species.phi_wall_up.projector == 0);
  check_profile(&app, species.phi_wall_up.phi, &app.local_upper_skin[zdir], &ctx, 0.0);
  gk_species_phi_wall_advance(&app, &species.phi_wall_up, 2.0);
  check_profile(&app, species.phi_wall_up.phi, &app.local_upper_skin[zdir], &ctx, 0.0);
  gk_species_phi_wall_release(&app, &species.phi_wall_up);
}

static void
test_species_wall_profiles(void)
{
  check_species_wall_profiles(1, false);
  check_species_wall_profiles(2, false);
}

static void
test_static_wall_profile(void)
{
  check_static_wall_profile(1, false);
  check_static_wall_profile(2, false);
}

#ifdef GKYL_HAVE_CUDA
static void
test_species_wall_profiles_dev(void)
{
  check_species_wall_profiles(1, true);
  check_species_wall_profiles(2, true);
  check_static_wall_profile(2, true);
}
#endif

static void
test_grounded_and_non_sheath_walls(void)
{
  // A sheath with no auxiliary profile represents a grounded wall, so every
  // DG coefficient is exactly zero. A non-sheath boundary needs no wall-
  // potential array or projector at all.
  gkyl_gyrokinetic_app app = make_app(1, false);
  struct gk_species species = {
    .lower_bc[0] = {.type = GKYL_BC_GK_SPECIES_SHEATH_CONDUCTING},
    .upper_bc[0] = {.type = GKYL_BC_GK_SPECIES_REFLECT},
  };

  gk_species_phi_wall_init(&app, &species.lower_bc[0], &species.phi_wall_lo);
  gk_species_phi_wall_init(&app, &species.upper_bc[0], &species.phi_wall_up);
  TEST_ASSERT(species.phi_wall_lo.phi != 0);
  TEST_CHECK(species.phi_wall_lo.phi_host == species.phi_wall_lo.phi);
  TEST_CHECK(species.phi_wall_lo.projector == 0);
  TEST_ASSERT(species.phi_wall_lo.advance_func != 0);
  TEST_CHECK(species.phi_wall_up.phi == 0);
  TEST_CHECK(species.phi_wall_up.phi_host == 0);
  TEST_CHECK(species.phi_wall_up.projector == 0);
  TEST_ASSERT(species.phi_wall_up.advance_func != 0);

  gk_species_phi_wall_advance(&app, &species.phi_wall_lo, 1.0);
  gk_species_phi_wall_advance(&app, &species.phi_wall_up, 1.0);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &app.local_ext);
  while (gkyl_range_iter_next(&iter)) {
    long lidx = gkyl_range_idx(&app.local_ext, iter.idx);
    const double *phi_c = gkyl_array_cfetch(species.phi_wall_lo.phi, lidx);
    for (int k = 0; k < app.basis.num_basis; ++k) {
      TEST_CHECK(phi_c[k] == 0.0);
    }
  }

  gk_species_phi_wall_release(&app, &species.phi_wall_lo);
  gk_species_phi_wall_release(&app, &species.phi_wall_up);
}

TEST_LIST = {
  {"test_species_wall_profiles", test_species_wall_profiles},
  {"test_static_wall_profile", test_static_wall_profile},
  {"test_grounded_and_non_sheath_walls", test_grounded_and_non_sheath_walls},
#ifdef GKYL_HAVE_CUDA
  {"test_species_wall_profiles_dev", test_species_wall_profiles_dev},
#endif
  {0}
};
