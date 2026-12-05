// Fixture shared by ctest_gk_neut_species_bflux.c and ctest_gk_neut_species_recycle.c: a 2x2v
// gyrokinetic app in normalized units with one kinetic ion species and one kinetic (2x3v) neutral
// species, on a straight-field-line MAPC2P geometry (identity map, B = z), 4x4 configuration cells
// on [0, 1] x [-pi, pi]. Optionally the geometry has an LCFS at x = 0.5, so x cells 1-2 are core and
// cells 3-4 are SOL. Both species have zero-flux boundaries in x. At both z boundaries the ions are
// absorbed and the neutrals are recycled from the ion outflow (recycling fraction 1/2). The neutrals
// also compute integrated boundary-flux diagnostics, which allocates their boundary fluxes. The
// field is static and zero. The app writes its geometry files into a temporary directory that
// neut_wall_app_release removes.
#pragma once

#include <dirent.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <gkyl_array.h>
#include <gkyl_gyrokinetic.h>
#include <gkyl_gyrokinetic_priv.h>

#define NEUT_WALL_X_LCFS 0.5
#define NEUT_WALL_RECYCLING_FRAC 0.5

struct neut_wall_app {
  gkyl_gyrokinetic_app *app;
  char dir[64]; // Temporary directory holding the app's output files.
};

static void
neut_wall_eval_ion_density(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  // Varies in x and z, so that every boundary cell carries a different flux.
  fout[0] = 1.0 + 0.5 * xn[0] + 0.1 * sin(xn[1]);
}

static void
neut_wall_eval_neut_density(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  fout[0] = 0.1 * (1.0 + 0.5 * xn[0] + 0.1 * cos(xn[1]));
}

static void
neut_wall_eval_zero(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  fout[0] = 0.0;
}

static void
neut_wall_eval_zero3(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = 0.0;
}

static void
neut_wall_eval_temp(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  fout[0] = 1.0;
}

static void
neut_wall_mapc2p(double t, const double *GKYL_RESTRICT zc, double *GKYL_RESTRICT xp, void *ctx)
{
  xp[0] = zc[0];
  xp[1] = zc[1];
  xp[2] = zc[2];
}

static void
neut_wall_bfield(double t, const double *GKYL_RESTRICT zc, double *GKYL_RESTRICT fout, void *ctx)
{
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = 1.0;
}

static struct neut_wall_app
neut_wall_app_new(bool has_LCFS, bool use_gpu)
{
  struct neut_wall_app wall = {0};
  snprintf(wall.dir, sizeof(wall.dir), "%s", "/tmp/gk_neut_wall_XXXXXX");
  if (mkdtemp(wall.dir) == NULL) {
    perror("mkdtemp");
    abort();
  }

  struct gkyl_gyrokinetic_emission_inp recycle = {
    .num_species = 1,
    .in_species = {"ion"},
    .recycling_frac = NEUT_WALL_RECYCLING_FRAC,
    .emission_temp = 1.0,
  };

  struct gkyl_gyrokinetic_species ion = {
    .name = "ion",
    .charge = 1.0,
    .mass = 1.0,
    .vdim = 2,
    .lower = {-4.0, 0.0},
    .upper = {4.0, 4.5},
    .cells = {4, 2},
    .polarization_density = 1.0,
    .projection =
      {
        .proj_id = GKYL_PROJ_MAXWELLIAN_PRIM,
        .density = neut_wall_eval_ion_density,
        .upar = neut_wall_eval_zero,
        .temp = neut_wall_eval_temp,
      },
    .collisionless = {.type = GKYL_GK_COLLISIONLESS_ES},
    .bcs =
      {
        {.dir = 0, .edge = GKYL_LOWER_EDGE, .type = GKYL_BC_GK_SPECIES_ZERO_FLUX},
        {.dir = 0, .edge = GKYL_UPPER_EDGE, .type = GKYL_BC_GK_SPECIES_ZERO_FLUX},
        {.dir = 1, .edge = GKYL_LOWER_EDGE, .type = GKYL_BC_GK_SPECIES_ABSORB},
        {.dir = 1, .edge = GKYL_UPPER_EDGE, .type = GKYL_BC_GK_SPECIES_ABSORB},
      },
  };

  struct gkyl_gyrokinetic_neut_species neut = {
    .name = "neut",
    .mass = 1.0,
    .vdim = 3,
    .lower = {-4.0, -4.0, -4.0},
    .upper = {4.0, 4.0, 4.0},
    .cells = {4, 4, 4},
    .projection =
      {
        .proj_id = GKYL_PROJ_MAXWELLIAN_PRIM,
        .density = neut_wall_eval_neut_density,
        .udrift = neut_wall_eval_zero3,
        .temp = neut_wall_eval_temp,
      },
    .collisionless = {.type = GKYL_GK_COLLISIONLESS_NEUTRAL},
    .bcs =
      {
        {.dir = 0, .edge = GKYL_LOWER_EDGE, .type = GKYL_BC_GK_SPECIES_ZERO_FLUX},
        {.dir = 0, .edge = GKYL_UPPER_EDGE, .type = GKYL_BC_GK_SPECIES_ZERO_FLUX},
        {
          .dir = 1,
          .edge = GKYL_LOWER_EDGE,
          .type = GKYL_BC_GK_SPECIES_RECYCLE,
          .emission = recycle,
        },
        {
          .dir = 1,
          .edge = GKYL_UPPER_EDGE,
          .type = GKYL_BC_GK_SPECIES_RECYCLE,
          .emission = recycle,
        },
      },
    .boundary_flux_diagnostics =
      {.num_integrated_diag_moments = 1, .integrated_diag_moments = {GKYL_F_MOMENT_M0}},
  };

  struct gkyl_gk inp = {
    .cdim = 2,
    .lower = {0.0, -M_PI},
    .upper = {1.0, M_PI},
    .cells = {4, 4},
    .poly_order = 1,
    .basis_type = GKYL_BASIS_MODAL_SERENDIPITY,
    .cfl_frac = 1.0,
    .geometry =
      {
        .geometry_id = GKYL_GEOMETRY_MAPC2P,
        .world = {0.0},
        .mapc2p = neut_wall_mapc2p,
        .bfield_func = neut_wall_bfield,
        .has_LCFS = has_LCFS,
        .x_LCFS = NEUT_WALL_X_LCFS,
      },
    .num_species = 1,
    .species = {ion},
    .num_neut_species = 1,
    .neut_species = {neut},
    .field =
      {
        .is_static = true,
        .zero_init_field = true,
        .poisson_bcs =
          {
            {.dir = 0, .edge = GKYL_LOWER_EDGE, .type = GKYL_BC_GK_FIELD_DIRICHLET, .value = {0.0}},
            {.dir = 0, .edge = GKYL_UPPER_EDGE, .type = GKYL_BC_GK_FIELD_DIRICHLET, .value = {0.0}},
          },
      },
    .parallelism = {.use_gpu = use_gpu, .cuts = {1, 1}},
  };
  snprintf(inp.name, sizeof(inp.name), "%s/gk_neut_wall", wall.dir);

  wall.app = gkyl_gyrokinetic_app_new(&inp);
  return wall;
}

static void
neut_wall_app_release(struct neut_wall_app *wall)
{
  gkyl_gyrokinetic_app_release(wall->app);
  DIR *dir = opendir(wall->dir);
  if (dir != NULL) {
    char path[384];
    for (struct dirent *entry; (entry = readdir(dir)) != NULL;) {
      if (strcmp(entry->d_name, ".") != 0 && strcmp(entry->d_name, "..") != 0) {
        snprintf(path, sizeof(path), "%s/%s", wall->dir, entry->d_name);
        unlink(path);
      }
    }
    closedir(dir);
  }
  rmdir(wall->dir);
}

// New array shaped like arr, on the same memory space (host or device), set to zero.
static struct gkyl_array *
neut_wall_array_like(const struct gkyl_array *arr, long size)
{
  struct gkyl_array *out = gkyl_array_is_cu_dev(arr) ?
                             gkyl_array_cu_dev_new(GKYL_DOUBLE, arr->ncomp, size) :
                             gkyl_array_new(GKYL_DOUBLE, arr->ncomp, size);
  return gkyl_array_clear(out, 0.0);
}

// Host copy of arr (which may live on the device).
static struct gkyl_array *
neut_wall_host_copy(const struct gkyl_array *arr)
{
  struct gkyl_array *host = gkyl_array_new(GKYL_DOUBLE, arr->ncomp, arr->size);
  return gkyl_array_copy(host, arr);
}
