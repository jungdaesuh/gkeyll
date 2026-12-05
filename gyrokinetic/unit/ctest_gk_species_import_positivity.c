// Does a gyrokinetic species imported from a file with enforce_positivity keep the density of the
// file? The import shifts f to zero at the nodes where it is negative and rescales every shifted
// conf-space cell so its M0 stays the M0 of the file. Fixture: a 1x2v app (identity map, B = 1,
// so the Jacobians are 1) whose ion f is a Maxwellian cut off at |vpar| = 2.5 to a small negative
// constant: the outer vpar cells have negative cell averages, so the shift reaches the conf-space
// rescale in every conf-space cell. A donor app writes that f to a file, and an importer app reads
// it back with enforce_positivity. Oracle: the importer's M0 equals the donor's in every
// conf-space cell (the cut-off depends on velocity only, so the rescale factor is constant in
// each cell and the weak products are exact up to roundoff). Before the fix the import passed one
// array as the updater's m0 and delta_m0 outputs; on the GPU both densities were accumulated into
// it, the rescale factor became 1, and the shifted f kept the extra density of the zeroed nodes.
#include <acutest.h>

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

#define IMPORT_POS_VPAR_CUT 2.5 // |vpar| beyond which f is negative.
#define IMPORT_POS_NEG_FRAC 0.01 // Negative tail value as a fraction of the Maxwellian's peak.

static void
import_pos_eval_distf(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  double vpar = xn[1], mu = xn[2];
  double peak = 1.0 / pow(2.0 * M_PI, 1.5); // Unit density, mass, temperature and B.
  fout[0] = fabs(vpar) < IMPORT_POS_VPAR_CUT ? peak * exp(-0.5 * vpar * vpar - mu) :
                                               -IMPORT_POS_NEG_FRAC * peak;
}

static void
import_pos_mapc2p(double t, const double *GKYL_RESTRICT zc, double *GKYL_RESTRICT xp, void *ctx)
{
  xp[0] = zc[0];
  xp[1] = zc[1];
  xp[2] = zc[2];
}

static void
import_pos_bfield(double t, const double *GKYL_RESTRICT zc, double *GKYL_RESTRICT fout, void *ctx)
{
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = 1.0;
}

// App with one ion species, projected from import_pos_eval_distf unless init_from_file is set. The
// app input is built and consumed here, so only one struct gkyl_gk is ever on the stack.
static gkyl_gyrokinetic_app *
import_pos_app_new(const char *name, struct gkyl_gyrokinetic_ic_import init_from_file, bool use_gpu)
{
  struct gkyl_gyrokinetic_species ion = {
    .name = "ion",
    .charge = 1.0,
    .mass = 1.0,
    .vdim = 2,
    .lower = {-4.0, 0.0},
    .upper = {4.0, 4.5},
    .cells = {8, 3},
    .polarization_density = 1.0,
    .projection = {.proj_id = GKYL_PROJ_FUNC, .func = import_pos_eval_distf},
    .init_from_file = init_from_file,
    .collisionless = {.type = GKYL_GK_COLLISIONLESS_ES},
  };

  struct gkyl_gk inp = {
    .cdim = 1,
    .lower = {-M_PI},
    .upper = {M_PI},
    .cells = {4},
    .poly_order = 1,
    .basis_type = GKYL_BASIS_MODAL_SERENDIPITY,
    .cfl_frac = 1.0,
    .geometry =
      {
        .geometry_id = GKYL_GEOMETRY_MAPC2P,
        .world = {0.0, 0.0},
        .mapc2p = import_pos_mapc2p,
        .bfield_func = import_pos_bfield,
      },
    .num_periodic_dir = 1,
    .periodic_dirs = {0},
    .num_species = 1,
    .species = {ion},
    .field =
      {
        .gkfield_id = GKYL_GK_FIELD_BOLTZMANN,
        .electron_mass = 1.0,
        .electron_charge = -1.0,
        .electron_temp = 1.0,
        .zero_init_field = true,
        .is_static = true,
      },
    .parallelism = {.use_gpu = use_gpu, .cuts = {1}},
  };
  snprintf(inp.name, sizeof(inp.name), "%s", name);
  return gkyl_gyrokinetic_app_new(&inp);
}

// Host copy of the M0 (cell coefficients) of the first species' f.
static struct gkyl_array *
import_pos_m0_host(gkyl_gyrokinetic_app *app)
{
  struct gk_species *gks = &app->species[0];
  gk_species_moment_calc(app, &gks->m0, gks->local, app->local, gks->f);
  struct gkyl_array *m0_ho = gkyl_array_new(GKYL_DOUBLE, gks->m0.marr->ncomp, gks->m0.marr->size);
  return gkyl_array_copy(m0_ho, gks->m0.marr);
}

static void
import_pos_rmdir(const char *dir_name)
{
  DIR *dir = opendir(dir_name);
  if (dir != NULL) {
    char path[384];
    for (struct dirent *entry; (entry = readdir(dir)) != NULL;) {
      if (strcmp(entry->d_name, ".") != 0 && strcmp(entry->d_name, "..") != 0) {
        snprintf(path, sizeof(path), "%s/%s", dir_name, entry->d_name);
        unlink(path);
      }
    }
    closedir(dir);
  }
  rmdir(dir_name);
}

static void
check_import_positivity_keeps_m0(bool use_gpu)
{
  char dir[64];
  snprintf(dir, sizeof(dir), "%s", "/tmp/gk_import_pos_XXXXXX");
  if (mkdtemp(dir) == NULL) {
    perror("mkdtemp");
    abort();
  }
  char name_donor[128], name_import[128], file_name[160];
  snprintf(name_donor, sizeof(name_donor), "%s/donor", dir);
  snprintf(name_import, sizeof(name_import), "%s/import", dir);
  snprintf(file_name, sizeof(file_name), "%s-ion_0.gkyl", name_donor);

  // Donor: project f and write it to file_name.
  gkyl_gyrokinetic_app *app_donor =
    import_pos_app_new(name_donor, (struct gkyl_gyrokinetic_ic_import){0}, use_gpu);
  gkyl_gyrokinetic_app_apply_ic(app_donor, 0.0);
  gkyl_gyrokinetic_app_write_species(app_donor, 0, 0.0, 0);
  struct gkyl_array *m0_donor = import_pos_m0_host(app_donor);

  // The setup must reach the conf-space rescale: some phase-space cells have a negative average.
  struct gk_species *gks_donor = &app_donor->species[0];
  struct gkyl_array *f_donor = gkyl_array_new(GKYL_DOUBLE, gks_donor->f->ncomp, gks_donor->f->size);
  gkyl_array_copy(f_donor, gks_donor->f);
  long num_neg_avg = 0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &gks_donor->local);
  while (gkyl_range_iter_next(&iter)) {
    const double *f_c = gkyl_array_cfetch(f_donor, gkyl_range_idx(&gks_donor->local, iter.idx));
    num_neg_avg += f_c[0] < 0.0 ? 1 : 0;
  }
  TEST_CHECK(num_neg_avg > 0);
  TEST_MSG("phase-space cells with a negative average: %ld", num_neg_avg);

  // Importer: read the file back with enforce_positivity.
  struct gkyl_gyrokinetic_ic_import import = {.type = GKYL_IC_IMPORT_F, .enforce_positivity = true};
  snprintf(import.file_name, sizeof(import.file_name), "%s", file_name);
  gkyl_gyrokinetic_app *app_import = import_pos_app_new(name_import, import, use_gpu);
  struct gkyl_array *m0_import = import_pos_m0_host(app_import);

  // The shift changed f, and kept M0 in every conf-space cell.
  struct gk_species *gks_import = &app_import->species[0];
  struct gkyl_array *f_import =
    gkyl_array_new(GKYL_DOUBLE, gks_import->f->ncomp, gks_import->f->size);
  gkyl_array_copy(f_import, gks_import->f);
  long num_changed = 0;
  gkyl_range_iter_init(&iter, &gks_import->local);
  while (gkyl_range_iter_next(&iter)) {
    long linidx = gkyl_range_idx(&gks_import->local, iter.idx);
    const double *f_in_c = gkyl_array_cfetch(f_donor, linidx);
    const double *f_out_c = gkyl_array_cfetch(f_import, linidx);
    bool changed = false;
    for (int k = 0; k < f_import->ncomp; ++k) {
      changed = changed || f_in_c[k] != f_out_c[k];
    }
    num_changed += changed ? 1 : 0;
  }
  TEST_CHECK(num_changed > 0);
  TEST_MSG("phase-space cells changed by the import: %ld", num_changed);

  double rel_err_max = 0.0;
  gkyl_range_iter_init(&iter, &app_import->local);
  while (gkyl_range_iter_next(&iter)) {
    long linidx = gkyl_range_idx(&app_import->local, iter.idx);
    const double *m0_in_c = gkyl_array_cfetch(m0_donor, linidx);
    const double *m0_out_c = gkyl_array_cfetch(m0_import, linidx);
    for (int k = 0; k < m0_import->ncomp; ++k) {
      rel_err_max = fmax(rel_err_max, fabs(m0_out_c[k] - m0_in_c[k]) / fabs(m0_in_c[0]));
    }
  }
  TEST_CHECK(rel_err_max < 1e-12);
  TEST_MSG("max over conf-space cells of |M0_import - M0_file| / |M0_file|_0: %.3e", rel_err_max);

  gkyl_array_release(f_import);
  gkyl_array_release(m0_import);
  gkyl_gyrokinetic_app_release(app_import);
  gkyl_array_release(f_donor);
  gkyl_array_release(m0_donor);
  gkyl_gyrokinetic_app_release(app_donor);
  import_pos_rmdir(dir);
}

static void
test_import_positivity_keeps_m0_ho(void)
{
  check_import_positivity_keeps_m0(false);
}

#ifdef GKYL_HAVE_CUDA
static void
test_import_positivity_keeps_m0_dev(void)
{
  check_import_positivity_keeps_m0(true);
}
#endif

TEST_LIST = {
  {"import_positivity_keeps_m0_ho", test_import_positivity_keeps_m0_ho},
#ifdef GKYL_HAVE_CUDA
  {"import_positivity_keeps_m0_dev", test_import_positivity_keeps_m0_dev},
#endif
  {NULL, NULL}
};
