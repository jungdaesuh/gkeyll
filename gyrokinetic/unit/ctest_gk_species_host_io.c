// Test the lazily allocated host copies of a gyrokinetic species' state and source
// (gk_species_ensure_f_host, gk_species_source_ensure_host): an app released without
// output never allocates them on device, the writes allocate them (the copy of a static
// source is dropped after its single write), and a restart reads f without them.
#include <acutest.h>

#include <math.h>
#include <glob.h>
#include <stdio.h>
#include <string.h>

#include <sys/stat.h>
#include <unistd.h>

#include <gkyl_array_rio_priv.h>
#include <gkyl_elem_type_priv.h>
#include <gkyl_gk_species_priv.h>
#include <gkyl_gyrokinetic_comms.h>
#include <gkyl_gyrokinetic_priv.h>

static void
eval_maxwellian(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xn[0], vpar = xn[1], mu = xn[2];
  fout[0] = (1.0 + 0.1 * cos(2.0 * M_PI * x)) * exp(-0.5 * vpar * vpar - mu);
}

static void
eval_source(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  fout[0] = 0.01 * exp(-0.5 * xn[1] * xn[1] - xn[2]);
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

static struct gkyl_gk
host_io_inp(struct gkyl_comm *comm, bool use_gpu)
{
  struct gkyl_gk inp = {
    .name = "ctest_gk_species_host_io",
    .cdim = 1,
    .lower = {0.0},
    .upper = {1.0},
    .cells = {4},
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
    .num_species = 1,
    .species[0] =
      {
        .name = "ion",
        .charge = 1.0,
        .mass = 1.0,
        .vdim = 2,
        .lower = {-4.0, 0.0},
        .upper = {4.0, 4.0},
        .cells = {8, 4},
        .polarization_density = 1.0,
        .projection = {.proj_id = GKYL_PROJ_FUNC, .func = eval_maxwellian},
        .collisionless = {.type = GKYL_GK_COLLISIONLESS_ES},
        .source =
          {
            .source_id = GKYL_PROJ_SOURCE,
            .num_sources = 1,
            .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = eval_source},
          },
      },
    .field =
      {
        .gkfield_id = GKYL_GK_FIELD_BOLTZMANN,
        .electron_mass = 1.0,
        .electron_charge = -1.0,
        .electron_temp = 1.0,
        .zero_init_field = true,
        .is_static = true,
      },
    .parallelism = {.use_gpu = use_gpu, .cuts = {1}, .comm = comm},
  };
  return inp;
}

static bool
same_on_range(const struct gkyl_array *a, const struct gkyl_array *b, const struct gkyl_range *rng)
{
  struct gkyl_array *a_ho = gkyl_array_new(a->type, a->ncomp, a->size);
  struct gkyl_array *b_ho = gkyl_array_new(b->type, b->ncomp, b->size);
  gkyl_array_copy(a_ho, a);
  gkyl_array_copy(b_ho, b);
  bool ok = true;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, rng);
  while (gkyl_range_iter_next(&iter)) {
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

static void
test_host_io(bool use_gpu)
{
  struct gkyl_comm *comm = gkyl_gyrokinetic_comms_new(false, use_gpu, stderr);
  struct gkyl_gk inp = host_io_inp(comm, use_gpu);

  // New then release, without initial conditions, output or restart.
  gkyl_gyrokinetic_app *app = gkyl_gyrokinetic_app_new(&inp);
  struct gk_species *gks = &app->species[0];
  TEST_CHECK(gks->f_host == (use_gpu ? 0 : gks->f));
  TEST_CHECK(gks->src.source_host == (use_gpu ? 0 : gks->src.source));
  gkyl_gyrokinetic_app_release(app);

  // Initial conditions and two frames.
  app = gkyl_gyrokinetic_app_new(&inp);
  gks = &app->species[0];
  gkyl_gyrokinetic_app_apply_ic(app, 0.0);
  gkyl_gyrokinetic_app_write(app, 0.0, 0);
  struct gkyl_array *f_host = gks->f_host;
  TEST_CHECK(f_host != 0);
  TEST_CHECK(!gkyl_array_is_cu_dev(f_host));
  TEST_CHECK(f_host == gk_species_ensure_f_host(app, gks)); // idempotent
  // The static source was written once; on device its host copy is gone.
  TEST_CHECK(gks->src.source_host == (use_gpu ? 0 : gks->src.source));
  struct gkyl_array *src_host = gk_species_source_ensure_host(app, &gks->src);
  TEST_CHECK(src_host != 0 && src_host == gk_species_source_ensure_host(app, &gks->src));
  gkyl_gyrokinetic_app_write(app, 0.0, 1);
  TEST_CHECK(gks->f_host == f_host);

  // Restart from frame 1: f is read without the host copy.
  gkyl_gyrokinetic_app *app_rs = gkyl_gyrokinetic_app_new(&inp);
  struct gk_species *gks_rs = &app_rs->species[0];
  struct gkyl_app_restart_status rstat = gkyl_gyrokinetic_app_read_from_frame(app_rs, 1);
  TEST_CHECK(rstat.io_status == GKYL_ARRAY_RIO_SUCCESS);
  TEST_CHECK(gks_rs->f_host == (use_gpu ? 0 : gks_rs->f));
  TEST_CHECK(same_on_range(gks->f, gks_rs->f, &gks->local));
  TEST_CHECK(same_on_range(gks->src.source, gks_rs->src.source, &gks->local));
  gkyl_gyrokinetic_app_release(app_rs);

  gkyl_gyrokinetic_app_release(app);
  gkyl_gyrokinetic_comms_release(comm);
}

// The app writes its geometry files unless skip_write_geometry is set, and building the
// geometry with mapc2p_thread_safe gives the same jacobian.
static void
test_skip_write_geometry_ho(void)
{
  struct gkyl_comm *comm = gkyl_gyrokinetic_comms_new(false, false, stderr);
  struct gkyl_gk inp = host_io_inp(comm, false);
  const char *geo_file = "ctest_gk_species_host_io_geo-geo_int_jacobgeo.gkyl";
  snprintf(inp.name, sizeof inp.name, "%s", "ctest_gk_species_host_io_geo");
  remove(geo_file);

  inp.geometry.skip_write_geometry = true;
  gkyl_gyrokinetic_app *app = gkyl_gyrokinetic_app_new(&inp);
  FILE *fp = fopen(geo_file, "r");
  TEST_CHECK(fp == NULL);
  if (fp) {
    fclose(fp);
  }
  struct gkyl_array *jac = gkyl_array_new(
    GKYL_DOUBLE, app->gk_geom->geo_int.jacobgeo->ncomp, app->gk_geom->geo_int.jacobgeo->size
  );
  gkyl_array_copy(jac, app->gk_geom->geo_int.jacobgeo);
  gkyl_gyrokinetic_app_release(app);

  inp.geometry.skip_write_geometry = false;
  inp.geometry.mapc2p_thread_safe = true;
  inp.geometry.mapc2p_num_threads = 3;
  app = gkyl_gyrokinetic_app_new(&inp);
  fp = fopen(geo_file, "r");
  TEST_CHECK(fp != NULL);
  if (fp) {
    fclose(fp);
  }
  const struct gkyl_array *jac_thr = app->gk_geom->geo_int.jacobgeo;
  TEST_CHECK(0 == memcmp(jac->data, jac_thr->data, jac->esznc * jac->size));
  gkyl_gyrokinetic_app_release(app);
  gkyl_array_release(jac);
  remove(geo_file);
  gkyl_gyrokinetic_comms_release(comm);
}

// Remove the legacy geometry files of an app.
static void
remove_geometry_files(const char *name)
{
  char pattern[256];
  snprintf(pattern, sizeof pattern, "%s-geo_*.gkyl", name);
  glob_t g;
  if (0 == glob(pattern, 0, 0, &g)) {
    for (size_t i = 0; i < g.gl_pathc; ++i) {
      remove(g.gl_pathv[i]);
    }
    globfree(&g);
  }
}

// Read the provenance tag stored in a geometry bundle (after magic and four u32s).
static void
bundle_tag_of(const char *fname, char *tag, size_t sz)
{
  tag[0] = '\0';
  FILE *fp = fopen(fname, "rb");
  if (fp) {
    char buf[8 + 16 + 128];
    if (1 == fread(buf, sizeof buf, 1, fp)) {
      snprintf(tag, sz, "%.*s", 127, buf + 24);
    }
    fclose(fp);
  }
}

static bool
same_array(const struct gkyl_array *a, const struct gkyl_array *b)
{
  return a->ncomp == b->ncomp && a->size == b->size &&
         0 == memcmp(a->data, b->data, a->esznc * a->size);
}

// Contents of a file (NULL if missing); *sz gets its size.
static char *
file_bytes(const char *fname, long *sz)
{
  *sz = 0;
  FILE *fp = fopen(fname, "rb");
  if (!fp) {
    return NULL;
  }
  fseek(fp, 0, SEEK_END);
  *sz = ftell(fp);
  fseek(fp, 0, SEEK_SET);
  char *buf = gkyl_malloc(*sz > 0 ? *sz : 1);
  if (*sz > 0 && 1 != fread(buf, *sz, 1, fp)) {
    *sz = 0;
  }
  fclose(fp);
  return buf;
}

// Whether a file has exactly the given contents.
static bool
file_is(const char *fname, const char *ref, long ref_sz)
{
  long sz;
  char *buf = file_bytes(fname, &sz);
  bool same = buf && sz == ref_sz && 0 == memcmp(buf, ref, sz);
  gkyl_free(buf);
  return same;
}

// XOR one byte of a file (offset from its start if >= 0, else from its end).
static void
flip_byte(const char *fname, long offset)
{
  FILE *fp = fopen(fname, "r+b");
  TEST_ASSERT(fp != NULL);
  fseek(fp, offset, offset >= 0 ? SEEK_SET : SEEK_END);
  int c = fgetc(fp);
  fseek(fp, offset, offset >= 0 ? SEEK_SET : SEEK_END);
  fputc(c ^ 0x5a, fp);
  fclose(fp);
}

static bool
file_exists(const char *fname)
{
  FILE *fp = fopen(fname, "rb");
  if (fp) {
    fclose(fp);
  }
  return fp != NULL;
}

// GKYL_GEOMETRY_FROMFILE with a geometry bundle. Without a bundle tag the geometry files
// are read as before and no bundle is written. With one, the bundle is written after
// reading the files; it is rejected (and rewritten) when its provenance tag, its structural
// header (basis) or its content differ; it does not depend on the app name; and, once the
// geometry files are gone, it restores the geometry of the file reader bit for bit.
static void
test_geometry_bundle_ho(void)
{
  struct gkyl_comm *comm = gkyl_gyrokinetic_comms_new(false, false, stderr);
  // The app inputs are large: keep them off the stack.
  struct gkyl_gk *inp = gkyl_malloc(sizeof(struct gkyl_gk));
  struct gkyl_gk *inp_ff = gkyl_malloc(sizeof(struct gkyl_gk));
  struct gkyl_gk *inp_alt = gkyl_malloc(sizeof(struct gkyl_gk));
  *inp = host_io_inp(comm, false);
  const char *name = "ctest_gk_geo_bundle";
  snprintf(inp->name, sizeof inp->name, "%s", name);
  const char *bundle_base = "ctest_gk_geo_bundle_b";
  const char *bundle = "ctest_gk_geo_bundle_b.r0-of-1.gkylgeo";
  remove(bundle);

  // The geometry files.
  gkyl_gyrokinetic_app *app = gkyl_gyrokinetic_app_new(inp);
  gkyl_gyrokinetic_app_release(app);

  // Legacy multi-file read: a bundle file without a tag is ignored (nothing written).
  *inp_ff = *inp;
  inp_ff->geometry.geometry_id = GKYL_GEOMETRY_FROMFILE;
  inp_ff->geometry.skip_write_geometry = true;
  snprintf(inp_ff->geometry.bundle_file, sizeof inp_ff->geometry.bundle_file, "%s", bundle_base);
  gkyl_gyrokinetic_app *app_legacy = gkyl_gyrokinetic_app_new(inp_ff);
  TEST_CHECK(!file_exists(bundle));

  // Reads the files, writes the bundle with its tag.
  snprintf(inp_ff->geometry.bundle_tag, sizeof inp_ff->geometry.bundle_tag, "%s", "tag-A");
  gkyl_gyrokinetic_app *app_files = gkyl_gyrokinetic_app_new(inp_ff);
  char tag[128];
  bundle_tag_of(bundle, tag, sizeof tag);
  TEST_CHECK(0 == strcmp(tag, "tag-A"));
  long ref_sz;
  char *ref = file_bytes(bundle, &ref_sz);
  TEST_ASSERT(ref != NULL && ref_sz > 0);

  // A valid bundle is read, not rewritten.
  app = gkyl_gyrokinetic_app_new(inp_ff);
  TEST_CHECK(file_is(bundle, ref, ref_sz));
  gkyl_gyrokinetic_app_release(app);

  // Another provenance tag: the bundle is not used, and is rewritten with that tag.
  *inp_alt = *inp_ff;
  snprintf(inp_alt->geometry.bundle_tag, sizeof inp_alt->geometry.bundle_tag, "%s", "tag-B");
  app = gkyl_gyrokinetic_app_new(inp_alt);
  gkyl_gyrokinetic_app_release(app);
  bundle_tag_of(bundle, tag, sizeof tag);
  TEST_CHECK(0 == strcmp(tag, "tag-B"));
  app = gkyl_gyrokinetic_app_new(inp_ff); // back to tag-A
  gkyl_gyrokinetic_app_release(app);
  TEST_CHECK(file_is(bundle, ref, ref_sz));

  // A structural mismatch (poly_order in the header: magic, 4 u32, tag, rank, num_ranks,
  // cdim) is rejected and the bundle rewritten.
  flip_byte(bundle, 8 + 4 * 4 + 128 + 3 * 4);
  TEST_CHECK(!file_is(bundle, ref, ref_sz));
  app = gkyl_gyrokinetic_app_new(inp_ff);
  gkyl_gyrokinetic_app_release(app);
  TEST_CHECK(file_is(bundle, ref, ref_sz));

  // Corrupted content (content digest) is rejected and the bundle rewritten.
  flip_byte(bundle, -16);
  TEST_CHECK(!file_is(bundle, ref, ref_sz));
  app = gkyl_gyrokinetic_app_new(inp_ff);
  gkyl_gyrokinetic_app_release(app);
  TEST_CHECK(file_is(bundle, ref, ref_sz));

  // Without the geometry files, the geometry comes from the bundle (or the run would stop).
  remove_geometry_files(name);
  inp_ff->geometry.bundle_required = true;
  gkyl_gyrokinetic_app *app_bundle = gkyl_gyrokinetic_app_new(inp_ff);
  TEST_CHECK(file_is(bundle, ref, ref_sz));
  struct gk_geometry *gf = app_files->gk_geom, *gb = app_bundle->gk_geom;
  struct gk_geometry *gl = app_legacy->gk_geom;
  TEST_CHECK(gf->geometry_id == gb->geometry_id);
  TEST_CHECK(gf->has_dxdz_grad == gb->has_dxdz_grad);
  TEST_CHECK(same_array(gl->geo_int.jacobgeo, gf->geo_int.jacobgeo));
  TEST_CHECK(same_array(gf->geo_corn.mc2p, gb->geo_corn.mc2p));
  TEST_CHECK(same_array(gf->geo_corn.bmag, gb->geo_corn.bmag));
  TEST_CHECK(same_array(gf->geo_int.jacobgeo, gb->geo_int.jacobgeo));
  TEST_CHECK(same_array(gf->geo_int.jacobgeo_ghost, gb->geo_int.jacobgeo_ghost));
  TEST_CHECK(same_array(gf->geo_int.g_ij, gb->geo_int.g_ij));
  TEST_CHECK(same_array(gf->geo_int.bmag, gb->geo_int.bmag));
  TEST_CHECK(same_array(gf->geo_int.B3, gb->geo_int.B3));
  TEST_CHECK(same_array(gf->geo_int.bmag_nodal, gb->geo_int.bmag_nodal)); // populate_nodal
  for (int dir = 0; dir < app_files->cdim; ++dir) {
    TEST_CHECK(same_array(gf->geo_surf[dir].jacobgeo, gb->geo_surf[dir].jacobgeo));
    TEST_CHECK(same_array(gf->geo_surf[dir].normals, gb->geo_surf[dir].normals));
    TEST_CHECK(same_array(gf->geo_surf[dir].jacobgeo_ratio, gb->geo_surf[dir].jacobgeo_ratio));
  }
  TEST_CHECK(app_files->bmag_ref == app_bundle->bmag_ref);

  // The bundle is keyed on its tag, never on the app name: another app name reads it.
  *inp_alt = *inp_ff;
  snprintf(inp_alt->name, sizeof inp_alt->name, "%s", "ctest_gk_geo_bundle_other");
  app = gkyl_gyrokinetic_app_new(inp_alt);
  TEST_CHECK(same_array(gf->geo_int.jacobgeo, app->gk_geom->geo_int.jacobgeo));
  gkyl_gyrokinetic_app_release(app);
  TEST_CHECK(file_is(bundle, ref, ref_sz));

  gkyl_gyrokinetic_app_release(app_bundle);
  gkyl_gyrokinetic_app_release(app_files);
  gkyl_gyrokinetic_app_release(app_legacy);
  remove(bundle);
  gkyl_free(ref);
  gkyl_free(inp);
  gkyl_free(inp_ff);
  gkyl_free(inp_alt);
  gkyl_gyrokinetic_comms_release(comm);
}

// Whether two grids are the same, field by field.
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

// GKYL_GEOMETRY_FROMFILE takes the grid of the geometry files (as the legacy reader sets
// it), also when the input grid differs: the cold read (geometry files, bundle written)
// and the warm one (bundle required) give the same app grid and geometry, those of the
// legacy reader without a bundle.
static void
test_geometry_bundle_file_grid_ho(void)
{
  struct gkyl_comm *comm = gkyl_gyrokinetic_comms_new(false, false, stderr);
  struct gkyl_gk *inp = gkyl_malloc(sizeof(struct gkyl_gk));
  struct gkyl_gk *inp_ff = gkyl_malloc(sizeof(struct gkyl_gk));
  *inp = host_io_inp(comm, false);
  const char *name = "ctest_gk_geo_bundle_grid";
  snprintf(inp->name, sizeof inp->name, "%s", name);
  const char *bundle_base = "ctest_gk_geo_bundle_grid_b";
  const char *bundle = "ctest_gk_geo_bundle_grid_b.r0-of-1.gkylgeo";
  remove(bundle);

  // The geometry files, on [0, 1] with 4 cells.
  gkyl_gyrokinetic_app *app = gkyl_gyrokinetic_app_new(inp);
  gkyl_gyrokinetic_app_release(app);

  // Read them with the input upper bound 2.
  *inp_ff = *inp;
  inp_ff->upper[0] = 2.0;
  inp_ff->geometry.geometry_id = GKYL_GEOMETRY_FROMFILE;
  inp_ff->geometry.skip_write_geometry = true;
  gkyl_gyrokinetic_app *app_legacy = gkyl_gyrokinetic_app_new(inp_ff);

  snprintf(inp_ff->geometry.bundle_file, sizeof inp_ff->geometry.bundle_file, "%s", bundle_base);
  snprintf(inp_ff->geometry.bundle_tag, sizeof inp_ff->geometry.bundle_tag, "%s", "same-tag");
  gkyl_gyrokinetic_app *app_cold = gkyl_gyrokinetic_app_new(inp_ff);
  TEST_CHECK(file_exists(bundle));
  inp_ff->geometry.bundle_required = true;
  gkyl_gyrokinetic_app *app_warm = gkyl_gyrokinetic_app_new(inp_ff);

  TEST_CHECK(app_legacy->grid.upper[0] == 1.0 && app_legacy->grid.dx[0] == 0.25);
  TEST_CHECK(app_cold->grid.upper[0] == 1.0 && app_cold->grid.dx[0] == 0.25);
  TEST_CHECK(app_warm->grid.upper[0] == 1.0 && app_warm->grid.dx[0] == 0.25);
  TEST_MSG(
    "legacy/cold/warm upper %.17g/%.17g/%.17g dx %.17g/%.17g/%.17g", app_legacy->grid.upper[0],
    app_cold->grid.upper[0], app_warm->grid.upper[0], app_legacy->grid.dx[0], app_cold->grid.dx[0],
    app_warm->grid.dx[0]
  );
  TEST_CHECK(same_grid(&app_legacy->grid, &app_cold->grid));
  TEST_CHECK(same_grid(&app_cold->grid, &app_warm->grid));
  TEST_CHECK(app_cold->grid.lower[0] == app_warm->grid.lower[0]);
  TEST_CHECK(app_cold->grid.cells[0] == 4 && app_warm->grid.cells[0] == 4);

  struct gk_geometry *gl = app_legacy->gk_geom, *gc = app_cold->gk_geom, *gw = app_warm->gk_geom;
  TEST_CHECK(same_array(gl->geo_int.jacobgeo, gc->geo_int.jacobgeo));
  TEST_CHECK(same_array(gc->geo_int.jacobgeo, gw->geo_int.jacobgeo));
  TEST_CHECK(same_array(gc->geo_int.bmag, gw->geo_int.bmag));
  TEST_CHECK(same_array(gc->geo_int.g_ij, gw->geo_int.g_ij));
  TEST_CHECK(same_array(gc->geo_corn.mc2p, gw->geo_corn.mc2p));
  TEST_CHECK(same_array(gc->geo_int.bmag_nodal, gw->geo_int.bmag_nodal));
  for (int dir = 0; dir < app_cold->cdim; ++dir) {
    TEST_CHECK(same_array(gc->geo_surf[dir].jacobgeo, gw->geo_surf[dir].jacobgeo));
  }
  TEST_CHECK(app_cold->bmag_ref == app_warm->bmag_ref);

  gkyl_gyrokinetic_app_release(app_warm);
  gkyl_gyrokinetic_app_release(app_cold);
  gkyl_gyrokinetic_app_release(app_legacy);
  remove(bundle);
  remove_geometry_files(name);
  gkyl_free(inp);
  gkyl_free(inp_ff);
  gkyl_gyrokinetic_comms_release(comm);
}

// Host copy of a (host or device) array.
static struct gkyl_array *
host_copy(const struct gkyl_array *arr)
{
  struct gkyl_array *ho = gkyl_array_new(arr->type, arr->ncomp, arr->size);
  gkyl_array_copy(ho, arr);
  return ho;
}

// Whether a (host or device) array is bit for bit the host array ref, ghost cells included.
static bool
same_as_host(const struct gkyl_array *arr, const struct gkyl_array *ref)
{
  struct gkyl_array *ho = host_copy(arr);
  bool same = same_array(ho, ref);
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
    // Cells in the row-major order of the block's own layout.
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &blk);
    while (gkyl_range_iter_next(&iter)) {
      fwrite(gkyl_array_cfetch(f_ho, gkyl_range_idx(&blk, iter.idx)), f_ho->esznc, 1, fp);
    }
  }
  fclose(fp);
}

// A failed read (a valid single-block or multi-block checkpoint shortened by one byte)
// returns an error and leaves the live f of a running app bit for bit as it was, ghost
// cells included; a complete multi-block checkpoint is read.
static void
test_truncated_read(bool use_gpu)
{
  struct gkyl_comm *comm = gkyl_gyrokinetic_comms_new(false, use_gpu, stderr);
  struct gkyl_gk inp = host_io_inp(comm, use_gpu);
  snprintf(inp.name, sizeof inp.name, "%s", "ctest_gk_species_trunc");
  inp.geometry.skip_write_geometry = true;
  gkyl_gyrokinetic_app *app = gkyl_gyrokinetic_app_new(&inp);
  struct gk_species *gks = &app->species[0];
  gkyl_gyrokinetic_app_apply_ic(app, 0.0);

  struct gkyl_array *f0 = host_copy(gks->f);
  long nonzero = 0;
  for (size_t i = 0; i < f0->size * f0->ncomp; ++i) {
    nonzero += ((const double *)f0->data)[i] != 0.0;
  }
  TEST_CHECK(nonzero > 0);

  // Single block (file type 1), as the app writes it.
  gk_species_write_dynamic(app, gks, 0.0, 0);
  struct gkyl_array *f_host = gks->f_host;
  const char *fname = "ctest_gk_species_trunc-ion_0.gkyl";
  truncate_one_byte(fname);
  enum gkyl_array_rio_status status = gk_species_read(app, gks, fname);
  TEST_CHECK(status != GKYL_ARRAY_RIO_SUCCESS);
  TEST_MSG("single block: status %d (%s)", status, gkyl_array_rio_status_msg(status));
  TEST_CHECK(same_as_host(gks->f, f0));
  TEST_MSG("single block: a failed read changed the live f");
  remove(fname);

  // Two blocks (file type 3): complete, it is read; the live f is changed first so that
  // a partial read would show.
  const char *mname = "ctest_gk_species_trunc-ion_mb.gkyl";
  write_two_block_file(&gks->grid, &gks->local, f0, mname);
  gkyl_array_clear(gks->f, 0.0);
  status = gk_species_read(app, gks, mname);
  TEST_CHECK(status == GKYL_ARRAY_RIO_SUCCESS);
  TEST_CHECK(same_on_range(gks->f, f0, &gks->local));
  gkyl_array_scale(gks->f, 3.0);
  struct gkyl_array *f1 = host_copy(gks->f);
  truncate_one_byte(mname);
  status = gk_species_read(app, gks, mname);
  TEST_CHECK(status != GKYL_ARRAY_RIO_SUCCESS);
  TEST_MSG("two blocks: status %d (%s)", status, gkyl_array_rio_status_msg(status));
  TEST_CHECK(same_as_host(gks->f, f1));
  TEST_MSG("two blocks: a failed read changed the live f");
  remove(mname);

  // The reads stage in a temporary: the lazy host copy (allocated by the write) is kept.
  TEST_CHECK(gks->f_host == f_host);

  gkyl_array_release(f1);
  gkyl_array_release(f0);
  gkyl_gyrokinetic_app_release(app);
  gkyl_gyrokinetic_comms_release(comm);
}

static void
test_host_io_ho(void)
{
  test_host_io(false);
}

static void
test_truncated_read_ho(void)
{
  test_truncated_read(false);
}

#ifdef GKYL_HAVE_CUDA
static void
test_host_io_dev(void)
{
  test_host_io(true);
}

static void
test_truncated_read_dev(void)
{
  test_truncated_read(true);
}
#endif

TEST_LIST = {
  {"test_host_io_ho", test_host_io_ho},
  {"test_skip_write_geometry_ho", test_skip_write_geometry_ho},
  {"test_geometry_bundle_ho", test_geometry_bundle_ho},
  {"test_geometry_bundle_file_grid_ho", test_geometry_bundle_file_grid_ho},
  {"test_truncated_read_ho", test_truncated_read_ho},
#ifdef GKYL_HAVE_CUDA
  {"test_host_io_dev", test_host_io_dev},
  {"test_truncated_read_dev", test_truncated_read_dev},
#endif
  {NULL, NULL}
};
