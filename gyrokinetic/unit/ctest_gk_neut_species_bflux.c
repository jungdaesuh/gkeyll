// Does gk_neut_species_bflux_get_flux return the boundary flux of a kinetic neutral species? The
// flux through each boundary is computed into the ghost cells of an rhs array (a subrange of the
// species' local_ext) and stored on a ghost-only range of its own; get_flux copies it out. Oracle:
// the copy, read on the ghost-only range, equals the rhs ghost cells bit for bit, at every
// boundary, on the host and (when built with CUDA) on the device. Before the fix get_flux read the
// stored flux through the local_ext subrange, whose linear indices run past the end of the stored
// flux at both z boundaries of this fixture.
#include <acutest.h>

#include "gkyl_gk_neut_wall_test_priv.h"

static void
check_neut_bflux_get_flux(bool use_gpu)
{
  struct neut_wall_app wall = neut_wall_app_new(false, use_gpu);
  gkyl_gyrokinetic_app *app = wall.app;
  gkyl_gyrokinetic_app_apply_ic(app, 0.0);

  struct gk_neut_species *neut = &app->neut_species[0];
  struct gk_boundary_fluxes *bflux = &neut->bflux;
  TEST_CHECK(bflux->num_boundaries == 2); // The two z boundaries; x is zero flux.

  struct gkyl_array *rhs = neut_wall_array_like(neut->f, neut->f->size);
  gk_neut_species_bflux_rhs(app, bflux, neut->f, rhs);
  struct gkyl_array *rhs_ho = neut_wall_host_copy(rhs);

  for (int b = 0; b < bflux->num_boundaries; ++b) {
    const struct gkyl_range *ghost_r = bflux->boundaries_phase_ghost[b];
    const struct gkyl_range *nosub_r = &bflux->boundaries_phase_ghost_nosub[b];
    struct gkyl_array *out = neut_wall_array_like(neut->f, nosub_r->volume);
    gk_neut_species_bflux_get_flux(
      bflux, bflux->boundaries_dir[b], bflux->boundaries_edge[b], out, nosub_r
    );
    struct gkyl_array *out_ho = neut_wall_host_copy(out);

    long mismatched = 0;
    double max_abs = 0.0;
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, ghost_r);
    while (gkyl_range_iter_next(&iter)) {
      const double *expected = gkyl_array_cfetch(rhs_ho, gkyl_range_idx(ghost_r, iter.idx));
      const double *got = gkyl_array_cfetch(out_ho, gkyl_range_idx(nosub_r, iter.idx));
      mismatched += memcmp(expected, got, rhs_ho->esznc) != 0;
      for (int k = 0; k < rhs_ho->ncomp; ++k) {
        max_abs = fmax(max_abs, fabs(expected[k]));
      }
    }
    TEST_CHECK(mismatched == 0);
    TEST_MSG(
      "boundary %d (dir %d, edge %d): %ld of %ld cells differ from the computed flux", b,
      bflux->boundaries_dir[b], bflux->boundaries_edge[b], mismatched, ghost_r->volume
    );
    TEST_CHECK(max_abs > 0.0); // The neutrals do flow out through this boundary.
    TEST_MSG("boundary %d carries no flux", b);

    gkyl_array_release(out);
    gkyl_array_release(out_ho);
  }

  gkyl_array_release(rhs);
  gkyl_array_release(rhs_ho);
  neut_wall_app_release(&wall);
}

static void
test_neut_bflux_get_flux_ho(void)
{
  check_neut_bflux_get_flux(false);
}

#ifdef GKYL_HAVE_CUDA
static void
test_neut_bflux_get_flux_dev(void)
{
  check_neut_bflux_get_flux(true);
}
#endif

TEST_LIST = {
  {"neut_bflux_get_flux_ho", test_neut_bflux_get_flux_ho},
#ifdef GKYL_HAVE_CUDA
  {"neut_bflux_get_flux_dev", test_neut_bflux_get_flux_dev},
#endif
  {NULL, NULL}
};
