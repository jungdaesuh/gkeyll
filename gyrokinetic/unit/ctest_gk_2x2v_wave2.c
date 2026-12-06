// Wave 2 Track C parity tests:
//   * fused 2x2v p1 gyrokinetic collisionless RHS + CFL GPU kernels vs the stock CPU
//     (host) split path gkyl_gk_collisionless_flux_surf + gkyl_dg_updater_gyrokinetic_advance.

#include <acutest.h>

#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_boundary_flux.h>
#include <gkyl_dg_geom.h>
#include <gkyl_dg_gyrokinetic.h>
#include <gkyl_dg_updater_gyrokinetic.h>
#include <gkyl_gk_collisionless_flux.h>
#include <gkyl_gk_collisionless_fused_2x2v_priv.h>
#include <gkyl_gk_dg_geom.h>
#include <gkyl_gk_geometry.h>
#include <gkyl_gk_geometry_mapc2p.h>
#include <gkyl_position_map.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
#include <gkyl_velocity_map.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#ifdef GKYL_HAVE_CUDA

static uint64_t gk2_rng = 0x9e3779b97f4a7c15ull;

static double
gk2_rand(double lo, double hi)
{
  gk2_rng ^= gk2_rng >> 12;
  gk2_rng ^= gk2_rng << 25;
  gk2_rng ^= gk2_rng >> 27;
  uint64_t r = gk2_rng * 0x2545f4914f6cdd1dull;
  return lo + (hi - lo) * (double)(r >> 11) * 0x1.0p-53;
}

static bool
gk2_is_finite(double x)
{
  uint64_t bits;
  memcpy(&bits, &x, sizeof(bits));
  return ((bits >> 52) & 0x7ff) != 0x7ff;
}

static struct gkyl_array *
gk2_random_array(long ncomp, long size, double lo, double hi)
{
  struct gkyl_array *arr = gkyl_array_new(GKYL_DOUBLE, ncomp, size);
  double *d = arr->data;
  for (long i = 0; i < ncomp * size; ++i) {
    d[i] = gk2_rand(lo, hi);
  }
  return arr;
}

static struct gkyl_array *
gk2_to_device(const struct gkyl_array *arr_ho)
{
  struct gkyl_array *arr = gkyl_array_cu_dev_new(GKYL_DOUBLE, arr_ho->ncomp, arr_ho->size);
  gkyl_array_copy(arr, arr_ho);
  return arr;
}

static struct gkyl_array *
gk2_to_host(const struct gkyl_array *arr)
{
  struct gkyl_array *arr_ho = gkyl_array_new(GKYL_DOUBLE, arr->ncomp, arr->size);
  gkyl_array_copy(arr_ho, arr);
  return arr_ho;
}

static void
gk2_check_cuda(void)
{
  checkCuda(cudaGetLastError());
  checkCuda(cudaDeviceSynchronize());
}

struct gk2_err {
  double rel_l2;
  double max_abs;
  bool all_finite;
};

static struct gk2_err
gk2_compare_range(
  const struct gkyl_array *actual_dev, const struct gkyl_array *ref_rng, const struct gkyl_range *rng
)
{
  struct gkyl_array *a_ho = gk2_to_host(actual_dev);
  const struct gkyl_array *r = ref_rng;
  long ncomp = a_ho->ncomp;
  double diff_sq = 0.0, ref_sq = 0.0, max_abs = 0.0;
  bool finite = true;

  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, rng);
  while (gkyl_range_iter_next(&it)) {
    long loc = gkyl_range_idx(rng, it.idx);
    const double *a = gkyl_array_cfetch(a_ho, loc);
    const double *b = gkyl_array_cfetch(r, loc);
    for (long k = 0; k < ncomp; ++k) {
      double d = a[k] - b[k];
      finite = finite && gk2_is_finite(a[k]) && gk2_is_finite(b[k]) && gk2_is_finite(d);
      if (finite) {
        diff_sq += d * d;
        ref_sq += b[k] * b[k];
        max_abs = fmax(max_abs, fabs(d));
      }
    }
  }
  gkyl_array_release(a_ho);

  struct gk2_err out;
  out.all_finite = finite;
  out.max_abs = finite ? max_abs : DBL_MAX;
  if (!finite) {
    out.rel_l2 = DBL_MAX;
  } else if (ref_sq == 0.0) {
    out.rel_l2 = (diff_sq == 0.0) ? 0.0 : DBL_MAX;
  } else {
    out.rel_l2 = sqrt(diff_sq / ref_sq);
  }
  return out;
}

static long
gk2_count_diff_outside_range(
  const struct gkyl_array *actual_dev, const struct gkyl_array *init_ho,
  const struct gkyl_range *ext_rng, const struct gkyl_range *inner_rng
)
{
  struct gkyl_array *a_ho = gk2_to_host(actual_dev);
  long ncomp = a_ho->ncomp;
  long ndiff = 0;
  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, ext_rng);
  while (gkyl_range_iter_next(&it)) {
    bool inside = true;
    for (int d = 0; d < inner_rng->ndim; ++d) {
      if (it.idx[d] < inner_rng->lower[d] || it.idx[d] > inner_rng->upper[d]) {
        inside = false;
        break;
      }
    }
    if (inside) {
      continue;
    }
    long loc = gkyl_range_idx(ext_rng, it.idx);
    const double *a = gkyl_array_cfetch(a_ho, loc);
    const double *b = gkyl_array_cfetch(init_ho, loc);
    for (long k = 0; k < ncomp; ++k) {
      ndiff += (memcmp(&a[k], &b[k], sizeof(double)) != 0);
    }
  }
  gkyl_array_release(a_ho);
  return ndiff;
}

// ---- 2x2v geometry helpers. For world_dim=2 the second conf coordinate is xc[2] (the
// alpha direction xc[1] is held at its mid-plane value), following rt_gk_slab_2x2v_p1. ----

static void
gk2_mapc2p_straight(double t, const double *GKYL_RESTRICT xc, double *GKYL_RESTRICT xp, void *ctx)
{
  xp[0] = xc[0];
  xp[1] = xc[1];
  xp[2] = xc[2];
}

static void
gk2_bfield_straight(double t, const double *GKYL_RESTRICT xc, double *GKYL_RESTRICT fout, void *ctx)
{
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = 1.0;
}

static void
gk2_mapc2p_sheared(double t, const double *GKYL_RESTRICT xc, double *GKYL_RESTRICT xp, void *ctx)
{
  double c = cos(0.3 * xc[2]), s = sin(0.3 * xc[2]);
  xp[0] = xc[0] * c - xc[1] * s;
  xp[1] = xc[0] * s + xc[1] * c;
  xp[2] = xc[2];
}

static void
gk2_bfield_sheared(double t, const double *GKYL_RESTRICT xc, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xc[0], phi = 0.3 * xc[2];
  double e3[3] = {-0.3 * x * sin(phi), 0.3 * x * cos(phi), 1.0};
  double e3_norm = sqrt(e3[0] * e3[0] + e3[1] * e3[1] + e3[2] * e3[2]);
  for (int i = 0; i < 3; ++i) {
    fout[i] = (1.0 + 0.1 * x) * e3[i] / e3_norm;
  }
}

static void
gk2_vel_map_quad(double t, const double *vc, double *GKYL_RESTRICT vp, void *ctx)
{
  vp[0] = (vc[0] < 0.0 ? -2.0 : 2.0) * vc[0] * vc[0];
  vp[1] = 1.5 * vc[1] * vc[1];
}

struct gk2_setup {
  struct gkyl_rect_grid conf_grid, phase_grid, vel_grid;
  struct gkyl_range conf_local, conf_local_ext, phase_local, phase_local_ext, vel_local,
    vel_local_ext;
  struct gkyl_basis conf_basis, phase_basis;
  struct gkyl_position_map *pmap;
  struct gk_geometry *gk_geom_ho, *gk_geom;
  struct gkyl_dg_geom *dg_geom_ho, *dg_geom;
  struct gkyl_gk_dg_geom *gk_dg_geom_ho, *gk_dg_geom;
  struct gkyl_velocity_map *vel_map_ho, *vel_map;
  long flux_surf_ncomp;
};

static void
gk2_setup_init(struct gk2_setup *s, const int cells[4], bool mapped_vel, bool sheared)
{
  const int cdim = 2, vdim = 2, pdim = 4;
  int ghost[] = {1, 1, 0, 0};
  double lower[] = {0.5, -0.5, -1.0, 0.0};
  double upper[] = {1.0, 0.5, 1.0, 1.0};

  gkyl_rect_grid_init(&s->conf_grid, cdim, lower, upper, cells);
  gkyl_create_grid_ranges(&s->conf_grid, ghost, &s->conf_local_ext, &s->conf_local);
  gkyl_rect_grid_init(&s->phase_grid, pdim, lower, upper, cells);
  gkyl_create_grid_ranges(&s->phase_grid, ghost, &s->phase_local_ext, &s->phase_local);
  int vel_ghost[] = {0, 0};
  gkyl_rect_grid_init(&s->vel_grid, vdim, &lower[cdim], &upper[cdim], &cells[cdim]);
  gkyl_create_grid_ranges(&s->vel_grid, vel_ghost, &s->vel_local_ext, &s->vel_local);

  gkyl_cart_modal_serendip(&s->conf_basis, cdim, 1);
  gkyl_cart_modal_gkhybrid(&s->phase_basis, cdim, vdim);

  s->pmap = gkyl_position_map_null_new();
  struct gkyl_gk_geometry_inp geometry_inp = {
    .geometry_id = GKYL_GEOMETRY_MAPC2P,
    .world = {0.0, 0.0, 0.0},
    .mapc2p = sheared ? gk2_mapc2p_sheared : gk2_mapc2p_straight,
    .bfield_func = sheared ? gk2_bfield_sheared : gk2_bfield_straight,
    .position_map = s->pmap,
    .grid = s->conf_grid,
    .local = s->conf_local,
    .local_ext = s->conf_local_ext,
    .global = s->conf_local,
    .global_ext = s->conf_local_ext,
    .basis = s->conf_basis,
  };
  // For cdim<3 the geometry lives on a 3D grid augmented with a thin alpha direction.
  geometry_inp.geo_grid = gkyl_gk_geometry_augment_grid(s->conf_grid, geometry_inp);
  gkyl_cart_modal_serendip(&geometry_inp.geo_basis, 3, 1);
  int geo_ghost[] = {1, 1, 1};
  gkyl_create_grid_ranges(
    &geometry_inp.geo_grid, geo_ghost, &geometry_inp.geo_global_ext, &geometry_inp.geo_global
  );
  memcpy(&geometry_inp.geo_local, &geometry_inp.geo_global, sizeof(struct gkyl_range));
  memcpy(&geometry_inp.geo_local_ext, &geometry_inp.geo_global_ext, sizeof(struct gkyl_range));
  struct gk_geometry *gk_geom_3d = gkyl_gk_geometry_mapc2p_new(&geometry_inp);
  s->gk_geom_ho = gkyl_gk_geometry_deflate(gk_geom_3d, &geometry_inp);
  gkyl_gk_geometry_release(gk_geom_3d);
  s->gk_geom = gkyl_gk_geometry_new(s->gk_geom_ho, &geometry_inp, true);

  const struct gkyl_dg_geom_inp dg_geom_inp = {
    .grid = &s->conf_grid,
    .range = &s->conf_local_ext,
    .nquad = 2,
  };
  const struct gkyl_gk_dg_geom_inp gk_dg_geom_inp = {
    .grid = &s->conf_grid,
    .range = &s->conf_local_ext,
    .nquad = 2,
  };
  s->dg_geom_ho = gkyl_dg_geom_new(&dg_geom_inp);
  s->gk_dg_geom_ho = gkyl_gk_dg_geom_new(&gk_dg_geom_inp);
  gkyl_gk_dg_geom_populate_vol(s->dg_geom_ho, s->gk_dg_geom_ho, s->gk_geom_ho);
  gkyl_gk_dg_geom_populate_surf(s->dg_geom_ho, s->gk_dg_geom_ho, s->gk_geom_ho);
  s->dg_geom = gkyl_dg_geom_new_from_host(&dg_geom_inp, s->dg_geom_ho, true);
  s->gk_dg_geom = gkyl_gk_dg_geom_new_from_host(&gk_dg_geom_inp, s->gk_dg_geom_ho, true);

  struct gkyl_mapc2p_inp vel_c2p = {};
  if (mapped_vel) {
    vel_c2p.mapping = gk2_vel_map_quad;
  }
  s->vel_map_ho = gkyl_velocity_map_new(
    vel_c2p, s->phase_grid, s->vel_grid, s->phase_local, s->phase_local_ext, s->vel_local,
    s->vel_local_ext, false
  );
  s->vel_map = gkyl_velocity_map_new(
    vel_c2p, s->phase_grid, s->vel_grid, s->phase_local, s->phase_local_ext, s->vel_local,
    s->vel_local_ext, true
  );

  // flux_surf size exactly as in gk_species_collisionless_init.
  struct gkyl_basis surf_basis, surf_vpar_basis;
  gkyl_cart_modal_serendip(&surf_vpar_basis, pdim - 1, 1);
  gkyl_cart_modal_gkhybrid(&surf_basis, cdim - 1, vdim);
  s->flux_surf_ncomp = cdim * surf_basis.num_basis + surf_vpar_basis.num_basis;
}

static void
gk2_setup_release(struct gk2_setup *s)
{
  gkyl_velocity_map_release(s->vel_map);
  gkyl_velocity_map_release(s->vel_map_ho);
  gkyl_gk_dg_geom_release(s->gk_dg_geom);
  gkyl_gk_dg_geom_release(s->gk_dg_geom_ho);
  gkyl_dg_geom_release(s->dg_geom);
  gkyl_dg_geom_release(s->dg_geom_ho);
  gkyl_gk_geometry_release(s->gk_geom);
  gkyl_gk_geometry_release(s->gk_geom_ho);
  gkyl_position_map_release(s->pmap);
}

// Compare the fused 2x2v GPU advance against the stock CPU path on the same inputs.
static void
gk2_run_fused_vs_cpu(
  const char *label, const int cells[4], bool mapped_vel, bool sheared,
  const bool zero_flux_lo[2], const bool zero_flux_up[2], bool overwrite_rhs,
  bool overwrite_cfl, double scale_fac
)
{
  gk2_rng = 0x9e3779b97f4a7c15ull;
  struct gk2_setup s;
  gk2_setup_init(&s, cells, mapped_vel, sheared);

  const double charge = -1.25, mass = 0.6;
  struct gkyl_array *fin_ho =
    gk2_random_array(s.phase_basis.num_basis, s.phase_local_ext.volume, -1.0, 1.0);
  struct gkyl_array *phi_ho =
    gk2_random_array(s.conf_basis.num_basis, s.conf_local_ext.volume, -0.5, 0.5);
  struct gkyl_array *rhs0_ho =
    gk2_random_array(s.phase_basis.num_basis, s.phase_local_ext.volume, -1.0, 1.0);
  struct gkyl_array *cfl0_ho = gk2_random_array(1, s.phase_local_ext.volume, 0.1, 1.0);

  struct gkyl_array *fin_dev = gk2_to_device(fin_ho);
  struct gkyl_array *phi_dev = gk2_to_device(phi_ho);

  // ---- CPU reference: stock collisionless flux + DG updater on host arrays. ----
  enum gkyl_gyrokinetic_bc_type bctype_conf[2 * GKYL_MAX_CDIM];
  for (int i = 0; i < 2 * GKYL_MAX_CDIM; ++i) {
    bctype_conf[i] = GKYL_BC_GK_SPECIES_ABSORB;
  }
  bool is_zf[2 * GKYL_MAX_DIM] = {false};
  for (int d = 0; d < 2; ++d) {
    is_zf[d] = zero_flux_lo[d];
    is_zf[d + 4] = zero_flux_up[d];
  }

  struct gkyl_array *flux_ho =
    gkyl_array_new(GKYL_DOUBLE, s.flux_surf_ncomp, s.phase_local_ext.volume);
  struct gkyl_array *rhs_ref = gkyl_array_new(
    GKYL_DOUBLE, s.phase_basis.num_basis, s.phase_local_ext.volume
  );
  struct gkyl_array *cfl_ref =
    gkyl_array_new(GKYL_DOUBLE, 1, s.phase_local_ext.volume);
  struct gkyl_array *rhs_inc = gkyl_array_new(
    GKYL_DOUBLE, s.phase_basis.num_basis, s.phase_local_ext.volume
  );
  struct gkyl_array *cfl_inc =
    gkyl_array_new(GKYL_DOUBLE, 1, s.phase_local_ext.volume);
  gkyl_array_set(rhs_ref, 1.0, rhs0_ho);
  gkyl_array_set(cfl_ref, 1.0, cfl0_ho);
  gkyl_array_clear(flux_ho, 0.0);
  gkyl_array_clear(rhs_inc, 0.0);
  gkyl_array_clear(cfl_inc, 0.0);

  struct gkyl_gk_collisionless_flux *flux_op = gkyl_gk_collisionless_flux_new(
    &s.phase_grid, &s.conf_basis, &s.phase_basis, charge, mass, GKYL_GK_COLLISIONLESS_ES,
    s.gk_geom_ho, s.dg_geom_ho, s.gk_dg_geom_ho, s.vel_map_ho, bctype_conf, false
  );
  struct gkyl_dg_gyrokinetic_auxfields aux_ho = {
    .flux_surf = flux_ho,
    .phi = phi_ho,
    .apar = phi_ho,
    .apardot = phi_ho,
  };
  struct gkyl_dg_updater_gyrokinetic *slvr = gkyl_dg_updater_gyrokinetic_new(
    &s.phase_grid, &s.conf_basis, &s.phase_basis, &s.conf_local, &s.phase_local, is_zf, charge,
    mass, GKYL_GK_COLLISIONLESS_ES, s.gk_geom_ho, s.vel_map_ho, &aux_ho, false
  );

  if (scale_fac == 1.0) {
    if (overwrite_rhs) {
      gkyl_array_clear_range(rhs_ref, 0.0, &s.phase_local);
    }
    if (overwrite_cfl) {
      gkyl_array_clear_range(cfl_ref, 0.0, &s.phase_local);
    }
    gkyl_gk_collisionless_flux_surf(
      flux_op, &s.conf_local, &s.phase_local, &s.conf_local_ext, &s.phase_local_ext, phi_ho, fin_ho,
      flux_ho, cfl_ref
    );
    gkyl_dg_updater_gyrokinetic_advance(slvr, &s.phase_local, fin_ho, cfl_ref, rhs_ref);
  } else {
    // Non-unit scale_fac: compute unscaled increment from zero, scale, then overwrite or accumulate.
    gkyl_gk_collisionless_flux_surf(
      flux_op, &s.conf_local, &s.phase_local, &s.conf_local_ext, &s.phase_local_ext, phi_ho, fin_ho,
      flux_ho, cfl_inc
    );
    gkyl_dg_updater_gyrokinetic_advance(slvr, &s.phase_local, fin_ho, cfl_inc, rhs_inc);
    if (overwrite_rhs) {
      gkyl_array_set_range(rhs_ref, scale_fac, rhs_inc, &s.phase_local);
    } else {
      gkyl_array_accumulate_range(rhs_ref, scale_fac, rhs_inc, &s.phase_local);
    }
    if (overwrite_cfl) {
      gkyl_array_set_range(cfl_ref, scale_fac, cfl_inc, &s.phase_local);
    } else {
      gkyl_array_accumulate_range(cfl_ref, scale_fac, cfl_inc, &s.phase_local);
    }
  }

  // ---- Fused GPU path. ----
  struct gkyl_array *rhs_fused = gk2_to_device(rhs0_ho);
  struct gkyl_array *cfl_fused = gk2_to_device(cfl0_ho);
  struct gkyl_gk_collisionless_fused_2x2v_inp inp = {
    .phase_grid = s.phase_grid,
    .conf_range = s.conf_local,
    .phase_range = s.phase_local,
    .conf_ext_range = s.conf_local_ext,
    .phase_ext_range = s.phase_local_ext,
    .charge = charge,
    .mass = mass,
    .scale_fac = scale_fac,
    .collless_type = GKYL_GK_COLLISIONLESS_ES,
    .overwrite_rhs = overwrite_rhs,
    .overwrite_cflrate = overwrite_cfl,
    .gk_geom = s.gk_geom,
    .dg_geom = s.dg_geom,
    .gk_dg_geom = s.gk_dg_geom,
    .vel_map = s.vel_map,
  };
  for (int d = 0; d < 2; ++d) {
    inp.zero_flux_lo[d] = zero_flux_lo[d];
    inp.zero_flux_up[d] = zero_flux_up[d];
  }
  gkyl_gk_collisionless_fused_2x2v_advance_cu(&inp, phi_dev, fin_dev, cfl_fused, rhs_fused);
  gk2_check_cuda();

  struct gk2_err rhs_err = gk2_compare_range(rhs_fused, rhs_ref, &s.phase_local);
  struct gk2_err cfl_err = gk2_compare_range(cfl_fused, cfl_ref, &s.phase_local);
  long rhs_ghost_diffs =
    gk2_count_diff_outside_range(rhs_fused, rhs0_ho, &s.phase_local_ext, &s.phase_local);
  long cfl_ghost_diffs =
    gk2_count_diff_outside_range(cfl_fused, cfl0_ho, &s.phase_local_ext, &s.phase_local);

  printf(
    "\n  [%s] rhs rel_l2=%.2e max_abs=%.2e | cfl rel_l2=%.2e | ghost_diffs=(%ld,%ld)", label,
    rhs_err.rel_l2, rhs_err.max_abs, cfl_err.rel_l2, rhs_ghost_diffs, cfl_ghost_diffs
  );

  TEST_CHECK(rhs_err.all_finite && rhs_err.rel_l2 < 1e-11);
  TEST_MSG("[%s] rhs rel_l2=%g max_abs=%g", label, rhs_err.rel_l2, rhs_err.max_abs);
  TEST_CHECK(cfl_err.all_finite && cfl_err.rel_l2 < 1e-11);
  TEST_MSG("[%s] cfl rel_l2=%g", label, cfl_err.rel_l2);
  TEST_CHECK(rhs_ghost_diffs == 0 && cfl_ghost_diffs == 0);
  TEST_MSG("[%s] ghost cells modified: rhs=%ld cfl=%ld", label, rhs_ghost_diffs, cfl_ghost_diffs);

  gkyl_dg_updater_gyrokinetic_release(slvr);
  gkyl_gk_collisionless_flux_release(flux_op);
  gkyl_array_release(flux_ho);
  gkyl_array_release(rhs_inc);
  gkyl_array_release(cfl_inc);
  gkyl_array_release(rhs_ref);
  gkyl_array_release(cfl_ref);
  gkyl_array_release(rhs_fused);
  gkyl_array_release(cfl_fused);
  gkyl_array_release(fin_dev);
  gkyl_array_release(phi_dev);
  gkyl_array_release(fin_ho);
  gkyl_array_release(phi_ho);
  gkyl_array_release(rhs0_ho);
  gkyl_array_release(cfl0_ho);
  gk2_setup_release(&s);
}

static void
test_fused_2x2v_cpu_parity(void)
{
  const bool no_zf[2] = {false, false};
  const bool zf_x[2] = {true, true};
  const bool zf_mix_lo[2] = {true, false};
  const bool zf_mix_up[2] = {false, true};

  const int cells_std[4] = {3, 4, 6, 4};
  // Multi-velocity-tile case (13*7 = 91 > 64 threads) exercises blockIdx.z > 0 and partial tile.
  const int cells_multitile[4] = {2, 3, 13, 7};

  gk2_run_fused_vs_cpu(
    "ES_straight_ow", cells_std, false, false, no_zf, no_zf, true, true, 1.0
  );
  gk2_run_fused_vs_cpu(
    "ES_straight_accum", cells_std, false, false, no_zf, no_zf, false, false, 1.0
  );
  gk2_run_fused_vs_cpu(
    "ES_straight_scale2_ow", cells_std, false, false, no_zf, no_zf, true, true, 2.0
  );
  gk2_run_fused_vs_cpu(
    "ES_straight_scale2_accum", cells_std, false, false, no_zf, no_zf, false, false, 2.0
  );
  gk2_run_fused_vs_cpu(
    "ES_sheared_scale07_accum", cells_std, true, true, no_zf, no_zf, false, false, 0.7
  );
  gk2_run_fused_vs_cpu(
    "ES_sheared_multitile_91", cells_multitile, true, true, no_zf, no_zf, true, false, 1.0
  );
  gk2_run_fused_vs_cpu(
    "ES_sheared_zf_x", cells_std, true, true, zf_x, zf_x, true, true, 1.0
  );
  gk2_run_fused_vs_cpu(
    "ES_straight_zf_mix", cells_std, false, false, zf_mix_lo, zf_mix_up, false, true, 1.0
  );
  // 1-cell-thick conf directions with single-sided zero flux (MPI-slab-like boundaries).
  const int cells_slab[4] = {1, 2, 5, 4};
  gk2_run_fused_vs_cpu(
    "ES_slab_zf_lower_x", cells_slab, false, false, zf_mix_lo, zf_mix_up, true, true, 1.0
  );
}

// Verify shifted MPI-style sub-range (lower > 1, upper < cells -> phys_upper == false).
static void
test_fused_2x2v_subrange(void)
{
  gk2_rng = 0x517cc1b727220a95ull;
  const int cells[4] = {4, 5, 6, 4};
  struct gk2_setup s;
  gk2_setup_init(&s, cells, true, true);

  int cl[2] = {2, 2}, cu[2] = {3, 4};
  int pl[4] = {2, 2, 1, 1}, pu[4] = {3, 4, 6, 4};
  struct gkyl_range conf_sub, phase_sub;
  gkyl_sub_range_init(&conf_sub, &s.conf_local_ext, cl, cu);
  gkyl_sub_range_init(&phase_sub, &s.phase_local_ext, pl, pu);

  const double charge = -1.1, mass = 0.75;
  struct gkyl_array *fin_ho = gk2_random_array(24, s.phase_local_ext.volume, -1.0, 1.0);
  struct gkyl_array *phi_ho = gk2_random_array(4, s.conf_local_ext.volume, -0.5, 0.5);
  struct gkyl_array *rhs0_ho = gk2_random_array(24, s.phase_local_ext.volume, -0.8, 0.8);
  struct gkyl_array *cfl0_ho = gk2_random_array(1, s.phase_local_ext.volume, 0.1, 0.9);
  struct gkyl_array *fin_dev = gk2_to_device(fin_ho);
  struct gkyl_array *phi_dev = gk2_to_device(phi_ho);

  enum gkyl_gyrokinetic_bc_type bctype_conf[2 * GKYL_MAX_CDIM];
  for (int i = 0; i < 2 * GKYL_MAX_CDIM; ++i) {
    bctype_conf[i] = GKYL_BC_GK_SPECIES_ABSORB;
  }
  bool is_zf[2 * GKYL_MAX_DIM] = {false};

  struct gkyl_array *flux_ho =
    gkyl_array_new(GKYL_DOUBLE, s.flux_surf_ncomp, s.phase_local_ext.volume);
  struct gkyl_array *rhs_ref = gkyl_array_new(GKYL_DOUBLE, 24, s.phase_local_ext.volume);
  struct gkyl_array *cfl_ref = gkyl_array_new(GKYL_DOUBLE, 1, s.phase_local_ext.volume);
  gkyl_array_set(rhs_ref, 1.0, rhs0_ho);
  gkyl_array_set(cfl_ref, 1.0, cfl0_ho);
  gkyl_array_clear(flux_ho, 0.0);
  gkyl_array_clear_range(rhs_ref, 0.0, &phase_sub);
  gkyl_array_clear_range(cfl_ref, 0.0, &phase_sub);

  struct gkyl_gk_collisionless_flux *flux_op = gkyl_gk_collisionless_flux_new(
    &s.phase_grid, &s.conf_basis, &s.phase_basis, charge, mass, GKYL_GK_COLLISIONLESS_ES,
    s.gk_geom_ho, s.dg_geom_ho, s.gk_dg_geom_ho, s.vel_map_ho, bctype_conf, false
  );
  gkyl_gk_collisionless_flux_surf(
    flux_op, &conf_sub, &phase_sub, &s.conf_local_ext, &s.phase_local_ext, phi_ho, fin_ho, flux_ho,
    cfl_ref
  );
  struct gkyl_dg_gyrokinetic_auxfields aux_ho = {
    .flux_surf = flux_ho,
    .phi = phi_ho,
    .apar = phi_ho,
    .apardot = phi_ho,
  };
  struct gkyl_dg_updater_gyrokinetic *slvr = gkyl_dg_updater_gyrokinetic_new(
    &s.phase_grid, &s.conf_basis, &s.phase_basis, &conf_sub, &phase_sub, is_zf, charge, mass,
    GKYL_GK_COLLISIONLESS_ES, s.gk_geom_ho, s.vel_map_ho, &aux_ho, false
  );
  gkyl_dg_updater_gyrokinetic_advance(slvr, &phase_sub, fin_ho, cfl_ref, rhs_ref);

  struct gkyl_array *rhs_fused = gk2_to_device(rhs0_ho);
  struct gkyl_array *cfl_fused = gk2_to_device(cfl0_ho);
  struct gkyl_gk_collisionless_fused_2x2v_inp inp = {
    .phase_grid = s.phase_grid,
    .conf_range = conf_sub,
    .phase_range = phase_sub,
    .conf_ext_range = s.conf_local_ext,
    .phase_ext_range = s.phase_local_ext,
    .charge = charge,
    .mass = mass,
    .scale_fac = 1.0,
    .collless_type = GKYL_GK_COLLISIONLESS_ES,
    .overwrite_rhs = true,
    .overwrite_cflrate = true,
    .gk_geom = s.gk_geom,
    .dg_geom = s.dg_geom,
    .gk_dg_geom = s.gk_dg_geom,
    .vel_map = s.vel_map,
  };
  gkyl_gk_collisionless_fused_2x2v_advance_cu(&inp, phi_dev, fin_dev, cfl_fused, rhs_fused);
  gk2_check_cuda();

  struct gk2_err er = gk2_compare_range(rhs_fused, rhs_ref, &phase_sub);
  struct gk2_err ec = gk2_compare_range(cfl_fused, cfl_ref, &phase_sub);
  long out_r = gk2_count_diff_outside_range(rhs_fused, rhs0_ho, &s.phase_local_ext, &phase_sub);
  long out_c = gk2_count_diff_outside_range(cfl_fused, cfl0_ho, &s.phase_local_ext, &phase_sub);
  printf(
    "\n  [ES_subrange_nonphys] rhs rel_l2=%.2e | cfl rel_l2=%.2e | out=(%ld,%ld)",
    er.rel_l2, ec.rel_l2, out_r, out_c
  );
  TEST_CHECK(er.all_finite && er.rel_l2 < 1e-11);
  TEST_CHECK(ec.all_finite && ec.rel_l2 < 1e-11);
  TEST_CHECK(out_r == 0 && out_c == 0);

  gkyl_dg_updater_gyrokinetic_release(slvr);
  gkyl_gk_collisionless_flux_release(flux_op);
  gkyl_array_release(flux_ho);
  gkyl_array_release(rhs_ref);
  gkyl_array_release(cfl_ref);
  gkyl_array_release(rhs_fused);
  gkyl_array_release(cfl_fused);
  gkyl_array_release(fin_dev);
  gkyl_array_release(phi_dev);
  gkyl_array_release(fin_ho);
  gkyl_array_release(phi_ho);
  gkyl_array_release(rhs0_ho);
  gkyl_array_release(cfl0_ho);
  gk2_setup_release(&s);
}

// Compare gkyl_gk_collisionless_fused_2x2v_bflux_cu against stock gkyl_boundary_flux_advance
// across all 4 boundaries (x/y, lower/upper) and Cases 1-3 (incl. fin==rhs & fin_ghost_uses_nosub).
static void
gk2_run_bflux_suite(bool sheared)
{
  gk2_rng = sheared ? 0x123456789abcdef0ull : 0xfedcba9876543210ull;
  const int cells[4] = {3, 4, 10, 7}; // nvel = 70 > 64 -> exercises multi-tile bflux too
  const int ghost_w[4] = {1, 1, 0, 0};
  struct gk2_setup s;
  gk2_setup_init(&s, cells, sheared, sheared);

  const double charge = -1.25, mass = 0.6;
  struct gkyl_array *fin_ho = gk2_random_array(24, s.phase_local_ext.volume, -1.0, 1.0);
  struct gkyl_array *phi_ho = gk2_random_array(4, s.conf_local_ext.volume, -0.5, 0.5);
  struct gkyl_array *pre_ho = gk2_random_array(24, s.phase_local_ext.volume, -0.8, 0.8);
  struct gkyl_array *fin_dev = gk2_to_device(fin_ho);
  struct gkyl_array *phi_dev = gk2_to_device(phi_ho);

  enum gkyl_gyrokinetic_bc_type bctype_conf[2 * GKYL_MAX_CDIM];
  for (int i = 0; i < 2 * GKYL_MAX_CDIM; ++i) {
    bctype_conf[i] = GKYL_BC_GK_SPECIES_ABSORB;
  }
  bool is_zf[2 * GKYL_MAX_DIM] = {false};

  struct gkyl_array *flux_surf_dev =
    gkyl_array_cu_dev_new(GKYL_DOUBLE, s.flux_surf_ncomp, s.phase_local_ext.volume);
  struct gkyl_array *cfl_dev = gkyl_array_cu_dev_new(GKYL_DOUBLE, 1, s.phase_local_ext.volume);
  gkyl_array_clear(flux_surf_dev, 0.0);
  gkyl_array_clear(cfl_dev, 0.0);

  struct gkyl_gk_collisionless_flux *flux_op = gkyl_gk_collisionless_flux_new(
    &s.phase_grid, &s.conf_basis, &s.phase_basis, charge, mass, GKYL_GK_COLLISIONLESS_ES,
    s.gk_geom, s.dg_geom, s.gk_dg_geom, s.vel_map, bctype_conf, true
  );
  gkyl_gk_collisionless_flux_surf(
    flux_op, &s.conf_local, &s.phase_local, &s.conf_local_ext, &s.phase_local_ext, phi_dev, fin_dev,
    flux_surf_dev, cfl_dev
  );
  struct gkyl_dg_gyrokinetic_auxfields aux = {
    .flux_surf = flux_surf_dev,
    .phi = phi_dev,
    .apar = phi_dev,
    .apardot = phi_dev,
  };
  struct gkyl_dg_updater_gyrokinetic *slvr = gkyl_dg_updater_gyrokinetic_new(
    &s.phase_grid, &s.conf_basis, &s.phase_basis, &s.conf_local, &s.phase_local, is_zf, charge,
    mass, GKYL_GK_COLLISIONLESS_ES, s.gk_geom, s.vel_map, &aux, true
  );
  const struct gkyl_dg_eqn *eqns[1] = {gkyl_dg_updater_gyrokinetic_acquire_eqn(slvr)};

  for (int dir = 0; dir < 2; ++dir) {
    for (int e = 0; e < 2; ++e) {
      enum gkyl_edge_loc edge = (e == 0) ? GKYL_LOWER_EDGE : GKYL_UPPER_EDGE;
      struct gkyl_range skin_r, ghost_r, ghost_nosub_r;
      gkyl_skin_ghost_ranges(&skin_r, &ghost_r, dir, edge, &s.phase_local_ext, ghost_w);
      gkyl_range_init(&ghost_nosub_r, 4, ghost_r.lower, ghost_r.upper);

      gkyl_boundary_flux *bf =
        gkyl_boundary_flux_new(dir, edge, &s.phase_grid, &skin_r, &ghost_r, 1, eqns, true);
      struct gkyl_array *rhs_ref =
        gkyl_array_cu_dev_new(GKYL_DOUBLE, 24, s.phase_local_ext.volume);
      struct gkyl_array *flux_ref = gkyl_array_cu_dev_new(GKYL_DOUBLE, 24, ghost_nosub_r.volume);
      gkyl_array_clear(rhs_ref, 0.0);
      gkyl_boundary_flux_advance(bf, fin_dev, rhs_ref);
      gkyl_array_copy_range_to_range(flux_ref, rhs_ref, &ghost_nosub_r, &ghost_r);
      gk2_check_cuda();

      struct gkyl_array *rhs_ref_ho = gkyl_array_new(GKYL_DOUBLE, 24, s.phase_local_ext.volume);
      struct gkyl_array *flux_ref_ho = gkyl_array_new(GKYL_DOUBLE, 24, ghost_nosub_r.volume);
      gkyl_array_copy(rhs_ref_ho, rhs_ref);
      gkyl_array_copy(flux_ref_ho, flux_ref);

      struct gkyl_gk_collisionless_fused_2x2v_bflux_inp binp = {
        .phase_grid = s.phase_grid,
        .conf_range = s.conf_local,
        .conf_ext_range = s.conf_local_ext,
        .phase_ext_range = s.phase_local_ext,
        .skin_r = skin_r,
        .ghost_r = ghost_r,
        .ghost_nosub_r = ghost_nosub_r,
        .dir = dir,
        .edge = edge,
        .charge = charge,
        .mass = mass,
        .collless_type = GKYL_GK_COLLISIONLESS_ES,
        .gk_geom = s.gk_geom,
        .dg_geom = s.dg_geom,
        .gk_dg_geom = s.gk_dg_geom,
        .vel_map = s.vel_map,
      };

      // Case 1: aliased fin == rhs, overwrite_rhs = true.
      struct gkyl_array *f_alias = gk2_to_device(fin_ho);
      struct gkyl_array *flux_c1 = gkyl_array_cu_dev_new(GKYL_DOUBLE, 24, ghost_nosub_r.volume);
      binp.overwrite_rhs = true;
      binp.fin_ghost_uses_nosub = false;
      gkyl_gk_collisionless_fused_2x2v_bflux_cu(&binp, phi_dev, f_alias, f_alias, f_alias, flux_c1);
      gk2_check_cuda();
      struct gk2_err e1_r = gk2_compare_range(f_alias, rhs_ref_ho, &ghost_r);
      struct gk2_err e1_c = gk2_compare_range(flux_c1, flux_ref_ho, &ghost_nosub_r);
      long e1_out = gk2_count_diff_outside_range(f_alias, fin_ho, &s.phase_local_ext, &ghost_r);
      TEST_CHECK(e1_r.all_finite && e1_r.rel_l2 < 1e-12);
      TEST_MSG("bflux C1 sheared=%d dir=%d e=%d rhs rel_l2=%g", sheared, dir, e, e1_r.rel_l2);
      TEST_CHECK(e1_c.all_finite && e1_c.rel_l2 < 1e-12);
      TEST_MSG("bflux C1 sheared=%d dir=%d e=%d cpy rel_l2=%g", sheared, dir, e, e1_c.rel_l2);
      TEST_CHECK(e1_out == 0);

      // Reference for Cases 2 & 3 (accumulate onto pre_ho).
      struct gkyl_array *rhs_pre_ref_ho = gkyl_array_new(GKYL_DOUBLE, 24, s.phase_local_ext.volume);
      struct gkyl_array *flux_pre_ref_ho = gkyl_array_new(GKYL_DOUBLE, 24, ghost_nosub_r.volume);
      gkyl_array_set(rhs_pre_ref_ho, 1.0, pre_ho);
      gkyl_array_accumulate_range(rhs_pre_ref_ho, 1.0, rhs_ref_ho, &ghost_r);
      gkyl_array_copy_range_to_range(flux_pre_ref_ho, rhs_pre_ref_ho, &ghost_nosub_r, &ghost_r);

      // Case 2: non-aliased accumulate.
      struct gkyl_array *rhs_c2 = gk2_to_device(pre_ho);
      struct gkyl_array *flux_c2 = gkyl_array_cu_dev_new(GKYL_DOUBLE, 24, ghost_nosub_r.volume);
      binp.overwrite_rhs = false;
      binp.fin_ghost_uses_nosub = false;
      gkyl_gk_collisionless_fused_2x2v_bflux_cu(&binp, phi_dev, fin_dev, fin_dev, rhs_c2, flux_c2);
      gk2_check_cuda();
      struct gk2_err e2_r = gk2_compare_range(rhs_c2, rhs_pre_ref_ho, &ghost_r);
      struct gk2_err e2_c = gk2_compare_range(flux_c2, flux_pre_ref_ho, &ghost_nosub_r);
      TEST_CHECK(e2_r.all_finite && e2_r.rel_l2 < 1e-12 && e2_c.rel_l2 < 1e-12);

      // Case 3: fin_ghost == flux_copy_out (fin_ghost_uses_nosub = true, overwrite_rhs = false).
      struct gkyl_array *rhs_c3 = gk2_to_device(pre_ho);
      struct gkyl_array *flux_c3 = gkyl_array_cu_dev_new(GKYL_DOUBLE, 24, ghost_nosub_r.volume);
      gkyl_array_copy_range_to_range(flux_c3, fin_dev, &ghost_nosub_r, &ghost_r);
      binp.overwrite_rhs = false;
      binp.fin_ghost_uses_nosub = true;
      gkyl_gk_collisionless_fused_2x2v_bflux_cu(&binp, phi_dev, fin_dev, flux_c3, rhs_c3, flux_c3);
      gk2_check_cuda();
      struct gk2_err e3_r = gk2_compare_range(rhs_c3, rhs_pre_ref_ho, &ghost_r);
      struct gk2_err e3_c = gk2_compare_range(flux_c3, flux_pre_ref_ho, &ghost_nosub_r);
      TEST_CHECK(e3_r.all_finite && e3_r.rel_l2 < 1e-12 && e3_c.rel_l2 < 1e-12);
      TEST_MSG(
        "bflux C3 sheared=%d dir=%d e=%d rhs=%g cpy=%g", sheared, dir, e, e3_r.rel_l2, e3_c.rel_l2
      );

      gkyl_array_release(rhs_pre_ref_ho);
      gkyl_array_release(flux_pre_ref_ho);
      gkyl_array_release(rhs_ref_ho);
      gkyl_array_release(flux_ref_ho);
      gkyl_array_release(f_alias);
      gkyl_array_release(flux_c1);
      gkyl_array_release(rhs_c2);
      gkyl_array_release(flux_c2);
      gkyl_array_release(rhs_c3);
      gkyl_array_release(flux_c3);
      gkyl_array_release(rhs_ref);
      gkyl_array_release(flux_ref);
      gkyl_boundary_flux_release(bf);
    }
  }

  gkyl_dg_eqn_release(eqns[0]);
  gkyl_dg_updater_gyrokinetic_release(slvr);
  gkyl_gk_collisionless_flux_release(flux_op);
  gkyl_array_release(flux_surf_dev);
  gkyl_array_release(cfl_dev);
  gkyl_array_release(fin_dev);
  gkyl_array_release(phi_dev);
  gkyl_array_release(fin_ho);
  gkyl_array_release(phi_ho);
  gkyl_array_release(pre_ho);
  gk2_setup_release(&s);
}

static void
test_fused_2x2v_bflux_all_and_aliasing(void)
{
  gk2_run_bflux_suite(false);
  gk2_run_bflux_suite(true);
}

static void
test_fused_2x2v_empty_range(void)
{
  const int cells[4] = {3, 4, 6, 4};
  struct gk2_setup s;
  gk2_setup_init(&s, cells, false, true);

  struct gkyl_range empty_r;
  int lo[4] = {1, 1, 1, 1}, up[4] = {0, 3, 3, 2};
  gkyl_range_init(&empty_r, 4, lo, up);
  TEST_CHECK(empty_r.volume == 0);

  struct gkyl_array *fin_ho = gk2_random_array(s.phase_basis.num_basis, s.phase_local_ext.volume,
                                               -1.0, 1.0);
  struct gkyl_array *phi_ho = gk2_random_array(s.conf_basis.num_basis, s.conf_local_ext.volume,
                                               -0.5, 0.5);
  struct gkyl_array *fin = gk2_to_device(fin_ho);
  struct gkyl_array *phi = gk2_to_device(phi_ho);
  struct gkyl_array *rhs = gk2_to_device(fin_ho);
  struct gkyl_array *cfl0_ho = gk2_random_array(1, s.phase_local_ext.volume, 0.1, 1.0);
  struct gkyl_array *cfl = gk2_to_device(cfl0_ho);
  gkyl_array_release(cfl0_ho);

  struct gkyl_gk_collisionless_fused_2x2v_inp inp = {
    .phase_grid = s.phase_grid,
    .conf_range = s.conf_local,
    .phase_range = empty_r,
    .conf_ext_range = s.conf_local_ext,
    .phase_ext_range = s.phase_local_ext,
    .charge = -1.0,
    .mass = 1.0,
    .scale_fac = 1.0,
    .collless_type = GKYL_GK_COLLISIONLESS_ES,
    .gk_geom = s.gk_geom,
    .dg_geom = s.dg_geom,
    .gk_dg_geom = s.gk_dg_geom,
    .vel_map = s.vel_map,
  };
  gkyl_gk_collisionless_fused_2x2v_advance_cu(&inp, phi, fin, cfl, rhs);
  gk2_check_cuda();

  // Empty range must be a no-op.
  struct gk2_err er = gk2_compare_range(rhs, fin_ho, &s.phase_local_ext);
  TEST_CHECK(er.all_finite && er.rel_l2 == 0.0);
  TEST_MSG("empty-range rhs rel_l2=%g", er.rel_l2);

  // supported() gate: positive here, negative when diagnostics are on or on host.
  enum gkyl_gyrokinetic_bc_type bctype_conf[2 * GKYL_MAX_CDIM];
  for (int i = 0; i < 2 * GKYL_MAX_CDIM; ++i) {
    bctype_conf[i] = GKYL_BC_GK_SPECIES_ABSORB;
  }
  bool zf_none[2 * GKYL_MAX_DIM] = {false};
  TEST_CHECK(gkyl_gk_collisionless_fused_2x2v_supported(
    &s.conf_basis, &s.phase_basis, &s.phase_local, GKYL_GK_COLLISIONLESS_ES, bctype_conf,
    zf_none, false, true
  ));
  TEST_CHECK(!gkyl_gk_collisionless_fused_2x2v_supported(
    &s.conf_basis, &s.phase_basis, &s.phase_local, GKYL_GK_COLLISIONLESS_ES, bctype_conf,
    zf_none, true, true
  ));
  TEST_CHECK(!gkyl_gk_collisionless_fused_2x2v_supported(
    &s.conf_basis, &s.phase_basis, &s.phase_local, GKYL_GK_COLLISIONLESS_ES, bctype_conf,
    zf_none, false, false
  ));
  TEST_CHECK(!gkyl_gk_collisionless_fused_2x2v_supported(
    &s.conf_basis, &s.phase_basis, &s.phase_local, GKYL_GK_COLLISIONLESS_ES_NO_BY, bctype_conf,
    zf_none, false, true
  ));

  gkyl_array_release(fin);
  gkyl_array_release(phi);
  gkyl_array_release(rhs);
  gkyl_array_release(cfl);
  gkyl_array_release(fin_ho);
  gkyl_array_release(phi_ho);
  gk2_setup_release(&s);
}

#else

static void
test_wave2_no_cuda(void)
{
  TEST_CHECK(true);
}

#endif

TEST_LIST = {
#ifdef GKYL_HAVE_CUDA
  {"fused_2x2v_cpu_parity", test_fused_2x2v_cpu_parity},
  {"fused_2x2v_subrange", test_fused_2x2v_subrange},
  {"fused_2x2v_bflux_all_and_aliasing", test_fused_2x2v_bflux_all_and_aliasing},
  {"fused_2x2v_empty_range", test_fused_2x2v_empty_range},
#else
  {"wave2_no_cuda", test_wave2_no_cuda},
#endif
  {NULL, NULL}
};
