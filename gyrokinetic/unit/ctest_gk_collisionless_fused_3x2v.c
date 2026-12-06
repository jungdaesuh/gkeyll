// Comprehensive unit tests for the fused 3x2v p1 gyrokinetic collisionless RHS + CFL +
// on-the-fly boundary-flux GPU kernels (gk_collisionless_fused_3x2v_cu.cu) against the stock
// split GPU path (gkyl_gk_collisionless_flux_surf + gkyl_dg_updater_gyrokinetic_advance +
// gkyl_boundary_flux_advance) and host path.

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
#include <gkyl_gk_collisionless_fused_3x2v_priv.h>
#include <gkyl_gk_dg_geom.h>
#include <gkyl_gk_geometry.h>
#include <gkyl_gk_geometry_mapc2p.h>
#include <gkyl_position_map.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_velocity_map.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#ifdef GKYL_HAVE_CUDA

static uint64_t gkf_rng = 0x9e3779b97f4a7c15ull;

static double
gkf_rand(double lo, double hi)
{
  gkf_rng ^= gkf_rng >> 12;
  gkf_rng ^= gkf_rng << 25;
  gkf_rng ^= gkf_rng >> 27;
  uint64_t r = gkf_rng * 0x2545f4914f6cdd1dull;
  return lo + (hi - lo) * (double)(r >> 11) * 0x1.0p-53;
}

static bool
gkf_is_finite(double x)
{
  uint64_t bits;
  memcpy(&bits, &x, sizeof(bits));
  return ((bits >> 52) & 0x7ff) != 0x7ff;
}

static struct gkyl_array *
gkf_random_array(long ncomp, long size, double lo, double hi)
{
  struct gkyl_array *arr = gkyl_array_new(GKYL_DOUBLE, ncomp, size);
  double *d = arr->data;
  for (long i = 0; i < ncomp * size; ++i) {
    d[i] = gkf_rand(lo, hi);
  }
  return arr;
}

static struct gkyl_array *
gkf_to_device(const struct gkyl_array *arr_ho)
{
  struct gkyl_array *arr = gkyl_array_cu_dev_new(GKYL_DOUBLE, arr_ho->ncomp, arr_ho->size);
  gkyl_array_copy(arr, arr_ho);
  return arr;
}

static struct gkyl_array *
gkf_to_host(const struct gkyl_array *arr)
{
  struct gkyl_array *arr_ho = gkyl_array_new(GKYL_DOUBLE, arr->ncomp, arr->size);
  gkyl_array_copy(arr_ho, arr);
  return arr_ho;
}

static void
gkf_check_cuda(void)
{
  checkCuda(cudaGetLastError());
  checkCuda(cudaDeviceSynchronize());
}

struct gkf_err {
  double rel_l2;
  double max_abs;
  double max_rel;
  bool all_finite;
};

static struct gkf_err
gkf_compare_range(
  const struct gkyl_array *actual_dev, const struct gkyl_array *ref_dev,
  const struct gkyl_range *rng
)
{
  struct gkyl_array *a_ho = gkf_to_host(actual_dev);
  struct gkyl_array *r_ho = gkf_to_host(ref_dev);
  long ncomp = a_ho->ncomp;
  double diff_sq = 0.0, ref_sq = 0.0, max_abs = 0.0, max_ref = 0.0;
  bool finite = true;

  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, rng);
  while (gkyl_range_iter_next(&it)) {
    long loc = gkyl_range_idx(rng, it.idx);
    const double *a = gkyl_array_cfetch(a_ho, loc);
    const double *r = gkyl_array_cfetch(r_ho, loc);
    for (long k = 0; k < ncomp; ++k) {
      double d = a[k] - r[k];
      finite = finite && gkf_is_finite(a[k]) && gkf_is_finite(r[k]) && gkf_is_finite(d);
      if (finite) {
        diff_sq += d * d;
        ref_sq += r[k] * r[k];
        max_abs = fmax(max_abs, fabs(d));
        max_ref = fmax(max_ref, fabs(r[k]));
      }
    }
  }
  gkyl_array_release(a_ho);
  gkyl_array_release(r_ho);

  struct gkf_err out;
  out.all_finite = finite;
  out.max_abs = finite ? max_abs : DBL_MAX;
  if (!finite) {
    out.rel_l2 = DBL_MAX;
    out.max_rel = DBL_MAX;
  } else if (ref_sq == 0.0) {
    out.rel_l2 = (diff_sq == 0.0) ? 0.0 : DBL_MAX;
    out.max_rel = (max_abs == 0.0) ? 0.0 : DBL_MAX;
  } else {
    out.rel_l2 = sqrt(diff_sq / ref_sq);
    out.max_rel = max_abs / max_ref;
  }
  return out;
}

static long
gkf_count_diff_outside_range(
  const struct gkyl_array *actual_dev, const struct gkyl_array *init_ho,
  const struct gkyl_range *ext_rng, const struct gkyl_range *inner_rng
)
{
  struct gkyl_array *a_ho = gkf_to_host(actual_dev);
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

static void
gkf_mapc2p_straight(double t, const double *xc, double *GKYL_RESTRICT xp, void *ctx)
{
  xp[0] = xc[0];
  xp[1] = xc[1];
  xp[2] = xc[2];
}

static void
gkf_bfield_straight(double t, const double *xc, double *GKYL_RESTRICT fout, void *ctx)
{
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = 1.0;
}

static void
gkf_mapc2p_sheared(double t, const double *xc, double *GKYL_RESTRICT xp, void *ctx)
{
  xp[0] = xc[0] * cos(0.5 * xc[2]);
  xp[1] = xc[0] * sin(0.5 * xc[2]);
  xp[2] = 0.2 * xc[0] - xc[1] + 0.1 * xc[2];
}

static void
gkf_bfield_sheared(double t, const double *xc, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xc[0], phi = 0.5 * xc[2];
  double e3[3] = {-0.5 * x * sin(phi), 0.5 * x * cos(phi), 0.1};
  double e3_norm = sqrt(e3[0] * e3[0] + e3[1] * e3[1] + e3[2] * e3[2]);
  for (int i = 0; i < 3; ++i) {
    fout[i] = (1.0 + 0.1 * x) * e3[i] / e3_norm;
  }
}

static void
gkf_vel_map_quad(double t, const double *vc, double *GKYL_RESTRICT vp, void *ctx)
{
  vp[0] = (vc[0] < 0.0 ? -2.0 : 2.0) * vc[0] * vc[0];
  vp[1] = 1.5 * vc[1] * vc[1];
}

struct gkf_setup {
  struct gkyl_rect_grid conf_grid, phase_grid, vel_grid;
  struct gkyl_range conf_local, conf_local_ext, phase_local, phase_local_ext, vel_local,
    vel_local_ext;
  struct gkyl_basis conf_basis, phase_basis;
  struct gkyl_position_map *pmap;
  struct gk_geometry *gk_geom_ho, *gk_geom;
  struct gkyl_dg_geom *dg_geom_ho, *dg_geom;
  struct gkyl_gk_dg_geom *gk_dg_geom_ho, *gk_dg_geom;
  struct gkyl_velocity_map *vel_map_ho, *vel_map;
};

static void
gkf_setup_init(struct gkf_setup *s, const int cells[5], bool mapped_vel, bool sheared)
{
  const int cdim = 3, vdim = 2, pdim = 5;
  int ghost[] = {1, 1, 1, 0, 0};
  double lower[] = {0.5, -0.5, -1.0, -1.0, 0.0};
  double upper[] = {1.0, 0.5, 1.0, 1.0, 1.0};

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
    .world = {0.0, 0.0},
    .mapc2p = sheared ? gkf_mapc2p_sheared : gkf_mapc2p_straight,
    .bfield_func = sheared ? gkf_bfield_sheared : gkf_bfield_straight,
    .position_map = s->pmap,
    .grid = s->conf_grid,
    .local = s->conf_local,
    .local_ext = s->conf_local_ext,
    .global = s->conf_local,
    .global_ext = s->conf_local_ext,
    .basis = s->conf_basis,
    .geo_grid = s->conf_grid,
    .geo_local = s->conf_local,
    .geo_local_ext = s->conf_local_ext,
    .geo_global = s->conf_local,
    .geo_global_ext = s->conf_local_ext,
    .geo_basis = s->conf_basis,
  };
  s->gk_geom_ho = gkyl_gk_geometry_mapc2p_new(&geometry_inp);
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
    vel_c2p.mapping = gkf_vel_map_quad;
  }
  s->vel_map_ho = gkyl_velocity_map_new(
    vel_c2p, s->phase_grid, s->vel_grid, s->phase_local, s->phase_local_ext, s->vel_local,
    s->vel_local_ext, false
  );
  s->vel_map = gkyl_velocity_map_new(
    vel_c2p, s->phase_grid, s->vel_grid, s->phase_local, s->phase_local_ext, s->vel_local,
    s->vel_local_ext, true
  );
}

static void
gkf_setup_release(struct gkf_setup *s)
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

enum gkf_phi_mode { GKF_PHI_RANDOM = 0, GKF_PHI_X_TIE, GKF_PHI_X_NEAR_TIE };

static void
run_fused_vs_stock_case(
  const char *label, const int cells[5], enum gkyl_gk_collisionless_type type, bool mapped_vel,
  bool sheared, const bool zero_flux_lo[3], const bool zero_flux_up[3], enum gkf_phi_mode phi_mode,
  bool overwrite_rhs, bool overwrite_cfl, double scale_fac, bool poison_zf_ghosts, bool check_host
)
{
  gkf_rng = 0x9e3779b97f4a7c15ull;
  struct gkf_setup s;
  gkf_setup_init(&s, cells, mapped_vel, sheared);

  const double charge = -1.25, mass = 0.6;
  struct gkyl_array *fin_ho =
    gkf_random_array(s.phase_basis.num_basis, s.phase_local_ext.volume, -1.0, 1.0);
  struct gkyl_array *phi_ho =
    gkf_random_array(s.conf_basis.num_basis, s.conf_local_ext.volume, -0.5, 0.5);

  if (phi_mode != GKF_PHI_RANDOM) {
    for (long c = 0; c < s.conf_local_ext.volume; ++c) {
      double *p = gkyl_array_fetch(phi_ho, c);
      for (int m = 2; m < 8; ++m) {
        p[m] = 0.0;
      }
      if (phi_mode == GKF_PHI_X_NEAR_TIE) {
        p[2] = 1e-13 * p[1];
      }
    }
  }

  // Optionally poison ghost cells of fin on zero-flux boundaries with NAN for the fused path
  // to prove zero-flux boundaries never load ghost fin.
  struct gkyl_array *fin_fused_ho = gkyl_array_new(GKYL_DOUBLE, fin_ho->ncomp, fin_ho->size);
  gkyl_array_copy(fin_fused_ho, fin_ho);
  if (poison_zf_ghosts) {
    for (int d = 0; d < 3; ++d) {
      if (zero_flux_lo[d]) {
        struct gkyl_range skin, ghost;
        gkyl_skin_ghost_ranges(
          &skin, &ghost, d, GKYL_LOWER_EDGE, &s.phase_local_ext, (int[]){1, 1, 1, 0, 0}
        );
        gkyl_array_clear_range(fin_fused_ho, NAN, &ghost);
      }
      if (zero_flux_up[d]) {
        struct gkyl_range skin, ghost;
        gkyl_skin_ghost_ranges(
          &skin, &ghost, d, GKYL_UPPER_EDGE, &s.phase_local_ext, (int[]){1, 1, 1, 0, 0}
        );
        gkyl_array_clear_range(fin_fused_ho, NAN, &ghost);
      }
    }
  }

  struct gkyl_array *rhs0_ho =
    gkf_random_array(s.phase_basis.num_basis, s.phase_local_ext.volume, -1.0, 1.0);
  struct gkyl_array *cfl0_ho = gkf_random_array(1, s.phase_local_ext.volume, 0.1, 1.0);

  struct gkyl_array *fin_dev = gkf_to_device(fin_ho);
  struct gkyl_array *fin_fused_dev = gkf_to_device(fin_fused_ho);
  struct gkyl_array *phi_dev = gkf_to_device(phi_ho);

  // Stock split GPU reference: flux_surf + dg_updater_gyrokinetic_advance (+ optional scaling).
  enum gkyl_gyrokinetic_bc_type bctype_conf[2 * GKYL_MAX_CDIM];
  for (int i = 0; i < 2 * GKYL_MAX_CDIM; ++i) {
    bctype_conf[i] = GKYL_BC_GK_SPECIES_ABSORB;
  }
  bool is_zf[2 * GKYL_MAX_DIM] = {false};
  for (int d = 0; d < 3; ++d) {
    is_zf[d] = zero_flux_lo[d];
    is_zf[d + 5] = zero_flux_up[d];
  }

  struct gkyl_array *flux_surf_dev =
    gkyl_array_cu_dev_new(GKYL_DOUBLE, 88, s.phase_local_ext.volume);
  gkyl_array_clear(flux_surf_dev, 0.0);
  struct gkyl_array *rhs_ref = gkf_to_device(rhs0_ho);
  struct gkyl_array *cfl_ref = gkf_to_device(cfl0_ho);
  if (overwrite_rhs || scale_fac != 1.0) {
    gkyl_array_clear_range(rhs_ref, 0.0, &s.phase_local);
  }
  if (overwrite_cfl || scale_fac != 1.0) {
    gkyl_array_clear_range(cfl_ref, 0.0, &s.phase_local);
  }

  struct gkyl_gk_collisionless_flux *flux_op = gkyl_gk_collisionless_flux_new(
    &s.phase_grid, &s.conf_basis, &s.phase_basis, charge, mass, type, s.gk_geom, s.dg_geom,
    s.gk_dg_geom, s.vel_map, bctype_conf, true
  );
  gkyl_gk_collisionless_flux_surf(
    flux_op, &s.conf_local, &s.phase_local, &s.conf_local_ext, &s.phase_local_ext, phi_dev, fin_dev,
    flux_surf_dev, cfl_ref
  );
  struct gkyl_dg_gyrokinetic_auxfields aux = {
    .flux_surf = flux_surf_dev,
    .phi = phi_dev,
    .apar = phi_dev,
    .apardot = phi_dev,
  };
  struct gkyl_dg_updater_gyrokinetic *slvr = gkyl_dg_updater_gyrokinetic_new(
    &s.phase_grid, &s.conf_basis, &s.phase_basis, &s.conf_local, &s.phase_local, is_zf, charge,
    mass, type, s.gk_geom, s.vel_map, &aux, true
  );
  gkyl_dg_updater_gyrokinetic_advance(slvr, &s.phase_local, fin_dev, cfl_ref, rhs_ref);
  if (scale_fac != 1.0) {
    gkyl_array_scale_range(rhs_ref, scale_fac, &s.phase_local);
    gkyl_array_scale_range(cfl_ref, scale_fac, &s.phase_local);
    if (!overwrite_rhs) {
      struct gkyl_array *rhs0_dev = gkf_to_device(rhs0_ho);
      gkyl_array_accumulate_range(rhs_ref, 1.0, rhs0_dev, &s.phase_local);
      gkyl_array_release(rhs0_dev);
    }
    if (!overwrite_cfl) {
      struct gkyl_array *cfl0_dev = gkf_to_device(cfl0_ho);
      gkyl_array_accumulate_range(cfl_ref, 1.0, cfl0_dev, &s.phase_local);
      gkyl_array_release(cfl0_dev);
    }
  }
  gkf_check_cuda();

  // Fused GPU path (zero flux_surf!).
  struct gkyl_array *rhs_fused = gkf_to_device(rhs0_ho);
  struct gkyl_array *cfl_fused = gkf_to_device(cfl0_ho);
  struct gkyl_gk_collisionless_fused_3x2v_inp inp = {
    .phase_grid = s.phase_grid,
    .conf_range = s.conf_local,
    .phase_range = s.phase_local,
    .conf_ext_range = s.conf_local_ext,
    .phase_ext_range = s.phase_local_ext,
    .charge = charge,
    .mass = mass,
    .scale_fac = scale_fac,
    .collless_type = type,
    .overwrite_rhs = overwrite_rhs,
    .overwrite_cflrate = overwrite_cfl,
    .gk_geom = s.gk_geom,
    .dg_geom = s.dg_geom,
    .gk_dg_geom = s.gk_dg_geom,
    .vel_map = s.vel_map,
  };
  for (int d = 0; d < 3; ++d) {
    inp.zero_flux_lo[d] = zero_flux_lo[d];
    inp.zero_flux_up[d] = zero_flux_up[d];
  }
  gkyl_gk_collisionless_fused_3x2v_advance_cu(&inp, phi_dev, fin_fused_dev, cfl_fused, rhs_fused);
  gkf_check_cuda();

  struct gkf_err rhs_err = gkf_compare_range(rhs_fused, rhs_ref, &s.phase_local);
  struct gkf_err cfl_err = gkf_compare_range(cfl_fused, cfl_ref, &s.phase_local);
  long rhs_ghost_diffs =
    gkf_count_diff_outside_range(rhs_fused, rhs0_ho, &s.phase_local_ext, &s.phase_local);
  long cfl_ghost_diffs =
    gkf_count_diff_outside_range(cfl_fused, cfl0_ho, &s.phase_local_ext, &s.phase_local);

  printf(
    "\n  [%s] rhs rel_l2=%.2e max_rel=%.2e | cfl rel_l2=%.2e max_rel=%.2e | ghost_diffs=(%ld,%ld)",
    label, rhs_err.rel_l2, rhs_err.max_rel, cfl_err.rel_l2, cfl_err.max_rel, rhs_ghost_diffs,
    cfl_ghost_diffs
  );

  TEST_CHECK(rhs_err.all_finite && rhs_err.rel_l2 < 1e-12);
  TEST_MSG("[%s] rhs rel_l2=%g max_rel=%g", label, rhs_err.rel_l2, rhs_err.max_rel);
  TEST_CHECK(cfl_err.all_finite && cfl_err.rel_l2 < 1e-13);
  TEST_MSG("[%s] cfl rel_l2=%g max_rel=%g", label, cfl_err.rel_l2, cfl_err.max_rel);
  TEST_CHECK(rhs_ghost_diffs == 0 && cfl_ghost_diffs == 0);
  TEST_MSG("[%s] ghost cells modified: rhs=%ld cfl=%ld", label, rhs_ghost_diffs, cfl_ghost_diffs);

  if (check_host && overwrite_rhs && overwrite_cfl && scale_fac == 1.0) {
    struct gkyl_array *flux_ho = gkyl_array_new(GKYL_DOUBLE, 88, s.phase_local_ext.volume);
    struct gkyl_array *rhs_ho_ref =
      gkyl_array_new(GKYL_DOUBLE, s.phase_basis.num_basis, s.phase_local_ext.volume);
    struct gkyl_array *cfl_ho_ref = gkyl_array_new(GKYL_DOUBLE, 1, s.phase_local_ext.volume);
    gkyl_array_clear(flux_ho, 0.0);
    gkyl_array_clear(rhs_ho_ref, 0.0);
    gkyl_array_clear(cfl_ho_ref, 0.0);

    struct gkyl_gk_collisionless_flux *flux_op_ho = gkyl_gk_collisionless_flux_new(
      &s.phase_grid, &s.conf_basis, &s.phase_basis, charge, mass, type, s.gk_geom_ho, s.dg_geom_ho,
      s.gk_dg_geom_ho, s.vel_map_ho, bctype_conf, false
    );
    gkyl_gk_collisionless_flux_surf(
      flux_op_ho, &s.conf_local, &s.phase_local, &s.conf_local_ext, &s.phase_local_ext, phi_ho,
      fin_ho, flux_ho, cfl_ho_ref
    );
    struct gkyl_dg_gyrokinetic_auxfields aux_ho = {
      .flux_surf = flux_ho,
      .phi = phi_ho,
      .apar = phi_ho,
      .apardot = phi_ho,
    };
    struct gkyl_dg_updater_gyrokinetic *slvr_ho = gkyl_dg_updater_gyrokinetic_new(
      &s.phase_grid, &s.conf_basis, &s.phase_basis, &s.conf_local, &s.phase_local, is_zf, charge,
      mass, type, s.gk_geom_ho, s.vel_map_ho, &aux_ho, false
    );
    gkyl_dg_updater_gyrokinetic_advance(slvr_ho, &s.phase_local, fin_ho, cfl_ho_ref, rhs_ho_ref);

    struct gkyl_array *rhs_ho_dev = gkf_to_device(rhs_ho_ref);
    struct gkyl_array *cfl_ho_dev = gkf_to_device(cfl_ho_ref);
    struct gkf_err host_rhs_err = gkf_compare_range(rhs_fused, rhs_ho_dev, &s.phase_local);
    struct gkf_err host_cfl_err = gkf_compare_range(cfl_fused, cfl_ho_dev, &s.phase_local);
    TEST_CHECK(host_rhs_err.all_finite && host_rhs_err.rel_l2 < 1e-12);
    TEST_MSG("[%s] vs host rhs rel_l2=%g", label, host_rhs_err.rel_l2);
    TEST_CHECK(host_cfl_err.all_finite && host_cfl_err.rel_l2 < 1e-13);
    TEST_MSG("[%s] vs host cfl rel_l2=%g", label, host_cfl_err.rel_l2);

    gkyl_array_release(rhs_ho_dev);
    gkyl_array_release(cfl_ho_dev);
    gkyl_dg_updater_gyrokinetic_release(slvr_ho);
    gkyl_gk_collisionless_flux_release(flux_op_ho);
    gkyl_array_release(flux_ho);
    gkyl_array_release(rhs_ho_ref);
    gkyl_array_release(cfl_ho_ref);
  }

  gkyl_dg_updater_gyrokinetic_release(slvr);
  gkyl_gk_collisionless_flux_release(flux_op);
  gkyl_array_release(flux_surf_dev);
  gkyl_array_release(rhs_ref);
  gkyl_array_release(cfl_ref);
  gkyl_array_release(rhs_fused);
  gkyl_array_release(cfl_fused);
  gkyl_array_release(fin_dev);
  gkyl_array_release(fin_fused_dev);
  gkyl_array_release(phi_dev);
  gkyl_array_release(fin_ho);
  gkyl_array_release(fin_fused_ho);
  gkyl_array_release(phi_ho);
  gkyl_array_release(rhs0_ho);
  gkyl_array_release(cfl0_ho);
  gkf_setup_release(&s);
}

static void
test_fused_es_sheared(void)
{
  const bool no_zf[3] = {false, false, false};
  const int cells_std[5] = {3, 4, 5, 6, 4};
  const int cells_odd[5] = {3, 5, 4, 11, 7}; // non-multiples of TVPAR=8, TMU=4

  run_fused_vs_stock_case(
    "ES_unmapped_ow", cells_std, GKYL_GK_COLLISIONLESS_ES, false, true, no_zf, no_zf,
    GKF_PHI_RANDOM, true, true, 1.0, false, true
  );
  run_fused_vs_stock_case(
    "ES_unmapped_accum", cells_std, GKYL_GK_COLLISIONLESS_ES, false, true, no_zf, no_zf,
    GKF_PHI_RANDOM, false, false, 1.0, false, false
  );
  run_fused_vs_stock_case(
    "ES_unmapped_scale", cells_std, GKYL_GK_COLLISIONLESS_ES, false, true, no_zf, no_zf,
    GKF_PHI_RANDOM, true, true, 0.73, false, false
  );
  run_fused_vs_stock_case(
    "ES_unmapped_accum_scale", cells_std, GKYL_GK_COLLISIONLESS_ES, false, true, no_zf, no_zf,
    GKF_PHI_RANDOM, false, false, 0.73, false, false
  );
  run_fused_vs_stock_case(
    "ES_mapped_odd_tiles", cells_odd, GKYL_GK_COLLISIONLESS_ES, true, true, no_zf, no_zf,
    GKF_PHI_RANDOM, true, true, 1.0, false, true
  );
}

static void
test_fused_es_noby_sheared(void)
{
  const bool no_zf[3] = {false, false, false};
  const int cells_odd[5] = {3, 4, 5, 10, 5};

  run_fused_vs_stock_case(
    "NOBY_mapped_ow", cells_odd, GKYL_GK_COLLISIONLESS_ES_NO_BY, true, true, no_zf, no_zf,
    GKF_PHI_RANDOM, true, true, 1.0, false, true
  );
  run_fused_vs_stock_case(
    "NOBY_mapped_accum_scale", cells_odd, GKYL_GK_COLLISIONLESS_ES_NO_BY, true, true, no_zf, no_zf,
    GKF_PHI_RANDOM, false, false, 0.42, false, false
  );
}

static void
test_fused_zero_flux_and_ties(void)
{
  const int cells[5] = {3, 4, 5, 6, 4};
  const bool zf_x[3] = {true, false, false};
  const bool zf_all[3] = {true, true, true};
  const bool zf_mix_lo[3] = {true, false, true};
  const bool zf_mix_up[3] = {false, true, true};
  const bool no_zf[3] = {false, false, false};

  run_fused_vs_stock_case(
    "ES_zf_x_poison", cells, GKYL_GK_COLLISIONLESS_ES, true, true, zf_x, zf_x, GKF_PHI_RANDOM, true,
    true, 1.0, true, false
  );
  run_fused_vs_stock_case(
    "ES_zf_mix_poison", cells, GKYL_GK_COLLISIONLESS_ES, false, true, zf_mix_lo, zf_mix_up,
    GKF_PHI_RANDOM, false, false, 1.0, true, false
  );
  run_fused_vs_stock_case(
    "ES_zf_all_poison", cells, GKYL_GK_COLLISIONLESS_ES, true, true, zf_all, zf_all, GKF_PHI_RANDOM,
    true, true, 1.0, true, true
  );
  run_fused_vs_stock_case(
    "NOBY_zf_all_poison", cells, GKYL_GK_COLLISIONLESS_ES_NO_BY, true, true, zf_all, zf_all,
    GKF_PHI_RANDOM, true, true, 1.0, true, false
  );
  run_fused_vs_stock_case(
    "ES_straight_upwind_tie", cells, GKYL_GK_COLLISIONLESS_ES, false, false, no_zf, no_zf,
    GKF_PHI_X_TIE, true, true, 1.0, false, false
  );
  run_fused_vs_stock_case(
    "ES_straight_near_tie", cells, GKYL_GK_COLLISIONLESS_ES, false, false, no_zf, no_zf,
    GKF_PHI_X_NEAR_TIE, true, true, 1.0, false, false
  );
}

static void
test_fused_edge_shapes_and_gates(void)
{
  const bool zf_x[3] = {true, false, false};
  const bool no_zf[3] = {false, false, false};

  // Nz == 1 MPI slab
  const int cells_nz1[5] = {3, 4, 1, 6, 4};
  run_fused_vs_stock_case(
    "ES_Nz1_slab", cells_nz1, GKYL_GK_COLLISIONLESS_ES, true, true, zf_x, zf_x, GKF_PHI_RANDOM,
    true, true, 1.0, true, true
  );

  // Minimal nvpar == 2
  const int cells_nvp2[5] = {2, 3, 3, 2, 3};
  run_fused_vs_stock_case(
    "ES_nvpar2", cells_nvp2, GKYL_GK_COLLISIONLESS_ES, true, true, no_zf, no_zf, GKF_PHI_RANDOM,
    true, true, 1.0, false, true
  );

  // Empty range (volume == 0) must be a no-op with zero CUDA errors
  struct gkf_setup s;
  gkf_setup_init(&s, cells_nvp2, false, true);
  struct gkyl_range empty_r;
  int lo[5] = {1, 1, 1, 1, 1}, up[5] = {0, 3, 3, 2, 3};
  gkyl_range_init(&empty_r, 5, lo, up);
  TEST_CHECK(empty_r.volume == 0);
  struct gkyl_array *fin = gkyl_array_cu_dev_new(GKYL_DOUBLE, 48, s.phase_local_ext.volume);
  struct gkyl_array *phi = gkyl_array_cu_dev_new(GKYL_DOUBLE, 8, s.conf_local_ext.volume);
  struct gkyl_array *rhs = gkyl_array_cu_dev_new(GKYL_DOUBLE, 48, s.phase_local_ext.volume);
  struct gkyl_array *cfl = gkyl_array_cu_dev_new(GKYL_DOUBLE, 1, s.phase_local_ext.volume);
  struct gkyl_gk_collisionless_fused_3x2v_inp inp = {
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
  gkyl_gk_collisionless_fused_3x2v_advance_cu(&inp, phi, fin, cfl, rhs);
  gkf_check_cuda();

  // Gate checks
  enum gkyl_gyrokinetic_bc_type bc_ok[2 * GKYL_MAX_CDIM];
  enum gkyl_gyrokinetic_bc_type bc_skip[2 * GKYL_MAX_CDIM];
  for (int i = 0; i < 2 * GKYL_MAX_CDIM; ++i) {
    bc_ok[i] = GKYL_BC_GK_SPECIES_ABSORB;
    bc_skip[i] = GKYL_BC_GK_SPECIES_ABSORB;
  }
  bc_skip[GKYL_MAX_CDIM + 2] = GKYL_BC_GK_SKIP;
  bool zf_none[2 * GKYL_MAX_DIM] = {false};
  bool zf_both_z[2 * GKYL_MAX_DIM] = {false};
  zf_both_z[2] = true;
  zf_both_z[2 + 5] = true;

  TEST_CHECK(gkyl_gk_collisionless_fused_3x2v_supported(
    &s.conf_basis, &s.phase_basis, &s.phase_local, GKYL_GK_COLLISIONLESS_ES, bc_ok, zf_none, false,
    true
  ));
  TEST_CHECK(gkyl_gk_collisionless_fused_3x2v_supported(
    &s.conf_basis, &s.phase_basis, &s.phase_local, GKYL_GK_COLLISIONLESS_ES_NO_BY, bc_ok, zf_none,
    false, true
  ));
  // Rejections:
  TEST_CHECK(!gkyl_gk_collisionless_fused_3x2v_supported(
    &s.conf_basis, &s.phase_basis, &s.phase_local, GKYL_GK_COLLISIONLESS_ES, bc_skip, zf_none,
    false, true
  ));
  TEST_CHECK(!gkyl_gk_collisionless_fused_3x2v_supported(
    &s.conf_basis, &s.phase_basis, &s.phase_local, GKYL_GK_COLLISIONLESS_ES, bc_ok, zf_none, true,
    true
  ));
  TEST_CHECK(!gkyl_gk_collisionless_fused_3x2v_supported(
    &s.conf_basis, &s.phase_basis, &s.phase_local, GKYL_GK_COLLISIONLESS_EM_BPERP, bc_ok, zf_none,
    false, true
  ));
  TEST_CHECK(!gkyl_gk_collisionless_fused_3x2v_supported(
    &s.conf_basis, &s.phase_basis, &s.phase_local, GKYL_GK_COLLISIONLESS_ES, bc_ok, zf_none, false,
    false
  ));
  struct gkyl_range r_nvp1, r_nz1;
  int lo1[5] = {1, 1, 1, 1, 1}, up_nvp1[5] = {2, 3, 3, 1, 3}, up_nz1[5] = {2, 3, 1, 4, 3};
  gkyl_range_init(&r_nvp1, 5, lo1, up_nvp1);
  gkyl_range_init(&r_nz1, 5, lo1, up_nz1);
  TEST_CHECK(!gkyl_gk_collisionless_fused_3x2v_supported(
    &s.conf_basis, &s.phase_basis, &r_nvp1, GKYL_GK_COLLISIONLESS_ES, bc_ok, zf_none, false, true
  ));
  TEST_CHECK(!gkyl_gk_collisionless_fused_3x2v_supported(
    &s.conf_basis, &s.phase_basis, &r_nz1, GKYL_GK_COLLISIONLESS_ES, bc_ok, zf_both_z, false, true
  ));

  gkyl_array_release(fin);
  gkyl_array_release(phi);
  gkyl_array_release(rhs);
  gkyl_array_release(cfl);
  gkf_setup_release(&s);
}

static void
run_bflux_suite(enum gkyl_gk_collisionless_type type, bool mapped_vel)
{
  gkf_rng = 0x123456789abcdef0ull;
  const int cells[5] = {4, 3, 5, 10, 5}; // non-multiples of 8 and 4
  const int ghost_w[5] = {1, 1, 1, 0, 0};
  struct gkf_setup s;
  gkf_setup_init(&s, cells, mapped_vel, true);

  const double charge = -1.1, mass = 0.7;
  struct gkyl_array *fin_ho = gkf_random_array(48, s.phase_local_ext.volume, -1.0, 1.0);
  struct gkyl_array *phi_ho = gkf_random_array(8, s.conf_local_ext.volume, -0.5, 0.5);
  struct gkyl_array *pre_ho = gkf_random_array(48, s.phase_local_ext.volume, -0.4, 0.4);

  struct gkyl_array *fin_dev = gkf_to_device(fin_ho);
  struct gkyl_array *phi_dev = gkf_to_device(phi_ho);

  // Stock flux_surf + dg_gyrokinetic equation for reference gkyl_boundary_flux_advance.
  enum gkyl_gyrokinetic_bc_type bctype_conf[2 * GKYL_MAX_CDIM];
  for (int i = 0; i < 2 * GKYL_MAX_CDIM; ++i) {
    bctype_conf[i] = GKYL_BC_GK_SPECIES_ABSORB;
  }
  bool is_zf[2 * GKYL_MAX_DIM] = {false};

  struct gkyl_array *flux_surf_dev =
    gkyl_array_cu_dev_new(GKYL_DOUBLE, 88, s.phase_local_ext.volume);
  struct gkyl_array *cfl_dev = gkyl_array_cu_dev_new(GKYL_DOUBLE, 1, s.phase_local_ext.volume);
  gkyl_array_clear(flux_surf_dev, 0.0);
  gkyl_array_clear(cfl_dev, 0.0);

  struct gkyl_gk_collisionless_flux *flux_op = gkyl_gk_collisionless_flux_new(
    &s.phase_grid, &s.conf_basis, &s.phase_basis, charge, mass, type, s.gk_geom, s.dg_geom,
    s.gk_dg_geom, s.vel_map, bctype_conf, true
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
    mass, type, s.gk_geom, s.vel_map, &aux, true
  );
  const struct gkyl_dg_eqn *eqns[1] = {gkyl_dg_updater_gyrokinetic_acquire_eqn(slvr)};

  for (int dir = 0; dir < 3; ++dir) {
    for (int e = 0; e < 2; ++e) {
      enum gkyl_edge_loc edge = (e == 0) ? GKYL_LOWER_EDGE : GKYL_UPPER_EDGE;
      struct gkyl_range skin_r, ghost_r, ghost_nosub_r;
      gkyl_skin_ghost_ranges(&skin_r, &ghost_r, dir, edge, &s.phase_local_ext, ghost_w);

      // On dir==2, also test a restricted par_sol-like subrange (upper half of x)!
      int n_variants = (dir == 2) ? 2 : 1;
      for (int var = 0; var < n_variants; ++var) {
        struct gkyl_range sr = skin_r, gr = ghost_r;
        if (var == 1) {
          int sl[5], su[5], gl[5], gu[5];
          for (int d = 0; d < 5; ++d) {
            sl[d] = skin_r.lower[d];
            su[d] = skin_r.upper[d];
            gl[d] = ghost_r.lower[d];
            gu[d] = ghost_r.upper[d];
          }
          sl[0] = (sl[0] + su[0]) / 2 + 1;
          gl[0] = sl[0];
          gkyl_sub_range_init(&sr, &s.phase_local_ext, sl, su);
          gkyl_sub_range_init(&gr, &s.phase_local_ext, gl, gu);
        }
        gkyl_range_init(&ghost_nosub_r, 5, gr.lower, gr.upper);

        // Stock reference
        gkyl_boundary_flux *bf =
          gkyl_boundary_flux_new(dir, edge, &s.phase_grid, &sr, &gr, 1, eqns, true);
        struct gkyl_array *rhs_ref =
          gkyl_array_cu_dev_new(GKYL_DOUBLE, 48, s.phase_local_ext.volume);
        struct gkyl_array *flux_ref = gkyl_array_cu_dev_new(GKYL_DOUBLE, 48, ghost_nosub_r.volume);
        gkyl_array_clear(rhs_ref, 0.0);
        gkyl_boundary_flux_advance(bf, fin_dev, rhs_ref);
        gkyl_array_copy_range_to_range(flux_ref, rhs_ref, &ghost_nosub_r, &gr);
        gkf_check_cuda();

        struct gkyl_gk_collisionless_fused_3x2v_bflux_inp binp = {
          .phase_grid = s.phase_grid,
          .conf_range = s.conf_local,
          .conf_ext_range = s.conf_local_ext,
          .phase_ext_range = s.phase_local_ext,
          .skin_r = sr,
          .ghost_r = gr,
          .ghost_nosub_r = ghost_nosub_r,
          .dir = dir,
          .edge = edge,
          .charge = charge,
          .mass = mass,
          .collless_type = type,
          .gk_geom = s.gk_geom,
          .dg_geom = s.dg_geom,
          .gk_dg_geom = s.gk_dg_geom,
          .vel_map = s.vel_map,
        };

        // Case 1: ALIASED fin == rhs (overwrite_rhs=true), mirrors apply_ic/from_frame!
        struct gkyl_array *f_alias = gkf_to_device(fin_ho);
        struct gkyl_array *flux_c1 = gkyl_array_cu_dev_new(GKYL_DOUBLE, 48, ghost_nosub_r.volume);
        binp.overwrite_rhs = true;
        binp.fin_ghost_uses_nosub = false;
        gkyl_gk_collisionless_fused_3x2v_bflux_cu(
          &binp, phi_dev, f_alias, f_alias, f_alias, flux_c1
        );
        gkf_check_cuda();
        struct gkf_err e1_rhs = gkf_compare_range(f_alias, rhs_ref, &gr);
        struct gkf_err e1_cpy = gkf_compare_range(flux_c1, flux_ref, &ghost_nosub_r);
        long e1_out = gkf_count_diff_outside_range(f_alias, fin_ho, &s.phase_local_ext, &gr);
        TEST_CHECK(e1_rhs.all_finite && e1_rhs.rel_l2 < 1e-12);
        TEST_MSG(
          "bflux C1 dir=%d e=%d var=%d type=%d rhs rel_l2=%g", dir, e, var, type, e1_rhs.rel_l2
        );
        TEST_CHECK(e1_cpy.all_finite && e1_cpy.rel_l2 < 1e-12);
        TEST_MSG(
          "bflux C1 dir=%d e=%d var=%d type=%d cpy rel_l2=%g", dir, e, var, type, e1_cpy.rel_l2
        );
        TEST_CHECK(e1_out == 0);
        TEST_MSG("bflux C1 modified %ld values outside ghost_r", e1_out);

        // Case 2 & Case 3: accumulate onto pre-existing rhs[ghost] (anom_diff composition),
        // including Case 3 where fin_ghost lives in flux_copy_out (fin_ghost_uses_nosub=true, aliased)!
        struct gkyl_array *rhs_pre_ref = gkf_to_device(pre_ho);
        gkyl_array_accumulate_range(rhs_pre_ref, 1.0, rhs_ref, &gr);
        struct gkyl_array *flux_pre_ref =
          gkyl_array_cu_dev_new(GKYL_DOUBLE, 48, ghost_nosub_r.volume);
        gkyl_array_copy_range_to_range(flux_pre_ref, rhs_pre_ref, &ghost_nosub_r, &gr);

        // Case 2 (non-aliased accumulate)
        struct gkyl_array *rhs_c2 = gkf_to_device(pre_ho);
        struct gkyl_array *flux_c2 = gkyl_array_cu_dev_new(GKYL_DOUBLE, 48, ghost_nosub_r.volume);
        binp.overwrite_rhs = false;
        binp.fin_ghost_uses_nosub = false;
        gkyl_gk_collisionless_fused_3x2v_bflux_cu(&binp, phi_dev, fin_dev, fin_dev, rhs_c2, flux_c2);
        gkf_check_cuda();
        struct gkf_err e2_rhs = gkf_compare_range(rhs_c2, rhs_pre_ref, &gr);
        struct gkf_err e2_cpy = gkf_compare_range(flux_c2, flux_pre_ref, &ghost_nosub_r);
        TEST_CHECK(e2_rhs.all_finite && e2_rhs.rel_l2 < 1e-12 && e2_cpy.rel_l2 < 1e-12);

        // Case 3 (fin_ghost == flux_copy_out, fin_ghost_uses_nosub = true, overwrite_rhs = false)
        struct gkyl_array *rhs_c3 = gkf_to_device(pre_ho);
        struct gkyl_array *flux_c3 = gkyl_array_cu_dev_new(GKYL_DOUBLE, 48, ghost_nosub_r.volume);
        gkyl_array_copy_range_to_range(flux_c3, fin_dev, &ghost_nosub_r, &gr);
        binp.overwrite_rhs = false;
        binp.fin_ghost_uses_nosub = true;
        gkyl_gk_collisionless_fused_3x2v_bflux_cu(&binp, phi_dev, fin_dev, flux_c3, rhs_c3, flux_c3);
        gkf_check_cuda();
        struct gkf_err e3_rhs = gkf_compare_range(rhs_c3, rhs_pre_ref, &gr);
        struct gkf_err e3_cpy = gkf_compare_range(flux_c3, flux_pre_ref, &ghost_nosub_r);
        TEST_CHECK(e3_rhs.all_finite && e3_rhs.rel_l2 < 1e-12 && e3_cpy.rel_l2 < 1e-12);
        TEST_MSG(
          "bflux C3 dir=%d e=%d var=%d type=%d rhs=%g cpy=%g", dir, e, var, type, e3_rhs.rel_l2,
          e3_cpy.rel_l2
        );

        gkyl_array_release(f_alias);
        gkyl_array_release(flux_c1);
        gkyl_array_release(rhs_pre_ref);
        gkyl_array_release(flux_pre_ref);
        gkyl_array_release(rhs_c2);
        gkyl_array_release(flux_c2);
        gkyl_array_release(rhs_c3);
        gkyl_array_release(flux_c3);
        gkyl_array_release(rhs_ref);
        gkyl_array_release(flux_ref);
        gkyl_boundary_flux_release(bf);
      }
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
  gkf_setup_release(&s);
}

static void
test_fused_bflux_all_and_aliasing(void)
{
  run_bflux_suite(GKYL_GK_COLLISIONLESS_ES, false);
  run_bflux_suite(GKYL_GK_COLLISIONLESS_ES, true);
  run_bflux_suite(GKYL_GK_COLLISIONLESS_ES_NO_BY, true);
}

static void
test_fused_mpi_shifted_subrange(void)
{
  // Exercise non-1-based MPI-style subranges (lower = {2, 3, 2, 1, 1}) inside a larger
  // extended parent range, verifying both fused advance and aliased bflux Cases 1 & 3.
  gkf_rng = 0x517cc1b727220a95ull;
  int cells[5] = {6, 6, 6, 8, 6};
  struct gkf_setup s;
  gkf_setup_init(&s, cells, true, true);

  int cl[3] = {2, 3, 2}, cu[3] = {5, 5, 4};
  int pl[5] = {2, 3, 2, 1, 1}, pu[5] = {5, 5, 4, 8, 6};
  struct gkyl_range conf_sub, phase_sub;
  gkyl_sub_range_init(&conf_sub, &s.conf_local_ext, cl, cu);
  gkyl_sub_range_init(&phase_sub, &s.phase_local_ext, pl, pu);

  const double charge = -1.1, mass = 0.75;
  struct gkyl_array *fin_ho = gkf_random_array(48, s.phase_local_ext.volume, -1.0, 1.0);
  struct gkyl_array *phi_ho = gkf_random_array(8, s.conf_local_ext.volume, -0.5, 0.5);
  struct gkyl_array *rhs0_ho = gkf_random_array(48, s.phase_local_ext.volume, -0.8, 0.8);
  struct gkyl_array *cfl0_ho = gkf_random_array(1, s.phase_local_ext.volume, 0.1, 0.9);
  struct gkyl_array *fin_dev = gkf_to_device(fin_ho);
  struct gkyl_array *phi_dev = gkf_to_device(phi_ho);

  enum gkyl_gyrokinetic_bc_type bctype_conf[2 * GKYL_MAX_CDIM];
  for (int i = 0; i < 2 * GKYL_MAX_CDIM; ++i) {
    bctype_conf[i] = GKYL_BC_GK_SPECIES_ABSORB;
  }
  bool zf_lo[3] = {true, false, true};
  bool zf_up[3] = {false, true, false};
  bool is_zf[2 * GKYL_MAX_DIM] = {false};
  for (int d = 0; d < 3; ++d) {
    is_zf[d] = zf_lo[d];
    is_zf[d + 5] = zf_up[d];
  }

  enum gkyl_gk_collisionless_type types[2] = {
    GKYL_GK_COLLISIONLESS_ES, GKYL_GK_COLLISIONLESS_ES_NO_BY
  };
  for (int ti = 0; ti < 2; ++ti) {
    enum gkyl_gk_collisionless_type type = types[ti];
    struct gkyl_array *flux_surf_dev =
      gkyl_array_cu_dev_new(GKYL_DOUBLE, 88, s.phase_local_ext.volume);
    gkyl_array_clear(flux_surf_dev, 0.0);
    struct gkyl_array *rhs_ref = gkf_to_device(rhs0_ho);
    struct gkyl_array *cfl_ref = gkf_to_device(cfl0_ho);
    gkyl_array_clear_range(rhs_ref, 0.0, &phase_sub);
    gkyl_array_clear_range(cfl_ref, 0.0, &phase_sub);

    struct gkyl_gk_collisionless_flux *flux_op = gkyl_gk_collisionless_flux_new(
      &s.phase_grid, &s.conf_basis, &s.phase_basis, charge, mass, type, s.gk_geom, s.dg_geom,
      s.gk_dg_geom, s.vel_map, bctype_conf, true
    );
    gkyl_gk_collisionless_flux_surf(
      flux_op, &conf_sub, &phase_sub, &s.conf_local_ext, &s.phase_local_ext, phi_dev, fin_dev,
      flux_surf_dev, cfl_ref
    );
    struct gkyl_dg_gyrokinetic_auxfields aux = {
      .flux_surf = flux_surf_dev,
      .phi = phi_dev,
      .apar = phi_dev,
      .apardot = phi_dev,
    };
    struct gkyl_dg_updater_gyrokinetic *slvr = gkyl_dg_updater_gyrokinetic_new(
      &s.phase_grid, &s.conf_basis, &s.phase_basis, &conf_sub, &phase_sub, is_zf, charge, mass,
      type, s.gk_geom, s.vel_map, &aux, true
    );
    gkyl_dg_updater_gyrokinetic_advance(slvr, &phase_sub, fin_dev, cfl_ref, rhs_ref);
    gkf_check_cuda();

    struct gkyl_array *rhs_fused = gkf_to_device(rhs0_ho);
    struct gkyl_array *cfl_fused = gkf_to_device(cfl0_ho);
    struct gkyl_gk_collisionless_fused_3x2v_inp inp = {
      .phase_grid = s.phase_grid,
      .conf_range = conf_sub,
      .phase_range = phase_sub,
      .conf_ext_range = s.conf_local_ext,
      .phase_ext_range = s.phase_local_ext,
      .charge = charge,
      .mass = mass,
      .scale_fac = 1.0,
      .collless_type = type,
      .overwrite_rhs = true,
      .overwrite_cflrate = true,
      .gk_geom = s.gk_geom,
      .dg_geom = s.dg_geom,
      .gk_dg_geom = s.gk_dg_geom,
      .vel_map = s.vel_map,
    };
    for (int d = 0; d < 3; ++d) {
      inp.zero_flux_lo[d] = zf_lo[d];
      inp.zero_flux_up[d] = zf_up[d];
    }
    gkyl_gk_collisionless_fused_3x2v_advance_cu(&inp, phi_dev, fin_dev, cfl_fused, rhs_fused);
    gkf_check_cuda();

    // Full uncut grid reference cflrate: interior MPI rank upper cuts (pu < cells)
    // must match the uncut domain cellwise without inflating cflrate on cut faces.
    struct gkyl_array *flux_surf_full =
      gkyl_array_cu_dev_new(GKYL_DOUBLE, 88, s.phase_local_ext.volume);
    struct gkyl_array *rhs_full = gkyl_array_cu_dev_new(GKYL_DOUBLE, 48, s.phase_local_ext.volume);
    struct gkyl_array *cfl_full = gkyl_array_cu_dev_new(GKYL_DOUBLE, 1, s.phase_local_ext.volume);
    gkyl_array_clear(flux_surf_full, 0.0);
    gkyl_array_clear(rhs_full, 0.0);
    gkyl_array_clear(cfl_full, 0.0);
    bool no_zf[2 * GKYL_MAX_DIM] = {false};
    gkyl_gk_collisionless_flux_surf(
      flux_op, &s.conf_local, &s.phase_local, &s.conf_local_ext, &s.phase_local_ext, phi_dev,
      fin_dev, flux_surf_full, cfl_full
    );
    struct gkyl_dg_gyrokinetic_auxfields aux_full = {
      .flux_surf = flux_surf_full,
      .phi = phi_dev,
      .apar = phi_dev,
      .apardot = phi_dev,
    };
    struct gkyl_dg_updater_gyrokinetic *slvr_full = gkyl_dg_updater_gyrokinetic_new(
      &s.phase_grid, &s.conf_basis, &s.phase_basis, &s.conf_local, &s.phase_local, no_zf, charge,
      mass, type, s.gk_geom, s.vel_map, &aux_full, true
    );
    gkyl_dg_updater_gyrokinetic_advance(slvr_full, &s.phase_local, fin_dev, cfl_full, rhs_full);
    gkf_check_cuda();

    struct gkyl_gk_collisionless_flux *flux_op_ho = gkyl_gk_collisionless_flux_new(
      &s.phase_grid, &s.conf_basis, &s.phase_basis, charge, mass, type, s.gk_geom_ho, s.dg_geom_ho,
      s.gk_dg_geom_ho, s.vel_map_ho, bctype_conf, false
    );
    struct gkyl_array *flux_surf_sub_ho = gkyl_array_new(GKYL_DOUBLE, 88, s.phase_local_ext.volume);
    struct gkyl_array *cfl_sub_ho = gkyl_array_new(GKYL_DOUBLE, 1, s.phase_local_ext.volume);
    gkyl_array_clear(flux_surf_sub_ho, 0.0);
    gkyl_array_clear(cfl_sub_ho, 0.0);
    gkyl_gk_collisionless_flux_surf(
      flux_op_ho, &conf_sub, &phase_sub, &s.conf_local_ext, &s.phase_local_ext, phi_ho, fin_ho,
      flux_surf_sub_ho, cfl_sub_ho
    );

    struct gkf_err re = gkf_compare_range(rhs_fused, rhs_ref, &phase_sub);
    struct gkf_err ce = gkf_compare_range(cfl_fused, cfl_ref, &phase_sub);
    struct gkf_err cf_fused = gkf_compare_range(cfl_fused, cfl_full, &phase_sub);
    struct gkf_err cf_ref = gkf_compare_range(cfl_ref, cfl_full, &phase_sub);
    struct gkf_err cf_ho = gkf_compare_range(cfl_sub_ho, cfl_full, &phase_sub);
    long rd = gkf_count_diff_outside_range(rhs_fused, rhs0_ho, &s.phase_local_ext, &phase_sub);
    long cd = gkf_count_diff_outside_range(cfl_fused, cfl0_ho, &s.phase_local_ext, &phase_sub);
    printf(
      "\n  [mpi_shifted_t%d] rhs rel_l2=%.2e cfl rel_l2=%.2e vs_full=(%.2e,%.2e,%.2e) out=(%ld,%ld)",
      ti, re.rel_l2, ce.rel_l2, cf_fused.rel_l2, cf_ref.rel_l2, cf_ho.rel_l2, rd, cd
    );
    TEST_CHECK(re.all_finite && re.rel_l2 < 1e-12);
    TEST_CHECK(ce.all_finite && ce.rel_l2 < 1e-13);
    TEST_CHECK(cf_fused.all_finite && cf_fused.rel_l2 < 1e-13);
    TEST_CHECK(cf_ref.all_finite && cf_ref.rel_l2 < 1e-13);
    TEST_CHECK(cf_ho.all_finite && cf_ho.rel_l2 < 1e-13);
    TEST_CHECK(rd == 0 && cd == 0);

    gkyl_array_release(flux_surf_sub_ho);
    gkyl_array_release(cfl_sub_ho);
    gkyl_gk_collisionless_flux_release(flux_op_ho);
    gkyl_dg_updater_gyrokinetic_release(slvr_full);
    gkyl_array_release(flux_surf_full);
    gkyl_array_release(rhs_full);
    gkyl_array_release(cfl_full);

    // Shifted bflux on dir=0..2 lower/upper skin+ghost of phase_sub (Cases 1 & 3).
    struct gkyl_dg_eqn *eqn = gkyl_dg_gyrokinetic_new(
      &s.conf_basis, &s.phase_basis, &conf_sub, &phase_sub, charge, mass, type, s.gk_geom,
      s.vel_map, true
    );
    gkyl_gyrokinetic_set_auxfields(eqn, aux);
    const struct gkyl_dg_eqn *eqns[1] = {eqn};

    for (int dir = 0; dir < 3; ++dir) {
      for (int e = 0; e < 2; ++e) {
        enum gkyl_edge_loc edge = (e == 0) ? GKYL_LOWER_EDGE : GKYL_UPPER_EDGE;
        int sl[5], su[5], gl[5], gu[5];
        for (int d = 0; d < 5; ++d) {
          sl[d] = gl[d] = pl[d];
          su[d] = gu[d] = pu[d];
        }
        if (edge == GKYL_LOWER_EDGE) {
          sl[dir] = su[dir] = pl[dir];
          gl[dir] = gu[dir] = pl[dir] - 1;
        } else {
          sl[dir] = su[dir] = pu[dir];
          gl[dir] = gu[dir] = pu[dir] + 1;
        }
        struct gkyl_range sr, gr, gns;
        gkyl_sub_range_init(&sr, &s.phase_local_ext, sl, su);
        gkyl_sub_range_init(&gr, &s.phase_local_ext, gl, gu);
        gkyl_range_init(&gns, 5, gr.lower, gr.upper);

        gkyl_boundary_flux *bf =
          gkyl_boundary_flux_new(dir, edge, &s.phase_grid, &sr, &gr, 1, eqns, true);
        struct gkyl_array *bf_ref =
          gkyl_array_cu_dev_new(GKYL_DOUBLE, 48, s.phase_local_ext.volume);
        struct gkyl_array *bf_cpy_ref = gkyl_array_cu_dev_new(GKYL_DOUBLE, 48, gns.volume);
        gkyl_array_clear(bf_ref, 0.0);
        gkyl_boundary_flux_advance(bf, fin_dev, bf_ref);
        gkyl_array_copy_range_to_range(bf_cpy_ref, bf_ref, &gns, &gr);

        struct gkyl_gk_collisionless_fused_3x2v_bflux_inp binp = {
          .phase_grid = s.phase_grid,
          .conf_range = conf_sub,
          .conf_ext_range = s.conf_local_ext,
          .phase_ext_range = s.phase_local_ext,
          .skin_r = sr,
          .ghost_r = gr,
          .ghost_nosub_r = gns,
          .dir = dir,
          .edge = edge,
          .charge = charge,
          .mass = mass,
          .collless_type = type,
          .overwrite_rhs = true,
          .fin_ghost_uses_nosub = false,
          .gk_geom = s.gk_geom,
          .dg_geom = s.dg_geom,
          .gk_dg_geom = s.gk_dg_geom,
          .vel_map = s.vel_map,
        };
        struct gkyl_array *f_al = gkf_to_device(fin_ho);
        struct gkyl_array *cpy_c1 = gkyl_array_cu_dev_new(GKYL_DOUBLE, 48, gns.volume);
        gkyl_gk_collisionless_fused_3x2v_bflux_cu(&binp, phi_dev, f_al, f_al, f_al, cpy_c1);
        gkf_check_cuda();

        struct gkf_err e1r = gkf_compare_range(f_al, bf_ref, &gr);
        struct gkf_err e1c = gkf_compare_range(cpy_c1, bf_cpy_ref, &gns);
        long e1o = gkf_count_diff_outside_range(f_al, fin_ho, &s.phase_local_ext, &gr);
        TEST_CHECK(e1r.all_finite && e1r.rel_l2 < 1e-12 && e1c.rel_l2 < 1e-12 && e1o == 0);
        TEST_MSG(
          "shifted bflux ti=%d dir=%d e=%d r=%g c=%g out=%ld", ti, dir, e, e1r.rel_l2, e1c.rel_l2,
          e1o
        );

        gkyl_array_release(f_al);
        gkyl_array_release(cpy_c1);
        gkyl_array_release(bf_ref);
        gkyl_array_release(bf_cpy_ref);
        gkyl_boundary_flux_release(bf);
      }
    }

    gkyl_dg_eqn_release(eqn);
    gkyl_dg_updater_gyrokinetic_release(slvr);
    gkyl_gk_collisionless_flux_release(flux_op);
    gkyl_array_release(flux_surf_dev);
    gkyl_array_release(rhs_ref);
    gkyl_array_release(cfl_ref);
    gkyl_array_release(rhs_fused);
    gkyl_array_release(cfl_fused);
  }

  gkyl_array_release(fin_dev);
  gkyl_array_release(phi_dev);
  gkyl_array_release(fin_ho);
  gkyl_array_release(phi_ho);
  gkyl_array_release(rhs0_ho);
  gkyl_array_release(cfl0_ho);
  gkf_setup_release(&s);
}

#else

static void
test_fused_no_cuda(void)
{
  TEST_CHECK(true);
}

#endif

TEST_LIST = {
#ifdef GKYL_HAVE_CUDA
  {"fused_es_sheared", test_fused_es_sheared},
  {"fused_es_noby_sheared", test_fused_es_noby_sheared},
  {"fused_zero_flux_and_ties", test_fused_zero_flux_and_ties},
  {"fused_edge_shapes_and_gates", test_fused_edge_shapes_and_gates},
  {"fused_bflux_all_and_aliasing", test_fused_bflux_all_and_aliasing},
  {"fused_mpi_shifted_subrange", test_fused_mpi_shifted_subrange},
#else
  {"fused_no_cuda", test_fused_no_cuda},
#endif
  {NULL, NULL}
};
