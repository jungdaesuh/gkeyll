// Tests of the fused 2x3v p2 LBO Vlasov device path (vlasov/zero/dg_lbo_vlasov_2x3v_p2_cu.cu),
// which gkyl_dg_updater_lbo_vlasov_advance selects on the GPU for the p2 serendipity configuration
// and phase bases only in a build with GKYL_LBO_FUSED_2X3V_P2 (see dg_updater_lbo_vlasov.c); the
// tests call the fused launcher directly, so they hold in either build. Each test compares the
// fused path with three references on the same inputs and initial RHS/CFL arrays: the updater on
// the host (the generated kernels as built for the CPU), the stock device path (the drag and
// diffusion equations in two hyper-DG passes), and a strict-IEEE oracle (the generated kernels
// compiled into this file without -ffast-math, driven like the two hyper-DG passes).
//
// At a configuration node where a drag face speed is zero to round-off the upwind choice depends on
// the arithmetic: the fused path takes the strict-IEEE choice of the generated source, the stock
// device and host builds the choice of their compiled (possibly FMA-contracted) code. The node-tie
// tests assert agreement with the stock device path on every cell, the cells with a drag-face node
// speed within LBO2_TIE_BAND of zero (relative to its terms) included, and with the host updater on
// the other cells (the host build's choice at ties differs from both device paths); the CFL rate
// does not depend on the upwind choice and is asserted everywhere. test_lbo2_generic_fallback runs
// supported bases outside the fused path through the device updater.
#include <acutest.h>
#include <assert.h>
#include <fenv.h>
#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_lbo_vlasov_diff.h>
#include <gkyl_dg_lbo_vlasov_drag.h>
#include <gkyl_dg_lbo_vlasov_2x3v_p2_priv.h>
#include <gkyl_dg_updater_lbo_vlasov.h>
#include <gkyl_hyper_dg.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>

#include "gkyl_unit_array_compare_priv.h"

#ifdef GKYL_HAVE_CUDA

struct lbo2_setup {
  struct gkyl_rect_grid pgrid, cgrid;
  struct gkyl_basis pbasis, cbasis;
  struct gkyl_range plocal, plocal_ext, clocal, clocal_ext;
  struct gkyl_array *f, *nu_drag, *prim_drag, *nu_diff, *prim_diff;
  struct gkyl_array *f_d, *nu_drag_d, *prim_drag_d, *nu_diff_d, *prim_diff_d;
  double vi_max[3], vmax_sq;
};

#pragma GCC push_options
// Strict IEEE binary64 for the oracle: no value-changing optimizations and no FMA contraction
// (whatever ARCH_FLAGS the test is built with).
#pragma GCC optimize("no-fast-math", "fp-contract=off")
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated"
#import <gkyl_basis_ser_5x_p2_upwind_quad_to_modal.h>
#import <gkyl_basis_ser_5x_p2_surfx3_eval_quad.h>
#import <gkyl_basis_ser_5x_p2_surfx4_eval_quad.h>
#import <gkyl_basis_ser_5x_p2_surfx5_eval_quad.h>
#pragma GCC diagnostic pop
#define lbo_vlasov_drag_vol_2x3v_ser_p2 lbo2_strict_drag_vol
#define lbo_vlasov_drag_surfvx_2x3v_ser_p2 lbo2_strict_drag_surfvx
#define lbo_vlasov_drag_surfvy_2x3v_ser_p2 lbo2_strict_drag_surfvy
#define lbo_vlasov_drag_surfvz_2x3v_ser_p2 lbo2_strict_drag_surfvz
#define lbo_vlasov_drag_boundary_surfvx_2x3v_ser_p2 lbo2_strict_drag_boundary_surfvx
#define lbo_vlasov_drag_boundary_surfvy_2x3v_ser_p2 lbo2_strict_drag_boundary_surfvy
#define lbo_vlasov_drag_boundary_surfvz_2x3v_ser_p2 lbo2_strict_drag_boundary_surfvz
#define lbo_vlasov_diff_vol_2x3v_ser_p2 lbo2_strict_diff_vol
#define lbo_vlasov_diff_surfvx_2x3v_ser_p2 lbo2_strict_diff_surfvx
#define lbo_vlasov_diff_surfvy_2x3v_ser_p2 lbo2_strict_diff_surfvy
#define lbo_vlasov_diff_surfvz_2x3v_ser_p2 lbo2_strict_diff_surfvz
#define lbo_vlasov_diff_boundary_surfvx_2x3v_ser_p2 lbo2_strict_diff_boundary_surfvx
#define lbo_vlasov_diff_boundary_surfvy_2x3v_ser_p2 lbo2_strict_diff_boundary_surfvy
#define lbo_vlasov_diff_boundary_surfvz_2x3v_ser_p2 lbo2_strict_diff_boundary_surfvz
#include <lbo_vlasov_drag_vol_2x3v_ser_p2.c>
#include <lbo_vlasov_drag_surfvx_2x3v_ser_p2.c>
#include <lbo_vlasov_drag_surfvy_2x3v_ser_p2.c>
#include <lbo_vlasov_drag_surfvz_2x3v_ser_p2.c>
#include <lbo_vlasov_drag_boundary_surfvx_2x3v_ser_p2.c>
#include <lbo_vlasov_drag_boundary_surfvy_2x3v_ser_p2.c>
#include <lbo_vlasov_drag_boundary_surfvz_2x3v_ser_p2.c>
#include <lbo_vlasov_diff_vol_2x3v_ser_p2.c>
#include <lbo_vlasov_diff_surfvx_2x3v_ser_p2.c>
#include <lbo_vlasov_diff_surfvy_2x3v_ser_p2.c>
#include <lbo_vlasov_diff_surfvz_2x3v_ser_p2.c>
#include <lbo_vlasov_diff_boundary_surfvx_2x3v_ser_p2.c>
#include <lbo_vlasov_diff_boundary_surfvy_2x3v_ser_p2.c>
#include <lbo_vlasov_diff_boundary_surfvz_2x3v_ser_p2.c>

typedef double (*lbo2_vol_t)(
  const double *w, const double *dxv, const double *nu, const double *prim, const double *f,
  double *out
);
typedef double (*lbo2_surf_t)(
  const double *w, const double *dxv, const double *nu, const double *prim, const double *fl,
  const double *fc, const double *fr, double *out
);
typedef double (*lbo2_boundary_surf_t)(
  const double *w, const double *dxv, const double *nu, const double *prim, int edge,
  const double *fskin, const double *fedge, double *out
);

struct lbo2_strict_term {
  lbo2_vol_t vol;
  lbo2_surf_t surf[3];
  lbo2_boundary_surf_t boundary_surf[3];
};

static const struct lbo2_strict_term lbo2_strict_drag = {
  lbo2_strict_drag_vol,
  {lbo2_strict_drag_surfvx, lbo2_strict_drag_surfvy, lbo2_strict_drag_surfvz},
  {lbo2_strict_drag_boundary_surfvx, lbo2_strict_drag_boundary_surfvy,
   lbo2_strict_drag_boundary_surfvz}
};
static const struct lbo2_strict_term lbo2_strict_diff = {
  lbo2_strict_diff_vol,
  {lbo2_strict_diff_surfvx, lbo2_strict_diff_surfvy, lbo2_strict_diff_surfvz},
  {lbo2_strict_diff_boundary_surfvx, lbo2_strict_diff_boundary_surfvy,
   lbo2_strict_diff_boundary_surfvz}
};

static double
lbo2_strict_canary(double a, double b)
{
  return (a + b) - b;
}

// a * a - c: 0 when the product is rounded, 2^-54 when it is fused into the subtraction, for
// a = 1 + 2^-27 and c = 1 + 2^-26.
static double
lbo2_strict_fma_canary(double a, double c)
{
  return a * a - c;
}

static bool
lbo2_admitted(const double *nu, const double *prim, const double vi_max[3], double vmax_sq)
{
  for (int d = 0; d < 3; ++d) {
    if (fabs(prim[d * 8] / nu[0]) > vi_max[d]) {
      return false;
    }
  }
  return (prim[24] > 0.) && (prim[24] / nu[0] < vmax_sq);
}

static double
lbo2_strict_term_cell(
  const struct lbo2_strict_term *term, const struct lbo2_setup *s,
  const struct gkyl_range *update_rng, const int *idx, const double *nu, const double *prim,
  double *out
)
{
  double w[5];
  gkyl_rect_grid_cell_center(&s->pgrid, idx, w);
  const double *fc = gkyl_array_cfetch(s->f, gkyl_range_idx(update_rng, idx));
  double cfl = term->vol(w, s->pgrid.dx, nu, prim, fc, out);
  for (int d = 0; d < 3; ++d) {
    const int dir = 2 + d;
    int nbr[5];
    memcpy(nbr, idx, sizeof nbr);
    if (idx[dir] == update_rng->lower[dir] || idx[dir] == update_rng->upper[dir]) {
      const int edge = idx[dir] == update_rng->lower[dir] ? -1 : 1;
      nbr[dir] = idx[dir] - edge;
      const double *fe = gkyl_array_cfetch(s->f, gkyl_range_idx(update_rng, nbr));
      cfl += term->boundary_surf[d](w, s->pgrid.dx, nu, prim, edge, fc, fe, out);
    } else {
      nbr[dir] = idx[dir] - 1;
      const double *fl = gkyl_array_cfetch(s->f, gkyl_range_idx(update_rng, nbr));
      nbr[dir] = idx[dir] + 1;
      const double *fr = gkyl_array_cfetch(s->f, gkyl_range_idx(update_rng, nbr));
      cfl += term->surf[d](w, s->pgrid.dx, nu, prim, fl, fc, fr, out);
    }
  }
  return cfl;
}

static void
lbo2_run_strict(
  const struct lbo2_setup *s, const struct gkyl_range *update_rng, struct gkyl_array *rhs,
  struct gkyl_array *cfl
)
{
  fenv_t env;
  fegetenv(&env);
  fesetenv(FE_DFL_ENV);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, update_rng);
  while (gkyl_range_iter_next(&iter)) {
    const long linc = gkyl_range_idx(update_rng, iter.idx);
    const long cidx = gkyl_range_idx(&s->clocal, iter.idx);
    const double *nu_drag = gkyl_array_cfetch(s->nu_drag, cidx);
    const double *prim_drag = gkyl_array_cfetch(s->prim_drag, cidx);
    const double *nu_diff = gkyl_array_cfetch(s->nu_diff, cidx);
    const double *prim_diff = gkyl_array_cfetch(s->prim_diff, cidx);
    double *out = gkyl_array_fetch(rhs, linc);
    double *cfl_c = gkyl_array_fetch(cfl, linc);
    if (lbo2_admitted(nu_drag, prim_drag, s->vi_max, s->vmax_sq)) {
      cfl_c[0] +=
        lbo2_strict_term_cell(&lbo2_strict_drag, s, update_rng, iter.idx, nu_drag, prim_drag, out);
    }
    if (lbo2_admitted(nu_diff, prim_diff, s->vi_max, s->vmax_sq)) {
      cfl_c[0] +=
        lbo2_strict_term_cell(&lbo2_strict_diff, s, update_rng, iter.idx, nu_diff, prim_diff, out);
    }
  }
  fesetenv(&env);
}

struct lbo2_diff {
  double rel_l2, max_abs, ref_max;
  long nonfinite, cells_off;
};

static struct lbo2_diff
lbo2_compare(
  const struct gkyl_array *got, const struct gkyl_array *ref, const struct gkyl_range *ext_rng,
  const struct gkyl_range *update_rng, double cell_tol
)
{
  const struct gkyl_unit_array_diff diff = gkyl_unit_array_compare(ref, got, ext_rng, update_rng);
  struct lbo2_diff res = {diff.rel_l2, diff.max_abs, diff.ref_max, diff.nonfinite, 0};
  const double *g = got->data, *r = ref->data;
  const long nc = got->ncomp;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, update_rng);
  while (gkyl_range_iter_next(&iter)) {
    const long cell = gkyl_range_idx(ext_rng, iter.idx);
    double cell_diff = 0.0, cell_mag = 0.0;
    for (long k = cell * nc; k < (cell + 1) * nc; ++k) {
      if (isfinite(g[k]) && isfinite(r[k])) {
        cell_diff = fmax(cell_diff, fabs(g[k] - r[k]));
        cell_mag = fmax(cell_mag, fmax(fabs(g[k]), fabs(r[k])));
      }
    }
    res.cells_off += cell_diff > cell_tol * cell_mag;
  }
  return res;
}
#pragma GCC pop_options

static double
lbo2_rand(uint64_t *state)
{
  *state = *state * 6364136223846793005ULL + 1442695040888963407ULL;
  return 2.0 * ((double)(*state >> 11) / 9007199254740992.0) - 1.0;
}

static void
lbo2_fill_rand(struct gkyl_array *arr, uint64_t seed)
{
  double *d = arr->data;
  for (long i = 0; i < (long)(arr->size * arr->ncomp); ++i) {
    d[i] = lbo2_rand(&seed);
  }
}

static void
lbo2_cell_inputs(uint64_t *state, const double vi_max[3], double *nu, double *prim)
{
  nu[0] = 1.5 + 0.5 * lbo2_rand(state);
  for (int m = 1; m < 8; ++m) {
    nu[m] = 0.1 * lbo2_rand(state);
  }
  for (int d = 0; d < 3; ++d) {
    prim[d * 8] = nu[0] * 0.4 * vi_max[d] * lbo2_rand(state);
    for (int m = 1; m < 8; ++m) {
      prim[d * 8 + m] = 0.05 * lbo2_rand(state);
    }
  }
  prim[24] = nu[0] * (0.5 + 0.2 * lbo2_rand(state));
  for (int m = 1; m < 8; ++m) {
    prim[24 + m] = 0.05 * lbo2_rand(state);
  }
}

static void
lbo2_to_device(struct lbo2_setup *s)
{
  gkyl_array_copy(s->f_d, s->f);
  gkyl_array_copy(s->nu_drag_d, s->nu_drag);
  gkyl_array_copy(s->prim_drag_d, s->prim_drag);
  gkyl_array_copy(s->nu_diff_d, s->nu_diff);
  gkyl_array_copy(s->prim_diff_d, s->prim_diff);
}

static void
lbo2_setup_init(
  struct lbo2_setup *s, const int ccells[2], const int vcells[3], const double vlower[3],
  uint64_t seed, bool same_inputs
)
{
  double lower[5] = {0.0, 0.0, vlower[0], vlower[1], vlower[2]};
  double upper[5] = {1.0, 1.0, 0.0, 0.0, 0.0};
  int cells[5] = {ccells[0], ccells[1], vcells[0], vcells[1], vcells[2]};
  int ghost[5] = {1, 1, 0, 0, 0};
  for (int d = 0; d < 3; ++d) {
    upper[2 + d] = vlower[d] + 0.5 * vcells[d];
  }
  gkyl_rect_grid_init(&s->pgrid, 5, lower, upper, cells);
  gkyl_rect_grid_init(&s->cgrid, 2, lower, upper, cells);
  gkyl_create_grid_ranges(&s->pgrid, ghost, &s->plocal_ext, &s->plocal);
  gkyl_create_grid_ranges(&s->cgrid, ghost, &s->clocal_ext, &s->clocal);
  gkyl_cart_modal_serendip(&s->pbasis, 5, 2);
  gkyl_cart_modal_serendip(&s->cbasis, 2, 2);
  s->vmax_sq = -1.0;
  for (int d = 0; d < 3; ++d) {
    s->vi_max[d] = upper[2 + d];
    s->vmax_sq = fmax(s->vmax_sq, pow(upper[2 + d], 2));
  }

  const int nb = s->pbasis.num_basis, nc = s->cbasis.num_basis;
  s->f = gkyl_array_new(GKYL_DOUBLE, nb, s->plocal_ext.volume);
  s->nu_drag = gkyl_array_new(GKYL_DOUBLE, nc, s->clocal_ext.volume);
  s->prim_drag = gkyl_array_new(GKYL_DOUBLE, 4 * nc, s->clocal_ext.volume);
  s->nu_diff = gkyl_array_new(GKYL_DOUBLE, nc, s->clocal_ext.volume);
  s->prim_diff = gkyl_array_new(GKYL_DOUBLE, 4 * nc, s->clocal_ext.volume);
  lbo2_fill_rand(s->f, seed);
  uint64_t state = seed ^ 0x2545f4914f6cdd1dULL;
  for (long c = 0; c < s->clocal_ext.volume; ++c) {
    double *nu_drag = gkyl_array_fetch(s->nu_drag, c),
           *prim_drag = gkyl_array_fetch(s->prim_drag, c);
    double *nu_diff = gkyl_array_fetch(s->nu_diff, c),
           *prim_diff = gkyl_array_fetch(s->prim_diff, c);
    lbo2_cell_inputs(&state, s->vi_max, nu_drag, prim_drag);
    if (same_inputs) {
      memcpy(nu_diff, nu_drag, nc * sizeof(double));
      memcpy(prim_diff, prim_drag, 4 * nc * sizeof(double));
    } else {
      lbo2_cell_inputs(&state, s->vi_max, nu_diff, prim_diff);
    }
  }

  s->f_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, nb, s->plocal_ext.volume);
  s->nu_drag_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, nc, s->clocal_ext.volume);
  s->prim_drag_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, 4 * nc, s->clocal_ext.volume);
  s->nu_diff_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, nc, s->clocal_ext.volume);
  s->prim_diff_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, 4 * nc, s->clocal_ext.volume);
  lbo2_to_device(s);
}

static void
lbo2_setup_release(struct lbo2_setup *s)
{
  gkyl_array_release(s->f);
  gkyl_array_release(s->nu_drag);
  gkyl_array_release(s->prim_drag);
  gkyl_array_release(s->nu_diff);
  gkyl_array_release(s->prim_diff);
  gkyl_array_release(s->f_d);
  gkyl_array_release(s->nu_drag_d);
  gkyl_array_release(s->prim_drag_d);
  gkyl_array_release(s->nu_diff_d);
  gkyl_array_release(s->prim_diff_d);
}

static void
lbo2_init_out(const struct lbo2_setup *s, struct gkyl_array **rhs, struct gkyl_array **cfl)
{
  *rhs = gkyl_array_new(GKYL_DOUBLE, s->pbasis.num_basis, s->plocal_ext.volume);
  *cfl = gkyl_array_new(GKYL_DOUBLE, 1, s->plocal_ext.volume);
  lbo2_fill_rand(*rhs, 0x5bd1e995ULL);
  double *c = (*cfl)->data;
  for (long i = 0; i < (long)(*cfl)->size; ++i) {
    c[i] = 0.25 + 0.001 * (double)(i % 7);
  }
}

static struct gkyl_array *
lbo2_clone(const struct gkyl_array *arr)
{
  struct gkyl_array *c = gkyl_array_new(GKYL_DOUBLE, arr->ncomp, arr->size);
  return gkyl_array_copy(c, arr);
}

// The paths a test runs: the fused launcher, the updater on the device (the fused path or the
// hyper-DG passes, as the library's dispatch decides) and the updater on the host.
enum lbo2_path { LBO2_FUSED, LBO2_DEVICE_UPDATER, LBO2_HOST_UPDATER };

static void
lbo2_run_updater(
  struct lbo2_setup *s, enum lbo2_path path, bool shared_inputs,
  const struct gkyl_range *update_rng, int nadvance, void (*edit)(struct lbo2_setup *s),
  struct gkyl_array *rhs, struct gkyl_array *cfl
)
{
  const bool use_gpu = path != LBO2_HOST_UPDATER;
  struct gkyl_dg_lbo_vlasov_drag_auxfields drag_inp = {
    .nuSum = use_gpu ? s->nu_drag_d : s->nu_drag,
    .nuPrimMomsSum = use_gpu ? s->prim_drag_d : s->prim_drag,
  };
  struct gkyl_dg_lbo_vlasov_diff_auxfields diff_inp = {
    .nuSum = shared_inputs ? drag_inp.nuSum : (use_gpu ? s->nu_diff_d : s->nu_diff),
    .nuPrimMomsSum = shared_inputs ? drag_inp.nuPrimMomsSum :
                                     (use_gpu ? s->prim_diff_d : s->prim_diff),
  };
  gkyl_dg_updater_collisions *up = gkyl_dg_updater_lbo_vlasov_new(
    &s->pgrid, &s->cbasis, &s->pbasis, &s->clocal, &drag_inp, &diff_inp, use_gpu
  );
  struct gkyl_array *rhs_u = rhs, *cfl_u = cfl;
  if (use_gpu) {
    rhs_u = gkyl_array_cu_dev_new(GKYL_DOUBLE, rhs->ncomp, rhs->size);
    cfl_u = gkyl_array_cu_dev_new(GKYL_DOUBLE, cfl->ncomp, cfl->size);
    gkyl_array_copy(rhs_u, rhs);
    gkyl_array_copy(cfl_u, cfl);
  }
  for (int k = 0; k < nadvance; ++k) {
    if (k > 0 && edit) {
      edit(s);
    }
    if (path == LBO2_FUSED) {
      gkyl_dg_lbo_vlasov_2x3v_p2_advance_cu(
        &s->pgrid, &s->clocal, drag_inp, diff_inp, update_rng, s->f_d, cfl_u, rhs_u
      );
    } else {
      gkyl_dg_updater_lbo_vlasov_advance(up, update_rng, use_gpu ? s->f_d : s->f, cfl_u, rhs_u);
    }
  }
  if (use_gpu) {
    gkyl_array_copy(rhs, rhs_u);
    gkyl_array_copy(cfl, cfl_u);
    gkyl_array_release(rhs_u);
    gkyl_array_release(cfl_u);
  }
  struct gkyl_dg_updater_lbo_vlasov_tm tm = gkyl_dg_updater_lbo_vlasov_get_tm(up);
  TEST_CHECK(tm.drag_tm >= 0.0 && tm.diff_tm >= 0.0);
  gkyl_dg_updater_lbo_vlasov_release(up);
}

static void
lbo2_run_hyper_dg(
  struct lbo2_setup *s, const struct gkyl_range *update_rng, int nadvance,
  void (*edit)(struct lbo2_setup *s), struct gkyl_array *rhs, struct gkyl_array *cfl
)
{
  struct gkyl_dg_eqn *drag =
    gkyl_dg_lbo_vlasov_drag_new(&s->cbasis, &s->pbasis, &s->clocal, &s->pgrid, true);
  gkyl_lbo_vlasov_drag_set_auxfields(
    drag,
    (struct gkyl_dg_lbo_vlasov_drag_auxfields){
      .nuSum = s->nu_drag_d,
      .nuPrimMomsSum = s->prim_drag_d,
    }
  );
  struct gkyl_dg_eqn *diff =
    gkyl_dg_lbo_vlasov_diff_new(&s->cbasis, &s->pbasis, &s->clocal, &s->pgrid, true);
  gkyl_lbo_vlasov_diff_set_auxfields(
    diff,
    (struct gkyl_dg_lbo_vlasov_diff_auxfields){
      .nuSum = s->nu_diff_d,
      .nuPrimMomsSum = s->prim_diff_d,
    }
  );
  int up_dirs[GKYL_MAX_DIM] = {2, 3, 4}, zero_flux[2 * GKYL_MAX_DIM] = {0};
  for (int d = 2; d < 5; ++d) {
    zero_flux[d] = zero_flux[d + 5] = 1;
  }
  gkyl_hyper_dg *hdg_drag =
    gkyl_hyper_dg_new(&s->pgrid, &s->pbasis, drag, 3, up_dirs, zero_flux, 1, true);
  gkyl_hyper_dg *hdg_diff =
    gkyl_hyper_dg_new(&s->pgrid, &s->pbasis, diff, 3, up_dirs, zero_flux, 1, true);
  struct gkyl_array *rhs_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, rhs->ncomp, rhs->size);
  struct gkyl_array *cfl_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, cfl->ncomp, cfl->size);
  gkyl_array_copy(rhs_d, rhs);
  gkyl_array_copy(cfl_d, cfl);
  for (int k = 0; k < nadvance; ++k) {
    if (k > 0 && edit) {
      edit(s);
    }
    gkyl_hyper_dg_advance(hdg_drag, update_rng, s->f_d, cfl_d, rhs_d);
    gkyl_hyper_dg_advance(hdg_diff, update_rng, s->f_d, cfl_d, rhs_d);
  }
  gkyl_array_copy(rhs, rhs_d);
  gkyl_array_copy(cfl, cfl_d);
  gkyl_array_release(rhs_d);
  gkyl_array_release(cfl_d);
  gkyl_hyper_dg_release(hdg_drag);
  gkyl_hyper_dg_release(hdg_diff);
  gkyl_dg_eqn_release(drag);
  gkyl_dg_eqn_release(diff);
}

// Weights of the configuration modes in the generated kernels' upwind test at node a = 3 ix + iy
// (ix, iy: Gauss points 0, 1, 2 along x and y), with the kernels' literal digits.
static const double lbo2_node_w[9][8] = {
  {0.25, -0.33541019662496785, -0.33541019662496785, 0.45, 0.22360679774997858, 0.22360679774997858,
   -0.3, -0.3},
  {0.25, -0.33541019662496785, 0.0, 0.0, 0.22360679774997858, -0.2795084971874732, 0.0, 0.375},
  {0.25, -0.33541019662496785, 0.33541019662496785, -0.45, 0.22360679774997858, 0.22360679774997858,
   0.3, -0.3},
  {0.25, 0.0, -0.33541019662496785, 0.0, -0.2795084971874732, 0.22360679774997858, 0.375, 0.0},
  {0.25, 0.0, 0.0, 0.0, -0.2795084971874732, -0.2795084971874732, 0.0, 0.0},
  {0.25, 0.0, 0.33541019662496785, 0.0, -0.2795084971874732, 0.22360679774997858, -0.375, 0.0},
  {0.25, 0.33541019662496785, -0.33541019662496785, -0.45, 0.22360679774997858, 0.22360679774997858,
   -0.3, 0.3},
  {0.25, 0.33541019662496785, 0.0, 0.0, 0.22360679774997858, -0.2795084971874732, 0.0, -0.375},
  {0.25, 0.33541019662496785, 0.33541019662496785, 0.45, 0.22360679774997858, 0.22360679774997858,
   0.3, 0.3}
};

// Relative band of a node tie: a drag face whose upwind test at some configuration node sums to
// within LBO2_TIE_BAND of zero, relative to the sum of its terms' magnitudes, may be upwinded
// differently by the strict and the FMA-contracted arithmetic. Far above that difference (a few
// ULPs of the terms), far below the sums of generic inputs.
#define LBO2_TIE_BAND 1e-12

// Whether the drag face of a cell with drag inputs nu, nu*u_d (direction d), cell-center velocity
// w and width dv, on its lower (side 0) or upper (side 1) side, has a node tie. The face speed of
// configuration mode k is nu_k (2 w -/+ dv) - 2 nu u_d,k (the generated kernels' alphaDrSurf).
static bool
lbo2_face_has_tie(const double *nu, const double *nuU_d, double w, double dv, int side)
{
  double alpha[8];
  for (int k = 0; k < 8; ++k) {
    alpha[k] = nu[k] * (2.0 * w + (side ? dv : -dv)) - 2.0 * nuU_d[k];
  }
  for (int a = 0; a < 9; ++a) {
    long double sum = 0.0L, mag = 0.0L;
    for (int k = 0; k < 8; ++k) {
      sum += (long double)lbo2_node_w[a][k] * alpha[k];
      mag += fabsl((long double)lbo2_node_w[a][k] * alpha[k]);
    }
    if (fabsl(sum) <= LBO2_TIE_BAND * mag) {
      return true;
    }
  }
  return false;
}

// Per cell of plocal_ext (by its linear index), whether the cell is in update_rng, admits the drag
// term and has a drag face with a node tie: the cells whose RHS may differ between the strict and
// the contracted upwind choices. Caller frees.
static bool *
lbo2_tie_cells(const struct lbo2_setup *s, const struct gkyl_range *update_rng, long *count)
{
  bool *tie = gkyl_malloc(sizeof(bool) * s->plocal_ext.volume);
  memset(tie, 0, sizeof(bool) * s->plocal_ext.volume);
  *count = 0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, update_rng);
  while (gkyl_range_iter_next(&iter)) {
    const long cidx = gkyl_range_idx(&s->clocal, iter.idx);
    const double *nu = gkyl_array_cfetch(s->nu_drag, cidx);
    const double *prim = gkyl_array_cfetch(s->prim_drag, cidx);
    if (!lbo2_admitted(nu, prim, s->vi_max, s->vmax_sq)) {
      continue;
    }
    double xc[5];
    gkyl_rect_grid_cell_center(&s->pgrid, iter.idx, xc);
    bool has = false;
    for (int d = 0; d < 3 && !has; ++d) {
      const int dir = 2 + d;
      for (int side = 0; side < 2 && !has; ++side) {
        // Zero-flux velocity boundaries of the update range have no face.
        const bool edge = side == 0 ? iter.idx[dir] == update_rng->lower[dir] :
                                      iter.idx[dir] == update_rng->upper[dir];
        if (!edge) {
          has = lbo2_face_has_tie(nu, prim + 8 * d, xc[dir], s->pgrid.dx[dir], side);
        }
      }
    }
    if (has) {
      tie[gkyl_range_idx(&s->plocal_ext, iter.idx)] = true;
      *count += 1;
    }
  }
  return tie;
}

// Asserts that got and ref agree per cell (largest entry difference at most 1e-12 of the cell's
// largest magnitude) on every cell of update_rng outside tie, and reports the tie cells that differ.
static void
lbo2_report_ties(
  const char *label, const char *what, const struct gkyl_array *got, const struct gkyl_array *ref,
  const struct gkyl_range *ext_rng, const struct gkyl_range *update_rng, const bool *tie,
  long num_tie
)
{
  long off = 0, tie_off = 0, nonfinite = 0, checked = 0;
  const long nc = got->ncomp;
  const double *g = got->data, *r = ref->data;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, update_rng);
  while (gkyl_range_iter_next(&iter)) {
    const long cell = gkyl_range_idx(ext_rng, iter.idx);
    double cell_diff = 0.0, cell_mag = 0.0;
    for (long k = cell * nc; k < (cell + 1) * nc; ++k) {
      if (!isfinite(g[k]) || !isfinite(r[k])) {
        nonfinite += 1;
      } else {
        cell_diff = fmax(cell_diff, fabs(g[k] - r[k]));
        cell_mag = fmax(cell_mag, fmax(fabs(g[k]), fabs(r[k])));
      }
    }
    const bool is_off = cell_diff > 1e-12 * cell_mag;
    if (tie[cell]) {
      tie_off += is_off;
    } else {
      checked += 1;
      off += is_off;
    }
  }
  printf(
    "  [%s, %s] cells checked %ld, off %ld; node-tie cells %ld, of which differ %ld (reported)\n",
    label, what, checked, off, num_tie, tie_off
  );
  TEST_CHECK(nonfinite == 0 && off == 0 && checked > 0);
  TEST_MSG(
    "%s, %s: %ld of %ld checked cells differ, %ld nonfinite", label, what, off, checked, nonfinite
  );
}

static void
lbo2_report(
  const char *label, const char *what, const struct gkyl_array *got, const struct gkyl_array *ref,
  const struct gkyl_range *ext_rng, const struct gkyl_range *update_rng, double tol, bool must_agree
)
{
  const struct lbo2_diff d = lbo2_compare(got, ref, ext_rng, update_rng, 1e-12);
  printf(
    "  [%s, %s] rel_l2 %.2e, max_abs %.2e (max |ref| %.2e), cells off %ld%s\n", label, what,
    d.rel_l2, d.max_abs, d.ref_max, d.cells_off, must_agree ? "" : " (reported, not asserted)"
  );
  if (must_agree) {
    TEST_CHECK(d.nonfinite == 0 && d.rel_l2 <= tol && d.cells_off == 0);
    TEST_MSG(
      "%s, %s: rel_l2 %.3e (tolerance %.1e), max_abs %.3e, %ld cells off, %ld nonfinite", label,
      what, d.rel_l2, tol, d.max_abs, d.cells_off, d.nonfinite
    );
  }
}

static void
lbo2_check_paths(
  const char *label, struct lbo2_setup *s, const struct gkyl_range *update_rng, int nadvance,
  void (*edit)(struct lbo2_setup *s), void (*reset)(struct lbo2_setup *s), bool production_agrees,
  bool zero_initial
)
{
  struct gkyl_array *rhs0, *cfl0;
  lbo2_init_out(s, &rhs0, &cfl0);
  if (zero_initial) {
    gkyl_array_clear(rhs0, 0.0);
    gkyl_array_clear(cfl0, 0.0);
  }
  struct gkyl_array *rhs_fused = lbo2_clone(rhs0), *cfl_fused = lbo2_clone(cfl0);
  struct gkyl_array *rhs_host = lbo2_clone(rhs0), *cfl_host = lbo2_clone(cfl0);
  struct gkyl_array *rhs_stock = lbo2_clone(rhs0), *cfl_stock = lbo2_clone(cfl0);
  struct gkyl_array *rhs_strict = lbo2_clone(rhs0), *cfl_strict = lbo2_clone(cfl0);

  lbo2_run_updater(s, LBO2_FUSED, false, update_rng, nadvance, edit, rhs_fused, cfl_fused);
  if (reset) {
    reset(s);
  }
  lbo2_run_updater(s, LBO2_HOST_UPDATER, false, update_rng, nadvance, edit, rhs_host, cfl_host);
  if (reset) {
    reset(s);
  }
  lbo2_run_hyper_dg(s, update_rng, nadvance, edit, rhs_stock, cfl_stock);
  if (reset) {
    reset(s);
  }
  for (int k = 0; k < nadvance; ++k) {
    if (k > 0 && edit) {
      edit(s);
    }
    lbo2_run_strict(s, update_rng, rhs_strict, cfl_strict);
  }

  printf("\n");
  lbo2_report(
    label, "fused rhs vs strict oracle", rhs_fused, rhs_strict, &s->plocal_ext, update_rng, 1e-14,
    true
  );
  lbo2_report(
    label, "fused cfl vs strict oracle", cfl_fused, cfl_strict, &s->plocal_ext, update_rng, 1e-14,
    true
  );
  lbo2_report(
    label, "fused cfl vs host updater", cfl_fused, cfl_host, &s->plocal_ext, update_rng, 1e-14, true
  );
  lbo2_report(
    label, "fused cfl vs stock device path", cfl_fused, cfl_stock, &s->plocal_ext, update_rng,
    1e-14, true
  );
  if (production_agrees) {
    lbo2_report(
      label, "fused rhs vs host updater", rhs_fused, rhs_host, &s->plocal_ext, update_rng, 1e-14,
      true
    );
    lbo2_report(
      label, "fused rhs vs stock device path", rhs_fused, rhs_stock, &s->plocal_ext, update_rng,
      1e-14, true
    );
  } else {
    long num_tie = 0;
    bool *tie = lbo2_tie_cells(s, update_rng, &num_tie);
    lbo2_report_ties(
      label, "fused rhs vs host updater", rhs_fused, rhs_host, &s->plocal_ext, update_rng, tie,
      num_tie
    );
    // The device path is the one the fused kernel replaces: it must agree on every cell, the
    // node-tie cells included.
    lbo2_report(
      label, "fused rhs vs stock device path (all cells)", rhs_fused, rhs_stock, &s->plocal_ext,
      update_rng, 1e-14, true
    );
    printf("  [%s] node-tie cells: %ld\n", label, num_tie);
    TEST_CHECK(num_tie > 0);
    TEST_MSG("%s: the fixture has no node-tie cells", label);
    gkyl_free(tie);
    lbo2_report(
      label, "host updater rhs vs strict oracle", rhs_host, rhs_strict, &s->plocal_ext, update_rng,
      1e-14, false
    );
    lbo2_report(
      label, "stock device rhs vs strict oracle", rhs_stock, rhs_strict, &s->plocal_ext, update_rng,
      1e-14, false
    );
  }

  long touched = 0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s->plocal_ext);
  while (gkyl_range_iter_next(&iter)) {
    if (gkyl_range_contains_idx(update_rng, iter.idx)) {
      continue;
    }
    const long linc = gkyl_range_idx(&s->plocal_ext, iter.idx);
    touched +=
      memcmp(gkyl_array_cfetch(rhs_fused, linc), gkyl_array_cfetch(rhs0, linc), rhs0->esznc) != 0 ||
      memcmp(gkyl_array_cfetch(cfl_fused, linc), gkyl_array_cfetch(cfl0, linc), cfl0->esznc) != 0;
  }
  TEST_CHECK(touched == 0);
  TEST_MSG("%s: %ld cells outside the update range changed", label, touched);

  gkyl_array_release(rhs0);
  gkyl_array_release(cfl0);
  gkyl_array_release(rhs_fused);
  gkyl_array_release(cfl_fused);
  gkyl_array_release(rhs_host);
  gkyl_array_release(cfl_host);
  gkyl_array_release(rhs_stock);
  gkyl_array_release(cfl_stock);
  gkyl_array_release(rhs_strict);
  gkyl_array_release(cfl_strict);
}

static const int lbo2_ccells[2] = {3, 3}, lbo2_vcells[3] = {4, 5, 3};
static const double lbo2_vlower[3] = {-1.0, -1.25, -0.75};

static void
lbo2_discordant_inputs(struct lbo2_setup *s)
{
  for (long c = 0; c < s->clocal_ext.volume; ++c) {
    double *nu_drag = gkyl_array_fetch(s->nu_drag, c),
           *prim_drag = gkyl_array_fetch(s->prim_drag, c);
    double *nu_diff = gkyl_array_fetch(s->nu_diff, c),
           *prim_diff = gkyl_array_fetch(s->prim_diff, c);
    const int outcome = (int)(c % 4);
    if (outcome == 1 || outcome == 3) {
      prim_drag[(c % 3) * 8] = 1.5 * nu_drag[0] * s->vi_max[c % 3];
    }
    if (outcome == 2) {
      prim_diff[24] = -prim_diff[24];
    }
    if (outcome == 3) {
      prim_diff[24] = 2.0 * nu_diff[0] * s->vmax_sq;
    }
  }
  lbo2_to_device(s);
}

static uint64_t lbo2_lifecycle_seed;

static void
lbo2_new_inputs(struct lbo2_setup *s)
{
  uint64_t state = lbo2_lifecycle_seed++;
  for (long c = 0; c < s->clocal_ext.volume; ++c) {
    lbo2_cell_inputs(
      &state, s->vi_max, gkyl_array_fetch(s->nu_drag, c), gkyl_array_fetch(s->prim_drag, c)
    );
    lbo2_cell_inputs(
      &state, s->vi_max, gkyl_array_fetch(s->nu_diff, c), gkyl_array_fetch(s->prim_diff, c)
    );
  }
  lbo2_to_device(s);
}

static void
lbo2_reset_inputs(struct lbo2_setup *s)
{
  lbo2_lifecycle_seed = 0x0123456789abcdefULL;
  lbo2_new_inputs(s);
}

// Nodal ties for 2x3v_ser_p2: the R1 input (nu = {1, 0, ...}, nu*u_d = {vt, 1, 1, 1, 1, 1, 1, 1},
// a signed-zero node-0 tie of the kernels' previous literals) in every third configuration cell,
// and general inexact near-ties perturbed by k ULPs at one configuration node, cycled over the
// nine nodes by cell and direction.
static void
lbo2_tie_inputs(struct lbo2_setup *s)
{
  static const double targets[3] = {-0.5, 0.0, 0.5};
  uint64_t state = 0x9e3779b97f4a7c15ULL;
  for (long c = 0; c < s->clocal_ext.volume; ++c) {
    double *nu = gkyl_array_fetch(s->nu_drag, c), *prim = gkyl_array_fetch(s->prim_drag, c);
    lbo2_cell_inputs(&state, s->vi_max, nu, prim);
    if (c % 3 == 0) {
      static const double nu_r1[8] = {1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
      memcpy(nu, nu_r1, sizeof nu_r1);
      for (int d = 0; d < 3; ++d) {
        const double vt = targets[(c + d) % 3];
        prim[d * 8 + 0] = vt;
        for (int m = 1; m < 8; ++m) {
          prim[d * 8 + m] = 1.0;
        }
      }
      prim[24] = 0.25;
      for (int m = 1; m < 8; ++m) {
        prim[24 + m] = 0.01;
      }
      memcpy(gkyl_array_fetch(s->nu_diff, c), nu, 8 * sizeof(double));
      memcpy(gkyl_array_fetch(s->prim_diff, c), prim, 32 * sizeof(double));
      continue;
    }
    for (int d = 0; d < 3; ++d) {
      const double vt = targets[(c + d) % 3];
      const double *w = lbo2_node_w[(c + 4 * d) % 9];
      double nu_node = 0.0, rest = 0.0;
      for (int m = 0; m < 8; ++m) {
        nu_node += w[m] * nu[m];
      }
      for (int m = 1; m < 8; ++m) {
        rest += w[m] * prim[d * 8 + m];
      }
      double u0 = (vt * nu_node - rest) / w[0];
      const int k = (int)((c * 3 + d) % 17) - 8;
      for (int step = 0; step < abs(k); ++step) {
        u0 = nextafter(u0, k > 0 ? INFINITY : -INFINITY);
      }
      prim[d * 8] = u0;
    }
    memcpy(gkyl_array_fetch(s->nu_diff, c), nu, 8 * sizeof(double));
    memcpy(gkyl_array_fetch(s->prim_diff, c), prim, 32 * sizeof(double));
  }
  lbo2_to_device(s);
}
#endif

void
test_lbo2_full_range()
{
#ifdef GKYL_HAVE_CUDA
  TEST_CHECK(lbo2_strict_canary(1.0, 1e16) == 0.0);
  volatile double fma_a = 1.0 + 0x1p-27, fma_c = 1.0 + 0x1p-26;
  TEST_CHECK(lbo2_strict_fma_canary(fma_a, fma_c) == 0.0);
  TEST_MSG("the strict oracle contracts a product into a sum");
  struct lbo2_setup s;
  lbo2_setup_init(&s, lbo2_ccells, lbo2_vcells, lbo2_vlower, 11, true);
  TEST_CHECK(gkyl_dg_lbo_vlasov_2x3v_p2_supported(&s.cbasis, &s.pbasis));
  lbo2_check_paths("full range", &s, &s.plocal, 1, 0, 0, true, false);
  lbo2_setup_release(&s);
#endif
}

void
test_lbo2_sub_range()
{
#ifdef GKYL_HAVE_CUDA
  struct lbo2_setup s;
  lbo2_setup_init(&s, lbo2_ccells, lbo2_vcells, lbo2_vlower, 23, false);
  int lower[5] = {2, 1, 2, 1, 2}, upper[5] = {3, 2, 3, 4, 2};
  struct gkyl_range sub;
  gkyl_sub_range_init(&sub, &s.plocal_ext, lower, upper);
  lbo2_check_paths("sub-range", &s, &sub, 1, 0, 0, true, false);

  // Partial-block tails: volume % 4 == 1, 2, 3
  int lo1[5] = {1, 1, 1, 1, 1}, up1[5] = {1, 1, 3, 3, 1}; // 9 cells (9 % 4 == 1)
  gkyl_sub_range_init(&sub, &s.plocal_ext, lo1, up1);
  TEST_CHECK(sub.volume % 4 == 1);
  lbo2_check_paths("tail mod 4 == 1", &s, &sub, 1, 0, 0, true, false);

  int lo2[5] = {1, 1, 1, 1, 1}, up2[5] = {1, 2, 3, 3, 1}; // 18 cells (18 % 4 == 2)
  gkyl_sub_range_init(&sub, &s.plocal_ext, lo2, up2);
  TEST_CHECK(sub.volume % 4 == 2);
  lbo2_check_paths("tail mod 4 == 2", &s, &sub, 1, 0, 0, true, false);

  int lo3[5] = {1, 1, 1, 1, 1}, up3[5] = {1, 1, 3, 3, 3}; // 27 cells (27 % 4 == 3)
  gkyl_sub_range_init(&sub, &s.plocal_ext, lo3, up3);
  TEST_CHECK(sub.volume % 4 == 3);
  lbo2_check_paths("tail mod 4 == 3", &s, &sub, 1, 0, 0, true, false);

  lbo2_setup_release(&s);
#endif
}

void
test_lbo2_admission()
{
#ifdef GKYL_HAVE_CUDA
  struct lbo2_setup s;
  lbo2_setup_init(&s, lbo2_ccells, lbo2_vcells, lbo2_vlower, 37, false);
  lbo2_discordant_inputs(&s);
  long counts[4] = {0};
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s.clocal);
  while (gkyl_range_iter_next(&iter)) {
    const long c = gkyl_range_idx(&s.clocal, iter.idx);
    const bool drag = lbo2_admitted(
      gkyl_array_cfetch(s.nu_drag, c), gkyl_array_cfetch(s.prim_drag, c), s.vi_max, s.vmax_sq
    );
    const bool diff = lbo2_admitted(
      gkyl_array_cfetch(s.nu_diff, c), gkyl_array_cfetch(s.prim_diff, c), s.vi_max, s.vmax_sq
    );
    counts[(drag ? 0 : 1) + (diff ? 0 : 2)] += 1;
  }
  printf(
    "\n  [admission] configuration cells: both %ld, diffusion only %ld, drag only %ld, neither %ld\n",
    counts[0], counts[1], counts[2], counts[3]
  );
  TEST_CHECK(counts[0] > 0 && counts[1] > 0 && counts[2] > 0 && counts[3] > 0);
  TEST_MSG("every admission outcome must occur");

  struct gkyl_array *rhs0, *cfl0;
  lbo2_init_out(&s, &rhs0, &cfl0);
  struct gkyl_array *rhs = lbo2_clone(rhs0), *cfl = lbo2_clone(cfl0);
  lbo2_run_updater(&s, LBO2_FUSED, false, &s.plocal, 1, 0, rhs, cfl);
  long changed = 0;
  gkyl_range_iter_init(&iter, &s.plocal);
  while (gkyl_range_iter_next(&iter)) {
    const long c = gkyl_range_idx(&s.clocal, iter.idx), linc = gkyl_range_idx(&s.plocal, iter.idx);
    const bool drag = lbo2_admitted(
      gkyl_array_cfetch(s.nu_drag, c), gkyl_array_cfetch(s.prim_drag, c), s.vi_max, s.vmax_sq
    );
    const bool diff = lbo2_admitted(
      gkyl_array_cfetch(s.nu_diff, c), gkyl_array_cfetch(s.prim_diff, c), s.vi_max, s.vmax_sq
    );
    if (!drag && !diff) {
      changed +=
        memcmp(gkyl_array_cfetch(rhs, linc), gkyl_array_cfetch(rhs0, linc), rhs0->esznc) != 0 ||
        memcmp(gkyl_array_cfetch(cfl, linc), gkyl_array_cfetch(cfl0, linc), cfl0->esznc) != 0;
    }
  }
  TEST_CHECK(changed == 0);
  TEST_MSG("%ld cells that admit neither term changed", changed);
  gkyl_array_release(rhs0);
  gkyl_array_release(cfl0);
  gkyl_array_release(rhs);
  gkyl_array_release(cfl);

  lbo2_check_paths("discordant admission", &s, &s.plocal, 1, 0, 0, true, false);
  lbo2_setup_release(&s);
#endif
}

void
test_lbo2_input_lifecycle()
{
#ifdef GKYL_HAVE_CUDA
  struct lbo2_setup s;
  lbo2_setup_init(&s, lbo2_ccells, lbo2_vcells, lbo2_vlower, 41, false);
  lbo2_reset_inputs(&s);
  lbo2_check_paths(
    "inputs changed between two advances", &s, &s.plocal, 2, lbo2_new_inputs, lbo2_reset_inputs,
    true, false
  );
  lbo2_setup_release(&s);
#endif
}

void
test_lbo2_node_ties()
{
#ifdef GKYL_HAVE_CUDA
  const int ccells[2] = {4, 4}, vcells[3] = {4, 4, 4};
  const double vlower[3] = {-1.0, -1.0, -1.0};
  struct lbo2_setup s;
  lbo2_setup_init(&s, ccells, vcells, vlower, 53, true);
  lbo2_tie_inputs(&s);
  lbo2_check_paths("nodal near ties", &s, &s.plocal, 1, 0, 0, false, false);
  lbo2_setup_release(&s);
#endif
}

void
test_lbo2_density_conservation()
{
#ifdef GKYL_HAVE_CUDA
  struct lbo2_setup s;
  lbo2_setup_init(&s, lbo2_ccells, lbo2_vcells, lbo2_vlower, 67, true);
  struct gkyl_array *rhs = gkyl_array_new(GKYL_DOUBLE, s.pbasis.num_basis, s.plocal_ext.volume);
  struct gkyl_array *cfl = gkyl_array_new(GKYL_DOUBLE, 1, s.plocal_ext.volume);
  gkyl_array_clear(rhs, 0.0);
  gkyl_array_clear(cfl, 0.0);
  lbo2_run_updater(&s, LBO2_FUSED, false, &s.plocal, 1, 0, rhs, cfl);

  static const int conf_modes[8] = {0, 1, 2, 6, 16, 17, 31, 32};
  double worst = 0.0;
  struct gkyl_range_iter citer;
  gkyl_range_iter_init(&citer, &s.clocal);
  while (gkyl_range_iter_next(&citer)) {
    double sum[8] = {0}, mag[8] = {0};
    for (int i = s.plocal.lower[2]; i <= s.plocal.upper[2]; ++i) {
      for (int j = s.plocal.lower[3]; j <= s.plocal.upper[3]; ++j) {
        for (int k = s.plocal.lower[4]; k <= s.plocal.upper[4]; ++k) {
          const int idx[5] = {citer.idx[0], citer.idx[1], i, j, k};
          const double *r = gkyl_array_cfetch(rhs, gkyl_range_idx(&s.plocal, idx));
          for (int m = 0; m < 8; ++m) {
            sum[m] += r[conf_modes[m]];
            mag[m] += fabs(r[conf_modes[m]]);
          }
        }
      }
    }
    for (int m = 0; m < 8; ++m) {
      worst = fmax(worst, fabs(sum[m]) / mag[m]);
    }
  }
  printf(
    "\n  [density conservation] worst |sum| / sum |.| over configuration cells and modes: %.2e\n",
    worst
  );
  TEST_CHECK(worst < 1e-13);
  TEST_MSG("density not conserved: %.3e", worst);
  gkyl_array_release(rhs);
  gkyl_array_release(cfl);
  lbo2_setup_release(&s);
#endif
}

void
test_lbo2_shared_inputs()
{
#ifdef GKYL_HAVE_CUDA
  struct lbo2_setup s;
  lbo2_setup_init(&s, lbo2_ccells, lbo2_vcells, lbo2_vlower, 71, true);
  struct gkyl_range sub;
  gkyl_sub_range_init(&sub, &s.plocal, (int[]){1, 1, 2, 1, 2}, (int[]){2, 2, 3, 3, 3});
  const struct gkyl_range *ranges[2] = {&s.plocal, &sub};
  for (int r = 0; r < 2; ++r) {
    struct gkyl_array *rhs0, *cfl0;
    lbo2_init_out(&s, &rhs0, &cfl0);
    struct gkyl_array *rhs_separate = lbo2_clone(rhs0), *cfl_separate = lbo2_clone(cfl0);
    struct gkyl_array *rhs_shared = lbo2_clone(rhs0), *cfl_shared = lbo2_clone(cfl0);
    lbo2_run_updater(&s, LBO2_FUSED, false, ranges[r], 1, 0, rhs_separate, cfl_separate);
    lbo2_run_updater(&s, LBO2_FUSED, true, ranges[r], 1, 0, rhs_shared, cfl_shared);
    TEST_CHECK(memcmp(rhs_shared->data, rhs_separate->data, rhs0->size * rhs0->esznc) == 0);
    TEST_CHECK(memcmp(cfl_shared->data, cfl_separate->data, cfl0->size * cfl0->esznc) == 0);
    TEST_MSG("shared drag/diffusion inputs, range %d", r);
    gkyl_array_release(rhs0);
    gkyl_array_release(cfl0);
    gkyl_array_release(rhs_separate);
    gkyl_array_release(cfl_separate);
    gkyl_array_release(rhs_shared);
    gkyl_array_release(cfl_shared);
  }
  lbo2_setup_release(&s);
#endif
}

// The device updater's dispatch (gkyl_dg_updater_lbo_vlasov_new / _advance) on the fused basis: its
// result must be bitwise that of the fused launcher in a library built with GKYL_LBO_FUSED_2X3V_P2
// and that of the direct hyper-DG device passes otherwise. LBO2_EXPECT_DISPATCH=fused or hyper_dg in
// the environment asserts which; unset, either is accepted and the path taken is printed. Two
// advances with inputs changed in between (the updater keeps the auxiliary arrays it was built
// with), full range and a sub-range, preseeded outputs.
void
test_lbo2_device_updater_dispatch()
{
#ifdef GKYL_HAVE_CUDA
  const char *expect = getenv("LBO2_EXPECT_DISPATCH");
  struct lbo2_setup s;
  lbo2_setup_init(&s, lbo2_ccells, lbo2_vcells, lbo2_vlower, 83, false);
  struct gkyl_range sub;
  gkyl_sub_range_init(&sub, &s.plocal_ext, (int[]){1, 2, 2, 1, 1}, (int[]){3, 3, 4, 4, 2});
  const struct gkyl_range *ranges[2] = {&s.plocal, &sub};
  for (int r = 0; r < 2; ++r) {
    struct gkyl_array *rhs0, *cfl0;
    lbo2_init_out(&s, &rhs0, &cfl0);
    struct gkyl_array *rhs[3], *cfl[3]; // device updater, fused launcher, direct hyper-DG passes
    for (int i = 0; i < 3; ++i) {
      rhs[i] = lbo2_clone(rhs0);
      cfl[i] = lbo2_clone(cfl0);
    }
    lbo2_reset_inputs(&s);
    lbo2_run_updater(&s, LBO2_DEVICE_UPDATER, false, ranges[r], 2, lbo2_new_inputs, rhs[0], cfl[0]);
    lbo2_reset_inputs(&s);
    lbo2_run_updater(&s, LBO2_FUSED, false, ranges[r], 2, lbo2_new_inputs, rhs[1], cfl[1]);
    lbo2_reset_inputs(&s);
    lbo2_run_hyper_dg(&s, ranges[r], 2, lbo2_new_inputs, rhs[2], cfl[2]);
    const size_t rb = rhs0->size * rhs0->esznc, cb = cfl0->size * cfl0->esznc;
    const bool as_fused = memcmp(rhs[0]->data, rhs[1]->data, rb) == 0 &&
                          memcmp(cfl[0]->data, cfl[1]->data, cb) == 0;
    const bool as_hyper_dg = memcmp(rhs[0]->data, rhs[2]->data, rb) == 0 &&
                             memcmp(cfl[0]->data, cfl[2]->data, cb) == 0;
    printf(
      "\n  [device updater dispatch, range %d] bitwise equal to the fused launcher: %s, to the direct "
      "hyper-DG passes: %s (expected: %s)\n",
      r, as_fused ? "yes" : "no", as_hyper_dg ? "yes" : "no", expect ? expect : "either"
    );
    if (expect && strcmp(expect, "fused") == 0) {
      TEST_CHECK(as_fused);
    } else if (expect && strcmp(expect, "hyper_dg") == 0) {
      TEST_CHECK(as_hyper_dg);
    } else {
      TEST_CHECK(expect == 0 && (as_fused || as_hyper_dg));
    }
    TEST_MSG("range %d: device updater matches neither expected path", r);
    for (int i = 0; i < 3; ++i) {
      gkyl_array_release(rhs[i]);
      gkyl_array_release(cfl[i]);
    }
    gkyl_array_release(rhs0);
    gkyl_array_release(cfl0);
  }
  lbo2_setup_release(&s);
#endif
}

// Zero RHS/CFL exposes residual-level differences without an initial-buffer denominator.
void
test_lbo2_zero_initial_amplitudes()
{
#ifdef GKYL_HAVE_CUDA
  const double amplitudes[] = {1e-6, 0.125, 8.0};
  for (int ties = 0; ties < 2; ++ties) {
    struct lbo2_setup s;
    lbo2_setup_init(&s, lbo2_ccells, lbo2_vcells, lbo2_vlower, 79, true);
    if (ties) {
      lbo2_tie_inputs(&s);
    }
    struct gkyl_array *original = lbo2_clone(s.f);
    for (size_t a = 0; a < sizeof amplitudes / sizeof amplitudes[0]; ++a) {
      gkyl_array_copy(s.f, original);
      gkyl_array_scale(s.f, amplitudes[a]);
      lbo2_to_device(&s);
      char label[96];
      snprintf(
        label, sizeof label, "zero initial %s, amplitude %g", ties ? "nodal ties" : "full range",
        amplitudes[a]
      );
      lbo2_check_paths(label, &s, &s.plocal, 1, 0, 0, !ties, true);
    }
    gkyl_array_release(original);
    lbo2_setup_release(&s);
  }
#endif
}

#ifdef GKYL_HAVE_CUDA
// A supported device LBO case outside the fused path, through the device updater (preseeded
// random RHS and CFL, so an entry the updater leaves unwritten differs from the references): its
// result must be that of the direct drag and diffusion hyper-DG passes on the device bit for bit
// (the same kernels in the same order) and that of the host updater to round-off, and cells
// outside the update range must keep their seeds.
static void
lbo2_generic_case(
  const char *label, int cdim, int vdim, enum gkyl_basis_type btype, int poly_order, bool sub
)
{
  const int pdim = cdim + vdim;
  double lower[GKYL_MAX_DIM] = {0.0}, upper[GKYL_MAX_DIM] = {0.0};
  int cells[GKYL_MAX_DIM] = {0}, ghost[GKYL_MAX_DIM] = {0};
  for (int d = 0; d < cdim; ++d) {
    lower[d] = 0.0, upper[d] = 1.0, cells[d] = 3, ghost[d] = 1;
  }
  for (int d = cdim; d < pdim; ++d) {
    lower[d] = -1.0 - 0.25 * (d - cdim), upper[d] = 1.0 + 0.25 * (d - cdim), cells[d] = 4;
  }
  struct gkyl_rect_grid pgrid, cgrid;
  gkyl_rect_grid_init(&pgrid, pdim, lower, upper, cells);
  gkyl_rect_grid_init(&cgrid, cdim, lower, upper, cells);
  struct gkyl_range plocal, plocal_ext, clocal, clocal_ext;
  gkyl_create_grid_ranges(&pgrid, ghost, &plocal_ext, &plocal);
  gkyl_create_grid_ranges(&cgrid, ghost, &clocal_ext, &clocal);
  struct gkyl_basis cbasis, pbasis;
  if (btype == GKYL_BASIS_MODAL_SERENDIPITY) {
    gkyl_cart_modal_serendip(&cbasis, cdim, poly_order);
    gkyl_cart_modal_serendip(&pbasis, pdim, poly_order);
  } else {
    assert(poly_order == 1); // the tensor p=1 hybrid phase basis
    gkyl_cart_modal_tensor(&cbasis, cdim, 1);
    gkyl_cart_modal_hybrid(&pbasis, cdim, vdim);
  }
  TEST_CHECK(!gkyl_dg_lbo_vlasov_2x3v_p2_supported(&cbasis, &pbasis));
  TEST_MSG("%s: the fused predicate must reject this basis", label);

  const int nb = pbasis.num_basis, nc = cbasis.num_basis;
  struct gkyl_array *f = gkyl_array_new(GKYL_DOUBLE, nb, plocal_ext.volume);
  struct gkyl_array *nu = gkyl_array_new(GKYL_DOUBLE, nc, clocal_ext.volume);
  struct gkyl_array *prim = gkyl_array_new(GKYL_DOUBLE, (vdim + 1) * nc, clocal_ext.volume);
  lbo2_fill_rand(f, 97 + pdim);
  uint64_t state = 0x853c49e6748fea9bULL + (uint64_t)nb;
  for (long c = 0; c < clocal_ext.volume; ++c) {
    double *nu_c = gkyl_array_fetch(nu, c), *prim_c = gkyl_array_fetch(prim, c);
    nu_c[0] = 1.5 + 0.5 * lbo2_rand(&state);
    for (int m = 1; m < nc; ++m) {
      nu_c[m] = 0.1 * lbo2_rand(&state);
    }
    for (int d = 0; d < vdim; ++d) {
      prim_c[d * nc] = nu_c[0] * 0.4 * upper[cdim + d] * lbo2_rand(&state);
      for (int m = 1; m < nc; ++m) {
        prim_c[d * nc + m] = 0.05 * lbo2_rand(&state);
      }
    }
    prim_c[vdim * nc] = nu_c[0] * (0.5 + 0.2 * lbo2_rand(&state));
    for (int m = 1; m < nc; ++m) {
      prim_c[vdim * nc + m] = 0.05 * lbo2_rand(&state);
    }
  }
  struct gkyl_array *f_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, nb, plocal_ext.volume);
  struct gkyl_array *nu_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, nc, clocal_ext.volume);
  struct gkyl_array *prim_d =
    gkyl_array_cu_dev_new(GKYL_DOUBLE, (vdim + 1) * nc, clocal_ext.volume);
  gkyl_array_copy(f_d, f);
  gkyl_array_copy(nu_d, nu);
  gkyl_array_copy(prim_d, prim);

  struct gkyl_range update = plocal;
  if (sub) {
    int lo[GKYL_MAX_DIM], up[GKYL_MAX_DIM];
    for (int d = 0; d < pdim; ++d) {
      lo[d] = plocal.lower[d] + (d >= cdim ? 1 : 0);
      up[d] = plocal.upper[d];
    }
    gkyl_sub_range_init(&update, &plocal_ext, lo, up);
  }

  struct gkyl_array *rhs0 = gkyl_array_new(GKYL_DOUBLE, nb, plocal_ext.volume);
  struct gkyl_array *cfl0 = gkyl_array_new(GKYL_DOUBLE, 1, plocal_ext.volume);
  lbo2_fill_rand(rhs0, 0x5bd1e995ULL);
  lbo2_fill_rand(cfl0, 0x27d4eb2fULL);
  struct gkyl_array *rhs[3], *cfl[3]; // device updater, direct device passes, host updater
  for (int i = 0; i < 3; ++i) {
    rhs[i] = lbo2_clone(rhs0);
    cfl[i] = lbo2_clone(cfl0);
  }
  for (int i = 0; i < 3; ++i) {
    const bool gpu = i < 2;
    struct gkyl_dg_lbo_vlasov_drag_auxfields drag_inp = {
      .nuSum = gpu ? nu_d : nu,
      .nuPrimMomsSum = gpu ? prim_d : prim,
    };
    struct gkyl_dg_lbo_vlasov_diff_auxfields diff_inp = {
      .nuSum = gpu ? nu_d : nu,
      .nuPrimMomsSum = gpu ? prim_d : prim,
    };
    struct gkyl_array *rhs_u = rhs[i], *cfl_u = cfl[i];
    if (gpu) {
      rhs_u = gkyl_array_cu_dev_new(GKYL_DOUBLE, nb, plocal_ext.volume);
      cfl_u = gkyl_array_cu_dev_new(GKYL_DOUBLE, 1, plocal_ext.volume);
      gkyl_array_copy(rhs_u, rhs[i]);
      gkyl_array_copy(cfl_u, cfl[i]);
    }
    if (i == 1) {
      struct gkyl_dg_eqn *drag =
        gkyl_dg_lbo_vlasov_drag_new(&cbasis, &pbasis, &clocal, &pgrid, true);
      gkyl_lbo_vlasov_drag_set_auxfields(drag, drag_inp);
      struct gkyl_dg_eqn *diff =
        gkyl_dg_lbo_vlasov_diff_new(&cbasis, &pbasis, &clocal, &pgrid, true);
      gkyl_lbo_vlasov_diff_set_auxfields(diff, diff_inp);
      int up_dirs[GKYL_MAX_DIM] = {0}, zero_flux[2 * GKYL_MAX_DIM] = {0};
      for (int d = 0; d < vdim; ++d) {
        up_dirs[d] = cdim + d;
        zero_flux[cdim + d] = zero_flux[cdim + d + pdim] = 1;
      }
      gkyl_hyper_dg *hdg_drag =
        gkyl_hyper_dg_new(&pgrid, &pbasis, drag, vdim, up_dirs, zero_flux, 1, true);
      gkyl_hyper_dg *hdg_diff =
        gkyl_hyper_dg_new(&pgrid, &pbasis, diff, vdim, up_dirs, zero_flux, 1, true);
      gkyl_hyper_dg_advance(hdg_drag, &update, f_d, cfl_u, rhs_u);
      gkyl_hyper_dg_advance(hdg_diff, &update, f_d, cfl_u, rhs_u);
      gkyl_hyper_dg_release(hdg_drag);
      gkyl_hyper_dg_release(hdg_diff);
      gkyl_dg_eqn_release(drag);
      gkyl_dg_eqn_release(diff);
    } else {
      gkyl_dg_updater_collisions *up = gkyl_dg_updater_lbo_vlasov_new(
        &pgrid, &cbasis, &pbasis, &clocal, &drag_inp, &diff_inp, gpu
      );
      gkyl_dg_updater_lbo_vlasov_advance(up, &update, gpu ? f_d : f, cfl_u, rhs_u);
      gkyl_dg_updater_lbo_vlasov_release(up);
    }
    if (gpu) {
      gkyl_array_copy(rhs[i], rhs_u);
      gkyl_array_copy(cfl[i], cfl_u);
      gkyl_array_release(rhs_u);
      gkyl_array_release(cfl_u);
    }
  }

  const size_t rhs_bytes = rhs0->size * rhs0->esznc, cfl_bytes = cfl0->size * cfl0->esznc;
  TEST_CHECK(memcmp(rhs[0]->data, rhs[1]->data, rhs_bytes) == 0);
  TEST_CHECK(memcmp(cfl[0]->data, cfl[1]->data, cfl_bytes) == 0);
  TEST_MSG("%s: device updater differs from the direct hyper-DG passes", label);
  long unwritten = 0, touched = 0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &plocal_ext);
  while (gkyl_range_iter_next(&iter)) {
    const long linc = gkyl_range_idx(&plocal_ext, iter.idx);
    const bool same =
      memcmp(gkyl_array_cfetch(rhs[0], linc), gkyl_array_cfetch(rhs0, linc), rhs0->esznc) == 0 &&
      memcmp(gkyl_array_cfetch(cfl[0], linc), gkyl_array_cfetch(cfl0, linc), cfl0->esznc) == 0;
    if (gkyl_range_contains_idx(&update, iter.idx)) {
      unwritten += same;
    } else {
      touched += !same;
    }
  }
  TEST_CHECK(unwritten == 0 && touched == 0);
  TEST_MSG(
    "%s: %ld update cells kept their seeds, %ld outside cells changed", label, unwritten, touched
  );
  const struct lbo2_diff dr = lbo2_compare(rhs[0], rhs[2], &plocal_ext, &update, 1e-12);
  const struct lbo2_diff dc = lbo2_compare(cfl[0], cfl[2], &plocal_ext, &update, 1e-12);
  printf(
    "\n  [generic %s, device updater vs host updater] rhs rel_l2 %.2e (cells off %ld), cfl rel_l2 %.2e "
    "(cells off %ld); bitwise equal to the direct device passes; %ld unwritten, %ld outside changed\n",
    label, dr.rel_l2, dr.cells_off, dc.rel_l2, dc.cells_off, unwritten, touched
  );
  TEST_CHECK(dr.nonfinite == 0 && dr.rel_l2 <= 1e-12 && dr.cells_off == 0);
  TEST_CHECK(dc.nonfinite == 0 && dc.rel_l2 <= 1e-12 && dc.cells_off == 0);
  TEST_MSG("%s: device vs host updater rhs %.3e, cfl %.3e", label, dr.rel_l2, dc.rel_l2);

  for (int i = 0; i < 3; ++i) {
    gkyl_array_release(rhs[i]);
    gkyl_array_release(cfl[i]);
  }
  gkyl_array_release(rhs0);
  gkyl_array_release(cfl0);
  gkyl_array_release(f);
  gkyl_array_release(nu);
  gkyl_array_release(prim);
  gkyl_array_release(f_d);
  gkyl_array_release(nu_d);
  gkyl_array_release(prim_d);
}
#endif

void
test_lbo2_generic_fallback()
{
#ifdef GKYL_HAVE_CUDA
  // Same dimensionality as the fused path, another basis (the historical Weibel input's).
  lbo2_generic_case("2x3v tensor p1 hybrid", 2, 3, GKYL_BASIS_MODAL_TENSOR, 1, false);
  lbo2_generic_case("2x3v tensor p1 hybrid, sub-range", 2, 3, GKYL_BASIS_MODAL_TENSOR, 1, true);
  // Same basis family and order, another dimensionality.
  lbo2_generic_case("2x2v ser p2", 2, 2, GKYL_BASIS_MODAL_SERENDIPITY, 2, false);
#endif
}

TEST_LIST = {
  {"lbo2_zero_initial_amplitudes", test_lbo2_zero_initial_amplitudes},
  {"lbo2_full_range", test_lbo2_full_range},
  {"lbo2_shared_inputs", test_lbo2_shared_inputs},
  {"lbo2_device_updater_dispatch", test_lbo2_device_updater_dispatch},
  {"lbo2_sub_range", test_lbo2_sub_range},
  {"lbo2_admission", test_lbo2_admission},
  {"lbo2_input_lifecycle", test_lbo2_input_lifecycle},
  {"lbo2_node_ties", test_lbo2_node_ties},
  {"lbo2_density_conservation", test_lbo2_density_conservation},
  {"lbo2_generic_fallback", test_lbo2_generic_fallback},
  {NULL, NULL}
};
