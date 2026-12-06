// Wave 5 unit W5-G: activation and empty-range probes for the four PKPM
// non-RDC (-rdc=false) fast paths:
//   dg_pkpm_hyper_fast_cu.cu, mom_pkpm_fast_cu.cu,
//   prim_lbo_pkpm_fast_cu.cu, dg_calc_pkpm_vars_fast_cu.cu.
//
// CPU-only builds exercise the empty-range no-op contract of the stock paths.
// CUDA builds additionally require positive fast-path selection for the 1x
// production configuration and clean fallback for an unsupported basis.

#include <acutest.h>
#include <math.h>

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_calc_pkpm_vars.h>
#include <gkyl_dg_calc_pkpm_vars_priv.h>
#include <gkyl_dg_lbo_pkpm_diff.h>
#include <gkyl_dg_lbo_pkpm_drag.h>
#include <gkyl_dg_updater_collisions_priv.h>
#include <gkyl_dg_updater_lbo_pkpm.h>
#include <gkyl_dg_updater_pkpm.h>
#include <gkyl_dg_updater_pkpm_priv.h>
#include <gkyl_dg_vlasov_pkpm.h>
#include <gkyl_hyper_dg.h>
#include <gkyl_hyper_dg_priv.h>
#include <gkyl_mat.h>
#include <gkyl_mom_calc.h>
#include <gkyl_mom_calc_priv.h>
#include <gkyl_mom_pkpm.h>
#include <gkyl_mom_type.h>
#include <gkyl_prim_lbo_calc.h>
#include <gkyl_prim_lbo_calc_priv.h>
#include <gkyl_prim_lbo_pkpm.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_ten_moment.h>

static void
make_ranges(
  int cdim, int vdim, struct gkyl_rect_grid *grid, struct gkyl_rect_grid *cgrid,
  struct gkyl_range *local, struct gkyl_range *local_ext, struct gkyl_range *clocal,
  struct gkyl_range *clocal_ext
)
{
  double lo[3] = {-1.0, -2.0, -1.0}, up[3] = {1.0, 2.0, 1.0};
  int cells[3] = {2, 4, 2};
  double clo[3] = {-1.0, -1.0, -1.0}, cup[3] = {1.0, 1.0, 1.0};
  int ccells[3] = {2, 2, 2};
  gkyl_rect_grid_init(grid, cdim + vdim, lo, up, cells);
  gkyl_rect_grid_init(cgrid, cdim, clo, cup, ccells);
  int ghost[3] = {1, 1, 1};
  gkyl_create_grid_ranges(grid, ghost, local_ext, local);
  gkyl_create_grid_ranges(cgrid, ghost, clocal_ext, clocal);
}

static void
empty_range(struct gkyl_range *out, const struct gkyl_range *parent, int dim)
{
  int lo[GKYL_MAX_DIM], up[GKYL_MAX_DIM];
  for (int d = 0; d < dim; ++d) {
    lo[d] = parent->lower[d];
    up[d] = parent->upper[d];
  }
  up[0] = lo[0] - 1;
  gkyl_sub_range_init(out, parent, lo, up);
  out->nblocks = 0;
  out->nthreads = 0;
  TEST_CHECK(out->volume == 0);
}

void
test_empty_ranges_cpu(void)
{
  struct gkyl_rect_grid grid, cgrid;
  struct gkyl_range local, local_ext, clocal, clocal_ext;
  make_ranges(1, 1, &grid, &cgrid, &local, &local_ext, &clocal, &clocal_ext);

  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, 1, 1);
  gkyl_cart_modal_hybrid(&pbasis, 1, 1);

  struct gkyl_mom_type *mt = gkyl_mom_pkpm_new(&cbasis, &pbasis, 1.0, false, false);
  gkyl_mom_calc *mc = gkyl_mom_calc_new(&grid, mt, false);
  struct gkyl_array *f = gkyl_array_new(GKYL_DOUBLE, 2 * pbasis.num_basis, local_ext.volume);
  struct gkyl_array *m = gkyl_array_new(GKYL_DOUBLE, mt->num_mom * cbasis.num_basis,
                                       clocal_ext.volume);
  struct gkyl_range ephase, econf;
  empty_range(&ephase, &local, 2);
  empty_range(&econf, &clocal, 1);
  gkyl_mom_calc_advance(mc, &ephase, &econf, f, m);
  TEST_CHECK(ephase.volume == 0 && econf.volume == 0);

  gkyl_array_release(m);
  gkyl_array_release(f);
  gkyl_mom_calc_release(mc);
  gkyl_mom_type_release(mt);
}

#ifdef GKYL_HAVE_CUDA
extern mom_calc_advance_cu_t gkyl_mom_pkpm_select_fast_cu(const struct gkyl_mom_type *);
extern bool gkyl_mom_pkpm_is_fast_cu(const struct gkyl_mom_calc *);
extern bool gkyl_prim_lbo_pkpm_is_fast_cu(const struct gkyl_prim_lbo_calc *);
extern bool gkyl_hyper_dg_is_fast_cu(const struct gkyl_hyper_dg *);

void
test_hyper_dg_probe_ssot_cuda(void)
{
  // R2-04: 1x PKPM installs fast callbacks (probe==true), while 3x Vlasov-PKPM is unsupported
  // and must NOT install a callback (probe==false).
  struct gkyl_array *dum = gkyl_array_cu_dev_new(GKYL_DOUBLE, 1, 1);
  struct gkyl_dg_vlasov_pkpm_auxfields vaux = {
    .bvar = dum, .bvar_surf = dum, .pkpm_prim = dum, .pkpm_prim_surf = dum,
    .max_b = dum, .pkpm_lax = dum, .div_b = dum, .pkpm_accel_vars = dum, .g_dist_source = dum,
  };
  struct gkyl_dg_euler_pkpm_auxfields eaux = {
    .vlasov_pkpm_moms = dum, .pkpm_prim = dum, .pkpm_prim_surf = dum,
    .pkpm_p_ij = dum, .pkpm_lax = dum, .pkpm_penalization = dum,
  };
  {
    struct gkyl_rect_grid grid, cgrid;
    struct gkyl_range local, local_ext, clocal, clocal_ext;
    make_ranges(1, 1, &grid, &cgrid, &local, &local_ext, &clocal, &clocal_ext);
    struct gkyl_basis cbasis, pbasis;
    gkyl_cart_modal_serendip(&cbasis, 1, 1);
    gkyl_cart_modal_hybrid(&pbasis, 1, 1);
    bool zf[1] = {false};
    gkyl_dg_updater_pkpm *up1 = gkyl_dg_updater_pkpm_new(
      &cgrid, &grid, &cbasis, &pbasis, &clocal, &local, zf, &vaux, &eaux, true
    );
    TEST_CHECK(gkyl_hyper_dg_is_fast_cu(up1->up_vlasov) == true);
    TEST_CHECK(gkyl_hyper_dg_is_fast_cu(up1->up_fluid) == true);
    gkyl_dg_updater_pkpm_release(up1);
  }
  {
    double lo[4] = {-1.0, -1.0, -1.0, -2.0}, up[4] = {1.0, 1.0, 1.0, 2.0};
    int cells[4] = {2, 2, 2, 2}, ghost[4] = {1, 1, 1, 0};
    struct gkyl_rect_grid pgrid, cgrid;
    gkyl_rect_grid_init(&pgrid, 4, lo, up, cells);
    gkyl_rect_grid_init(&cgrid, 3, lo, up, cells);
    struct gkyl_range local, local_ext, clocal, clocal_ext;
    gkyl_create_grid_ranges(&pgrid, ghost, &local_ext, &local);
    gkyl_create_grid_ranges(&cgrid, ghost, &clocal_ext, &clocal);
    struct gkyl_basis cbasis, pbasis;
    gkyl_cart_modal_serendip(&cbasis, 3, 1);
    gkyl_cart_modal_hybrid(&pbasis, 3, 1);
    bool zf[3] = {false, false, false};
    gkyl_dg_updater_pkpm *up3 = gkyl_dg_updater_pkpm_new(
      &cgrid, &pgrid, &cbasis, &pbasis, &clocal, &local, zf, &vaux, &eaux, true
    );
    TEST_CHECK(gkyl_hyper_dg_is_fast_cu(up3->up_vlasov) == false);
    gkyl_dg_updater_pkpm_release(up3);
  }
  gkyl_array_release(dum);
}

void
test_mom_pkpm_activation_cuda(void)
{
  struct gkyl_rect_grid grid, cgrid;
  struct gkyl_range local, local_ext, clocal, clocal_ext;
  make_ranges(1, 1, &grid, &cgrid, &local, &local_ext, &clocal, &clocal_ext);

  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, 1, 1);
  gkyl_cart_modal_hybrid(&pbasis, 1, 1);

  struct gkyl_mom_type *mt = gkyl_mom_pkpm_new(&cbasis, &pbasis, 1.0, false, true);
  TEST_CHECK(gkyl_mom_pkpm_select_fast_cu(mt) != NULL);
  gkyl_mom_calc *mc = gkyl_mom_calc_new(&grid, mt, true);
  mc->advance_cu = gkyl_mom_pkpm_select_fast_cu(mt);
  TEST_CHECK(gkyl_mom_pkpm_is_fast_cu(mc) == true);
  gkyl_mom_calc_release(mc);
  gkyl_mom_type_release(mt);

  struct gkyl_prim_lbo_calc *pc =
    gkyl_prim_lbo_pkpm_calc_new(&grid, &cbasis, &pbasis, &clocal, true);
  TEST_CHECK(gkyl_prim_lbo_pkpm_is_fast_cu(pc) == true);
  gkyl_prim_lbo_calc_release(pc);
}

void
test_calc_vars_activation_cuda(void)
{
  struct gkyl_rect_grid grid, cgrid;
  struct gkyl_range local, local_ext, clocal, clocal_ext;
  make_ranges(1, 1, &grid, &cgrid, &local, &local_ext, &clocal, &clocal_ext);
  struct gkyl_basis cbasis;
  gkyl_cart_modal_serendip(&cbasis, 1, 1);
  struct gkyl_wv_eqn *eqn = gkyl_wv_ten_moment_new(0.0, false, false, 0, 0, true);
  struct gkyl_wave_geom *geom = gkyl_wave_geom_new(&cgrid, &clocal_ext, 0, 0, true);
  struct gkyl_dg_calc_pkpm_vars *up =
    gkyl_dg_calc_pkpm_vars_cu_dev_new(&cgrid, &cbasis, &clocal, eqn, geom, 0.0);
  TEST_CHECK(up->use_fast_vars_cu == true);
  gkyl_dg_calc_pkpm_vars_release(up);
  gkyl_wave_geom_release(geom);
  gkyl_wv_eqn_release(eqn);
}

// Regression for R3-02 sibling in PKPM: singleton cell with asymmetric zero-flux flags
// (zf_lo=0, zf_up=1) must select edge = +1 consistently across CPU hyper_dg and GPU fast path.
void
test_pkpm_singleton_asym_zf_cuda(void)
{
  int pcells[2] = {1, 1}, ccells[1] = {1};
  int pghost[2] = {1, 1}, cghost[1] = {1};
  double plo[2] = {-1.0, -2.0}, phi[2] = {1.0, 2.0};
  double clo[1] = {-1.0}, chi[1] = {1.0};
  struct gkyl_rect_grid pgrid, cgrid;
  gkyl_rect_grid_init(&pgrid, 2, plo, phi, pcells);
  gkyl_rect_grid_init(&cgrid, 1, clo, chi, ccells);
  struct gkyl_range prng, prng_ext, crng, crng_ext;
  gkyl_create_grid_ranges(&pgrid, pghost, &prng_ext, &prng);
  gkyl_create_grid_ranges(&cgrid, cghost, &crng_ext, &crng);

  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, 1, 1);
  gkyl_cart_modal_hybrid(&pbasis, 1, 1);

  // Use a large enough zeroed/constant auxfield buffer for all PKPM auxfields.
  struct gkyl_array *aux_h = gkyl_array_new(GKYL_DOUBLE, 32 * pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *aux_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, 32 * pbasis.num_basis, prng_ext.volume);
  gkyl_array_clear(aux_h, 0.25);
  gkyl_array_copy(aux_d, aux_h);

  struct gkyl_dg_eqn *eq_h = gkyl_dg_vlasov_pkpm_new(&cbasis, &pbasis, &crng_ext, &prng_ext, false);
  struct gkyl_dg_eqn *eq_d = gkyl_dg_vlasov_pkpm_new(&cbasis, &pbasis, &crng_ext, &prng_ext, true);
  struct gkyl_dg_vlasov_pkpm_auxfields af_h = {
    .bvar = aux_h, .bvar_surf = aux_h, .pkpm_prim = aux_h, .pkpm_prim_surf = aux_h,
    .max_b = aux_h, .pkpm_lax = aux_h, .div_b = aux_h, .pkpm_accel_vars = aux_h,
    .g_dist_source = aux_h
  };
  struct gkyl_dg_vlasov_pkpm_auxfields af_d = {
    .bvar = aux_d, .bvar_surf = aux_d, .pkpm_prim = aux_d, .pkpm_prim_surf = aux_d,
    .max_b = aux_d, .pkpm_lax = aux_d, .div_b = aux_d, .pkpm_accel_vars = aux_d,
    .g_dist_source = aux_d
  };
  gkyl_vlasov_pkpm_set_auxfields(eq_h, af_h);
  gkyl_vlasov_pkpm_set_auxfields(eq_d, af_d);

  int up_dirs[GKYL_MAX_DIM] = {0, 1};
  // Asymmetric zero-flux in vpar (dir=1): zf_lo[1]=0, zf_up[1+2]=1 on singleton cell!
  int zf[2 * GKYL_MAX_DIM] = {0};
  zf[3] = 1;
  struct gkyl_hyper_dg *hdg_h = gkyl_hyper_dg_new(&pgrid, &pbasis, eq_h, 2, up_dirs, zf, 1, false);
  struct gkyl_hyper_dg *hdg_d = gkyl_hyper_dg_new(&pgrid, &pbasis, eq_d, 2, up_dirs, zf, 1, true);
  extern bool gkyl_dg_vlasov_pkpm_hyper_fast_cu(
    const struct gkyl_hyper_dg *, const struct gkyl_range *, const struct gkyl_array *,
    struct gkyl_array *, struct gkyl_array *);
  gkyl_hyper_dg_set_fast_cu(hdg_d, gkyl_dg_vlasov_pkpm_hyper_fast_cu);

  struct gkyl_array *fin_h = gkyl_array_new(GKYL_DOUBLE, 2 * pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *fin_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, 2 * pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *rhs_h = gkyl_array_new(GKYL_DOUBLE, 2 * pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *rhs_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, 2 * pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *rhs_g = gkyl_array_new(GKYL_DOUBLE, 2 * pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *cfl_h = gkyl_array_new(GKYL_DOUBLE, 1, prng_ext.volume);
  struct gkyl_array *cfl_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, 1, prng_ext.volume);
  for (long i = 0; i < prng_ext.volume; ++i) {
    double *p = gkyl_array_fetch(fin_h, i);
    for (int k = 0; k < 2 * pbasis.num_basis; ++k) {
      p[k] = 1.0 + 0.13 * (double)(i + 1) + 0.07 * (double)k;
    }
  }
  gkyl_array_copy(fin_d, fin_h);
  gkyl_array_clear(rhs_h, 0.0);
  gkyl_array_clear(rhs_d, 0.0);
  gkyl_array_clear(cfl_h, 0.0);
  gkyl_array_clear(cfl_d, 0.0);

  gkyl_hyper_dg_advance(hdg_h, &prng, fin_h, cfl_h, rhs_h);
  gkyl_hyper_dg_advance(hdg_d, &prng, fin_d, cfl_d, rhs_d);
  gkyl_array_copy(rhs_g, rhs_d);

  int idx1[2] = {1, 1};
  const double *ph = gkyl_array_cfetch(rhs_h, gkyl_range_idx(&prng, idx1));
  const double *pg = gkyl_array_cfetch(rhs_g, gkyl_range_idx(&prng, idx1));
  double num = 0.0, den = 0.0;
  for (int k = 0; k < 2 * pbasis.num_basis; ++k) {
    double d = pg[k] - ph[k];
    num += d * d;
    den += ph[k] * ph[k];
  }
  double err = den > 0.0 ? sqrt(num / den) : sqrt(num);
  TEST_CHECK(err < 1e-13);
  TEST_MSG("pkpm singleton asym zf rel_l2=%.3e", err);

  gkyl_hyper_dg_release(hdg_h);
  gkyl_hyper_dg_release(hdg_d);
  gkyl_dg_eqn_release(eq_h);
  gkyl_dg_eqn_release(eq_d);
  gkyl_array_release(aux_h);
  gkyl_array_release(aux_d);
  gkyl_array_release(fin_h);
  gkyl_array_release(fin_d);
  gkyl_array_release(rhs_h);
  gkyl_array_release(rhs_d);
  gkyl_array_release(rhs_g);
  gkyl_array_release(cfl_h);
  gkyl_array_release(cfl_d);
}

// Regression for R4-M1: PKPM LBO diffusion on a singleton vpar dimension (Nvpar = 1) with both
// vpar zero-flux flags set must match canonical inclusion-exclusion across CPU, production GPU
// updater (fast hook installed, delegating singleton to stock hyper_dg_cu), and fallback GPU.
void
test_pkpm_lbo_diff_singleton_both_zf_cuda(void)
{
  int pcells[2] = {1, 1}, ccells[1] = {1};
  int pghost[2] = {1, 1}, cghost[1] = {1};
  double plo[2] = {-1.0, -2.0}, phi[2] = {1.0, 2.0};
  double clo[1] = {-1.0}, chi[1] = {1.0};
  struct gkyl_rect_grid pgrid, cgrid;
  gkyl_rect_grid_init(&pgrid, 2, plo, phi, pcells);
  gkyl_rect_grid_init(&cgrid, 1, clo, chi, ccells);
  struct gkyl_range prng, prng_ext, crng, crng_ext;
  gkyl_create_grid_ranges(&pgrid, pghost, &prng_ext, &prng);
  gkyl_create_grid_ranges(&cgrid, cghost, &crng_ext, &crng);

  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, 1, 1);
  gkyl_cart_modal_hybrid(&pbasis, 1, 1);
  const int nc = cbasis.num_basis, nb = pbasis.num_basis;

  struct gkyl_array *nu_h = gkyl_array_new(GKYL_DOUBLE, nc, crng_ext.volume);
  struct gkyl_array *nu_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, nc, crng_ext.volume);
  struct gkyl_array *nupm_h = gkyl_array_new(GKYL_DOUBLE, 2 * nc, crng_ext.volume);
  struct gkyl_array *nupm_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, 2 * nc, crng_ext.volume);
  gkyl_array_clear(nu_h, 0.0);
  gkyl_array_clear(nupm_h, 0.0);
  const double v0 = 1.75;
  int cidx1[1] = {1};
  double *nu_c = gkyl_array_fetch(nu_h, gkyl_range_idx(&crng, cidx1));
  double *nupm_c = gkyl_array_fetch(nupm_h, gkyl_range_idx(&crng, cidx1));
  nu_c[0] = 2.0; // nuVtSqSum / nuSum = 1.75 / 2.0 = 0.875 < vMaxSq = 4.0
  nupm_c[0] = 0.0;
  nupm_c[nc] = v0;
  gkyl_array_copy(nu_d, nu_h);
  gkyl_array_copy(nupm_d, nupm_h);

  struct gkyl_dg_lbo_pkpm_drag_auxfields drag_h = {.nuSum = nu_h, .nuPrimMomsSum = nupm_h};
  struct gkyl_dg_lbo_pkpm_diff_auxfields diff_h = {.nuSum = nu_h, .nuPrimMomsSum = nupm_h};
  struct gkyl_dg_lbo_pkpm_drag_auxfields drag_d = {.nuSum = nu_d, .nuPrimMomsSum = nupm_d};
  struct gkyl_dg_lbo_pkpm_diff_auxfields diff_d = {.nuSum = nu_d, .nuPrimMomsSum = nupm_d};

  struct gkyl_dg_updater_collisions *up_h =
    gkyl_dg_updater_lbo_pkpm_new(&pgrid, &cbasis, &pbasis, &crng, &drag_h, &diff_h, false);
  struct gkyl_dg_updater_collisions *up_d =
    gkyl_dg_updater_lbo_pkpm_new(&pgrid, &cbasis, &pbasis, &crng, &drag_d, &diff_d, true);
  TEST_CHECK(gkyl_hyper_dg_is_fast_cu(up_d->diff));

  struct gkyl_array *fin_h = gkyl_array_new(GKYL_DOUBLE, 2 * nb, prng_ext.volume);
  struct gkyl_array *fin_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, 2 * nb, prng_ext.volume);
  struct gkyl_array *rhs_h = gkyl_array_new(GKYL_DOUBLE, 2 * nb, prng_ext.volume);
  struct gkyl_array *rhs_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, 2 * nb, prng_ext.volume);
  struct gkyl_array *rhs_fb = gkyl_array_cu_dev_new(GKYL_DOUBLE, 2 * nb, prng_ext.volume);
  struct gkyl_array *rhs_g = gkyl_array_new(GKYL_DOUBLE, 2 * nb, prng_ext.volume);
  struct gkyl_array *cfl_h = gkyl_array_new(GKYL_DOUBLE, 1, prng_ext.volume);
  struct gkyl_array *cfl_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, 1, prng_ext.volume);

  // Fill ghosts with nonzero sentinels so any ghost read causes a detectable failure.
  gkyl_array_clear(fin_h, 19.0);
  int pidx1[2] = {1, 1};
  long lin1 = gkyl_range_idx(&prng, pidx1);
  double *fc = gkyl_array_fetch(fin_h, lin1);
  for (int k = 0; k < 2 * nb; ++k) {
    fc[k] = 0.0;
  }
  const double b_coeff = 2.5, c_coeff = -1.3;
  fc[0] = 3.0;
  fc[2] = b_coeff; // F_0 linear in vpar (psi_2)
  fc[nb + 0] = 1.2;
  fc[nb + 2] = c_coeff; // G_1 linear in vpar (psi_2)
  gkyl_array_copy(fin_d, fin_h);

  const double init_rhs = 5.5;
  gkyl_array_clear(rhs_h, init_rhs);
  gkyl_array_clear(rhs_d, init_rhs);
  gkyl_array_clear(rhs_fb, init_rhs);
  gkyl_array_clear(cfl_h, 0.0);
  gkyl_array_clear(cfl_d, 0.0);

  gkyl_hyper_dg_advance(up_h->diff, &prng, fin_h, cfl_h, rhs_h);
  gkyl_hyper_dg_advance(up_d->diff, &prng, fin_d, cfl_d, rhs_d);
  gkyl_hyper_dg_set_fast_cu(up_d->diff, NULL);
  gkyl_array_clear(cfl_d, 0.0);
  gkyl_hyper_dg_advance(up_d->diff, &prng, fin_d, cfl_d, rhs_fb);

  const double dv = pgrid.dx[1];
  const double exp_drhs_f0_2 =
    sqrt(0.5) * v0 * (-5.625 - 5.625 + 8.25) * b_coeff * (4.0 / (dv * dv));
  const double *ph = gkyl_array_cfetch(rhs_h, lin1);
  TEST_CHECK(fabs((ph[2] - init_rhs) - exp_drhs_f0_2) < 1e-12);
  TEST_MSG("CPU drhs_F0[2]=%.15g expected=%.15g", ph[2] - init_rhs, exp_drhs_f0_2);

  gkyl_array_copy(rhs_g, rhs_d);
  const double *pg = gkyl_array_cfetch(rhs_g, lin1);
  for (int k = 0; k < 2 * nb; ++k) {
    TEST_CHECK(fabs(pg[k] - ph[k]) < 1e-12);
    TEST_MSG("fast vs CPU k=%d: gpu=%.15g cpu=%.15g", k, pg[k], ph[k]);
  }
  gkyl_array_copy(rhs_g, rhs_fb);
  const double *pfb = gkyl_array_cfetch(rhs_g, lin1);
  for (int k = 0; k < 2 * nb; ++k) {
    TEST_CHECK(fabs(pfb[k] - ph[k]) < 1e-12);
    TEST_MSG("fallback vs CPU k=%d: fb=%.15g cpu=%.15g", k, pfb[k], ph[k]);
  }

  gkyl_dg_updater_lbo_pkpm_release(up_h);
  gkyl_dg_updater_lbo_pkpm_release(up_d);
  gkyl_array_release(nu_h);
  gkyl_array_release(nu_d);
  gkyl_array_release(nupm_h);
  gkyl_array_release(nupm_d);
  gkyl_array_release(fin_h);
  gkyl_array_release(fin_d);
  gkyl_array_release(rhs_h);
  gkyl_array_release(rhs_d);
  gkyl_array_release(rhs_fb);
  gkyl_array_release(rhs_g);
  gkyl_array_release(cfl_h);
  gkyl_array_release(cfl_d);
}

// Regression for R5-m1: 1x PKPM Vlasov singleton conf cell (Nx=1) with both x zero-flux flags set
// must delegate from fast GPU to stock canonical inclusion-exclusion and match CPU + fallback GPU.
void
test_pkpm_vlasov_singleton_both_zf_cuda(void)
{
  int pcells[2] = {1, 2}, ccells[1] = {1};
  int pghost[2] = {1, 1}, cghost[1] = {1};
  double plo[2] = {-1.0, -2.0}, phi[2] = {1.0, 2.0};
  double clo[1] = {-1.0}, chi[1] = {1.0};
  struct gkyl_rect_grid pgrid, cgrid;
  gkyl_rect_grid_init(&pgrid, 2, plo, phi, pcells);
  gkyl_rect_grid_init(&cgrid, 1, clo, chi, ccells);
  struct gkyl_range prng, prng_ext, crng, crng_ext;
  gkyl_create_grid_ranges(&pgrid, pghost, &prng_ext, &prng);
  gkyl_create_grid_ranges(&cgrid, cghost, &crng_ext, &crng);

  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, 1, 1);
  gkyl_cart_modal_hybrid(&pbasis, 1, 1);

  struct gkyl_array *aux_h = gkyl_array_new(GKYL_DOUBLE, 32 * pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *aux_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, 32 * pbasis.num_basis, prng_ext.volume);
  gkyl_array_clear(aux_h, 0.25);
  gkyl_array_copy(aux_d, aux_h);

  struct gkyl_dg_eqn *eq_h = gkyl_dg_vlasov_pkpm_new(&cbasis, &pbasis, &crng_ext, &prng_ext, false);
  struct gkyl_dg_eqn *eq_d = gkyl_dg_vlasov_pkpm_new(&cbasis, &pbasis, &crng_ext, &prng_ext, true);
  struct gkyl_dg_vlasov_pkpm_auxfields af_h = {
    .bvar = aux_h, .bvar_surf = aux_h, .pkpm_prim = aux_h, .pkpm_prim_surf = aux_h,
    .max_b = aux_h, .pkpm_lax = aux_h, .div_b = aux_h, .pkpm_accel_vars = aux_h,
    .g_dist_source = aux_h
  };
  struct gkyl_dg_vlasov_pkpm_auxfields af_d = {
    .bvar = aux_d, .bvar_surf = aux_d, .pkpm_prim = aux_d, .pkpm_prim_surf = aux_d,
    .max_b = aux_d, .pkpm_lax = aux_d, .div_b = aux_d, .pkpm_accel_vars = aux_d,
    .g_dist_source = aux_d
  };
  gkyl_vlasov_pkpm_set_auxfields(eq_h, af_h);
  gkyl_vlasov_pkpm_set_auxfields(eq_d, af_d);

  int up_dirs[GKYL_MAX_DIM] = {0, 1};
  int zf[2 * GKYL_MAX_DIM] = {0};
  zf[0] = 1;
  zf[2] = 1; // Both lo and up zero-flux in singleton conf dir x (ndim=2)
  zf[1] = 1;
  zf[3] = 1;
  struct gkyl_hyper_dg *hdg_h = gkyl_hyper_dg_new(&pgrid, &pbasis, eq_h, 2, up_dirs, zf, 1, false);
  struct gkyl_hyper_dg *hdg_d = gkyl_hyper_dg_new(&pgrid, &pbasis, eq_d, 2, up_dirs, zf, 1, true);
  extern bool gkyl_dg_vlasov_pkpm_hyper_fast_cu(
    const struct gkyl_hyper_dg *, const struct gkyl_range *, const struct gkyl_array *,
    struct gkyl_array *, struct gkyl_array *);
  gkyl_hyper_dg_set_fast_cu(hdg_d, gkyl_dg_vlasov_pkpm_hyper_fast_cu);

  struct gkyl_array *fin_h = gkyl_array_new(GKYL_DOUBLE, 2 * pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *fin_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, 2 * pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *rhs_h = gkyl_array_new(GKYL_DOUBLE, 2 * pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *rhs_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, 2 * pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *rhs_fb = gkyl_array_cu_dev_new(GKYL_DOUBLE, 2 * pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *rhs_g = gkyl_array_new(GKYL_DOUBLE, 2 * pbasis.num_basis, prng_ext.volume);
  struct gkyl_array *cfl_h = gkyl_array_new(GKYL_DOUBLE, 1, prng_ext.volume);
  struct gkyl_array *cfl_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, 1, prng_ext.volume);
  gkyl_array_clear(fin_h, 17.0); // Sentinel in ghosts
  for (int iv = 1; iv <= 2; ++iv) {
    int idx[2] = {1, iv};
    double *p = gkyl_array_fetch(fin_h, gkyl_range_idx(&prng, idx));
    for (int k = 0; k < 2 * pbasis.num_basis; ++k) {
      p[k] = 1.0 + 0.19 * (double)iv + 0.05 * (double)k;
    }
  }
  gkyl_array_copy(fin_d, fin_h);
  gkyl_array_clear(rhs_h, 0.0);
  gkyl_array_clear(rhs_d, 0.0);
  gkyl_array_clear(rhs_fb, 0.0);
  gkyl_array_clear(cfl_h, 0.0);
  gkyl_array_clear(cfl_d, 0.0);

  gkyl_hyper_dg_advance(hdg_h, &prng, fin_h, cfl_h, rhs_h);
  gkyl_hyper_dg_advance(hdg_d, &prng, fin_d, cfl_d, rhs_d);
  gkyl_hyper_dg_set_fast_cu(hdg_d, NULL);
  gkyl_array_clear(cfl_d, 0.0);
  gkyl_hyper_dg_advance(hdg_d, &prng, fin_d, cfl_d, rhs_fb);

  for (int iv = 1; iv <= 2; ++iv) {
    int idx[2] = {1, iv};
    long lin = gkyl_range_idx(&prng, idx);
    const double *ph = gkyl_array_cfetch(rhs_h, lin);
    gkyl_array_copy(rhs_g, rhs_d);
    const double *pg = gkyl_array_cfetch(rhs_g, lin);
    for (int k = 0; k < 2 * pbasis.num_basis; ++k) {
      TEST_CHECK(fabs(pg[k] - ph[k]) < 1e-12);
    }
    gkyl_array_copy(rhs_g, rhs_fb);
    const double *pfb = gkyl_array_cfetch(rhs_g, lin);
    for (int k = 0; k < 2 * pbasis.num_basis; ++k) {
      TEST_CHECK(fabs(pfb[k] - ph[k]) < 1e-12);
    }
  }

  gkyl_hyper_dg_release(hdg_h);
  gkyl_hyper_dg_release(hdg_d);
  gkyl_dg_eqn_release(eq_h);
  gkyl_dg_eqn_release(eq_d);
  gkyl_array_release(aux_h);
  gkyl_array_release(aux_d);
  gkyl_array_release(fin_h);
  gkyl_array_release(fin_d);
  gkyl_array_release(rhs_h);
  gkyl_array_release(rhs_d);
  gkyl_array_release(rhs_fb);
  gkyl_array_release(rhs_g);
  gkyl_array_release(cfl_h);
  gkyl_array_release(cfl_d);
}
#endif

// Regression for R3-04 & R4-07: verify 64-bit element offset arithmetic beyond INT_MAX
// without forming out-of-bounds pointers, AND verify gkyl_nmat_view_at on a real allocated gkyl_nmat.
void
test_nmat_view_at_64bit_offset(void)
{
  // Pure 64-bit size_t offset arithmetic (no UB pointer arithmetic).
  size_t off = 2147483649ULL; // INT_MAX + 2
  size_t elem_off = gkyl_nmat_elem_offset(off, 4, 4);
  TEST_CHECK(elem_off == off * 16ULL);
  TEST_CHECK(elem_off > (size_t)INT_MAX);

  // Real allocated gkyl_nmat view check.
  struct gkyl_nmat *m = gkyl_nmat_new(6, 4, 4);
  for (size_t k = 0; k < 6; ++k) {
    struct gkyl_mat mk = gkyl_nmat_get(m, k);
    for (size_t r = 0; r < 4; ++r) {
      for (size_t c = 0; c < 4; ++c) {
        gkyl_mat_set(&mk, r, c, 100.0 * (double)k + 10.0 * (double)r + (double)c);
      }
    }
  }
  struct gkyl_nmat view = gkyl_nmat_view_at(m, 3);
  TEST_CHECK(view.num == 3);
  TEST_CHECK(view.nr == 4 && view.nc == 4);
  TEST_CHECK(view.data == m->data + gkyl_nmat_elem_offset(3, 4, 4));
  TEST_CHECK(view.mptr == m->mptr + 3);
  struct gkyl_mat v2 = gkyl_nmat_get(&view, 2);
  struct gkyl_mat m5 = gkyl_nmat_get(m, 5);
  for (size_t r = 0; r < 4; ++r) {
    for (size_t c = 0; c < 4; ++c) {
      TEST_CHECK(gkyl_mat_get(&v2, r, c) == gkyl_mat_get(&m5, r, c));
    }
  }
  gkyl_nmat_release(m);
}

TEST_LIST = {
  {"empty_ranges_cpu", test_empty_ranges_cpu},
  {"nmat_view_at_64bit_offset", test_nmat_view_at_64bit_offset},
#ifdef GKYL_HAVE_CUDA
  {"hyper_dg_probe_ssot_cuda", test_hyper_dg_probe_ssot_cuda},
  {"mom_pkpm_activation_cuda", test_mom_pkpm_activation_cuda},
  {"calc_vars_activation_cuda", test_calc_vars_activation_cuda},
  {"pkpm_singleton_asym_zf_cuda", test_pkpm_singleton_asym_zf_cuda},
  {"pkpm_lbo_diff_singleton_both_zf_cuda", test_pkpm_lbo_diff_singleton_both_zf_cuda},
  {"pkpm_vlasov_singleton_both_zf_cuda", test_pkpm_vlasov_singleton_both_zf_cuda},
#endif
  {NULL, NULL},
};
