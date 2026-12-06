// Pair conservation of the gyrokinetic app's LBO cross collisions, through the app's own path.
//
// An electron-ion pair (m_i/m_e = 25, so nu_ei != nu_ie) with LBO self and cross collisions,
// 1x2v p1, periodic, static zero field and no collisionless terms, so that gyrokinetic_rhs returns
// the LBO df/dt only. gyrokinetic_rhs runs the moment, cross-nu, cross-moment and rhs phases in the
// app's order (gyrokinetic.c), so the test covers the wiring in gk_species_lbo.c that hands each
// species its partner's nu-weighted moments (other_cross_nu_moms, my_idx_in_other), which the
// kernel-level test ctest_prim_lbo_gyrokinetic passes by hand.
//
// Cells along x alternate:
// - clean (even cell index from 0): smooth profiles; every cross-primitive solve takes the full
//   branch;
// - steep (odd index): the ion's density and cross collision frequency are 1 + 0.85 z (z the
//   reference coordinate), positive in the cell, but their weak product (the ion's nu-weighted M0
//   and M2) has a negative corner (about -0.46 of the average). Both species' kernels test the
//   ion's nu-weighted moments and take the cell-average branch, which conserves the pair.
// Flow and temperature vary inside every cell (slopes 0.5 and 0.2-0.3), so a solve that uses
// the cell averages of its inputs imposes a different energy exchange than one that uses the
// full fields (the weak products u_s u_r, u^2 differ by slope terms in coefficient 0).
//
// Requirement, in every cell: the pair's momentum and energy change,
//   I_P = m_e <dM1_e> + m_i <dM1_i>, I_E = m_e <dM2_e> + m_i <dM2_i>,
// (<.> the cell average of the moment of df/dt; M2 = vpar^2 + 2 mu B / m) vanishes to rounding,
// measured against the exchange each species receives, X_P = (|m_e <dM1_e>| + |m_i <dM1_i>|) / 2.
//
// Tolerance, from the discretization (u = 2^-53):
// - In exact arithmetic I_P = I_E = 0 in every cell: the self-primitive moments solve the weak
//   equations that make each species' self collisions conserve M1 and M2; the cross-primitive
//   moments solve Morse's exchange so that the pair's cross parts cancel in coefficient 0 in both
//   kernel branches (all coefficients in the full branch; ctest_prim_lbo_gyrokinetic derives the
//   balance). Coefficient 0 of a moment of df/dt is exactly what the solves constrain, since
//   int psi_0 (nu u) M0 = int psi_0 (nu M0) u for exact weak products.
// - Computed, each <dM> is a chain of sums: the moment kernel sums np (phase basis size) products
//   per velocity cell over Nvpar * Nmu cells, and each df/dt coefficient sums the volume term and
//   two surface terms per velocity direction over np coefficients. n = 4 np Nvpar Nmu bounds the
//   length of every chain, so the error is at most gamma_n = n u / (1 - n u) times the sum of the
//   absolute values of the summed terms (Higham, Accuracy and Stability, ch. 3).
// - Those terms are the operator's fluxes, drag nu_sum |vpar| f and diffusion nu_sum vtsq |df/dv|.
//   The diffusion fluxes enter the M1 and M2 moments multiplied by v/dv and v^2/dv^2 before they
//   telescope, so their absolute sum exceeds the result by up to (N/2)^2 <= N^2, N = max(Nvpar,
//   Nmu). With int |vpar| f <= sqrt(M0 M2) (Cauchy-Schwarz) and vtsq M0 <= M2:
//     tol_P = gamma_n N^2 sum_s m_s <nu_sum_s> sqrt(<M0_s> <M2_s>),
//     tol_E = gamma_n N^2 sum_s m_s <nu_sum_s> <M2_s>.
//   This is a worst-case bound up to O(1) factors, which the factor 4 in n and N^2 cover.
// - The primitive-moment solves add their residual: a pair imbalance is the residual of the
//   solved exchange rows, and LU with partial pivoting on these 2 nc x 2 nc systems keeps it at a
//   few times nc u of |nu M0 u_sr| + |nu M1| + ..., i.e. of the drag terms above, far below tol.
// - Here tol / X is about 1e-9 (8.6e-10 to 5.4e-9 measured; printed). The test also requires
//   tol <= 1e-6 X in every cell, so a pair that does not conserve to 1e-6 of its exchange cannot
//   pass. The pre-PGK-10 kernels
//   miss the balance by 1e-4 to 2.5e-3 of the exchange in cell-average cells (source's kernel
//   test); a solve on full fields against one on averages misses it by the slope terms above.
//
// Mutant (must fail): hand a colliding partner its unweighted moments. From the repository root:
//   sed 's/lbo->collide_with\[i\]->lbo\.cross_nu_moms\[my_idx_in_other\[i\]\]/lbo->collide_with[i]->lbo.moms.marr/' gyrokinetic/apps/gk_species_lbo.c > gk_species_lbo_mutant.c
// The substitution hits one line (gk_species_lbo.c:538, the other_cross_nu_moms wiring);
// `grep -c 'cross_nu_moms\[my_idx_in_other' gk_species_lbo_mutant.c` must print 0. In the mutant,
// the electron tests the ion's unweighted moments, which are positive, and takes the full branch in
// the steep cells, while the ion takes the cell-average branch: I_E there is of the order of the
// slope terms, far above tol_E.
//
// Before PGK-10 (893d31912) the test compiles too (it uses only gyrokinetic_rhs and the moment
// calculators) and should fail in the steep cells: the electron tests the ion's unweighted moments
// (the mutant's wiring), and the old cell-average branch did not average alpha_E and vtsq.
#include <acutest.h>

#include <float.h>
#include <math.h>

#include <gkyl_const.h>
#include <gkyl_gyrokinetic_comms.h>
#include <gkyl_gyrokinetic_priv.h>

// Profiles of one species. The density and the cross collision frequency share the shape
// 1 + slope z, with slope 0.85 in the steep cells if the species is steep.
struct lbo_pair_species {
  double x_lower, dx; // Configuration grid along x.
  bool steep; // Whether the species is steep in the odd cells.
  double slope; // Slope of density and cross nu elsewhere.
  double n0, u0, u_slope, temp0, temp_slope; // Density, flow and temperature.
  double nu_self, nu_cross; // Collision frequencies.
};

enum { LBO_PAIR_NX = 4, LBO_PAIR_NVPAR = 12, LBO_PAIR_NMU = 8 };

// Reference coordinate z of x in its cell, and whether the cell is steep (odd index from 0).
static double
lbo_pair_cell(const struct lbo_pair_species *sp, double x, bool *steep_cell)
{
  int i = (int)floor((x - sp->x_lower) / sp->dx);
  *steep_cell = i % 2 == 1;
  return 2.0 * (x - sp->x_lower) / sp->dx - (2 * i + 1);
}

static double
lbo_pair_shape(const struct lbo_pair_species *sp, double x)
{
  bool steep_cell;
  double z = lbo_pair_cell(sp, x, &steep_cell);
  return 1.0 + (sp->steep && steep_cell ? 0.85 : sp->slope) * z;
}

static void
eval_density(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  const struct lbo_pair_species *sp = ctx;
  fout[0] = sp->n0 * lbo_pair_shape(sp, xn[0]);
}

static void
eval_upar(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  const struct lbo_pair_species *sp = ctx;
  bool steep_cell;
  double z = lbo_pair_cell(sp, xn[0], &steep_cell);
  fout[0] = sp->u0 * (1.0 + sp->u_slope * z);
}

static void
eval_temp(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  const struct lbo_pair_species *sp = ctx;
  bool steep_cell;
  double z = lbo_pair_cell(sp, xn[0], &steep_cell);
  fout[0] = sp->temp0 * (1.0 + sp->temp_slope * z);
}

static void
eval_nu_self(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  const struct lbo_pair_species *sp = ctx;
  fout[0] = sp->nu_self;
}

static void
eval_nu_cross(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  const struct lbo_pair_species *sp = ctx;
  fout[0] = sp->nu_cross * lbo_pair_shape(sp, xn[0]);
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

static struct gkyl_gyrokinetic_species
make_species(
  const char *name, const char *other, double charge, double mass, double bmag, double eps0,
  struct lbo_pair_species *sp
)
{
  // Velocity box of 6 thermal speeds at the largest temperature in the cell.
  double vmax = 6.0 * sqrt(sp->temp0 * (1.0 + fabs(sp->temp_slope)) / mass);
  struct gkyl_gyrokinetic_species s = {
    .charge = charge,
    .mass = mass,
    .vdim = 2,
    .lower = {-vmax, 0.0},
    .upper = {vmax, mass * vmax * vmax / (2.0 * bmag)},
    .cells = {LBO_PAIR_NVPAR, LBO_PAIR_NMU},
    .polarization_density = sp->n0,
    .projection =
      {
        .proj_id = GKYL_PROJ_MAXWELLIAN_PRIM,
        .density = eval_density,
        .ctx_density = sp,
        .upar = eval_upar,
        .ctx_upar = sp,
        .temp = eval_temp,
        .ctx_temp = sp,
      },
    .collisions =
      {
        .collision_id = GKYL_LBO_COLLISIONS,
        .self_nu = eval_nu_self,
        .self_nu_ctx = sp,
        .num_cross_collisions = 1,
        .cross_nu = {eval_nu_cross},
        .cross_nu_ctx = sp,
        .den_ref = sp->n0,
        .temp_ref = sp->temp0,
        .bmag_ref = bmag,
        .eps0 = eps0,
      },
  };
  snprintf(s.name, sizeof(s.name), "%s", name);
  snprintf(s.collisions.collide_with[0], sizeof(s.collisions.collide_with[0]), "%s", other);
  return s;
}

// Host copy of an app array.
static struct gkyl_array *
host_copy(const struct gkyl_array *arr)
{
  return gkyl_array_copy(mkarr(false, arr->ncomp, arr->size), arr);
}

// Smallest corner value of component c of a configuration-space field in a cell.
static double
min_corner(const struct gkyl_basis *cbasis, const double *f, int c)
{
  int cdim = cbasis->ndim;
  double zmin = INFINITY;
  for (int corner = 0; corner < (1 << cdim); ++corner) {
    double z[GKYL_MAX_CDIM];
    for (int d = 0; d < cdim; ++d) {
      z[d] = (corner >> d) & 1 ? 1.0 : -1.0;
    }
    zmin = fmin(zmin, cbasis->eval_expand(z, &f[c * cbasis->num_basis]));
  }
  return zmin;
}

static void
test_lbo_cross_pair(bool use_gpu)
{
  // Normalized units: m_e = 1, T_e = 1, n = 1, eps0 = 1, B = 1.
  const double mass[2] = {1.0, 25.0}, charge[2] = {-1.0, 1.0}, temp0[2] = {1.0, 0.5};
  const double n0 = 1.0, eps0 = 1.0, bmag = 1.0, hbar = GKYL_PLANCKS_CONSTANT_H / (2.0 * M_PI);
  const double x_lower = 0.0, x_upper = 1.0, dx = (x_upper - x_lower) / LBO_PAIR_NX;

  // Cross frequencies consistent with the app's constant alpha_E (Greene, delta = 2, beta = 0):
  // nu_sr = alpha_E (m_s + m_r) / (2 m_s n_s), so nu_ie / nu_ei = m_e / m_i.
  double alpha_E = gkyl_calc_Morse_alpha_E(
    n0, n0, mass[0], mass[1], charge[0], charge[1], temp0[0], temp0[1], bmag, eps0, hbar
  );
  double nu_cross[2];
  for (int s = 0; s < 2; ++s) {
    nu_cross[s] = alpha_E * (mass[0] + mass[1]) / (2.0 * mass[s] * n0);
  }
  struct lbo_pair_species sp[2] = {
    {
      .x_lower = x_lower,
      .dx = dx,
      .steep = false,
      .slope = 0.05,
      .n0 = n0,
      .u0 = 0.3,
      .u_slope = 0.5,
      .temp0 = temp0[0],
      .temp_slope = 0.2,
      .nu_self = nu_cross[0],
      .nu_cross = nu_cross[0],
    },
    {
      .x_lower = x_lower,
      .dx = dx,
      .steep = true,
      .slope = 0.1,
      .n0 = n0,
      .u0 = -0.05,
      .u_slope = 0.5,
      .temp0 = temp0[1],
      .temp_slope = -0.3,
      .nu_self = nu_cross[1],
      .nu_cross = nu_cross[1],
    },
  };

  struct gkyl_comm *comm = gkyl_gyrokinetic_comms_new(false, use_gpu, stderr);
  struct gkyl_gk app_inp = {
    .name = "ctest_gk_species_lbo_cross_pair",
    .cdim = 1,
    .lower = {x_lower},
    .upper = {x_upper},
    .cells = {LBO_PAIR_NX},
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
    .num_species = 2,
    .field = {.zero_init_field = true, .is_static = true},
    .parallelism = {.use_gpu = use_gpu, .cuts = {1}, .comm = comm},
  };
  app_inp.species[0] = make_species("elc", "ion", charge[0], mass[0], bmag, eps0, &sp[0]);
  app_inp.species[1] = make_species("ion", "elc", charge[1], mass[1], bmag, eps0, &sp[1]);

  gkyl_gyrokinetic_app *app = gkyl_gyrokinetic_app_new(&app_inp);
  gkyl_gyrokinetic_app_apply_ic(app, 0.0);

  // LBO df/dt of both species, through the app's rhs (no other term is enabled).
  struct gkyl_gyrokinetic_fdot_args *fdot_args = &app->fdot_args;
  for (int s = 0; s < 2; ++s) {
    fdot_args->fin[s] = app->species[s].f;
    fdot_args->fout[s] = app->species[s].f1;
    fdot_args->smom_in[s] = app->species[s].step_moms.f;
    fdot_args->smom_out[s] = app->species[s].step_moms.f1;
  }
  struct gkyl_update_status st = {0};
  gyrokinetic_rhs(app, 0.0, 1.0, fdot_args, &st);

  // Host copies: M0, M1, M2 of df/dt; of f (the LBO's own moments); nu_sum; cross nu.
  struct gkyl_array *dmoms[2], *moms[2], *nu_sum[2], *cross_nu[2], *wmoms[2];
  int np[2];
  const struct gkyl_basis *cbasis = &app->basis;
  int nc = cbasis->num_basis;
  for (int s = 0; s < 2; ++s) {
    struct gk_species *gks = &app->species[s];
    struct gk_species_moment dmom_calc = {};
    gk_species_moment_init(
      app, gks, &dmom_calc, GKYL_F_MOMENT_M0M1M2, GKYL_F_MOMENT_WEIGHT_NONE, false
    );
    gk_species_moment_calc(app, &dmom_calc, gks->local, app->local, fdot_args->fout[s]);
    dmoms[s] = host_copy(dmom_calc.marr);
    gk_species_moment_release(app, &dmom_calc);

    moms[s] = host_copy(gks->lbo.moms.marr);
    nu_sum[s] = host_copy(gks->lbo.nu_sum);
    cross_nu[s] = host_copy(gks->lbo.cross_nu[0]);
    wmoms[s] = mkarr(false, moms[s]->ncomp, moms[s]->size);
    for (int d = 0; d < 3; ++d) {
      gkyl_dg_mul_op(cbasis, d, wmoms[s], d, moms[s], 0, cross_nu[s]);
    }
    np[s] = gks->basis.num_basis;
  }

  // gamma_n and the diffusion amplification N^2 (see the header).
  double nmax = fmax(LBO_PAIR_NVPAR, LBO_PAIR_NMU), amp = nmax * nmax;
  double gamma_n[2];
  for (int s = 0; s < 2; ++s) {
    double n_ops = 4.0 * np[s] * LBO_PAIR_NVPAR * LBO_PAIR_NMU, u = 0.5 * DBL_EPSILON;
    gamma_n[s] = n_ops * u / (1.0 - n_ops * u);
  }
  double psi0 = pow(2.0, -0.5 * app->cdim); // Cell average = psi0 * coefficient 0.

  long ncells[2] = {0}, nsetup_bad = 0, nfail_p = 0, nfail_e = 0, nweak = 0;
  double worst[2][2] = {{0.0}}, worst_tol[2][2] = {{0.0}}; // [class][P, E], relative to exchange.
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &app->local);
  while (gkyl_range_iter_next(&iter)) {
    long lidx = gkyl_range_idx(&app->local, iter.idx);
    int cls = (iter.idx[0] - app->local.lower[0]) % 2; // 0 clean, 1 steep.
    ncells[cls] += 1;

    // Setup: the ion's nu-weighted M0 or M2 has a negative corner exactly in the steep cells, its
    // unweighted moments and the electron's nu-weighted moments have none.
    const double *wi = gkyl_array_cfetch(wmoms[1], lidx), *mi = gkyl_array_cfetch(moms[1], lidx);
    const double *we = gkyl_array_cfetch(wmoms[0], lidx);
    bool ion_weighted_neg = fmin(min_corner(cbasis, wi, 0), min_corner(cbasis, wi, 2)) < 0.0;
    bool ion_raw_pos = fmin(min_corner(cbasis, mi, 0), min_corner(cbasis, mi, 2)) > 0.0;
    bool elc_weighted_pos = fmin(min_corner(cbasis, we, 0), min_corner(cbasis, we, 2)) > 0.0;
    bool setup_ok = ion_weighted_neg == (cls == 1) && ion_raw_pos && elc_weighted_pos;
    nsetup_bad += !setup_ok;
    TEST_CHECK(setup_ok);
    TEST_MSG(
      "setup, cell %d (%s): ion weighted min corner M0 %.3e M2 %.3e, ion raw M0 %.3e M2 %.3e, elc "
      "weighted M0 %.3e M2 %.3e",
      iter.idx[0], cls ? "steep" : "clean", min_corner(cbasis, wi, 0), min_corner(cbasis, wi, 2),
      min_corner(cbasis, mi, 0), min_corner(cbasis, mi, 2), min_corner(cbasis, we, 0),
      min_corner(cbasis, we, 2)
    );

    double imb_p = 0.0, imb_e = 0.0, xch_p = 0.0, xch_e = 0.0, tol_p = 0.0, tol_e = 0.0;
    bool finite = true;
    for (int s = 0; s < 2; ++s) {
      const double *dm = gkyl_array_cfetch(dmoms[s], lidx), *m = gkyl_array_cfetch(moms[s], lidx);
      const double *nu = gkyl_array_cfetch(nu_sum[s], lidx);
      double dp = mass[s] * psi0 * dm[nc], de = mass[s] * psi0 * dm[2 * nc];
      double m0 = psi0 * m[0], m2 = psi0 * m[2 * nc], nuavg = psi0 * nu[0];
      finite = finite && isfinite(dp) && isfinite(de);
      imb_p += dp;
      imb_e += de;
      xch_p += 0.5 * fabs(dp);
      xch_e += 0.5 * fabs(de);
      tol_p += gamma_n[s] * amp * mass[s] * fabs(nuavg) * sqrt(fabs(m0 * m2));
      tol_e += gamma_n[s] * amp * mass[s] * fabs(nuavg) * fabs(m2);
    }
    TEST_CHECK(finite);
    TEST_MSG("cell %d: non-finite moment change", iter.idx[0]);

    // The bound must leave room to see a 1e-6 imbalance.
    bool strong = tol_p <= 1e-6 * xch_p && tol_e <= 1e-6 * xch_e;
    nweak += !strong;
    TEST_CHECK(strong);
    TEST_MSG(
      "cell %d (%s): tolerance too loose for the exchange: tol_P %.3e X_P %.3e, tol_E %.3e X_E "
      "%.3e",
      iter.idx[0], cls ? "steep" : "clean", tol_p, xch_p, tol_e, xch_e
    );

    bool ok_p = fabs(imb_p) <= tol_p, ok_e = fabs(imb_e) <= tol_e;
    nfail_p += !ok_p;
    nfail_e += !ok_e;
    TEST_CHECK(ok_p);
    TEST_MSG(
      "momentum, cell %d (%s): m_e dM1_e + m_i dM1_i = %.6e, tolerance %.3e (%.3e of the exchange "
      "%.6e); imbalance / tolerance = %.3e",
      iter.idx[0], cls ? "steep" : "clean", imb_p, tol_p, tol_p / xch_p, xch_p, fabs(imb_p) / tol_p
    );
    TEST_CHECK(ok_e);
    TEST_MSG(
      "energy, cell %d (%s): m_e dM2_e + m_i dM2_i = %.6e, tolerance %.3e (%.3e of the exchange "
      "%.6e); imbalance / tolerance = %.3e",
      iter.idx[0], cls ? "steep" : "clean", imb_e, tol_e, tol_e / xch_e, xch_e, fabs(imb_e) / tol_e
    );
    worst[cls][0] = fmax(worst[cls][0], fabs(imb_p) / xch_p);
    worst[cls][1] = fmax(worst[cls][1], fabs(imb_e) / xch_e);
    worst_tol[cls][0] = fmax(worst_tol[cls][0], tol_p / xch_p);
    worst_tol[cls][1] = fmax(worst_tol[cls][1], tol_e / xch_e);
  }
  TEST_CHECK(ncells[0] > 0 && ncells[1] > 0);
  TEST_MSG("cells: %ld clean, %ld steep", ncells[0], ncells[1]);

  printf(
    "\n  LBO cross pair %s: %ld clean, %ld steep cells (setup failures %ld, loose bounds %ld); "
    "imbalance / exchange: clean P %.3e E %.3e, steep P %.3e E %.3e; tolerance / exchange: clean "
    "P %.3e E %.3e, steep P %.3e E %.3e; failing cells P %ld E %ld",
    use_gpu ? "GPU" : "CPU", ncells[0], ncells[1], nsetup_bad, nweak, worst[0][0], worst[0][1],
    worst[1][0], worst[1][1], worst_tol[0][0], worst_tol[0][1], worst_tol[1][0], worst_tol[1][1],
    nfail_p, nfail_e
  );

  for (int s = 0; s < 2; ++s) {
    gkyl_array_release(dmoms[s]);
    gkyl_array_release(moms[s]);
    gkyl_array_release(nu_sum[s]);
    gkyl_array_release(cross_nu[s]);
    gkyl_array_release(wmoms[s]);
  }
  gkyl_gyrokinetic_app_release(app);
  gkyl_gyrokinetic_comms_release(comm);
}

static void
test_lbo_cross_pair_ho(void)
{
  test_lbo_cross_pair(false);
}

#ifdef GKYL_HAVE_CUDA
static void
test_lbo_cross_pair_dev(void)
{
  test_lbo_cross_pair(true);
}
#endif

TEST_LIST = {
  {"test_lbo_cross_pair_ho", test_lbo_cross_pair_ho},
#ifdef GKYL_HAVE_CUDA
  {"test_lbo_cross_pair_dev", test_lbo_cross_pair_dev},
#endif
  {NULL, NULL}
};
