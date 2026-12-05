// A test of calculation of moments of a distribution function.
//
#include <acutest.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#include <gkyl_array_rio.h>
#include <gkyl_array_ops.h>
#include <gkyl_dg_vlasov_calc_hamil.h>
#include <gkyl_mom_calc_bcorr.h>
#include <gkyl_mom_calc.h>
#include <gkyl_mom_vlasov.h>
#include <gkyl_prim_lbo_calc.h>
#include <gkyl_prim_lbo_calc_priv.h>
#include <gkyl_prim_lbo_cross_calc.h>
#include <gkyl_prim_lbo_cross_calc_priv.h>
#include <gkyl_prim_lbo_type.h>
#include <gkyl_proj_on_basis.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>

static inline double
maxwellian1D(double n, double vx, double ux, double vth)
{
  double v2 = (vx - ux) * (vx - ux);
  return n / sqrt(2 * M_PI * vth * vth) * exp(-v2 / (2 * vth * vth));
}

static inline double
maxwellian2D(double n, double vx, double vy, double ux, double uy, double vth)
{
  double v2 = (vx - ux) * (vx - ux) + (vy - uy) * (vy - uy);
  return n / (2 * M_PI * vth * vth) * exp(-v2 / (2 * vth * vth));
}

void
evalDistFunc1x1v(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xn[0], vx = xn[1];

  fout[0] = maxwellian1D(1.0, vx, 0.0, 1.0);
}

void
evalDistFunc1x2v(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xn[0], vx = xn[1], vy = xn[2];

  fout[0] = maxwellian2D(1.0, vx, vy, 0.0, 0.0, 1.0);
}

void
nu_prof_1x1v(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0];
  double vx = xn[1];
  fout[0] = 1.0;
}

void
nu_prof_1x2v(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0];
  double vx = xn[1];
  double vy = xn[2];
  fout[0] = 1.0;
}

// allocate array (filled with zeros)
static struct gkyl_array *
mkarr(long nc, long size)
{
  struct gkyl_array *a = gkyl_array_new(GKYL_DOUBLE, nc, size);
  return a;
}
// allocate cu_dev array
static struct gkyl_array *
mkarr_cu(long nc, long size)
{
  struct gkyl_array *a = gkyl_array_cu_dev_new(GKYL_DOUBLE, nc, size);
  return a;
}

struct skin_ghost_ranges {
  struct gkyl_range lower_skin[GKYL_MAX_DIM];
  struct gkyl_range lower_ghost[GKYL_MAX_DIM];

  struct gkyl_range upper_skin[GKYL_MAX_DIM];
  struct gkyl_range upper_ghost[GKYL_MAX_DIM];
};

// Create ghost and skin sub-ranges given a parent range
static void
skin_ghost_ranges_init(
  struct skin_ghost_ranges *sgr, const struct gkyl_range *parent, const int *ghost
)
{
  int ndim = parent->ndim;

  for (int d = 0; d < ndim; ++d) {
    gkyl_skin_ghost_ranges(
      &sgr->lower_skin[d], &sgr->lower_ghost[d], d, GKYL_LOWER_EDGE, parent, ghost
    );
    gkyl_skin_ghost_ranges(
      &sgr->upper_skin[d], &sgr->upper_ghost[d], d, GKYL_UPPER_EDGE, parent, ghost
    );
  }
}

void
test_func(
  int cdim, int vdim, int poly_order, evalf_t evalDistFunc, double f_check[], double vf_check[],
  double u_check[], double vth_check[], double ucross_check[], double vthcross_check[]
)
{
  int pdim = cdim + vdim;
  double lower[GKYL_MAX_DIM], upper[GKYL_MAX_DIM], confLower[GKYL_MAX_DIM], confUpper[GKYL_MAX_DIM];
  double velLower[GKYL_MAX_DIM], velUpper[GKYL_MAX_DIM];
  int cells[GKYL_MAX_DIM], confCells[GKYL_MAX_DIM], velCells[GKYL_MAX_DIM];

  double v_bounds[2 * vdim];

  for (int i = 0; i < pdim; ++i) {
    if (i < cdim) {
      cells[i] = 4;
      lower[i] = 0.0;
      upper[i] = 1.0;
      confLower[i] = lower[i];
      confUpper[i] = upper[i];
      confCells[i] = cells[i];
    } else {
      cells[i] = 24;
      lower[i] = -2.0;
      upper[i] = 2.0;
      v_bounds[i - cdim] = lower[i];
      v_bounds[i - cdim + vdim] = upper[i];
      velLower[i - cdim] = lower[i];
      velUpper[i - cdim] = upper[i];
      velCells[i - cdim] = cells[i];
    }
  }

  // grids
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, pdim, lower, upper, cells);
  struct gkyl_rect_grid confGrid;
  gkyl_rect_grid_init(&confGrid, cdim, confLower, confUpper, confCells);
  struct gkyl_rect_grid vel_grid;
  gkyl_rect_grid_init(&vel_grid, vdim, velLower, velUpper, velCells);

  // basis functions
  struct gkyl_basis basis, confBasis, velBasis;
  gkyl_cart_modal_serendip(&basis, pdim, poly_order);
  gkyl_cart_modal_serendip(&velBasis, vdim, poly_order);
  gkyl_cart_modal_serendip(&confBasis, cdim, poly_order);

  int confGhost[] = {0};
  struct gkyl_range confLocal, confLocal_ext; // local, local-ext conf-space ranges
  gkyl_create_grid_ranges(&confGrid, confGhost, &confLocal_ext, &confLocal);
  struct skin_ghost_ranges confSkin_ghost; // conf-space skin/ghost
  skin_ghost_ranges_init(&confSkin_ghost, &confLocal_ext, confGhost);

  int velGhost[] = {0, 0, 0};
  struct gkyl_range velLocal, velLocal_ext;
  gkyl_create_grid_ranges(&vel_grid, velGhost, &velLocal_ext, &velLocal);

  int ghost[GKYL_MAX_DIM];
  for (int i = 0; i < pdim; ++i) {
    if (i < cdim) {
      ghost[i] = confGhost[i];
    } else {
      ghost[i] = 0;
    }
  }
  struct gkyl_range local, local_ext; // local, local-ext phase-space ranges
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);
  struct skin_ghost_ranges skin_ghost; // phase-space skin/ghost
  skin_ghost_ranges_init(&skin_ghost, &local_ext, ghost);

  // projection updater for dist-function
  gkyl_proj_on_basis *projDistf =
    gkyl_proj_on_basis_new(&grid, &basis, poly_order + 1, 1, evalDistFunc, NULL);

  // create distribution function array
  struct gkyl_array *distf;
  distf = mkarr(basis.num_basis, local_ext.volume);

  // project distribution function on basis
  gkyl_proj_on_basis_advance(projDistf, 0.0, &local, distf);

  // projection updater for collision frequency
  gkyl_proj_on_basis *projNu;
  if (cdim == 1 && vdim == 1) {
    projNu = gkyl_proj_on_basis_new(&confGrid, &confBasis, poly_order + 1, 1, nu_prof_1x1v, NULL);
  } else if (cdim == 1 && vdim == 2) {
    projNu = gkyl_proj_on_basis_new(&confGrid, &confBasis, poly_order + 1, 1, nu_prof_1x2v, NULL);
  }

  // create collision frequency array
  struct gkyl_array *nu;
  nu = mkarr(confBasis.num_basis, confLocal_ext.volume);

  // project collision frequency on basis
  gkyl_proj_on_basis_advance(projNu, 0.0, &confLocal_ext, nu);

  // build hamil and gamma_inv
  struct gkyl_array *hamil = mkarr(velBasis.num_basis, velLocal.volume);
  struct gkyl_array *gamma_inv = mkarr(velBasis.num_basis, velLocal.volume);
  // Identity velocity map: used to build the Hamiltonian and by the moment/LTE updaters.
  struct gkyl_vlasov_velocity_map_inp inp_vmap[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_velocity_map *vel_map =
    gkyl_vlasov_velocity_map_new(&vel_grid, &velLocal, &velBasis, inp_vmap, false, false);
  gkyl_dg_vlasov_calc_hamil(
    &vel_grid, &velBasis, &velLocal, GKYL_MODEL_DEFAULT, vel_map, hamil, gamma_inv, false
  );

  struct gkyl_mom_vlasov_inp inp_mom = {
    .conf_basis = &confBasis,
    .phase_basis = &basis,
    .vel_range = &velLocal,
    .hamil_range = &velLocal,
    .hamil = hamil,
    .model_id = GKYL_MODEL_DEFAULT,
    .hamil_id = gkyl_hamil_id_from_model_id(GKYL_MODEL_DEFAULT),
    .mom_type = GKYL_F_MOMENT_M0M1M2,
    .use_gpu = false,
    .vel_map = vel_map,
  };

  struct gkyl_mom_type *vm_moms_t = gkyl_mom_vlasov_inew(&inp_mom);
  gkyl_mom_calc *moms_calc = gkyl_mom_calc_new(&grid, vm_moms_t, false);

  // create moment arrays
  struct gkyl_array *moms;
  moms = mkarr(confBasis.num_basis * (vdim + 2), confLocal_ext.volume);

  // compute the moments
  gkyl_mom_calc_advance(moms_calc, &local, &confLocal, distf, moms);

  gkyl_mom_calc_bcorr *bcorr_calc =
    gkyl_mom_calc_bcorr_lbo_vlasov_new(&grid, &confBasis, &basis, v_bounds, false);

  // create moment arrays
  struct gkyl_array *boundary_corrections;
  boundary_corrections = mkarr((vdim + 1) * confBasis.num_basis, confLocal_ext.volume);

  // compute the moment corrections
  gkyl_mom_calc_bcorr_advance(bcorr_calc, &local, &confLocal, distf, boundary_corrections);

  // Check boundary corrections of momentum and energy.
  // 1-indexed for interfacing with G2 Lua layer
  for (unsigned int i = 1; i < cells[0] + 1; ++i) {
    int cidx[] = {i};
    long linc = gkyl_range_idx(&confLocal, cidx);
    double *fptr = gkyl_array_fetch(boundary_corrections, linc);
    for (unsigned int k = 0; k < confBasis.num_basis; ++k) {
      TEST_CHECK(gkyl_compare(f_check[k], fptr[k], 1e-12));
      TEST_CHECK(gkyl_compare(vf_check[k], fptr[k + vdim * confBasis.num_basis], 1e-12));
    }
  }

  gkyl_prim_lbo_calc *primcalc =
    gkyl_prim_lbo_vlasov_calc_new(&grid, &confBasis, &basis, &confLocal, false);
  gkyl_prim_lbo_cross_calc *crossprimcalc =
    gkyl_prim_lbo_vlasov_cross_calc_new(&grid, &confBasis, &basis, &confLocal, false);

  const struct gkyl_prim_lbo_type *prim = gkyl_prim_lbo_calc_get_prim(primcalc);

  TEST_CHECK(prim->cdim == cdim);
  TEST_CHECK(prim->pdim == pdim);
  TEST_CHECK(prim->poly_order == poly_order);
  TEST_CHECK(prim->num_config == confBasis.num_basis);
  TEST_CHECK(prim->num_phase == basis.num_basis);

  // create moment arrays
  struct gkyl_array *u, *vth, *prim_moms;
  u = mkarr(vdim * confBasis.num_basis, confLocal_ext.volume);
  vth = mkarr(confBasis.num_basis, confLocal_ext.volume);
  prim_moms = mkarr((vdim + 1) * confBasis.num_basis, confLocal_ext.volume);

  // compute the moment corrections
  gkyl_prim_lbo_calc_advance(primcalc, &confLocal, moms, boundary_corrections, nu, prim_moms);

  gkyl_array_set_offset(u, 1., prim_moms, 0);
  gkyl_array_set_offset(vth, 1., prim_moms, vdim * confBasis.num_basis);

  // Check u
  // 1-indexed for interfacing with G2 Lua layer
  for (unsigned int i = 1; i < cells[0] + 1; ++i) {
    int cidx[] = {i};
    long linc = gkyl_range_idx(&confLocal, cidx);
    double *uptr = gkyl_array_fetch(u, linc);
    for (unsigned int k = 0; k < confBasis.num_basis; ++k) {
      TEST_CHECK(gkyl_compare(u_check[k], uptr[k], 1e-12));
      TEST_MSG("Expected: %.13e in cell (%d)", u_check[k], i);
      TEST_MSG("Produced: %.13e", uptr[k]);
    }
  }

  // Check vtSq.
  // 1-indexed for interfacing with G2 Lua layer
  for (unsigned int i = 1; i < cells[0] + 1; ++i) {
    int cidx[] = {i};
    long linc = gkyl_range_idx(&confLocal, cidx);
    double *vthptr = gkyl_array_fetch(vth, linc);
    for (unsigned int k = 0; k < confBasis.num_basis; ++k) {
      TEST_CHECK(gkyl_compare(vth_check[k], vthptr[k], 1e-12));
      TEST_MSG("Expected: %.13e in cell (%d)", vth_check[k], i);
      TEST_MSG("Produced: %.13e", vthptr[k]);
    }
  }

  struct gkyl_array *u_out = mkarr(vdim * confBasis.num_basis, confLocal_ext.volume);
  struct gkyl_array *vtsq_out = mkarr(confBasis.num_basis, confLocal_ext.volume);
  struct gkyl_array *prim_moms_out = mkarr((vdim + 1) * confBasis.num_basis, confLocal_ext.volume);
  struct gkyl_array *greene = mkarr(confBasis.num_basis, confLocal_ext.volume);
  gkyl_array_clear(greene, 1.0);
  struct gkyl_array *cross_prim_moms = prim_moms;
  double self_m = 1.;
  double cross_m = self_m;

  // MF 2022/09/13: the second moms here should be cross_moms, but we pass moms
  // for simplicity in this (infrastructure) test.
  gkyl_prim_lbo_cross_calc_advance(
    crossprimcalc, &confLocal, greene, self_m, moms, prim_moms, cross_m, moms, cross_prim_moms,
    boundary_corrections, nu, prim_moms_out
  );

  gkyl_array_set_offset(u_out, 1., prim_moms_out, 0);
  gkyl_array_set_offset(vtsq_out, 1., prim_moms_out, vdim * confBasis.num_basis);

  // Check cross u
  // 1-indexed for interfacing with G2 Lua layer
  for (unsigned int i = 1; i < cells[0] + 1; ++i) {
    int cidx[] = {i};
    long linc = gkyl_range_idx(&confLocal, cidx);
    double *uptr = gkyl_array_fetch(u_out, linc);
    for (unsigned int k = 0; k < confBasis.num_basis; ++k) {
      TEST_CHECK(gkyl_compare(ucross_check[k], uptr[k], 1e-12));
      TEST_MSG("Expected: %.13e in cell (%d)", ucross_check[k], i);
      TEST_MSG("Produced: %.13e", uptr[k]);
    }
  }

  // Check cross vtsq
  // 1-indexed for interfacing with G2 Lua layer
  for (unsigned int i = 1; i < cells[0] + 1; ++i) {
    int cidx[] = {i};
    long linc = gkyl_range_idx(&confLocal, cidx);
    double *vthptr = gkyl_array_fetch(vtsq_out, linc);
    for (unsigned int k = 0; k < confBasis.num_basis; ++k) {
      TEST_CHECK(gkyl_compare(vthcross_check[k], vthptr[k], 1e-12));
      TEST_MSG("Expected: %.13e in cell (%d)", vthcross_check[k], i);
      TEST_MSG("Produced: %.13e", vthptr[k]);
    }
  }

  gkyl_array_release(moms);
  gkyl_mom_calc_release(moms_calc);
  gkyl_mom_type_release(vm_moms_t);

  gkyl_array_release(boundary_corrections);
  gkyl_mom_calc_bcorr_release(bcorr_calc);

  gkyl_proj_on_basis_release(projDistf);
  gkyl_array_release(distf);

  gkyl_proj_on_basis_release(projNu);
  gkyl_array_release(nu);

  gkyl_array_release(u);
  gkyl_array_release(vth);
  gkyl_array_release(prim_moms);
  gkyl_prim_lbo_calc_release(primcalc);

  gkyl_array_release(u_out);
  gkyl_array_release(vtsq_out);
  gkyl_array_release(prim_moms_out);
  gkyl_array_release(greene);
  gkyl_prim_lbo_cross_calc_release(crossprimcalc);
  gkyl_vlasov_velocity_map_release(vel_map);
}

#ifdef GKYL_HAVE_CUDA
void
test_func_cu(
  int cdim, int vdim, int poly_order, evalf_t evalDistFunc, double f_check[], double vf_check[],
  double u_check[], double vth_check[], double ucross_check[], double vthcross_check[]
)
{
  int pdim = cdim + vdim;
  double lower[GKYL_MAX_DIM], upper[GKYL_MAX_DIM], confLower[GKYL_MAX_DIM], confUpper[GKYL_MAX_DIM];
  double velLower[GKYL_MAX_DIM], velUpper[GKYL_MAX_DIM];
  int cells[GKYL_MAX_DIM], confCells[GKYL_MAX_DIM], velCells[GKYL_MAX_DIM];

  double v_bounds[2 * vdim];

  for (int i = 0; i < pdim; ++i) {
    if (i < cdim) {
      cells[i] = 4;
      lower[i] = 0.0;
      upper[i] = 1.0;
      confLower[i] = lower[i];
      confUpper[i] = upper[i];
      confCells[i] = cells[i];
    } else {
      cells[i] = 24;
      lower[i] = -2.0;
      upper[i] = 2.0;
      v_bounds[i - cdim] = lower[i];
      v_bounds[i - cdim + vdim] = upper[i];
      velLower[i - cdim] = lower[i];
      velUpper[i - cdim] = upper[i];
      velCells[i - cdim] = cells[i];
    }
  }

  // grids
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, pdim, lower, upper, cells);
  struct gkyl_rect_grid confGrid;
  gkyl_rect_grid_init(&confGrid, cdim, confLower, confUpper, confCells);
  struct gkyl_rect_grid vel_grid;
  gkyl_rect_grid_init(&vel_grid, vdim, velLower, velUpper, velCells);

  // basis functions
  struct gkyl_basis basis, confBasis, velBasis;
  gkyl_cart_modal_serendip(&basis, pdim, poly_order);
  gkyl_cart_modal_serendip(&velBasis, vdim, poly_order);
  gkyl_cart_modal_serendip(&confBasis, cdim, poly_order);

  int confGhost[] = {0};
  struct gkyl_range confLocal, confLocal_ext; // local, local-ext conf-space ranges
  gkyl_create_grid_ranges(&confGrid, confGhost, &confLocal_ext, &confLocal);
  struct skin_ghost_ranges confSkin_ghost; // conf-space skin/ghost
  skin_ghost_ranges_init(&confSkin_ghost, &confLocal_ext, confGhost);

  int velGhost[] = {0, 0, 0};
  struct gkyl_range velLocal, velLocal_ext;
  gkyl_create_grid_ranges(&vel_grid, velGhost, &velLocal_ext, &velLocal);

  int ghost[GKYL_MAX_DIM];
  for (int i = 0; i < pdim; ++i) {
    if (i < cdim) {
      ghost[i] = confGhost[i];
    } else {
      ghost[i] = 0;
    }
  }
  struct gkyl_range local, local_ext; // local, local-ext phase-space ranges
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);
  struct skin_ghost_ranges skin_ghost; // phase-space skin/ghost
  skin_ghost_ranges_init(&skin_ghost, &local_ext, ghost);

  // projection updater for dist-function
  gkyl_proj_on_basis *projDistf =
    gkyl_proj_on_basis_new(&grid, &basis, poly_order + 1, 1, evalDistFunc, NULL);

  // create distribution function array
  struct gkyl_array *distf, *distf_cu;
  distf = mkarr(basis.num_basis, local_ext.volume);
  distf_cu = mkarr_cu(basis.num_basis, local_ext.volume);

  // project distribution function on basis
  gkyl_proj_on_basis_advance(projDistf, 0.0, &local, distf);
  gkyl_array_copy(distf_cu, distf);

  // projection updater for collision frequency
  gkyl_proj_on_basis *projNu;
  if (cdim == 1 && vdim == 1) {
    projNu = gkyl_proj_on_basis_new(&confGrid, &confBasis, poly_order + 1, 1, nu_prof_1x1v, NULL);
  } else if (cdim == 1 && vdim == 2) {
    projNu = gkyl_proj_on_basis_new(&confGrid, &confBasis, poly_order + 1, 1, nu_prof_1x2v, NULL);
  }

  // create collision frequency array
  struct gkyl_array *nu, *nu_cu;
  nu = mkarr(confBasis.num_basis, confLocal_ext.volume);
  nu_cu = mkarr_cu(confBasis.num_basis, confLocal_ext.volume);

  // project collision frequency on basis
  gkyl_proj_on_basis_advance(projNu, 0.0, &confLocal_ext, nu);
  gkyl_array_copy(nu_cu, nu);

  // build hamil and gamma_inv (device-resident: the device Hamiltonian
  // calculation dereferences the gkyl_array structs on the GPU)
  struct gkyl_array *hamil = mkarr_cu(velBasis.num_basis, velLocal.volume);
  struct gkyl_array *gamma_inv = mkarr_cu(velBasis.num_basis, velLocal.volume);
  // Identity velocity map: used to build the Hamiltonian and by the moment/LTE updaters.
  struct gkyl_vlasov_velocity_map_inp inp_vmap[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_velocity_map *vel_map =
    gkyl_vlasov_velocity_map_new(&vel_grid, &velLocal, &velBasis, inp_vmap, false, true);
  gkyl_dg_vlasov_calc_hamil(
    &vel_grid, &velBasis, &velLocal, GKYL_MODEL_DEFAULT, vel_map, hamil, gamma_inv, true
  );

  struct gkyl_mom_vlasov_inp inp_mom = {
    .conf_basis = &confBasis,
    .phase_basis = &basis,
    .vel_range = &velLocal,
    .hamil_range = &velLocal,
    .hamil = hamil,
    .model_id = GKYL_MODEL_DEFAULT,
    .hamil_id = gkyl_hamil_id_from_model_id(GKYL_MODEL_DEFAULT),
    .mom_type = GKYL_F_MOMENT_M0M1M2,
    .use_gpu = true,
    .vel_map = vel_map,
  };

  struct gkyl_mom_type *vm_moms_t = gkyl_mom_vlasov_inew(&inp_mom);
  gkyl_mom_calc *moms_calc = gkyl_mom_calc_new(&grid, vm_moms_t, true);

  // create moment arrays
  struct gkyl_array *moms_cu;
  moms_cu = mkarr_cu(confBasis.num_basis * (vdim + 2), confLocal_ext.volume);

  // compute the moments
  gkyl_mom_calc_advance_cu(moms_calc, &local, &confLocal, distf_cu, moms_cu);

  gkyl_mom_calc_bcorr *bcorr_calc =
    gkyl_mom_calc_bcorr_lbo_vlasov_new(&grid, &confBasis, &basis, v_bounds, true);

  // create moment arrays
  struct gkyl_array *boundary_corrections_cu;
  boundary_corrections_cu = mkarr_cu((vdim + 1) * confBasis.num_basis, confLocal_ext.volume);

  // compute the moment corrections
  gkyl_mom_calc_bcorr_advance(bcorr_calc, &local, &confLocal, distf_cu, boundary_corrections_cu);

  gkyl_prim_lbo_calc *primcalc =
    gkyl_prim_lbo_vlasov_calc_new(&grid, &confBasis, &basis, &confLocal, true);
  gkyl_prim_lbo_cross_calc *crossprimcalc =
    gkyl_prim_lbo_vlasov_cross_calc_new(&grid, &confBasis, &basis, &confLocal, true);

  // create moment arrays
  struct gkyl_array *u, *vth, *u_cu, *vth_cu, *prim_moms_cu;
  u = mkarr(vdim * confBasis.num_basis, confLocal_ext.volume);
  vth = mkarr(confBasis.num_basis, confLocal_ext.volume);
  u_cu = mkarr_cu(vdim * confBasis.num_basis, confLocal_ext.volume);
  vth_cu = mkarr_cu(confBasis.num_basis, confLocal_ext.volume);
  prim_moms_cu = mkarr_cu((vdim + 1) * confBasis.num_basis, confLocal_ext.volume);

  // compute the moment corrections
  gkyl_prim_lbo_calc_advance(
    primcalc, &confLocal, moms_cu, boundary_corrections_cu, nu_cu, prim_moms_cu
  );

  gkyl_array_set_offset(u_cu, 1., prim_moms_cu, 0);
  gkyl_array_set_offset(vth_cu, 1., prim_moms_cu, vdim * confBasis.num_basis);

  gkyl_array_copy(u, u_cu);
  gkyl_array_copy(vth, vth_cu);

  // Check u
  // 1-indexed for interfacing with G2 Lua layer
  for (unsigned int i = 1; i < cells[0] + 1; ++i) {
    int cidx[] = {i};
    long linc = gkyl_range_idx(&confLocal, cidx);
    double *uptr = gkyl_array_fetch(u, linc);
    for (unsigned int k = 0; k < confBasis.num_basis; ++k) {
      TEST_CHECK(gkyl_compare(u_check[k], uptr[k], 1e-12));
    }
  }

  // Check vtSq.
  // 1-indexed for interfacing with G2 Lua layer
  for (unsigned int i = 1; i < cells[0] + 1; ++i) {
    int cidx[] = {i};
    long linc = gkyl_range_idx(&confLocal, cidx);
    double *vthptr = gkyl_array_fetch(vth, linc);
    for (unsigned int k = 0; k < confBasis.num_basis; ++k) {
      TEST_CHECK(gkyl_compare(vth_check[k], vthptr[k], 1e-12));
    }
  }

  struct gkyl_array *u_out = mkarr(vdim * confBasis.num_basis, confLocal_ext.volume);
  struct gkyl_array *vtsq_out = mkarr(confBasis.num_basis, confLocal_ext.volume);
  struct gkyl_array *u_out_cu = mkarr_cu(vdim * confBasis.num_basis, confLocal_ext.volume);
  struct gkyl_array *vtsq_out_cu = mkarr_cu(confBasis.num_basis, confLocal_ext.volume);
  struct gkyl_array *prim_moms_out_cu =
    mkarr_cu((vdim + 1) * confBasis.num_basis, confLocal_ext.volume);
  struct gkyl_array *greene_cu = mkarr_cu(confBasis.num_basis, confLocal_ext.volume);
  struct gkyl_array *cross_prim_moms = prim_moms_cu;
  double self_m = 1.;
  double cross_m = self_m;
  gkyl_array_clear(greene_cu, 1.0);

  // MF 2022/09/13: the second moms here should be cross_moms, but we pass moms
  // for simplicity in this (infrastructure) test.
  gkyl_prim_lbo_cross_calc_advance(
    crossprimcalc, &confLocal, greene_cu, self_m, moms_cu, prim_moms_cu, cross_m, moms_cu,
    cross_prim_moms, boundary_corrections_cu, nu_cu, prim_moms_out_cu
  );

  gkyl_array_set_offset(u_out_cu, 1., prim_moms_out_cu, 0);
  gkyl_array_set_offset(vtsq_out_cu, 1., prim_moms_out_cu, vdim * confBasis.num_basis);

  gkyl_array_copy(u_out, u_out_cu);
  gkyl_array_copy(vtsq_out, vtsq_out_cu);

  // Check cross u
  // 1-indexed for interfacing with G2 Lua layer
  for (unsigned int i = 1; i < cells[0] + 1; ++i) {
    int cidx[] = {i};
    long linc = gkyl_range_idx(&confLocal, cidx);
    double *uptr = gkyl_array_fetch(u_out, linc);
    for (unsigned int k = 0; k < confBasis.num_basis; ++k) {
      TEST_CHECK(gkyl_compare(ucross_check[k], uptr[k], 1e-12));
    }
  }

  // Check cross vtsq
  // 1-indexed for interfacing with G2 Lua layer
  for (unsigned int i = 1; i < cells[0] + 1; ++i) {
    int cidx[] = {i};
    long linc = gkyl_range_idx(&confLocal, cidx);
    double *vthptr = gkyl_array_fetch(vtsq_out, linc);
    for (unsigned int k = 0; k < confBasis.num_basis; ++k) {
      TEST_CHECK(gkyl_compare(vthcross_check[k], vthptr[k], 1e-12));
    }
  }

  // release memory for objects
  gkyl_array_release(hamil);
  gkyl_vlasov_velocity_map_release(vel_map);
  gkyl_array_release(gamma_inv);
  gkyl_array_release(moms_cu);
  gkyl_mom_calc_release(moms_calc);
  gkyl_mom_type_release(vm_moms_t);

  gkyl_array_release(boundary_corrections_cu);
  gkyl_mom_calc_bcorr_release(bcorr_calc);

  gkyl_proj_on_basis_release(projNu);
  gkyl_array_release(nu);
  gkyl_array_release(nu_cu);

  gkyl_proj_on_basis_release(projDistf);
  gkyl_array_release(distf);
  gkyl_array_release(distf_cu);

  gkyl_array_release(u);
  gkyl_array_release(vth);
  gkyl_array_release(u_cu);
  gkyl_array_release(vth_cu);
  gkyl_array_release(prim_moms_cu);
  gkyl_prim_lbo_calc_release(primcalc);

  gkyl_array_release(u_out);
  gkyl_array_release(vtsq_out);
  gkyl_array_release(u_out_cu);
  gkyl_array_release(vtsq_out_cu);
  gkyl_array_release(prim_moms_out_cu);
  gkyl_array_release(greene_cu);
  gkyl_prim_lbo_cross_calc_release(crossprimcalc);
}
#endif

void
test_prim_vlasov_1x1v_p2_ho()
{
  int poly_order = 2;
  int vdim = 1, cdim = 1;

  double f_check[] = {0.0, 0.0, 0.0};
  double vf_check[] = {0.30543841971927, 0.0, 0.0};
  double u_check[] = {0.0, 0.0, 0.0};
  double vth_check[] = {1.4142398195471544, 0.0, 0.0};
  double ucross_check[] = {0.0, 0.0, 0.0};
  double vthcross_check[] = {1.4142398195471544, 0.0, 0.0};

  test_func(
    cdim, vdim, poly_order, evalDistFunc1x1v, f_check, vf_check, u_check, vth_check, ucross_check,
    vthcross_check
  );
}

void
test_prim_vlasov_1x2v_p2_ho()
{
  int poly_order = 2;
  int vdim = 2, cdim = 1;

  double f_check[] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  double vf_check[] = {0.583081782023233, 0.0, 0.0, 0.0, 0.0, 0.0};
  double u_check[] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  double vth_check[] = {1.4142398195471586, 0.0, 0.0};
  double ucross_check[] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  double vthcross_check[] = {1.4142398195471586, 0.0, 0.0};

  test_func(
    cdim, vdim, poly_order, evalDistFunc1x2v, f_check, vf_check, u_check, vth_check, ucross_check,
    vthcross_check
  );
}

#ifdef GKYL_HAVE_CUDA
void
test_prim_vlasov_1x1v_p2_dev()
{
  int poly_order = 2;
  int vdim = 1, cdim = 1;

  double f_check[] = {0.0, 0.0, 0.0};
  double vf_check[] = {0.30543841971927, 0.0, 0.0};
  double u_check[] = {0.0, 0.0, 0.0};
  double vth_check[] = {1.4142398195471544, 0.0, 0.0};
  double ucross_check[] = {0.0, 0.0, 0.0};
  double vthcross_check[] = {1.4142398195471544, 0.0, 0.0};

  test_func_cu(
    cdim, vdim, poly_order, evalDistFunc1x1v, f_check, vf_check, u_check, vth_check, ucross_check,
    vthcross_check
  );
}

void
test_prim_vlasov_1x2v_p2_dev()
{
  int poly_order = 2;
  int vdim = 2, cdim = 1;

  double f_check[] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  double vf_check[] = {0.583081782023233, 0.0, 0.0, 0.0, 0.0, 0.0};
  double u_check[] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  double vth_check[] = {1.4142398195471586, 0.0, 0.0};
  double ucross_check[] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  double vthcross_check[] = {1.4142398195471586, 0.0, 0.0};

  test_func_cu(
    cdim, vdim, poly_order, evalDistFunc1x2v, f_check, vf_check, u_check, vth_check, ucross_check,
    vthcross_check
  );
}
#endif

#ifdef GKYL_HAVE_CUDA
// Synthetic configuration-space fields of a species: density, flow, thermal speed squared, collision
// frequency and boundary corrections, varying along every configuration direction with a phase.
struct prim_rows_species {
  int cdim, udim;
  double n0, u0[3], vt20, nu0, phase;
};

static double
prim_rows_wave(const struct prim_rows_species *sp, const double *xn, int k)
{
  double w = 0.0;
  for (int d = 0; d < sp->cdim; ++d) {
    w += cos(2.0 * M_PI * (d + 1) * xn[d] + sp->phase + 0.7 * k);
  }
  return w / sp->cdim;
}

// Moments M0, M1 (udim components), M2 of the species.
static void
prim_rows_moms(double t, const double *xn, double *fout, void *ctx)
{
  const struct prim_rows_species *sp = ctx;
  double n = sp->n0 * (1.0 + 0.2 * prim_rows_wave(sp, xn, 0));
  double vt2 = sp->vt20 * (1.0 + 0.1 * prim_rows_wave(sp, xn, 1));
  double u2 = 0.0;
  fout[0] = n;
  for (int d = 0; d < sp->udim; ++d) {
    double u = sp->u0[d] * (1.0 + 0.3 * prim_rows_wave(sp, xn, 2 + d));
    fout[1 + d] = n * u;
    u2 += u * u;
  }
  fout[1 + sp->udim] = n * (u2 + sp->udim * vt2);
}

// Flow (udim components) and thermal speed squared of the species.
static void
prim_rows_prim(double t, const double *xn, double *fout, void *ctx)
{
  const struct prim_rows_species *sp = ctx;
  for (int d = 0; d < sp->udim; ++d) {
    fout[d] = sp->u0[d] * (1.0 + 0.3 * prim_rows_wave(sp, xn, 2 + d));
  }
  fout[sp->udim] = sp->vt20 * (1.0 + 0.1 * prim_rows_wave(sp, xn, 1));
}

// Momentum (udim components) and energy boundary corrections of the species.
static void
prim_rows_bcorr(double t, const double *xn, double *fout, void *ctx)
{
  const struct prim_rows_species *sp = ctx;
  for (int d = 0; d <= sp->udim; ++d) {
    fout[d] = 0.01 * sp->n0 * prim_rows_wave(sp, xn, 5 + d);
  }
}

// Collision frequency (or Greene factor) of the species.
static void
prim_rows_nu(double t, const double *xn, double *fout, void *ctx)
{
  const struct prim_rows_species *sp = ctx;
  fout[0] = sp->nu0 * (1.0 + 0.25 * prim_rows_wave(sp, xn, 9));
}

static struct gkyl_array *
prim_rows_project(
  const struct gkyl_rect_grid *grid, const struct gkyl_basis *basis, const struct gkyl_range *rng,
  int ncomp, evalf_t eval, void *ctx
)
{
  struct gkyl_array *arr = mkarr(ncomp * basis->num_basis, rng->volume);
  gkyl_proj_on_basis *proj =
    gkyl_proj_on_basis_new(grid, basis, basis->poly_order + 1, ncomp, eval, ctx);
  gkyl_proj_on_basis_advance(proj, 0.0, rng, arr);
  gkyl_proj_on_basis_release(proj);
  return arr;
}

static struct gkyl_array *
prim_rows_to_dev(const struct gkyl_array *host)
{
  return gkyl_array_copy(mkarr_cu(host->ncomp, host->size), host);
}

static struct gkyl_array *
prim_rows_to_host(const struct gkyl_array *dev)
{
  return gkyl_array_copy(mkarr(dev->ncomp, dev->size), dev);
}

// Value of prim_rows_rel_l2 for results that cannot be compared (a nonfinite value or difference):
// finite, and above every tolerance. The default build compiles this file with fast math
// (-ffinite-math-only), under which the compiler may fold isfinite() to true and a comparison with
// INFINITY to false, so neither can carry this result.
static const double prim_rows_not_comparable = DBL_MAX;

// True if x is finite, read from the exponent field of its bit pattern (all ones for infinities and
// NaNs), which fast math cannot fold away.
static bool
prim_rows_is_finite(double x)
{
  uint64_t bits;
  memcpy(&bits, &x, sizeof(bits));
  return ((bits >> 52) & 0x7ff) != 0x7ff;
}

// Value of the outputs before the updaters run: cells outside the advanced range must keep it.
static const double prim_rows_sentinel = -7.5;

// ||gpu - host||_2 / ||host||_2 over the cells of rng (norms accumulated with dynamic scaling), or
// prim_rows_not_comparable if a value or difference is not finite. Clears *ghosts_kept unless every
// value of both arrays outside rng still holds the sentinel.
static double
prim_rows_rel_l2(
  const struct gkyl_range *rng, const struct gkyl_range *local_ext, const struct gkyl_array *host,
  const struct gkyl_array *gpu, bool *ghosts_kept
)
{
  double scale_d = 0.0, sum_d = 1.0, scale_h = 0.0, sum_h = 1.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, local_ext);
  while (gkyl_range_iter_next(&iter)) {
    long lidx = gkyl_range_idx(local_ext, iter.idx);
    const double *h = gkyl_array_cfetch(host, lidx), *g = gkyl_array_cfetch(gpu, lidx);
    bool interior = gkyl_range_contains_idx(rng, iter.idx);
    for (int k = 0; k < host->ncomp; ++k) {
      if (!interior) {
        if (h[k] != prim_rows_sentinel || g[k] != prim_rows_sentinel) {
          *ghosts_kept = false;
        }
        continue;
      }
      double diff = g[k] - h[k];
      if (!prim_rows_is_finite(h[k]) || !prim_rows_is_finite(g[k]) || !prim_rows_is_finite(diff)) {
        return prim_rows_not_comparable;
      }
      double vals[2] = {fabs(diff), fabs(h[k])};
      double *scale[2] = {&scale_d, &scale_h}, *sum[2] = {&sum_d, &sum_h};
      for (int j = 0; j < 2; ++j) {
        if (vals[j] > *scale[j]) {
          *sum[j] = 1.0 + *sum[j] * (*scale[j] / vals[j]) * (*scale[j] / vals[j]);
          *scale[j] = vals[j];
        } else if (vals[j] > 0.0) {
          *sum[j] += (vals[j] / *scale[j]) * (vals[j] / *scale[j]);
        }
      }
    }
  }
  double norm_d = scale_d * sqrt(sum_d), norm_h = scale_h * sqrt(sum_h);
  return norm_h > 0.0 ? norm_d / norm_h : (norm_d == 0.0 ? 0.0 : prim_rows_not_comparable);
}

// One GPU self- and one cross-primitive-moment updater reused on configuration ranges of growing
// then shrinking volume: a 64 x 64 sub-range, the 72 x 72 local range and another 64 x 64
// sub-range, each advance against host updaters created for its range (cells outside it keep the
// sentinel). 2x2v ser p2 (N = 24): the Vlasov types run the generic advances (set kernel, batched
// gkyl_nmat_linsolve_lu_pa on As, xs and the LU memory, copy), whose buffers must follow the range:
// the second advance needs more systems than the first, the third fewer (a batch sized for the
// larger range would solve stale systems).
static void
prim_regrow_check(void)
{
  const int cdim = 2, vdim = 2, pdim = 4, udim = 2, cells[2] = {72, 72};
  double lower[4], upper[4];
  int pcells[4], ghost[2] = {1, 1};
  for (int d = 0; d < pdim; ++d) {
    lower[d] = d < cdim ? 0.0 : -3.0;
    upper[d] = d < cdim ? 1.0 : 3.0;
    pcells[d] = d < cdim ? cells[d] : 2;
  }
  struct gkyl_rect_grid conf_grid, grid;
  gkyl_rect_grid_init(&conf_grid, cdim, lower, upper, cells);
  gkyl_rect_grid_init(&grid, pdim, lower, upper, pcells);
  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 2);
  gkyl_cart_modal_serendip(&pbasis, pdim, 2);
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&conf_grid, ghost, &local_ext, &local);
  const int sys_n = cbasis.num_basis * (udim + 1);

  // Advance ranges: small, large, small.
  struct gkyl_range rngs[3];
  const int sub_lower[2][2] = {{5, 3}, {2, 7}}, sub_upper[2][2] = {{68, 66}, {65, 70}};
  gkyl_sub_range_init(&rngs[0], &local, sub_lower[0], sub_upper[0]);
  rngs[1] = local;
  gkyl_sub_range_init(&rngs[2], &local, sub_lower[1], sub_upper[1]);
  TEST_CHECK(rngs[0].volume == 4096 && rngs[2].volume == 4096 && rngs[1].volume == 5184);

  struct prim_rows_species sp[2] = {
    {cdim, udim, 1.0, {0.4, -0.3, 0.2}, 0.9, 1.0, 0.0},
    {cdim, udim, 0.7, {-0.2, 0.5, 0.1}, 0.6, 0.8, 1.3}
  };
  struct gkyl_array *moms[2], *prim[2], *moms_d[2], *prim_d[2];
  for (int s = 0; s < 2; ++s) {
    moms[s] = prim_rows_project(&conf_grid, &cbasis, &local_ext, udim + 2, prim_rows_moms, &sp[s]);
    prim[s] = prim_rows_project(&conf_grid, &cbasis, &local_ext, udim + 1, prim_rows_prim, &sp[s]);
    moms_d[s] = prim_rows_to_dev(moms[s]);
    prim_d[s] = prim_rows_to_dev(prim[s]);
  }
  struct gkyl_array *bcorr =
    prim_rows_project(&conf_grid, &cbasis, &local_ext, udim + 1, prim_rows_bcorr, &sp[0]);
  struct gkyl_array *nu =
    prim_rows_project(&conf_grid, &cbasis, &local_ext, 1, prim_rows_nu, &sp[0]);
  struct gkyl_array *greene =
    prim_rows_project(&conf_grid, &cbasis, &local_ext, 1, prim_rows_nu, &sp[1]);
  struct gkyl_array *bcorr_d = prim_rows_to_dev(bcorr), *nu_d = prim_rows_to_dev(nu);
  struct gkyl_array *greene_d = prim_rows_to_dev(greene);

  gkyl_prim_lbo_calc *pcalc = gkyl_prim_lbo_vlasov_calc_new(&grid, &cbasis, &pbasis, &local, true);
  gkyl_prim_lbo_cross_calc *ccalc =
    gkyl_prim_lbo_vlasov_cross_calc_new(&grid, &cbasis, &pbasis, &local, true);
  TEST_CHECK(pcalc->advance_cu == prim_lbo_calc_advance_generic_cu);
  TEST_CHECK(ccalc->advance_cu == prim_lbo_cross_calc_advance_generic_cu);

  for (int adv_idx = 0; adv_idx < 3; ++adv_idx) {
    const struct gkyl_range *rng = &rngs[adv_idx];
    gkyl_prim_lbo_calc *pcalc_h =
      gkyl_prim_lbo_vlasov_calc_new(&grid, &cbasis, &pbasis, &local, false);
    gkyl_prim_lbo_cross_calc *ccalc_h =
      gkyl_prim_lbo_vlasov_cross_calc_new(&grid, &cbasis, &pbasis, &local, false);
    struct gkyl_array *self_h = mkarr(sys_n, local_ext.volume),
                      *cross_h = mkarr(sys_n, local_ext.volume);
    struct gkyl_array *self_d = mkarr_cu(sys_n, local_ext.volume),
                      *cross_d = mkarr_cu(sys_n, local_ext.volume);
    gkyl_array_clear(self_h, prim_rows_sentinel);
    gkyl_array_clear(cross_h, prim_rows_sentinel);
    gkyl_array_clear(self_d, prim_rows_sentinel);
    gkyl_array_clear(cross_d, prim_rows_sentinel);

    gkyl_prim_lbo_calc_advance(pcalc_h, rng, moms[0], bcorr, nu, self_h);
    gkyl_prim_lbo_cross_calc_advance(
      ccalc_h, rng, greene, 1.0, moms[0], prim[0], 2.5, moms[1], prim[1], bcorr, nu, cross_h
    );
    gkyl_prim_lbo_calc_advance(pcalc, rng, moms_d[0], bcorr_d, nu_d, self_d);
    gkyl_prim_lbo_cross_calc_advance(
      ccalc, rng, greene_d, 1.0, moms_d[0], prim_d[0], 2.5, moms_d[1], prim_d[1], bcorr_d, nu_d,
      cross_d
    );
    checkCuda(cudaGetLastError());
    struct gkyl_array *self_g = prim_rows_to_host(self_d), *cross_g = prim_rows_to_host(cross_d);

    bool ghosts_kept = true;
    double rel_self = prim_rows_rel_l2(rng, &local_ext, self_h, self_g, &ghosts_kept);
    double rel_cross = prim_rows_rel_l2(rng, &local_ext, cross_h, cross_g, &ghosts_kept);
    TEST_CHECK(rel_self < 1e-13);
    TEST_MSG("advance %d (%ld cells): self rel L2 %.3e", adv_idx, rng->volume, rel_self);
    TEST_CHECK(rel_cross < 1e-13);
    TEST_MSG("advance %d (%ld cells): cross rel L2 %.3e", adv_idx, rng->volume, rel_cross);
    TEST_CHECK(ghosts_kept);
    TEST_MSG("advance %d: a cell outside the range lost the sentinel", adv_idx);
    // Buffers: the generic path holds exactly this range's systems (As->num == volume), so the
    // batched LU solve never factors stale systems after a shrink.
    TEST_CHECK(pcalc->As->num == rng->volume && ccalc->As->num == rng->volume);
    TEST_CHECK(pcalc->mem != 0 && ccalc->mem != 0);

    gkyl_prim_lbo_calc_release(pcalc_h);
    gkyl_prim_lbo_cross_calc_release(ccalc_h);
    struct gkyl_array *outs[] = {self_h, cross_h, self_d, cross_d, self_g, cross_g};
    for (int i = 0; i < sizeof(outs) / sizeof(outs[0]); ++i) {
      gkyl_array_release(outs[i]);
    }
  }

  gkyl_prim_lbo_calc_release(pcalc);
  gkyl_prim_lbo_cross_calc_release(ccalc);
  struct gkyl_array *arrs[] = {moms[0],   moms[1],   prim[0],   prim[1], moms_d[0],
                               moms_d[1], prim_d[0], prim_d[1], bcorr,   nu,
                               greene,    bcorr_d,   nu_d,      greene_d};
  for (int i = 0; i < sizeof(arrs) / sizeof(arrs[0]); ++i) {
    gkyl_array_release(arrs[i]);
  }
}

void
test_prim_vlasov_regrow_generic_dev()
{
  prim_regrow_check();
}
#endif

TEST_LIST = {
  {"test_prim_vlasov_1x1v_p2_ho", test_prim_vlasov_1x1v_p2_ho},
  {"test_prim_vlasov_1x2v_p2_ho", test_prim_vlasov_1x2v_p2_ho},
#ifdef GKYL_HAVE_CUDA
  {"test_prim_vlasov_1x1v_p2_dev", test_prim_vlasov_1x1v_p2_dev},
  {"test_prim_vlasov_1x2v_p2_dev", test_prim_vlasov_1x2v_p2_dev},
  {"test_prim_vlasov_regrow_generic_dev", test_prim_vlasov_regrow_generic_dev},
#endif
  {NULL, NULL}
};
