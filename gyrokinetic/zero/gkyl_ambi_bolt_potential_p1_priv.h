#pragma once

#include <gkyl_array.h>
#include <gkyl_range.h>
#include <gkyl_util.h>

#ifdef GKYL_HAVE_CUDA

// Direct STACK:0 serendipity p1 kernels for 1x, 2x, 3x ambi_bolt_potential.
void gkyl_ambi_bolt_potential_sheath_calc_p1_cu(
  int cdim, double dz, double charge_e, double mass_e, double temp_e, enum gkyl_edge_loc edge,
  const struct gkyl_range *skin_r, const struct gkyl_range *ghost_r, const struct gkyl_array *cmag,
  const struct gkyl_array *jacobtot_inv, const struct gkyl_array *gammai,
  const struct gkyl_array *m0i, const struct gkyl_array *Jm0i, struct gkyl_array *sheath_vals
);

void gkyl_ambi_bolt_potential_phi_calc_p1_cu(
  int cdim, double charge_e, double temp_e, const struct gkyl_range *local_r,
  const struct gkyl_range *extlocal_r, const struct gkyl_array *m0i,
  const struct gkyl_array *sheath_vals, struct gkyl_array *phi
);

// Single-launch single-rank 1x_ser_p1 Boltzmann potential solve: computes lower
// and upper sheath values, averages into sheath_vals_lo[lower_ghost], and
// computes phi over local_r in one kernel launch (STACK:0, LOCAL:0).
void gkyl_ambi_bolt_potential_rhs_1x_p1_cu(
  double dz, double charge_e, double mass_e, double temp_e, const struct gkyl_range *local_r,
  const struct gkyl_range *lower_skin_r, const struct gkyl_range *lower_ghost_r,
  const struct gkyl_range *upper_skin_r, const struct gkyl_range *upper_ghost_r,
  const struct gkyl_array *cmag, const struct gkyl_array *jacobtot_inv,
  const struct gkyl_array *Jm0i_with_gamma, const struct gkyl_array *m0i,
  struct gkyl_array *sheath_vals_lo, struct gkyl_array *sheath_vals_hi, struct gkyl_array *phi
);

#endif
