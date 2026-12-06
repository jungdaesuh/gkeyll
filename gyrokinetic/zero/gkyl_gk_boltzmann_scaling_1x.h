#pragma once

#include <gkyl_array.h>
#include <gkyl_range.h>

#ifdef GKYL_HAVE_CUDA

// Single-launch GPU broadcast of component comp_in (of length ncomp_out) from
// the lower parallel ghost plane of arr_in into all interior cells of arr_out.
// Replaces the host O(Nz) gkyl_array_copy_range_to_range loop for 1x/2x/3x.
void gkyl_gk_copy_lower_z_ghost_to_all_z_cu(
  struct gkyl_array *arr_out, const struct gkyl_array *arr_in, int comp_in,
  const struct gkyl_range *local_r, const struct gkyl_range *lower_ghost_r
);

// Single-launch fused 1x2v ser_p1 Boltzmann kinetic species density scaling:
// Computes (J*M0, J*M1, J*M2) -> (n, upar, T/m) into lte_moms_out,
// computes n_boltz = n_s * exp(-q/m * (phi - phi_s) / (T/m)),
// computes m0ratio = inv(n) * n_boltz into m0_ratio_out,
// and scales fin *= m0ratio in-place (1 CTA per z-cell, STACK:0, LOCAL:0).
void gkyl_gk_boltzmann_scaling_kinetic_1x2v_p1_cu(
  double mass, double q_over_m, double dvpar, double dmu, const struct gkyl_range *conf_r,
  const struct gkyl_range *phase_r, const struct gkyl_range *vel_r,
  const struct gkyl_range *lower_ghost_r, const struct gkyl_array *vmap,
  const struct gkyl_array *bmag, const struct gkyl_array *jacobgeo,
  const struct gkyl_array *phi_smooth, const struct gkyl_array *sheath_vals,
  struct gkyl_array *lte_moms_out, struct gkyl_array *m0_ratio_out,
  struct gkyl_array *boltz_dens_out, struct gkyl_array *fin
);

#endif
