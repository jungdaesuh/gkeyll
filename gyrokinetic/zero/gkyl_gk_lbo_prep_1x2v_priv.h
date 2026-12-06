#pragma once

#include <stdbool.h>
#include <gkyl_array.h>
#include <gkyl_range.h>

#ifdef GKYL_HAVE_CUDA

// Single-launch 1x2v ser_p1 LBO self-moments preparation (1 CTA per z-cell,
// STACK:0, LOCAL:0): computes M0M1M2 + all 4 bcorr edges in one pass over fin,
// optionally updates lte_moms + self_nu + nu_sum (normNu), multiplies by
// self_nu, solves 4x4 pivoted LU for prim_moms, and optionally computes
// nu_prim_moms.
void gkyl_gk_lbo_self_moms_1x2v_p1_cu(
  double mass, double dvpar, double dmu, const double vbounds[4], bool norm_nu_self,
  double vtsq_min, double norm_nu_fac_self, bool compute_nu_prim, const struct gkyl_range *conf_r,
  const struct gkyl_range *phase_r, const struct gkyl_range *vel_r, const struct gkyl_array *vmap,
  const struct gkyl_array *vmap_prime, const struct gkyl_array *bmag_corn,
  const struct gkyl_array *jacobgeo, const struct gkyl_array *fin, struct gkyl_array *moms_out,
  struct gkyl_array *m2self_out, struct gkyl_array *bcorr_out, struct gkyl_array *lte_moms_out,
  struct gkyl_array *self_nu, struct gkyl_array *nu_sum, struct gkyl_array *nu_moms_out,
  struct gkyl_array *nu_bcorr_out, struct gkyl_array *prim_moms_out,
  struct gkyl_array *nu_prim_moms_out
);

// Single-launch 1x ser_p1 LBO cross-collision frequency & cross_nu_moms update.
void gkyl_gk_lbo_cross_nu_moms_1x_p1_cu(
  bool norm_nu_cross, double vtsq_min_self, double vtsq_min_other, double norm_nu_fac_cross,
  const struct gkyl_range *conf_r, const struct gkyl_array *lte_moms_self,
  const struct gkyl_array *lte_moms_other, const struct gkyl_array *lbo_moms_self,
  struct gkyl_array *cross_nu, struct gkyl_array *nu_sum, struct gkyl_array *cross_nu_moms
);

// Single-launch 1x2v ser_p1 LBO cross-primitive moments update: computes
// alpha_E, nu_bcorr, 4x4 pivoted LU cross_prim_moms, scales by cross_nu, and
// accumulates into nu_prim_moms.
void gkyl_gk_lbo_cross_moms_1x2v_p1_cu(
  bool norm_nu_cross, double alpha_E_fac, double mass_self, double mass_other,
  const struct gkyl_range *conf_r, const struct gkyl_array *jacobgeo,
  const struct gkyl_array *lbo_moms_self, const struct gkyl_array *cross_nu_moms_self,
  const struct gkyl_array *prim_moms_self, const struct gkyl_array *other_cross_nu_moms,
  const struct gkyl_array *other_prim_moms, const struct gkyl_array *bcorr_self,
  const struct gkyl_array *cross_nu, struct gkyl_array *alpha_E_out,
  struct gkyl_array *nu_bcorr_out, struct gkyl_array *nu_prim_moms_io
);

#endif
