#pragma once

// Private fast-path declarations for the nodal_ops GPU implementations. Not for direct use.

#include <gkyl_nodal_ops.h>
#include <gkyl_util.h>

#ifdef GKYL_HAVE_CUDA
EXTERN_C_BEG

/**
 * Positive activation probes for the self-contained non-RDC nodal fast paths
 * (dg_core_ops_fast_cu.cu): serendipity 1x/2x/3x p=1,2 and gkhyb/hyb p=1 (the combinations whose
 * (ndim, num_basis) pair identifies the configuration/velocity split unambiguously).
 * Note: n2m excludes 3x2v hyb p=1 (72 modes, 208 B spill on sm_120) to maintain 0 B spill across
 * both sm_80 and sm_120; m2n and m2n_deflated support 3x2v hyb p=1 with 0 B stack / 0 B spill.
 */
bool gkyl_nodal_ops_n2m_has_fast_cu(
  enum gkyl_basis_type b_type, int ndim, int poly_order, int num_basis
);

bool gkyl_nodal_ops_m2n_has_fast_cu(
  enum gkyl_basis_type b_type, int ndim, int poly_order, int num_basis
);

bool gkyl_nodal_ops_m2n_deflated_has_fast_cu(
  enum gkyl_basis_type b_type, int ndim, int poly_order, int num_basis
);

/**
 * Fast-path entries. Each returns false for an unsupported basis so the caller can run the stock
 * kernel; an empty range returns true as a clean no-op.
 */
bool gkyl_nodal_ops_n2m_fast_cu(
  enum gkyl_basis_type b_type, int ndim, int poly_order, int num_basis, int num_comp,
  const struct gkyl_array *nodes, const struct gkyl_range *nrange,
  const struct gkyl_range *update_range, const struct gkyl_array *nodal_fld,
  struct gkyl_array *modal_fld
);

bool gkyl_nodal_ops_m2n_fast_cu(
  enum gkyl_basis_type b_type, int ndim, int poly_order, int num_basis, int num_comp,
  const struct gkyl_rect_grid *grid, const struct gkyl_range *nrange,
  const struct gkyl_range *update_range, const struct gkyl_array *nodes,
  struct gkyl_array *nodal_fld, const struct gkyl_array *modal_fld
);

bool gkyl_nodal_ops_m2n_deflated_fast_cu(
  enum gkyl_basis_type b_type, int ndim, int poly_order, int num_basis, int num_comp,
  const struct gkyl_rect_grid *deflated_grid, const struct gkyl_range *nrange,
  const struct gkyl_range *deflated_nrange, const struct gkyl_range *deflated_update_range,
  const struct gkyl_array *nodes, struct gkyl_array *nodal_fld,
  const struct gkyl_array *deflated_modal_fld, int extra_idx
);

EXTERN_C_END
#endif
