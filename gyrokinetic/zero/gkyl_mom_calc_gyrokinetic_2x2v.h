#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_gk_geometry.h>
#include <gkyl_mom_type.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_velocity_map.h>

#include <stdbool.h>

typedef struct gkyl_mom_calc_gyrokinetic_2x2v gkyl_mom_calc_gyrokinetic_2x2v;

struct gkyl_mom_calc_gyrokinetic_2x2v *gkyl_mom_calc_gyrokinetic_2x2v_cu_dev_new(
  const struct gkyl_rect_grid *grid, const struct gkyl_basis *conf_basis,
  const struct gkyl_basis *phase_basis, double mass, double charge,
  const struct gkyl_velocity_map *vel_map, const struct gk_geometry *gk_geom,
  enum gkyl_distribution_moments mom_type, bool is_integrated
);

void gkyl_mom_calc_gyrokinetic_2x2v_advance_cu(
  const struct gkyl_mom_calc_gyrokinetic_2x2v *calc, const struct gkyl_range *phase_range,
  const struct gkyl_range *conf_range, const struct gkyl_array *GKYL_RESTRICT phi,
  const struct gkyl_array *GKYL_RESTRICT fin, struct gkyl_array *GKYL_RESTRICT mout
);

void gkyl_mom_calc_gyrokinetic_2x2v_release(struct gkyl_mom_calc_gyrokinetic_2x2v *calc);
