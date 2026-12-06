#pragma once

#include <math.h>
#include <stdbool.h>

#include <gkyl_array.h>
#include <gkyl_range.h>

#pragma GCC push_options
#pragma GCC optimize("no-fast-math")

struct gkyl_unit_array_diff {
  double rel_l2, max_abs, ref_max;
  int worst_mode;
  long nonfinite, changed_outside;
};

struct gkyl_unit_scaled_norm {
  double scale, sumsq;
};

// Add (scale * value)^2 without forming the product; scale is finite and value is bounded.
static inline void
gkyl_unit_scaled_norm_add(struct gkyl_unit_scaled_norm *norm, double scale, double value)
{
  if (scale == 0.0) {
    return;
  }
  if (norm->scale < scale) {
    const double ratio = norm->scale / scale;
    norm->sumsq = norm->sumsq * ratio * ratio + value * value;
    norm->scale = scale;
  } else {
    const double term = (scale / norm->scale) * value;
    norm->sumsq += term * term;
  }
}

static inline double
gkyl_unit_scaled_norm_ratio(
  const struct gkyl_unit_scaled_norm *num, const struct gkyl_unit_scaled_norm *den
)
{
  if (den->scale == 0.0) {
    return num->scale == 0.0 ? 0.0 : INFINITY;
  }
  if (num->scale == 0.0) {
    return 0.0;
  }
  int num_exp, den_exp;
  const double num_frac = frexp(num->scale, &num_exp);
  const double den_frac = frexp(den->scale, &den_exp);
  return scalbn((num_frac / den_frac) * sqrt(num->sumsq / den->sumsq), num_exp - den_exp);
}

// Compare host double arrays over upd, with exact equality outside it and nonfinite rejection.
// Norms scale independently; zero reference accepts only zero residual, with no absolute floor.
// max_abs may be infinite for finite opposite-sign inputs whose subtraction exceeds DBL_MAX.
static inline struct gkyl_unit_array_diff
gkyl_unit_array_compare(
  const struct gkyl_array *ref, const struct gkyl_array *got, const struct gkyl_range *ext,
  const struct gkyl_range *upd
)
{
  struct gkyl_unit_array_diff res = {0};
  struct gkyl_unit_scaled_norm residual = {0}, reference = {0};
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, ext);
  while (gkyl_range_iter_next(&iter)) {
    const long lin = gkyl_range_idx(ext, iter.idx);
    const double *ref_cell = gkyl_array_cfetch(ref, lin);
    const double *got_cell = gkyl_array_cfetch(got, lin);
    const bool inside = gkyl_range_contains_idx(upd, iter.idx);
    for (size_t k = 0; k < ref->ncomp; ++k) {
      const double ref_value = ref_cell[k], got_value = got_cell[k];
      if (!isfinite(ref_value) || !isfinite(got_value)) {
        res.nonfinite += 1;
      } else if (!inside) {
        res.changed_outside += got_value != ref_value;
      } else {
        const double ref_abs = fabs(ref_value), got_abs = fabs(got_value);
        double diff_scale, diff_value;
        if (signbit(ref_value) != signbit(got_value)) {
          diff_scale = fmax(ref_abs, got_abs);
          diff_value = diff_scale == 0.0 ? 0.0 :
                                           fabs(got_value / diff_scale - ref_value / diff_scale);
        } else {
          diff_scale = fabs(got_value - ref_value);
          diff_value = 1.0;
        }
        const double diff_abs = diff_scale * diff_value;
        if (diff_abs > res.max_abs) {
          res.max_abs = diff_abs;
          res.worst_mode = (int)k;
        }
        res.ref_max = fmax(res.ref_max, ref_abs);
        gkyl_unit_scaled_norm_add(&reference, ref_abs, 1.0);
        gkyl_unit_scaled_norm_add(&residual, diff_scale, diff_value);
      }
    }
  }
  if (res.nonfinite) {
    res.rel_l2 = res.max_abs = INFINITY;
  } else {
    res.rel_l2 = gkyl_unit_scaled_norm_ratio(&residual, &reference);
  }
  return res;
}

// Strict relative-only acceptance; callers may add stronger maximum-error assertions.
static inline bool
gkyl_unit_array_diff_ok(const struct gkyl_unit_array_diff *diff, double relative_tol)
{
  return diff->rel_l2 < relative_tol && diff->nonfinite == 0 && diff->changed_outside == 0;
}

#pragma GCC pop_options
