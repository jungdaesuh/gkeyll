// Tests of the GPU LBO gyrokinetic boundary corrections specialized for 3x2v p1
// (mom_calc_bcorr_gyrokinetic_cu.cu), through gkyl_mom_calc_bcorr_lbo_gyrokinetic_new, with uniform
// and mapped velocity grids, a signed random f and 40 vpar cells (so that a lane adds more than
// one face cell of a mu face):
// - the GPU corrections match the host corrections (the stock updater, use_gpu false) on the same
//   inputs within the roundoff bound of both summations, |gpu - host| <= 2 gamma(n) A, where A is
//   the sum of the absolute values of the elementary terms (each f mode's term of each face cell,
//   from the generated kernel evaluated on unit modes) and n = N + BCORR3X2V_DEPTH bounds the
//   roundings on any term's path (N face cells per configuration cell, at most 16 roundings within
//   a cell's term); the comparison is checked to flag a defect of 64 times its tolerance;
// - two GPU evaluations of the 3x2v path agree bit for bit (no atomics in the sum);
// - cells outside the configuration range keep their values;
// - one mu cell (both mu faces are the same cells) and the 2x2v generic path (atomics, so not
//   bitwise reproducible) pass the same accuracy check;
// - the 3x2v GPU updater has the specialized edge launch installed and the 2x2v one keeps the
//   generic launch (that of an updater made by gkyl_mom_calc_bcorr_new from the same moment type).

#include <acutest.h>

#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_mom_bcorr_lbo_gyrokinetic.h>
#include <gkyl_mom_bcorr_lbo_gyrokinetic_kernels.h>
#include <gkyl_mom_calc_bcorr.h>
#include <gkyl_mom_calc_bcorr_priv.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_velocity_map.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#ifdef GKYL_HAVE_CUDA

// Upper bound on the roundings of one face cell's term before the sum over face
// cells.
enum { BCORR3X2V_DEPTH = 16 };

typedef void (*bcorr3x2v_ker_t)(
  const int *idx, enum gkyl_vel_edge edge, const double *vBoundary, const double *dxv,
  const double *vmap_prime, double _m, const double *fIn, double *GKYL_RESTRICT out
);

// Deterministic pseudorandom numbers (xorshift64*).
static uint64_t bcorr3x2v_rng = 0x9e3779b97f4a7c15ull;

static double
bcorr3x2v_rand(double lo, double hi)
{
  bcorr3x2v_rng ^= bcorr3x2v_rng >> 12;
  bcorr3x2v_rng ^= bcorr3x2v_rng << 25;
  bcorr3x2v_rng ^= bcorr3x2v_rng >> 27;
  uint64_t r = bcorr3x2v_rng * 0x2545f4914f6cdd1dull;
  return lo + (hi - lo) * (double)(r >> 11) * 0x1.0p-53;
}

// Nonuniform velocity grid: quadratic in vpar and mu.
static void
bcorr3x2v_vel_map(double t, const double *vc, double *GKYL_RESTRICT vp, void *ctx)
{
  vp[0] = (vc[0] < 0.0 ? -2.0 : 2.0) * vc[0] * vc[0];
  vp[1] = 1.5 * vc[1] * vc[1];
}

struct bcorr3x2v_setup {
  int cdim, pdim;
  struct gkyl_rect_grid phase_grid, vel_grid;
  struct gkyl_range conf_local, conf_local_ext, phase_local, phase_local_ext, vel_local,
    vel_local_ext;
  struct gkyl_basis conf_basis, phase_basis;
  struct gkyl_velocity_map *vel_map_ho, *vel_map;
  struct gkyl_array *f_ho, *f;
  double mass;
  bcorr3x2v_ker_t ker;
};

// cdim configuration dimensions (2 or 3) and 2 velocity dimensions with the
// given cells.
static void
bcorr3x2v_setup_init(struct bcorr3x2v_setup *s, int cdim, const int *cells, bool mapped_vel)
{
  const int vdim = 2, pdim = cdim + vdim;
  s->cdim = cdim;
  s->pdim = pdim;
  double lower[GKYL_MAX_DIM], upper[GKYL_MAX_DIM];
  int ghost[GKYL_MAX_DIM];
  for (int d = 0; d < cdim; ++d) {
    lower[d] = -0.5 - 0.25 * d;
    upper[d] = 1.0 + 0.5 * d;
    ghost[d] = 1;
  }
  // Mapped grids have computational coordinates [-1, 1] x [0, 1]; uniform ones
  // are asymmetric.
  lower[cdim] = mapped_vel ? -1.0 : -2.0;
  upper[cdim] = mapped_vel ? 1.0 : 1.5;
  lower[cdim + 1] = mapped_vel ? 0.0 : 0.1;
  upper[cdim + 1] = mapped_vel ? 1.0 : 1.3;
  ghost[cdim] = ghost[cdim + 1] = 0;

  struct gkyl_rect_grid conf_grid;
  gkyl_rect_grid_init(&conf_grid, cdim, lower, upper, cells);
  gkyl_create_grid_ranges(&conf_grid, ghost, &s->conf_local_ext, &s->conf_local);
  gkyl_rect_grid_init(&s->phase_grid, pdim, lower, upper, cells);
  gkyl_create_grid_ranges(&s->phase_grid, ghost, &s->phase_local_ext, &s->phase_local);
  int vel_ghost[] = {0, 0};
  gkyl_rect_grid_init(&s->vel_grid, vdim, &lower[cdim], &upper[cdim], &cells[cdim]);
  gkyl_create_grid_ranges(&s->vel_grid, vel_ghost, &s->vel_local_ext, &s->vel_local);

  gkyl_cart_modal_serendip(&s->conf_basis, cdim, 1);
  gkyl_cart_modal_gkhybrid(&s->phase_basis, cdim, vdim);
  s->ker = cdim == 3 ? mom_bcorr_lbo_gyrokinetic_3x2v_ser_p1 :
                       mom_bcorr_lbo_gyrokinetic_2x2v_ser_p1;

  struct gkyl_mapc2p_inp vel_c2p = {};
  if (mapped_vel) {
    vel_c2p.mapping = bcorr3x2v_vel_map;
  }
  s->vel_map_ho = gkyl_velocity_map_new(
    vel_c2p, s->phase_grid, s->vel_grid, s->phase_local, s->phase_local_ext, s->vel_local,
    s->vel_local_ext, false
  );
  s->vel_map = gkyl_velocity_map_new(
    vel_c2p, s->phase_grid, s->vel_grid, s->phase_local, s->phase_local_ext, s->vel_local,
    s->vel_local_ext, true
  );

  s->f_ho = gkyl_array_new(GKYL_DOUBLE, s->phase_basis.num_basis, s->phase_local_ext.volume);
  s->f = gkyl_array_cu_dev_new(GKYL_DOUBLE, s->phase_basis.num_basis, s->phase_local_ext.volume);
  double *d = s->f_ho->data;
  for (size_t i = 0; i < s->f_ho->size * s->f_ho->ncomp; ++i) {
    d[i] = bcorr3x2v_rand(-1.0, 1.0);
  }
  gkyl_array_copy(s->f, s->f_ho);
  s->mass = 0.7;
}

static void
bcorr3x2v_setup_release(struct bcorr3x2v_setup *s)
{
  gkyl_array_release(s->f_ho);
  gkyl_array_release(s->f);
  gkyl_velocity_map_release(s->vel_map);
  gkyl_velocity_map_release(s->vel_map_ho);
}

// Adds to scale the absolute value of every elementary term of the face cell
// idx at edge: the generated kernel of each f mode alone (a unit coefficient)
// times |f| of that mode.
static void
bcorr3x2v_add_terms(
  const struct bcorr3x2v_setup *s, const int *idx, enum gkyl_vel_edge edge, double *scale
)
{
  const int nb = s->phase_basis.num_basis, nc = 2 * s->conf_basis.num_basis;
  const double *f = gkyl_array_cfetch(s->f_ho, gkyl_range_idx(&s->phase_local_ext, idx));
  const double *vmap_prime = gkyl_array_cfetch(
    s->vel_map_ho->vmap_prime, gkyl_range_idx(&s->vel_map_ho->local_vel, idx + s->cdim)
  );
  double unit[48] = {0.0}, terms[16];
  for (int j = 0; j < nb; ++j) {
    unit[j] = 1.0;
    for (int k = 0; k < nc; ++k) {
      terms[k] = 0.0;
    }
    s->ker(idx, edge, s->vel_map_ho->vbounds, s->phase_grid.dx, vmap_prime, s->mass, unit, terms);
    for (int k = 0; k < nc; ++k) {
      scale[k] += fabs(terms[k] * f[j]);
    }
    unit[j] = 0.0;
  }
}

// The scale A of every configuration cell of conf_local: the elementary terms
// of its face cells on the four velocity faces of phase_local (a cell on two
// faces adds the terms of each).
static void
bcorr3x2v_scale(const struct bcorr3x2v_setup *s, struct gkyl_array *scale)
{
  gkyl_array_clear(scale, 0.0);
  const int cdim = s->cdim;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s->phase_local);
  while (gkyl_range_iter_next(&iter)) {
    double *a = gkyl_array_fetch(scale, gkyl_range_idx(&s->conf_local_ext, iter.idx));
    for (int d = 0; d < 2; ++d) {
      int i = iter.idx[cdim + d];
      if (i == s->phase_local.upper[cdim + d]) {
        bcorr3x2v_add_terms(s, iter.idx, (enum gkyl_vel_edge)(d + GKYL_MAX_CDIM), a);
      }
      if (i == s->phase_local.lower[cdim + d]) {
        bcorr3x2v_add_terms(s, iter.idx, (enum gkyl_vel_edge)d, a);
      }
    }
  }
}

static struct gkyl_array *
bcorr3x2v_to_host(const struct gkyl_array *dev)
{
  struct gkyl_array *ho = gkyl_array_new(GKYL_DOUBLE, dev->ncomp, dev->size);
  gkyl_array_copy(ho, dev);
  return ho;
}

// True if x is finite, read from the exponent field of its bit pattern (all ones
// for infinities and NaNs). The default build compiles this file with fast math
// (-ffinite-math-only), under which the compiler may fold isfinite() to true and
// x == x for a NaN x to true, so neither can detect them.
static bool
bcorr3x2v_is_finite(double x)
{
  uint64_t bits;
  memcpy(&bits, &x, sizeof(bits));
  return ((bits >> 52) & 0x7ff) != 0x7ff;
}

// Largest |dev - ho| / (2 gamma(n) A) over the cells of conf_local, with n = N
// + BCORR3X2V_DEPTH (N face cells per configuration cell) and an underflow
// allowance; a nonfinite value or ratio makes it DBL_MAX (finite, so that fast
// math cannot fold the checks against it, and above every tolerance). With
// defect_scale != 0 the first host value is first perturbed by defect_scale
// times its tolerance.
static double
bcorr3x2v_max_ratio(
  const struct bcorr3x2v_setup *s, const struct gkyl_array *dev_ho, struct gkyl_array *ho,
  const struct gkyl_array *scale, double defect_scale
)
{
  const int cdim = s->cdim;
  long nface = 2 * (s->phase_local.upper[cdim] - s->phase_local.lower[cdim] + 1) +
               2 * (s->phase_local.upper[cdim + 1] - s->phase_local.lower[cdim + 1] + 1);
  const double u = 0x1.0p-53, n = (double)(nface + BCORR3X2V_DEPTH);
  const double gamma = n * u / (1.0 - n * u);
  bool first = true;
  double max_ratio = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s->conf_local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&s->conf_local_ext, iter.idx);
    const double *d = gkyl_array_cfetch(dev_ho, loc), *a = gkyl_array_cfetch(scale, loc);
    double *h = gkyl_array_fetch(ho, loc);
    for (size_t k = 0; k < ho->ncomp; ++k) {
      double tol = 2.0 * gamma * a[k] + 2.0 * n * 0x1.0p-1074;
      if (first && defect_scale != 0.0) {
        h[k] += defect_scale * tol;
        first = false;
      }
      double ratio = fabs(d[k] - h[k]) / tol;
      if (!bcorr3x2v_is_finite(d[k]) || !bcorr3x2v_is_finite(h[k]) || !bcorr3x2v_is_finite(ratio)) {
        ratio = DBL_MAX;
      }
      max_ratio = fmax(max_ratio, ratio);
    }
  }
  return max_ratio;
}

// Number of values of a (on the cells of conf_local_ext outside conf_local)
// that are not 7.0.
static int
bcorr3x2v_outside_changed(const struct bcorr3x2v_setup *s, const struct gkyl_array *a)
{
  int nwrong = 0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s->conf_local_ext);
  while (gkyl_range_iter_next(&iter)) {
    if (!gkyl_range_contains_idx(&s->conf_local, iter.idx)) {
      const double *d = gkyl_array_cfetch(a, gkyl_range_idx(&s->conf_local_ext, iter.idx));
      for (size_t k = 0; k < a->ncomp; ++k) {
        nwrong += d[k] != 7.0;
      }
    }
  }
  return nwrong;
}

static void
bcorr3x2v_check(int cdim, const int *cells, bool mapped_vel)
{
  struct bcorr3x2v_setup s;
  bcorr3x2v_setup_init(&s, cdim, cells, mapped_vel);
  struct gkyl_mom_calc_bcorr *calc_ho = gkyl_mom_calc_bcorr_lbo_gyrokinetic_new(
    &s.phase_grid, &s.conf_basis, &s.phase_basis, s.mass, s.vel_map_ho, false
  );
  struct gkyl_mom_calc_bcorr *calc = gkyl_mom_calc_bcorr_lbo_gyrokinetic_new(
    &s.phase_grid, &s.conf_basis, &s.phase_basis, s.mass, s.vel_map, true
  );

  // The edge launch the GK constructor installed, against the generic one.
  struct gkyl_mom_type *bcorr_type =
    gkyl_mom_bcorr_lbo_gyrokinetic_new(&s.conf_basis, &s.phase_basis, s.mass, s.vel_map, true);
  struct gkyl_mom_calc_bcorr *calc_generic =
    gkyl_mom_calc_bcorr_new(&s.phase_grid, bcorr_type, true);
  bool specialized = calc->edge_advance_cu != calc_generic->edge_advance_cu;
  TEST_CHECK(specialized == (cdim == 3));
  TEST_MSG("cdim %d: specialized edge launch installed %d", cdim, specialized);
  gkyl_mom_calc_bcorr_release(calc_generic);
  gkyl_mom_type_release(bcorr_type);

  const int ncomp = 2 * s.conf_basis.num_basis;
  long csize = s.conf_local_ext.volume;
  struct gkyl_array *out_ho = gkyl_array_new(GKYL_DOUBLE, ncomp, csize);
  struct gkyl_array *scale = gkyl_array_new(GKYL_DOUBLE, ncomp, csize);
  struct gkyl_array *out = gkyl_array_cu_dev_new(GKYL_DOUBLE, ncomp, csize);
  struct gkyl_array *out2 = gkyl_array_cu_dev_new(GKYL_DOUBLE, ncomp, csize);
  gkyl_array_clear(out_ho, 7.0);
  gkyl_array_clear(out, 7.0);
  gkyl_array_clear(out2, 7.0);

  gkyl_mom_calc_bcorr_advance(calc_ho, &s.phase_local, &s.conf_local, s.f_ho, out_ho);
  gkyl_mom_calc_bcorr_advance(calc, &s.phase_local, &s.conf_local, s.f, out);
  gkyl_mom_calc_bcorr_advance(calc, &s.phase_local, &s.conf_local, s.f, out2);
  bcorr3x2v_scale(&s, scale);

  struct gkyl_array *dev = bcorr3x2v_to_host(out), *dev2 = bcorr3x2v_to_host(out2);
  double r = bcorr3x2v_max_ratio(&s, dev, out_ho, scale, 0.0);
  TEST_CHECK(r <= 1.0);
  TEST_MSG(
    "cdim %d cells %d %d (mapped %d): max |gpu - host| / tol = %g", cdim, cells[cdim],
    cells[cdim + 1], mapped_vel, r
  );
  if (cdim == 3) {
    TEST_CHECK(memcmp(dev->data, dev2->data, dev->size * dev->esznc) == 0);
  }
  TEST_CHECK(bcorr3x2v_outside_changed(&s, dev) == 0);
  // The comparison flags a defect of 64 times its tolerance.
  TEST_CHECK(bcorr3x2v_max_ratio(&s, dev, out_ho, scale, 64.0) > 1.0);

  gkyl_array_release(dev);
  gkyl_array_release(dev2);
  gkyl_array_release(out_ho);
  gkyl_array_release(scale);
  gkyl_array_release(out);
  gkyl_array_release(out2);
  gkyl_mom_calc_bcorr_release(calc);
  gkyl_mom_calc_bcorr_release(calc_ho);
  bcorr3x2v_setup_release(&s);
}

static void
test_3x2v_uniform(void)
{
  int cells[] = {3, 4, 5, 40, 6};
  bcorr3x2v_check(3, cells, false);
}

static void
test_3x2v_mapped(void)
{
  int cells[] = {3, 4, 5, 40, 6};
  bcorr3x2v_check(3, cells, true);
}

// One mu cell: the lower and upper mu faces are the same cells, each added
// twice.
static void
test_3x2v_single_mu(void)
{
  int cells[] = {2, 3, 2, 7, 1};
  bcorr3x2v_check(3, cells, false);
}

// 2x2v keeps the generic GPU path.
static void
test_2x2v_generic(void)
{
  int cells[] = {3, 4, 40, 6};
  bcorr3x2v_check(2, cells, false);
}

TEST_LIST = {
  {"test_3x2v_uniform", test_3x2v_uniform},
  {"test_3x2v_mapped", test_3x2v_mapped},
  {"test_3x2v_single_mu", test_3x2v_single_mu},
  {"test_2x2v_generic", test_2x2v_generic},
  {NULL, NULL}
};

#else

TEST_LIST = {{NULL, NULL}};

#endif
