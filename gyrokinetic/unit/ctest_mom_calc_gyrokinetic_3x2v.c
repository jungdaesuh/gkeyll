// Tests of the GPU moment calculator specialized for 3x2v p1 gyrokinetics
// (mom_calc_gyrokinetic_3x2v_cu.cu), for every moment type it covers, field and integrated, on a
// sheared geometry with uniform and mapped velocity grids and a signed random f:
// - every moment matches the host moment (gkyl_mom_gyrokinetic, use_gpu false) on the
//   same inputs within the roundoff bound of both summations, |gpu - host| <= 2 gamma(n) A, where A
//   is the sum of the absolute values of the elementary terms (the generated kernel evaluated on
//   the absolute values of its inputs: the generated moment kernels have no subtraction), and
//   n = V + MOM3X2V_DEPTH bounds the number of roundings on any term's path (V velocity cells per
//   configuration cell; the longest generated statement has fewer than 200 operations); the
//   comparison is checked to flag a defect of 64 times its tolerance;
// - the same through the GPU moment updater, which selects this calculator;
// - the output contract of gkyl_mom_calc_advance_cu: zeros on the cells of conf_range that the
//   phase range does not cover and in the components beyond the moment's in a wider output, cells
//   outside conf_range unchanged, and conf_range cleared for an empty phase range;
// - two evaluations agree bit for bit (no atomics in the sum);
// - the same moments on a velocity grid of more than 128 cells (the kernel's threads per block)
//   that is not a multiple of 32, so that all four warps carry cells, some threads add a second
//   velocity cell, and the last warp is partly filled (MOM3X2V_WIDE_NVPAR x MOM3X2V_WIDE_NMU);
// - the constructor returns NULL for another dimensionality.

#include <acutest.h>

#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_gk_geometry.h>
#include <gkyl_gk_geometry_mapc2p.h>
#include <gkyl_mom_gyrokinetic.h>
#include <gkyl_mom_calc_gyrokinetic_3x2v.h>
#include <gkyl_mom_gyrokinetic_kernels.h>
#include <gkyl_position_map.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_velocity_map.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#ifdef GKYL_HAVE_CUDA

// Upper bound on the roundings of one velocity cell's contribution on any term's path.
enum { MOM3X2V_DEPTH = 256 };

// Velocity cells (vpar x mu) of the default grid: 24 per configuration cell, so only warp 0 of a
// CTA carries cells.
enum { MOM3X2V_NVPAR = 6, MOM3X2V_NMU = 4 };

// Velocity cells of the wide grid: 180 per configuration cell, more than the kernel's 128 threads
// per block and not a multiple of 32. Every warp carries cells in the first pass of the
// velocity loop (threads 0-127), threads 0-51 add a second cell (128-179), and warp 1 is partly
// filled in that pass.
enum { MOM3X2V_WIDE_NVPAR = 18, MOM3X2V_WIDE_NMU = 10 };

// Deterministic pseudorandom numbers (xorshift64*).
static uint64_t mom3x2v_rng = 0x9e3779b97f4a7c15ull;

static double
mom3x2v_rand(double lo, double hi)
{
  mom3x2v_rng ^= mom3x2v_rng >> 12;
  mom3x2v_rng ^= mom3x2v_rng << 25;
  mom3x2v_rng ^= mom3x2v_rng >> 27;
  uint64_t r = mom3x2v_rng * 0x2545f4914f6cdd1dull;
  return lo + (hi - lo) * (double)(r >> 11) * 0x1.0p-53;
}

static void
mom3x2v_fill_random(struct gkyl_array *arr, double lo, double hi)
{
  double *d = arr->data;
  for (size_t i = 0; i < arr->size * arr->ncomp; ++i) {
    d[i] = mom3x2v_rand(lo, hi);
  }
}

// A sheared, toroidally curved geometry with a field of magnitude 1 + 0.1 x (ctest_gk_3x2v_kernels).
static void
mom3x2v_mapc2p(double t, const double *xc, double *GKYL_RESTRICT xp, void *ctx)
{
  xp[0] = xc[0] * cos(0.5 * xc[2]);
  xp[1] = xc[0] * sin(0.5 * xc[2]);
  xp[2] = 0.2 * xc[0] - xc[1] + 0.1 * xc[2];
}

static void
mom3x2v_bfield(double t, const double *xc, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xc[0], phi = 0.5 * xc[2];
  double e3[3] = {-0.5 * x * sin(phi), 0.5 * x * cos(phi), 0.1};
  double e3_norm = sqrt(e3[0] * e3[0] + e3[1] * e3[1] + e3[2] * e3[2]);
  for (int i = 0; i < 3; ++i) {
    fout[i] = (1.0 + 0.1 * x) * e3[i] / e3_norm;
  }
}

// Nonuniform velocity grid: quadratic in vpar and mu.
static void
mom3x2v_vel_map(double t, const double *vc, double *GKYL_RESTRICT vp, void *ctx)
{
  vp[0] = (vc[0] < 0.0 ? -2.0 : 2.0) * vc[0] * vc[0];
  vp[1] = 1.5 * vc[1] * vc[1];
}

struct mom3x2v_setup {
  struct gkyl_rect_grid conf_grid, phase_grid, vel_grid;
  struct gkyl_range conf_local, conf_local_ext, phase_local, phase_local_ext, vel_local,
    vel_local_ext;
  struct gkyl_basis conf_basis, phase_basis;
  struct gkyl_position_map *pmap;
  struct gk_geometry *gk_geom_ho, *gk_geom;
  struct gkyl_velocity_map *vel_map_ho, *vel_map;
  struct gkyl_array *f_ho, *f, *phi_ho, *phi;
  double mass, charge;
};

// The setup with nvpar x nmu velocity cells per configuration cell.
static void
mom3x2v_setup_init(struct mom3x2v_setup *s, bool mapped_vel, int nvpar, int nmu)
{
  const int cdim = 3, vdim = 2, pdim = cdim + vdim;
  int cells[] = {3, 4, 5, nvpar, nmu};
  int ghost[] = {1, 1, 1, 0, 0};
  double lower[] = {0.5, -0.5, -1.0, -1.0, 0.0};
  double upper[] = {1.0, 0.5, 1.0, 1.0, 1.0};

  gkyl_rect_grid_init(&s->conf_grid, cdim, lower, upper, cells);
  gkyl_create_grid_ranges(&s->conf_grid, ghost, &s->conf_local_ext, &s->conf_local);
  gkyl_rect_grid_init(&s->phase_grid, pdim, lower, upper, cells);
  gkyl_create_grid_ranges(&s->phase_grid, ghost, &s->phase_local_ext, &s->phase_local);
  int vel_ghost[] = {0, 0};
  gkyl_rect_grid_init(&s->vel_grid, vdim, &lower[cdim], &upper[cdim], &cells[cdim]);
  gkyl_create_grid_ranges(&s->vel_grid, vel_ghost, &s->vel_local_ext, &s->vel_local);

  gkyl_cart_modal_serendip(&s->conf_basis, cdim, 1);
  gkyl_cart_modal_gkhybrid(&s->phase_basis, cdim, vdim);

  s->pmap = gkyl_position_map_null_new();
  struct gkyl_gk_geometry_inp geometry_inp = {
    .geometry_id = GKYL_GEOMETRY_MAPC2P,
    .world = {0.0, 0.0},
    .mapc2p = mom3x2v_mapc2p,
    .c2p_ctx = 0,
    .bfield_func = mom3x2v_bfield,
    .bfield_ctx = 0,
    .position_map = s->pmap,
    .grid = s->conf_grid,
    .local = s->conf_local,
    .local_ext = s->conf_local_ext,
    .global = s->conf_local,
    .global_ext = s->conf_local_ext,
    .basis = s->conf_basis,
    .geo_grid = s->conf_grid,
    .geo_local = s->conf_local,
    .geo_local_ext = s->conf_local_ext,
    .geo_global = s->conf_local,
    .geo_global_ext = s->conf_local_ext,
    .geo_basis = s->conf_basis,
  };
  s->gk_geom_ho = gkyl_gk_geometry_mapc2p_new(&geometry_inp);
  s->gk_geom = gkyl_gk_geometry_new(s->gk_geom_ho, &geometry_inp, true);

  struct gkyl_mapc2p_inp vel_c2p = {};
  if (mapped_vel) {
    vel_c2p.mapping = mom3x2v_vel_map;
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
  mom3x2v_fill_random(s->f_ho, -1.0, 1.0);
  gkyl_array_copy(s->f, s->f_ho);
  s->phi_ho = gkyl_array_new(GKYL_DOUBLE, s->conf_basis.num_basis, s->conf_local_ext.volume);
  s->phi = gkyl_array_cu_dev_new(GKYL_DOUBLE, s->conf_basis.num_basis, s->conf_local_ext.volume);
  mom3x2v_fill_random(s->phi_ho, -1.0, 1.0);
  gkyl_array_copy(s->phi, s->phi_ho);
  s->mass = 0.7;
  s->charge = -1.3;
}

static void
mom3x2v_setup_release(struct mom3x2v_setup *s)
{
  gkyl_array_release(s->f_ho);
  gkyl_array_release(s->f);
  gkyl_array_release(s->phi_ho);
  gkyl_array_release(s->phi);
  gkyl_velocity_map_release(s->vel_map);
  gkyl_velocity_map_release(s->vel_map_ho);
  gkyl_gk_geometry_release(s->gk_geom);
  gkyl_gk_geometry_release(s->gk_geom_ho);
  gkyl_position_map_release(s->pmap);
}

typedef void (*mom3x2v_ker_t)(
  const double *dxv, const double *vmap, double m_, double q_, const double *bmag,
  const double *phi, const double *f, double *GKYL_RESTRICT out
);

// A moment type of the calculator, its components per configuration cell, and the host kernel of
// one velocity cell used for the scale A.
struct mom3x2v_case {
  enum gkyl_distribution_moments mom_type;
  bool is_integrated;
  int ncomp;
  mom3x2v_ker_t ker;
};

static const struct mom3x2v_case mom3x2v_cases[] = {
  {GKYL_F_MOMENT_M0, false, 8, mom_gyrokinetic_M0_3x2v_ser_p1},
  {GKYL_F_MOMENT_M1, false, 8, mom_gyrokinetic_M1_3x2v_ser_p1},
  {GKYL_F_MOMENT_M2, false, 8, mom_gyrokinetic_M2_3x2v_ser_p1},
  {GKYL_F_MOMENT_M2PAR, false, 8, mom_gyrokinetic_M2PAR_3x2v_ser_p1},
  {GKYL_F_MOMENT_M2PERP, false, 8, mom_gyrokinetic_M2PERP_3x2v_ser_p1},
  {GKYL_F_MOMENT_M3PAR, false, 8, mom_gyrokinetic_M3PAR_3x2v_ser_p1},
  {GKYL_F_MOMENT_M3PERP, false, 8, mom_gyrokinetic_M3PERP_3x2v_ser_p1},
  {GKYL_F_MOMENT_M0M1M2, false, 24, mom_gyrokinetic_M0M1M2_3x2v_ser_p1},
  {GKYL_F_MOMENT_M0M1M2PARM2PERP, false, 32, mom_gyrokinetic_M0M1M2PARM2PERP_3x2v_ser_p1},
  {GKYL_F_MOMENT_HAMILTONIAN, false, 24, mom_gyrokinetic_HAMILTONIAN_3x2v_ser_p1},
  {GKYL_F_MOMENT_M0, true, 1, int_mom_gyrokinetic_M0_3x2v_ser_p1},
  {GKYL_F_MOMENT_M1, true, 1, int_mom_gyrokinetic_M1_3x2v_ser_p1},
  {GKYL_F_MOMENT_M2, true, 1, int_mom_gyrokinetic_M2_3x2v_ser_p1},
  {GKYL_F_MOMENT_M2PAR, true, 1, int_mom_gyrokinetic_M2PAR_3x2v_ser_p1},
  {GKYL_F_MOMENT_M2PERP, true, 1, int_mom_gyrokinetic_M2PERP_3x2v_ser_p1},
  {GKYL_F_MOMENT_M3PAR, true, 1, int_mom_gyrokinetic_M3PAR_3x2v_ser_p1},
  {GKYL_F_MOMENT_M3PERP, true, 1, int_mom_gyrokinetic_M3PERP_3x2v_ser_p1},
  {GKYL_F_MOMENT_M0M1M2, true, 3, int_mom_gyrokinetic_M0M1M2_3x2v_ser_p1},
  {GKYL_F_MOMENT_M0M1M2PARM2PERP, true, 4, int_mom_gyrokinetic_M0M1M2PARM2PERP_3x2v_ser_p1},
  {GKYL_F_MOMENT_HAMILTONIAN, true, 3, int_mom_gyrokinetic_HAMILTONIAN_3x2v_ser_p1}
};

static void
mom3x2v_abs(const double *in, double *out, int n)
{
  for (int i = 0; i < n; ++i) {
    out[i] = fabs(in[i]);
  }
}

// The scale A of the moment on the cells of conf_range covered by phase_range: the case's host
// kernel summed over the velocity cells on the absolute values of f, vmap, bmag, phi and the
// charge (dx and the mass are positive), in scale (ncomp components on conf_range's indexing).
static void
mom3x2v_scale(
  const struct mom3x2v_setup *s, const struct mom3x2v_case *c, const struct gkyl_range *phase_range,
  const struct gkyl_range *conf_range, struct gkyl_array *scale
)
{
  gkyl_array_clear(scale, 0.0);
  const struct gkyl_array *bmag = s->gk_geom_ho->geo_corn.bmag, *vmap = s->vel_map_ho->vmap;
  double fa[48], vmapa[4], bmaga[8], phia[8];
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, phase_range);
  while (gkyl_range_iter_next(&iter)) {
    const int *idx = iter.idx;
    long cloc = gkyl_range_idx(&s->conf_local_ext, idx);
    mom3x2v_abs(gkyl_array_cfetch(s->f_ho, gkyl_range_idx(phase_range, idx)), fa, 48);
    mom3x2v_abs(
      gkyl_array_cfetch(vmap, gkyl_range_idx(&s->vel_map_ho->local_vel, idx + 3)), vmapa, 4
    );
    mom3x2v_abs(gkyl_array_cfetch(bmag, cloc), bmaga, 8);
    mom3x2v_abs(gkyl_array_cfetch(s->phi_ho, cloc), phia, 8);
    double *out = gkyl_array_fetch(scale, gkyl_range_idx(conf_range, idx));
    c->ker(s->phase_grid.dx, vmapa, s->mass, fabs(s->charge), bmaga, phia, fa, out);
  }
}

// True if x is finite, read from the exponent field of its bit pattern (all ones for infinities and
// NaNs). The default build compiles this file with fast math (-ffinite-math-only), under which the
// compiler may fold isfinite() to true and x == x for a NaN x to true, so neither can detect them.
static bool
mom3x2v_is_finite(double x)
{
  uint64_t bits;
  memcpy(&bits, &x, sizeof(bits));
  return ((bits >> 52) & 0x7ff) != 0x7ff;
}

// Largest |dev - ho| / (2 gamma(n) A) over the components of the cells of conf_range, with
// n = V + MOM3X2V_DEPTH and an underflow allowance; a nonfinite value or ratio makes it DBL_MAX
// (finite, so that fast math cannot fold the checks against it, and above every tolerance). With
// defect_scale != 0 the first host value is first perturbed by defect_scale times its tolerance.
static double
mom3x2v_max_ratio(
  const struct gkyl_array *dev, struct gkyl_array *ho, const struct gkyl_array *scale,
  const struct gkyl_range *conf_range, long vel_volume, int ncomp, double defect_scale
)
{
  struct gkyl_array *dev_ho = gkyl_array_new(GKYL_DOUBLE, dev->ncomp, dev->size);
  gkyl_array_copy(dev_ho, dev);
  const double u = 0x1.0p-53, n = (double)(vel_volume + MOM3X2V_DEPTH);
  const double gamma = n * u / (1.0 - n * u);
  bool first = true;
  double max_ratio = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    const double *d = gkyl_array_cfetch(dev_ho, loc), *a = gkyl_array_cfetch(scale, loc);
    double *h = gkyl_array_fetch(ho, loc);
    for (int k = 0; k < ncomp; ++k) {
      double tol = 2.0 * gamma * a[k] + 2.0 * n * 0x1.0p-1074;
      if (first && defect_scale != 0.0) {
        h[k] += defect_scale * tol;
        first = false;
      }
      double ratio = fabs(d[k] - h[k]) / tol;
      if (!mom3x2v_is_finite(d[k]) || !mom3x2v_is_finite(h[k]) || !mom3x2v_is_finite(ratio)) {
        ratio = DBL_MAX;
      }
      max_ratio = fmax(max_ratio, ratio);
    }
  }
  gkyl_array_release(dev_ho);
  return max_ratio;
}

static bool
mom3x2v_equal(const struct gkyl_array *a, const struct gkyl_array *b)
{
  struct gkyl_array *a_ho = gkyl_array_new(GKYL_DOUBLE, a->ncomp, a->size);
  struct gkyl_array *b_ho = gkyl_array_new(GKYL_DOUBLE, b->ncomp, b->size);
  gkyl_array_copy(a_ho, a);
  gkyl_array_copy(b_ho, b);
  bool eq = memcmp(a_ho->data, b_ho->data, a->size * a->esznc) == 0;
  gkyl_array_release(a_ho);
  gkyl_array_release(b_ho);
  return eq;
}

// The reference moment of case c on the host.
static void
mom3x2v_reference(
  const struct mom3x2v_setup *s, const struct mom3x2v_case *c, struct gkyl_array *m_ho
)
{
  struct gkyl_mom_gyrokinetic *up_ho = gkyl_mom_gyrokinetic_new(
    s->mass, s->charge, &s->conf_basis, &s->phase_basis, &s->phase_grid, s->vel_map_ho,
    s->gk_geom_ho, c->mom_type, c->is_integrated, false
  );
  TEST_CHECK(gkyl_mom_gyrokinetic_num_mom(up_ho) * (c->is_integrated ? 1 : 8) == c->ncomp);
  gkyl_mom_gyrokinetic_advance(up_ho, &s->phase_local, &s->conf_local, s->phi_ho, s->f_ho, m_ho);
  gkyl_mom_gyrokinetic_release(up_ho);
}

// Every moment type, from the calculator and from the GPU updater, against the reference, with
// nvpar x nmu velocity cells per configuration cell.
static void
test_moments(bool mapped_vel, int nvpar, int nmu)
{
  struct mom3x2v_setup s;
  mom3x2v_setup_init(&s, mapped_vel, nvpar, nmu);
  const long vel_volume = s.vel_local.volume;
  const int ncases = sizeof(mom3x2v_cases) / sizeof(mom3x2v_cases[0]);
  for (int i = 0; i < ncases; ++i) {
    const struct mom3x2v_case *c = &mom3x2v_cases[i];
    struct gkyl_mom_gyrokinetic *up_dev = gkyl_mom_gyrokinetic_new(
      s.mass, s.charge, &s.conf_basis, &s.phase_basis, &s.phase_grid, s.vel_map, s.gk_geom,
      c->mom_type, c->is_integrated, true
    );
    struct gkyl_mom_calc_gyrokinetic_3x2v *calc = gkyl_mom_calc_gyrokinetic_3x2v_cu_dev_new(
      &s.phase_grid, &s.conf_basis, &s.phase_basis, s.mass, s.charge, s.vel_map, s.gk_geom,
      c->mom_type, c->is_integrated
    );
    TEST_CHECK(calc != 0);
    TEST_MSG("case %d", i);

    long csize = s.conf_local_ext.volume;
    struct gkyl_array *m_ho = gkyl_array_new(GKYL_DOUBLE, c->ncomp, csize);
    struct gkyl_array *scale = gkyl_array_new(GKYL_DOUBLE, c->ncomp, csize);
    struct gkyl_array *m_calc = gkyl_array_cu_dev_new(GKYL_DOUBLE, c->ncomp, csize);
    struct gkyl_array *m_calc2 = gkyl_array_cu_dev_new(GKYL_DOUBLE, c->ncomp, csize);
    struct gkyl_array *m_up = gkyl_array_cu_dev_new(GKYL_DOUBLE, c->ncomp, csize);

    mom3x2v_reference(&s, c, m_ho);
    mom3x2v_scale(&s, c, &s.phase_local, &s.conf_local, scale);
    gkyl_mom_calc_gyrokinetic_3x2v_advance_cu(
      calc, &s.phase_local, &s.conf_local, s.phi, s.f, m_calc
    );
    gkyl_mom_calc_gyrokinetic_3x2v_advance_cu(
      calc, &s.phase_local, &s.conf_local, s.phi, s.f, m_calc2
    );
    gkyl_mom_gyrokinetic_advance(up_dev, &s.phase_local, &s.conf_local, s.phi, s.f, m_up);

    double r_calc =
      mom3x2v_max_ratio(m_calc, m_ho, scale, &s.conf_local, vel_volume, c->ncomp, 0.0);
    double r_up = mom3x2v_max_ratio(m_up, m_ho, scale, &s.conf_local, vel_volume, c->ncomp, 0.0);
    TEST_CHECK(r_calc <= 1.0);
    TEST_MSG(
      "case %d (mapped %d, %ld velocity cells): calculator max |dev - ho| / tol = %g", i,
      mapped_vel, vel_volume, r_calc
    );
    TEST_CHECK(r_up <= 1.0);
    TEST_MSG(
      "case %d (mapped %d, %ld velocity cells): updater max |dev - ho| / tol = %g", i, mapped_vel,
      vel_volume, r_up
    );
    TEST_CHECK(mom3x2v_equal(m_calc, m_calc2));
    TEST_CHECK(mom3x2v_equal(m_calc, m_up));
    // The comparison flags a defect of 64 times its tolerance.
    double r_defect =
      mom3x2v_max_ratio(m_calc, m_ho, scale, &s.conf_local, vel_volume, c->ncomp, 64.0);
    TEST_CHECK(r_defect > 1.0);

    gkyl_array_release(m_ho);
    gkyl_array_release(scale);
    gkyl_array_release(m_calc);
    gkyl_array_release(m_calc2);
    gkyl_array_release(m_up);
    gkyl_mom_calc_gyrokinetic_3x2v_release(calc);
    gkyl_mom_gyrokinetic_release(up_dev);
  }
  mom3x2v_setup_release(&s);
}

static void
test_moments_uniform(void)
{
  test_moments(false, MOM3X2V_NVPAR, MOM3X2V_NMU);
}

static void
test_moments_mapped(void)
{
  test_moments(true, MOM3X2V_NVPAR, MOM3X2V_NMU);
}

static void
test_moments_uniform_wide(void)
{
  test_moments(false, MOM3X2V_WIDE_NVPAR, MOM3X2V_WIDE_NMU);
}

static void
test_moments_mapped_wide(void)
{
  test_moments(true, MOM3X2V_WIDE_NVPAR, MOM3X2V_WIDE_NMU);
}

// Output contract on the three moments (24 components) in a wider output of 27 components that
// starts at 7.0 on the extended range: a sub-range of the phase range (the upper z skin) leaves
// zeros on the other cells of conf_range and the sums on the skin cells (against the host moment
// of the skin on its configuration cells); the
// components 24 to 26 are zero; cells outside conf_range keep 7.0; an empty phase range clears
// conf_range.
static void
test_output_contract(void)
{
  struct mom3x2v_setup s;
  mom3x2v_setup_init(&s, false, MOM3X2V_NVPAR, MOM3X2V_NMU);
  const struct mom3x2v_case *c = &mom3x2v_cases[7];
  TEST_CHECK(c->mom_type == GKYL_F_MOMENT_M0M1M2 && !c->is_integrated);
  struct gkyl_mom_calc_gyrokinetic_3x2v *calc = gkyl_mom_calc_gyrokinetic_3x2v_cu_dev_new(
    &s.phase_grid, &s.conf_basis, &s.phase_basis, s.mass, s.charge, s.vel_map, s.gk_geom,
    c->mom_type, c->is_integrated
  );
  struct gkyl_mom_gyrokinetic *up_ho = gkyl_mom_gyrokinetic_new(
    s.mass, s.charge, &s.conf_basis, &s.phase_basis, &s.phase_grid, s.vel_map_ho, s.gk_geom_ho,
    c->mom_type, c->is_integrated, false
  );

  // Upper z skin of the phase range (configuration index z = upper, all velocity cells).
  struct gkyl_range skin;
  int lo[5], up[5];
  for (int d = 0; d < 5; ++d) {
    lo[d] = s.phase_local.lower[d];
    up[d] = s.phase_local.upper[d];
  }
  lo[2] = up[2];
  gkyl_sub_range_init(&skin, &s.phase_local_ext, lo, up);
  // Its configuration cells (the host moment of a phase range is defined on those only).
  struct gkyl_range conf_skin;
  gkyl_sub_range_init(&conf_skin, &s.conf_local_ext, lo, up);

  const int wide = c->ncomp + 3;
  long csize = s.conf_local_ext.volume;
  struct gkyl_array *m_dev = gkyl_array_cu_dev_new(GKYL_DOUBLE, wide, csize);
  struct gkyl_array *m_dev_ho = gkyl_array_new(GKYL_DOUBLE, wide, csize);
  struct gkyl_array *m_ho = gkyl_array_new(GKYL_DOUBLE, wide, csize);
  struct gkyl_array *scale = gkyl_array_new(GKYL_DOUBLE, wide, csize);
  gkyl_array_clear(m_dev, 7.0);
  gkyl_mom_calc_gyrokinetic_3x2v_advance_cu(calc, &skin, &s.conf_local, NULL, s.f, m_dev);
  gkyl_mom_gyrokinetic_advance(up_ho, &skin, &conf_skin, NULL, s.f_ho, m_ho);
  mom3x2v_scale(&s, c, &skin, &conf_skin, scale);
  TEST_CHECK(
    mom3x2v_max_ratio(m_dev, m_ho, scale, &conf_skin, s.vel_local.volume, c->ncomp, 0.0) <= 1.0
  );
  gkyl_array_copy(m_dev_ho, m_dev);

  int nwrong = 0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s.conf_local_ext);
  while (gkyl_range_iter_next(&iter)) {
    const double *d = gkyl_array_cfetch(m_dev_ho, gkyl_range_idx(&s.conf_local_ext, iter.idx));
    bool in_conf = gkyl_range_contains_idx(&s.conf_local, iter.idx);
    bool in_skin = in_conf && iter.idx[2] == s.conf_local.upper[2];
    for (int k = 0; k < wide; ++k) {
      if (!in_conf) {
        nwrong += d[k] != 7.0;
      } else if (!in_skin || k >= c->ncomp) {
        nwrong += !(d[k] == 0.0 && !signbit(d[k]));
      }
    }
  }
  TEST_CHECK(nwrong == 0);
  TEST_MSG("output contract: %d wrong values", nwrong);

  // Empty phase range: conf_range cleared, the rest unchanged.
  struct gkyl_range empty;
  lo[2] = up[2] + 1;
  gkyl_sub_range_init(&empty, &s.phase_local_ext, lo, up);
  TEST_CHECK(empty.volume == 0);
  gkyl_array_clear(m_dev, 7.0);
  gkyl_mom_calc_gyrokinetic_3x2v_advance_cu(calc, &empty, &s.conf_local, NULL, s.f, m_dev);
  gkyl_array_copy(m_dev_ho, m_dev);
  nwrong = 0;
  gkyl_range_iter_init(&iter, &s.conf_local_ext);
  while (gkyl_range_iter_next(&iter)) {
    const double *d = gkyl_array_cfetch(m_dev_ho, gkyl_range_idx(&s.conf_local_ext, iter.idx));
    double expect = gkyl_range_contains_idx(&s.conf_local, iter.idx) ? 0.0 : 7.0;
    for (int k = 0; k < wide; ++k) {
      nwrong += d[k] != expect;
    }
  }
  TEST_CHECK(nwrong == 0);
  TEST_MSG("empty range: %d wrong values", nwrong);

  gkyl_array_release(m_dev);
  gkyl_array_release(m_dev_ho);
  gkyl_array_release(m_ho);
  gkyl_array_release(scale);
  gkyl_mom_gyrokinetic_release(up_ho);
  gkyl_mom_calc_gyrokinetic_3x2v_release(calc);
  mom3x2v_setup_release(&s);
}

// Another dimensionality has no specialized calculator.
static void
test_unsupported(void)
{
  struct mom3x2v_setup s;
  mom3x2v_setup_init(&s, false, MOM3X2V_NVPAR, MOM3X2V_NMU);
  struct gkyl_basis conf_basis_2x, phase_basis_2x2v;
  gkyl_cart_modal_serendip(&conf_basis_2x, 2, 1);
  gkyl_cart_modal_gkhybrid(&phase_basis_2x2v, 2, 2);
  TEST_CHECK(
    gkyl_mom_calc_gyrokinetic_3x2v_cu_dev_new(
      &s.phase_grid, &conf_basis_2x, &phase_basis_2x2v, s.mass, s.charge, s.vel_map, s.gk_geom,
      GKYL_F_MOMENT_M0, false
    ) == 0
  );
  mom3x2v_setup_release(&s);
}

TEST_LIST = {
  {"test_moments_uniform", test_moments_uniform},
  {"test_moments_mapped", test_moments_mapped},
  {"test_moments_uniform_wide", test_moments_uniform_wide},
  {"test_moments_mapped_wide", test_moments_mapped_wide},
  {"test_output_contract", test_output_contract},
  {"test_unsupported", test_unsupported},
  {NULL, NULL}
};

#else

TEST_LIST = {{NULL, NULL}};

#endif
