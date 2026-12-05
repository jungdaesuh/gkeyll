/* -*- c -*- */
// Wave-2 Track D: real GPU-vs-CPU parity test for the pkpm/ distribution-variable
// updaters (gkyl_dg_calc_pkpm_dist_vars_mirror_force / _div_ppar).
//
// The CUDA dispatch in pkpm/zero/dg_calc_pkpm_dist_vars_cu.cu is exercised for
// every supported (basis, cdim, poly_order) combination:
//   1x ser p1, 1x ser p2, 1x tensor p2, 2x ser p1, 2x tensor p2, 3x ser p1.
// The grids are anisotropic and have several vpar cells; spatial ghosts are 1
// and velocity ghosts are 0. For each case the CPU (use_gpu=false) and GPU
// (use_gpu=true) updaters are called on identical inputs and the outputs
// (g_dist_source, F_k_m_1, pkpm_div_ppar) must agree to rel_l2 < 1e-12 on every
// interior cell, while all ghost cells must stay byte-for-byte at their initial
// sentinel. An empty (zero-volume) range must be a no-op on both paths.
//
// CPU-only builds compile the stub TEST_LIST at the bottom and pass cleanly.

#include <acutest.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_calc_pkpm_dist_vars.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#ifdef GKYL_HAVE_CUDA

// Bit-level IEEE-754 finiteness check (immune to -ffast-math / -ffinite-math-only).
static bool
pkpm_is_finite_bits(double x)
{
  uint64_t b = 0;
  memcpy(&b, &x, sizeof(b));
  return (b & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL;
}

#define SENTINEL (-777.125)

static void
fill_const(struct gkyl_array *arr, double val)
{
  double *d = (double *)arr->data;
  for (size_t i = 0; i < arr->size * arr->ncomp; ++i) {
    d[i] = val;
  }
}

static double
fill_val(long cell, size_t comp, int salt)
{
  return 0.55 + 0.13 * (double)salt +
         0.31 * sin(0.17 * (double)cell + 0.37 * (double)comp + 0.53 * (double)salt) +
         0.11 * cos(0.07 * (double)(cell * (long)(comp + 1)) + 0.29 * (double)salt);
}

static void
fill_array(struct gkyl_array *arr, const struct gkyl_range *ext, int salt)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(ext, iter.idx);
    double *d = (double *)gkyl_array_fetch(arr, loc);
    for (size_t m = 0; m < arr->ncomp; ++m) {
      d[m] = fill_val(loc, m, salt);
    }
  }
}

// Compare CPU and GPU outputs on the interior (rel_l2 < 1e-12) and require the
// ghost cells to be untouched (byte-for-byte equal to the initial sentinel).
static void
check_output(
  const char *what, struct gkyl_array *cpu, struct gkyl_array *gpu, struct gkyl_array *init,
  const struct gkyl_range *local, const struct gkyl_range *ext
)
{
  double num = 0.0, den = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(ext, iter.idx);
    if (gkyl_range_contains_idx(local, iter.idx)) {
      const double *c = (const double *)gkyl_array_cfetch(cpu, loc);
      const double *g = (const double *)gkyl_array_cfetch(gpu, loc);
      for (size_t m = 0; m < cpu->ncomp; ++m) {
        TEST_CHECK(pkpm_is_finite_bits(c[m]));
        TEST_CHECK(pkpm_is_finite_bits(g[m]));
        double diff = c[m] - g[m];
        num += diff * diff;
        den += c[m] * c[m];
      }
    } else {
      size_t bytes = cpu->ncomp * sizeof(double);
      TEST_CHECK(memcmp(gkyl_array_cfetch(gpu, loc), gkyl_array_cfetch(init, loc), bytes) == 0);
      TEST_CHECK(memcmp(gkyl_array_cfetch(cpu, loc), gkyl_array_cfetch(init, loc), bytes) == 0);
    }
  }
  double diff_norm = sqrt(num);
  double rel = (den > 0.0) ? sqrt(num / den) : diff_norm;
  TEST_CHECK(pkpm_is_finite_bits(rel) && rel < 1e-12);
  TEST_MSG("%s: rel_l2 = %.3e (den = %.3e)", what, rel, den);
}

static void
check_unchanged_full(
  const char *what, const struct gkyl_array *cpu, const struct gkyl_array *gpu,
  const struct gkyl_array *init
)
{
  size_t total_bytes = init->size * init->ncomp * sizeof(double);
  TEST_CHECK_(
    memcmp(cpu->data, init->data, total_bytes) == 0, "%s: CPU output modified on empty range", what
  );
  TEST_CHECK_(
    memcmp(gpu->data, init->data, total_bytes) == 0, "%s: GPU output modified on empty range", what
  );
}

#define MKARR_PAIR(name, nc, vol)                                                       \
  struct gkyl_array *name##_h = gkyl_array_new(GKYL_DOUBLE, (nc), (vol));               \
  struct gkyl_array *name##_d = gkyl_array_cu_dev_new(GKYL_DOUBLE, (nc), (vol))

#define MKARR_OUT(name, nc, vol)                                                        \
  MKARR_PAIR(name, nc, vol);                                                            \
  struct gkyl_array *name##_back = gkyl_array_new(GKYL_DOUBLE, (nc), (vol));            \
  struct gkyl_array *name##_init = gkyl_array_new(GKYL_DOUBLE, (nc), (vol))

#define PREP_IN(name, rng, salt)                                                        \
  do {                                                                                  \
    fill_array(name##_h, &(rng), (salt));                                               \
    gkyl_array_copy(name##_d, name##_h);                                                \
  } while (0)

#define PREP_OUT(name)                                                                  \
  do {                                                                                  \
    fill_const(name##_h, SENTINEL);                                                     \
    fill_const(name##_init, SENTINEL);                                                  \
    gkyl_array_clear(name##_d, SENTINEL);                                               \
  } while (0)

#define REL(name)                                                                       \
  do {                                                                                  \
    gkyl_array_release(name##_h);                                                       \
    gkyl_array_release(name##_d);                                                       \
  } while (0)

#define REL_OUT(name)                                                                   \
  do {                                                                                  \
    REL(name);                                                                          \
    gkyl_array_release(name##_back);                                                    \
    gkyl_array_release(name##_init);                                                    \
  } while (0)

static void
run_case(enum gkyl_basis_type b_type, int cdim, int poly_order)
{
  int pdim = cdim + 1;

  double plo[GKYL_MAX_DIM] = {0.0}, phi[GKYL_MAX_DIM] = {0.0};
  double clo[GKYL_MAX_DIM] = {0.0}, chi[GKYL_MAX_DIM] = {0.0};
  int pcells[GKYL_MAX_DIM] = {0}, ccells[GKYL_MAX_DIM] = {0};
  static const double conf_lo[] = {-1.3, -0.9, -0.4};
  static const double conf_hi[] = {1.7, 1.4, 0.8};
  static const int conf_n[] = {5, 4, 3};
  for (int d = 0; d < cdim; ++d) {
    plo[d] = clo[d] = conf_lo[d];
    phi[d] = chi[d] = conf_hi[d];
    pcells[d] = ccells[d] = conf_n[d];
  }
  // Several vpar cells, with a spacing deliberately different from every conf
  // direction (non-uniform across the grid).
  plo[cdim] = -2.2;
  phi[cdim] = 2.9;
  pcells[cdim] = 4 + (cdim % 2);

  struct gkyl_rect_grid pgrid, cgrid;
  gkyl_rect_grid_init(&pgrid, pdim, plo, phi, pcells);
  gkyl_rect_grid_init(&cgrid, cdim, clo, chi, ccells);

  int pghost[GKYL_MAX_DIM] = {1, 1, 1, 0};
  int cghost[GKYL_MAX_DIM] = {1, 1, 1};
  struct gkyl_range phase_local, phase_ext, conf_local, conf_ext;
  gkyl_create_grid_ranges(&pgrid, pghost, &phase_ext, &phase_local);
  gkyl_create_grid_ranges(&cgrid, cghost, &conf_ext, &conf_local);

  struct gkyl_basis cbasis, pbasis;
  if (poly_order == 1) {
    // p=1 PKPM uses the hybrid phase basis (p=1 conf ser/tensor x p=2 vel).
    if (b_type == GKYL_BASIS_MODAL_TENSOR) {
      gkyl_cart_modal_tensor(&cbasis, cdim, 1);
    } else {
      gkyl_cart_modal_serendip(&cbasis, cdim, 1);
    }
    gkyl_cart_modal_hybrid(&pbasis, cdim, 1);
  } else if (b_type == GKYL_BASIS_MODAL_SERENDIPITY) {
    gkyl_cart_modal_serendip(&cbasis, cdim, 2);
    gkyl_cart_modal_serendip(&pbasis, pdim, 2);
  } else {
    gkyl_cart_modal_tensor(&cbasis, cdim, 2);
    gkyl_cart_modal_tensor(&pbasis, pdim, 2);
  }

  long nbc = cbasis.num_basis, nbp = pbasis.num_basis;
  long nbs = nbc / (poly_order + 1); // surface basis count
  long pvol = phase_ext.volume, cvol = conf_ext.volume;

  // Phase-space inputs.
  MKARR_PAIR(fIn, 2 * nbp, pvol);
  MKARR_PAIR(F_k_p_1, nbp, pvol);
  // Configuration-space inputs.
  MKARR_PAIR(pkpm_prim, 6 * nbc, cvol);
  MKARR_PAIR(nu_prim_moms_sum, 3 * nbc, cvol);
  MKARR_PAIR(div_b, nbc, cvol);
  MKARR_PAIR(pkpm_accel, 4 * nbc, cvol);
  MKARR_PAIR(bvar, 9 * nbc, cvol);
  MKARR_PAIR(bvar_surf, 2 * cdim * 4 * nbs, cvol);
  MKARR_PAIR(max_b, 2 * cdim * nbs, cvol);
  // Outputs (initialised to a sentinel on both host and device).
  MKARR_OUT(g_dist_source, 2 * nbp, pvol);
  MKARR_OUT(F_k_m_1, nbp, pvol);
  MKARR_OUT(pkpm_div_ppar, nbc, cvol);

  PREP_IN(fIn, phase_ext, 1);
  PREP_IN(F_k_p_1, phase_ext, 2);
  PREP_IN(pkpm_prim, conf_ext, 3);
  PREP_IN(nu_prim_moms_sum, conf_ext, 4);
  PREP_IN(div_b, conf_ext, 5);
  PREP_IN(pkpm_accel, conf_ext, 6);
  PREP_IN(bvar, conf_ext, 7);
  PREP_IN(bvar_surf, conf_ext, 8);
  PREP_IN(max_b, conf_ext, 9);
  PREP_OUT(g_dist_source);
  PREP_OUT(F_k_m_1);
  PREP_OUT(pkpm_div_ppar);
  // Zero interior of pkpm_div_ppar (an accumulator) while keeping ghosts at SENTINEL.
  gkyl_array_clear_range(pkpm_div_ppar_h, 0.0, &conf_local);
  gkyl_array_clear_range(pkpm_div_ppar_d, 0.0, &conf_local);

  struct gkyl_dg_calc_pkpm_dist_vars *up_cpu =
    gkyl_dg_calc_pkpm_dist_vars_new(&pgrid, &cbasis, false);
  struct gkyl_dg_calc_pkpm_dist_vars *up_gpu =
    gkyl_dg_calc_pkpm_dist_vars_new(&pgrid, &cbasis, true);
  TEST_CHECK(up_cpu != NULL && up_gpu != NULL);

  // CPU (use_gpu=false) then GPU (use_gpu=true) on identical inputs.
  gkyl_dg_calc_pkpm_dist_vars_mirror_force(
    up_cpu, &conf_local, &phase_local, pkpm_prim_h, nu_prim_moms_sum_h, div_b_h, pkpm_accel_h,
    fIn_h, F_k_p_1_h, g_dist_source_h, F_k_m_1_h
  );
  gkyl_dg_calc_pkpm_dist_vars_mirror_force(
    up_gpu, &conf_local, &phase_local, pkpm_prim_d, nu_prim_moms_sum_d, div_b_d, pkpm_accel_d,
    fIn_d, F_k_p_1_d, g_dist_source_d, F_k_m_1_d
  );
  gkyl_dg_calc_pkpm_dist_vars_div_ppar(
    up_cpu, &conf_local, &phase_local, bvar_surf_h, bvar_h, fIn_h, max_b_h, pkpm_div_ppar_h
  );
  gkyl_dg_calc_pkpm_dist_vars_div_ppar(
    up_gpu, &conf_local, &phase_local, bvar_surf_d, bvar_d, fIn_d, max_b_d, pkpm_div_ppar_d
  );

  gkyl_array_copy(g_dist_source_back, g_dist_source_d);
  gkyl_array_copy(F_k_m_1_back, F_k_m_1_d);
  gkyl_array_copy(pkpm_div_ppar_back, pkpm_div_ppar_d);

  char label[128];
  const char *bname = (b_type == GKYL_BASIS_MODAL_TENSOR) ? "tensor" : "ser";
  snprintf(label, sizeof(label), "g_dist_source %dx %s p%d", cdim, bname, poly_order);
  check_output(label, g_dist_source_h, g_dist_source_back, g_dist_source_init, &phase_local, &phase_ext);
  snprintf(label, sizeof(label), "F_k_m_1 %dx %s p%d", cdim, bname, poly_order);
  check_output(label, F_k_m_1_h, F_k_m_1_back, F_k_m_1_init, &phase_local, &phase_ext);
  snprintf(label, sizeof(label), "pkpm_div_ppar %dx %s p%d", cdim, bname, poly_order);
  check_output(label, pkpm_div_ppar_h, pkpm_div_ppar_back, pkpm_div_ppar_init, &conf_local, &conf_ext);

  // Empty (zero-volume) phase range: both paths must be a no-op.
  int elo[GKYL_MAX_DIM], eup[GKYL_MAX_DIM];
  for (int d = 0; d < pdim; ++d) {
    elo[d] = 2;
    eup[d] = 1;
  }
  struct gkyl_range empty_phase;
  gkyl_range_init(&empty_phase, pdim, elo, eup);
  TEST_CHECK(empty_phase.volume <= 0);

  fill_const(g_dist_source_h, SENTINEL);
  fill_const(F_k_m_1_h, SENTINEL);
  fill_const(pkpm_div_ppar_h, SENTINEL);
  gkyl_array_clear(g_dist_source_d, SENTINEL);
  gkyl_array_clear(F_k_m_1_d, SENTINEL);
  gkyl_array_clear(pkpm_div_ppar_d, SENTINEL);
  gkyl_dg_calc_pkpm_dist_vars_mirror_force(
    up_cpu, &conf_local, &empty_phase, pkpm_prim_h, nu_prim_moms_sum_h, div_b_h, pkpm_accel_h,
    fIn_h, F_k_p_1_h, g_dist_source_h, F_k_m_1_h
  );
  gkyl_dg_calc_pkpm_dist_vars_mirror_force(
    up_gpu, &conf_local, &empty_phase, pkpm_prim_d, nu_prim_moms_sum_d, div_b_d, pkpm_accel_d,
    fIn_d, F_k_p_1_d, g_dist_source_d, F_k_m_1_d
  );
  gkyl_dg_calc_pkpm_dist_vars_div_ppar(
    up_cpu, &conf_local, &empty_phase, bvar_surf_h, bvar_h, fIn_h, max_b_h, pkpm_div_ppar_h
  );
  gkyl_dg_calc_pkpm_dist_vars_div_ppar(
    up_gpu, &conf_local, &empty_phase, bvar_surf_d, bvar_d, fIn_d, max_b_d, pkpm_div_ppar_d
  );
  gkyl_array_copy(g_dist_source_back, g_dist_source_d);
  gkyl_array_copy(F_k_m_1_back, F_k_m_1_d);
  gkyl_array_copy(pkpm_div_ppar_back, pkpm_div_ppar_d);
  check_unchanged_full("empty g_dist_source", g_dist_source_h, g_dist_source_back, g_dist_source_init);
  check_unchanged_full("empty F_k_m_1", F_k_m_1_h, F_k_m_1_back, F_k_m_1_init);
  check_unchanged_full("empty pkpm_div_ppar", pkpm_div_ppar_h, pkpm_div_ppar_back, pkpm_div_ppar_init);

  gkyl_dg_calc_pkpm_dist_vars_release(up_cpu);
  gkyl_dg_calc_pkpm_dist_vars_release(up_gpu);

  REL(fIn);
  REL(F_k_p_1);
  REL(pkpm_prim);
  REL(nu_prim_moms_sum);
  REL(div_b);
  REL(pkpm_accel);
  REL(bvar);
  REL(bvar_surf);
  REL(max_b);
  REL_OUT(g_dist_source);
  REL_OUT(F_k_m_1);
  REL_OUT(pkpm_div_ppar);
}

void
test_pkpm_dist_vars_1x_ser_p1(void)
{
  run_case(GKYL_BASIS_MODAL_SERENDIPITY, 1, 1);
}

void
test_pkpm_dist_vars_1x_ser_p2(void)
{
  run_case(GKYL_BASIS_MODAL_SERENDIPITY, 1, 2);
}

void
test_pkpm_dist_vars_1x_tensor_p2(void)
{
  run_case(GKYL_BASIS_MODAL_TENSOR, 1, 2);
}

void
test_pkpm_dist_vars_2x_ser_p1(void)
{
  run_case(GKYL_BASIS_MODAL_SERENDIPITY, 2, 1);
}

void
test_pkpm_dist_vars_2x_tensor_p2(void)
{
  run_case(GKYL_BASIS_MODAL_TENSOR, 2, 2);
}

void
test_pkpm_dist_vars_3x_ser_p1(void)
{
  run_case(GKYL_BASIS_MODAL_SERENDIPITY, 3, 1);
}

void
test_pkpm_dist_vars_tensor_p1(void)
{
  run_case(GKYL_BASIS_MODAL_TENSOR, 1, 1);
  run_case(GKYL_BASIS_MODAL_TENSOR, 2, 1);
  run_case(GKYL_BASIS_MODAL_TENSOR, 3, 1);
}

TEST_LIST = {
  {"pkpm_dist_vars_1x_ser_p1", test_pkpm_dist_vars_1x_ser_p1},
  {"pkpm_dist_vars_1x_ser_p2", test_pkpm_dist_vars_1x_ser_p2},
  {"pkpm_dist_vars_1x_tensor_p2", test_pkpm_dist_vars_1x_tensor_p2},
  {"pkpm_dist_vars_2x_ser_p1", test_pkpm_dist_vars_2x_ser_p1},
  {"pkpm_dist_vars_2x_tensor_p2", test_pkpm_dist_vars_2x_tensor_p2},
  {"pkpm_dist_vars_3x_ser_p1", test_pkpm_dist_vars_3x_ser_p1},
  {"pkpm_dist_vars_tensor_p1", test_pkpm_dist_vars_tensor_p1},
  {NULL, NULL},
};

#else // !GKYL_HAVE_CUDA

// CPU-only builds: keep the test binary valid and passing without touching any
// GPU API.
void
test_pkpm_wave2_gpu_cpu_only_stub(void)
{
  TEST_CHECK(1);
}

TEST_LIST = {
  {"pkpm_wave2_gpu_cpu_only_stub", test_pkpm_wave2_gpu_cpu_only_stub},
  {NULL, NULL},
};

#endif // GKYL_HAVE_CUDA
