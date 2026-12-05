/* -*- c -*- */
// Wave-2 Track D: GPU-vs-CPU parity test for the moments/ wave-geometry stack.
//
// Resource contract (see moments/Makefile-moments): only
// moments/zero/wave_geom_cu.cu is compiled with -rdc=false (NVCC_NORDC_FLAGS);
// the wv_{euler,maxwell,ten_moment}_cu.cu TUs must stay -rdc=true because they
// store __device__ function pointers that wave_prop's kernels in another TU call
// indirectly. Both groups are audited for STACK:0 LOCAL:0 on sm_80/sm_120 by
// verify_track_d.sh. Device-kernel behaviour of the wv_* TUs is covered by the
// ctest_wv_* GPU tests.
//
// This test covers what those tests do not: gkyl_wave_geom_new(..., use_gpu=true)
// must produce exactly the CPU geometry (kappa, face lengths, normals and
// tangents) for every cell of an anisotropically mapped grid. CPU-only builds
// compile the stub TEST_LIST at the bottom and pass cleanly.

#include <acutest.h>

#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_wave_geom.h>
#include <gkyl_util.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

static void
mapc2p_quadratic(double t, const double *xc, double *xp, void *ctx)
{
  int *ndim = ctx;
  for (int i = 0; i < (*ndim); ++i) {
    xp[i] = xc[i] * xc[i] + 0.25 * xc[i];
  }
}

#ifdef GKYL_HAVE_CUDA

#include <string.h>

static void
check_geom_parity(int ndim, const double *lower, const double *upper, const int *cells)
{
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, ndim, lower, upper, cells);

  int nghost[GKYL_MAX_DIM] = {0};
  struct gkyl_range range, ext_range;
  gkyl_create_grid_ranges(&grid, nghost, &ext_range, &range);

  struct gkyl_wave_geom *wg_cpu =
    gkyl_wave_geom_new(&grid, &range, mapc2p_quadratic, &ndim, false);
  struct gkyl_wave_geom *wg_gpu =
    gkyl_wave_geom_new(&grid, &range, mapc2p_quadratic, &ndim, true);
  TEST_CHECK(wg_cpu != NULL && wg_gpu != NULL);

  // Bring the device geometry back to the host and compare cell by cell.
  struct gkyl_array *back =
    gkyl_array_new(GKYL_USER, sizeof(struct gkyl_wave_cell_geom), range.volume);
  gkyl_array_copy(back, wg_gpu->geom);

  double num = 0.0, den = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&range, iter.idx);
    const struct gkyl_wave_cell_geom *c = gkyl_wave_geom_get(wg_cpu, iter.idx);
    const struct gkyl_wave_cell_geom *g =
      (const struct gkyl_wave_cell_geom *)gkyl_array_cfetch(back, loc);

    double cvals[1 + 3 * GKYL_MAX_CDIM + 3 * GKYL_MAX_CDIM * GKYL_MAX_CDIM];
    double gvals[1 + 3 * GKYL_MAX_CDIM + 3 * GKYL_MAX_CDIM * GKYL_MAX_CDIM];
    int nv = 0;
    cvals[nv] = c->kappa;
    gvals[nv] = g->kappa;
    ++nv;
    for (int d = 0; d < ndim; ++d) {
      cvals[nv] = c->lenr[d];
      gvals[nv] = g->lenr[d];
      ++nv;
    }
    for (int d = 0; d < ndim; ++d) {
      for (int j = 0; j < 3; ++j) {
        cvals[nv] = c->norm[d][j];
        gvals[nv] = g->norm[d][j];
        ++nv;
        cvals[nv] = c->tau1[d][j];
        gvals[nv] = g->tau1[d][j];
        ++nv;
        cvals[nv] = c->tau2[d][j];
        gvals[nv] = g->tau2[d][j];
        ++nv;
      }
    }
    for (int m = 0; m < nv; ++m) {
      uint64_t cb = 0, gb = 0;
      memcpy(&cb, &cvals[m], sizeof(cb));
      memcpy(&gb, &gvals[m], sizeof(gb));
      TEST_CHECK((cb & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL);
      TEST_CHECK((gb & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL);
      double diff = cvals[m] - gvals[m];
      num += diff * diff;
      den += cvals[m] * cvals[m];
    }
  }
  double diff_norm = sqrt(num);
  double rel = (den > 0.0) ? sqrt(num / den) : diff_norm;
  uint64_t rb = 0;
  memcpy(&rb, &rel, sizeof(rb));
  TEST_CHECK((rb & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL && rel < 1e-15);
  TEST_MSG("wave_geom %dd rel_l2 = %.3e (den = %.3e)", ndim, rel, den);

  gkyl_array_release(back);
  gkyl_wave_geom_release(wg_cpu);
  gkyl_wave_geom_release(wg_gpu);
}

void
test_wave_geom_gpu_parity_1d(void)
{
  double lower[] = {-1.1}, upper[] = {1.7};
  int cells[] = {37};
  check_geom_parity(1, lower, upper, cells);
}

void
test_wave_geom_gpu_parity_2d(void)
{
  double lower[] = {-1.0, 0.2}, upper[] = {1.4, 2.3};
  int cells[] = {13, 9};
  check_geom_parity(2, lower, upper, cells);
}

void
test_wave_geom_gpu_parity_3d(void)
{
  double lower[] = {0.0, -0.5, 0.3}, upper[] = {1.0, 0.7, 1.1};
  int cells[] = {5, 4, 3};
  check_geom_parity(3, lower, upper, cells);
}

TEST_LIST = {
  {"wave_geom_gpu_parity_1d", test_wave_geom_gpu_parity_1d},
  {"wave_geom_gpu_parity_2d", test_wave_geom_gpu_parity_2d},
  {"wave_geom_gpu_parity_3d", test_wave_geom_gpu_parity_3d},
  {NULL, NULL},
};

#else // !GKYL_HAVE_CUDA

// CPU-only builds: keep the test binary valid and passing without touching any
// GPU API.
void
test_moments_wave2_gpu_cpu_only_stub(void)
{
  double lower[] = {0.0}, upper[] = {1.0};
  int cells[] = {4};
  int ndim = 1;
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, ndim, lower, upper, cells);
  int nghost[GKYL_MAX_DIM] = {0};
  struct gkyl_range range, ext_range;
  gkyl_create_grid_ranges(&grid, nghost, &ext_range, &range);
  struct gkyl_wave_geom *wg =
    gkyl_wave_geom_new(&grid, &range, mapc2p_quadratic, &ndim, false);
  TEST_CHECK(wg != NULL);
  gkyl_wave_geom_release(wg);
}

TEST_LIST = {
  {"moments_wave2_gpu_cpu_only_stub", test_moments_wave2_gpu_cpu_only_stub},
  {NULL, NULL},
};

#endif // GKYL_HAVE_CUDA
