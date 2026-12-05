// Does a neutral recycling wall at a parallel boundary work in a geometry with an LCFS? There the
// ions compute their parallel boundary flux only in the SOL (the core has closed field lines and
// no wall), so recycling must emit neutrals from the SOL part of the wall only. Before the fix the
// recycling BC copied that SOL-only flux into a buffer spanning the whole ghost range and the copy
// asserted equal range volumes, so the app aborted at its first boundary-condition application
// (gkyl_gyrokinetic_app_apply_ic).
//
// Oracle: the same app without an LCFS, which recycles over the whole wall. After apply_ic the
// neutral ghost cells at both z boundaries of the LCFS app equal those of the reference app in the
// SOL x cells (the ion flux there comes from the same skin cells and the same arithmetic), and are
// zero in the core x cells, where the reference app does emit neutrals. On the host and (when built
// with CUDA) on the device.
//
// The host computes in a fixed order, so there the SOL cells must match bit for bit. On the device
// the recycling path sums moments with atomicAdd (vlasov/zero/mom_calc_cu.cu), in an order that
// varies from run to run, so even two identical reference apps differ by rounding. On an A100 they
// differed by up to about 3e-33 in the SOL ghost cells and 2.8e-17 in the core ghost cells, against
// a largest |f| of about 6e-2. The device check therefore allows RECYCLE_DEV_TOL times the SOL's
// largest |f|: about 2000 times that rounding, and far below the error of a recycling flux taken
// from the wrong cells. The device run prints the largest difference it found.
//
// A NaN or infinity in either app's SOL cells fails on both paths. The test checks the exponent
// bits rather than isnan or isfinite, which -ffast-math (the default build) may remove.
#include <stdint.h>

#include <acutest.h>

#include "gkyl_gk_neut_wall_test_priv.h"

#define RECYCLE_DEV_TOL 1.0e-12

struct recycle_lcfs_counts {
  long sol_mismatched, sol_nonfinite, sol_cells, core_nonzero, core_cells;
  double sol_max_abs, sol_max_diff, core_ref_max_abs;
};

// True for NaN and +-infinity: all exponent bits set.
static bool
is_nonfinite_bits(double x)
{
  uint64_t u;
  memcpy(&u, &x, sizeof(u));
  return (u & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL;
}

static struct recycle_lcfs_counts
recycle_lcfs_compare(
  const struct gkyl_range *ghost_r, int idx_LCFS_lo, const struct gkyl_array *lcfs_ho,
  const struct gkyl_array *ref_ho
)
{
  struct recycle_lcfs_counts counts = {0};
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, ghost_r);
  while (gkyl_range_iter_next(&iter)) {
    long linidx = gkyl_range_idx(ghost_r, iter.idx);
    const double *lcfs = gkyl_array_cfetch(lcfs_ho, linidx);
    const double *ref = gkyl_array_cfetch(ref_ho, linidx);
    // geqdsk_sign_convention 0 (MAPC2P): x increases towards the SOL.
    if (iter.idx[0] > idx_LCFS_lo) {
      counts.sol_cells += 1;
      counts.sol_mismatched += memcmp(lcfs, ref, ref_ho->esznc) != 0;
      for (int k = 0; k < ref_ho->ncomp; ++k) {
        counts.sol_nonfinite += is_nonfinite_bits(lcfs[k]) || is_nonfinite_bits(ref[k]);
        counts.sol_max_abs = fmax(counts.sol_max_abs, fabs(ref[k]));
        counts.sol_max_diff = fmax(counts.sol_max_diff, fabs(lcfs[k] - ref[k]));
      }
    } else {
      counts.core_cells += 1;
      bool nonzero = false;
      for (int k = 0; k < ref_ho->ncomp; ++k) {
        nonzero = nonzero || lcfs[k] != 0.0;
        counts.core_ref_max_abs = fmax(counts.core_ref_max_abs, fabs(ref[k]));
      }
      counts.core_nonzero += nonzero;
    }
  }
  return counts;
}

static void
check_recycle_lcfs(bool use_gpu)
{
  struct neut_wall_app lcfs = neut_wall_app_new(true, use_gpu);
  struct neut_wall_app ref = neut_wall_app_new(false, use_gpu);
  gkyl_gyrokinetic_app_apply_ic(lcfs.app, 0.0);
  gkyl_gyrokinetic_app_apply_ic(ref.app, 0.0);

  const int idx_LCFS_lo = lcfs.app->gk_geom->idx_LCFS_lo;
  TEST_CHECK(idx_LCFS_lo == 2);
  TEST_MSG("idx_LCFS_lo = %d", idx_LCFS_lo);

  const struct gk_neut_species *neut_lcfs = &lcfs.app->neut_species[0];
  const struct gk_neut_species *neut_ref = &ref.app->neut_species[0];
  struct gkyl_array *lcfs_ho = neut_wall_host_copy(neut_lcfs->f);
  struct gkyl_array *ref_ho = neut_wall_host_copy(neut_ref->f);

  const int par_dir = lcfs.app->cdim - 1;
  const struct gkyl_range *ghost_r[2] = {
    &neut_lcfs->local_lower_ghost[par_dir], &neut_lcfs->local_upper_ghost[par_dir]
  };
  for (int e = 0; e < 2; ++e) {
    struct recycle_lcfs_counts counts =
      recycle_lcfs_compare(ghost_r[e], idx_LCFS_lo, lcfs_ho, ref_ho);
    // Bit for bit on the host; within rounding of the SOL's scale on the device (see the top).
    const bool sol_match = use_gpu ? counts.sol_max_diff <= RECYCLE_DEV_TOL * counts.sol_max_abs :
                                     counts.sol_mismatched == 0;
    TEST_CHECK(counts.sol_cells > 0 && counts.sol_nonfinite == 0 && sol_match);
    TEST_MSG(
      "edge %d: %ld of %ld SOL ghost cells differ from the reference app (max |diff| %.3e, SOL max "
      "|f| %.3e, %ld non-finite values, %s)",
      e, counts.sol_mismatched, counts.sol_cells, counts.sol_max_diff, counts.sol_max_abs,
      counts.sol_nonfinite, use_gpu ? "device: rounding tolerance" : "host: bit for bit"
    );
    if (use_gpu) {
      printf(
        "\nrecycle_lcfs_dev edge %d: %ld of %ld SOL ghost cells differ, max |diff| %.3e, SOL max |f| "
        "%.3e (tolerance %.1e of it)\n",
        e, counts.sol_mismatched, counts.sol_cells, counts.sol_max_diff, counts.sol_max_abs,
        RECYCLE_DEV_TOL
      );
    }
    TEST_CHECK(counts.sol_max_abs > 0.0);
    TEST_MSG("edge %d: the reference app emits no neutrals in the SOL", e);
    TEST_CHECK(counts.core_cells > 0 && counts.core_nonzero == 0);
    TEST_MSG(
      "edge %d: %ld of %ld core ghost cells are nonzero", e, counts.core_nonzero, counts.core_cells
    );
    TEST_CHECK(counts.core_ref_max_abs > 0.0);
    TEST_MSG("edge %d: the reference app emits no neutrals in the core either", e);
  }

  gkyl_array_release(lcfs_ho);
  gkyl_array_release(ref_ho);
  neut_wall_app_release(&lcfs);
  neut_wall_app_release(&ref);
}

static void
test_recycle_lcfs_ho(void)
{
  check_recycle_lcfs(false);
}

#ifdef GKYL_HAVE_CUDA
static void
test_recycle_lcfs_dev(void)
{
  check_recycle_lcfs(true);
}
#endif

TEST_LIST = {
  {"recycle_lcfs_ho", test_recycle_lcfs_ho},
#ifdef GKYL_HAVE_CUDA
  {"recycle_lcfs_dev", test_recycle_lcfs_dev},
#endif
  {NULL, NULL}
};
