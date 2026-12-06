// Wave 5-F Vlasov/neutral stack-floor activation probes.
//
// These are host-side dispatch predicates: they assert that the non-RDC fast
// paths claim the production configurations and reject unsupported ones. The
// numerical CPU-vs-GPU parity checks live in the GPU unit suite
// (ctest_vlasov_wave2_gpu.c and the neutral regression runs), which require a
// CUDA device and are therefore not duplicated in this CPU-buildable file.

#include <stdbool.h>
#include <stdio.h>

#include <gkyl_basis.h>
#include <gkyl_hyper_dg.h>

#ifdef GKYL_HAVE_CUDA
extern bool gkyl_bgk_collisions_fast_supported(
  enum gkyl_basis_type b_type, unsigned cdim, unsigned vdim, unsigned poly_order
);
extern bool gkyl_dg_vlasov_is_fast_hyper_cu(const struct gkyl_hyper_dg *up);
struct gkyl_dg_vlasov_vel_flux_surf;
extern bool gkyl_dg_vlasov_vel_flux_surf_is_fast_cu(
  const struct gkyl_dg_vlasov_vel_flux_surf *up
);
#endif

#define CHK(cond) \
  do { \
    if (!(cond)) { \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      return 1; \
    } \
  } while (0)

int
main(void)
{
#ifdef GKYL_HAVE_CUDA
  // BGK: Serendipity p=1/p=2 and hybrid p=1 production bases.
  CHK(gkyl_bgk_collisions_fast_supported(GKYL_BASIS_MODAL_SERENDIPITY, 1, 3, 1));
  CHK(gkyl_bgk_collisions_fast_supported(GKYL_BASIS_MODAL_SERENDIPITY, 2, 3, 1));
  CHK(gkyl_bgk_collisions_fast_supported(GKYL_BASIS_MODAL_SERENDIPITY, 3, 3, 1));
  CHK(gkyl_bgk_collisions_fast_supported(GKYL_BASIS_MODAL_SERENDIPITY, 1, 3, 2));
  CHK(gkyl_bgk_collisions_fast_supported(GKYL_BASIS_MODAL_SERENDIPITY, 2, 3, 2));
  CHK(gkyl_bgk_collisions_fast_supported(GKYL_BASIS_MODAL_HYBRID, 1, 1, 1));
  CHK(gkyl_bgk_collisions_fast_supported(GKYL_BASIS_MODAL_HYBRID, 2, 3, 1));
  CHK(!gkyl_bgk_collisions_fast_supported(GKYL_BASIS_MODAL_SERENDIPITY, 1, 1, 2));
  CHK(gkyl_bgk_collisions_fast_supported(GKYL_BASIS_MODAL_GKHYBRID, 1, 1, 1));
  CHK(gkyl_bgk_collisions_fast_supported(GKYL_BASIS_MODAL_GKHYBRID, 1, 2, 1));
  CHK(gkyl_bgk_collisions_fast_supported(GKYL_BASIS_MODAL_GKHYBRID, 2, 2, 1));
  CHK(gkyl_bgk_collisions_fast_supported(GKYL_BASIS_MODAL_GKHYBRID, 3, 2, 1));
  CHK(!gkyl_bgk_collisions_fast_supported(GKYL_BASIS_MODAL_GKHYBRID, 1, 2, 2));
  CHK(!gkyl_bgk_collisions_fast_supported(GKYL_BASIS_MODAL_TENSOR, 1, 2, 1));

  // Unsupported / NULL configurations must cleanly fall back (no crash).
  CHK(!gkyl_dg_vlasov_is_fast_hyper_cu(NULL));
  CHK(!gkyl_dg_vlasov_vel_flux_surf_is_fast_cu(NULL));

  printf("Wave 5-F Vlasov stack activation probes: PASS\n");
#else
  struct gkyl_basis b;
  gkyl_cart_modal_serendip(&b, 1, 1);
  CHK(b.num_basis == 2);
  printf("Wave 5-F Vlasov stack activation probes skipped (CPU-only build)\n");
#endif
  return 0;
}
