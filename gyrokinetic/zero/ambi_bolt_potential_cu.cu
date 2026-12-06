/* -*- c++ -*- */

// Self-contained non-RDC (-rdc=false) serendipity p2 ambi_bolt_potential
// kernels (1x, 2x, 3x). The p1 kernels live in ambi_bolt_potential_p1_cu.cu;
// this TU dispatches both p1 and p2 on the host to direct __global__ kernels.
// No device function pointers are taken or called, so the TU compiles with
// STACK:0, LOCAL:0 without relocatable device code.

#include <math.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_ambi_bolt_potential.h>
#include <gkyl_ambi_bolt_potential_p1_priv.h>
#include <gkyl_ambi_bolt_potential_kernels.h>
}

// The CPU kernel table in the private header is not used on this GPU path.
// Compile it as a plain host table: an unused __device__ table of function
// pointers referencing kernels defined in other TUs cannot be emitted with
// -rdc=false.
#undef GKYL_CU_D
#define GKYL_CU_D
extern "C" {
#include <gkyl_ambi_bolt_potential_priv.h>
}
#undef GKYL_CU_D
#define GKYL_CU_D __device__

// Inline copies of the generated 1x/2x/3x ser_p2 kernels inside a private
// namespace so nvcc compiles them whole-program with -rdc=false (STACK:0)
// without symbol collisions with ker/ambi_bolt_potential/*.c.o.
namespace ambi_bolt_p2_inl
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/ambi_bolt_potential/ambi_bolt_potential_1x_p2_ser.c"
#include "../ker/ambi_bolt_potential/ambi_bolt_potential_2x_p2_ser.c"
#include "../ker/ambi_bolt_potential/ambi_bolt_potential_3x_p2_ser.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __host__
} // namespace ambi_bolt_p2_inl

// Fixed-dimension sub-range inverse index + linear index. Written with scalar
// indices (no int[] array and no runtime-ndim loops) so the kernels keep
// LOCAL:0 as well as STACK:0.
template <int CDIM>
__device__ __forceinline__ void
ambi_bolt_sub_range_inv_idx(const struct gkyl_range &rng, long linc, int &i0, int &i1, int &i2)
{
  long n = linc;
  i0 = i1 = i2 = 0;
  if (CDIM >= 1) {
    long q = n / rng.iac[1];
    n -= q * rng.iac[1];
    i0 = (int)q + rng.lower[0];
  }
  if (CDIM >= 2) {
    long q = n / rng.iac[2];
    n -= q * rng.iac[2];
    i1 = (int)q + rng.lower[1];
  }
  if (CDIM >= 3) {
    long q = n / rng.iac[3];
    n -= q * rng.iac[3];
    i2 = (int)q + rng.lower[2];
  }
}

template <int CDIM>
__device__ __forceinline__ long
ambi_bolt_range_loc(const struct gkyl_range &rng, int i0, int i1, int i2)
{
  long loc = rng.ac[0];
  if (CDIM >= 1) loc += (long)i0 * rng.ac[1];
  if (CDIM >= 2) loc += (long)i1 * rng.ac[2];
  if (CDIM >= 3) loc += (long)i2 * rng.ac[3];
  return loc;
}

template <int CDIM, bool IsUpper>
__global__ static void
gkyl_ambi_bolt_potential_sheath_calc_p2_cu_ker(
  double dz, double charge_e, double mass_e, double temp_e, struct gkyl_range skin_r,
  struct gkyl_range ghost_r, const struct gkyl_array *GKYL_RESTRICT cmag,
  const struct gkyl_array *GKYL_RESTRICT jacobtot_inv,
  const struct gkyl_array *GKYL_RESTRICT gammai, const struct gkyl_array *GKYL_RESTRICT m0i,
  const struct gkyl_array *GKYL_RESTRICT Jm0i, struct gkyl_array *GKYL_RESTRICT sheath_vals
)
{
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < ghost_r.volume;
       linc += blockDim.x * gridDim.x) {
    int i0, i1, i2;
    ambi_bolt_sub_range_inv_idx<CDIM>(ghost_r, linc, i0, i1, i2);
    long ghost_loc = ambi_bolt_range_loc<CDIM>(ghost_r, i0, i1, i2);

    // Assume only 1 ghost cell on either side along the field line.
    if (CDIM == 1) {
      i0 = IsUpper ? i0 - 1 : i0 + 1;
    } else if (CDIM == 2) {
      i1 = IsUpper ? i1 - 1 : i1 + 1;
    } else {
      i2 = IsUpper ? i2 - 1 : i2 + 1;
    }
    long skin_loc = ambi_bolt_range_loc<CDIM>(skin_r, i0, i1, i2);

    const double *cmag_p = (const double *)gkyl_array_cfetch(cmag, skin_loc);
    const double *jactotinv_p = (const double *)gkyl_array_cfetch(jacobtot_inv, skin_loc);
    const double *m0i_p = (const double *)gkyl_array_cfetch(m0i, skin_loc);
    const double *Jm0i_p = (const double *)gkyl_array_cfetch(Jm0i, skin_loc);
    const double *gammai_p = (const double *)gkyl_array_cfetch(gammai, ghost_loc);
    double *out_p = (double *)gkyl_array_fetch(sheath_vals, ghost_loc);

    if (CDIM == 1) {
      if (IsUpper) {
        ambi_bolt_p2_inl::ambi_bolt_potential_sheath_calc_upper_1x_ser_p2(
          dz, charge_e, mass_e, temp_e, cmag_p, jactotinv_p, gammai_p, m0i_p, Jm0i_p, out_p
        );
      } else {
        ambi_bolt_p2_inl::ambi_bolt_potential_sheath_calc_lower_1x_ser_p2(
          dz, charge_e, mass_e, temp_e, cmag_p, jactotinv_p, gammai_p, m0i_p, Jm0i_p, out_p
        );
      }
    } else if (CDIM == 2) {
      if (IsUpper) {
        ambi_bolt_p2_inl::ambi_bolt_potential_sheath_calc_upper_2x_ser_p2(
          dz, charge_e, mass_e, temp_e, cmag_p, jactotinv_p, gammai_p, m0i_p, Jm0i_p, out_p
        );
      } else {
        ambi_bolt_p2_inl::ambi_bolt_potential_sheath_calc_lower_2x_ser_p2(
          dz, charge_e, mass_e, temp_e, cmag_p, jactotinv_p, gammai_p, m0i_p, Jm0i_p, out_p
        );
      }
    } else {
      if (IsUpper) {
        ambi_bolt_p2_inl::ambi_bolt_potential_sheath_calc_upper_3x_ser_p2(
          dz, charge_e, mass_e, temp_e, cmag_p, jactotinv_p, gammai_p, m0i_p, Jm0i_p, out_p
        );
      } else {
        ambi_bolt_p2_inl::ambi_bolt_potential_sheath_calc_lower_3x_ser_p2(
          dz, charge_e, mass_e, temp_e, cmag_p, jactotinv_p, gammai_p, m0i_p, Jm0i_p, out_p
        );
      }
    }
  }
}

template <int CDIM>
__global__ static void
gkyl_ambi_bolt_potential_phi_calc_p2_cu_ker(
  double charge_e, double temp_e, struct gkyl_range local_r, struct gkyl_range extlocal_r,
  const struct gkyl_array *GKYL_RESTRICT m0i, const struct gkyl_array *GKYL_RESTRICT sheath_vals,
  struct gkyl_array *GKYL_RESTRICT phi
)
{
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < local_r.volume;
       linc += blockDim.x * gridDim.x) {
    int i0, i1, i2;
    ambi_bolt_sub_range_inv_idx<CDIM>(local_r, linc, i0, i1, i2);
    long loc = ambi_bolt_range_loc<CDIM>(local_r, i0, i1, i2);

    // We assume each MPI rank calls this over the local range and that the
    // sheath values are defined on the lower local ghost range.
    if (CDIM == 1) {
      i0 = extlocal_r.lower[0];
    } else if (CDIM == 2) {
      i1 = extlocal_r.lower[1];
    } else {
      i2 = extlocal_r.lower[2];
    }
    long ghost_loc = ambi_bolt_range_loc<CDIM>(extlocal_r, i0, i1, i2);

    const double *m0i_p = (const double *)gkyl_array_cfetch(m0i, loc);
    const double *sheathvals_p = (const double *)gkyl_array_cfetch(sheath_vals, ghost_loc);
    double *phi_p = (double *)gkyl_array_fetch(phi, loc);

    if (CDIM == 1) {
      ambi_bolt_p2_inl::ambi_bolt_potential_phi_calc_1x_ser_p2(
        charge_e, temp_e, m0i_p, sheathvals_p, phi_p
      );
    } else if (CDIM == 2) {
      ambi_bolt_p2_inl::ambi_bolt_potential_phi_calc_2x_ser_p2(
        charge_e, temp_e, m0i_p, sheathvals_p, phi_p
      );
    } else {
      ambi_bolt_p2_inl::ambi_bolt_potential_phi_calc_3x_ser_p2(
        charge_e, temp_e, m0i_p, sheathvals_p, phi_p
      );
    }
  }
}

extern "C" void
ambi_bolt_potential_choose_kernels_cu(
  const struct gkyl_basis *basis, struct gkyl_ambi_bolt_potential_kernels *kers
)
{
  // All GPU paths selected below dispatch directly on the host; the device
  // function-pointer table is no longer used. Keep the entry point for the
  // public constructor/release flow (kernels_cu is still allocated/freed by
  // ambi_bolt_potential.c).
  (void)basis;
  (void)kers;
}

extern "C" void
gkyl_ambi_bolt_potential_sheath_calc_cu(
  struct gkyl_ambi_bolt_potential *up, enum gkyl_edge_loc edge, const struct gkyl_range *skin_r,
  const struct gkyl_range *ghost_r, const struct gkyl_array *cmag,
  const struct gkyl_array *jacobtot_inv, const struct gkyl_array *gammai,
  const struct gkyl_array *m0i, const struct gkyl_array *Jm0i, struct gkyl_array *sheath_vals
)
{
  bool direct = up->basis_type == GKYL_BASIS_MODAL_SERENDIPITY && up->cdim >= 1 && up->cdim <= 3 &&
                (up->poly_order == 1 || up->poly_order == 2);
  up->use_direct_cu = direct;

  if (ghost_r->volume <= 0 || ghost_r->nblocks <= 0 || ghost_r->nthreads <= 0) {
    return; // empty ghost range (e.g. inactive MPI rank): strict no-op
  }

  if (up->basis_type == GKYL_BASIS_MODAL_SERENDIPITY && up->poly_order == 1 && up->cdim >= 1 &&
      up->cdim <= 3) {
    gkyl_ambi_bolt_potential_sheath_calc_p1_cu(
      up->cdim, up->dz, up->charge_e, up->mass_e, up->temp_e, edge, skin_r, ghost_r, cmag,
      jacobtot_inv, gammai, m0i, Jm0i, sheath_vals
    );
    return;
  }

  assert(direct);

  int nblocks = ghost_r->nblocks, nthreads = ghost_r->nthreads;
  bool is_upper = (edge != GKYL_LOWER_EDGE);

  if (up->cdim == 1) {
    if (is_upper) {
      gkyl_ambi_bolt_potential_sheath_calc_p2_cu_ker<1, true><<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
        up->dz, up->charge_e, up->mass_e, up->temp_e, *skin_r, *ghost_r, cmag->on_dev,
        jacobtot_inv->on_dev, gammai->on_dev, m0i->on_dev, Jm0i->on_dev, sheath_vals->on_dev
      );
    } else {
      gkyl_ambi_bolt_potential_sheath_calc_p2_cu_ker<1, false><<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
        up->dz, up->charge_e, up->mass_e, up->temp_e, *skin_r, *ghost_r, cmag->on_dev,
        jacobtot_inv->on_dev, gammai->on_dev, m0i->on_dev, Jm0i->on_dev, sheath_vals->on_dev
      );
    }
  } else if (up->cdim == 2) {
    if (is_upper) {
      gkyl_ambi_bolt_potential_sheath_calc_p2_cu_ker<2, true><<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
        up->dz, up->charge_e, up->mass_e, up->temp_e, *skin_r, *ghost_r, cmag->on_dev,
        jacobtot_inv->on_dev, gammai->on_dev, m0i->on_dev, Jm0i->on_dev, sheath_vals->on_dev
      );
    } else {
      gkyl_ambi_bolt_potential_sheath_calc_p2_cu_ker<2, false><<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
        up->dz, up->charge_e, up->mass_e, up->temp_e, *skin_r, *ghost_r, cmag->on_dev,
        jacobtot_inv->on_dev, gammai->on_dev, m0i->on_dev, Jm0i->on_dev, sheath_vals->on_dev
      );
    }
  } else {
    if (is_upper) {
      gkyl_ambi_bolt_potential_sheath_calc_p2_cu_ker<3, true><<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
        up->dz, up->charge_e, up->mass_e, up->temp_e, *skin_r, *ghost_r, cmag->on_dev,
        jacobtot_inv->on_dev, gammai->on_dev, m0i->on_dev, Jm0i->on_dev, sheath_vals->on_dev
      );
    } else {
      gkyl_ambi_bolt_potential_sheath_calc_p2_cu_ker<3, false><<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
        up->dz, up->charge_e, up->mass_e, up->temp_e, *skin_r, *ghost_r, cmag->on_dev,
        jacobtot_inv->on_dev, gammai->on_dev, m0i->on_dev, Jm0i->on_dev, sheath_vals->on_dev
      );
    }
  }
}

extern "C" void
gkyl_ambi_bolt_potential_phi_calc_cu(
  struct gkyl_ambi_bolt_potential *up, const struct gkyl_range *local_r,
  const struct gkyl_range *extlocal_r, const struct gkyl_array *m0i,
  const struct gkyl_array *sheath_vals, struct gkyl_array *phi
)
{
  bool direct = up->basis_type == GKYL_BASIS_MODAL_SERENDIPITY && up->cdim >= 1 && up->cdim <= 3 &&
                (up->poly_order == 1 || up->poly_order == 2);
  up->use_direct_cu = direct;

  if (local_r->volume <= 0 || local_r->nblocks <= 0 || local_r->nthreads <= 0) {
    return; // empty local range (e.g. inactive MPI rank): strict no-op
  }

  if (up->basis_type == GKYL_BASIS_MODAL_SERENDIPITY && up->poly_order == 1 && up->cdim >= 1 &&
      up->cdim <= 3) {
    gkyl_ambi_bolt_potential_phi_calc_p1_cu(
      up->cdim, up->charge_e, up->temp_e, local_r, extlocal_r, m0i, sheath_vals, phi
    );
    return;
  }

  assert(direct);

  int nblocks = local_r->nblocks, nthreads = local_r->nthreads;

  if (up->cdim == 1) {
    gkyl_ambi_bolt_potential_phi_calc_p2_cu_ker<1><<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      up->charge_e, up->temp_e, *local_r, *extlocal_r, m0i->on_dev, sheath_vals->on_dev,
      phi->on_dev
    );
  } else if (up->cdim == 2) {
    gkyl_ambi_bolt_potential_phi_calc_p2_cu_ker<2><<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      up->charge_e, up->temp_e, *local_r, *extlocal_r, m0i->on_dev, sheath_vals->on_dev,
      phi->on_dev
    );
  } else {
    gkyl_ambi_bolt_potential_phi_calc_p2_cu_ker<3><<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      up->charge_e, up->temp_e, *local_r, *extlocal_r, m0i->on_dev, sheath_vals->on_dev,
      phi->on_dev
    );
  }
}
