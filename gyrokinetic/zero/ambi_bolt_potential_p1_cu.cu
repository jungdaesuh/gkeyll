/* -*- c++ -*- */

// Self-contained non-RDC (-rdc=false) serendipity p1 ambi_bolt_potential
// kernels (1x, 2x, 3x) plus single-launch single-rank 1x_ser_p1 Boltzmann RHS.
// Compiled with -rdc=false in Makefile-gyrokinetic for STACK:0, LOCAL:0.

#include <math.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_ambi_bolt_potential_p1_priv.h>
#include <gkyl_ambi_bolt_potential_kernels.h>
}

// Inline copies of the generated 1x/2x/3x ser_p1 kernels inside a private
// namespace so nvcc compiles them whole-program with -rdc=false (STACK:0)
// without symbol collisions with ker/ambi_bolt_potential/*.c.o.
namespace ambi_bolt_p1_inl
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__ static
#include "../ker/ambi_bolt_potential/ambi_bolt_potential_1x_p1_ser.c"
#include "../ker/ambi_bolt_potential/ambi_bolt_potential_2x_p1_ser.c"
#include "../ker/ambi_bolt_potential/ambi_bolt_potential_3x_p1_ser.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __host__
} // namespace ambi_bolt_p1_inl

template <int CDIM, bool IsUpper>
__global__ static void
gkyl_ambi_bolt_sheath_calc_p1_ker(
  double dz, double charge_e, double mass_e, double temp_e, struct gkyl_range skin_r,
  struct gkyl_range ghost_r, const struct gkyl_array *GKYL_RESTRICT cmag,
  const struct gkyl_array *GKYL_RESTRICT jacobtot_inv,
  const struct gkyl_array *GKYL_RESTRICT gammai, const struct gkyl_array *GKYL_RESTRICT m0i,
  const struct gkyl_array *GKYL_RESTRICT Jm0i, struct gkyl_array *GKYL_RESTRICT sheath_vals
)
{
  int idx_g[CDIM], idx_s[CDIM];

  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < ghost_r.volume;
       linc += blockDim.x * gridDim.x) {
    gkyl_sub_range_inv_idx(&ghost_r, linc, idx_g);
    for (int d = 0; d < CDIM; ++d) {
      idx_s[d] = idx_g[d];
    }
    idx_s[CDIM - 1] = IsUpper ? (idx_g[CDIM - 1] - 1) : (idx_g[CDIM - 1] + 1);

    long ghost_loc = gkyl_range_idx(&ghost_r, idx_g);
    long skin_loc = gkyl_range_idx(&skin_r, idx_s);

    const double *cmag_p = (const double *)gkyl_array_cfetch(cmag, skin_loc);
    const double *jactotinv_p = (const double *)gkyl_array_cfetch(jacobtot_inv, skin_loc);
    const double *m0i_p = (const double *)gkyl_array_cfetch(m0i, skin_loc);
    const double *Jm0i_p = (const double *)gkyl_array_cfetch(Jm0i, skin_loc);
    const double *gammai_p = (const double *)gkyl_array_cfetch(gammai, ghost_loc);
    double *out_p = (double *)gkyl_array_fetch(sheath_vals, ghost_loc);

    if (CDIM == 1) {
      if (IsUpper) {
        ambi_bolt_p1_inl::ambi_bolt_potential_sheath_calc_upper_1x_ser_p1(
          dz, charge_e, mass_e, temp_e, cmag_p, jactotinv_p, gammai_p, m0i_p, Jm0i_p, out_p
        );
      } else {
        ambi_bolt_p1_inl::ambi_bolt_potential_sheath_calc_lower_1x_ser_p1(
          dz, charge_e, mass_e, temp_e, cmag_p, jactotinv_p, gammai_p, m0i_p, Jm0i_p, out_p
        );
      }
    } else if (CDIM == 2) {
      if (IsUpper) {
        ambi_bolt_p1_inl::ambi_bolt_potential_sheath_calc_upper_2x_ser_p1(
          dz, charge_e, mass_e, temp_e, cmag_p, jactotinv_p, gammai_p, m0i_p, Jm0i_p, out_p
        );
      } else {
        ambi_bolt_p1_inl::ambi_bolt_potential_sheath_calc_lower_2x_ser_p1(
          dz, charge_e, mass_e, temp_e, cmag_p, jactotinv_p, gammai_p, m0i_p, Jm0i_p, out_p
        );
      }
    } else {
      if (IsUpper) {
        ambi_bolt_p1_inl::ambi_bolt_potential_sheath_calc_upper_3x_ser_p1(
          dz, charge_e, mass_e, temp_e, cmag_p, jactotinv_p, gammai_p, m0i_p, Jm0i_p, out_p
        );
      } else {
        ambi_bolt_p1_inl::ambi_bolt_potential_sheath_calc_lower_3x_ser_p1(
          dz, charge_e, mass_e, temp_e, cmag_p, jactotinv_p, gammai_p, m0i_p, Jm0i_p, out_p
        );
      }
    }
  }
}

template <int CDIM>
__global__ static void
gkyl_ambi_bolt_phi_calc_p1_ker(
  double charge_e, double temp_e, struct gkyl_range local_r, struct gkyl_range extlocal_r,
  const struct gkyl_array *GKYL_RESTRICT m0i, const struct gkyl_array *GKYL_RESTRICT sheath_vals,
  struct gkyl_array *GKYL_RESTRICT phi
)
{
  int idx[CDIM], idx_g[CDIM];

  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < local_r.volume;
       linc += blockDim.x * gridDim.x) {
    gkyl_sub_range_inv_idx(&local_r, linc, idx);
    for (int d = 0; d < CDIM; ++d) {
      idx_g[d] = idx[d];
    }
    idx_g[CDIM - 1] = extlocal_r.lower[CDIM - 1];

    long loc = gkyl_range_idx(&local_r, idx);
    long ghost_loc = gkyl_range_idx(&extlocal_r, idx_g);

    const double *m0i_p = (const double *)gkyl_array_cfetch(m0i, loc);
    const double *sheathvals_p = (const double *)gkyl_array_cfetch(sheath_vals, ghost_loc);
    double *phi_p = (double *)gkyl_array_fetch(phi, loc);

    if (CDIM == 1) {
      ambi_bolt_p1_inl::ambi_bolt_potential_phi_calc_1x_ser_p1(
        charge_e, temp_e, m0i_p, sheathvals_p, phi_p
      );
    } else if (CDIM == 2) {
      ambi_bolt_p1_inl::ambi_bolt_potential_phi_calc_2x_ser_p1(
        charge_e, temp_e, m0i_p, sheathvals_p, phi_p
      );
    } else {
      ambi_bolt_p1_inl::ambi_bolt_potential_phi_calc_3x_ser_p1(
        charge_e, temp_e, m0i_p, sheathvals_p, phi_p
      );
    }
  }
}

// Single-launch single-rank 1x_ser_p1 sheath calc + symmetric average + phi_calc.
__global__ static void
gkyl_ambi_bolt_rhs_1x_p1_ker(
  double dz, double charge_e, double mass_e, double temp_e, struct gkyl_range local_r,
  struct gkyl_range lower_skin_r, struct gkyl_range lower_ghost_r, struct gkyl_range upper_skin_r,
  struct gkyl_range upper_ghost_r, const struct gkyl_array *GKYL_RESTRICT cmag,
  const struct gkyl_array *GKYL_RESTRICT jacobtot_inv,
  const struct gkyl_array *GKYL_RESTRICT Jm0i_with_gamma,
  const struct gkyl_array *GKYL_RESTRICT m0i, struct gkyl_array *GKYL_RESTRICT sheath_vals_lo,
  struct gkyl_array *GKYL_RESTRICT sheath_vals_hi, struct gkyl_array *GKYL_RESTRICT phi
)
{
  __shared__ double s_avg[4];

  if (threadIdx.x == 0) {
    int lo_g[1] = {lower_ghost_r.lower[0]};
    int lo_s[1] = {lower_skin_r.lower[0]};
    int up_g[1] = {upper_ghost_r.lower[0]};
    int up_s[1] = {upper_skin_r.lower[0]};

    long lo_gloc = gkyl_range_idx(&lower_ghost_r, lo_g);
    long lo_sloc = gkyl_range_idx(&lower_skin_r, lo_s);
    long up_gloc = gkyl_range_idx(&upper_ghost_r, up_g);
    long up_sloc = gkyl_range_idx(&upper_skin_r, up_s);

    double lo_out[4] = {0.0, 0.0, 0.0, 0.0};
    double up_out[4] = {0.0, 0.0, 0.0, 0.0};

    ambi_bolt_p1_inl::ambi_bolt_potential_sheath_calc_lower_1x_ser_p1(
      dz, charge_e, mass_e, temp_e, (const double *)gkyl_array_cfetch(cmag, lo_sloc),
      (const double *)gkyl_array_cfetch(jacobtot_inv, lo_sloc),
      (const double *)gkyl_array_cfetch(Jm0i_with_gamma, lo_gloc),
      (const double *)gkyl_array_cfetch(m0i, lo_sloc),
      (const double *)gkyl_array_cfetch(Jm0i_with_gamma, lo_sloc), lo_out
    );

    ambi_bolt_p1_inl::ambi_bolt_potential_sheath_calc_upper_1x_ser_p1(
      dz, charge_e, mass_e, temp_e, (const double *)gkyl_array_cfetch(cmag, up_sloc),
      (const double *)gkyl_array_cfetch(jacobtot_inv, up_sloc),
      (const double *)gkyl_array_cfetch(Jm0i_with_gamma, up_gloc),
      (const double *)gkyl_array_cfetch(m0i, up_sloc),
      (const double *)gkyl_array_cfetch(Jm0i_with_gamma, up_sloc), up_out
    );

    double *sv_lo_g = (double *)gkyl_array_fetch(sheath_vals_lo, lo_gloc);
    double *sv_hi_g = (double *)gkyl_array_fetch(sheath_vals_hi, lo_gloc);
    double *sv_hi_ug = (double *)gkyl_array_fetch(sheath_vals_hi, up_gloc);

    for (int k = 0; k < 4; ++k) {
      sv_hi_ug[k] = up_out[k];
      sv_hi_g[k] = up_out[k];
      double avg = 0.5 * (lo_out[k] + up_out[k]);
      sv_lo_g[k] = avg;
      s_avg[k] = avg;
    }
  }
  __syncthreads();

  int lo = local_r.lower[0];
  int nz = local_r.upper[0] - lo + 1;
  for (int c = threadIdx.x; c < nz; c += blockDim.x) {
    int idx[1] = {lo + c};
    long loc = gkyl_range_idx(&local_r, idx);
    const double *m0i_p = (const double *)gkyl_array_cfetch(m0i, loc);
    double *phi_p = (double *)gkyl_array_fetch(phi, loc);
    ambi_bolt_p1_inl::ambi_bolt_potential_phi_calc_1x_ser_p1(charge_e, temp_e, m0i_p, s_avg, phi_p);
  }
}

extern "C" void
gkyl_ambi_bolt_potential_sheath_calc_p1_cu(
  int cdim, double dz, double charge_e, double mass_e, double temp_e, enum gkyl_edge_loc edge,
  const struct gkyl_range *skin_r, const struct gkyl_range *ghost_r, const struct gkyl_array *cmag,
  const struct gkyl_array *jacobtot_inv, const struct gkyl_array *gammai,
  const struct gkyl_array *m0i, const struct gkyl_array *Jm0i, struct gkyl_array *sheath_vals
)
{
  int nblocks = ghost_r->nblocks;
  int nthreads = ghost_r->nthreads;
  bool is_upper = (edge != GKYL_LOWER_EDGE);

  if (cdim == 1) {
    if (is_upper) {
      gkyl_ambi_bolt_sheath_calc_p1_ker<1, true><<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
        dz, charge_e, mass_e, temp_e, *skin_r, *ghost_r, cmag->on_dev, jacobtot_inv->on_dev,
        gammai->on_dev, m0i->on_dev, Jm0i->on_dev, sheath_vals->on_dev
      );
    } else {
      gkyl_ambi_bolt_sheath_calc_p1_ker<1, false><<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
        dz, charge_e, mass_e, temp_e, *skin_r, *ghost_r, cmag->on_dev, jacobtot_inv->on_dev,
        gammai->on_dev, m0i->on_dev, Jm0i->on_dev, sheath_vals->on_dev
      );
    }
  } else if (cdim == 2) {
    if (is_upper) {
      gkyl_ambi_bolt_sheath_calc_p1_ker<2, true><<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
        dz, charge_e, mass_e, temp_e, *skin_r, *ghost_r, cmag->on_dev, jacobtot_inv->on_dev,
        gammai->on_dev, m0i->on_dev, Jm0i->on_dev, sheath_vals->on_dev
      );
    } else {
      gkyl_ambi_bolt_sheath_calc_p1_ker<2, false><<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
        dz, charge_e, mass_e, temp_e, *skin_r, *ghost_r, cmag->on_dev, jacobtot_inv->on_dev,
        gammai->on_dev, m0i->on_dev, Jm0i->on_dev, sheath_vals->on_dev
      );
    }
  } else {
    if (is_upper) {
      gkyl_ambi_bolt_sheath_calc_p1_ker<3, true><<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
        dz, charge_e, mass_e, temp_e, *skin_r, *ghost_r, cmag->on_dev, jacobtot_inv->on_dev,
        gammai->on_dev, m0i->on_dev, Jm0i->on_dev, sheath_vals->on_dev
      );
    } else {
      gkyl_ambi_bolt_sheath_calc_p1_ker<3, false><<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
        dz, charge_e, mass_e, temp_e, *skin_r, *ghost_r, cmag->on_dev, jacobtot_inv->on_dev,
        gammai->on_dev, m0i->on_dev, Jm0i->on_dev, sheath_vals->on_dev
      );
    }
  }
}

extern "C" void
gkyl_ambi_bolt_potential_phi_calc_p1_cu(
  int cdim, double charge_e, double temp_e, const struct gkyl_range *local_r,
  const struct gkyl_range *extlocal_r, const struct gkyl_array *m0i,
  const struct gkyl_array *sheath_vals, struct gkyl_array *phi
)
{
  int nblocks = local_r->nblocks;
  int nthreads = local_r->nthreads;

  if (cdim == 1) {
    gkyl_ambi_bolt_phi_calc_p1_ker<1><<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      charge_e, temp_e, *local_r, *extlocal_r, m0i->on_dev, sheath_vals->on_dev, phi->on_dev
    );
  } else if (cdim == 2) {
    gkyl_ambi_bolt_phi_calc_p1_ker<2><<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      charge_e, temp_e, *local_r, *extlocal_r, m0i->on_dev, sheath_vals->on_dev, phi->on_dev
    );
  } else {
    gkyl_ambi_bolt_phi_calc_p1_ker<3><<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      charge_e, temp_e, *local_r, *extlocal_r, m0i->on_dev, sheath_vals->on_dev, phi->on_dev
    );
  }
}

extern "C" void
gkyl_ambi_bolt_potential_rhs_1x_p1_cu(
  double dz, double charge_e, double mass_e, double temp_e, const struct gkyl_range *local_r,
  const struct gkyl_range *lower_skin_r, const struct gkyl_range *lower_ghost_r,
  const struct gkyl_range *upper_skin_r, const struct gkyl_range *upper_ghost_r,
  const struct gkyl_array *cmag, const struct gkyl_array *jacobtot_inv,
  const struct gkyl_array *Jm0i_with_gamma, const struct gkyl_array *m0i,
  struct gkyl_array *sheath_vals_lo, struct gkyl_array *sheath_vals_hi, struct gkyl_array *phi
)
{
  int nz = local_r->upper[0] - local_r->lower[0] + 1;
  int nthreads = ((nz + 31) / 32) * 32;
  if (nthreads < 32) {
    nthreads = 32;
  }
  if (nthreads > 256) {
    nthreads = 256;
  }

  gkyl_ambi_bolt_rhs_1x_p1_ker<<<1, nthreads, 0, gkyl_cu_active_stream()>>>(
    dz, charge_e, mass_e, temp_e, *local_r, *lower_skin_r, *lower_ghost_r, *upper_skin_r,
    *upper_ghost_r, cmag->on_dev, jacobtot_inv->on_dev, Jm0i_with_gamma->on_dev, m0i->on_dev,
    sheath_vals_lo->on_dev, sheath_vals_hi->on_dev, phi->on_dev
  );
}
