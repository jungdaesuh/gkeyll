/* -*- c++ -*- */

// Self-contained non-RDC (-rdc=false) 1x2v ser_p1 fused Boltzmann kinetic
// scaling + general 1x/2x/3x lower-z-ghost broadcast.
// Compiled with -rdc=false in Makefile-gyrokinetic for STACK:0, LOCAL:0.
//
// Every arithmetic step reproduces the GPU path it replaces bit for bit (in the
// same operation order, with the same explicit fma calls):
//   J*M0, J*M1, J*M2   gkyl_mom_calc_gyrokinetic_1x2v (per-thread sums of the generated
//                      mom_gyrokinetic_M{0,1,2}_1x2v_ser_p1 kernels, warp_reduce_cta_sum),
//   dg_div             binop_div_set_1d_ser_p1 + mat_warp_lu_solve<2, 3> (dg_bin_ops_div_cell),
//                      including the corner-negativity cell-average fallback, the NaN result
//                      for non-finite systems and the unsolved right side for a zero pivot,
//   dg_mul / dg_inv    binop_mul_1d_ser_p1 / ser_1x_p1_inv,
//   proj_exp           gkyl_proj_exp_on_basis_advance_cu_ker with the 2-point Gauss-Legendre
//                      ordinates, weights and basis values built as init_quad_values builds them,
//   conf*phase mul     binop_cross_mul_1x2v_gkhyb_p1 (in place).

#include <math.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_basis.h>
#include <gkyl_binop_cross_mul_gkhyb.h>
#include <gkyl_binop_div_ser.h>
#include <gkyl_binop_mul_ser.h>
#include <gkyl_gauss_quad_data.h>
#include <gkyl_gk_boltzmann_scaling_1x.h>
#include <gkyl_mat.h>
#include <gkyl_mom_gyrokinetic_kernels.h>
#include <gkyl_util.h>
}

#include <gkyl_mat_scalar_lu_priv.h>
#include <gkyl_warp_reduce_priv.h>

// ser_1x_p1_inv (no include guard: included once, here).
#include <gkyl_basis_ser_1x_p1_inv.h>

// Inlinable copies of the generated kernels (their headers are included above at
// global scope, so #pragma once keeps them out of the namespace).
namespace bs_1x2v_inl
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../ker/mom_gyrokinetic/mom_gyrokinetic_1x2v_ser_p1.c"
#include "../../core/ker/bin_op/binop_mul_1d_ser_p1.c"
#include "../../core/ker/bin_op/binop_div_set_1d_ser_p1.c"
#include "../../core/ker/bin_op/binop_cross_mul_1x2v_gkhyb_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
} // namespace bs_1x2v_inl

// Weak division out = f/g on 1d_ser_p1 exactly as dg_bin_ops_div_cell: the generated
// binop_div_set_1d_ser_p1 into a zeroed tile (ld = mat_warp_lu_ld(2) = 3), then the
// mat_warp_lu_solve<2, 3> sequence.
__device__ __forceinline__ static void
bs_dg_div_1d_ser_p1(const double *f, const double *g, double *out)
{
  double tile[3 * 2 + 2] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  struct gkyl_mat lhs = {3, 2, tile}, rhs = {2, 1, tile + 3 * 2};
  bs_1x2v_inl::binop_div_set_1d_ser_p1(&lhs, &rhs, f, g);
  mat_scalar_lu_solve<2, 3>(tile, tile + 3 * 2, out);
}

__global__ static void
gkyl_gk_copy_lower_z_ghost_to_all_z_ker(
  struct gkyl_array *GKYL_RESTRICT arr_out, const struct gkyl_array *GKYL_RESTRICT arr_in,
  int comp_in, struct gkyl_range local_r, struct gkyl_range lower_ghost_r
)
{
  int cdim = local_r.ndim;
  int idx_par = cdim - 1;
  int ncomp = arr_out->ncomp;
  int idx[GKYL_MAX_CDIM], idx_g[GKYL_MAX_CDIM];

  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < local_r.volume;
       linc += blockDim.x * gridDim.x) {
    gkyl_sub_range_inv_idx(&local_r, linc, idx);
    for (int d = 0; d < cdim; ++d) {
      idx_g[d] = idx[d];
    }
    idx_g[idx_par] = lower_ghost_r.lower[idx_par];

    long loc_out = gkyl_range_idx(&local_r, idx);
    long loc_in = gkyl_range_idx(&lower_ghost_r, idx_g);

    const double *src = (const double *)gkyl_array_cfetch(arr_in, loc_in) + comp_in;
    double *dst = (double *)gkyl_array_fetch(arr_out, loc_out);
    for (int k = 0; k < ncomp; ++k) {
      dst[k] = 1.0 * src[k];
    }
  }
}

extern "C" void
gkyl_gk_copy_lower_z_ghost_to_all_z_cu(
  struct gkyl_array *arr_out, const struct gkyl_array *arr_in, int comp_in,
  const struct gkyl_range *local_r, const struct gkyl_range *lower_ghost_r
)
{
  gkyl_gk_copy_lower_z_ghost_to_all_z_ker<<<local_r->nblocks, local_r->nthreads, 0, gkyl_cu_active_stream()>>>(
    arr_out->on_dev, arr_in->on_dev, comp_in, *local_r, *lower_ghost_r
  );
}

// Same thread count as gkyl_mom_calc_gyrokinetic_1x2v, so that the per-thread
// partial sums and the CTA reduction tree (and hence the moments) are identical.
static constexpr int BS_THREADS = 256;

// 2-point Gauss-Legendre data of gkyl_proj_exp_on_basis (1x ser p1).
struct bs_proj_exp_quad {
  double weights[2];
  double basis_at_ords[2][2];
};

__global__ static void
__launch_bounds__(BS_THREADS) gkyl_gk_boltzmann_scaling_kinetic_1x2v_p1_ker(
  double mass, double q_over_m, double vdim_phys_inv, struct bs_proj_exp_quad pq,
  struct gkyl_range conf_r, struct gkyl_range phase_r, struct gkyl_range vel_r,
  struct gkyl_range lower_ghost_r, const struct gkyl_array *GKYL_RESTRICT vmap,
  const struct gkyl_array *GKYL_RESTRICT bmag, const struct gkyl_array *GKYL_RESTRICT jacobgeo,
  const struct gkyl_array *GKYL_RESTRICT phi_smooth,
  const struct gkyl_array *GKYL_RESTRICT sheath_vals, struct gkyl_array *GKYL_RESTRICT lte_moms_out,
  struct gkyl_array *GKYL_RESTRICT m0_ratio_out, struct gkyl_array *GKYL_RESTRICT boltz_dens_out,
  struct gkyl_array *GKYL_RESTRICT fin, double dx0, double dx1, double dx2
)
{
  constexpr int CDIM = 1, PDIM = 3;
  __shared__ double s_partial[(BS_THREADS / 32) * 6];
  __shared__ double s_total[6];
  __shared__ double s_ratio[2];

  const double dxv[3] = {dx0, dx1, dx2};
  int pidx[PDIM];

  const uint32_t vel_volume = (uint32_t)phase_r.iac[CDIM];
  warp_reduce_sub_range_inv_idx<PDIM>(&phase_r, blockIdx.x * vel_volume, pidx);
  // Fixed-dimension index arithmetic (gkyl_ridx1/2/3 = gkyl_range_idx for ndim 1/2/3):
  // the runtime-ndim loops of gkyl_range_contains_idx / gkyl_range_idx index pidx
  // dynamically and put it on the stack.
  if (pidx[0] < conf_r.lower[0] || pidx[0] > conf_r.upper[0]) {
    return;
  }
  const long cloc = gkyl_ridx1(conf_r, pidx[0]);
  const double *bmag_p = (const double *)gkyl_array_cfetch(bmag, cloc);

  // Phase 1: J*M0, J*M1, J*M2 as three independent per-thread sums (the three
  // separate gkyl_mom_calc_gyrokinetic_1x2v launches of gk_maxwellian_moments).
  double acc[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  for (uint32_t vlin = threadIdx.x; vlin < vel_volume; vlin += BS_THREADS) {
    warp_reduce_sub_range_inv_idx_trailing<CDIM, PDIM>(&phase_r, vlin, pidx);
    const double *vm = (const double *)gkyl_array_cfetch(vmap, gkyl_ridx2(vel_r, pidx[1], pidx[2]));
    const double *f =
      (const double *)gkyl_array_cfetch(fin, gkyl_ridx3(phase_r, pidx[0], pidx[1], pidx[2]));
    bs_1x2v_inl::mom_gyrokinetic_M0_1x2v_ser_p1(dxv, vm, mass, 0.0, bmag_p, 0, f, &acc[0]);
    bs_1x2v_inl::mom_gyrokinetic_M1_1x2v_ser_p1(dxv, vm, mass, 0.0, bmag_p, 0, f, &acc[2]);
    bs_1x2v_inl::mom_gyrokinetic_M2_1x2v_ser_p1(dxv, vm, mass, 0.0, bmag_p, 0, f, &acc[4]);
  }
  warp_reduce_cta_sum<BS_THREADS, 6, false>(acc, s_partial, s_total);

  // Phase 2: thread 0 computes the conf-space Boltzmann scaling ratio.
  if (threadIdx.x == 0) {
    const double jm0[2] = {s_total[0], s_total[1]};
    const double jm1[2] = {s_total[2], s_total[3]};
    double jm2[2] = {s_total[4], s_total[5]};

    // gk_max_moms_from_m0_m1 (divide_jacobgeo = false).
    double upar[2], upar_m1[2], t_over_m[2];
    bs_dg_div_1d_ser_p1(jm1, jm0, upar);
    bs_1x2v_inl::binop_mul_1d_ser_p1(upar, jm1, upar_m1);
    jm2[0] = jm2[0] + (-1.0) * upar_m1[0];
    jm2[1] = jm2[1] + (-1.0) * upar_m1[1];
    jm2[0] = vdim_phys_inv * jm2[0];
    jm2[1] = vdim_phys_inv * jm2[1];
    bs_dg_div_1d_ser_p1(jm2, jm0, t_over_m);

    // gk_species_scaling_boltzmann_density: n = (J*M0)/jacobgeo, stored in lte moms.
    const double *jgeo_p = (const double *)gkyl_array_cfetch(jacobgeo, cloc);
    double n_curr[2];
    bs_dg_div_1d_ser_p1(jm0, jgeo_p, n_curr);

    double *lte_p = (double *)gkyl_array_fetch(lte_moms_out, cloc);
    lte_p[0] = n_curr[0];
    lte_p[1] = n_curr[1];
    lte_p[2] = upar[0];
    lte_p[3] = upar[1];
    lte_p[4] = t_over_m[0];
    lte_p[5] = t_over_m[1];

    // Lower-z ghost sheath values: [0..1] = n_sheath, [2..3] = phi_sheath.
    long gloc = gkyl_ridx1(lower_ghost_r, lower_ghost_r.lower[0]);
    const double *sv_p = (const double *)gkyl_array_cfetch(sheath_vals, gloc);
    const double *phi_p = (const double *)gkyl_array_cfetch(phi_smooth, cloc);

    // (phi - phi_sheath) / (T/m).
    double dphi[2];
    dphi[0] = phi_p[0] + (-1.0) * sv_p[2];
    dphi[1] = phi_p[1] + (-1.0) * sv_p[3];
    double arg[2];
    bs_dg_div_1d_ser_p1(dphi, t_over_m, arg);

    // gkyl_proj_exp_on_basis_advance_cu_ker (alpha = 1, beta = -q/m).
    const double alpha = 1.0, beta = -q_over_m;
    double m0_boltz[2] = {0.0, 0.0};
    for (int n = 0; n < 2; ++n) {
      const double *b_ord = pq.basis_at_ords[n];
      double fIn_q = 0.;
      for (int k = 0; k < 2; ++k) {
        fIn_q += arg[k] * b_ord[k];
      }
      double fOut_o = alpha * exp(beta * fIn_q);
      double tmp = pq.weights[n] * fOut_o;
      for (int k = 0; k < 2; ++k) {
        m0_boltz[k] += tmp * b_ord[k];
      }
    }

    // n_sheath * exp(...).
    const double sheath_n[2] = {sv_p[0], sv_p[1]};
    double n_target[2];
    bs_1x2v_inl::binop_mul_1d_ser_p1(sheath_n, m0_boltz, n_target);

    if (boltz_dens_out) {
      double *bd_p = (double *)gkyl_array_fetch(boltz_dens_out, cloc);
      bd_p[0] = n_target[0];
      bd_p[1] = n_target[1];
    }

    double n_inv[2], m0ratio[2];
    ser_1x_p1_inv(n_curr, n_inv);
    bs_1x2v_inl::binop_mul_1d_ser_p1(n_inv, n_target, m0ratio);

    double *m0r_p = (double *)gkyl_array_fetch(m0_ratio_out, cloc);
    m0r_p[0] = m0ratio[0];
    m0r_p[1] = m0ratio[1];

    s_ratio[0] = m0ratio[0];
    s_ratio[1] = m0ratio[1];
  }
  __syncthreads();

  // Phase 3: fin = m0ratio * fin (binop_cross_mul_1x2v_gkhyb_p1, in place).
  const double ratio[2] = {s_ratio[0], s_ratio[1]};
  for (uint32_t vlin = threadIdx.x; vlin < vel_volume; vlin += BS_THREADS) {
    warp_reduce_sub_range_inv_idx_trailing<CDIM, PDIM>(&phase_r, vlin, pidx);
    double *f = (double *)gkyl_array_fetch(fin, gkyl_ridx3(phase_r, pidx[0], pidx[1], pidx[2]));
    bs_1x2v_inl::binop_cross_mul_1x2v_gkhyb_p1(ratio, f, f);
  }
}

extern "C" void
gkyl_gk_boltzmann_scaling_kinetic_1x2v_p1_cu(
  double mass, double q_over_m, double dvpar, double dmu, const struct gkyl_range *conf_r,
  const struct gkyl_range *phase_r, const struct gkyl_range *vel_r,
  const struct gkyl_range *lower_ghost_r, const struct gkyl_array *vmap,
  const struct gkyl_array *bmag, const struct gkyl_array *jacobgeo,
  const struct gkyl_array *phi_smooth, const struct gkyl_array *sheath_vals,
  struct gkyl_array *lte_moms_out, struct gkyl_array *m0_ratio_out,
  struct gkyl_array *boltz_dens_out, struct gkyl_array *fin
)
{
  if (phase_r->volume == 0) {
    return;
  }

  // Quadrature data exactly as init_quad_values (proj_exp_on_basis.c) builds it
  // for gkyl_proj_exp_on_basis_new(&conf_basis, poly_order + 1 = 2, ...).
  struct gkyl_basis cbasis;
  gkyl_cart_modal_serendip(&cbasis, 1, 1);
  struct bs_proj_exp_quad pq;
  for (int n = 0; n < 2; ++n) {
    double ord[1] = {gkyl_gauss_ordinates[2][n]};
    pq.weights[n] = 1.0;
    pq.weights[n] *= gkyl_gauss_weights[2][n];
    cbasis.eval(ord, pq.basis_at_ords[n]);
  }

  // dxv[0] (conf dx) is unused by the moment kernels.
  const double vdim_phys_inv = 1.0 / 3.0;
  const long nconf = phase_r->volume / phase_r->iac[1];
  struct gkyl_array *bd_cu = boltz_dens_out ? boltz_dens_out->on_dev : NULL;
  gkyl_gk_boltzmann_scaling_kinetic_1x2v_p1_ker<<<nconf, BS_THREADS, 0, gkyl_cu_active_stream()>>>(
    mass, q_over_m, vdim_phys_inv, pq, *conf_r, *phase_r, *vel_r, *lower_ghost_r, vmap->on_dev,
    bmag->on_dev, jacobgeo->on_dev, phi_smooth->on_dev, sheath_vals->on_dev, lte_moms_out->on_dev,
    m0_ratio_out->on_dev, bd_cu, fin->on_dev, 0.0, dvpar, dmu
  );
}
