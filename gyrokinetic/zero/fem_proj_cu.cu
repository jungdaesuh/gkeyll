extern "C" {
#include <gkyl_fem_proj_priv.h>
#include <gkyl_alloc.h>
#include <gkyl_array_ops.h>
}

__global__ static void
fem_proj_set_kernels(
  struct fem_proj_kernels *kernels, int ndim, int order, bool left, bool right, int periodic_mask,
  struct gkyl_fem_proj_bc bcs
)
{
  fem_proj_choose_kernels(ndim, order, left, right, periodic_mask, &bcs, kernels);
}

// Generic table-based dispatch (fallback for p2).
struct fem_proj_cu_tables {
  const struct fem_proj_kernels *kernels;

  __device__ void l2g(int upper_mask, const int *num_cells, const int *relative, long *global_idx)
    const
  {
    kernels->local_to_global[upper_mask](num_cells, relative, global_idx);
  }

  __device__ void src(
    int location, const double *weight, const double *input, const double *bc_values,
    const double *boundary_values, const long *global_idx, double *rhs
  ) const
  {
    kernels->src[location](weight, input, bc_values, boundary_values, global_idx, rhs);
  }

  __device__ void bias_src(int face, double value, const long *global_idx, double *rhs) const
  {
    kernels->bias_src[face](value, global_idx, rhs);
  }

  __device__ void sol(const double *nodal, double *out) const
  {
    kernels->sol(nodal, out);
  }
};

// Direct 1x ser p1 dispatch to avoid nvlink indirect-call stack inflation.
#define FEM_PROJ_SRC_1X_CASES(wt)                                                                  \
  case 0:                                                                                          \
    fem_proj_1x_ser_p1_src_##wt##_inx(weight, input, bc_values, boundary_values, global_idx, rhs); \
    return;                                                                                        \
  case 1:                                                                                          \
    fem_proj_1x_ser_p1_src_##wt##_lox_dirichletx(                                                  \
      weight, input, bc_values, boundary_values, global_idx, rhs                                   \
    );                                                                                             \
    return;                                                                                        \
  case 2:                                                                                          \
    fem_proj_1x_ser_p1_src_##wt##_lox_dirichletvarx(                                               \
      weight, input, bc_values, boundary_values, global_idx, rhs                                   \
    );                                                                                             \
    return;                                                                                        \
  case 3:                                                                                          \
    fem_proj_1x_ser_p1_src_##wt##_upx_dirichletx(                                                  \
      weight, input, bc_values, boundary_values, global_idx, rhs                                   \
    );                                                                                             \
    return;                                                                                        \
  case 4:                                                                                          \
    fem_proj_1x_ser_p1_src_##wt##_lox_dirichletx_upx_dirichletx(                                   \
      weight, input, bc_values, boundary_values, global_idx, rhs                                   \
    );                                                                                             \
    return;                                                                                        \
  case 5:                                                                                          \
    fem_proj_1x_ser_p1_src_##wt##_lox_dirichletvarx_upx_dirichletx(                                \
      weight, input, bc_values, boundary_values, global_idx, rhs                                   \
    );                                                                                             \
    return;                                                                                        \
  case 6:                                                                                          \
    fem_proj_1x_ser_p1_src_##wt##_upx_dirichletvarx(                                               \
      weight, input, bc_values, boundary_values, global_idx, rhs                                   \
    );                                                                                             \
    return;                                                                                        \
  case 7:                                                                                          \
    fem_proj_1x_ser_p1_src_##wt##_lox_dirichletx_upx_dirichletvarx(                                \
      weight, input, bc_values, boundary_values, global_idx, rhs                                   \
    );                                                                                             \
    return;                                                                                        \
  case 8:                                                                                          \
    fem_proj_1x_ser_p1_src_##wt##_lox_dirichletvarx_upx_dirichletvarx(                             \
      weight, input, bc_values, boundary_values, global_idx, rhs                                   \
    );                                                                                             \
    return;

template <bool WEIGHTED> struct fem_proj_cu_1x_ser_p1 {
  int periodic_mask;
  int src_code[4];

  __device__ void l2g(int upper_mask, const int *num_cells, const int *relative, long *global_idx)
    const
  {
    if (periodic_mask) {
      if (upper_mask == 0) {
        fem_proj_1x_ser_p1_local_to_global_inx_periodicx(num_cells, relative, global_idx);
      } else {
        fem_proj_1x_ser_p1_local_to_global_upx_periodicx(num_cells, relative, global_idx);
      }
    } else {
      if (upper_mask == 0) {
        fem_proj_1x_ser_p1_local_to_global_inx_nonperiodicx(num_cells, relative, global_idx);
      } else {
        fem_proj_1x_ser_p1_local_to_global_upx_nonperiodicx(num_cells, relative, global_idx);
      }
    }
  }

  __device__ void src(
    int location, const double *weight, const double *input, const double *bc_values,
    const double *boundary_values, const long *global_idx, double *rhs
  ) const
  {
    if (WEIGHTED) {
      switch (src_code[location]) {
        FEM_PROJ_SRC_1X_CASES(weighted)
      }
    } else {
      switch (src_code[location]) {
        FEM_PROJ_SRC_1X_CASES(noweight)
      }
    }
  }

  __device__ void bias_src(int face, double value, const long *global_idx, double *rhs) const
  {
    if (face == 0) {
      fem_proj_1x_ser_p1_bias_src_lox_dirichletx(value, global_idx, rhs);
    } else {
      fem_proj_1x_ser_p1_bias_src_upx_dirichletx(value, global_idx, rhs);
    }
  }

  __device__ void sol(const double *nodal, double *out) const
  {
    fem_proj_1x_ser_p1_sol(nodal, out);
  }
};

// Direct 2x ser p1 dispatch to avoid nvlink indirect-call stack inflation.
#define FEM_PROJ_L2G_2X_CASES(pmask, xbc, ybc)                                                     \
  case 4 * (pmask) + 0:                                                                            \
    fem_proj_2x_ser_p1_local_to_global_inx_##xbc##x_iny_##ybc##y(num_cells, relative, global_idx); \
    return;                                                                                        \
  case 4 * (pmask) + 1:                                                                            \
    fem_proj_2x_ser_p1_local_to_global_upx_##xbc##x_iny_##ybc##y(num_cells, relative, global_idx); \
    return;                                                                                        \
  case 4 * (pmask) + 2:                                                                            \
    fem_proj_2x_ser_p1_local_to_global_inx_##xbc##x_upy_##ybc##y(num_cells, relative, global_idx); \
    return;                                                                                        \
  case 4 * (pmask) + 3:                                                                            \
    fem_proj_2x_ser_p1_local_to_global_upx_##xbc##x_upy_##ybc##y(num_cells, relative, global_idx); \
    return;

#define FEM_PROJ_SRC_2X_ROW(wt, yid, ytag)                                    \
  case 9 * (yid) + 0:                                                         \
    fem_proj_2x_ser_p1_src_##wt##_inx_##ytag(                                 \
      weight, input, bc_values, boundary_values, global_idx, rhs              \
    );                                                                        \
    return;                                                                   \
  case 9 * (yid) + 1:                                                         \
    fem_proj_2x_ser_p1_src_##wt##_lox_dirichletx_##ytag(                      \
      weight, input, bc_values, boundary_values, global_idx, rhs              \
    );                                                                        \
    return;                                                                   \
  case 9 * (yid) + 2:                                                         \
    fem_proj_2x_ser_p1_src_##wt##_lox_dirichletvarx_##ytag(                   \
      weight, input, bc_values, boundary_values, global_idx, rhs              \
    );                                                                        \
    return;                                                                   \
  case 9 * (yid) + 3:                                                         \
    fem_proj_2x_ser_p1_src_##wt##_upx_dirichletx_##ytag(                      \
      weight, input, bc_values, boundary_values, global_idx, rhs              \
    );                                                                        \
    return;                                                                   \
  case 9 * (yid) + 4:                                                         \
    fem_proj_2x_ser_p1_src_##wt##_lox_dirichletx_upx_dirichletx_##ytag(       \
      weight, input, bc_values, boundary_values, global_idx, rhs              \
    );                                                                        \
    return;                                                                   \
  case 9 * (yid) + 5:                                                         \
    fem_proj_2x_ser_p1_src_##wt##_lox_dirichletvarx_upx_dirichletx_##ytag(    \
      weight, input, bc_values, boundary_values, global_idx, rhs              \
    );                                                                        \
    return;                                                                   \
  case 9 * (yid) + 6:                                                         \
    fem_proj_2x_ser_p1_src_##wt##_upx_dirichletvarx_##ytag(                   \
      weight, input, bc_values, boundary_values, global_idx, rhs              \
    );                                                                        \
    return;                                                                   \
  case 9 * (yid) + 7:                                                         \
    fem_proj_2x_ser_p1_src_##wt##_lox_dirichletx_upx_dirichletvarx_##ytag(    \
      weight, input, bc_values, boundary_values, global_idx, rhs              \
    );                                                                        \
    return;                                                                   \
  case 9 * (yid) + 8:                                                         \
    fem_proj_2x_ser_p1_src_##wt##_lox_dirichletvarx_upx_dirichletvarx_##ytag( \
      weight, input, bc_values, boundary_values, global_idx, rhs              \
    );                                                                        \
    return;

#define FEM_PROJ_SRC_2X_ALL(wt)                                \
  FEM_PROJ_SRC_2X_ROW(wt, 0, iny)                              \
  FEM_PROJ_SRC_2X_ROW(wt, 1, loy_dirichlety)                   \
  FEM_PROJ_SRC_2X_ROW(wt, 2, loy_dirichletvary)                \
  FEM_PROJ_SRC_2X_ROW(wt, 3, upy_dirichlety)                   \
  FEM_PROJ_SRC_2X_ROW(wt, 4, loy_dirichlety_upy_dirichlety)    \
  FEM_PROJ_SRC_2X_ROW(wt, 5, loy_dirichletvary_upy_dirichlety) \
  FEM_PROJ_SRC_2X_ROW(wt, 6, upy_dirichletvary)                \
  FEM_PROJ_SRC_2X_ROW(wt, 7, loy_dirichlety_upy_dirichletvary) \
  FEM_PROJ_SRC_2X_ROW(wt, 8, loy_dirichletvary_upy_dirichletvary)

template <bool WEIGHTED> struct fem_proj_cu_2x_ser_p1 {
  int periodic_mask;
  int src_code[16];

  __device__ void l2g(int upper_mask, const int *num_cells, const int *relative, long *global_idx)
    const
  {
    switch (4 * periodic_mask + upper_mask) {
      FEM_PROJ_L2G_2X_CASES(0, nonperiodic, nonperiodic)
      FEM_PROJ_L2G_2X_CASES(1, periodic, nonperiodic)
      FEM_PROJ_L2G_2X_CASES(2, nonperiodic, periodic)
      FEM_PROJ_L2G_2X_CASES(3, periodic, periodic)
    }
  }

  __device__ void src(
    int location, const double *weight, const double *input, const double *bc_values,
    const double *boundary_values, const long *global_idx, double *rhs
  ) const
  {
    if (WEIGHTED) {
      switch (src_code[location]) {
        FEM_PROJ_SRC_2X_ALL(weighted)
      }
    } else {
      switch (src_code[location]) {
        FEM_PROJ_SRC_2X_ALL(noweight)
      }
    }
  }

  __device__ void bias_src(int face, double value, const long *global_idx, double *rhs) const
  {
    switch (face) {
      case 0:
        fem_proj_2x_ser_p1_bias_src_lox_dirichletx_iny(value, global_idx, rhs);
        return;
      case 1:
        fem_proj_2x_ser_p1_bias_src_upx_dirichletx_iny(value, global_idx, rhs);
        return;
      case 2:
        fem_proj_2x_ser_p1_bias_src_inx_loy_dirichlety(value, global_idx, rhs);
        return;
      case 3:
        fem_proj_2x_ser_p1_bias_src_inx_upy_dirichlety(value, global_idx, rhs);
        return;
    }
  }

  __device__ void sol(const double *nodal, double *out) const
  {
    fem_proj_2x_ser_p1_sol(nodal, out);
  }
};

#undef FEM_PROJ_SRC_2X_ALL
#undef FEM_PROJ_SRC_2X_ROW
#undef FEM_PROJ_L2G_2X_CASES
#undef FEM_PROJ_SRC_1X_CASES

template <class STENCILS>
__device__ static inline void
fem_proj_global_indices_cu(
  const STENCILS &stencils, const struct gkyl_range *range, const int *num_cells, const int *idx,
  long *global_idx
)
{
  int relative[GKYL_MAX_CDIM], upper_mask = 0;
  for (int d = 0; d < range->ndim; d++) {
    relative[d] = idx[d] - range->lower[d];
    upper_mask |= (relative[d] == num_cells[d] - 1) << d;
  }
  stencils.l2g(upper_mask, num_cells, relative, global_idx);
}

template <class STENCILS>
__global__ static void
fem_proj_load_kernel(
  struct gkyl_range range, const STENCILS stencils, const struct gkyl_array *weight,
  const struct gkyl_array *input, const double *bc_values, const struct gkyl_array *boundary_values,
  double *rhs
)
{
  int num_cells[GKYL_MAX_CDIM];
  for (int d = 0; d < range.ndim; d++) {
    num_cells[d] = range.upper[d] - range.lower[d] + 1;
  }

  for (long cell = (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x; cell < range.volume;
       cell += (unsigned long)blockDim.x * (unsigned long)gridDim.x) {
    int idx[GKYL_MAX_CDIM];
    gkyl_sub_range_inv_idx(&range, cell, idx);

    long loc = gkyl_range_idx(&range, idx);

    long global_idx[FEM_PROJ_MAX_NODES];
    fem_proj_global_indices_cu(stencils, &range, num_cells, idx, global_idx);

    int location = fem_proj_cell_location(&range, idx);
    stencils.src(
      location, weight ? (const double *)gkyl_array_cfetch(weight, loc) : NULL,
      (const double *)gkyl_array_cfetch(input, loc), bc_values,
      boundary_values ? (const double *)gkyl_array_cfetch(boundary_values, loc) : NULL, global_idx,
      rhs
    );
  }
}

// Separate launch ensures that no volume additions follow bias assignments.
template <class STENCILS>
__global__ static void
fem_proj_bias_kernel(
  struct gkyl_range range, const STENCILS stencils, int num_bias_face,
  const struct fem_proj_bias_face *bias_faces, double *rhs
)
{
  int num_cells[GKYL_MAX_CDIM];
  for (int d = 0; d < range.ndim; d++) {
    num_cells[d] = range.upper[d] - range.lower[d] + 1;
  }
  for (int b = 0; b < num_bias_face; b++) {
    const struct fem_proj_bias_face *bias = &bias_faces[b];
    for (long cell = (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x; cell < bias->range.volume;
         cell += (unsigned long)blockDim.x * (unsigned long)gridDim.x) {
      int idx[GKYL_MAX_CDIM];
      gkyl_sub_range_inv_idx(&bias->range, cell, idx);
      long global_idx[FEM_PROJ_MAX_NODES];
      fem_proj_global_indices_cu(stencils, &range, num_cells, idx, global_idx);
      stencils.bias_src(bias->face, bias->value, global_idx, rhs);
    }
  }
}

template <class STENCILS>
__global__ static void
fem_proj_solution_kernel(
  struct gkyl_range range, const STENCILS stencils, const double *solution, struct gkyl_array *out,
  int nb
)
{
  int num_cells[GKYL_MAX_CDIM];
  for (int d = 0; d < range.ndim; d++) {
    num_cells[d] = range.upper[d] - range.lower[d] + 1;
  }

  for (long cell = (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x; cell < range.volume;
       cell += (unsigned long)blockDim.x * (unsigned long)gridDim.x) {
    int idx[GKYL_MAX_CDIM];
    gkyl_sub_range_inv_idx(&range, cell, idx);

    long loc = gkyl_range_idx(&range, idx);

    long global_idx[FEM_PROJ_MAX_NODES];
    fem_proj_global_indices_cu(stencils, &range, num_cells, idx, global_idx);

    double nodal[FEM_PROJ_MAX_NODES];
    for (int n = 0; n < nb; n++) {
      nodal[n] = solution[global_idx[n]];
    }
    stencils.sol(nodal, (double *)gkyl_array_fetch(out, loc));
  }
}

static void
fem_proj_load_cu_tables(
  struct gkyl_fem_proj *up, const struct gkyl_array *rhs, const struct gkyl_array *boundary_values,
  double *load
)
{
  fem_proj_load_kernel<<<up->range.nblocks, up->range.nthreads, 0, gkyl_cu_active_stream()>>>(
    up->range, fem_proj_cu_tables{up->kernels_cu},
    up->weight_right ? up->weight_right->on_dev : NULL, rhs->on_dev, up->bc_values_cu,
    up->varying ? boundary_values->on_dev : NULL, load
  );
}

static void
fem_proj_bias_cu_tables(struct gkyl_fem_proj *up, double *rhs)
{
  fem_proj_bias_kernel<<<up->num_bias_blocks, up->range.nthreads, 0, gkyl_cu_active_stream()>>>(
    up->range, fem_proj_cu_tables{up->kernels_cu}, up->num_bias_face, up->bias_faces_cu, rhs
  );
}

static void
fem_proj_solution_cu_tables(struct gkyl_fem_proj *up, const double *sol, struct gkyl_array *out)
{
  fem_proj_solution_kernel<<<up->range.nblocks, up->range.nthreads, 0, gkyl_cu_active_stream()>>>(
    up->range, fem_proj_cu_tables{up->kernels_cu}, sol, out->on_dev, up->basis.num_basis
  );
}

template <bool WEIGHTED>
static fem_proj_cu_1x_ser_p1<WEIGHTED>
fem_proj_make_1x_ser_p1(const struct gkyl_fem_proj *up)
{
  fem_proj_cu_1x_ser_p1<WEIGHTED> s = {up->periodic_mask, {0}};
  for (int i = 0; i < 4; i++) {
    s.src_code[i] = up->src_code_cu[i];
  }
  return s;
}

template <bool WEIGHTED>
static void
fem_proj_load_cu_1x_ser_p1(
  struct gkyl_fem_proj *up, const struct gkyl_array *rhs, const struct gkyl_array *boundary_values,
  double *load
)
{
  fem_proj_load_kernel<<<up->range.nblocks, up->range.nthreads, 0, gkyl_cu_active_stream()>>>(
    up->range, fem_proj_make_1x_ser_p1<WEIGHTED>(up),
    up->weight_right ? up->weight_right->on_dev : NULL, rhs->on_dev, up->bc_values_cu,
    up->varying ? boundary_values->on_dev : NULL, load
  );
}

static void
fem_proj_bias_cu_1x_ser_p1(struct gkyl_fem_proj *up, double *rhs)
{
  fem_proj_bias_kernel<<<up->num_bias_blocks, up->range.nthreads, 0, gkyl_cu_active_stream()>>>(
    up->range, fem_proj_make_1x_ser_p1<false>(up), up->num_bias_face, up->bias_faces_cu, rhs
  );
}

static void
fem_proj_solution_cu_1x_ser_p1(struct gkyl_fem_proj *up, const double *sol, struct gkyl_array *out)
{
  fem_proj_solution_kernel<<<up->range.nblocks, up->range.nthreads, 0, gkyl_cu_active_stream()>>>(
    up->range, fem_proj_make_1x_ser_p1<false>(up), sol, out->on_dev, up->basis.num_basis
  );
}

template <bool WEIGHTED>
static fem_proj_cu_2x_ser_p1<WEIGHTED>
fem_proj_make_2x_ser_p1(const struct gkyl_fem_proj *up)
{
  fem_proj_cu_2x_ser_p1<WEIGHTED> s = {up->periodic_mask, {0}};
  for (int i = 0; i < 16; i++) {
    s.src_code[i] = up->src_code_cu[i];
  }
  return s;
}

template <bool WEIGHTED>
static void
fem_proj_load_cu_2x_ser_p1(
  struct gkyl_fem_proj *up, const struct gkyl_array *rhs, const struct gkyl_array *boundary_values,
  double *load
)
{
  fem_proj_load_kernel<<<up->range.nblocks, up->range.nthreads, 0, gkyl_cu_active_stream()>>>(
    up->range, fem_proj_make_2x_ser_p1<WEIGHTED>(up),
    up->weight_right ? up->weight_right->on_dev : NULL, rhs->on_dev, up->bc_values_cu,
    up->varying ? boundary_values->on_dev : NULL, load
  );
}

static void
fem_proj_bias_cu_2x_ser_p1(struct gkyl_fem_proj *up, double *rhs)
{
  fem_proj_bias_kernel<<<up->num_bias_blocks, up->range.nthreads, 0, gkyl_cu_active_stream()>>>(
    up->range, fem_proj_make_2x_ser_p1<false>(up), up->num_bias_face, up->bias_faces_cu, rhs
  );
}

static void
fem_proj_solution_cu_2x_ser_p1(struct gkyl_fem_proj *up, const double *sol, struct gkyl_array *out)
{
  fem_proj_solution_kernel<<<up->range.nblocks, up->range.nthreads, 0, gkyl_cu_active_stream()>>>(
    up->range, fem_proj_make_2x_ser_p1<false>(up), sol, out->on_dev, up->basis.num_basis
  );
}

static void
fem_proj_load_cu_fast(
  struct gkyl_fem_proj *up, const struct gkyl_array *rhs,
  const struct gkyl_array *boundary_values, double *load
)
{
  fem_proj_load_fast_cu(
    &up->range, up->grid.ndim, up->periodic_mask, up->src_code_cu,
    up->weight_right ? up->weight_right->on_dev : NULL, rhs->on_dev, up->bc_values_cu,
    up->varying ? boundary_values->on_dev : NULL, load
  );
}

static void
fem_proj_bias_cu_fast(struct gkyl_fem_proj *up, double *rhs)
{
  fem_proj_bias_fast_cu(
    &up->range, up->grid.ndim, up->periodic_mask, up->src_code_cu, up->bias_faces_cu,
    up->num_bias_face, rhs, up->num_bias_blocks, up->range.nthreads
  );
}

static void
fem_proj_solution_cu_fast(struct gkyl_fem_proj *up, const double *sol, struct gkyl_array *out)
{
  fem_proj_solution_fast_cu(
    &up->range, up->grid.ndim, up->periodic_mask, up->src_code_cu, sol, out
  );
}

void
fem_proj_init_cu(struct gkyl_fem_proj *up)
{
  if (up->num_bias_face) {
    for (int b = 0; b < up->num_bias_face; b++) {
      up->num_bias_blocks = GKYL_MAX2(up->num_bias_blocks, up->bias_faces[b].range.nblocks);
    }
    size_t size = up->num_bias_face * sizeof(*up->bias_faces);
    up->bias_faces_cu = (struct fem_proj_bias_face *)gkyl_cu_malloc(size);
    gkyl_cu_memcpy(up->bias_faces_cu, up->bias_faces, size, GKYL_CU_MEMCPY_H2D);
  }
  up->bc_values_cu = (double *)gkyl_cu_malloc(sizeof(up->bc_values));
  gkyl_cu_memcpy(up->bc_values_cu, up->bc_values, sizeof(up->bc_values), GKYL_CU_MEMCPY_H2D);

  up->kernels_cu = NULL;

  int dim = up->grid.ndim;
  for (int location = 0; location < (1 << (2 * dim)); location++) {
    int src_code = 0, src_stride = 1;
    for (int d = 0; d < dim; d++) {
      int position = (location >> (2 * d)) & 3;
      for (int side = 0; side < 2; side++) {
        int type = side ? up->bcs.up_type[d] : up->bcs.lo_type[d];
        bool active = position & (1 << side);
        int face_type = active && type == GKYL_FEM_PROJ_DIRICHLET         ? 1 :
                        active && type == GKYL_FEM_PROJ_DIRICHLET_VARYING ? 2 :
                                                                            0;
        src_code += face_type * src_stride;
        src_stride *= 3;
      }
    }
    up->src_code_cu[location] = src_code;
  }

  if (up->basis.poly_order == 1 && up->basis.b_type == GKYL_BASIS_MODAL_SERENDIPITY && dim == 1) {
    up->load_cu = fem_proj_load_cu_fast;
    up->bias_cu = fem_proj_bias_cu_fast;
    up->solution_cu = fem_proj_solution_cu_fast;
  } else if (up->basis.poly_order == 1 && up->basis.b_type == GKYL_BASIS_MODAL_SERENDIPITY &&
             dim == 2) {
    up->load_cu = fem_proj_load_cu_fast;
    up->bias_cu = fem_proj_bias_cu_fast;
    up->solution_cu = fem_proj_solution_cu_fast;
  } else {
    up->kernels_cu = (struct fem_proj_kernels *)gkyl_cu_malloc(sizeof(*up->kernels_cu));
    fem_proj_set_kernels<<<1, 1>>>(
      up->kernels_cu, up->grid.ndim, up->basis.poly_order, up->weight_left != NULL,
      up->weight_right != NULL, up->periodic_mask, up->bcs
    );
    up->load_cu = fem_proj_load_cu_tables;
    up->bias_cu = fem_proj_bias_cu_tables;
    up->solution_cu = fem_proj_solution_cu_tables;
  }
}

void
fem_proj_bias_src_cu(struct gkyl_fem_proj *up, double *rhs)
{
  up->bias_cu(up, rhs);
}

void
fem_proj_set_rhs_cu(
  struct gkyl_fem_proj *up, const struct gkyl_array *rhs, const struct gkyl_array *boundary_values
)
{
  gkyl_culinsolver_clear_rhs(up->prob_cu, 0.0);
  double *load = gkyl_culinsolver_get_rhs_ptr(up->prob_cu, 0);
  up->load_cu(up, rhs, boundary_values, load);
  up->bias_src(up, load);
}

void
fem_proj_solve_cu(struct gkyl_fem_proj *up, struct gkyl_array *out)
{
  gkyl_culinsolver_solve(up->prob_cu);
  up->solution_cu(up, gkyl_culinsolver_get_sol_ptr(up->prob_cu, 0), out);
}
