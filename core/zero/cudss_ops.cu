#ifdef GKYL_HAVE_CUDSS

#include <cudss.h>
#include <limits.h>

// The solves run as uniform batches (CUDSS_CONFIG_UBATCH_SIZE), added in cuDSS 0.6.0.
#if CUDSS_VERSION < 600
#error "Gkeyll needs cuDSS 0.6.0 or later (uniform batches, CUDSS_CONFIG_UBATCH_SIZE)."
#endif

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_cu_capture_check.h>
#include <gkyl_mat_triples.h>
#include <gkyl_array_ops.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
#include <gkyl_culinsolver_ops.h>
}

#define checkCUDSS(call, status, msg)                                                            \
  do {                                                                                           \
    status = call;                                                                               \
    if (status != CUDSS_STATUS_SUCCESS) {                                                        \
      fprintf(                                                                                   \
        stderr,                                                                                  \
        "Example FAILED: CUDSS call ended unsuccessfully with status = %d, details: " #msg "\n", \
        status                                                                                   \
      );                                                                                         \
      exit(EXIT_FAILURE);                                                                        \
    }                                                                                            \
  } while (0);

// Point cuDSS's LHS matrix object at the nonzeros of every system, given the nonzeros of every
// problem (prob_values, on the device).
typedef void (*cudss_ops_set_sys_values_t)(struct gkyl_culinsolver_prob *prob, double *prob_values);

struct gkyl_culinsolver_prob {
  double *rhs_ho, *rhs_cu; // right-hand side vector.
  double *x_ho, *x_cu; // solution vector.
  int nprob; // number of problems to solve.
  int mrow, ncol; // A is a mrow x ncol matrix.
  int nnz; // number of non-zero entries in A.
  int nrhs; // number of columns in B (B is an mrow x nrhs matrix).

  // cuDSS factors and solves all problems in one call, as a uniform batch of nsys = nprob*nrhs
  // systems that share A's sparsity pattern, one per RHS column: system i*nrhs+j is column j of
  // problem i, so the systems' RHS and solution vectors are the problems' columns in their
  // existing (column-major) layout, and problem i's nonzeros are replicated into its nrhs systems.
  int nsys; // number of systems.

  cudaStream_t stream; // CUDA stream cuDSS runs on.
  cudssHandle_t handle; // cuDSS handle.
  cudssConfig_t solverConfig;
  cudssData_t solverData;

  cudssMatrix_t A; // cuDSS object holding the LHS matrices of all systems.
  cudssMatrix_t x, b; // cuDSS objects holding the unknowns and RHS vectors of all systems.

  // Arrays used to populate the LHS matrix in CSR format.
  double *csr_val_ho; // Nonzeros of the nprob problems (host).
  double *csr_val_cu; // Nonzeros of the nprob problems (device).
  double *csr_val_sys_cu; // Nonzeros of the nsys systems (device); csr_val_cu if nrhs = 1.
  int *csr_rowptr_cu, *csr_colind_cu;
  cudss_ops_set_sys_values_t set_sys_values;
};

// Copy the nonzeros of every problem to each of its nrhs systems.
__global__ static void
cudss_ops_replicate_values_cu_ker(
  long nnz, long nrhs, long nsys_nnz, const double *prob_values, double *sys_values
)
{
  for (long linc = threadIdx.x + blockIdx.x * (long)blockDim.x; linc < nsys_nnz;
       linc += blockDim.x * (long)gridDim.x) {
    long sys = linc / nnz;
    sys_values[linc] = prob_values[(sys / nrhs) * nnz + (linc - sys * nnz)];
  }
}

// One system per problem: the problems' nonzeros are the systems' nonzeros.
static void
cudss_ops_set_sys_values_same(struct gkyl_culinsolver_prob *prob, double *prob_values)
{
  cudssStatus_t status = CUDSS_STATUS_SUCCESS;
  checkCUDSS(
    cudssMatrixSetValues(prob->A, prob_values), status, "cudssMatrixSetValues for resetting A."
  );
}

// Several systems per problem: replicate each problem's nonzeros into its systems.
static void
cudss_ops_set_sys_values_replicate(struct gkyl_culinsolver_prob *prob, double *prob_values)
{
  long nsys_nnz = (long)prob->nsys * (long)prob->nnz;
  int nthreads = 256;
  int nblocks = gkyl_cu_nblocks_capped(nsys_nnz, nthreads, 65535);
  if (nblocks > 0) {
    cudaStream_t act = gkyl_cu_active_stream();
    cudaStream_t eff = act ? act : prob->stream;
    cudss_ops_replicate_values_cu_ker<<<nblocks, nthreads, 0, eff>>>(
      prob->nnz, prob->nrhs, nsys_nnz, prob_values, prob->csr_val_sys_cu
    );
    if (!act) {
      gkyl_cu_check_capture(cudaGetLastError());
    }
  }

  cudssStatus_t status = CUDSS_STATUS_SUCCESS;
  checkCUDSS(
    cudssMatrixSetValues(prob->A, prob->csr_val_sys_cu), status,
    "cudssMatrixSetValues for resetting A."
  );
}

// Set the systems' nonzeros from the problems' nonzeros and factorize.
static void
cudss_ops_factorize(struct gkyl_culinsolver_prob *prob, double *prob_values)
{
  if (gkyl_cu_capture_active()) {
    gkyl_cu_capture_abort_mark();
    return;
  }
  prob->set_sys_values(prob, prob_values);

  cudssStatus_t status = CUDSS_STATUS_SUCCESS;
  checkCUDSS(
    cudssExecute(
      prob->handle, CUDSS_PHASE_FACTORIZATION, prob->solverConfig, prob->solverData, prob->A,
      prob->x, prob->b
    ),
    status, "cudssExecute for factor"
  );
}

gkyl_culinsolver_prob *
gkyl_culinsolver_prob_new(int nprob, int mrow, int ncol, int nrhs)
{
  assert(nprob > 0 && mrow > 0 && ncol > 0 && nrhs > 0);
  size_t nsys_sz = (size_t)nprob * (size_t)nrhs;
  assert(nsys_sz <= (size_t)INT_MAX);

  struct gkyl_culinsolver_prob *prob = (struct gkyl_culinsolver_prob *)gkyl_malloc(sizeof(*prob));

  prob->nprob = nprob;
  prob->mrow = mrow;
  prob->ncol = ncol;
  prob->nrhs = nrhs;
  prob->nsys = (int)nsys_sz;

  size_t total_rhs = nsys_sz * (size_t)mrow;
  size_t rhs_bytes = total_rhs * sizeof(double);
  prob->rhs_ho = (double *)gkyl_malloc(rhs_bytes);
  prob->rhs_cu = (double *)gkyl_cu_malloc(rhs_bytes);
  prob->x_ho = (double *)gkyl_malloc(rhs_bytes);
  prob->x_cu = (double *)gkyl_cu_malloc(rhs_bytes);

  cudssStatus_t status = CUDSS_STATUS_SUCCESS;

  /* Create a CUDA stream */
  prob->stream = NULL;
  gkyl_cu_check_capture(cudaStreamCreate(&prob->stream));

  /* Creating the cuDSS library handle */
  checkCUDSS(cudssCreate(&prob->handle), status, "cudssCreate");

  /* (optional) Setting the custom stream for the library handle */
  checkCUDSS(cudssSetStream(prob->handle, prob->stream), status, "cudssSetStream");

  /* Creating cuDSS solver configuration and data objects */
  checkCUDSS(cudssConfigCreate(&prob->solverConfig), status, "cudssConfigCreate");
  checkCUDSS(cudssDataCreate(prob->handle, &prob->solverData), status, "cudssDataCreate");
  if (prob->nsys > 1) {
    // Factorize and solve all systems at once (must be set before the analysis).
    int ubatch_size = prob->nsys;
    checkCUDSS(
      cudssConfigSet(
        prob->solverConfig, CUDSS_CONFIG_UBATCH_SIZE, &ubatch_size, sizeof(ubatch_size)
      ),
      status, "cudssConfigSet for CUDSS_CONFIG_UBATCH_SIZE"
    );
  }

  /* Create matrix objects for the right-hand side b and solution x (as dense matrices). */
  int64_t mrow_64 = mrow, ncol_64 = ncol;
  int ldb = ncol_64, ldx = mrow_64;
  for (size_t i = 0; i < total_rhs; i++) {
    prob->rhs_ho[i] = 1.0;
  }
  gkyl_cu_memcpy(prob->rhs_cu, prob->rhs_ho, rhs_bytes, GKYL_CU_MEMCPY_H2D);
  gkyl_cu_memcpy(prob->x_cu, prob->rhs_ho, rhs_bytes, GKYL_CU_MEMCPY_H2D);

  checkCUDSS(
    cudssMatrixCreateDn(&prob->b, ncol_64, 1, ldb, prob->rhs_cu, CUDA_R_64F, CUDSS_LAYOUT_COL_MAJOR),
    status, "cudssMatrixCreateDn for b"
  );
  checkCUDSS(
    cudssMatrixCreateDn(&prob->x, mrow_64, 1, ldx, prob->x_cu, CUDA_R_64F, CUDSS_LAYOUT_COL_MAJOR),
    status, "cudssMatrixCreateDn for x"
  );

  prob->set_sys_values = nrhs == 1 ? cudss_ops_set_sys_values_same :
                                     cudss_ops_set_sys_values_replicate;

  return prob;
}

void
gkyl_culinsolver_amat_from_triples(struct gkyl_culinsolver_prob *prob, struct gkyl_mat_triples **tri)
{
  prob->nnz = gkyl_mat_triples_size(tri[0]);
  for (size_t k = 0; k < prob->nprob; k++) {
    assert(
      gkyl_mat_triples_size(tri[k]) == prob->nnz
    ); // No. of nonzeros must be the same for every problem.
    assert(gkyl_mat_triples_is_rowmaj(tri[k])); // Triples must be in rowmaj order for cusolver.
  }

  // Convert triples to CSR arrays on device.
  // Use CSR format
  size_t csr_val_bytes = (size_t)prob->nprob * (size_t)prob->nnz * sizeof(double);
  prob->csr_val_ho =
    (double *)gkyl_malloc(csr_val_bytes); // non-zero matrix elements.
  int *csr_colind = (int *)gkyl_malloc(sizeof(int) * (size_t)prob->nnz); // col index of entries in csrvalA.
  int *csr_rowptr = (int *)gkyl_malloc(
    sizeof(int) * ((size_t)prob->mrow + 1)
  ); // 1st entry of each row as index in csrvalA.

  bool *csr_rowptr_assigned = (bool *)gkyl_malloc(sizeof(bool) * prob->mrow);
  for (size_t i = 0; i < prob->mrow; i++) {
    csr_rowptr_assigned[i] = false;
  }

  // Sorted (row-major order) keys (linear indices to flattened matrix).
  for (size_t k = 0; k < prob->nprob; k++) {
    gkyl_mat_triples_iter *iter = gkyl_mat_triples_iter_new(tri[k]);
    for (size_t i = 0; i < prob->nnz; ++i) {
      gkyl_mat_triples_iter_next(iter); // bump iterator.
      struct gkyl_mtriple mt = gkyl_mat_triples_iter_at(iter);
      size_t idx[2] = {mt.row, mt.col};

      prob->csr_val_ho[k * prob->nnz + i] = mt.val;
      if (k == 0) {
        csr_colind[i] = idx[1];
        if (!csr_rowptr_assigned[idx[0]]) {
          csr_rowptr[idx[0]] = i;
          csr_rowptr_assigned[idx[0]] = true;
        }
      }
    }
    gkyl_mat_triples_iter_release(iter);
  }
  csr_rowptr[prob->mrow] = prob->nnz;
  gkyl_free(csr_rowptr_assigned);

  // Copy arrays to device.
  prob->csr_val_cu =
    (double *)gkyl_cu_malloc(csr_val_bytes); // Non-zero matrix elements.
  prob->csr_val_sys_cu = prob->nrhs == 1 ?
                           prob->csr_val_cu :
                           (double *)gkyl_cu_malloc((size_t)prob->nsys * (size_t)prob->nnz * sizeof(double));
  prob->csr_colind_cu =
    (int *)gkyl_cu_malloc(sizeof(int) * (size_t)prob->nnz); // Col index of entries in csrvalA.
  prob->csr_rowptr_cu = (int *)gkyl_cu_malloc(
    sizeof(int) * ((size_t)prob->mrow + 1)
  ); // 1st entry of each row as index in csrvalA.
  gkyl_cu_memcpy(prob->csr_val_cu, prob->csr_val_ho, csr_val_bytes, GKYL_CU_MEMCPY_H2D);
  gkyl_cu_memcpy(prob->csr_colind_cu, csr_colind, sizeof(int) * (size_t)prob->nnz, GKYL_CU_MEMCPY_H2D);
  gkyl_cu_memcpy(
    prob->csr_rowptr_cu, csr_rowptr, sizeof(int) * ((size_t)prob->mrow + 1), GKYL_CU_MEMCPY_H2D
  );

  // Create a matrix object for the sparse input matrices of all systems.
  cudssStatus_t status = CUDSS_STATUS_SUCCESS;
  //  cudssMatrixType_t mtype     = CUDSS_MTYPE_SPD;
  cudssMatrixType_t mtype = CUDSS_MTYPE_GENERAL;
  cudssMatrixViewType_t mview = CUDSS_MVIEW_UPPER;
  cudssIndexBase_t base = CUDSS_BASE_ZERO;
  checkCUDSS(
    cudssMatrixCreateCsr(
      &prob->A, prob->mrow, prob->ncol, prob->nnz, prob->csr_rowptr_cu, NULL, prob->csr_colind_cu,
      prob->csr_val_sys_cu, CUDA_R_32I, CUDA_R_64F, mtype, mview, base
    ),
    status, "cudssMatrixCreateCsr"
  );
  prob->set_sys_values(prob, prob->csr_val_cu);

  // Symbolic factorization.
  checkCUDSS(
    cudssExecute(
      prob->handle, CUDSS_PHASE_ANALYSIS, prob->solverConfig, prob->solverData, prob->A, prob->x,
      prob->b
    ),
    status, "cudssExecute for analysis"
  );

  // Factorization.
  checkCUDSS(
    cudssExecute(
      prob->handle, CUDSS_PHASE_FACTORIZATION, prob->solverConfig, prob->solverData, prob->A,
      prob->x, prob->b
    ),
    status, "cudssExecute for factor"
  );

  gkyl_free(csr_colind);
  gkyl_free(csr_rowptr);
}

void
gkyl_culinsolver_amat_update_from_triples(
  struct gkyl_culinsolver_prob *prob, struct gkyl_mat_triples **tri
)
{
  // Convert triples to CSR arrays on device.
  // Sorted (row-major order) keys (linear indices to flattened matrix).
  for (size_t k = 0; k < prob->nprob; k++) {
    gkyl_mat_triples_iter *iter = gkyl_mat_triples_iter_new(tri[k]);
    for (size_t i = 0; i < prob->nnz; ++i) {
      gkyl_mat_triples_iter_next(iter); // bump iterator.
      struct gkyl_mtriple mt = gkyl_mat_triples_iter_at(iter);
      prob->csr_val_ho[k * prob->nnz + i] = mt.val;
    }
    gkyl_mat_triples_iter_release(iter);
  }

  // Copy arrays to device.
  gkyl_cu_memcpy(
    prob->csr_val_cu, prob->csr_val_ho, (size_t)prob->nprob * (size_t)prob->nnz * sizeof(double),
    GKYL_CU_MEMCPY_H2D
  );

  cudss_ops_factorize(prob, prob->csr_val_cu);
}

void
gkyl_culinsolver_amat_update(struct gkyl_culinsolver_prob *prob, double *csr_values)
{
  cudss_ops_factorize(prob, csr_values);
}

void
gkyl_culinsolver_brhs_from_triples(struct gkyl_culinsolver_prob *prob, gkyl_mat_triples *tri)
{
  long nnz_rhs = gkyl_mat_triples_size(tri); // Number of non-zero entries in RHS matrix B.

  // Sorted (column-major order) keys (linear indices to flattened matrix).
  gkyl_mat_triples_iter *iter = gkyl_mat_triples_iter_new(tri);
  for (size_t i = 0; i < nnz_rhs; i++) {
    gkyl_mat_triples_iter_next(iter); // bump iterator
    struct gkyl_mtriple mt = gkyl_mat_triples_iter_at(iter);
    prob->rhs_ho[i] = mt.val;
  }
  gkyl_mat_triples_iter_release(iter);

  gkyl_cu_memcpy(
    prob->rhs_cu, prob->rhs_ho,
    (size_t)prob->nprob * (size_t)prob->mrow * (size_t)prob->nrhs * sizeof(double),
    GKYL_CU_MEMCPY_H2D
  );

  cudssStatus_t status = CUDSS_STATUS_SUCCESS;
  checkCUDSS(
    cudssMatrixSetValues(prob->b, prob->rhs_cu), status,
    "cudssMatrixSetValues for setting brhs_from_triples"
  );
}

void
gkyl_culinsolver_solve(struct gkyl_culinsolver_prob *prob)
{
  // cuDSS 0.7.x internally issues cudaMalloc + host-buffer cudaMemcpyAsync inside
  // cudssExecute(CUDSS_PHASE_SOLVE), which corrupts CUDA Graph replay if captured.
  // Mark capture aborted cleanly so the caller transitions the slot to UNCAPTURABLE
  // and runs cuDSS on its normal stream while pure-CUDA phases stay graphed.
  if (gkyl_cu_capture_active()) {
    gkyl_cu_capture_abort_mark();
    return;
  }
  cudssStatus_t status = CUDSS_STATUS_SUCCESS;
  checkCUDSS(
    cudssExecute(
      prob->handle, CUDSS_PHASE_SOLVE, prob->solverConfig, prob->solverData, prob->A, prob->x,
      prob->b
    ),
    status, "cudssExecute for solve"
  );
}

void
gkyl_culinsolver_sync(struct gkyl_culinsolver_prob *prob)
{
  if (gkyl_cu_active_stream() != 0) {
    return;
  }
  cudaStreamSynchronize(prob->stream);
}

void
gkyl_culinsolver_finish_host(struct gkyl_culinsolver_prob *prob)
{
  //cudaStreamSynchronize(prob->stream); // not needed when using blocking stream
  gkyl_cu_memcpy(
    prob->x_ho, prob->x_cu,
    (size_t)prob->nprob * (size_t)prob->mrow * (size_t)prob->nrhs * sizeof(double),
    GKYL_CU_MEMCPY_D2H
  );
}

void
gkyl_culinsolver_clear_rhs(struct gkyl_culinsolver_prob *prob, double val)
{
  gkyl_cu_memset(
    prob->rhs_cu, val,
    (size_t)prob->nprob * (size_t)prob->mrow * (size_t)prob->nrhs * sizeof(double)
  );
}

void
gkyl_culinsolver_clear_csr_values(struct gkyl_culinsolver_prob *prob, double val)
{
  gkyl_cu_memset(
    prob->csr_val_cu, val, (size_t)prob->nprob * (size_t)prob->nnz * sizeof(double)
  );
}

double *
gkyl_culinsolver_get_rhs_ptr(struct gkyl_culinsolver_prob *prob, long loc)
{
  return prob->rhs_cu + loc;
}

double *
gkyl_culinsolver_get_sol_ptr(struct gkyl_culinsolver_prob *prob, long loc)
{
  return prob->x_cu + loc;
}

double *
gkyl_culinsolver_get_csr_values_ptr(struct gkyl_culinsolver_prob *prob, long loc)
{
  return prob->csr_val_cu + loc;
}

double
gkyl_culinsolver_get_sol_lin(struct gkyl_culinsolver_prob *prob, long loc)
{
  return prob->x_ho[loc];
}

void
gkyl_culinsolver_prob_release(struct gkyl_culinsolver_prob *prob)
{
  cudssStatus_t status = CUDSS_STATUS_SUCCESS;

  checkCUDSS(cudssMatrixDestroy(prob->A), status, "cudssMatrixDestroy for A");
  checkCUDSS(cudssMatrixDestroy(prob->b), status, "cudssMatrixDestroy for b");
  checkCUDSS(cudssMatrixDestroy(prob->x), status, "cudssMatrixDestroy for x");
  checkCUDSS(cudssDataDestroy(prob->handle, prob->solverData), status, "cudssDataDestroy");
  checkCUDSS(cudssConfigDestroy(prob->solverConfig), status, "cudssConfigDestroy");
  checkCUDSS(cudssDestroy(prob->handle), status, "cudssHandleDestroy");

  if (prob->csr_val_sys_cu != prob->csr_val_cu) {
    gkyl_cu_free(prob->csr_val_sys_cu);
  }
  gkyl_cu_free(prob->csr_colind_cu);
  gkyl_cu_free(prob->csr_rowptr_cu);
  gkyl_cu_free(prob->csr_val_cu);
  gkyl_free(prob->csr_val_ho);

  gkyl_cu_check_capture(cudaStreamSynchronize(prob->stream));
  cudaStreamDestroy(prob->stream);

  gkyl_free(prob->rhs_ho);
  gkyl_free(prob->x_ho);
  gkyl_cu_free(prob->rhs_cu);
  gkyl_cu_free(prob->x_cu);

  gkyl_free(prob);
}

// End ifdef GKYL_HAVE_CUDSS statement.
#endif
