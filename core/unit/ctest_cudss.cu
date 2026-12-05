#ifdef GKYL_HAVE_CUDSS

#include <cudss.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_culinsolver_ops.h>
#include <assert.h>
}

extern "C" {
void test_cudss_simple_dev();
int cu_cudss_ops(void);
int cu_cudss_ops_update_amat(void);
int cu_cudss_ops_multiple_rhs(void);
int cu_cudss_ops_update_amat_multiple_rhs(void);
int cu_cudss_ops_batch_values(int nprob, int nrhs);
}

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#define checkCUDSS(call, status, msg)                                                            \
  do {                                                                                           \
    status = call;                                                                               \
    if (status != CUDSS_STATUS_SUCCESS) {                                                        \
      printf(                                                                                    \
        "Example FAILED: CUDSS call ended unsuccessfully with status = %d, details: " #msg "\n", \
        status                                                                                   \
      );                                                                                         \
      exit(EXIT_FAILURE);                                                                        \
    }                                                                                            \
  } while (0);

void
test_cudss_simple_dev()
{
  // This is meant to replicate the "simple" example in the cuDSS folder of the CUDA samples repo:
  //   https://github.com/NVIDIA/CUDALibrarySamples/blob/master/cuDSS/simple/simple.cpp

  // ---------------------------------------------------------
  // cuDSS example: solving a real linear 5x5 system
  // with a symmetric positive-definite matrix
  // ---------------------------------------------------------
  cudssStatus_t status = CUDSS_STATUS_SUCCESS;

  int n = 5;
  int nnz = 8;
  int nrhs = 1;

  int *csr_offsets_h = NULL;
  int *csr_columns_h = NULL;
  double *csr_values_h = NULL;
  double *x_values_h = NULL, *b_values_h = NULL;

  int *csr_offsets_d = NULL;
  int *csr_columns_d = NULL;
  double *csr_values_d = NULL;
  double *x_values_d = NULL, *b_values_d = NULL;

  csr_offsets_h = (int *)malloc((n + 1) * sizeof(int));
  csr_columns_h = (int *)malloc(nnz * sizeof(int));
  csr_values_h = (double *)malloc(nnz * sizeof(double));
  x_values_h = (double *)malloc(nrhs * n * sizeof(double));
  b_values_h = (double *)malloc(nrhs * n * sizeof(double));

  if (!csr_offsets_h || !csr_columns_h || !csr_values_h || !x_values_h || !b_values_h) {
    printf("Error: host memory allocation failed\n");
    assert(false);
  }

  /* Initialize host memory for A and b */
  int i = 0;
  csr_offsets_h[i++] = 0;
  csr_offsets_h[i++] = 2;
  csr_offsets_h[i++] = 4;
  csr_offsets_h[i++] = 6;
  csr_offsets_h[i++] = 7;
  csr_offsets_h[i++] = 8;

  i = 0;
  csr_columns_h[i++] = 0;
  csr_columns_h[i++] = 2;
  csr_columns_h[i++] = 1;
  csr_columns_h[i++] = 2;
  csr_columns_h[i++] = 2;
  csr_columns_h[i++] = 4;
  csr_columns_h[i++] = 3;
  csr_columns_h[i++] = 4;

  i = 0;
  csr_values_h[i++] = 4.0;
  csr_values_h[i++] = 1.0;
  csr_values_h[i++] = 3.0;
  csr_values_h[i++] = 2.0;
  csr_values_h[i++] = 5.0;
  csr_values_h[i++] = 1.0;
  csr_values_h[i++] = 1.0;
  csr_values_h[i++] = 2.0;

  /* Note: Right-hand side b is initialized with values which correspond
     to the exact solution vector {1, 2, 3, 4, 5} */
  i = 0;
  b_values_h[i++] = 7.0;
  b_values_h[i++] = 12.0;
  b_values_h[i++] = 25.0;
  b_values_h[i++] = 4.0;
  b_values_h[i++] = 13.0;

  /* Allocate device memory for A, x and b */
  checkCuda(cudaMalloc(&csr_offsets_d, (n + 1) * sizeof(int)));
  checkCuda(cudaMalloc(&csr_columns_d, nnz * sizeof(int)));
  checkCuda(cudaMalloc(&csr_values_d, nnz * sizeof(double)));
  checkCuda(cudaMalloc(&b_values_d, nrhs * n * sizeof(double)));
  checkCuda(cudaMalloc(&x_values_d, nrhs * n * sizeof(double)));

  /* Copy host memory to device for A and b */
  checkCuda(cudaMemcpy(csr_offsets_d, csr_offsets_h, (n + 1) * sizeof(int), cudaMemcpyHostToDevice)
  );
  checkCuda(cudaMemcpy(csr_columns_d, csr_columns_h, nnz * sizeof(int), cudaMemcpyHostToDevice));
  checkCuda(cudaMemcpy(csr_values_d, csr_values_h, nnz * sizeof(double), cudaMemcpyHostToDevice));
  checkCuda(cudaMemcpy(b_values_d, b_values_h, nrhs * n * sizeof(double), cudaMemcpyHostToDevice));

  /* Create a CUDA stream */
  cudaStream_t stream = NULL;
  checkCuda(cudaStreamCreate(&stream));

  /* Creating the cuDSS library handle */
  cudssHandle_t handle;

  checkCUDSS(cudssCreate(&handle), status, "cudssCreate");

  /* (optional) Setting the custom stream for the library handle */
  checkCUDSS(cudssSetStream(handle, stream), status, "cudssSetStream");

  /* Creating cuDSS solver configuration and data objects */
  cudssConfig_t solverConfig;
  cudssData_t solverData;

  checkCUDSS(cudssConfigCreate(&solverConfig), status, "cudssConfigCreate");
  checkCUDSS(cudssDataCreate(handle, &solverData), status, "cudssDataCreate");

  /* Create matrix objects for the right-hand side b and solution x (as dense matrices). */
  cudssMatrix_t x, b;

  int64_t nrows = n, ncols = n;
  int ldb = ncols, ldx = nrows;
  checkCUDSS(
    cudssMatrixCreateDn(&b, ncols, nrhs, ldb, b_values_d, CUDA_R_64F, CUDSS_LAYOUT_COL_MAJOR),
    status, "cudssMatrixCreateDn for b"
  );
  checkCUDSS(
    cudssMatrixCreateDn(&x, nrows, nrhs, ldx, x_values_d, CUDA_R_64F, CUDSS_LAYOUT_COL_MAJOR),
    status, "cudssMatrixCreateDn for x"
  );

  /* Create a matrix object for the sparse input matrix. */
  cudssMatrix_t A;
  cudssMatrixType_t mtype = CUDSS_MTYPE_SPD;
  cudssMatrixViewType_t mview = CUDSS_MVIEW_UPPER;
  cudssIndexBase_t base = CUDSS_BASE_ZERO;
  checkCUDSS(
    cudssMatrixCreateCsr(
      &A, nrows, ncols, nnz, csr_offsets_d, NULL, csr_columns_d, csr_values_d, CUDA_R_32I,
      CUDA_R_64F, mtype, mview, base
    ),
    status, "cudssMatrixCreateCsr"
  );

  /* Symbolic factorization */
  checkCUDSS(
    cudssExecute(handle, CUDSS_PHASE_ANALYSIS, solverConfig, solverData, A, x, b), status,
    "cudssExecute for analysis"
  );

  /* Factorization */
  checkCUDSS(
    cudssExecute(handle, CUDSS_PHASE_FACTORIZATION, solverConfig, solverData, A, x, b), status,
    "cudssExecute for factor"
  );

  /* Solving */
  checkCUDSS(
    cudssExecute(handle, CUDSS_PHASE_SOLVE, solverConfig, solverData, A, x, b), status,
    "cudssExecute for solve"
  );

  /* Destroying opaque objects, matrix wrappers and the cuDSS library handle */
  checkCUDSS(cudssMatrixDestroy(A), status, "cudssMatrixDestroy for A");
  checkCUDSS(cudssMatrixDestroy(b), status, "cudssMatrixDestroy for b");
  checkCUDSS(cudssMatrixDestroy(x), status, "cudssMatrixDestroy for x");
  checkCUDSS(cudssDataDestroy(handle, solverData), status, "cudssDataDestroy");
  checkCUDSS(cudssConfigDestroy(solverConfig), status, "cudssConfigDestroy");
  checkCUDSS(cudssDestroy(handle), status, "cudssHandleDestroy");

  checkCuda(cudaStreamSynchronize(stream));

  /* Print the solution and compare against the exact solution */
  checkCuda(cudaMemcpy(x_values_h, x_values_d, nrhs * n * sizeof(double), cudaMemcpyDeviceToHost));

  // int passed = 1;
  // for (int i = 0; i < n; i++) {
  //   // printf("x[%d] = %1.4f expected %1.4f\n", i, x_values_h[i], double(i+1));
  //   if (fabs(x_values_h[i] - (i + 1)) > 2.e-15)
  //     passed = 0;
  // }

  /* Release the data allocated on the user side */
  free(csr_offsets_h);
  free(csr_columns_h);
  free(csr_values_h);
  free(x_values_h);
  free(b_values_h);
  cudaFree(csr_offsets_d);
  cudaFree(csr_columns_d);
  cudaFree(csr_values_d);
  cudaFree(x_values_d);
  cudaFree(b_values_d);

  // if (status == CUDSS_STATUS_SUCCESS && passed)
  //   printf("Example PASSED\n");
  // else
  //   printf("Example FAILED\n");
}

int
cu_cudss_ops(void)
{
  int nfail = 0;
  double s, u, p, e, r, l;
  int nrhs, m, n;

  /* Initialize matrix A. */
  /*  A : matrix([s,0,u,u,0],[l,u,0,0,0],[0,l,p,0,0],[0,0,0,e,u],[l,l,0,0,r]); */
  m = n = 5;
  nrhs = 1;

  s = 19.0;
  u = 21.0;
  p = 16.0;
  e = 5.0;
  r = 18.0;
  l = 12.0;
  /*  A : matrix([s,0,u,u,0],[l,u,0,0,0],[0,l,p,0,0],[0,0,0,e,u],[l,l,0,0,r]); */
  struct gkyl_mat_triples **tri_arr =
    (struct gkyl_mat_triples **)gkyl_malloc(sizeof(struct gkyl_mat_triples *));
  tri_arr[0] = gkyl_mat_triples_new(m, n);
  struct gkyl_mat_triples *tri = tri_arr[0];
  gkyl_mat_triples_set_rowmaj_order(tri);
  // row 0
  gkyl_mat_triples_insert(tri, 0, 0, s);
  gkyl_mat_triples_insert(tri, 0, 2, u);
  gkyl_mat_triples_insert(tri, 0, 3, u);
  // row 1
  gkyl_mat_triples_insert(tri, 1, 0, l);
  gkyl_mat_triples_insert(tri, 1, 1, u);
  // row 2
  gkyl_mat_triples_insert(tri, 2, 1, l);
  gkyl_mat_triples_insert(tri, 2, 2, p);
  // row 3
  gkyl_mat_triples_insert(tri, 3, 3, e);
  gkyl_mat_triples_insert(tri, 3, 4, u);
  // row 4
  gkyl_mat_triples_insert(tri, 4, 0, l);
  gkyl_mat_triples_insert(tri, 4, 1, l);
  gkyl_mat_triples_insert(tri, 4, 4, r);

  // Create the cuSolver linear problem setup.
  gkyl_culinsolver_prob *prob = gkyl_culinsolver_prob_new(1, m, n, nrhs);

  // Allocate the A matrix from triples.
  gkyl_culinsolver_amat_from_triples(prob, tri_arr);
  gkyl_mat_triples_release(tri);
  gkyl_free(tri_arr);

  // Create right-hand side matrix B = transpose([1,1,1,1,1]).
  gkyl_mat_triples *triRHS = gkyl_mat_triples_new(m, nrhs);
  gkyl_mat_triples_insert(triRHS, 0, 0, 1.0);
  gkyl_mat_triples_insert(triRHS, 1, 0, 1.0);
  gkyl_mat_triples_insert(triRHS, 2, 0, 1.0);
  gkyl_mat_triples_insert(triRHS, 3, 0, 1.0);
  gkyl_mat_triples_insert(triRHS, 4, 0, 1.0);
  gkyl_culinsolver_brhs_from_triples(prob, triRHS);
  gkyl_mat_triples_release(triRHS);

  gkyl_culinsolver_solve(prob);
  gkyl_culinsolver_finish_host(prob);

  // Solution is: [-1/32, 11/168, 3/224, 1/16, 11/336].
  GKYL_CU_CHECK(
    gkyl_compare_double(-1.0 / 32.0, gkyl_culinsolver_get_sol_lin(prob, 0), 1e-14), &nfail
  );
  GKYL_CU_CHECK(
    gkyl_compare_double(11.0 / 168.0, gkyl_culinsolver_get_sol_lin(prob, 1), 1e-14), &nfail
  );
  GKYL_CU_CHECK(
    gkyl_compare_double(3.0 / 224.0, gkyl_culinsolver_get_sol_lin(prob, 2), 1e-14), &nfail
  );
  GKYL_CU_CHECK(
    gkyl_compare_double(1.0 / 16.0, gkyl_culinsolver_get_sol_lin(prob, 3), 1e-14), &nfail
  );
  GKYL_CU_CHECK(
    gkyl_compare_double(11.0 / 336.0, gkyl_culinsolver_get_sol_lin(prob, 4), 1e-14), &nfail
  );

  gkyl_culinsolver_prob_release(prob);
  return nfail;
}

int
cu_cudss_ops_update_amat(void)
{
  int nfail = 0;
  double s, u, p, e, r, l;
  int nrhs, m, n;

  /* Initialize matrix A. */
  /*  A : matrix([s,0,u,u,0],[l,u,0,0,0],[0,l,p,0,0],[0,0,0,e,u],[l,l,0,0,r]); */
  m = n = 5;
  nrhs = 1;

  s = 19.0;
  u = 21.0;
  p = 16.0;
  e = 5.0;
  r = 18.0;
  l = 12.0;
  /*  A : matrix([s,0,u,u,0],[l,u,0,0,0],[0,l,p,0,0],[0,0,0,e,u],[l,l,0,0,r]); */
  struct gkyl_mat_triples **tri_arr =
    (struct gkyl_mat_triples **)gkyl_malloc(sizeof(struct gkyl_mat_triples *));
  tri_arr[0] = gkyl_mat_triples_new(m, n);
  struct gkyl_mat_triples *tri = tri_arr[0];
  gkyl_mat_triples_set_rowmaj_order(tri);
  // row 0
  gkyl_mat_triples_insert(tri, 0, 0, s);
  gkyl_mat_triples_insert(tri, 0, 2, u);
  gkyl_mat_triples_insert(tri, 0, 3, u);
  // row 1
  gkyl_mat_triples_insert(tri, 1, 0, l);
  gkyl_mat_triples_insert(tri, 1, 1, u);
  // row 2
  gkyl_mat_triples_insert(tri, 2, 1, l);
  gkyl_mat_triples_insert(tri, 2, 2, p);
  // row 3
  gkyl_mat_triples_insert(tri, 3, 3, e);
  gkyl_mat_triples_insert(tri, 3, 4, u);
  // row 4
  gkyl_mat_triples_insert(tri, 4, 0, l);
  gkyl_mat_triples_insert(tri, 4, 1, l);
  gkyl_mat_triples_insert(tri, 4, 4, r);

  // Create the cuSolver linear problem setup.
  gkyl_culinsolver_prob *prob = gkyl_culinsolver_prob_new(1, m, n, nrhs);

  // Allocate the A matrix from triples.
  gkyl_culinsolver_amat_from_triples(prob, tri_arr);

  // Create right-hand side matrix B = transpose([1,1,1,1,1]).
  gkyl_mat_triples *triRHS = gkyl_mat_triples_new(m, nrhs);
  gkyl_mat_triples_insert(triRHS, 0, 0, 1.0);
  gkyl_mat_triples_insert(triRHS, 1, 0, 1.0);
  gkyl_mat_triples_insert(triRHS, 2, 0, 1.0);
  gkyl_mat_triples_insert(triRHS, 3, 0, 1.0);
  gkyl_mat_triples_insert(triRHS, 4, 0, 1.0);
  gkyl_culinsolver_brhs_from_triples(prob, triRHS);

  gkyl_culinsolver_solve(prob);
  gkyl_culinsolver_finish_host(prob);

  // Solution is: [-1/32, 11/168, 3/224, 1/16, 11/336].
  GKYL_CU_CHECK(
    gkyl_compare_double(-1.0 / 32.0, gkyl_culinsolver_get_sol_lin(prob, 0), 1e-14), &nfail
  );
  GKYL_CU_CHECK(
    gkyl_compare_double(11.0 / 168.0, gkyl_culinsolver_get_sol_lin(prob, 1), 1e-14), &nfail
  );
  GKYL_CU_CHECK(
    gkyl_compare_double(3.0 / 224.0, gkyl_culinsolver_get_sol_lin(prob, 2), 1e-14), &nfail
  );
  GKYL_CU_CHECK(
    gkyl_compare_double(1.0 / 16.0, gkyl_culinsolver_get_sol_lin(prob, 3), 1e-14), &nfail
  );
  GKYL_CU_CHECK(
    gkyl_compare_double(11.0 / 336.0, gkyl_culinsolver_get_sol_lin(prob, 4), 1e-14), &nfail
  );

  // Now update the LHS matrix. Multiply it by a constant so the solution should be the same as before but divided by that constant.
  double prob_fac = 1.3;

  gkyl_mat_triples_set_rowmaj_order(tri);
  // row 0
  gkyl_mat_triples_insert(tri, 0, 0, s * prob_fac);
  gkyl_mat_triples_insert(tri, 0, 2, u * prob_fac);
  gkyl_mat_triples_insert(tri, 0, 3, u * prob_fac);
  // row 1
  gkyl_mat_triples_insert(tri, 1, 0, l * prob_fac);
  gkyl_mat_triples_insert(tri, 1, 1, u * prob_fac);
  // row 2
  gkyl_mat_triples_insert(tri, 2, 1, l * prob_fac);
  gkyl_mat_triples_insert(tri, 2, 2, p * prob_fac);
  // row 3
  gkyl_mat_triples_insert(tri, 3, 3, e * prob_fac);
  gkyl_mat_triples_insert(tri, 3, 4, u * prob_fac);
  // row 4
  gkyl_mat_triples_insert(tri, 4, 0, l * prob_fac);
  gkyl_mat_triples_insert(tri, 4, 1, l * prob_fac);
  gkyl_mat_triples_insert(tri, 4, 4, r * prob_fac);

  gkyl_culinsolver_amat_update_from_triples(prob, tri_arr);

  // Reset RHS for good measure.
  gkyl_culinsolver_brhs_from_triples(prob, triRHS);

  gkyl_culinsolver_solve(prob);
  gkyl_culinsolver_finish_host(prob);

  // Solution is: (1/prob_fac)*[-1/32, 11/168, 3/224, 1/16, 11/336].
  GKYL_CU_CHECK(
    gkyl_compare_double(
      (1.0 / prob_fac) * (-1.0 / 32.0), gkyl_culinsolver_get_sol_lin(prob, 0), 1e-14
    ),
    &nfail
  );
  GKYL_CU_CHECK(
    gkyl_compare_double(
      (1.0 / prob_fac) * (11.0 / 168.0), gkyl_culinsolver_get_sol_lin(prob, 1), 1e-14
    ),
    &nfail
  );
  GKYL_CU_CHECK(
    gkyl_compare_double(
      (1.0 / prob_fac) * (3.0 / 224.0), gkyl_culinsolver_get_sol_lin(prob, 2), 1e-14
    ),
    &nfail
  );
  GKYL_CU_CHECK(
    gkyl_compare_double(
      (1.0 / prob_fac) * (1.0 / 16.0), gkyl_culinsolver_get_sol_lin(prob, 3), 1e-14
    ),
    &nfail
  );
  GKYL_CU_CHECK(
    gkyl_compare_double(
      (1.0 / prob_fac) * (11.0 / 336.0), gkyl_culinsolver_get_sol_lin(prob, 4), 1e-14
    ),
    &nfail
  );

  gkyl_mat_triples_release(tri);
  gkyl_free(tri_arr);
  gkyl_mat_triples_release(triRHS);
  gkyl_culinsolver_prob_release(prob);
  return nfail;
}

int
cu_cudss_ops_multiple_rhs(void)
{
  double s, u, p, e, r, l;
  int nrhs, m, n;

  /* Initialize matrix A. */
  /*  A : matrix([s,0,u,u,0],[l,u,0,0,0],[0,l,p,0,0],[0,0,0,e,u],[l,l,0,0,r]); */
  m = n = 5;
  nrhs = 3;

  s = 19.0;
  u = 21.0;
  p = 16.0;
  e = 5.0;
  r = 18.0;
  l = 12.0;
  /*  A : matrix([s,0,u,u,0],[l,u,0,0,0],[0,l,p,0,0],[0,0,0,e,u],[l,l,0,0,r]); */
  struct gkyl_mat_triples **tri_arr =
    (struct gkyl_mat_triples **)gkyl_malloc(sizeof(struct gkyl_mat_triples *));
  tri_arr[0] = gkyl_mat_triples_new(m, n);
  struct gkyl_mat_triples *tri = tri_arr[0];
  gkyl_mat_triples_set_rowmaj_order(tri);
  // row 0
  gkyl_mat_triples_insert(tri, 0, 0, s);
  gkyl_mat_triples_insert(tri, 0, 2, u);
  gkyl_mat_triples_insert(tri, 0, 3, u);
  // row 1
  gkyl_mat_triples_insert(tri, 1, 0, l);
  gkyl_mat_triples_insert(tri, 1, 1, u);
  // row 2
  gkyl_mat_triples_insert(tri, 2, 1, l);
  gkyl_mat_triples_insert(tri, 2, 2, p);
  // row 3
  gkyl_mat_triples_insert(tri, 3, 3, e);
  gkyl_mat_triples_insert(tri, 3, 4, u);
  // row 4
  gkyl_mat_triples_insert(tri, 4, 0, l);
  gkyl_mat_triples_insert(tri, 4, 1, l);
  gkyl_mat_triples_insert(tri, 4, 4, r);

  // Create the cuSolver linear problem setup.
  gkyl_culinsolver_prob *prob = gkyl_culinsolver_prob_new(1, m, n, nrhs);

  // Allocate the A matrix from triples.
  gkyl_culinsolver_amat_from_triples(prob, tri_arr);
  gkyl_mat_triples_release(tri);
  gkyl_free(tri_arr);

  // Create right-hand side matrix B = transpose([1,1,1,1,1]).
  gkyl_mat_triples *triRHS = gkyl_mat_triples_new(m, nrhs);
  for (int k = 0; k < nrhs; k++) {
    gkyl_mat_triples_insert(triRHS, 0, k, 1.0);
    gkyl_mat_triples_insert(triRHS, 1, k, 1.0);
    gkyl_mat_triples_insert(triRHS, 2, k, 1.0);
    gkyl_mat_triples_insert(triRHS, 3, k, 1.0);
    gkyl_mat_triples_insert(triRHS, 4, k, 1.0);
  }
  gkyl_culinsolver_brhs_from_triples(prob, triRHS);
  gkyl_mat_triples_release(triRHS);

  gkyl_culinsolver_solve(prob);
  gkyl_culinsolver_finish_host(prob);

  int nfail = 0;

  // Solution is: [-1/32, 11/168, 3/224, 1/16, 11/336].
  // 1st problem
  GKYL_CU_CHECK(
    gkyl_compare_double(-1.0 / 32.0, gkyl_culinsolver_get_sol_lin(prob, 0), 1e-14), &nfail
  );
  GKYL_CU_CHECK(
    gkyl_compare_double(11.0 / 168.0, gkyl_culinsolver_get_sol_lin(prob, 1), 1e-14), &nfail
  );
  GKYL_CU_CHECK(
    gkyl_compare_double(3.0 / 224.0, gkyl_culinsolver_get_sol_lin(prob, 2), 1e-14), &nfail
  );
  GKYL_CU_CHECK(
    gkyl_compare_double(1.0 / 16.0, gkyl_culinsolver_get_sol_lin(prob, 3), 1e-14), &nfail
  );
  GKYL_CU_CHECK(
    gkyl_compare_double(11.0 / 336.0, gkyl_culinsolver_get_sol_lin(prob, 4), 1e-14), &nfail
  );
  // 2nd problem
  GKYL_CU_CHECK(
    gkyl_compare_double(-1.0 / 32.0, gkyl_culinsolver_get_sol_lin(prob, 5), 1e-14), &nfail
  );
  GKYL_CU_CHECK(
    gkyl_compare_double(11.0 / 168.0, gkyl_culinsolver_get_sol_lin(prob, 6), 1e-14), &nfail
  );
  GKYL_CU_CHECK(
    gkyl_compare_double(3.0 / 224.0, gkyl_culinsolver_get_sol_lin(prob, 7), 1e-14), &nfail
  );
  GKYL_CU_CHECK(
    gkyl_compare_double(1.0 / 16.0, gkyl_culinsolver_get_sol_lin(prob, 8), 1e-14), &nfail
  );
  GKYL_CU_CHECK(
    gkyl_compare_double(11.0 / 336.0, gkyl_culinsolver_get_sol_lin(prob, 9), 1e-14), &nfail
  );
  // 3rd problem
  GKYL_CU_CHECK(
    gkyl_compare_double(-1.0 / 32.0, gkyl_culinsolver_get_sol_lin(prob, 10), 1e-14), &nfail
  );
  GKYL_CU_CHECK(
    gkyl_compare_double(11.0 / 168.0, gkyl_culinsolver_get_sol_lin(prob, 11), 1e-14), &nfail
  );
  GKYL_CU_CHECK(
    gkyl_compare_double(3.0 / 224.0, gkyl_culinsolver_get_sol_lin(prob, 12), 1e-14), &nfail
  );
  GKYL_CU_CHECK(
    gkyl_compare_double(1.0 / 16.0, gkyl_culinsolver_get_sol_lin(prob, 13), 1e-14), &nfail
  );
  GKYL_CU_CHECK(
    gkyl_compare_double(11.0 / 336.0, gkyl_culinsolver_get_sol_lin(prob, 14), 1e-14), &nfail
  );

  gkyl_culinsolver_prob_release(prob);
  return nfail;
}

int
cu_cudss_ops_update_amat_multiple_rhs(void)
{
  double s, u, p, e, r, l;
  int nrhs, m, n;

  /* Initialize matrix A. */
  /*  A : matrix([s,0,u,u,0],[l,u,0,0,0],[0,l,p,0,0],[0,0,0,e,u],[l,l,0,0,r]); */
  m = n = 5;
  nrhs = 3;

  s = 19.0;
  u = 21.0;
  p = 16.0;
  e = 5.0;
  r = 18.0;
  l = 12.0;
  /*  A : matrix([s,0,u,u,0],[l,u,0,0,0],[0,l,p,0,0],[0,0,0,e,u],[l,l,0,0,r]); */
  struct gkyl_mat_triples **tri_arr =
    (struct gkyl_mat_triples **)gkyl_malloc(sizeof(struct gkyl_mat_triples *));
  tri_arr[0] = gkyl_mat_triples_new(m, n);
  struct gkyl_mat_triples *tri = tri_arr[0];
  gkyl_mat_triples_set_rowmaj_order(tri);
  // row 0
  gkyl_mat_triples_insert(tri, 0, 0, s);
  gkyl_mat_triples_insert(tri, 0, 2, u);
  gkyl_mat_triples_insert(tri, 0, 3, u);
  // row 1
  gkyl_mat_triples_insert(tri, 1, 0, l);
  gkyl_mat_triples_insert(tri, 1, 1, u);
  // row 2
  gkyl_mat_triples_insert(tri, 2, 1, l);
  gkyl_mat_triples_insert(tri, 2, 2, p);
  // row 3
  gkyl_mat_triples_insert(tri, 3, 3, e);
  gkyl_mat_triples_insert(tri, 3, 4, u);
  // row 4
  gkyl_mat_triples_insert(tri, 4, 0, l);
  gkyl_mat_triples_insert(tri, 4, 1, l);
  gkyl_mat_triples_insert(tri, 4, 4, r);

  // Create the cuSolver linear problem setup.
  gkyl_culinsolver_prob *prob = gkyl_culinsolver_prob_new(1, m, n, nrhs);

  // Allocate the A matrix from triples.
  gkyl_culinsolver_amat_from_triples(prob, tri_arr);

  // Create right-hand side matrix B = transpose([1,1,1,1,1]).
  gkyl_mat_triples *triRHS = gkyl_mat_triples_new(m, nrhs);
  for (int k = 0; k < nrhs; k++) {
    gkyl_mat_triples_insert(triRHS, 0, k, 1.0);
    gkyl_mat_triples_insert(triRHS, 1, k, 1.0);
    gkyl_mat_triples_insert(triRHS, 2, k, 1.0);
    gkyl_mat_triples_insert(triRHS, 3, k, 1.0);
    gkyl_mat_triples_insert(triRHS, 4, k, 1.0);
  }
  gkyl_culinsolver_brhs_from_triples(prob, triRHS);

  gkyl_culinsolver_solve(prob);
  gkyl_culinsolver_finish_host(prob);

  int nfail = 0;

  // Solution is: [-1/32, 11/168, 3/224, 1/16, 11/336].
  for (int k = 0; k < nrhs; k++) {
    int off = m * k;
    GKYL_CU_CHECK(
      gkyl_compare_double(-1.0 / 32.0, gkyl_culinsolver_get_sol_lin(prob, off + 0), 1e-14), &nfail
    );
    GKYL_CU_CHECK(
      gkyl_compare_double(11.0 / 168.0, gkyl_culinsolver_get_sol_lin(prob, off + 1), 1e-14), &nfail
    );
    GKYL_CU_CHECK(
      gkyl_compare_double(3.0 / 224.0, gkyl_culinsolver_get_sol_lin(prob, off + 2), 1e-14), &nfail
    );
    GKYL_CU_CHECK(
      gkyl_compare_double(1.0 / 16.0, gkyl_culinsolver_get_sol_lin(prob, off + 3), 1e-14), &nfail
    );
    GKYL_CU_CHECK(
      gkyl_compare_double(11.0 / 336.0, gkyl_culinsolver_get_sol_lin(prob, off + 4), 1e-14), &nfail
    );
  }

  // Now update the LHS matrix. Multiply it by a constant, and multiply the RHS
  // by 2X that constant, so the solution should be the same but divided by 2.
  double prob_fac = 1.3;
  double *prob_fac_per_rhs = (double *)gkyl_malloc(nrhs * sizeof(double));
  for (int k = 0; k < nrhs; k++) {
    prob_fac_per_rhs[k] = (k + 1) * prob_fac;
  }

  gkyl_mat_triples_set_rowmaj_order(tri);
  // row 0
  gkyl_mat_triples_insert(tri, 0, 0, s * prob_fac);
  gkyl_mat_triples_insert(tri, 0, 2, u * prob_fac);
  gkyl_mat_triples_insert(tri, 0, 3, u * prob_fac);
  // row 1
  gkyl_mat_triples_insert(tri, 1, 0, l * prob_fac);
  gkyl_mat_triples_insert(tri, 1, 1, u * prob_fac);
  // row 2
  gkyl_mat_triples_insert(tri, 2, 1, l * prob_fac);
  gkyl_mat_triples_insert(tri, 2, 2, p * prob_fac);
  // row 3
  gkyl_mat_triples_insert(tri, 3, 3, e * prob_fac);
  gkyl_mat_triples_insert(tri, 3, 4, u * prob_fac);
  // row 4
  gkyl_mat_triples_insert(tri, 4, 0, l * prob_fac);
  gkyl_mat_triples_insert(tri, 4, 1, l * prob_fac);
  gkyl_mat_triples_insert(tri, 4, 4, r * prob_fac);

  // Create the cuSolver linear problem setup.
  gkyl_culinsolver_amat_update_from_triples(prob, tri_arr);

  // Reset RHS.
  for (int k = 0; k < nrhs; k++) {
    gkyl_mat_triples_insert(triRHS, 0, k, 1.0 * prob_fac_per_rhs[k]);
    gkyl_mat_triples_insert(triRHS, 1, k, 1.0 * prob_fac_per_rhs[k]);
    gkyl_mat_triples_insert(triRHS, 2, k, 1.0 * prob_fac_per_rhs[k]);
    gkyl_mat_triples_insert(triRHS, 3, k, 1.0 * prob_fac_per_rhs[k]);
    gkyl_mat_triples_insert(triRHS, 4, k, 1.0 * prob_fac_per_rhs[k]);
  }
  gkyl_culinsolver_brhs_from_triples(prob, triRHS);

  gkyl_culinsolver_solve(prob);
  gkyl_culinsolver_finish_host(prob);

  // Solution is: (k+1)*[-1/32, 11/168, 3/224, 1/16, 11/336].
  for (int k = 0; k < nrhs; k++) {
    int off = m * k;
    double fac = prob_fac_per_rhs[k] / prob_fac;
    GKYL_CU_CHECK(
      gkyl_compare_double(fac * (-1.0 / 32.0), gkyl_culinsolver_get_sol_lin(prob, off + 0), 1e-14),
      &nfail
    );
    GKYL_CU_CHECK(
      gkyl_compare_double(fac * (11.0 / 168.0), gkyl_culinsolver_get_sol_lin(prob, off + 1), 1e-14),
      &nfail
    );
    GKYL_CU_CHECK(
      gkyl_compare_double(fac * (3.0 / 224.0), gkyl_culinsolver_get_sol_lin(prob, off + 2), 1e-14),
      &nfail
    );
    GKYL_CU_CHECK(
      gkyl_compare_double(fac * (1.0 / 16.0), gkyl_culinsolver_get_sol_lin(prob, off + 3), 1e-14),
      &nfail
    );
    GKYL_CU_CHECK(
      gkyl_compare_double(fac * (11.0 / 336.0), gkyl_culinsolver_get_sol_lin(prob, off + 4), 1e-14),
      &nfail
    );
  }

  gkyl_free(prob_fac_per_rhs);
  gkyl_mat_triples_release(tri);
  gkyl_free(tri_arr);
  gkyl_mat_triples_release(triRHS);
  gkyl_culinsolver_prob_release(prob);
  return nfail;
}

// Sparsity pattern of the 5x5 matrices of cu_cudss_ops_batch_values, in row-major order (the order
// of the CSR nonzeros). It is the pattern of the matrix in the tests above.
static const int cudss_test_nrow = 5;
static const int cudss_test_nnz = 12;
static const int cudss_test_rows[] = {0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4};
static const int cudss_test_cols[] = {0, 2, 3, 0, 1, 1, 2, 3, 4, 0, 1, 4};

// Value of cudss_test_max_rel_diff for results that are not comparable (a nonfinite value or
// difference, or a zero reference). It is finite and fails every tolerance check: the default build
// compiles this file with fast math (-ffinite-math-only), under which the compiler may fold
// isfinite() to true and a comparison with INFINITY to false, so neither can carry this result.
static const double cudss_test_not_comparable = DBL_MAX;

// True if x is finite, read from the exponent field of its bit pattern (all ones for infinities and
// NaNs), which fast math cannot fold away.
static bool
cudss_test_is_finite(double x)
{
  uint64_t bits;
  memcpy(&bits, &x, sizeof(bits));
  return ((bits >> 52) & 0x7ff) != 0x7ff;
}

// Largest |x - xref| over n values relative to the largest |xref|; cudss_test_not_comparable if a
// value or difference is not finite or every xref is zero.
static double
cudss_test_max_rel_diff(long n, const double *x, const double *xref)
{
  double max_diff = 0.0, max_ref = 0.0;
  for (long i = 0; i < n; i++) {
    double diff = x[i] - xref[i];
    if (!(cudss_test_is_finite(x[i]) && cudss_test_is_finite(xref[i]) && cudss_test_is_finite(diff)
        )) {
      return cudss_test_not_comparable;
    }
    max_diff = fmax(max_diff, fabs(diff));
    max_ref = fmax(max_ref, fabs(xref[i]));
  }
  return max_ref > 0.0 ? max_diff / max_ref : cudss_test_not_comparable;
}

// Nonzero e of problem k in version v (0 at setup, 1 and 2 after each refactorization). The matrices
// are diagonally dominant (well conditioned, no pivoting needed), and no matrix is a multiple or a
// permutation of another problem's or version's: the diagonal grows additively with k and v, the
// off-diagonal entries multiplicatively and with alternating signs.
static double
cudss_test_aval(int k, int e, int v)
{
  if (cudss_test_rows[e] == cudss_test_cols[e]) {
    return 8.0 + 3.0 * k + e + 2.5 * v;
  }
  double sign = (e + k + v) % 2 == 0 ? 1.0 : -1.0;
  return sign * (1.0 + 0.31 * e) * (1.0 + 0.5 * k + 0.2 * v * (e % 3));
}

// Entry r of RHS column j of problem k: different for every problem and column, and no column is a
// multiple of another.
static double
cudss_test_bval(int k, int j, int r)
{
  return 1.0 + 0.5 * r * (j + 1) - 0.25 * k * (r - 2) * (r - 2) + 0.1 * (j + 1) * (k + 1);
}

// Solve the dense n x n system a x = b in place (a row-major, overwritten; b overwritten by x) by
// Gaussian elimination with partial pivoting: the host reference for the device solves.
static void
cudss_test_dense_solve(int n, double *a, double *b)
{
  for (int k = 0; k < n; k++) {
    int piv = k;
    for (int i = k + 1; i < n; i++) {
      if (fabs(a[i * n + k]) > fabs(a[piv * n + k])) {
        piv = i;
      }
    }
    for (int j = 0; j < n; j++) {
      double tmp = a[k * n + j];
      a[k * n + j] = a[piv * n + j];
      a[piv * n + j] = tmp;
    }
    double tmp = b[k];
    b[k] = b[piv];
    b[piv] = tmp;
    for (int i = k + 1; i < n; i++) {
      double fac = a[i * n + k] / a[k * n + k];
      for (int j = k; j < n; j++) {
        a[i * n + j] -= fac * a[k * n + j];
      }
      b[i] -= fac * b[k];
    }
  }
  for (int k = n - 1; k >= 0; k--) {
    double sum = b[k];
    for (int j = k + 1; j < n; j++) {
      sum -= a[k * n + j] * b[j];
    }
    b[k] = sum / a[k * n + k];
  }
}

// Solve nprob problems whose matrices differ, each with nrhs different RHS columns, and compare the
// solution of every system (problem k, column j) with a host dense solve. Then change the values of
// every problem twice and check again: version 1 through the path the apps use (write the problems'
// CSR values on the device, then gkyl_culinsolver_amat_update with that pointer), version 2 through
// gkyl_culinsolver_amat_update_from_triples. A system's solution taken from another problem's
// matrix, another column's RHS, or stale values differs from the reference by O(0.1) relative, far
// above the tolerance. Returns the number of (version, problem, column) solutions that fail.
int
cu_cudss_ops_batch_values(int nprob, int nrhs)
{
  const int m = cudss_test_nrow, nnz = cudss_test_nnz, nver = 3;
  const double tol = 1e-12; // Relative; the matrices' condition numbers are below 10.

  struct gkyl_mat_triples **tri_arr =
    (struct gkyl_mat_triples **)gkyl_malloc(nprob * sizeof(struct gkyl_mat_triples *));
  for (int k = 0; k < nprob; k++) {
    tri_arr[k] = gkyl_mat_triples_new(m, m);
    gkyl_mat_triples_set_rowmaj_order(tri_arr[k]);
    for (int e = 0; e < nnz; e++) {
      gkyl_mat_triples_insert(
        tri_arr[k], cudss_test_rows[e], cudss_test_cols[e], cudss_test_aval(k, e, 0)
      );
    }
  }

  gkyl_culinsolver_prob *prob = gkyl_culinsolver_prob_new(nprob, m, m, nrhs);
  gkyl_culinsolver_amat_from_triples(prob, tri_arr);

  // RHS matrix: column k*nrhs+j is column j of problem k.
  gkyl_mat_triples *tri_rhs = gkyl_mat_triples_new(m, nprob * nrhs);
  for (int k = 0; k < nprob; k++) {
    for (int j = 0; j < nrhs; j++) {
      for (int r = 0; r < m; r++) {
        gkyl_mat_triples_insert(tri_rhs, r, k * nrhs + j, cudss_test_bval(k, j, r));
      }
    }
  }

  double *csr_val_ho = (double *)gkyl_malloc(nprob * nnz * sizeof(double));
  int nfail = 0;
  for (int v = 0; v < nver; v++) {
    if (v == 1) {
      // As fem_poisson_perp_update_lhs does: overwrite the problems' CSR values on the device and
      // refactorize from that pointer.
      for (int k = 0; k < nprob; k++) {
        for (int e = 0; e < nnz; e++) {
          csr_val_ho[k * nnz + e] = cudss_test_aval(k, e, v);
        }
      }
      double *csr_val_cu = gkyl_culinsolver_get_csr_values_ptr(prob, 0);
      gkyl_cu_memcpy(csr_val_cu, csr_val_ho, nprob * nnz * sizeof(double), GKYL_CU_MEMCPY_H2D);
      gkyl_culinsolver_amat_update(prob, csr_val_cu);
    } else if (v == 2) {
      for (int k = 0; k < nprob; k++) {
        for (int e = 0; e < nnz; e++) {
          gkyl_mat_triples_insert(
            tri_arr[k], cudss_test_rows[e], cudss_test_cols[e], cudss_test_aval(k, e, v)
          );
        }
      }
      gkyl_culinsolver_amat_update_from_triples(prob, tri_arr);
    }

    gkyl_culinsolver_brhs_from_triples(prob, tri_rhs);
    gkyl_culinsolver_solve(prob);
    gkyl_culinsolver_finish_host(prob);

    for (int k = 0; k < nprob; k++) {
      for (int j = 0; j < nrhs; j++) {
        double a[cudss_test_nrow * cudss_test_nrow] = {0.0};
        double xref[cudss_test_nrow], x[cudss_test_nrow];
        for (int e = 0; e < nnz; e++) {
          a[cudss_test_rows[e] * m + cudss_test_cols[e]] = cudss_test_aval(k, e, v);
        }
        for (int r = 0; r < m; r++) {
          xref[r] = cudss_test_bval(k, j, r);
          x[r] = gkyl_culinsolver_get_sol_lin(prob, (long)(k * nrhs + j) * m + r);
        }
        cudss_test_dense_solve(m, a, xref);

        double rel = cudss_test_max_rel_diff(m, x, xref);
        if (!(rel <= tol)) {
          nfail += 1;
          printf(
            "cu_cudss_ops_batch_values(nprob=%d, nrhs=%d): version %d, problem %d, column %d: "
            "relative difference from the host solve %.3e > %.0e\n",
            nprob, nrhs, v, k, j, rel, tol
          );
        }
      }
    }
  }

  gkyl_free(csr_val_ho);
  gkyl_mat_triples_release(tri_rhs);
  for (int k = 0; k < nprob; k++) {
    gkyl_mat_triples_release(tri_arr[k]);
  }
  gkyl_free(tri_arr);
  gkyl_culinsolver_prob_release(prob);
  return nfail;
}

// End ifdef GKYL_HAVE_CUDSS statement.
#endif
