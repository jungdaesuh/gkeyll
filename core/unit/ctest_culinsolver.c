// GPU sparse linear solvers (gkyl_culinsolver_ops): cuDSS when available, cuSOLVER otherwise. The tests
// themselves are device code in ctest_cudss.cu and ctest_cusolver.cu; the host SuperLU solver is tested in
// moments/unit/ctest_linsolvers.c. Every case needs a GPU: a build without CUDA has an empty test list.
#include <acutest.h>

#ifdef GKYL_HAVE_CUDA
#ifdef GKYL_HAVE_CUDSS
// The cuDSS checks return their number of failed checks.
void test_cudss_simple_dev();
int cu_cudss_ops(void);
int cu_cudss_ops_update_amat(void);
int cu_cudss_ops_multiple_rhs(void);
int cu_cudss_ops_update_amat_multiple_rhs(void);
int cu_cudss_ops_batch_values(int nprob, int nrhs);

void
test_cudss_ops_dev(void)
{
  TEST_CHECK(cu_cudss_ops() == 0);
}
void
test_cudss_ops_update_amat_dev(void)
{
  TEST_CHECK(cu_cudss_ops_update_amat() == 0);
}
void
test_cudss_ops_multiple_rhs_dev(void)
{
  TEST_CHECK(cu_cudss_ops_multiple_rhs() == 0);
}
void
test_cudss_ops_update_amat_multiple_rhs_dev(void)
{
  TEST_CHECK(cu_cudss_ops_update_amat_multiple_rhs() == 0);
}

// Solution values of uniform batches whose problems have different matrices and whose RHS columns
// differ, at setup and after refactorizations (see cu_cudss_ops_batch_values).
void
test_cudss_ops_batch_values_nprob3_nrhs2_dev(void)
{
  TEST_CHECK(cu_cudss_ops_batch_values(3, 2) == 0);
}
void
test_cudss_ops_batch_values_nprob4_nrhs1_dev(void)
{
  TEST_CHECK(cu_cudss_ops_batch_values(4, 1) == 0);
}
void
test_cudss_ops_batch_values_nprob1_nrhs3_dev(void)
{
  TEST_CHECK(cu_cudss_ops_batch_values(1, 3) == 0);
}
#else
void test_cusolver_qr_dev();
void test_cusolver_rf_dev();
void test_cusolver_ops_dev();
void test_cusolver_ops_multiple_rhs_dev();
void test_cusolver_ops_multiple_prob_dev();
#endif
#endif

TEST_LIST = {
#ifdef GKYL_HAVE_CUDA
#ifdef GKYL_HAVE_CUDSS
  {"cudss_simple_dev", test_cudss_simple_dev},
  {"cudss_ops_dev", test_cudss_ops_dev},
  {"cudss_ops_update_amat_dev", test_cudss_ops_update_amat_dev},
  {"cudss_ops_multiple_rhs_dev", test_cudss_ops_multiple_rhs_dev},
  {"cudss_ops_update_amat_multiple_rhs_dev", test_cudss_ops_update_amat_multiple_rhs_dev},
  {"cudss_ops_batch_values_nprob3_nrhs2_dev", test_cudss_ops_batch_values_nprob3_nrhs2_dev},
  {"cudss_ops_batch_values_nprob4_nrhs1_dev", test_cudss_ops_batch_values_nprob4_nrhs1_dev},
  {"cudss_ops_batch_values_nprob1_nrhs3_dev", test_cudss_ops_batch_values_nprob1_nrhs3_dev},
#else
  {"cusolver_qr_dev", test_cusolver_qr_dev},
  {"cusolver_rf_dev", test_cusolver_rf_dev},
  {"cusolver_ops_dev", test_cusolver_ops_dev},
  {"cusolver_ops_multiple_rhs_dev", test_cusolver_ops_multiple_rhs_dev},
  {"cusolver_ops_multiple_prob_dev", test_cusolver_ops_multiple_prob_dev},
#endif
#endif
  {NULL, NULL}
};
