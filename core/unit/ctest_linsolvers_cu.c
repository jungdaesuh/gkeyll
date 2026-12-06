#include <acutest.h>

#ifdef GKYL_HAVE_CUDA
#ifdef GKYL_HAVE_CUDSS
// The cuDSS checks are device code in ctest_cudss.cu and return their number of failed checks; the full
// list of cuDSS cases is in ctest_culinsolver.c.
void test_cudss_simple_dev();
int cu_cudss_ops(void);
int cu_cudss_ops_update_amat(void);
int cu_cudss_ops_multiple_rhs(void);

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
#else
void test_cusolver_qr();
void test_cusolver_rf();
void test_cusolver_ops();
void test_cusolver_ops_multiple_rhs();
void test_cusolver_ops_multiple_prob();
#endif
#endif

TEST_LIST = {
#ifdef GKYL_HAVE_CUDA
#ifdef GKYL_HAVE_CUDSS
  {"cudss_simple_dev", test_cudss_simple_dev},
  {"cudss_ops_dev", test_cudss_ops_dev},
  {"cudss_ops_update_amat_dev", test_cudss_ops_update_amat_dev},
  {"cudss_ops_multiple_rhs_dev", test_cudss_ops_multiple_rhs_dev},
#else
  {"cusolver_qr_dev", test_cusolver_qr},
  {"cusolver_rf_dev", test_cusolver_rf},
  {"cusolver_ops_dev", test_cusolver_ops},
  {"cusolver_ops_multiple_rhs_dev", test_cusolver_ops_multiple_rhs},
  {"cusolver_ops_multiple_prob_dev", test_cusolver_ops_multiple_prob},
#endif
#endif
  {NULL, NULL}
};
