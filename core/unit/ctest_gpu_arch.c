// Dynamic shared-memory launch admission of core/zero/gkyl_gpu_arch_priv.h (the checks run in
// core/unit/ctest_gpu_arch_cu.cu, on the CUDA runtime of libg0core.so):
// - an admitted request above 48 KiB, and one of exactly optin - static, launch and run with the
//   expected shared-memory contents; a larger request is rejected with cudaErrorInvalidValue,
//   without cudaFuncSetAttribute (the cap is unchanged) or a launch, and, starting from a clean
//   runtime, leaves no error state and the runtime still launches afterwards;
// - unguarded_oversize (negative control, expected CUDA API errors, so excluded from
//   compute-sanitizer runs): an unadmitted launch over the default cap, and an admitted one over
//   optin - static, fail at launch without running;
// - admit_exit_mat_cu: the admission call site of mat_cu_nmat_linsolve_lu_warp
//   (core/zero/mat_cu.cu, reached through gkyl_nmat_linsolve_lu_pa in libg0core.so) exits through
//   checkCuda on a failed admission, before its kernel launch, in a child process
//   (gkyl_unit_exit_child_priv.h); a control child without the fault shows that the kernel then
//   writes the infos that the sentinel watches.
#include <acutest.h>

#ifdef GKYL_HAVE_CUDA

#include <gkyl_gpu_arch_priv.h>
#include <gkyl_mat.h>
#include <gkyl_mat_priv.h>

#include "gkyl_unit_exit_child_priv.h"

int cu_gpu_arch_test_admit_optin(void);
int cu_gpu_arch_test_admit_reject(void);
int cu_gpu_arch_test_unguarded_oversize(void);

static void
test_admit_optin(void)
{
  TEST_CHECK(cu_gpu_arch_test_admit_optin() == 0);
}

static void
test_admit_reject(void)
{
  TEST_CHECK(cu_gpu_arch_test_admit_reject() == 0);
}

static void
test_unguarded_oversize(void)
{
  TEST_CHECK(cu_gpu_arch_test_unguarded_oversize() == 0);
}

// Systems and their size in admit_exit_mat_cu, and the value of an info no kernel wrote.
#define MAT_EXIT_SYSTEMS 8
#define MAT_EXIT_N 4
#define MAT_EXIT_SENTINEL (-12345)

// Page that an admit_exit_mat_cu child shares with its parent.
struct mat_exit_page {
  int returned; // 1 once gkyl_nmat_linsolve_lu_pa returned
  int solved; // its result
  int infos[MAT_EXIT_SYSTEMS]; // written by the warp-LU kernel, MAT_EXIT_SENTINEL before
};

// Child of admit_exit_mat_cu: with gpu_arch_admit_test_fault = fault, solves MAT_EXIT_SYSTEMS
// identity systems through gkyl_nmat_linsolve_lu_pa, whose warp-LU kernel writes its infos into
// the shared page.
static void
mat_exit_child(cudaError_t fault, struct mat_exit_page *page, struct mat_exit_page *page_dev)
{
  struct gkyl_nmat *lhs_ho = gkyl_nmat_new(MAT_EXIT_SYSTEMS, MAT_EXIT_N, MAT_EXIT_N);
  struct gkyl_nmat *rhs_ho = gkyl_nmat_new(MAT_EXIT_SYSTEMS, MAT_EXIT_N, 1);
  for (size_t sys = 0; sys < MAT_EXIT_SYSTEMS; ++sys) {
    struct gkyl_mat lhs_sys = gkyl_nmat_get(lhs_ho, sys), rhs_sys = gkyl_nmat_get(rhs_ho, sys);
    gkyl_mat_clear(&lhs_sys, 0.0);
    gkyl_mat_clear(&rhs_sys, 1.0);
    for (int i = 0; i < MAT_EXIT_N; ++i) {
      gkyl_mat_set(&lhs_sys, i, i, 1.0);
    }
  }
  struct gkyl_nmat *lhs_dev = gkyl_nmat_cu_dev_new(MAT_EXIT_SYSTEMS, MAT_EXIT_N, MAT_EXIT_N);
  struct gkyl_nmat *rhs_dev = gkyl_nmat_cu_dev_new(MAT_EXIT_SYSTEMS, MAT_EXIT_N, 1);
  gkyl_nmat_copy(lhs_dev, lhs_ho);
  gkyl_nmat_copy(rhs_dev, rhs_ho);
  gkyl_nmat_mem *mem = gkyl_nmat_linsolve_lu_cu_dev_new(MAT_EXIT_SYSTEMS, MAT_EXIT_N);
  int *infos_cu = mem->infos_cu;
  mem->infos_cu = page_dev->infos;

  gpu_arch_admit_test_fault = fault;
  page->solved = gkyl_nmat_linsolve_lu_pa(mem, lhs_dev, rhs_dev);
  page->returned = 1;
  gpu_arch_admit_test_fault = cudaSuccess;

  mem->infos_cu = infos_cu;
  gkyl_nmat_linsolve_lu_release(mem);
  gkyl_nmat_release(lhs_ho);
  gkyl_nmat_release(rhs_ho);
  gkyl_nmat_release(lhs_dev);
  gkyl_nmat_release(rhs_dev);
}

// Runs mat_exit_child in a child process with the fault `fault` and checks how it ended: with
// cudaSuccess the solve returns and the kernel writes every info (0, so the sentinel would show a
// launch); with an error the child exits with EXIT_FAILURE through checkCuda at the admission in
// mat_cu.cu, every info is still the sentinel and the solve never returned.
static void
mat_exit_check(cudaError_t fault)
{
  struct gkyl_unit_exit_page page = gkyl_unit_exit_page_new();
  struct mat_exit_page *shared = page.data;
  for (int sys = 0; sys < MAT_EXIT_SYSTEMS; ++sys) {
    shared->infos[sys] = MAT_EXIT_SENTINEL;
  }
  struct gkyl_unit_exit_run run = gkyl_unit_exit_child_run("admit_exit_mat_cu", fault, page);

  int written = 0;
  for (int sys = 0; sys < MAT_EXIT_SYSTEMS; ++sys) {
    written += shared->infos[sys] != MAT_EXIT_SENTINEL;
  }
  if (fault == cudaSuccess) {
    TEST_CHECK(gkyl_unit_exit_status_is(&run, 0));
    TEST_MSG("child status %d, output:\n%s", run.status, run.output);
    TEST_CHECK(shared->returned == 1 && shared->solved == 1);
    TEST_CHECK(written == MAT_EXIT_SYSTEMS);
    TEST_MSG("%d of %d infos written by the kernel", written, MAT_EXIT_SYSTEMS);
    for (int sys = 0; sys < MAT_EXIT_SYSTEMS; ++sys) {
      TEST_CHECK(shared->infos[sys] == 0);
    }
    TEST_CHECK(strstr(run.output, "CUDA error") == 0);
  } else {
    TEST_CHECK(gkyl_unit_exit_status_is(&run, EXIT_FAILURE));
    TEST_MSG("child status %d, output:\n%s", run.status, run.output);
    TEST_CHECK(shared->returned == 0);
    TEST_CHECK(written == 0);
    TEST_MSG("%d of %d infos written by the kernel", written, MAT_EXIT_SYSTEMS);
    const int line = gkyl_unit_exit_check_cuda_line(
      &run, fault, "gpu_arch_admit_dynamic_smem(mat_cu_nmat_linsolve_lu_warp_ker<N>, shared)",
      "zero/mat_cu.cu"
    );
    TEST_CHECK(line > 0);
    printf(
      "\n  fault %d: exit status %d, checkCuda at mat_cu.cu:%d\n", (int)fault,
      WEXITSTATUS(run.status), line
    );
  }
  gkyl_unit_exit_page_release(page);
}

static void
test_admit_exit_mat_cu(void)
{
  struct gkyl_unit_exit_child child;
  if (gkyl_unit_exit_child_of(&child)) {
    mat_exit_child((cudaError_t)child.mode, child.page, child.page_dev);
    gkyl_unit_exit_child_release(&child);
    return;
  }
  mat_exit_check(cudaSuccess);
  mat_exit_check(cudaErrorNotPermitted);
}

#endif

TEST_LIST = {
#ifdef GKYL_HAVE_CUDA
  {"admit_optin", test_admit_optin},
  {"admit_reject", test_admit_reject},
  {"unguarded_oversize", test_unguarded_oversize},
  {"admit_exit_mat_cu", test_admit_exit_mat_cu},
#endif
  {NULL, NULL}
};
