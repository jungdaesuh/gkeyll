/* -*- c++ -*- */

// Device side of ctest_gpu_arch.c: checks of the launch admission of
// core/zero/gkyl_gpu_arch_priv.h. Each function returns its number of failed checks and prints
// each failure. Every CUDA call here, including the cudaGetLastError checks, goes to the CUDA
// runtime linked into libg0core.so, the one that registered and launches the kernels below.

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include <gkyl_gpu_arch_priv.h>

extern "C" {
int cu_gpu_arch_test_admit_optin(void);
int cu_gpu_arch_test_admit_reject(void);
int cu_gpu_arch_test_unguarded_oversize(void);
}

#define GPU_ARCH_TEST_CHECK(cond, nfail, ...)                                  \
  do {                                                                         \
    if (!(cond)) {                                                             \
      fprintf(stderr, "%s:%d: check failed: %s: ", __FILE__, __LINE__, #cond); \
      fprintf(stderr, __VA_ARGS__);                                            \
      fputc('\n', stderr);                                                     \
      ++*(nfail);                                                              \
    }                                                                          \
  } while (0)

// Threads and CTAs of a shared-memory test launch, and ints of its static shared array.
#define GPU_ARCH_TEST_THREADS 256
#define GPU_ARCH_TEST_CTAS 2
#define GPU_ARCH_TEST_STATIC_INTS 64

// Value of dynamic shared-memory word i of a launch tagged tag.
__host__ __device__ static double
gpu_arch_test_word(size_t i, int tag)
{
  return (double)((i * 2654435761u) % 1000003u) + 0.25 * tag;
}

// Fills the dynamic shared memory of each CTA, then copies it to out[cta * words + i] through the
// thread in mirrored position (so the words cross threads in shared memory), and counts the CTAs
// that ran in *ctas. The static array gives the kernel a nonzero static shared size; TAG makes
// distinct kernels, each with its own dynamic shared-memory cap.
template <int TAG>
__global__ void
__launch_bounds__(GPU_ARCH_TEST_THREADS)
  gpu_arch_test_smem_ker(size_t words, double *out, int *ctas)
{
  extern __shared__ double gpu_arch_test_dyn[];
  __shared__ int static_ints[GPU_ARCH_TEST_STATIC_INTS];
  if (threadIdx.x < GPU_ARCH_TEST_STATIC_INTS) {
    static_ints[threadIdx.x] = (int)threadIdx.x;
  }
  for (size_t i = threadIdx.x; i < words; i += blockDim.x) {
    gpu_arch_test_dyn[i] = gpu_arch_test_word(i, TAG);
  }
  __syncthreads();
  for (size_t i = blockDim.x - 1 - threadIdx.x; i < words; i += blockDim.x) {
    const int k = (int)(i % GPU_ARCH_TEST_STATIC_INTS);
    out[blockIdx.x * words + i] = gpu_arch_test_dyn[i] + (static_ints[k] - k);
  }
  if (threadIdx.x == 0) {
    atomicAdd(ctas, 1);
  }
}

// Outcome of one shared-memory test launch.
struct gpu_arch_test_run {
  cudaError_t admit_err; // gpu_arch_admit_dynamic_smem result; cudaSuccess for an unguarded launch
  cudaError_t launch_err; // cudaGetLastError right after the launch (cudaSuccess if not launched)
  cudaError_t sync_err; // cudaDeviceSynchronize after the launch
  bool launched; // whether <<<>>> was issued
  int ctas; // CTAs that ran the kernel
  size_t words_ok; // words of out that hold the expected value (of GPU_ARCH_TEST_CTAS * words)
  size_t words; // dynamic shared-memory words per CTA
};

// Launches gpu_arch_test_smem_ker<TAG> with dynamic_bytes of dynamic shared memory: through
// gpu_arch_admit_dynamic_smem when guarded (launching only if admitted, as a library launcher
// does), else directly.
template <int TAG>
static struct gpu_arch_test_run
gpu_arch_test_launch(size_t dynamic_bytes, bool guarded)
{
  struct gpu_arch_test_run run = {cudaSuccess, cudaSuccess, cudaSuccess, false, 0, 0, 0};
  run.words = dynamic_bytes / sizeof(double);
  const size_t out_count = GPU_ARCH_TEST_CTAS * run.words;
  double *out_dev = 0;
  int *ctas_dev = 0;
  // out starts as NaNs (all bits set), which match no expected word.
  if (cudaMalloc(&out_dev, out_count * sizeof(double)) != cudaSuccess ||
      cudaMemset(out_dev, 0xff, out_count * sizeof(double)) != cudaSuccess ||
      cudaMalloc(&ctas_dev, sizeof(int)) != cudaSuccess ||
      cudaMemset(ctas_dev, 0, sizeof(int)) != cudaSuccess) {
    fprintf(stderr, "gpu_arch_test_launch: device allocation failed\n");
    exit(EXIT_FAILURE);
  }

  if (guarded) {
    run.admit_err = gpu_arch_admit_dynamic_smem(gpu_arch_test_smem_ker<TAG>, dynamic_bytes);
  }
  if (run.admit_err == cudaSuccess) {
    gpu_arch_test_smem_ker<TAG>
      <<<GPU_ARCH_TEST_CTAS, GPU_ARCH_TEST_THREADS, dynamic_bytes>>>(run.words, out_dev, ctas_dev);
    run.launched = true;
    run.launch_err = cudaGetLastError();
  }
  run.sync_err = cudaDeviceSynchronize();

  double *out = (double *)malloc(out_count * sizeof(double));
  if (cudaMemcpy(&run.ctas, ctas_dev, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess ||
      cudaMemcpy(out, out_dev, out_count * sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess) {
    fprintf(stderr, "gpu_arch_test_launch: device copy failed\n");
    exit(EXIT_FAILURE);
  }
  if (run.ctas == GPU_ARCH_TEST_CTAS) {
    for (size_t j = 0; j < out_count; ++j) {
      run.words_ok += out[j] == gpu_arch_test_word(j % run.words, TAG);
    }
  }
  free(out);
  cudaFree(out_dev);
  cudaFree(ctas_dev);
  return run;
}

// Checks that run executed every CTA and its kernel saw the expected data in shared memory.
static void
gpu_arch_test_check_ran(const struct gpu_arch_test_run &run, size_t dynamic_bytes, int *nfail)
{
  GPU_ARCH_TEST_CHECK(
    run.admit_err == cudaSuccess && run.launch_err == cudaSuccess && run.sync_err == cudaSuccess,
    nfail, "%zu B: admit %s, launch %s, sync %s", dynamic_bytes, cudaGetErrorString(run.admit_err),
    cudaGetErrorString(run.launch_err), cudaGetErrorString(run.sync_err)
  );
  GPU_ARCH_TEST_CHECK(
    run.ctas == GPU_ARCH_TEST_CTAS && run.words_ok == GPU_ARCH_TEST_CTAS * run.words, nfail,
    "%zu B: %d CTAs ran, %zu of %zu words correct", dynamic_bytes, run.ctas, run.words_ok,
    GPU_ARCH_TEST_CTAS * run.words
  );
}

static struct cudaFuncAttributes
gpu_arch_test_attr(const void *func)
{
  struct cudaFuncAttributes attr;
  if (cudaFuncGetAttributes(&attr, func) != cudaSuccess) {
    fprintf(stderr, "cudaFuncGetAttributes failed\n");
    exit(EXIT_FAILURE);
  }
  return attr;
}

static int
gpu_arch_test_optin(void)
{
  int device = 0, optin = 0;
  if (cudaGetDevice(&device) != cudaSuccess ||
      cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) !=
        cudaSuccess) {
    fprintf(stderr, "device attribute query failed\n");
    exit(EXIT_FAILURE);
  }
  return optin;
}

int
cu_gpu_arch_test_admit_optin(void)
{
  int nfail = 0;
  const void *func = (const void *)gpu_arch_test_smem_ker<0>;
  const struct cudaFuncAttributes fresh = gpu_arch_test_attr(func);
  const size_t static_bytes = fresh.sharedSizeBytes, optin = (size_t)gpu_arch_test_optin();
  const size_t max_dynamic = optin - static_bytes;
  printf(
    "\n  static %zu B, default dynamic cap %d B, optin %zu B\n", static_bytes,
    fresh.maxDynamicSharedSizeBytes, optin
  );
  GPU_ARCH_TEST_CHECK(
    static_bytes >= GPU_ARCH_TEST_STATIC_INTS * sizeof(int), &nfail, "static %zu B", static_bytes
  );
  GPU_ARCH_TEST_CHECK(
    (size_t)fresh.maxDynamicSharedSizeBytes == GPU_ARCH_DEFAULT_SMEM_PER_BLOCK - static_bytes,
    &nfail, "default dynamic cap %d B", fresh.maxDynamicSharedSizeBytes
  );

  // Within the default cap: admitted without raising it.
  const size_t small_bytes = 4096;
  gpu_arch_test_check_ran(gpu_arch_test_launch<0>(small_bytes, true), small_bytes, &nfail);
  GPU_ARCH_TEST_CHECK(
    gpu_arch_test_attr(func).maxDynamicSharedSizeBytes == fresh.maxDynamicSharedSizeBytes, &nfail,
    "cap changed by a request within it"
  );

  // Just above 48 KiB in total: needs the opt-in, which raises the cap to optin - static.
  const size_t above_default = GPU_ARCH_DEFAULT_SMEM_PER_BLOCK - static_bytes + sizeof(double);
  gpu_arch_test_check_ran(gpu_arch_test_launch<0>(above_default, true), above_default, &nfail);
  const int cap = gpu_arch_test_attr(func).maxDynamicSharedSizeBytes;
  GPU_ARCH_TEST_CHECK(
    (size_t)cap == max_dynamic, &nfail, "cap %d B, expected %zu", cap, max_dynamic
  );

  // Exactly optin - static: the largest admissible request runs.
  gpu_arch_test_check_ran(gpu_arch_test_launch<0>(max_dynamic, true), max_dynamic, &nfail);
  GPU_ARCH_TEST_CHECK(cudaGetLastError() == cudaSuccess, &nfail, "error state at end");
  return nfail;
}

int
cu_gpu_arch_test_admit_reject(void)
{
  int nfail = 0;
  const void *func = (const void *)gpu_arch_test_smem_ker<0>;
  const size_t static_bytes = gpu_arch_test_attr(func).sharedSizeBytes;
  const size_t max_dynamic = (size_t)gpu_arch_test_optin() - static_bytes;
  const int cap_before = gpu_arch_test_attr(func).maxDynamicSharedSizeBytes;

  // One byte and one word over the limit, through the guarded launcher: rejected, not launched.
  const size_t oversized[2] = {max_dynamic + 1, max_dynamic + sizeof(double)};
  for (int r = 0; r < 2; ++r) {
    const struct gpu_arch_test_run run = gpu_arch_test_launch<0>(oversized[r], true);
    GPU_ARCH_TEST_CHECK(
      run.admit_err == cudaErrorInvalidValue && !run.launched && run.ctas == 0, &nfail,
      "%zu B: admit %s, launched %d, %d CTAs ran", oversized[r], cudaGetErrorString(run.admit_err),
      (int)run.launched, run.ctas
    );
    GPU_ARCH_TEST_CHECK(
      run.sync_err == cudaSuccess && cudaPeekAtLastError() == cudaSuccess, &nfail,
      "%zu B: error state after rejection: sync %s", oversized[r], cudaGetErrorString(run.sync_err)
    );
  }
  // Far over the limit, where static + dynamic would wrap around in size_t (and through a
  // const void * kernel handle, as launchers that hold one pass it).
  const cudaError_t wrap_err = gpu_arch_admit_dynamic_smem(func, SIZE_MAX - 8);
  GPU_ARCH_TEST_CHECK(
    wrap_err == cudaErrorInvalidValue && cudaPeekAtLastError() == cudaSuccess, &nfail,
    "SIZE_MAX - 8 B: %s", cudaGetErrorString(wrap_err)
  );
  GPU_ARCH_TEST_CHECK(
    gpu_arch_test_attr(func).maxDynamicSharedSizeBytes == cap_before, &nfail,
    "rejection changed the cap from %d", cap_before
  );

  // The runtime is still usable: the largest admissible request runs.
  gpu_arch_test_check_ran(gpu_arch_test_launch<0>(max_dynamic, true), max_dynamic, &nfail);
  GPU_ARCH_TEST_CHECK(cudaGetLastError() == cudaSuccess, &nfail, "error state at end");
  return nfail;
}

int
cu_gpu_arch_test_unguarded_oversize(void)
{
  int nfail = 0;
  // A kernel no other test admits, so its dynamic cap starts at the default.
  const void *func = (const void *)gpu_arch_test_smem_ker<1>;
  const size_t static_bytes = gpu_arch_test_attr(func).sharedSizeBytes;
  const size_t default_dynamic = GPU_ARCH_DEFAULT_SMEM_PER_BLOCK - static_bytes;
  const size_t max_dynamic = (size_t)gpu_arch_test_optin() - static_bytes;

  // Without admission, one word over the default cap fails at launch and runs nothing; the error
  // is not sticky, and the exact default cap still runs.
  const struct gpu_arch_test_run over =
    gpu_arch_test_launch<1>(default_dynamic + sizeof(double), false);
  GPU_ARCH_TEST_CHECK(
    over.launch_err == cudaErrorInvalidValue && over.ctas == 0, &nfail,
    "unadmitted %zu B: launch %s, %d CTAs ran", default_dynamic + sizeof(double),
    cudaGetErrorString(over.launch_err), over.ctas
  );
  GPU_ARCH_TEST_CHECK(
    over.sync_err == cudaSuccess && cudaPeekAtLastError() == cudaSuccess, &nfail,
    "launch failure is sticky: sync %s", cudaGetErrorString(over.sync_err)
  );
  gpu_arch_test_check_ran(gpu_arch_test_launch<1>(default_dynamic, false), default_dynamic, &nfail);

  // After admission at the largest size, one word more still fails at launch: the admission
  // boundary is the runtime's own.
  GPU_ARCH_TEST_CHECK(
    gpu_arch_admit_dynamic_smem(gpu_arch_test_smem_ker<1>, max_dynamic) == cudaSuccess, &nfail,
    "admission of %zu B", max_dynamic
  );
  const struct gpu_arch_test_run beyond =
    gpu_arch_test_launch<1>(max_dynamic + sizeof(double), false);
  GPU_ARCH_TEST_CHECK(
    beyond.launch_err == cudaErrorInvalidValue && beyond.ctas == 0, &nfail,
    "admitted kernel at %zu B: launch %s, %d CTAs ran", max_dynamic + sizeof(double),
    cudaGetErrorString(beyond.launch_err), beyond.ctas
  );
  gpu_arch_test_check_ran(gpu_arch_test_launch<1>(max_dynamic, false), max_dynamic, &nfail);
  GPU_ARCH_TEST_CHECK(cudaGetLastError() == cudaSuccess, &nfail, "error state at end");
  return nfail;
}
