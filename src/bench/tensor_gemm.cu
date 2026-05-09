#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <string>

static void checkCuda(cudaError_t e, const char* msg) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "CUDA error: %s: %s\n", msg, cudaGetErrorString(e));
    std::exit(1);
  }
}

// FP16 compute-heavy kernel (half2 FMA loop).
// Requires compiling for an arch with half2 intrinsics enabled (set in Makefile).
__global__ void fp16_fma_kernel(const half* __restrict__ A, const half* __restrict__ B, half* __restrict__ C,
                                int n, int iters) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int idx = (tid * 2) % n;  // half2 index base

  half2 a = *reinterpret_cast<const half2*>(&A[idx]);
  half2 b = *reinterpret_cast<const half2*>(&B[idx]);
  half2 acc = __float2half2_rn(0.0f);

  #pragma unroll 1
  for (int i = 0; i < iters; i++) {
    acc = __hfma2(a, b, acc);
    a = __hadd2(a, __float2half2_rn(0.000001f));
    b = __hadd2(b, __float2half2_rn(0.0000005f));
  }

  *reinterpret_cast<half2*>(&C[idx]) = acc;
}

int main(int argc, char** argv) {
  int warmup = 2;
  int iters = 1 << 20;
  int blocks = 0;
  int threads = 256;
  int n = 1 << 24;  // number of half elements (must be even)

  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto need = [&](const char* flag) {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "Missing value for %s\n", flag);
        std::exit(2);
      }
      return std::string(argv[++i]);
    };
    if (a == "--warmup") warmup = std::atoi(need("--warmup").c_str());
    else if (a == "--iters") iters = std::atoi(need("--iters").c_str());
    else if (a == "--blocks") blocks = std::atoi(need("--blocks").c_str());
    else if (a == "--threads") threads = std::atoi(need("--threads").c_str());
    else if (a == "--n") n = std::atoi(need("--n").c_str());
    else {
      std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
      return 2;
    }
  }

  if (n % 2 != 0) n += 1;

  cudaDeviceProp p{};
  checkCuda(cudaGetDeviceProperties(&p, 0), "cudaGetDeviceProperties");
  if (blocks <= 0) blocks = p.multiProcessorCount * 20;

  size_t bytes = (size_t)n * sizeof(half);
  half* dA = nullptr;
  half* dB = nullptr;
  half* dC = nullptr;
  checkCuda(cudaMalloc(&dA, bytes), "cudaMalloc(dA)");
  checkCuda(cudaMalloc(&dB, bytes), "cudaMalloc(dB)");
  checkCuda(cudaMalloc(&dC, bytes), "cudaMalloc(dC)");
  checkCuda(cudaMemset(dA, 0, bytes), "cudaMemset(dA)");
  checkCuda(cudaMemset(dB, 0, bytes), "cudaMemset(dB)");
  checkCuda(cudaMemset(dC, 0, bytes), "cudaMemset(dC)");

  for (int w = 0; w < warmup; w++) {
    fp16_fma_kernel<<<blocks, threads>>>(dA, dB, dC, n, iters);
  }
  checkCuda(cudaDeviceSynchronize(), "warmup sync");

  cudaEvent_t start, stop;
  checkCuda(cudaEventCreate(&start), "event create start");
  checkCuda(cudaEventCreate(&stop), "event create stop");

  checkCuda(cudaEventRecord(start), "event record start");
  fp16_fma_kernel<<<blocks, threads>>>(dA, dB, dC, n, iters);
  checkCuda(cudaEventRecord(stop), "event record stop");
  checkCuda(cudaEventSynchronize(stop), "event sync stop");

  float ms = 0.0f;
  checkCuda(cudaEventElapsedTime(&ms, start, stop), "event elapsed");

  // Each loop does one half2 FMA => 2 lanes => 2 FMAs; each FMA is 2 FLOPs => 4 FLOPs per iter per thread.
  size_t n_threads = (size_t)blocks * (size_t)threads;
  double flops = (double)n_threads * (double)iters * 4.0;
  double seconds = (double)ms / 1e3;
  double flops_s = flops / seconds;

  std::printf(
      "{"
      "\"benchmark\":\"tensor_gemm\","
      "\"mode\":\"fp16_half2_fma\","
      "\"blocks\":%d,"
      "\"threads\":%d,"
      "\"iters\":%d,"
      "\"n\":%d,"
      "\"kernel_time_ms\":%.6f,"
      "\"flops\":%.0f,"
      "\"flops_s\":%.6f"
      "}\n",
      blocks, threads, iters, n, ms, flops, flops_s);

  checkCuda(cudaEventDestroy(start), "event destroy start");
  checkCuda(cudaEventDestroy(stop), "event destroy stop");
  checkCuda(cudaFree(dA), "cudaFree(dA)");
  checkCuda(cudaFree(dB), "cudaFree(dB)");
  checkCuda(cudaFree(dC), "cudaFree(dC)");
  return 0;
}

