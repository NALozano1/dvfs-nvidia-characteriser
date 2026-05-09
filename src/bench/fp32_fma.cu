#include <cuda_runtime.h>

#include <chrono>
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

__global__ void fp32_fma_kernel(float* out, int iters) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  float x = 1.000001f + 0.0000001f * (float)(tid & 1023);
  float y = 1.000002f;
  float z = 0.999999f;
  float acc0 = x;
  float acc1 = x * 0.5f;
  float acc2 = x * 0.25f;
  float acc3 = x * 0.125f;

  #pragma unroll 1
  for (int i = 0; i < iters; i++) {
    acc0 = fmaf(acc0, y, z);
    acc1 = fmaf(acc1, y, z);
    acc2 = fmaf(acc2, y, z);
    acc3 = fmaf(acc3, y, z);
  }

  out[tid] = acc0 + acc1 + acc2 + acc3;
}

int main(int argc, char** argv) {
  int warmup = 2;
  int iters = 1 << 20;
  int blocks = 0;
  int threads = 256;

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
    else {
      std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
      return 2;
    }
  }

  cudaDeviceProp p{};
  checkCuda(cudaGetDeviceProperties(&p, 0), "cudaGetDeviceProperties");
  if (blocks <= 0) blocks = p.multiProcessorCount * 20;

  size_t n = (size_t)blocks * (size_t)threads;
  float* d_out = nullptr;
  checkCuda(cudaMalloc(&d_out, n * sizeof(float)), "cudaMalloc(d_out)");

  for (int w = 0; w < warmup; w++) {
    fp32_fma_kernel<<<blocks, threads>>>(d_out, iters);
  }
  checkCuda(cudaDeviceSynchronize(), "warmup sync");

  cudaEvent_t start, stop;
  checkCuda(cudaEventCreate(&start), "event create start");
  checkCuda(cudaEventCreate(&stop), "event create stop");

  checkCuda(cudaEventRecord(start), "event record start");
  fp32_fma_kernel<<<blocks, threads>>>(d_out, iters);
  checkCuda(cudaEventRecord(stop), "event record stop");
  checkCuda(cudaEventSynchronize(stop), "event sync stop");

  float ms = 0.0f;
  checkCuda(cudaEventElapsedTime(&ms, start, stop), "event elapsed");

  // 4 FFMA per iter per thread => 8 FLOPs per FFMA => 2 FLOPs per FFMA
  // Here: 4 fmaf() per iter => 4 * 2 = 8 FLOPs per iter per thread.
  double flops = (double)n * (double)iters * 8.0;
  double seconds = (double)ms / 1e3;
  double flops_s = flops / seconds;

  std::printf(
      "{"
      "\"benchmark\":\"fp32_fma\","
      "\"blocks\":%d,"
      "\"threads\":%d,"
      "\"iters\":%d,"
      "\"n_threads\":%" PRIu64 ","
      "\"kernel_time_ms\":%.6f,"
      "\"flops\":%.0f,"
      "\"flops_s\":%.6f"
      "}\n",
      blocks, threads, iters, (uint64_t)n, ms, flops, flops_s);

  checkCuda(cudaEventDestroy(start), "event destroy start");
  checkCuda(cudaEventDestroy(stop), "event destroy stop");
  checkCuda(cudaFree(d_out), "cudaFree(d_out)");
  return 0;
}

