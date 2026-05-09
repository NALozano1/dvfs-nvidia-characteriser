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

__global__ void int32_mad_kernel(int* out, int iters) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int x = tid ^ 0x1234567;
  int y = 1664525;
  int z = 1013904223;
  int a0 = x;
  int a1 = x + 1;
  int a2 = x + 2;
  int a3 = x + 3;

  #pragma unroll 1
  for (int i = 0; i < iters; i++) {
    a0 = a0 * y + z;
    a1 = a1 * y + z;
    a2 = a2 * y + z;
    a3 = a3 * y + z;
  }
  out[tid] = a0 ^ a1 ^ a2 ^ a3;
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

  size_t n_threads = (size_t)blocks * (size_t)threads;
  int* d = nullptr;
  checkCuda(cudaMalloc(&d, n_threads * sizeof(int)), "cudaMalloc");

  for (int w = 0; w < warmup; w++) int32_mad_kernel<<<blocks, threads>>>(d, iters);
  checkCuda(cudaDeviceSynchronize(), "warmup sync");

  cudaEvent_t start, stop;
  checkCuda(cudaEventCreate(&start), "event create start");
  checkCuda(cudaEventCreate(&stop), "event create stop");
  checkCuda(cudaEventRecord(start), "event record start");
  int32_mad_kernel<<<blocks, threads>>>(d, iters);
  checkCuda(cudaEventRecord(stop), "event record stop");
  checkCuda(cudaEventSynchronize(stop), "event sync stop");

  float ms = 0.0f;
  checkCuda(cudaEventElapsedTime(&ms, start, stop), "event elapsed");

  // 4 multiply + 4 add per iter per thread.
  double ops = (double)n_threads * (double)iters * 8.0;
  double seconds = (double)ms / 1e3;
  double ops_s = ops / seconds;

  std::printf(
      "{"
      "\"benchmark\":\"int32_mad\","
      "\"blocks\":%d,"
      "\"threads\":%d,"
      "\"iters\":%d,"
      "\"n_threads\":%" PRIu64 ","
      "\"kernel_time_ms\":%.6f,"
      "\"ops\":%.0f,"
      "\"ops_s\":%.6f"
      "}\n",
      blocks, threads, iters, (uint64_t)n_threads, ms, ops, ops_s);

  checkCuda(cudaEventDestroy(start), "event destroy start");
  checkCuda(cudaEventDestroy(stop), "event destroy stop");
  checkCuda(cudaFree(d), "cudaFree");
  return 0;
}

