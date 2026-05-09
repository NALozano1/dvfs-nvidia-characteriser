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

__global__ void fp64_fma_kernel(double* out, int iters) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  double x = 1.000000000001 + 0.0000000000001 * (double)(tid & 1023);
  double y = 1.000000000002;
  double z = 0.999999999999;
  double a0 = x;
  double a1 = x * 0.5;
  double a2 = x * 0.25;
  double a3 = x * 0.125;

  #pragma unroll 1
  for (int i = 0; i < iters; i++) {
    a0 = fma(a0, y, z);
    a1 = fma(a1, y, z);
    a2 = fma(a2, y, z);
    a3 = fma(a3, y, z);
  }

  out[tid] = a0 + a1 + a2 + a3;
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
  double* d = nullptr;
  checkCuda(cudaMalloc(&d, n_threads * sizeof(double)), "cudaMalloc");

  for (int w = 0; w < warmup; w++) fp64_fma_kernel<<<blocks, threads>>>(d, iters);
  checkCuda(cudaDeviceSynchronize(), "warmup sync");

  cudaEvent_t start, stop;
  checkCuda(cudaEventCreate(&start), "event create start");
  checkCuda(cudaEventCreate(&stop), "event create stop");
  checkCuda(cudaEventRecord(start), "event record start");
  fp64_fma_kernel<<<blocks, threads>>>(d, iters);
  checkCuda(cudaEventRecord(stop), "event record stop");
  checkCuda(cudaEventSynchronize(stop), "event sync stop");

  float ms = 0.0f;
  checkCuda(cudaEventElapsedTime(&ms, start, stop), "event elapsed");

  double flops = (double)n_threads * (double)iters * 8.0;  // 4 fma, 2 flops each
  double seconds = (double)ms / 1e3;
  double flops_s = flops / seconds;

  std::printf(
      "{"
      "\"benchmark\":\"fp64_fma\","
      "\"blocks\":%d,"
      "\"threads\":%d,"
      "\"iters\":%d,"
      "\"n_threads\":%" PRIu64 ","
      "\"kernel_time_ms\":%.6f,"
      "\"flops\":%.0f,"
      "\"flops_s\":%.6f"
      "}\n",
      blocks, threads, iters, (uint64_t)n_threads, ms, flops, flops_s);

  checkCuda(cudaEventDestroy(start), "event destroy start");
  checkCuda(cudaEventDestroy(stop), "event destroy stop");
  checkCuda(cudaFree(d), "cudaFree");
  return 0;
}

