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

__global__ void mem_bw_kernel(const float* __restrict__ in, float* __restrict__ out, size_t n, int iters) {
  size_t tid = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
  size_t stride = (size_t)blockDim.x * (size_t)gridDim.x;
  float acc = 0.0f;

  #pragma unroll 1
  for (int it = 0; it < iters; it++) {
    for (size_t i = tid; i < n; i += stride) {
      float v = in[i];
      acc += v * 1.000001f + 0.0000001f;
      out[i] = v + 1.0f;
    }
  }

  if (tid < n) out[tid] += acc * 0.0f;
}

int main(int argc, char** argv) {
  int warmup = 2;
  int iters = 10;
  int blocks = 0;
  int threads = 256;
  size_t bytes = (size_t)1 << 30;  // 1 GiB by default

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
    else if (a == "--bytes") bytes = (size_t)std::strtoull(need("--bytes").c_str(), nullptr, 10);
    else {
      std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
      return 2;
    }
  }

  cudaDeviceProp p{};
  checkCuda(cudaGetDeviceProperties(&p, 0), "cudaGetDeviceProperties");
  if (blocks <= 0) blocks = p.multiProcessorCount * 20;

  size_t n = bytes / sizeof(float);
  bytes = n * sizeof(float);

  float* d_in = nullptr;
  float* d_out = nullptr;
  checkCuda(cudaMalloc(&d_in, bytes), "cudaMalloc(d_in)");
  checkCuda(cudaMalloc(&d_out, bytes), "cudaMalloc(d_out)");
  checkCuda(cudaMemset(d_in, 0, bytes), "cudaMemset(d_in)");
  checkCuda(cudaMemset(d_out, 0, bytes), "cudaMemset(d_out)");

  for (int w = 0; w < warmup; w++) {
    mem_bw_kernel<<<blocks, threads>>>(d_in, d_out, n, iters);
  }
  checkCuda(cudaDeviceSynchronize(), "warmup sync");

  cudaEvent_t start, stop;
  checkCuda(cudaEventCreate(&start), "event create start");
  checkCuda(cudaEventCreate(&stop), "event create stop");

  checkCuda(cudaEventRecord(start), "event record start");
  mem_bw_kernel<<<blocks, threads>>>(d_in, d_out, n, iters);
  checkCuda(cudaEventRecord(stop), "event record stop");
  checkCuda(cudaEventSynchronize(stop), "event sync stop");

  float ms = 0.0f;
  checkCuda(cudaEventElapsedTime(&ms, start, stop), "event elapsed");

  // Each element: 1 load + 1 store per inner loop per iter.
  double total_bytes = (double)bytes * (double)iters * 2.0;
  double seconds = (double)ms / 1e3;
  double bw_GBs = (total_bytes / seconds) / 1e9;

  std::printf(
      "{"
      "\"benchmark\":\"mem_bw\","
      "\"blocks\":%d,"
      "\"threads\":%d,"
      "\"iters\":%d,"
      "\"bytes\":%" PRIu64 ","
      "\"kernel_time_ms\":%.6f,"
      "\"dram_bytes_est\":%.0f,"
      "\"bw_GBs_est\":%.6f"
      "}\n",
      blocks, threads, iters, (uint64_t)bytes, ms, total_bytes, bw_GBs);

  checkCuda(cudaEventDestroy(start), "event destroy start");
  checkCuda(cudaEventDestroy(stop), "event destroy stop");
  checkCuda(cudaFree(d_in), "cudaFree(d_in)");
  checkCuda(cudaFree(d_out), "cudaFree(d_out)");
  return 0;
}

