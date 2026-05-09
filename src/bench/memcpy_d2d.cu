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

static double gb_per_s(size_t bytes, float ms) {
  double s = (double)ms / 1e3;
  return ((double)bytes / s) / 1e9;
}

int main(int argc, char** argv) {
  int warmup = 5;
  int iters = 50;
  size_t bytes = (size_t)256 << 20;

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
    else if (a == "--bytes") bytes = (size_t)std::strtoull(need("--bytes").c_str(), nullptr, 10);
    else {
      std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
      return 2;
    }
  }

  void* a = nullptr;
  void* b = nullptr;
  checkCuda(cudaMalloc(&a, bytes), "cudaMalloc(a)");
  checkCuda(cudaMalloc(&b, bytes), "cudaMalloc(b)");
  checkCuda(cudaMemset(a, 0, bytes), "cudaMemset(a)");
  checkCuda(cudaMemset(b, 0, bytes), "cudaMemset(b)");

  cudaStream_t stream;
  checkCuda(cudaStreamCreate(&stream), "cudaStreamCreate");

  for (int i = 0; i < warmup; i++) {
    checkCuda(cudaMemcpyAsync(b, a, bytes, cudaMemcpyDeviceToDevice, stream), "warmup d2d");
  }
  checkCuda(cudaStreamSynchronize(stream), "warmup sync");

  cudaEvent_t start, stop;
  checkCuda(cudaEventCreate(&start), "event create start");
  checkCuda(cudaEventCreate(&stop), "event create stop");
  checkCuda(cudaEventRecord(start, stream), "event record start");
  for (int i = 0; i < iters; i++) {
    checkCuda(cudaMemcpyAsync(b, a, bytes, cudaMemcpyDeviceToDevice, stream), "d2d");
  }
  checkCuda(cudaEventRecord(stop, stream), "event record stop");
  checkCuda(cudaEventSynchronize(stop), "event sync stop");

  float ms = 0.0f;
  checkCuda(cudaEventElapsedTime(&ms, start, stop), "event elapsed");

  double bw_GBs = gb_per_s(bytes * (size_t)iters, ms);
  std::printf(
      "{"
      "\"benchmark\":\"memcpy_d2d\","
      "\"bytes\":%" PRIu64 ","
      "\"iters\":%d,"
      "\"time_ms\":%.6f,"
      "\"bw_GBs\":%.6f"
      "}\n",
      (uint64_t)bytes, iters, ms, bw_GBs);

  checkCuda(cudaEventDestroy(start), "event destroy start");
  checkCuda(cudaEventDestroy(stop), "event destroy stop");
  checkCuda(cudaStreamDestroy(stream), "cudaStreamDestroy");
  checkCuda(cudaFree(a), "cudaFree(a)");
  checkCuda(cudaFree(b), "cudaFree(b)");
  return 0;
}

