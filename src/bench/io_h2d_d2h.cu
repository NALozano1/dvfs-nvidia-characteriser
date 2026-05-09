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
  size_t bytes = (size_t)256 << 20;  // 256 MiB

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

  void* h = nullptr;
  void* d = nullptr;
  checkCuda(cudaMallocHost(&h, bytes), "cudaMallocHost");
  checkCuda(cudaMalloc(&d, bytes), "cudaMalloc");

  cudaStream_t stream;
  checkCuda(cudaStreamCreate(&stream), "cudaStreamCreate");

  // Warmup
  for (int i = 0; i < warmup; i++) {
    checkCuda(cudaMemcpyAsync(d, h, bytes, cudaMemcpyHostToDevice, stream), "H2D warmup");
    checkCuda(cudaMemcpyAsync(h, d, bytes, cudaMemcpyDeviceToHost, stream), "D2H warmup");
  }
  checkCuda(cudaStreamSynchronize(stream), "warmup sync");

  cudaEvent_t start, stop;
  checkCuda(cudaEventCreate(&start), "event create start");
  checkCuda(cudaEventCreate(&stop), "event create stop");

  // H2D
  checkCuda(cudaEventRecord(start, stream), "event record start H2D");
  for (int i = 0; i < iters; i++) {
    checkCuda(cudaMemcpyAsync(d, h, bytes, cudaMemcpyHostToDevice, stream), "H2D");
  }
  checkCuda(cudaEventRecord(stop, stream), "event record stop H2D");
  checkCuda(cudaEventSynchronize(stop), "event sync stop H2D");
  float h2d_ms = 0.0f;
  checkCuda(cudaEventElapsedTime(&h2d_ms, start, stop), "event elapsed H2D");

  // D2H
  checkCuda(cudaEventRecord(start, stream), "event record start D2H");
  for (int i = 0; i < iters; i++) {
    checkCuda(cudaMemcpyAsync(h, d, bytes, cudaMemcpyDeviceToHost, stream), "D2H");
  }
  checkCuda(cudaEventRecord(stop, stream), "event record stop D2H");
  checkCuda(cudaEventSynchronize(stop), "event sync stop D2H");
  float d2h_ms = 0.0f;
  checkCuda(cudaEventElapsedTime(&d2h_ms, start, stop), "event elapsed D2H");

  double h2d_GBs = gb_per_s(bytes * (size_t)iters, h2d_ms);
  double d2h_GBs = gb_per_s(bytes * (size_t)iters, d2h_ms);

  std::printf(
      "{"
      "\"benchmark\":\"io_h2d_d2h\","
      "\"bytes\":%" PRIu64 ","
      "\"iters\":%d,"
      "\"h2d_time_ms\":%.6f,"
      "\"d2h_time_ms\":%.6f,"
      "\"h2d_GBs\":%.6f,"
      "\"d2h_GBs\":%.6f"
      "}\n",
      (uint64_t)bytes, iters, h2d_ms, d2h_ms, h2d_GBs, d2h_GBs);

  checkCuda(cudaEventDestroy(start), "event destroy start");
  checkCuda(cudaEventDestroy(stop), "event destroy stop");
  checkCuda(cudaStreamDestroy(stream), "cudaStreamDestroy");
  checkCuda(cudaFree(d), "cudaFree");
  checkCuda(cudaFreeHost(h), "cudaFreeHost");
  return 0;
}

