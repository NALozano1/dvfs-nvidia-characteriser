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
  int src = 0;
  int dst = 1;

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
    else if (a == "--src") src = std::atoi(need("--src").c_str());
    else if (a == "--dst") dst = std::atoi(need("--dst").c_str());
    else {
      std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
      return 2;
    }
  }

  int count = 0;
  checkCuda(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
  if (count < 2) {
    std::printf(
        "{"
        "\"benchmark\":\"io_p2p\","
        "\"status\":\"skipped\","
        "\"reason\":\"need_multi_gpu\""
        "}\n");
    return 0;
  }
  if (src < 0 || src >= count || dst < 0 || dst >= count || src == dst) {
    std::fprintf(stderr, "Invalid src/dst for device count=%d\n", count);
    return 2;
  }

  int canAccess = 0;
  checkCuda(cudaDeviceCanAccessPeer(&canAccess, dst, src), "cudaDeviceCanAccessPeer");
  if (!canAccess) {
    std::printf(
        "{"
        "\"benchmark\":\"io_p2p\","
        "\"status\":\"skipped\","
        "\"reason\":\"p2p_not_supported\","
        "\"src\":%d,"
        "\"dst\":%d"
        "}\n",
        src, dst);
    return 0;
  }

  checkCuda(cudaSetDevice(dst), "cudaSetDevice(dst)");
  checkCuda(cudaDeviceEnablePeerAccess(src, 0), "enable peer access");

  void* d_src = nullptr;
  void* d_dst = nullptr;

  checkCuda(cudaSetDevice(src), "cudaSetDevice(src)");
  checkCuda(cudaMalloc(&d_src, bytes), "cudaMalloc(d_src)");
  checkCuda(cudaMemset(d_src, 0, bytes), "cudaMemset(d_src)");

  checkCuda(cudaSetDevice(dst), "cudaSetDevice(dst)");
  checkCuda(cudaMalloc(&d_dst, bytes), "cudaMalloc(d_dst)");
  checkCuda(cudaMemset(d_dst, 0, bytes), "cudaMemset(d_dst)");

  cudaStream_t stream;
  checkCuda(cudaStreamCreate(&stream), "cudaStreamCreate");

  // Warmup
  for (int i = 0; i < warmup; i++) {
    checkCuda(cudaMemcpyPeerAsync(d_dst, dst, d_src, src, bytes, stream), "p2p warmup");
  }
  checkCuda(cudaStreamSynchronize(stream), "warmup sync");

  cudaEvent_t start, stop;
  checkCuda(cudaEventCreate(&start), "event create start");
  checkCuda(cudaEventCreate(&stop), "event create stop");

  checkCuda(cudaEventRecord(start, stream), "event record start");
  for (int i = 0; i < iters; i++) {
    checkCuda(cudaMemcpyPeerAsync(d_dst, dst, d_src, src, bytes, stream), "p2p");
  }
  checkCuda(cudaEventRecord(stop, stream), "event record stop");
  checkCuda(cudaEventSynchronize(stop), "event sync stop");

  float ms = 0.0f;
  checkCuda(cudaEventElapsedTime(&ms, start, stop), "event elapsed");

  double p2p_GBs = gb_per_s(bytes * (size_t)iters, ms);

  std::printf(
      "{"
      "\"benchmark\":\"io_p2p\","
      "\"status\":\"ok\","
      "\"src\":%d,"
      "\"dst\":%d,"
      "\"bytes\":%" PRIu64 ","
      "\"iters\":%d,"
      "\"time_ms\":%.6f,"
      "\"p2p_GBs\":%.6f"
      "}\n",
      src, dst, (uint64_t)bytes, iters, ms, p2p_GBs);

  checkCuda(cudaEventDestroy(start), "event destroy start");
  checkCuda(cudaEventDestroy(stop), "event destroy stop");
  checkCuda(cudaStreamDestroy(stream), "cudaStreamDestroy");

  checkCuda(cudaFree(d_dst), "cudaFree(d_dst)");
  checkCuda(cudaSetDevice(src), "cudaSetDevice(src)");
  checkCuda(cudaFree(d_src), "cudaFree(d_src)");
  return 0;
}

