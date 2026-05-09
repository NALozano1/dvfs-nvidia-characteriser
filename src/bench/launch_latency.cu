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

__global__ void tiny_kernel(int* out) {
  int tid = threadIdx.x + blockIdx.x * blockDim.x;
  if (tid == 0) out[0] += 1;
}

int main(int argc, char** argv) {
  int warmup = 100;
  int launches = 10000;
  int blocks = 1;
  int threads = 1;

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
    else if (a == "--launches") launches = std::atoi(need("--launches").c_str());
    else if (a == "--blocks") blocks = std::atoi(need("--blocks").c_str());
    else if (a == "--threads") threads = std::atoi(need("--threads").c_str());
    else {
      std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
      return 2;
    }
  }

  int* d_out = nullptr;
  checkCuda(cudaMalloc(&d_out, sizeof(int)), "cudaMalloc(d_out)");
  checkCuda(cudaMemset(d_out, 0, sizeof(int)), "cudaMemset(d_out)");

  for (int i = 0; i < warmup; i++) tiny_kernel<<<blocks, threads>>>(d_out);
  checkCuda(cudaDeviceSynchronize(), "warmup sync");

  cudaEvent_t start, stop;
  checkCuda(cudaEventCreate(&start), "event create start");
  checkCuda(cudaEventCreate(&stop), "event create stop");

  checkCuda(cudaEventRecord(start), "event record start");
  for (int i = 0; i < launches; i++) tiny_kernel<<<blocks, threads>>>(d_out);
  checkCuda(cudaEventRecord(stop), "event record stop");
  checkCuda(cudaEventSynchronize(stop), "event sync stop");

  float ms = 0.0f;
  checkCuda(cudaEventElapsedTime(&ms, start, stop), "event elapsed");

  double us_per_launch = (double)ms * 1000.0 / (double)launches;

  std::printf(
      "{"
      "\"benchmark\":\"launch_latency\","
      "\"warmup\":%d,"
      "\"launches\":%d,"
      "\"blocks\":%d,"
      "\"threads\":%d,"
      "\"total_time_ms\":%.6f,"
      "\"launch_latency_us\":%.6f"
      "}\n",
      warmup, launches, blocks, threads, ms, us_per_launch);

  checkCuda(cudaEventDestroy(start), "event destroy start");
  checkCuda(cudaEventDestroy(stop), "event destroy stop");
  checkCuda(cudaFree(d_out), "cudaFree(d_out)");
  return 0;
}

