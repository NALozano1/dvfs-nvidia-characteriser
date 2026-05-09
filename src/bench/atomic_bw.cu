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

enum class Space { GLOBAL = 0, SHARED = 1 };

__global__ void atomic_global_kernel(unsigned long long* out, unsigned long long* counters, int iters, int contended) {
  unsigned int tid = (unsigned int)(blockIdx.x * blockDim.x + threadIdx.x);
  unsigned long long sum = 0;
  #pragma unroll 1
  for (int i = 0; i < iters; i++) {
    unsigned long long* addr = contended ? &counters[0] : &counters[tid & 1023];
    sum += atomicAdd((unsigned long long*)addr, 1ULL);
  }
  out[tid] = sum;
}

__global__ void atomic_shared_kernel(unsigned long long* out, int iters, int contended) {
  extern __shared__ unsigned long long sh[];
  unsigned int tid = (unsigned int)(blockIdx.x * blockDim.x + threadIdx.x);
  unsigned int lane = threadIdx.x;
  if (lane < 1024) sh[lane] = 0;
  __syncthreads();

  unsigned long long sum = 0;
  #pragma unroll 1
  for (int i = 0; i < iters; i++) {
    unsigned long long* addr = contended ? &sh[0] : &sh[lane & 1023];
    sum += atomicAdd((unsigned long long*)addr, 1ULL);
  }
  out[tid] = sum;
}

static const char* space_name(int space) { return space == 1 ? "shared" : "global"; }

int main(int argc, char** argv) {
  int warmup = 2;
  int iters = 1 << 18;
  int blocks = 0;
  int threads = 256;
  int space = 0;      // 0 global, 1 shared
  int contended = 1;  // 1 contended, 0 uncontended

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
    else if (a == "--space") space = std::atoi(need("--space").c_str());
    else if (a == "--contended") contended = std::atoi(need("--contended").c_str());
    else {
      std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
      return 2;
    }
  }

  cudaDeviceProp p{};
  checkCuda(cudaGetDeviceProperties(&p, 0), "cudaGetDeviceProperties");
  if (blocks <= 0) blocks = p.multiProcessorCount * 20;

  size_t n_threads = (size_t)blocks * (size_t)threads;
  unsigned long long* d_out = nullptr;
  checkCuda(cudaMalloc(&d_out, n_threads * sizeof(unsigned long long)), "cudaMalloc(d_out)");

  unsigned long long* d_counters = nullptr;
  if (space == 0) {
    checkCuda(cudaMalloc(&d_counters, 1024 * sizeof(unsigned long long)), "cudaMalloc(counters)");
    checkCuda(cudaMemset(d_counters, 0, 1024 * sizeof(unsigned long long)), "cudaMemset(counters)");
  }

  auto launch = [&]() {
    if (space == 1) {
      size_t sh_bytes = 1024 * sizeof(unsigned long long);
      atomic_shared_kernel<<<blocks, threads, sh_bytes>>>(d_out, iters, contended);
    } else {
      atomic_global_kernel<<<blocks, threads>>>(d_out, d_counters, iters, contended);
    }
  };

  for (int w = 0; w < warmup; w++) {
    launch();
  }
  checkCuda(cudaDeviceSynchronize(), "warmup sync");

  cudaEvent_t start, stop;
  checkCuda(cudaEventCreate(&start), "event create start");
  checkCuda(cudaEventCreate(&stop), "event create stop");
  checkCuda(cudaEventRecord(start), "event record start");
  launch();
  checkCuda(cudaEventRecord(stop), "event record stop");
  checkCuda(cudaEventSynchronize(stop), "event sync stop");

  float ms = 0.0f;
  checkCuda(cudaEventElapsedTime(&ms, start, stop), "event elapsed");

  double ops = (double)n_threads * (double)iters;
  double seconds = (double)ms / 1e3;
  double ops_s = ops / seconds;

  std::printf(
      "{"
      "\"benchmark\":\"atomic_bw\","
      "\"space\":\"%s\","
      "\"contended\":%d,"
      "\"blocks\":%d,"
      "\"threads\":%d,"
      "\"iters\":%d,"
      "\"n_threads\":%" PRIu64 ","
      "\"kernel_time_ms\":%.6f,"
      "\"ops\":%.0f,"
      "\"ops_s\":%.6f"
      "}\n",
      space_name(space), contended, blocks, threads, iters, (uint64_t)n_threads, ms, ops, ops_s);

  checkCuda(cudaEventDestroy(start), "event destroy start");
  checkCuda(cudaEventDestroy(stop), "event destroy stop");
  if (d_counters) checkCuda(cudaFree(d_counters), "cudaFree(counters)");
  checkCuda(cudaFree(d_out), "cudaFree(d_out)");
  return 0;
}

