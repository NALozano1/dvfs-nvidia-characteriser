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

__global__ void shmem_bw_kernel(float* out, int iters, int stride) {
  extern __shared__ float sh[];
  int tid = threadIdx.x;
  int gtid = blockIdx.x * blockDim.x + tid;
  int n = blockDim.x;

  // init
  for (int i = tid; i < n; i += blockDim.x) sh[i] = (float)i * 0.001f;
  __syncthreads();

  float acc = 0.0f;
  int idx = (tid * stride) & (n - 1);
  #pragma unroll 1
  for (int it = 0; it < iters; it++) {
    acc += sh[idx];
    sh[idx] = acc;
    idx = (idx + stride) & (n - 1);
  }
  out[gtid] = acc;
}

int main(int argc, char** argv) {
  int warmup = 2;
  int iters = 1 << 20;
  int blocks = 0;
  int threads = 256;  // must be power-of-two for simple mask
  int stride = 1;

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
    else if (a == "--stride") stride = std::atoi(need("--stride").c_str());
    else {
      std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
      return 2;
    }
  }

  // enforce power-of-two threads for masking
  if ((threads & (threads - 1)) != 0) threads = 256;
  if (stride <= 0) stride = 1;

  cudaDeviceProp p{};
  checkCuda(cudaGetDeviceProperties(&p, 0), "cudaGetDeviceProperties");
  if (blocks <= 0) blocks = p.multiProcessorCount * 20;

  size_t n_threads = (size_t)blocks * (size_t)threads;
  float* d = nullptr;
  checkCuda(cudaMalloc(&d, n_threads * sizeof(float)), "cudaMalloc");

  size_t sh_bytes = (size_t)threads * sizeof(float);
  for (int w = 0; w < warmup; w++) shmem_bw_kernel<<<blocks, threads, sh_bytes>>>(d, iters, stride);
  checkCuda(cudaDeviceSynchronize(), "warmup sync");

  cudaEvent_t start, stop;
  checkCuda(cudaEventCreate(&start), "event create start");
  checkCuda(cudaEventCreate(&stop), "event create stop");
  checkCuda(cudaEventRecord(start), "event record start");
  shmem_bw_kernel<<<blocks, threads, sh_bytes>>>(d, iters, stride);
  checkCuda(cudaEventRecord(stop), "event record stop");
  checkCuda(cudaEventSynchronize(stop), "event sync stop");

  float ms = 0.0f;
  checkCuda(cudaEventElapsedTime(&ms, start, stop), "event elapsed");

  // One load + one store of 4 bytes per iter per thread.
  double bytes = (double)n_threads * (double)iters * 8.0;
  double seconds = (double)ms / 1e3;
  double bw_GBs = (bytes / seconds) / 1e9;

  std::printf(
      "{"
      "\"benchmark\":\"shmem_bw_stride\","
      "\"blocks\":%d,"
      "\"threads\":%d,"
      "\"iters\":%d,"
      "\"stride\":%d,"
      "\"n_threads\":%" PRIu64 ","
      "\"kernel_time_ms\":%.6f,"
      "\"bytes_est\":%.0f,"
      "\"bw_GBs_est\":%.6f"
      "}\n",
      blocks, threads, iters, stride, (uint64_t)n_threads, ms, bytes, bw_GBs);

  checkCuda(cudaEventDestroy(start), "event destroy start");
  checkCuda(cudaEventDestroy(stop), "event destroy stop");
  checkCuda(cudaFree(d), "cudaFree");
  return 0;
}

