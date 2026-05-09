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

enum class Mode { RSQRT, SIN_COS, EXP_LOG };

__device__ __forceinline__ float do_op(Mode m, float x) {
  if (m == Mode::RSQRT) {
    return rsqrtf(x);
  }
  if (m == Mode::SIN_COS) {
    return sinf(x) + cosf(x);
  }
  // EXP_LOG
  return logf(expf(x));
}

__global__ void sfu_kernel(float* out, int iters, int mode) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  float x = 1.0f + 0.000001f * (float)(tid & 1023);
  float acc0 = x, acc1 = x + 0.1f, acc2 = x + 0.2f, acc3 = x + 0.3f;

  Mode m = Mode::RSQRT;
  if (mode == 1) m = Mode::SIN_COS;
  if (mode == 2) m = Mode::EXP_LOG;

  #pragma unroll 1
  for (int i = 0; i < iters; i++) {
    acc0 = do_op(m, acc0);
    acc1 = do_op(m, acc1);
    acc2 = do_op(m, acc2);
    acc3 = do_op(m, acc3);
    // keep values in a sane range
    acc0 = acc0 * 0.999999f + 0.000001f;
    acc1 = acc1 * 0.999999f + 0.000001f;
    acc2 = acc2 * 0.999999f + 0.000001f;
    acc3 = acc3 * 0.999999f + 0.000001f;
  }
  out[tid] = acc0 + acc1 + acc2 + acc3;
}

static const char* mode_name(int mode) {
  if (mode == 0) return "rsqrt";
  if (mode == 1) return "sin_cos";
  if (mode == 2) return "exp_log";
  return "unknown";
}

int main(int argc, char** argv) {
  int warmup = 2;
  int iters = 1 << 20;
  int blocks = 0;
  int threads = 256;
  int mode = 0;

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
    else if (a == "--mode") mode = std::atoi(need("--mode").c_str());
    else {
      std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
      return 2;
    }
  }

  cudaDeviceProp p{};
  checkCuda(cudaGetDeviceProperties(&p, 0), "cudaGetDeviceProperties");
  if (blocks <= 0) blocks = p.multiProcessorCount * 20;

  size_t n_threads = (size_t)blocks * (size_t)threads;
  float* d = nullptr;
  checkCuda(cudaMalloc(&d, n_threads * sizeof(float)), "cudaMalloc");

  for (int w = 0; w < warmup; w++) sfu_kernel<<<blocks, threads>>>(d, iters, mode);
  checkCuda(cudaDeviceSynchronize(), "warmup sync");

  cudaEvent_t start, stop;
  checkCuda(cudaEventCreate(&start), "event create start");
  checkCuda(cudaEventCreate(&stop), "event create stop");
  checkCuda(cudaEventRecord(start), "event record start");
  sfu_kernel<<<blocks, threads>>>(d, iters, mode);
  checkCuda(cudaEventRecord(stop), "event record stop");
  checkCuda(cudaEventSynchronize(stop), "event sync stop");

  float ms = 0.0f;
  checkCuda(cudaEventElapsedTime(&ms, start, stop), "event elapsed");

  // Treat each do_op as one "sfu op" and we do 4 per iter per thread.
  double ops = (double)n_threads * (double)iters * 4.0;
  double seconds = (double)ms / 1e3;
  double ops_s = ops / seconds;

  std::printf(
      "{"
      "\"benchmark\":\"sfu_ops\","
      "\"mode\":\"%s\","
      "\"blocks\":%d,"
      "\"threads\":%d,"
      "\"iters\":%d,"
      "\"n_threads\":%" PRIu64 ","
      "\"kernel_time_ms\":%.6f,"
      "\"ops\":%.0f,"
      "\"ops_s\":%.6f"
      "}\n",
      mode_name(mode), blocks, threads, iters, (uint64_t)n_threads, ms, ops, ops_s);

  checkCuda(cudaEventDestroy(start), "event destroy start");
  checkCuda(cudaEventDestroy(stop), "event destroy stop");
  checkCuda(cudaFree(d), "cudaFree");
  return 0;
}

