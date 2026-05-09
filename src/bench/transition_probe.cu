#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>

static void checkCuda(cudaError_t e, const char* msg) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "{\"status\":\"error\",\"error\":\"%s: %s\"}\n", msg, cudaGetErrorString(e));
    std::fflush(stderr);
    std::exit(1);
  }
}

__global__ void tiny_kernel(int* out) {
  int tid = threadIdx.x + blockIdx.x * blockDim.x;
  if (tid == 0) out[0] += 1;
}

// Very small JSON helper: extracts string value for "cmd" and int value for a key.
static std::string json_get_str(const std::string& s, const char* key) {
  std::string k = std::string("\"") + key + "\"";
  auto p = s.find(k);
  if (p == std::string::npos) return "";
  p = s.find(':', p);
  if (p == std::string::npos) return "";
  p = s.find('"', p);
  if (p == std::string::npos) return "";
  auto q = s.find('"', p + 1);
  if (q == std::string::npos) return "";
  return s.substr(p + 1, q - (p + 1));
}

static long long json_get_int(const std::string& s, const char* key, long long defv) {
  std::string k = std::string("\"") + key + "\"";
  auto p = s.find(k);
  if (p == std::string::npos) return defv;
  p = s.find(':', p);
  if (p == std::string::npos) return defv;
  p += 1;
  while (p < s.size() && (s[p] == ' ' || s[p] == '\t')) p++;
  char* endp = nullptr;
  long long v = std::strtoll(s.c_str() + p, &endp, 10);
  if (endp == s.c_str() + p) return defv;
  return v;
}

static void do_warmup(int* d_out, int iters) {
  for (int i = 0; i < iters; i++) tiny_kernel<<<1, 1>>>(d_out);
  checkCuda(cudaDeviceSynchronize(), "warmup sync");
}

static double measure_single_launch_us(int* d_out) {
  cudaEvent_t start, stop;
  checkCuda(cudaEventCreate(&start), "event create start");
  checkCuda(cudaEventCreate(&stop), "event create stop");
  checkCuda(cudaEventRecord(start), "event record start");
  tiny_kernel<<<1, 1>>>(d_out);
  checkCuda(cudaEventRecord(stop), "event record stop");
  checkCuda(cudaEventSynchronize(stop), "event sync stop");
  float ms = 0.0f;
  checkCuda(cudaEventElapsedTime(&ms, start, stop), "event elapsed");
  checkCuda(cudaEventDestroy(start), "event destroy start");
  checkCuda(cudaEventDestroy(stop), "event destroy stop");
  return (double)ms * 1000.0;
}

static double measure_first_kernel_ms(int* d_out, int iters) {
  cudaEvent_t start, stop;
  checkCuda(cudaEventCreate(&start), "event create start");
  checkCuda(cudaEventCreate(&stop), "event create stop");
  checkCuda(cudaEventRecord(start), "event record start");
  for (int i = 0; i < iters; i++) tiny_kernel<<<1, 1>>>(d_out);
  checkCuda(cudaEventRecord(stop), "event record stop");
  checkCuda(cudaEventSynchronize(stop), "event sync stop");
  float ms = 0.0f;
  checkCuda(cudaEventElapsedTime(&ms, start, stop), "event elapsed");
  checkCuda(cudaEventDestroy(start), "event destroy start");
  checkCuda(cudaEventDestroy(stop), "event destroy stop");
  return (double)ms;
}

int main() {
  int* d_out = nullptr;
  checkCuda(cudaMalloc(&d_out, sizeof(int)), "cudaMalloc(d_out)");
  checkCuda(cudaMemset(d_out, 0, sizeof(int)), "cudaMemset(d_out)");

  std::ios::sync_with_stdio(false);
  std::cin.tie(nullptr);

  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.empty()) continue;
    std::string cmd = json_get_str(line, "cmd");
    if (cmd == "exit") {
      std::cout << "{\"status\":\"ok\",\"cmd\":\"exit\"}\n";
      std::cout.flush();
      break;
    } else if (cmd == "warmup") {
      int iters = (int)json_get_int(line, "iters", 100);
      do_warmup(d_out, iters);
      std::cout << "{\"status\":\"ok\",\"cmd\":\"warmup\",\"iters\":" << iters << "}\n";
      std::cout.flush();
    } else if (cmd == "single_launch") {
      (void)json_get_int(line, "n", 1);
      double us = measure_single_launch_us(d_out);
      std::cout << "{\"status\":\"ok\",\"cmd\":\"single_launch\",\"single_launch_us\":" << us << "}\n";
      std::cout.flush();
    } else if (cmd == "first_kernel") {
      int iters = (int)json_get_int(line, "iters", 1000);
      double ms = measure_first_kernel_ms(d_out, iters);
      std::cout << "{\"status\":\"ok\",\"cmd\":\"first_kernel\",\"iters\":" << iters << ",\"first_kernel_ms\":" << ms << "}\n";
      std::cout.flush();
    } else {
      std::cout << "{\"status\":\"error\",\"error\":\"unknown_cmd\"}\n";
      std::cout.flush();
    }
  }

  checkCuda(cudaFree(d_out), "cudaFree(d_out)");
  return 0;
}

