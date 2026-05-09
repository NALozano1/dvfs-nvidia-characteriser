#include <cuda_runtime.h>

#include <cinttypes>
#include <cstdio>
#include <cstdlib>

static void checkCuda(cudaError_t e, const char* msg) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "CUDA error: %s: %s\n", msg, cudaGetErrorString(e));
    std::exit(1);
  }
}

static void json_escape_str(const char* s) {
  std::putchar('"');
  for (; s && *s; ++s) {
    if (*s == '"' || *s == '\\')
      std::putchar('\\');
    if ((unsigned char)*s < 0x20) {
      std::printf("\\u%04x", (unsigned char)*s);
    } else {
      std::putchar(*s);
    }
  }
  std::putchar('"');
}

static void print_uuid_hex(const cudaUUID_t& u) {
  std::putchar('"');
  for (int i = 0; i < 16; i++) {
    std::printf("%02x", (unsigned char)u.bytes[i]);
  }
  std::putchar('"');
}

int main() {
  int dev = 0;
  checkCuda(cudaGetDevice(&dev), "cudaGetDevice");
  cudaDeviceProp p{};
  checkCuda(cudaGetDeviceProperties(&p, dev), "cudaGetDeviceProperties");

  int cc_major = 0, cc_minor = 0;
  checkCuda(cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev), "cc major");
  checkCuda(cudaDeviceGetAttribute(&cc_minor, cudaDevAttrComputeCapabilityMinor, dev), "cc minor");

  int l2_attr = 0;
  (void)cudaDeviceGetAttribute(&l2_attr, cudaDevAttrL2CacheSize, dev);

  std::printf("{");
  std::printf("\"device\":%d,", dev);
  std::printf("\"name\":");
  json_escape_str(p.name);
  std::printf(",\"uuid_hex\":");
  print_uuid_hex(p.uuid);
  std::printf(",\"totalGlobalMem\":%" PRIu64, (uint64_t)p.totalGlobalMem);
  std::printf(",\"multiProcessorCount\":%d", p.multiProcessorCount);
  std::printf(",\"maxThreadsPerMultiProcessor\":%d", p.maxThreadsPerMultiProcessor);
  std::printf(",\"warpSize\":%d", p.warpSize);
  std::printf(",\"regsPerMultiprocessor\":%d", p.regsPerMultiprocessor);
  std::printf(",\"regsPerBlock\":%d", p.regsPerBlock);
  std::printf(",\"sharedMemPerBlock\":%zu", (size_t)p.sharedMemPerBlock);
  std::printf(",\"sharedMemPerMultiprocessor\":%zu", (size_t)p.sharedMemPerMultiprocessor);
  std::printf(",\"maxThreadsPerBlock\":%d", p.maxThreadsPerBlock);
  std::printf(",\"maxThreadsDim\":[%d,%d,%d]", p.maxThreadsDim[0], p.maxThreadsDim[1], p.maxThreadsDim[2]);
  std::printf(",\"maxGridSize\":[%d,%d,%d]", p.maxGridSize[0], p.maxGridSize[1], p.maxGridSize[2]);
  std::printf(",\"memoryBusWidth\":%d", p.memoryBusWidth);
  std::printf(",\"memoryClockRate_kHz\":%d", p.memoryClockRate);
  std::printf(",\"clockRate_kHz\":%d", p.clockRate);
  std::printf(",\"l2CacheSize\":%d", p.l2CacheSize);
  std::printf(",\"pciBusID\":%d,\"pciDeviceID\":%d,\"pciDomainID\":%d", p.pciBusID, p.pciDeviceID, p.pciDomainID);
  std::printf(",\"computeCapability\":{\"major\":%d,\"minor\":%d}", cc_major, cc_minor);
  std::printf(",\"cudaDevAttrL2CacheSize\":%d", l2_attr);
  std::printf("}\n");
  return 0;
}
