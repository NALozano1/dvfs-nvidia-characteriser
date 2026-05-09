CUDA_HOME ?=
NVCC ?= nvcc

ifneq ($(strip $(CUDA_HOME)),)
NVCC := $(CUDA_HOME)/bin/nvcc
endif

BIN_DIR := bin
SRC_DIR := src/bench

CUDA_ARCH ?= 86
NVCCFLAGS := -O3 -lineinfo -std=c++17 -arch=sm_$(CUDA_ARCH)

TARGETS := \
	$(BIN_DIR)/mem_bw \
	$(BIN_DIR)/fp32_fma \
	$(BIN_DIR)/fp64_fma \
	$(BIN_DIR)/int32_mad \
	$(BIN_DIR)/int64_ops \
	$(BIN_DIR)/sfu_ops \
	$(BIN_DIR)/atomic_bw \
	$(BIN_DIR)/shmem_bw_stride \
	$(BIN_DIR)/memcpy_d2d \
	$(BIN_DIR)/mem_read_only \
	$(BIN_DIR)/mem_write_only \
	$(BIN_DIR)/launch_latency \
	$(BIN_DIR)/io_h2d_d2h \
	$(BIN_DIR)/io_p2p \
	$(BIN_DIR)/tensor_gemm \
	$(BIN_DIR)/transition_probe \
	$(BIN_DIR)/device_query

.PHONY: all clean

all: $(TARGETS)

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

$(BIN_DIR)/%: $(SRC_DIR)/%.cu | $(BIN_DIR)
	$(NVCC) $(NVCCFLAGS) -o $@ $<

clean:
	rm -rf $(BIN_DIR)

