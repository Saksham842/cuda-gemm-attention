# Makefile for cuda-gemm-attention
# Default target architecture: NVIDIA Tesla T4 (sm_75)
ARCH ?= sm_75
NVCC ?= nvcc

NVCC_FLAGS := -O3 -std=c++17 -arch=$(ARCH) -Iinclude --use_fast_math -lineinfo
LDFLAGS    := -lcublas

BIN_DIR := bin
SRC_DIR := src

SRCS := $(wildcard $(SRC_DIR)/*.cu)
BINS := $(patsubst $(SRC_DIR)/%.cu,$(BIN_DIR)/%,$(SRCS))

.PHONY: all clean run_all

all: $(BINS)

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

$(BIN_DIR)/%: $(SRC_DIR)/%.cu include/cuda_utils.cuh | $(BIN_DIR)
	$(NVCC) $(NVCC_FLAGS) $< -o $@ $(LDFLAGS)

run_all: all
	@for bin in $(BINS); do \
		echo "=== Running $$bin ==="; \
		./$$bin; \
	done

clean:
	rm -rf $(BIN_DIR)
