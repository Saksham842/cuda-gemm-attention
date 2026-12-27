# Makefile for cuda-gemm-attention (Target: NVIDIA Tesla T4, sm_75)
NVCC  = nvcc
ARCH  = -arch=sm_75
FLAGS = -O3 -std=c++17 -Iinclude
LIBS  = -lcublas

BUILD_DIR = build

.PHONY: all 01_naive 02_coalesced 03_smem_tiled 04_reg_blocked 04b_reg_blocked_padded 05_wmma_fp16 05b_wmma_tiled 06_tiled_attention 06b_tiled_attention_reg_blocked 06c_tiled_attention_wmma test_edge sass run_all clean

all: 01_naive 02_coalesced 03_smem_tiled 04_reg_blocked 04b_reg_blocked_padded 05_wmma_fp16 05b_wmma_tiled 06_tiled_attention 06b_tiled_attention_reg_blocked 06c_tiled_attention_wmma

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

01_naive: src/01_naive_sgemm.cu include/cuda_utils.cuh | $(BUILD_DIR)
	$(NVCC) $(FLAGS) $(ARCH) $< -o $(BUILD_DIR)/01_naive $(LIBS)

02_coalesced: src/02_coalesced_sgemm.cu include/cuda_utils.cuh | $(BUILD_DIR)
	$(NVCC) $(FLAGS) $(ARCH) $< -o $(BUILD_DIR)/02_coalesced $(LIBS)

03_smem_tiled: src/03_smem_tiled_sgemm.cu include/cuda_utils.cuh | $(BUILD_DIR)
	$(NVCC) $(FLAGS) $(ARCH) $< -o $(BUILD_DIR)/03_smem_tiled $(LIBS)

04_reg_blocked: src/04_reg_blocked.cu include/cuda_utils.cuh | $(BUILD_DIR)
	$(NVCC) $(FLAGS) $(ARCH) $< -o $(BUILD_DIR)/04_reg_blocked $(LIBS)

04b_reg_blocked_padded: src/04b_reg_blocked_padded.cu include/cuda_utils.cuh | $(BUILD_DIR)
	$(NVCC) $(FLAGS) $(ARCH) $< -o $(BUILD_DIR)/04b_reg_blocked_padded $(LIBS)

05_wmma_fp16: src/05_wmma_fp16.cu include/cuda_utils.cuh | $(BUILD_DIR)
	$(NVCC) $(FLAGS) $(ARCH) $< -o $(BUILD_DIR)/05_wmma_fp16 $(LIBS)

05b_wmma_tiled: src/05b_wmma_tiled.cu include/cuda_utils.cuh | $(BUILD_DIR)
	$(NVCC) $(FLAGS) $(ARCH) $< -o $(BUILD_DIR)/05b_wmma_tiled $(LIBS)

06_tiled_attention: src/06_tiled_attention.cu include/cuda_utils.cuh | $(BUILD_DIR)
	$(NVCC) $(FLAGS) $(ARCH) $< -o $(BUILD_DIR)/06_tiled_attention $(LIBS)

06b_tiled_attention_reg_blocked: src/06b_tiled_attention_reg_blocked.cu include/cuda_utils.cuh | $(BUILD_DIR)
	$(NVCC) $(FLAGS) $(ARCH) $< -o $(BUILD_DIR)/06b_tiled_attention_reg_blocked $(LIBS)

06c_tiled_attention_wmma: src/06c_tiled_attention_wmma.cu include/cuda_utils.cuh | $(BUILD_DIR)
	$(NVCC) $(FLAGS) $(ARCH) $< -o $(BUILD_DIR)/06c_tiled_attention_wmma $(LIBS)

test_edge: 04b_reg_blocked_padded 05b_wmma_tiled 06_tiled_attention 06b_tiled_attention_reg_blocked 06c_tiled_attention_wmma
	@echo "=== GEMM Non-Square, Sub-Tile & 4090 Edge Tests ==="
	./$(BUILD_DIR)/04b_reg_blocked_padded 4090
	./$(BUILD_DIR)/04b_reg_blocked_padded 1023 2049 513
	./$(BUILD_DIR)/04b_reg_blocked_padded 256 4096 128
	./$(BUILD_DIR)/04b_reg_blocked_padded 17 31 19
	./$(BUILD_DIR)/05b_wmma_tiled 4090
	./$(BUILD_DIR)/05b_wmma_tiled 1023 2049 513
	./$(BUILD_DIR)/05b_wmma_tiled 256 4096 128
	./$(BUILD_DIR)/05b_wmma_tiled 17 31 19
	@echo "=== Attention Non-Tile-Aligned Tests ==="
	./$(BUILD_DIR)/06_tiled_attention 2047 --heads 4
	./$(BUILD_DIR)/06_tiled_attention 96 --heads 4
	./$(BUILD_DIR)/06_tiled_attention 128 --heads 4
	./$(BUILD_DIR)/06b_tiled_attention_reg_blocked 2047 --heads 4
	./$(BUILD_DIR)/06c_tiled_attention_wmma 2047 --heads 4

sass: 05_wmma_fp16 05b_wmma_tiled
	@echo "=== 05_wmma_fp16 SASS (LDSM / HMMA) ==="
	cuobjdump -sass $(BUILD_DIR)/05_wmma_fp16 | grep -E "LDSM|HMMA" | head -n 20
	@echo "=== 05b_wmma_tiled SASS (LDSM / HMMA) ==="
	cuobjdump -sass $(BUILD_DIR)/05b_wmma_tiled | grep -E "LDSM|HMMA" | head -n 20

run_all: all
	@for bin in $(BUILD_DIR)/*; do \
		echo "=== Running $$bin ==="; \
		./$$bin; \
	done

clean:
	rm -rf $(BUILD_DIR)
