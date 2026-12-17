MODEL_DIR := models
MODEL_FILE := bert_medium_int8.tflite
MODEL_PROFILE := bert_stream_fe
TENSOR_ARENA_SIZE := 8000000
TARGET_PREFIX := riscv64-unknown-elf
USE_SOFTWARE_CFU := 0

# Link-time optimization for every object (application and TFLM).
# Same flags as COMMON_FLAGS in the Makefile, plus -flto.
override COMMON_FLAGS = -march=rv32im -mabi=ilp32 -mcmodel=medany -O3 -g -ffunction-sections -fdata-sections -fno-builtin --param ggc-min-expand=0 --param ggc-min-heapsize=1024000 -MMD -MP -flto
