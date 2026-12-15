# Host (x86) build of the BERT TFLM app, for fast functional checks.
#   make            -> build ./bert_host (first build compiles all of TFLM)
#   make src        -> re-copy tflite-micro + tflm_patches into build/src
#   ./bert_host dump | ./bert_host run [sample...]
SW      := ../Platform/sw
SRC     := build/src
OBJ     := build/obj
CXX     := g++
CC      := gcc
ARENA   ?= 8000000
VERIFY  ?= 1
FLAGS   := -O2 -g -MMD -MP -fno-exceptions -DTENSOR_ARENA_SIZE=$(ARENA) -DCFU_SOFTWARE_DEFINED -DHOST_SIM=1 -DFASTOPS_VERIFY=$(VERIFY) \
           -I. -I$(SW) -I$(SW)/app -I$(SW)/project -I$(SW)/models -I$(SRC) \
           -I$(SRC)/third_party/flatbuffers/include -I$(SRC)/third_party/gemmlowp -I$(SRC)/third_party/ruy
CXXFLAGS := $(FLAGS) -std=c++17 -fno-rtti
CFLAGS   := $(FLAGS)

TFLM_SRCS := $(shell find $(SRC) \( -name "*.cc" -o -name "*.c" \) 2>/dev/null | \
               grep -vE "_test.cc|_benchmark.cc|arc_mli|ethosu|/tools/|/examples/|fft2d|debug_log.cc|/testing/|test_helper|recording_|mock_|kernel_runner|conv_test_common|/testdata/|spectrogram|mfcc")
TFLM_OBJS := $(patsubst $(SRC)/%,$(OBJ)/tflm/%.o,$(TFLM_SRCS))
APP_SRCS  := host_main.cc host_npu.cc $(SW)/app/model_io.cc $(SW)/project/tflm_ops.cc \
             $(SW)/models/bert_stream_fe_profile.cc $(wildcard $(SW)/project/npu_*.cc) $(SW)/project/bert_plan.cc
APP_OBJS  := $(patsubst %,$(OBJ)/app/%.o,$(notdir $(APP_SRCS)))
vpath %.cc . $(SW)/app $(SW)/project $(SW)/models

bert_host: $(APP_OBJS) $(TFLM_OBJS)
	$(CXX) -o $@ $^ -lm

$(OBJ)/tflm/%.o: $(SRC)/%
	@mkdir -p $(dir $@)
	@if [[ "$<" == *.c ]]; then $(CC) $(CFLAGS) -c $< -o $@; else $(CXX) $(CXXFLAGS) -c $< -o $@; fi

$(OBJ)/app/%.cc.o: %.cc FORCE
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

# Re-sync patched kernels (tflm_patches) into the host source tree.
src:
	cp -r $(SW)/tflm_patches/. $(SRC)/
	perl -pi -e 's/AddEthosU/ \/\/ AddEthosU/g; s/AddAudio_Spectrogram/ \/\/ AddAudio_Spectrogram/g; s/AddMFCC/ \/\/ AddMFCC/g' $(SRC)/tensorflow/lite/micro/all_ops_resolver.cc

clean:
	rm -rf $(OBJ) bert_host

SHELL := /bin/bash
-include $(shell find $(OBJ) -name '*.d' 2>/dev/null)
FORCE:
.PHONY: src clean FORCE
