# Verilator full-CPU simulation: real CPU + cache bridges + NPU RTL running a
# real main.bin (DDR and UART modelled in sim_main.cpp). ~0.9M cycles/s.
#   make                      -> build obj/Vsim_top
#   make run BIN=../../Platform/build/sw/main.bin CYCLES=1500000000
# Env knobs: SIM_LAT_MIN/SIM_LAT_MAX (DDR latency), SIM_GAP (% ready/valid gaps),
#            SIM_SEED, SIM_UART_CYCLES (cycles per UART char, 0 = instant),
#            SIM_FILL=<seed> (random DDR contents before load, like a real board),
#            SIM_WLAT=<cycles> (DDR write response latency; 0 = immediate)
HW      := ../../Platform/hw/srcs
SRCS    := $(filter-out %/SoC.v,$(wildcard $(HW)/sources_1/imports/*.v)) $(HW)/NPU.v
BIN     ?= ../../Platform/build/sw/main.bin
CYCLES  ?= 1500000000
KEYS    ?= t

obj/Vsim_top: sim_top.v sim_main.cpp $(SRCS)
	verilator --cc --exe --build -j 2 -O3 --top-module sim_top -Wno-fatal -Wno-lint \
	  -Wno-style -Wno-MULTIDRIVEN -Wno-UNOPTFLAT --x-assign fast --x-initial fast \
	  -I$(HW)/sources_1/imports -I$(HW)/sources_1 -I$(HW) -Mdir obj \
	  sim_top.v $(SRCS) sim_main.cpp -CFLAGS "-O2"

# BootROM loads ../../../../boot/boot.hex relative to the working directory
run: obj/Vsim_top
	mkdir -p rt/boot rt/a/b/c/d
	cp ../../Platform/build/boot/boot.hex rt/boot/
	cd rt/a/b/c/d && ../../../../../obj/Vsim_top $(abspath $(BIN)) $(CYCLES) $(KEYS)

.PHONY: run
