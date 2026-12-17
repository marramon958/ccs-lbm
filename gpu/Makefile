# The CCS kernels on the GPU. Host tests run anywhere; CUDA targets need nvcc.
#   make g2b            the six test flows on the GPU (needs nvcc)
#   make host-test      codec and cell-block tests on the CPU
CXX ?= c++
CC ?= cc
NVCC ?= nvcc
ARCH ?= sm_80            # sm_70 V100, sm_80 A100, sm_90 H100, sm_110 Jetson Thor (sm_101 before CUDA 13)
CXXFLAGS ?= -O2 -Wall -Wextra -std=c++17
NVFLAGS ?= -O3 -std=c++17 -arch=$(ARCH) -lineinfo
# bit identity with the host emulation and lbm_mx: no FMA contraction
NVFLAGS_D2Q9 ?= $(NVFLAGS) -fmad=false -Xcompiler -ffp-contract=off

mxq.o: ../mxq.c ../mxq.h
	$(CC) -O2 -std=c11 -c -o $@ ../mxq.c

test_codec: test_codec.cpp codec.h mxq.o
	$(CXX) $(CXXFLAGS) -o $@ test_codec.cpp mxq.o -lm

hw_ref.o: ../hw/hw_ref.c ../hw/hw_ref.h
	$(CC) -O2 -std=c11 -c -o $@ ../hw/hw_ref.c

test_cellblock: test_cellblock.cpp cellblock.h cellblock_tile.h codec.h hw_ref.o
	$(CXX) $(CXXFLAGS) -ffp-contract=off -o $@ test_cellblock.cpp hw_ref.o -lm

host-test: test_codec test_cellblock
	./test_codec
	./test_cellblock $(DUMPS)

test_warp: test_warp.cu warp.cuh codec.h
	$(NVCC) $(NVFLAGS) -o $@ test_warp.cu

# the six test flows on the GPU cell-block step; lbm_mx.c included unchanged
g2b_e0.o: g2b_e0.cu g2b_e0.h d2q9.h cellblock.h codec.h
	$(NVCC) $(NVFLAGS_D2Q9) -c -o $@ g2b_e0.cu

g2b: g2b_main.c g2b_e0.o g2b_e0.h ../lbm_mx.c ../verify.inc ../quant.h ../mxq.c ../mxq.h ../hw/hw_ref.c ../hw/hw_ref.h
	$(CC) -O2 -Wall -Wextra -std=c11 -D_DEFAULT_SOURCE -ffp-contract=off -c -o g2b_main.o g2b_main.c
	$(CC) -O2 -std=c11 -ffp-contract=off -c -o g2b_mxq.o ../mxq.c
	$(CC) -O2 -std=c11 -ffp-contract=off -c -o g2b_hw.o ../hw/hw_ref.c
	$(NVCC) -arch=$(ARCH) -o $@ g2b_main.o g2b_mxq.o g2b_hw.o g2b_e0.o -lm

gpu-test: test_warp
	./test_warp

clean:
	rm -f mxq.o hw_ref.o test_codec test_cellblock test_warp g2b g2b_e0.o g2b_main.o g2b_mxq.o g2b_hw.o

.PHONY: host-test gpu-test clean
