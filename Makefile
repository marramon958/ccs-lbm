CC ?= cc
# -ffp-contract=off: no fused multiply-add, so results do not depend on the
# machine (clang on ARM fuses by default; gcc on x86 does not)
CFLAGS ?= -O2 -Wall -Wextra -std=c11 -D_DEFAULT_SOURCE -ffp-contract=off

all: lbm_mx

# make ZFP=1: also the ZFP baseline (--store zfpR), libzfp in ZFP_DIR
ZFP_DIR ?= $(HOME)/.local
ifeq ($(ZFP),1)
ZFP_FLAGS = -DLBM_ZFP -I$(ZFP_DIR)/include
ZFP_LIBS = -L$(ZFP_DIR)/lib -lzfp
endif

lbm_mx: lbm_mx.c verify.inc quant.h mxq.c mxq.h hw/hw_ref.c hw/hw_ref.h
	$(CC) $(CFLAGS) $(ZFP_FLAGS) -o $@ lbm_mx.c mxq.c hw/hw_ref.c $(ZFP_LIBS) -lm

tests/test_mxq: tests/test_mxq.c mxq.c mxq.h quant.h
	$(CC) $(CFLAGS) -Wno-unused-function -o $@ tests/test_mxq.c mxq.c -lm

test: tests/test_mxq
	./tests/test_mxq

clean:
	rm -f lbm_mx tests/test_mxq

.PHONY: all test clean
