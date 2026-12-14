CC     ?= gcc
CFLAGS ?= -O3 -std=gnu99 -Wall -Wextra -Wno-unused-function -Wno-unused-parameter

.PHONY: all freestanding clean test

all: sha3_r6_solver

sha3_r6_solver: sha3_r6_v16_final.c
	$(CC) $(CFLAGS) $< -o $@

freestanding: sha3_r6_v16_final.c
	$(CC) -O3 -fno-tree-vectorize -fno-ivopts -std=c99 -DYUKON_FREESTANDING -nostdlib -static -mgeneral-regs-only $< -o sha3_r6_solver_freestanding

test: sha3_r6_solver
	./sha3_r6_solver --full-check
	./sha3_r6_solver --demo-prefix 8

clean:
	rm -f sha3_r6_solver sha3_r6_solver_freestanding
