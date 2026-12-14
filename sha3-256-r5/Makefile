CC     ?= gcc
CFLAGS ?= -O3 -march=native -std=c11 -Wall -Wextra -pthread

.PHONY: all clean verify

all: r5_dickson_smash

r5_dickson_smash: r5_dickson_smash.c
	$(CC) $(CFLAGS) $< -o $@ -lm -pthread

verify: all
	python3 keccak_ref.py
	python3 verify_r5_witnesses.py

clean:
	rm -f r5_dickson_smash
