CXX      ?= g++
CXXFLAGS ?= -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra -Wno-unused-parameter

.PHONY: all clean verify

all: pallas_collide

pallas_collide: pallas_collide.cpp pallas_constants.hpp
	$(CXX) $(CXXFLAGS) pallas_collide.cpp -o $@

verify: all
	python3 verify_witnesses.py

clean:
	rm -f pallas_collide
