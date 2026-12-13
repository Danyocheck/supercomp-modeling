CXX = g++
CXXFLAGS ?= -O3 -std=c++11
OMPFLAGS ?= -fopenmp

all: omp

omp: omp.cpp
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) omp.cpp -o omp

clean:
	rm -f omp

.PHONY: all clean
