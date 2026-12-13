MPICXX ?= mpicxx
CXXFLAGS ?= -O3 -std=c++11
OMPFLAGS ?= -fopenmp

all: mpi+omp

mpi+omp: mpi+omp.cpp
	$(MPICXX) $(CXXFLAGS) $(OMPFLAGS) mpi+omp.cpp -o mpi+omp

clean:
	rm -f mpi+omp

.PHONY: all clean
