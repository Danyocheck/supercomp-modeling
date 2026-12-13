MPICXX ?= mpicxx
CXXFLAGS ?= -O3 -std=c++11

all: mpi

mpi: mpi.cpp
	$(MPICXX) $(CXXFLAGS) mpi.cpp -o mpi

clean:
	rm -f mpi

.PHONY: all clean
