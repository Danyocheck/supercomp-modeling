ARCH      ?= sm_60
HOST_COMP ?= mpicc
NVFLAGS   ?= -O3 -std=c++11

export OMPI_CC  = gcc
export OMPI_CXX = g++

all: mpi+gpu

mpi+gpu: mpi+gpu.cu
	nvcc $(NVFLAGS) -arch=$(ARCH) -ccbin $(HOST_COMP) mpi+gpu.cu -o mpi+gpu -lstdc++ -lm

clean:
	rm -f mpi+gpu

.PHONY: all clean
