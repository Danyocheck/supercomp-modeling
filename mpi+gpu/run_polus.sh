#!/bin/bash

set -e
cd "$(dirname "$0")"
make -f Makefile.polus
mkdir -p jobs results

cat > jobs/mpi+gpu.lsf <<'JOB'
#BSUB -J mpi+gpu
#BSUB -n 2
#BSUB -q short
#BSUB -W 00:30
#BSUB -x
#BSUB -R "span[hosts=1]"
#BSUB -gpu "num=2:mode=exclusive_process"
#BSUB -o results/mpi+gpu.%J.out
#BSUB -e results/mpi+gpu.%J.err
source /polusfs/setenv/setup.SMPI
for P in 1 2; do
    for N in 128 256; do for L in 1 pi; do for R in $(seq 10); do mpiexec -n $P ./mpi+gpu $N $L $L $L 20; done; done; done
    for N in 512 840; do for L in 1 pi; do for R in $(seq 5);  do mpiexec -n $P ./mpi+gpu $N $L $L $L 20; done; done; done
done
JOB

bsub < jobs/mpi+gpu.lsf
