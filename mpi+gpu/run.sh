#!/bin/bash

source /polusfs/setenv/setup.SMPI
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

for P in 1 2; do
    for N in 128 256 512 840; do
        for L in 1 pi; do
            mpiexec -n $P ./mpi+gpu $N $L $L $L 20
        done
    done
done
JOB

bsub < jobs/mpi+gpu.lsf
