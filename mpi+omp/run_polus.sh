#!/bin/bash
set -e
cd "$(dirname "$0")"
make -f Makefile.polus
mkdir -p jobs results

cat > jobs/hybrid_840.lsf <<'JOB'
#BSUB -J hybrid_840
#BSUB -n 20
#BSUB -q short
#BSUB -W 00:30
#BSUB -x
#BSUB -R "span[hosts=1] affinity[core(1)]"
#BSUB -o results/hybrid_840.%J.out
#BSUB -e results/hybrid_840.%J.err
source /polusfs/setenv/setup.SMPI
export OMP_NUM_THREADS=2
for P in 2 4 8 16 20; do
    for L in 1 pi; do
        for R in 1 2; do
            mpiexec -n $P ./mpi+omp 840 $L $L $L 20
        done
    done
done
export OMP_NUM_THREADS=8
for L in 1 pi; do
    for R in 1 2; do
        mpiexec -n 20 ./mpi+omp 840 $L $L $L 20
    done
done
JOB

bsub < jobs/hybrid_840.lsf
