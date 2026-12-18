#!/bin/bash
set -e
cd "$(dirname "$0")"
make -f Makefile.polus
mkdir -p jobs results

cat > jobs/mpi.lsf <<'JOB'
#BSUB -J mpi
#BSUB -n 20
#BSUB -q short
#BSUB -W 00:30
#BSUB -x
#BSUB -R "span[hosts=1] affinity[core(1)]"
#BSUB -o results/mpi.%J.out
#BSUB -e results/mpi.%J.err
source /polusfs/setenv/setup.SMPI
for P in 2 4 8 16 20; do
    for L in 1 pi; do
        for R in 1 2; do
            mpiexec -n $P ./mpi 840 $L $L $L 20
        done
    done
done
JOB

bsub < jobs/mpi.lsf
