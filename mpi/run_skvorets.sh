#!/bin/bash
#SBATCH --job-name=mpi
#SBATCH --partition=low
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --exclusive
#SBATCH --time=00:40:00
#SBATCH --output=results/mpi.%j.out
#SBATCH --error=results/mpi.%j.err

for N in 128 256 512; do
    for P in 1 4 8 16 32; do
        for L in 1 pi; do
            for R in $(seq 10); do
                srun -n $P --cpu-bind=cores ./mpi $N $L $L $L 20
            done
        done
    done
done
