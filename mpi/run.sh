#!/bin/bash
#SBATCH --job-name=wave_mpi
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --exclusive
#SBATCH --time=00:40:00
#SBATCH --output=results/
#SBATCH --error=results/


LAUNCH="srun -n"
for P in 1 4 8 16 32; do
    for L in 1 pi; do
        for N in 128 256 512; do
            for R in 1 2 3 4 5 6 7 8 9 10; do
                $LAUNCH $P ./mpi $N $L $L $L 20
            done
        done
    done
done