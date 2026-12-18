#!/bin/bash
#SBATCH --job-name=wave_hybrid
#SBATCH --partition=low
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=4
#SBATCH --exclusive
#SBATCH --time=00:40:00
#SBATCH --output=results/hybrid.%j.out
#SBATCH --error=results/hybrid.%j.err

set -eu
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"

for P in 1 2 4 8; do
    for L in 1 pi; do
        for N in 128 256 512; do
            for R in {1..10}; do
                srun -n "$P" -c "$OMP_NUM_THREADS" ./mpi+omp "$N" "$L" "$L" "$L" 20
            done
        done
    done
done
