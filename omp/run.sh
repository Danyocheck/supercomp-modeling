#!/bin/bash
set -e

make
mkdir -p jobs results

cat > jobs/omp.lsf <<'EOF'
#BSUB -J wave_omp
#BSUB -n 1
#BSUB -q short
#BSUB -W 00:30
#BSUB -x
#BSUB -m polus-c4-ib
#BSUB -R "span[hosts=1] affinity[core(8)]"
#BSUB -o results/omp.%J.out
#BSUB -e results/omp.%J.err

for T in 1 2 4 8; do
    export OMP_NUM_THREADS=$T
    for L in 1 pi; do
        for N in 128 256 512; do
            for R in 1 2 3; do
                /polusfs/lsf/openmp/launchOpenMP.py ./omp "$N" "$L" "$L" "$L" 20
            done
        done
    done
done
EOF

bsub < jobs/omp.lsf
