#!/bin/bash
set -e
cd "$(dirname "$0")"
make -f Makefile.polus
mkdir -p jobs results

cat > jobs/omp.lsf <<'JOB'
#BSUB -J omp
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
                /polusfs/lsf/openmp/launchOpenMP.py ./omp $N $L $L $L 20
            done
        done
    done
done
JOB

bsub < jobs/omp.lsf

cat > jobs/seq.lsf <<'JOB'
#BSUB -J seq
#BSUB -n 1
#BSUB -q short
#BSUB -W 00:30
#BSUB -x
#BSUB -R "span[hosts=1] affinity[core(1)]"
#BSUB -o results/seq.%J.out
#BSUB -e results/seq.%J.err
for N in 128 256; do
    for L in 1 pi; do
        for R in $(seq 10); do
            ./seq $N $L $L $L 20
        done
    done
done
for L in 1 pi; do
    for R in $(seq 5); do
        ./seq 512 $L $L $L 20
    done
done
JOB

cat > jobs/seq_840.lsf <<'JOB'
#BSUB -J seq_840
#BSUB -n 1
#BSUB -q short
#BSUB -W 00:30
#BSUB -x
#BSUB -R "span[hosts=1] affinity[core(1)]"
#BSUB -o results/seq_840.%J.out
#BSUB -e results/seq_840.%J.err
for L in 1 pi; do
    for R in 1 2; do
        ./seq 840 $L $L $L 20
    done
done
JOB

cat > jobs/omp_840a.lsf <<'JOB'
#BSUB -J omp_840a
#BSUB -n 1
#BSUB -q short
#BSUB -W 00:30
#BSUB -x
#BSUB -R "span[hosts=1] affinity[core(20)]"
#BSUB -o results/omp_840a.%J.out
#BSUB -e results/omp_840a.%J.err
for T in 2 4; do
    export OMP_NUM_THREADS=$T
    for L in 1 pi; do
        for R in 1 2; do
            /polusfs/lsf/openmp/launchOpenMP.py ./omp 840 $L $L $L 20
        done
    done
done
JOB

cat > jobs/omp_840b.lsf <<'JOB'
#BSUB -J omp_840b
#BSUB -n 1
#BSUB -q short
#BSUB -W 00:30
#BSUB -x
#BSUB -R "span[hosts=1] affinity[core(20)]"
#BSUB -o results/omp_840b.%J.out
#BSUB -e results/omp_840b.%J.err
for T in 8 16 20 40; do
    export OMP_NUM_THREADS=$T
    for L in 1 pi; do
        for R in 1 2; do
            /polusfs/lsf/openmp/launchOpenMP.py ./omp 840 $L $L $L 20
        done
    done
done
JOB

for J in seq seq_840 omp_840a omp_840b; do
    bsub < jobs/$J.lsf
done
