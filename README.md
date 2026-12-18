# Суперкомпьютерное моделирование и технологии

Численное решение трёхмерного волнового уравнения (вариант 1) и распараллеливание программы
с помощью OpenMP, MPI, MPI + OpenMP и MPI + CUDA.

## Постановка задачи

В области $[0, L_x] \times [0, L_y] \times [0, L_z]$ решается уравнение

$$u_{tt} = \Delta u$$

с однородными условиями первого рода на всех гранях. Аналитическое решение:

$$u_{an} = \sin\frac{\pi x}{L_x}\,\sin\frac{\pi y}{L_y}\,\sin\frac{\pi z}{L_z}\,\cos(a_t t),\qquad
a_t = \pi\sqrt{\frac{1}{L_x^2} + \frac{1}{L_y^2} + \frac{1}{L_z^2}}.$$

Используется явная схема «крест» с семиточечным лапласианом на сетке $N^3$ и шагом
$\tau = 0.5\,\tau_{\max}$. Программа делает $K$ шагов по времени (по умолчанию 20) и печатает
время расчёта и максимальную погрешность по всем узлам и слоям.

## Репозиторий

```
omp/       seq.cpp       последовательная программа
           omp.cpp       OpenMP
mpi/       mpi.cpp       MPI
mpi+omp/   mpi+omp.cpp   MPI + OpenMP
mpi+gpu/   mpi+gpu.cu    MPI + CUDA
```

Рядом с исходниками лежат `Makefile.polus` и `run_polus.sh` для IBM Polus,
а в `mpi` и `mpi+omp` ещё `Makefile.skvorets` и `run_skvorets.sh` для кластера «Скворец».

## Параметры запуска

```
<программа> N Lx Ly Lz [K] [T]
```

- `N` — число отрезков сетки по каждой оси;
- `Lx Ly Lz` — размеры области, число или `pi`;
- `K` — число шагов по времени, по умолчанию 20;
- `T` — конечное время; если задано, то $\tau = T / K$.

## IBM Polus

POWER8, GCC 4.8.5, Spectrum MPI 10.1, CUDA 10.2, очередь LSF.

```bash
source /polusfs/setenv/setup.SMPI
cd mpi+gpu
./run_polus.sh
```

Скрипт собирает программу через `make -f Makefile.polus` и ставит задачи в очередь `bsub`,
вывод попадает в `results/`. Для MPI + CUDA можно задать `ARCH` (по умолчанию `sm_60`) и `HOST_COMP` (`mpicc`).

- `omp/run_polus.sh` — OpenMP на сетках 128³–512³ (1–8 нитей), последовательная программа и OpenMP на сетке 840³;
- `mpi/run_polus.sh` — MPI на сетке 840³, 2–20 процессов;
- `mpi+omp/run_polus.sh` — MPI + OpenMP на сетке 840³, 2–20 процессов × 2 нити и 20 × 8;
- `mpi+gpu/run_polus.sh` — MPI + CUDA на сетках 128³–840³, 1 и 2 GPU.

## «Скворец»

GCC 10.3.1, MPICH 4.3.0, очередь SLURM.

```bash
cd mpi
make -f Makefile.skvorets
mkdir -p results
sbatch run_skvorets.sh
```

- `mpi/run_skvorets.sh` — MPI на сетках 128³–512³, 1–32 процесса;
- `mpi+omp/run_skvorets.sh` — MPI + OpenMP на сетках 128³–512³, 1–8 процессов × 4 нити.
