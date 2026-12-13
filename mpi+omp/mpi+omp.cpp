#include <mpi.h>
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

const double PI = 3.14159265358979323846;


MPI_Comm comm;          // коммуникатор
int n[3];               // число своих узлов по осям
int start[3];           // глобальный номер первого своего узла
int lo[3], hi[3];       // диапазон локальных индексов, которые надо пересчитывать
int left[3], right[3];  // ранги соседей слева/справа по оси d (или MPI_PROC_NULL)
size_t sx, sy;          // шаги в массиве: сосед по x — q±sx, по y — q±sy, по z — q±1
MPI_Datatype face[3];   // грань блока по оси d для обмена

size_t idx(int i, int j, int k) {
    return i * sx + j * sy + k;
}


double read_length(const char *s) {
    if (strcmp(s, "pi") == 0 || strcmp(s, "PI") == 0) return PI;
    return atof(s);
}


double laplace(const double *u, size_t q, double hx, double hy, double hz) {
    return (u[q - sx] - 2*u[q] + u[q + sx]) / (hx*hx)
         + (u[q - sy] - 2*u[q] + u[q + sy]) / (hy*hy)
         + (u[q - 1]  - 2*u[q] + u[q + 1])  / (hz*hz);
}


void exchange(double *u) {
    size_t step[3] = {sx, sy, 1};
    for (int d = 0; d < 3; ++d) {
        MPI_Sendrecv(u + n[d] * step[d],       1, face[d], right[d], 0,
                     u,                        1, face[d], left[d],  0,
                     comm, MPI_STATUS_IGNORE);
        MPI_Sendrecv(u + step[d],              1, face[d], left[d],  1,
                     u + (n[d] + 1) * step[d], 1, face[d], right[d], 1,
                     comm, MPI_STATUS_IGNORE);
    }
}


double get_error(const double *u, const double *sine, double at, double t) {
    double error = 0.0;
    double ct = cos(at * t);
    #pragma omp parallel for collapse(2) schedule(static) reduction(max:error)
    for (int i = 1; i <= n[0]; ++i)
        for (int j = 1; j <= n[1]; ++j)
            for (int k = 1; k <= n[2]; ++k) {
                double exact = sine[start[0] + i - 1]
                             * sine[start[1] + j - 1]
                             * sine[start[2] + k - 1] * ct;
                double diff = fabs(u[idx(i, j, k)] - exact);
                if (diff > error) error = diff;
            }
    return error;
}


int main(int args, char **argv) {
    int provided;
    MPI_Init_thread(&args, &argv, MPI_THREAD_FUNNELED, &provided);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (provided < MPI_THREAD_FUNNELED) {
        if (rank == 0) fprintf(stderr, "MPI_THREAD_FUNNELED required.\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    if (args < 5 || args > 7) {
        if (rank == 0) printf("Usage: %s N Lx Ly Lz [K=20] [T]\n", argv[0]);
        MPI_Finalize();
        return 1;
    }

    int N = atoi(argv[1]);
    double Lx = read_length(argv[2]);
    double Ly = read_length(argv[3]);
    double Lz = read_length(argv[4]);
    int K = args > 5 ? atoi(argv[5]) : 20;
    if (N < 2 || K < 1 || Lx <= 0 || Ly <= 0 || Lz <= 0 ||
        !std::isfinite(Lx) || !std::isfinite(Ly) || !std::isfinite(Lz)) {
        if (rank == 0) printf("Need N >= 2, K >= 1 and positive finite lengths.\n");
        MPI_Finalize();
        return 1;
    }

    double hx = Lx / N, hy = Ly / N, hz = Lz / N;
    double at = PI * sqrt(1/(Lx*Lx) + 1/(Ly*Ly) + 1/(Lz*Lz));
    double tau_max = 1.0 / sqrt(1/(hx*hx) + 1/(hy*hy) + 1/(hz*hz));
    double tau = args > 6 ? atof(argv[6]) / K : 0.5 * tau_max;
    if (!std::isfinite(tau) || tau <= 0 || tau > tau_max) {
        if (rank == 0) printf("Time step must satisfy 0 < tau <= %.12e\n", tau_max);
        MPI_Finalize();
        return 1;
    }

    int dims[3] = {0, 0, 0};
    MPI_Dims_create(size, 3, dims);
    if (*std::max_element(dims, dims + 3) > N + 1) {
        if (rank == 0) fprintf(stderr, "Too many processes for this grid.\n");
        MPI_Finalize();
        return 1;
    }
    int periods[3] = {0, 0, 0};
    MPI_Cart_create(MPI_COMM_WORLD, 3, dims, periods, 0, &comm);
    int coords[3];
    MPI_Cart_coords(comm, rank, 3, coords);

    for (int d = 0; d < 3; ++d) {
        // N+1 узлов делим на dims[d] кусков, первые rem кусков на 1 узел длиннее
        int base = (N + 1) / dims[d], rem = (N + 1) % dims[d];
        n[d] = base + (coords[d] < rem ? 1 : 0);
        start[d] = coords[d] * base + std::min(coords[d], rem);

        MPI_Cart_shift(comm, d, 1, &left[d], &right[d]);

        lo[d] = (start[d] == 0) ? 2 : 1;
        hi[d] = (start[d] + n[d] - 1 == N) ? n[d] - 1 : n[d];
    }
    sy = n[2] + 2;
    sx = (n[1] + 2) * sy;

    size_t total = (n[0] + 2) * sx;

    int nx = n[0], ny = n[1], nz = n[2];
    // i = const: одна плоскость y-z, (ny+2)*(nz+2) чисел подряд
    MPI_Type_vector(1, (ny + 2) * (nz + 2), 1, MPI_DOUBLE, &face[0]);
    // j = const: из каждой из nx+2 плоскостей одна строка по z (nz+2 чисел)
    MPI_Type_vector(nx + 2, nz + 2, (ny + 2) * (nz + 2), MPI_DOUBLE, &face[1]);
    // k = const: из каждой из (nx+2)*(ny+2) строк одно число
    MPI_Type_vector((nx + 2) * (ny + 2), 1, nz + 2, MPI_DOUBLE, &face[2]);
    for (int d = 0; d < 3; ++d) MPI_Type_commit(&face[d]);

    std::vector<double> prev(total), curr(total), next(total);
    std::vector<double> sine(N + 1, 0.0);

    for (int i = 1; i < N; ++i) {
        sine[i] = sin(PI * i / N);
    }

    omp_set_dynamic(0);
    int threads = 1;
    #pragma omp parallel
    {
        #pragma omp single
        threads = omp_get_num_threads();
    }

    MPI_Barrier(comm);
    double t_start = MPI_Wtime();
    std::vector<double> thread_time(threads, 0.0);

    // u0
    // #pragma omp parallel for collapse(2) schedule(static)
    // for (int i = lo[0]; i <= hi[0]; ++i)
    //     for (int j = lo[1]; j <= hi[1]; ++j)
    //         for (int k = lo[2]; k <= hi[2]; ++k)
    //             prev[idx(i, j, k)] = sine[start[0] + i - 1]
    //                                * sine[start[1] + j - 1]
    //                                * sine[start[2] + k - 1];

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        double begin = omp_get_wtime();

        #pragma omp for collapse(2) schedule(static) nowait
        for (int i = lo[0]; i <= hi[0]; ++i)
            for (int j = lo[1]; j <= hi[1]; ++j)
                for (int k = lo[2]; k <= hi[2]; ++k)
                    prev[idx(i, j, k)] = sine[start[0] + i - 1]
                                    * sine[start[1] + j - 1]
                                    * sine[start[2] + k - 1];

        thread_time[tid] += omp_get_wtime() - begin;
    }

    // u1 (нужны значения u0 у соседей)
    exchange(prev.data());
    // #pragma omp parallel for collapse(2) schedule(static)
    // for (int i = lo[0]; i <= hi[0]; ++i)
    //     for (int j = lo[1]; j <= hi[1]; ++j)
    //         for (int k = lo[2]; k <= hi[2]; ++k) {
    //             size_t q = idx(i, j, k);
    //             curr[q] = prev[q] + tau*tau/2 * laplace(prev.data(), q, hx, hy, hz);
    //         }
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        double begin = omp_get_wtime();

        #pragma omp for collapse(2) schedule(static) nowait
        for (int i = lo[0]; i <= hi[0]; ++i)
            for (int j = lo[1]; j <= hi[1]; ++j)
                for (int k = lo[2]; k <= hi[2]; ++k) {
                    size_t q = idx(i, j, k);
                    curr[q] = prev[q] + tau*tau/2 * laplace(prev.data(), q, hx, hy, hz);
                }

        thread_time[tid] += omp_get_wtime() - begin;
    }

    double error = get_error(prev.data(), sine.data(), at, 0.0);
    error = std::max(error, get_error(curr.data(), sine.data(), at, tau));

    // u2, u3, ..., uK
    for (int step = 1; step < K; ++step) {
        exchange(curr.data());
        // #pragma omp parallel for collapse(2) schedule(static)
        // for (int i = lo[0]; i <= hi[0]; ++i)
        //     for (int j = lo[1]; j <= hi[1]; ++j)
        //         for (int k = lo[2]; k <= hi[2]; ++k) {
        //             size_t q = idx(i, j, k);
        //             next[q] = 2*curr[q] - prev[q] + tau*tau * laplace(curr.data(), q, hx, hy, hz);
        //         }
        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            double begin = omp_get_wtime();

            #pragma omp for collapse(2) schedule(static) nowait
            for (int i = lo[0]; i <= hi[0]; ++i)
                for (int j = lo[1]; j <= hi[1]; ++j)
                    for (int k = lo[2]; k <= hi[2]; ++k) {
                        size_t q = idx(i, j, k);
                        next[q] = 2 * curr[q] - prev[q]
                                + tau * tau * laplace(curr.data(), q, hx, hy, hz);
                    }

            thread_time[tid] += omp_get_wtime() - begin;
        }
        std::swap(prev, curr);
        std::swap(curr, next);
        error = std::max(error, get_error(curr.data(), sine.data(), at, (step + 1) * tau));
    }

    double elapsed = MPI_Wtime() - t_start;

    struct { double time; int rank; } local, fastest;
    local.time = elapsed;
    local.rank = rank;

    MPI_Allreduce(&local, &fastest, 1, MPI_DOUBLE_INT, MPI_MINLOC, comm);

    if (rank == fastest.rank) {
        int slowest_tid = 0;
        for (int tid = 1; tid < threads; ++tid) {
            if (thread_time[tid] > thread_time[slowest_tid])
                slowest_tid = tid;
        }

        printf("fastest MPI rank=%d, elapsed=%.6f sec, "
            "slowest OpenMP thread=%d, compute_time=%.6f sec\n",
            rank, elapsed, slowest_tid, thread_time[slowest_tid]);
    }

    // Собираем на процессе 0 максимум погрешности и максимум времени по всем процессам
    double max_error, max_elapsed;
    MPI_Reduce(&error,   &max_error,   1, MPI_DOUBLE, MPI_MAX, 0, comm);
    MPI_Reduce(&elapsed, &max_elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, comm);

    if (rank == 0) {
        printf("N=%d, L=(%g,%g,%g), procs=%d (%dx%dx%d), threads=%d, K=%d, tau=%.12e, elapsed=%.6f sec, max_error=%.12e\n",
               N, Lx, Ly, Lz, size, dims[0], dims[1], dims[2], threads, K, tau, max_elapsed, max_error);
    }

    for (int d = 0; d < 3; ++d) MPI_Type_free(&face[d]);
    MPI_Comm_free(&comm);
    MPI_Finalize();
    return 0;
}


// N=128, L=(1,1,1), procs=4 (2x2x1), threads=1, K=20, tau=2.255274489022e-03, elapsed=0.163354 sec, max_error=1.122640388651e-06
// N=128, L=(1,1,1), procs=4 (2x2x1), threads=2, K=20, tau=2.255274489022e-03, elapsed=0.083278 sec, max_error=1.122640388651e-06
// N=128, L=(1,1,1), procs=4 (2x2x1), threads=4, K=20, tau=2.255274489022e-03, elapsed=0.037433 sec, max_error=1.122640388651e-06
// N=128, L=(1,1,1), procs=4 (2x2x1), threads=8, K=20, tau=2.255274489022e-03, elapsed=0.029456 sec, max_error=1.122640388651e-06