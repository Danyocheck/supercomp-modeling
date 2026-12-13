#include <mpi.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

const double PI = 3.14159265358979323846;


MPI_Comm comm;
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


double err_in = -1.0;
int g_best[3] = {0, 0, 0};
int n_best = 0;

double get_error(const double *u, const double *sine, double at, double t, int layer) {
    double error = 0.0;
    double ct = cos(at * t);
    for (int i = 1; i <= n[0]; ++i)
        for (int j = 1; j <= n[1]; ++j)
            for (int k = 1; k <= n[2]; ++k) {
                int gi = start[0] + i - 1, gj = start[1] + j - 1, gk = start[2] + k - 1;
                double exact = sine[gi] * sine[gj] * sine[gk] * ct;
                double diff = fabs(u[idx(i, j, k)] - exact);
                if (diff > error) error = diff;
                if (diff > err_in) {
                    err_in = diff;
                    g_best[0] = gi; g_best[1] = gj; g_best[2] = gk;
                    n_best = layer;
                }
            }
    return error;
}


int main(int args, char **argv) {
    MPI_Init(&args, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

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

    MPI_Barrier(comm);
    double t_start = MPI_Wtime();

    // u0
    for (int i = lo[0]; i <= hi[0]; ++i)
        for (int j = lo[1]; j <= hi[1]; ++j)
            for (int k = lo[2]; k <= hi[2]; ++k)
                prev[idx(i, j, k)] = sine[start[0] + i - 1]
                                   * sine[start[1] + j - 1]
                                   * sine[start[2] + k - 1];

    // u1 (нужны значения u0 у соседей)
    exchange(prev.data());
    for (int i = lo[0]; i <= hi[0]; ++i)
        for (int j = lo[1]; j <= hi[1]; ++j)
            for (int k = lo[2]; k <= hi[2]; ++k) {
                size_t q = idx(i, j, k);
                curr[q] = prev[q] + tau*tau/2 * laplace(prev.data(), q, hx, hy, hz);
            }

    double error = get_error(prev.data(), sine.data(), at, 0.0, 0);
    error = std::max(error, get_error(curr.data(), sine.data(), at, tau, 1));

    // u2, u3, ..., uK
    for (int step = 1; step < K; ++step) {
        exchange(curr.data());
        for (int i = lo[0]; i <= hi[0]; ++i)
            for (int j = lo[1]; j <= hi[1]; ++j)
                for (int k = lo[2]; k <= hi[2]; ++k) {
                    size_t q = idx(i, j, k);
                    next[q] = 2*curr[q] - prev[q] + tau*tau * laplace(curr.data(), q, hx, hy, hz);
                }
        std::swap(prev, curr);
        std::swap(curr, next);
        error = std::max(error, get_error(curr.data(), sine.data(), at, (step + 1) * tau, step + 1));
    }

    double elapsed = MPI_Wtime() - t_start;

    // Собираем на процессе 0 максимум погрешности и максимум времени по всем процессам
    double max_error, max_elapsed;
    MPI_Reduce(&error,   &max_error,   1, MPI_DOUBLE, MPI_MAX, 0, comm);
    MPI_Reduce(&elapsed, &max_elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, comm);

    if (rank == 0) {
        printf("N=%d, L=(%g,%g,%g), procs=%d (%dx%dx%d), K=%d, tau=%.12e, elapsed=%.6f sec, max_error=%.12e\n",
               N, Lx, Ly, Lz, size, dims[0], dims[1], dims[2], K, tau, max_elapsed, max_error);
    }

    double err_max;
    MPI_Allreduce(&err_in, &err_max, 1, MPI_DOUBLE, MPI_MAX, comm);

    int cand = (err_in == err_max) ? rank : size;
    int owner;
    MPI_Allreduce(&cand, &owner, 1, MPI_INT, MPI_MIN, comm);

    int info[4] = {g_best[0], g_best[1], g_best[2], n_best};
    MPI_Bcast(info, 4, MPI_INT, owner, comm);

    if (rank == 0) {
        int c[3];
        MPI_Cart_coords(comm, owner, 3, c);
        printf("max inner error=%.12e: rank %d (coords %d,%d,%d), node (%d,%d,%d), "
               "point (x,y,z)=(%.6f,%.6f,%.6f), layer n=%d, t=%.6e\n",
               err_max, owner, c[0], c[1], c[2], info[0], info[1], info[2],
               info[0] * hx, info[1] * hy, info[2] * hz, info[3], info[3] * tau);
    }

    for (int d = 0; d < 3; ++d) MPI_Type_free(&face[d]);
    MPI_Comm_free(&comm);
    MPI_Finalize();
    return 0;
}
