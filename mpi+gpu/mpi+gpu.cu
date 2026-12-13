#include <mpi.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

const double PI = 3.14159265358979323846;

#define CHECK(call)                                                             \
    do {                                                                        \
        cudaError_t e = (call);                                                 \
        if (e != cudaSuccess) {                                                 \
            fprintf(stderr, "CUDA: %s (%s:%d)\n", cudaGetErrorString(e),        \
                    __FILE__, __LINE__);                                        \
            MPI_Abort(MPI_COMM_WORLD, 2);                                       \
        }                                                                       \
    } while (0)


struct Block {
    int n[3];       // число своих узлов по осям
    int start[3];   // глобальный номер первого своего узла
    int lo[3];      // диапазон локальных индексов, которые надо пересчитывать
    int hi[3];
    long sx, sy;    // шаги в массиве
};

MPI_Comm comm;
Block b;
int left[3], right[3];  // ранги соседей слева/справа по оси d (или MPI_PROC_NULL)

// Нить обрабатывает CHUNK узлов одного столбца (j, k) вдоль оси i,
// блок нитей — BX x BY столбцов; 32 нити варпа идут вдоль непрерывной оси k.
const int BX = 32, BY = 8, CHUNK = 16;

// Времена этапов: инициализация, ядра u0, u1, шага и погрешности, обмены MPI,
// упаковка граней, копирование GPU -> хост и хост -> GPU, завершение
enum { T_INIT, T_U0, T_U1, T_STEP, T_ERROR, T_EXCH, T_PACK, T_D2H, T_H2D, T_FINAL, T_TOTAL, T_COUNT };
double timer[T_COUNT];


// u0 = phi
__global__ void init_kernel(double *u, const double *sine, Block b) {
    int k = b.lo[2] + blockIdx.x * blockDim.x + threadIdx.x;
    int j = b.lo[1] + blockIdx.y * blockDim.y + threadIdx.y;
    int i0 = b.lo[0] + blockIdx.z * CHUNK, i1 = min(b.hi[0], i0 + CHUNK - 1);
    if (k > b.hi[2] || j > b.hi[1]) return;
    for (int i = i0; i <= i1; ++i)
        u[i * b.sx + j * b.sy + k] = sine[b.start[0] + i - 1]
                                   * sine[b.start[1] + j - 1]
                                   * sine[b.start[2] + k - 1];
}


__global__ void step_kernel(double *next, const double *__restrict__ curr,
                            const double *__restrict__ prev, Block b, bool first,
                            double c, double ihx2, double ihy2, double ihz2) {
    int k = b.lo[2] + blockIdx.x * blockDim.x + threadIdx.x;
    int j = b.lo[1] + blockIdx.y * blockDim.y + threadIdx.y;
    int i0 = b.lo[0] + blockIdx.z * CHUNK, i1 = min(b.hi[0], i0 + CHUNK - 1);
    if (k > b.hi[2] || j > b.hi[1]) return;
    long q = i0 * b.sx + j * b.sy + k;
    double um = curr[q - b.sx], uc = curr[q];
    for (int i = i0; i <= i1; ++i, q += b.sx) {
        double up = curr[q + b.sx];
        double lap = (um - 2 * uc + up) * ihx2
                   + (curr[q - b.sy] - 2 * uc + curr[q + b.sy]) * ihy2
                   + (curr[q - 1] - 2 * uc + curr[q + 1]) * ihz2;
        next[q] = first ? uc + c * lap : 2 * uc - prev[q] + c * lap;
        um = uc;
        uc = up;
    }
}


__global__ void error_kernel(const double *__restrict__ u, const double *__restrict__ sine,
                             Block b, double ct, unsigned long long *err) {
    int k = 1 + blockIdx.x * blockDim.x + threadIdx.x;
    int j = 1 + blockIdx.y * blockDim.y + threadIdx.y;
    int i0 = 1 + blockIdx.z * CHUNK, i1 = min(b.n[0], i0 + CHUNK - 1);
    double e = 0.0;
    if (k <= b.n[2] && j <= b.n[1])
        for (int i = i0; i <= i1; ++i) {
            double exact = sine[b.start[0] + i - 1] * sine[b.start[1] + j - 1]
                         * sine[b.start[2] + k - 1] * ct;
            e = fmax(e, fabs(u[i * b.sx + j * b.sy + k] - exact));
        }
    for (int off = 16; off > 0; off >>= 1)
        e = fmax(e, __shfl_down_sync(0xffffffffu, e, off));
    if (threadIdx.x == 0)
        atomicMax(err, (unsigned long long)__double_as_longlong(e));
}

// Грань na x nb: u[base + a*sa + c*sc] <-> buf[a*nb + c]
__global__ void face_kernel(double *u, double *buf, long base, long sa, long sc,
                            int na, int nb, bool pack) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int a = blockIdx.y * blockDim.y + threadIdx.y;
    if (a >= na || c >= nb) return;
    long q = base + a * sa + c * sc;
    if (pack) buf[(long)a * nb + c] = u[q];
    else      u[q] = buf[(long)a * nb + c];
}


// Грань, которой процесс обменивается с соседом.
struct Face {
    int d, side, peer;          // ось, сторона (0 — левая), ранг соседа
    long own, ghost, sa, sc;    // первый свой узел, первый теневой узел, шаги внутри грани
    int na, nb;                 // размер грани
    size_t offset;              // место в буферах
};

std::vector<Face> faces;
size_t halo = 0;                        // чисел во всех гранях
double *d_send, *d_recv, *h_send, *h_recv;

void make_faces() {
    long step[3] = {b.sx, b.sy, 1};
    for (int d = 0; d < 3; ++d) {
        int a = d == 0 ? 1 : 0, c = d == 2 ? 1 : 2;
        for (int side = 0; side < 2; ++side) {
            int peer = side == 0 ? left[d] : right[d];
            if (peer == MPI_PROC_NULL) continue;
            Face f;
            f.d = d; f.side = side; f.peer = peer;
            f.own = step[a] + step[c] + (side == 0 ? 1 : b.n[d]) * step[d];
            f.ghost = step[a] + step[c] + (side == 0 ? 0 : b.n[d] + 1) * step[d];
            f.sa = step[a]; f.sc = step[c];
            f.na = b.n[a]; f.nb = b.n[c];
            f.offset = halo;
            halo += (size_t)f.na * f.nb;
            faces.push_back(f);
        }
    }
    if (halo == 0) return;
    CHECK(cudaMalloc(&d_send, halo * sizeof(double)));
    CHECK(cudaMalloc(&d_recv, halo * sizeof(double)));
    CHECK(cudaMallocHost(&h_send, halo * sizeof(double)));
    CHECK(cudaMallocHost(&h_recv, halo * sizeof(double)));
}

void copy_faces(double *u, bool pack) {
    for (size_t i = 0; i < faces.size(); ++i) {
        const Face &f = faces[i];
        dim3 block(BX, BY), grid((f.nb + BX - 1) / BX, (f.na + BY - 1) / BY);
        face_kernel<<<grid, block>>>(u, (pack ? d_send : d_recv) + f.offset,
                                     pack ? f.own : f.ghost, f.sa, f.sc, f.na, f.nb, pack);
    }
    CHECK(cudaDeviceSynchronize());
}


void exchange(double *u) {
    if (halo == 0) return;
    size_t bytes = halo * sizeof(double);
    double t = MPI_Wtime();
    copy_faces(u, true);
    timer[T_PACK] += MPI_Wtime() - t;

    t = MPI_Wtime();
    CHECK(cudaMemcpy(h_send, d_send, bytes, cudaMemcpyDeviceToHost));
    timer[T_D2H] += MPI_Wtime() - t;

    t = MPI_Wtime();
    std::vector<MPI_Request> req(2 * faces.size());
    for (size_t i = 0; i < faces.size(); ++i) {
        const Face &f = faces[i];
        MPI_Irecv(h_recv + f.offset, f.na * f.nb, MPI_DOUBLE, f.peer, 2 * f.d + 1 - f.side,
                  comm, &req[2 * i]);
        MPI_Isend(h_send + f.offset, f.na * f.nb, MPI_DOUBLE, f.peer, 2 * f.d + f.side,
                  comm, &req[2 * i + 1]);
    }
    MPI_Waitall((int)req.size(), req.data(), MPI_STATUSES_IGNORE);
    timer[T_EXCH] += MPI_Wtime() - t;

    t = MPI_Wtime();
    CHECK(cudaMemcpy(d_recv, h_recv, bytes, cudaMemcpyHostToDevice));
    timer[T_H2D] += MPI_Wtime() - t;

    t = MPI_Wtime();
    copy_faces(u, false);
    timer[T_PACK] += MPI_Wtime() - t;
}


double read_length(const char *s) {
    if (strcmp(s, "pi") == 0 || strcmp(s, "PI") == 0) return PI;
    return atof(s);
}


int main(int args, char **argv) {
    MPI_Init(&args, &argv);
    double t_program = MPI_Wtime();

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

    // Процесс берет GPU с номером (номер процесса на узле) mod (число GPU узла)
    MPI_Comm node;
    int local_rank, devices;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
    MPI_Comm_rank(node, &local_rank);
    MPI_Comm_free(&node);
    CHECK(cudaGetDeviceCount(&devices));
    CHECK(cudaSetDevice(local_rank % devices));

    int dims[3] = {0, 0, 0};
    MPI_Dims_create(size, 3, dims);
    int periods[3] = {0, 0, 0};
    MPI_Cart_create(MPI_COMM_WORLD, 3, dims, periods, 0, &comm);
    int coords[3];
    MPI_Cart_coords(comm, rank, 3, coords);

    for (int d = 0; d < 3; ++d) {
        // N+1 узлов делим на dims[d] кусков, первые rem кусков на 1 узел длиннее
        int base = (N + 1) / dims[d], rem = (N + 1) % dims[d];
        b.n[d] = base + (coords[d] < rem ? 1 : 0);
        b.start[d] = coords[d] * base + std::min(coords[d], rem);

        MPI_Cart_shift(comm, d, 1, &left[d], &right[d]);

        b.lo[d] = (b.start[d] == 0) ? 2 : 1;
        b.hi[d] = (b.start[d] + b.n[d] - 1 == N) ? b.n[d] - 1 : b.n[d];
    }
    b.sy = b.n[2] + 2;
    b.sx = (b.n[1] + 2) * b.sy;

    size_t bytes = (b.n[0] + 2) * b.sx * sizeof(double);

    // Все три слоя живут на GPU весь расчет; граничные и теневые узлы равны нулю
    double *prev, *curr, *next, *sine_d;
    unsigned long long *err_d;
    CHECK(cudaMalloc(&prev, bytes));
    CHECK(cudaMalloc(&curr, bytes));
    CHECK(cudaMalloc(&next, bytes));
    CHECK(cudaMemset(prev, 0, bytes));
    CHECK(cudaMemset(curr, 0, bytes));
    CHECK(cudaMemset(next, 0, bytes));
    CHECK(cudaMalloc(&err_d, sizeof(unsigned long long)));
    CHECK(cudaMemset(err_d, 0, sizeof(unsigned long long)));

    std::vector<double> sine(N + 1, 0.0);
    for (int i = 1; i < N; ++i) {
        sine[i] = sin(PI * i / N);
    }
    CHECK(cudaMalloc(&sine_d, (N + 1) * sizeof(double)));
    CHECK(cudaMemcpy(sine_d, sine.data(), (N + 1) * sizeof(double), cudaMemcpyHostToDevice));

    make_faces();

    CHECK(cudaDeviceSynchronize());
    MPI_Barrier(comm);
    timer[T_INIT] = MPI_Wtime() - t_program;
    double t_start = MPI_Wtime(), t;

    dim3 block(BX, BY);
    dim3 inner((b.hi[2] - b.lo[2] + BX) / BX, (b.hi[1] - b.lo[1] + BY) / BY,
               (b.hi[0] - b.lo[0] + CHUNK) / CHUNK);
    dim3 all((b.n[2] + BX - 1) / BX, (b.n[1] + BY - 1) / BY, (b.n[0] + CHUNK - 1) / CHUNK);
    double ihx2 = 1 / (hx*hx), ihy2 = 1 / (hy*hy), ihz2 = 1 / (hz*hz);

    // u0
    t = MPI_Wtime();
    init_kernel<<<inner, block>>>(prev, sine_d, b);
    CHECK(cudaDeviceSynchronize());
    timer[T_U0] += MPI_Wtime() - t;

    // u1
    exchange(prev);
    t = MPI_Wtime();
    step_kernel<<<inner, block>>>(curr, prev, prev, b, true, tau*tau/2, ihx2, ihy2, ihz2);
    CHECK(cudaDeviceSynchronize());
    timer[T_U1] += MPI_Wtime() - t;

    t = MPI_Wtime();
    error_kernel<<<all, block>>>(prev, sine_d, b, 1.0, err_d);
    error_kernel<<<all, block>>>(curr, sine_d, b, cos(at * tau), err_d);
    CHECK(cudaDeviceSynchronize());
    timer[T_ERROR] += MPI_Wtime() - t;

    // u2, u3, ..., uK
    for (int step = 1; step < K; ++step) {
        exchange(curr);
        t = MPI_Wtime();
        step_kernel<<<inner, block>>>(next, curr, prev, b, false, tau*tau, ihx2, ihy2, ihz2);
        CHECK(cudaDeviceSynchronize());
        std::swap(prev, curr);
        std::swap(curr, next);
        timer[T_STEP] += MPI_Wtime() - t;

        t = MPI_Wtime();
        error_kernel<<<all, block>>>(curr, sine_d, b, cos(at * (step + 1) * tau), err_d);
        CHECK(cudaDeviceSynchronize());
        timer[T_ERROR] += MPI_Wtime() - t;
    }

    double elapsed = MPI_Wtime() - t_start;

    // Погрешность копируется с GPU один раз, в конце
    t = MPI_Wtime();
    unsigned long long bits;
    CHECK(cudaMemcpy(&bits, err_d, sizeof(bits), cudaMemcpyDeviceToHost));
    double error;
    memcpy(&error, &bits, sizeof(error));

    // Собираем на процессе 0 максимум погрешности и максимум времени по всем процессам
    double max_error, max_elapsed;
    MPI_Reduce(&error,   &max_error,   1, MPI_DOUBLE, MPI_MAX, 0, comm);
    MPI_Reduce(&elapsed, &max_elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, comm);

    CHECK(cudaFree(prev));
    CHECK(cudaFree(curr));
    CHECK(cudaFree(next));
    CHECK(cudaFree(sine_d));
    CHECK(cudaFree(err_d));
    if (halo) {
        CHECK(cudaFree(d_send));
        CHECK(cudaFree(d_recv));
        CHECK(cudaFreeHost(h_send));
        CHECK(cudaFreeHost(h_recv));
    }
    timer[T_FINAL] = MPI_Wtime() - t;
    timer[T_TOTAL] = MPI_Wtime() - t_program;
    double tmax[T_COUNT];  // каждый этап — максимум по процессам
    MPI_Reduce(timer, tmax, T_COUNT, MPI_DOUBLE, MPI_MAX, 0, comm);

    if (rank == 0) {
        printf("N=%d, L=(%g,%g,%g), procs=%d (%dx%dx%d), gpus=%d, K=%d, tau=%.12e, elapsed=%.6f sec, "
               "max_error=%.12e, init=%.6f, u0=%.6f, u1=%.6f, step=%.6f, error=%.6f, exch=%.6f, "
               "pack=%.6f, d2h=%.6f, h2d=%.6f, final=%.6f, total=%.6f\n",
               N, Lx, Ly, Lz, size, dims[0], dims[1], dims[2], std::min(size, devices), K, tau,
               max_elapsed, max_error, tmax[T_INIT], tmax[T_U0], tmax[T_U1], tmax[T_STEP],
               tmax[T_ERROR], tmax[T_EXCH], tmax[T_PACK], tmax[T_D2H], tmax[T_H2D],
               tmax[T_FINAL], tmax[T_TOTAL]);
    }

    MPI_Comm_free(&comm);
    MPI_Finalize();
    return 0;
}
