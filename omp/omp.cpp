#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

const double PI = 3.14159265358979323846;

double read_length(const char *s) {
    if (strcmp(s, "pi") == 0 || strcmp(s, "PI") == 0) return PI;
    return atof(s);
}


double laplace(const double *u, size_t q, size_t N,
               double hx, double hy, double hz) {
    return (u[q - N*N] - 2*u[q] + u[q + N*N]) / (hx*hx)
         + (u[q - N]   - 2*u[q] + u[q + N])   / (hy*hy)
         + (u[q - 1]   - 2*u[q] + u[q + 1])   / (hz*hz);
}


// Максимальная погрешность относительно аналитического решения.
double get_error(const double *u, const double *sine, int N,
                 double at, double t) {
    size_t M = size_t(N) + 1;
    double error = 0.0;
    double ct = cos(at * t);

    #pragma omp parallel for collapse(2) reduction(max:error) schedule(static)
    for (int i = 0; i <= N; ++i)
        for (int j = 0; j <= N; ++j)
            for (int k = 0; k <= N; ++k) {
                size_t q = (i * M + j) * M + k;
                double exact = sine[i] * sine[j] * sine[k] * ct;
                double diff = fabs(u[q] - exact);
                if (diff > error) error = diff;
            }
    return error;
}


int main(int args, char **argv) {
    if (args < 5 || args > 7) {
        printf("Usage: %s N Lx Ly Lz [K=20] [T]\n", argv[0]);
        return 1;
    }

    int N = atoi(argv[1]);
    double Lx = read_length(argv[2]);
    double Ly = read_length(argv[3]);
    double Lz = read_length(argv[4]);
    int K = args > 5 ? atoi(argv[5]) : 20;
    if (N < 2 || K < 1 || Lx <= 0 || Ly <= 0 || Lz <= 0 ||
        !std::isfinite(Lx) || !std::isfinite(Ly) || !std::isfinite(Lz)) {
        printf("Need N >= 2, K >= 1 and positive finite lengths.\n");
        return 1;
    }

    double hx = Lx / N, hy = Ly / N, hz = Lz / N;
    double at = PI * sqrt(1/(Lx*Lx) + 1/(Ly*Ly) + 1/(Lz*Lz));
    double tau_max = 1.0 / sqrt(1/(hx*hx) + 1/(hy*hy) + 1/(hz*hz));
    double tau = args > 6 ? atof(argv[6]) / K : 0.5 * tau_max;
    if (!std::isfinite(tau) || tau <= 0 || tau > tau_max) {
        printf("Time step must satisfy 0 < tau <= %.12e\n", tau_max);
        return 1;
    }

    size_t total = (size_t)(N + 1) * (N + 1) * (N + 1);
    double *prev = (double*)malloc(total * sizeof(double));
    double *curr = (double*)malloc(total * sizeof(double));
    double *next = (double*)malloc(total * sizeof(double));
    double *sine = (double*)malloc((N + 1) * sizeof(double));
    double *errors = (double*)malloc((K + 1) * sizeof(double));

    // Границы всех трёх слоёв остаются нулевыми на протяжении расчёта.
    #pragma omp parallel for schedule(static)
    for (size_t q = 0; q < total; ++q) {
        prev[q] = curr[q] = next[q] = 0.0;
    }

    // sin(pi*x_i/Lx) = sin(pi*i/N), то же самое по y и z.
    sine[0] = sine[N] = 0.0;
    for (int i = 1; i < N; ++i) {
        sine[i] = sin(PI * i / N);
    }

    double start = omp_get_wtime();

    // u0
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i = 1; i < N; ++i) {
        for (int j = 1; j < N; ++j) {
            for (int k = 1; k < N; ++k) {
                prev[(i * (N + 1) + j) * (N + 1) + k] = sine[i] * sine[j] * sine[k];
            }
        }
    }

    // u1
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i = 1; i < N; ++i) {
        for (int j = 1; j < N; ++j) {
            for (int k = 1; k < N; ++k) {
                size_t q = (i * (N + 1) + j) * (N + 1) + k;
                curr[q] = prev[q] + tau*tau/2 * laplace(prev, q, N + 1, hx, hy, hz);
            }
        }
    }

    errors[0] = get_error(prev, sine, N, at, 0.0);
    errors[1] = get_error(curr, sine, N, at, tau);

    // u2, u3, ..., uK
    for (int n = 1; n < K; ++n) {
        #pragma omp parallel for collapse(2) schedule(static)
        for (int i = 1; i < N; ++i) {
            for (int j = 1; j < N; ++j) {
                for (int k = 1; k < N; ++k) {
                    size_t q = (i * (N + 1) + j) * (N + 1) + k;
                    next[q] = 2*curr[q] - prev[q] + tau*tau * laplace(curr, q, N + 1, hx, hy, hz);
                }
            }
        }
        std::swap(prev, curr);
        std::swap(curr, next);
        errors[n + 1] = get_error(curr, sine, N, at, (n + 1) * tau);
    }

    double elapsed = omp_get_wtime() - start;
    double max_error = std::max_element(errors, errors + K + 1)[0];

    printf("N=%d, L=(%g,%g,%g), threads=%d, K=%d, tau=%.12e, elapsed=%.6f sec, max_error=%.12e\n",
           N, Lx, Ly, Lz, omp_get_max_threads(), K, tau, elapsed, max_error);
    
    free(prev);
    free(curr);
    free(next);
    free(sine);
    free(errors);
    return 0;
}
