#ifndef BENCHMARK_H
#define BENCHMARK_H

#include "grid_2d.h"
#include "matrix_utils.h"

struct BenchmarkResult_t{
	double total_time; //total time for execute n_iters invocation (only used by rank 0 process)
	double avg_time; //avg time for single invocation : total_time/n_iterations (only used by rank 0 process)
	double gflops; //Performance obtained: (2*M*N*k)/(avg_time *10^9) (only used by rank 0 process)
	int n_iters; //#of iterations 
	int omp_threads; //# of OpenMp threads used for every MPI process
};

void run_benchmark(struct BenchmarkResult_t *res, struct LocalData_t *data, struct Grid2D_t *grid, int M, int N, int k, int n_iters,int use_cuda);

void validate_result(struct LocalData_t *data, struct Grid2D_t *grid, int M, int N, int k, int mode);
#endif
