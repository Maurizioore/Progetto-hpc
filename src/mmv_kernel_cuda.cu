#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>
#include <cuda_runtime.h>
#include "../include/mmv_kernel_cuda.h"

/* Macro that check CUDA errors, in case of failur print file/row and abort MPI */
#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "[CUDA ERROR] %s:%d -> %s\n",                      \
                    __FILE__, __LINE__, cudaGetErrorString(err));              \
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);                           \
        }                                                                      \
    } while (0)

/*
 * Coalescent CUDA kernel  :
 *  - col (x-axis of the threads) scan the columns of the multivector [0..k-1]
 *  - row (y-axis of the threads) scan the row of the local matrix a [0..m_loc-1]
 * Adjacent threads in the warp access contiguous x and y positions and share the same element A[row * n_loc + j] (broadcast hardware).
 */
__global__ void mmv_coalesced_kernel(const double * __restrict__ A,
                                     const double * __restrict__ X,
                                     double * __restrict__ Y,
                                     int m_loc, int n_loc, int k) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < m_loc && col < k) {
        double sum = 0.0;
        size_t row_off = (size_t)row * (size_t)n_loc;

        // Loop unrolling 4x sulla dimensione di contrazione n_loc
        int j = 0;
        int limit = n_loc - (n_loc % 4);
        for (; j < limit; j += 4) {
            sum += A[row_off + j + 0] * X[(size_t)(j + 0) * (size_t)k + col];
            sum += A[row_off + j + 1] * X[(size_t)(j + 1) * (size_t)k + col];
            sum += A[row_off + j + 2] * X[(size_t)(j + 2) * (size_t)k + col];
            sum += A[row_off + j + 3] * X[(size_t)(j + 3) * (size_t)k + col];
        }
        for (; j < n_loc; j++) {
            sum += A[row_off + j] * X[(size_t)j * (size_t)k + col];
        }

        Y[(size_t)row * (size_t)k + col] = sum;
    }
}

void cuda_ctx_init(struct CudaContext_t *ctx, struct LocalData_t *data,
                   struct Grid2D_t *grid, int k) {
    int device_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    if (device_count == 0) {
        if (grid->rank_2d == 0) {
            fprintf(stderr, "CUDA ERROR: No GPU detected on this node!\n");
        }
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    // round-robin assignation in case the node have more than one gpu 
    ctx->device_id = grid->world_rank % device_count;
    CUDA_CHECK(cudaSetDevice(ctx->device_id));

    size_t bytes_A = (size_t)grid->m_loc * (size_t)grid->n_loc * sizeof(double);
    size_t bytes_X = (size_t)grid->n_loc * (size_t)k * sizeof(double);
    size_t bytes_Y = (size_t)grid->m_loc * (size_t)k * sizeof(double);

    CUDA_CHECK(cudaMalloc((void **)&ctx->d_A, bytes_A));
    CUDA_CHECK(cudaMalloc((void **)&ctx->d_X, bytes_X));
    CUDA_CHECK(cudaMalloc((void **)&ctx->d_Y_part, bytes_Y));

    //copy A_loc on the GPU one time!
    CUDA_CHECK(cudaMemcpy(ctx->d_A, data->A_loc, bytes_A, cudaMemcpyHostToDevice));
}

void mmv_cuda_kernel(struct CudaContext_t *ctx, struct LocalData_t *data,
                     struct Grid2D_t *grid, int k) {
    int m_loc = grid->m_loc;
    int n_loc = grid->n_loc;

    size_t bytes_X = (size_t)n_loc * (size_t)k * sizeof(double);
    size_t bytes_Y = (size_t)m_loc * (size_t)k * sizeof(double);

    //vertical broadcast of X_loc accross col_comm (on Host)
    MPI_Bcast(data->X_loc, n_loc * k, MPI_DOUBLE, 0, grid->col_comm);

    //transfer of X_loc from Host -> Device
    CUDA_CHECK(cudaMemcpy(ctx->d_X, data->X_loc, bytes_X, cudaMemcpyHostToDevice));

    //Adaptive 2D block sizing (256 thread/block)
    int bx = 32;
    if (k <= 4)       bx = 4;
    else if (k <= 8)  bx = 8;
    else if (k <= 16) bx = 16;
    int by = 256 / bx;

    dim3 block(bx, by);
    dim3 grid_dim((k + bx - 1) / bx, (m_loc + by - 1) / by);

    mmv_coalesced_kernel<<<grid_dim, block>>>(ctx->d_A, ctx->d_X, ctx->d_Y_part,
                                              m_loc, n_loc, k);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // transfer Device -> Host of Y_part
    CUDA_CHECK(cudaMemcpy(data->Y_part, ctx->d_Y_part, bytes_Y, cudaMemcpyDeviceToHost));

    // horizontal reduction accross row_comm to my_col == 0 (on Host)
    MPI_Reduce(data->Y_part, data->Y_loc, m_loc * k, MPI_DOUBLE, MPI_SUM, 0, grid->row_comm);
}

void cuda_ctx_free(struct CudaContext_t *ctx) {
    if (ctx->d_A)      { cudaFree(ctx->d_A);      ctx->d_A = NULL; }
    if (ctx->d_X)      { cudaFree(ctx->d_X);      ctx->d_X = NULL; }
    if (ctx->d_Y_part) { cudaFree(ctx->d_Y_part); ctx->d_Y_part = NULL; }
}
