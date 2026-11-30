#ifndef MMV_KERNEL_CUDA_H
#define MMV_KERNEL_CUDA_H

#include "grid_2d.h"
#include "matrix_utils.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Struct that mantains the pointers to the buffer allocated in VRAM (Device).
 */
struct CudaContext_t {
    double *d_A;       // local block A_loc on GPU (m_loc x n_loc)
    double *d_X;       // local block X_loc on GPU (n_loc x k)
    double *d_Y_part;  // partial result Y_part on GPU (m_loc x k)
    int     device_id; // ID of GPU assigned to this MPI process
};

/*
 * @brief: this function select the GPU, allocate d_A, d_X e d_Y_part in VRAM and copy A_loc
 *         from RAM (Host) to VRAM (Device) one time out of the timer
 */
void cuda_ctx_init(struct CudaContext_t *ctx, struct LocalData_t *data,
                   struct Grid2D_t *grid, int k);

/*
 * @brief: this function execute the parallel computation MPI + CUDA (Y <- A * X):
 */
void mmv_cuda_kernel(struct CudaContext_t *ctx, struct LocalData_t *data,
                     struct Grid2D_t *grid, int k);

/*
 * @brief: freed all allocated buffer allocated in VRAM on the GPU.
 */
void cuda_ctx_free(struct CudaContext_t *ctx);

#ifdef __cplusplus
}
#endif

#endif /* MMV_KERNEL_CUDA_H */
