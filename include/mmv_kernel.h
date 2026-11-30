#ifndef MMV_KERNEL_H
#define MMV_KERNEL_H

#include "grid_2d.h"
#include "matrix_utils.h"
/*
@brief: this function executes the parallel computational kernel Y<-A*X on a "D grid
Combines MPI data exchange (vertical broadcast over col_comm and horizontal reduction over row_comm) with OpenMP+SIMD parallelization
This function measured by the benchmark timer

@param data: pointer to the structure containing local buffers (A_loc, X_loc, Y_part, Y_loc)
@param grid: pointer to the 2D topology structure (m_loc, n_loc, col_comm, row_comm)
@param k: number of columns in the multivectors X and Y
*/
void mmv_parallel_kernel(struct LocalData_t *data, struct Grid2D_t *grid, int k);

/*
@brief: this function implement minimal serial reference for the  product Y<- A*X used by process 0 during functional testing
to verify the correctness of the parallel result

@param A: dense global matrix of dimension [M x N]
@param X: dense multivector of dimension [N x k]
@param Y: [OUT] result multivector of dimension [M x k]
@param M: number of A's and Y's rows
@param N: number of A's and X's rows
@param k: number of X's and Y's columns*/
void mmv_serial_kernel(const double *A, const double *X, double *Y, int M, int N, int k);

#endif
