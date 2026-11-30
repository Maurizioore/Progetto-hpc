#ifndef MATRIX_UTILS_H
#define MATRIX_UTILS_H
#include "grid_2d.h"

#define DEFAULT_SEED_A 1000U
#define DEFAULT_SEED_X 5000U

struct LocalData_t{
	double *A_loc;
	double *X_loc;
	double *Y_part;
	double *Y_loc;
};

/*
@brief: this function allocate the local buffer in data and populate A_loc (on every process) and X_loc(only on the process belong the first row (my_row==0). This operation of pre-processing 
operation takes place outside the benchmark timer */
void allocate_and_generate_data(struct LocalData_t *data, struct Grid2D_t *grid, int M, int N, int k, int mode);

/*
*@brief: this function populate the submatrix with dimension set to m_loc * n_loc which start to global coordinate (r_off,c_off) within a global matrix 
of dimension M*N*/
void populate_submatrix(double *data ,unsigned int base_seed,int m_loc, int n_loc, int r_off, int c_off, int M_glob, int N_glob, int mode);

/*
@brief: this function free the allocated memory 
*/
void free_local_data(struct LocalData_t *data);


#endif 
