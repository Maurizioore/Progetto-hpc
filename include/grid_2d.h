#ifndef GRID_2D_H
#define GRID_2D_H

#include <mpi.h>
#define NDIMS 2

struct Grid2D_t{
    // chessboard dimension and rank
    int P_rows; //total number of row in the processes chessboard's
    int P_cols; //total number of column in the processes chessboard's
    int world_rank; //original rank in MPI_COMM_WORLD
    int rank_2d; // rank within comunicator 

    int m_loc; // number of row of local matrix A_loc
    int n_loc; // number og col of local matrix A_loc
    int row_start_glob; // global index (0 ..  M-1) of the my first row of the local block
    int col_start_glob; //glonbal index (0 .. N-1) of the my first col of the local block

    int my_row; // row where process is (from 0 to P_rows-1)
    int my_col; // col where process is (from 0 to P_cols-1)
    
    
    // MPI comunicator
    MPI_Comm col_comm; // Vertical comunicator, groups the process of the same column
    MPI_Comm row_comm; // Horizontal comunicator, groups the process of the same line
    MPI_Comm comm_2d; //2D chessboard comunicator 
};

/*
@brief: function used for calculating the 1D partition. This will be used from the 0 processor 
when he want to know how many row has received each process
@param N_glob : total dimension to divide ( M row or N col)
@param P: number of processes along that size (i.e how many processes we have along P_rows or P_cols)
@param coord: coordinate of the process along that dimension
@param n_loc:  number of element assigned to that process
@param start_glob: global start index for this process  */

void get_local_partition(int N_glob, int P, int coord, int *n_loc, int *start_glob);

/*
@brief:initialize the 2D topology and the rows and columns comunicator*/
void grid_2d_init(struct Grid2D_t *grid, int M, int N, int P_rows, int P_cols);

/*free the created comunicator*/
void grid_2d_free(struct Grid2D_t *grid);

#endif
