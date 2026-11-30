// this file implement the MPI 2D chessboard and computate the block partition with the management of the rest
#include <stdio.h>
#include <stdlib.h>
#include "../include/grid_2d.h"


/*this function compute how many elements (n_locs) and which global start index (start_ghlob) are up to the process with coordinated set top "coord" (from 0 to P-1) dividing N_glob elements
*/
void get_local_partition(int N_glob, int P, int coord, int *n_loc, int *start_glob){
   
    int q=N_glob/P; //quoziente 
    int r=N_glob%P; //resto

    if(coord<r){
        //first "r" processes receive one more element
        *n_loc=q+1;
        *start_glob= coord * (q+1);

    }else{
        *n_loc=q;
        *start_glob= coord * q + r;
    }
        
}

/*this function initialize the Grid2D_t structure for the current process*/
void grid_2d_init(struct Grid2D_t *grid, int M, int N, int P_rows, int P_cols){
    
    //save the grid dimension and the original global rank
    grid->P_rows=P_rows;
    grid->P_cols=P_cols;
    MPI_Comm_rank(MPI_COMM_WORLD, &(grid->world_rank));
    
    //Create cartesian comunicatot (not peiodical with reorder set to active)
    int dims[NDIMS]={P_rows, P_cols};
    int periods[NDIMS]={0,0};
    int reorder=1; //MPI optimize map on physical core
    MPI_Cart_create(MPI_COMM_WORLD, NDIMS, dims, periods, reorder, &(grid->comm_2d));
    
    //obtain rank of the process in the grid
    MPI_Comm_rank(grid->comm_2d, &(grid->rank_2d));
    
    int grid_dimension=2;
    int coords[grid_dimension];
    //retrive cartesian coordinate of the process in the 2d grid
    MPI_Cart_coords(grid->comm_2d, grid->rank_2d,grid_dimension,coords);
    grid->my_row=coords[0]; //the row of the process in the chessboard
    grid->my_col=coords[1]; //the col associated to the process in the chessboard
   
    //fix the row and let the column vary, all the process with the same "my_row" end in the same "row_comm" 
    int remain_row[2]={0,1}; 
    MPI_Cart_sub(grid->comm_2d,remain_row,&(grid->row_comm));
    
    //fix the column and let the row vary, all the process with the same "my_col" end in the same "col_comm"
    int remain_col[2]={1,0};
    MPI_Cart_sub(grid->comm_2d,remain_col, &(grid->col_comm));

    //compute the dimensions of A_loc (m_loc * n_loc) and global offset, divide M row of A for the P_row rows of the grid 
    get_local_partition(M, P_rows, grid->my_row,&(grid->m_loc), &(grid->row_start_glob));
    //continue the computation of A_loc ang global offset, divide N col of A for P_col cols of the grid
    get_local_partition(N, P_cols, grid->my_col, &(grid->n_loc), &(grid->col_start_glob));
    //now every process know his position in the chessboard, the start point, his row, col and comunicator with other process that that are part of its same row and column and the dimension of his A_loc matrix.
}

//free the MPI comunicator allocated by grid_2d_init
void grid_2d_free(struct Grid2D_t *grid) {
    if (grid->row_comm != MPI_COMM_NULL) {
        MPI_Comm_free(&(grid->row_comm));
    }
    if (grid->col_comm != MPI_COMM_NULL) {
        MPI_Comm_free(&(grid->col_comm));
    }
    if (grid->comm_2d != MPI_COMM_NULL) {
        MPI_Comm_free(&(grid->comm_2d));
    }
}
