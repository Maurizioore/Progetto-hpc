#include<stdio.h>
#include<stdlib.h>
#include<stdint.h>
#include<omp.h>
#include<mpi.h>
#include "../include/benchmark.h"
#include "../include/grid_2d.h"
#include "../include/matrix_utils.h"
#include "../include/mmv_kernel.h"
#include <unistd.h>


/*
 * @brief: print all  blocchs A_loc, X_loc,
 *         Y_part, Y_loc of various process
 */
void visual_debug_test(struct LocalData_t *data, struct Grid2D_t *grid,
                       int M, int N, int k, int mode) {
    int total_procs = grid->P_rows * grid->P_cols;

    if (grid->rank_2d == 0) {
        printf("\n==================== 1. STAMPA BLOCCHI A_loc ====================\n");
    }
    usleep(1000);
    MPI_Barrier(grid->comm_2d);

    for (int p = 0; p < total_procs; p++) {
        if (grid->rank_2d == p) {
            printf("[Proc rank_2d=%d | coords=(%d,%d)] A_loc (%dx%d) [righe glob %d..%d, col glob %d..%d]:\n",
                   grid->rank_2d, grid->my_row, grid->my_col, grid->m_loc, grid->n_loc,
                   grid->row_start_glob, grid->row_start_glob + grid->m_loc - 1,
                   grid->col_start_glob, grid->col_start_glob + grid->n_loc - 1);
            for (int i = 0; i < grid->m_loc; i++) {
                printf("   ");
                for (int j = 0; j < grid->n_loc; j++) {
                    printf("%8.4f ", data->A_loc[i * grid->n_loc + j]);
                }
                printf("\n");
            }
            fflush(stdout);
        }
        usleep(1000);
        MPI_Barrier(grid->comm_2d);
    }

    if (grid->rank_2d == 0) {
        printf("\n==================== 2. STAMPA BLOCCHI X_loc (Prima del Bcast) ====================\n");
    }
    usleep(1000);
    MPI_Barrier(grid->comm_2d);

    for (int p = 0; p < total_procs; p++) {
        if (grid->rank_2d == p && grid->my_row == 0) {
            printf("[Proc rank_2d=%d | coords=(0,%d)] X_loc (%dx%d) [righe glob di X %d..%d]:\n",
                   grid->rank_2d, grid->my_col, grid->n_loc, k,
                   grid->col_start_glob, grid->col_start_glob + grid->n_loc - 1);
            for (int i = 0; i < grid->n_loc; i++) {
                printf("   ");
                for (int j = 0; j < k; j++) {
                    printf("%8.4f ", data->X_loc[i * k + j]);
                }
                printf("\n");
            }
            fflush(stdout);
        }
        usleep(1000);
        MPI_Barrier(grid->comm_2d);
    }

    mmv_parallel_kernel(data, grid, k);

    if (grid->rank_2d == 0) {
        printf("\n==================== 3. STAMPA Y_part (Prodotti Parziali Locali) ====================\n");
    }
    usleep(1000);
    MPI_Barrier(grid->comm_2d);

    for (int p = 0; p < total_procs; p++) {
        if (grid->rank_2d == p) {
            printf("[Proc rank_2d=%d | coords=(%d,%d)] Y_part = A_loc * X_loc (%dx%d):\n",
                   grid->rank_2d, grid->my_row, grid->my_col, grid->m_loc, k);
            for (int i = 0; i < grid->m_loc; i++) {
                printf("   ");
                for (int j = 0; j < k; j++) {
                    printf("%8.4f ", data->Y_part[i * k + j]);
                }
                printf("\n");
            }
            fflush(stdout);
        }
        usleep(1000);
        MPI_Barrier(grid->comm_2d);
    }

    if (grid->rank_2d == 0) {
        printf("\n==================== 4. STAMPA Y_loc FINALE PARALLELO (su my_col == 0) ====================\n");
    }
    usleep(1000);
    MPI_Barrier(grid->comm_2d);

    for (int p = 0; p < total_procs; p++) {
        if (grid->rank_2d == p && grid->my_col == 0) {
            printf("[Proc rank_2d=%d | coords=(%d,0)] Y_loc FINALE (%dx%d) [righe glob di Y %d..%d]:\n",
                   grid->rank_2d, grid->my_row, grid->m_loc, k,
                   grid->row_start_glob, grid->row_start_glob + grid->m_loc - 1);
            for (int i = 0; i < grid->m_loc; i++) {
                printf("   ");
                for (int j = 0; j < k; j++) {
                    printf("%8.4f ", data->Y_loc[i * k + j]);
                }
                printf("\n");
            }
            fflush(stdout);
        }
        usleep(1000);
        MPI_Barrier(grid->comm_2d);
    }

    if (grid->rank_2d == 0) {
        printf("\n==================== 5. VERIFICA SERIALE INTERA (su Rank 0) ====================\n");
        double *A_ser = (double *)malloc((size_t)M * N * sizeof(double));
        double *X_ser = (double *)malloc((size_t)N * k * sizeof(double));
        double *Y_ser = (double *)malloc((size_t)M * k * sizeof(double));

        populate_submatrix(A_ser, DEFAULT_SEED_A, M, N, 0, 0, M, N, mode);
        populate_submatrix(X_ser, DEFAULT_SEED_X, N, k, 0, 0, N, k, mode);
        mmv_serial_kernel(A_ser, X_ser, Y_ser, M, N, k);

        printf("Matrice A Globale Intera (%dx%d):\n", M, N);
        for (int i = 0; i < M; i++) {
            printf("   ");
            for (int j = 0; j < N; j++) printf("%8.4f ", A_ser[i * N + j]);
            printf("\n");
        }

        printf("\nMultivettore X Globale Intero (%dx%d):\n", N, k);
        for (int i = 0; i < N; i++) {
            printf("   ");
            for (int j = 0; j < k; j++) printf("%8.4f ", X_ser[i * k + j]);
            printf("\n");
        }

        printf("\nMultivettore Y_seriale = A * X Globale Intero (%dx%d):\n", M, k);
        for (int i = 0; i < M; i++) {
            printf("   ");
            for (int j = 0; j < k; j++) printf("%8.4f ", Y_ser[i * k + j]);
            printf("\n");
        }
        printf("================================================================================\n\n");

        free(A_ser);
        free(X_ser);
        free(Y_ser);
    }
    usleep(1000);
    MPI_Barrier(grid->comm_2d);
}

void print_usage(const char *prog_name) {
    fprintf(stderr, "\n================================================================================\n");
    fprintf(stderr, " ERRORE PARAMETRI! Uso corretto del programma:\n");
    fprintf(stderr, "   mpirun -np <P> %s <M> <N> <k> <P_rows> <P_cols> [n_iters] [mode] [check]\n\n", prog_name);
    fprintf(stderr, " Parametri obbligatori:\n");
    fprintf(stderr, "   - M        : Numero di righe della matrice A (> 0)\n");
    fprintf(stderr, "   - N        : Numero di colonne di A / righe del multivettore X (> 0)\n");
    fprintf(stderr, "   - k        : Numero di colonne dei multivettori X e Y (es. 3, 6, 8, 20, 32)\n");
    fprintf(stderr, "   - P_rows   : Numero di righe della griglia 2D di processi (> 0)\n");
    fprintf(stderr, "   - P_cols   : Numero di colonne della griglia 2D di processi (> 0)\n");
    fprintf(stderr, "                (NOTA: P_rows * P_cols DEVE essere uguale a <P>!)\n\n");
    fprintf(stderr, " Parametri opzionali (con valore di default se omessi):\n");
    fprintf(stderr, "   - n_iters  : Numero di ripetizioni del nucleo per il benchmark (default: 20)\n");
    fprintf(stderr, "   - mode     : Strategia generazione dati: 0 = Formula, 1 = Pseudocasuale (default: 1)\n");
    fprintf(stderr, "   - check    : Collaudo seriale finale: 1 = Attivo, 0 = Disattivo (default: 1)\n");
    fprintf(stderr, "   - use_cuda    : uso o meno di cuda: 1 = Attivo, 0 = Disattivo (default: 0)\n");
    fprintf(stderr, "================================================================================\n\n");
}
int main(int argc, char *argv[]){
    //start the MPI section
    MPI_Init(&argc,&argv);

    // declare parameter for mpi
    int my_rank;
    int total_number_of_processes;

    //retrive who i am & how many process the user launched
    MPI_Comm_size(MPI_COMM_WORLD, &total_number_of_processes);
    MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);


    if(argc<6){
        if (my_rank==0) {
            print_usage(argv[0]);
        }
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    //retrive of the argument passed

    int M=atoi(argv[1]); // row of A
    int N=atoi(argv[2]); // column of A and row of X
    int k=atoi(argv[3]); //column of X and Y
    int P_rows=atoi(argv[4]); //row of the chessboard of the process
    int P_cols=atoi(argv[5]); //column of the chessboard of the process

    //read the oprtional parameter maybe passed by the user
    int n_iters=(argc>6) ? atoi(argv[6]) : 20;
    int mode=(argc>7) ? atoi(argv[7]) :1; // mode == 0 analytic formula, mode == 1 pseudocasual formula
    int check=(argc>8) ? atoi(argv[8]) : 1; // check == 0 disable final serial test, check == 1 enable
    
    int use_cuda = (argc > 9) ? atoi(argv[9]) : 0; // 0 = OpenMP+MPI defualt, 1 = CUDA+MPI
    //check if the user pass a valid parameters
    if (M<=0 || N<=0 || k<=0 ||P_rows <=0 || P_cols <=0 || n_iters<=0 || mode < 0 || mode > 1 || check <0 || check > 1 ||use_cuda>1 || use_cuda<0) {
        if (my_rank==0) {
            fprintf(stderr,"Errore: alcuni parametri non sono stati passati correttamente\n");
        }
        MPI_Finalize();
        return EXIT_FAILURE;
    }
    //check if the user request to use CUDA on a binary compiled without CUDA
#ifndef USE_CUDA
    if (use_cuda == 1) {
    	if (my_rank == 0) {
        	fprintf(stderr, "Errore: hai richiesto CUDA (use_cuda=1), ma il programma è stato compilato senza supporto CUDA! Usa 'make cuda'.\n");
    }
    MPI_Finalize();
    return EXIT_FAILURE;
}
#endif

    //The product P_rows * P_cols must be equal with the number of processes user launched
    if((P_rows * P_cols) != total_number_of_processes) {
        if (my_rank==0) {
            fprintf(stderr,"Errore: griglia 2D non valida: P_rows (%d) * P_cols (%d) = %d ma hai lanciato mpirun con -np %d processi!\n",
                P_rows,P_cols,P_rows * P_cols,total_number_of_processes);
        }
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    // avoid grids with more processes than array rows/columns
    if (M<P_rows || N< P_cols ) {
        if (my_rank==0) {
            fprintf(stderr, "Errore: la matrice A:  (%d x %d) è più piccola della griglia di processi:(%d x %d)!\n",M, N, P_rows, P_cols);
        }
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    //arrived here we are sure that the user pass valid inputs, now we can start with the real work

    /*creation of the 2D Cartesian topology and calculation of the partitions;
     *the grid structure contains the communicators (comm_2d, row_comm, col_comm),
     *the process coordinates within the grid (my_row, my_col),
     *and the size of the local subgrid A_loc (m_loc * n_loc)*/
     struct Grid2D_t grid_2d;
     grid_2d_init(&grid_2d,M,N,P_rows,P_cols);

    /*local memory allocation and preprocessing. Each process allocates its own small block A_loc (m_loc * n_loc),
     * the buffer X_loc (n_loc * k), the temporary buffer Y_part (m_loc * k), and—if it is in the first column (my_col == 0)—Y_loc (m_loc * k)
     */
     
     struct LocalData_t data;
     allocate_and_generate_data(&data, &grid_2d, M, N, k, mode);
     //at this point every process has populate his A_loc matrix, the process in the row 0 have also X_loc populated 
     //and Y_part setted to 0.0. Also the process in the column 0 have Y_loc setted to 0.0
     
     if (M <= 10 && N <= 10) {
        visual_debug_test(&data, &grid_2d, M, N, k, mode);
    }
    
     struct BenchmarkResult_t res;
     run_benchmark(&res,&data,&grid_2d,M,N,k,n_iters,use_cuda);
     if(check==1){
     	validate_result(&data,&grid_2d,M,N,k,mode);
     }
     
     grid_2d_free(&grid_2d);
     free_local_data(&data);
    
    MPI_Finalize();
    return EXIT_SUCCESS;
}


