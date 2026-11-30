#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#include <mpi.h>
#include <math.h>
#include "../include/benchmark.h"
#include "../include/mmv_kernel.h"

#ifdef USE_CUDA
#include "../include/mmv_kernel_cuda.h"
#endif


void print_results(struct BenchmarkResult_t *res,struct Grid2D_t *grid, int M, int N, int k,int total_number_of_MPI_process,int use_cuda ){

	printf("\n================================================================================\n");
        printf(" RISULTATI BENCHMARK: Y <- A * X\n");
        printf("--------------------------------------------------------------------------------\n");
        printf(" Dimensioni Matrice A : %d x %d  |  Colonne Multivettore (k) : %d\n", M, N, k);
        printf(" Griglia Processi MPI : %d x %d (%d processi totali)\n", grid->P_rows, grid->P_cols, total_number_of_MPI_process);
        printf(" Thread OpenMP / proc : %d       (%d flussi paralleli totali)\n", res->omp_threads, total_number_of_MPI_process * res->omp_threads);
        printf(" Iterazioni misurate  : %d\n", res->n_iters);
        printf(" Tempo Totale         : %.6f s\n", res->total_time);
        printf(" Tempo Medio (T)      : %.6f s\n", res->avg_time);
        printf(" Performance          : %.4f GFLOPS  (%.2f MFLOPS)\n", res->gflops, res->gflops * 1000.0);
        printf("================================================================================\n");
        printf("CSV_ROW,%d,%d,%d,%d,%d,%d,%d,%.6f,%.4f\n",
               M, N, k, grid->P_rows, grid->P_cols, res->omp_threads,
               res->n_iters, res->avg_time, res->gflops);
        if(use_cuda==1){
       		printf("Back-edn di calcolo: CUDA + MPI\n");
       	}else{
       		printf("Back-edn di calcolo: OPEN-MP + MPI\n");
       }
}

/*
@brief: this function launch the warm-up lap mmv_parallel_kernel. Starts the timer and call n_iters time the mmv_parallel_kernel function. Retrive the max_time elapsed and print the results*/
void run_benchmark(struct BenchmarkResult_t *res, struct LocalData_t *data, struct Grid2D_t *grid, int M, int N, int k, int n_iters,int use_cuda){
	
	int total_number_of_MPI_process=grid->P_rows*grid->P_cols;
	res->n_iters=n_iters;
	//set num_thread =1 for security in the case that the program is compiled without OpenMP support
	int num_threads=1;
	//a group of thread is created by the process whic execute this code 
	#pragma omp parallel
	{
		//only one thread execute e istruction that follow this pragma single, all the others jump to the next istruction 
		#pragma omp single
		num_threads=omp_get_num_threads(); //this can be setted by the user throught environment variable or can be setted by the compiler 
	}
	
	res->omp_threads=num_threads;
	#ifdef USE_CUDA
	struct CudaContext_t cuda_ctx;
	if(use_cuda==1){
		cuda_ctx_init(&cuda_ctx, data, grid, k);
	}
	#endif
	
	//first think to do is the warm-up lap out of the stopwatch, this help with the inizialization of the threads belog to the OpenMP's pool, inizialization of comunication channels and the load of the instruction in the cache 
	#ifdef USE_CUDA
	if(use_cuda==1){
		mmv_cuda_kernel(&cuda_ctx, data, grid, k);
	}else{
		mmv_parallel_kernel(data,grid,k);
	}
	#else
	mmv_parallel_kernel(data, grid, k);
	#endif
	
	//now allign all the process in the start line, this ensure that all the process start at the same instant
	MPI_Barrier(grid->comm_2d);
	//start the timer
	double start=MPI_Wtime();
	//now call kerbel for n_iters time 
	for(int i=0;i<n_iters;i++){
		#ifdef USE_CUDA
		if (use_cuda == 1) {
    			mmv_cuda_kernel(&cuda_ctx, data, grid, k);
		} else {
    			mmv_parallel_kernel(data, grid, k);
		}
		#else
		mmv_parallel_kernel(data, grid, k);
		#endif
	}
	double end= MPI_Wtime();
	double total_local_time=end-start;
	
	//retrive of the parallel time elapsed
	double max_elapsed=0.0;
	//retrive all the total_local_time from every process that belong to grid->comm_2d comunicator, found the higher timer from all the timer and store it into the max_elapsed variable of the 0 rank process .
	//in brief we measure exactly how much time it took for the entire system to complete all the n_iters iterations
	MPI_Reduce(&total_local_time,&max_elapsed,1,MPI_DOUBLE,MPI_MAX,0,grid->comm_2d);
	
	#ifdef USE_CUDA
	if(use_cuda==1){
		cuda_ctx_free(&cuda_ctx);
	}
	#endif
	
	//now root's max_elapsed contain the final result. Save this in the entry of the benchmark
	if(grid->rank_2d == 0){
		res->total_time=max_elapsed;
		res->avg_time=max_elapsed/(double)n_iters;
		
		double total_flops=2.0*(double)M*(double)N*(double)k;
		res->gflops=(total_flops)/(res->avg_time * 1.0e9);
		print_results(res,grid,M,N,k,total_number_of_MPI_process,use_cuda);
	}	
}

/*
@brief: this function performs an automated functional test:
- the processes in the first column (my_col==0) send their respective Y_loc to the process (0,0) via MPI_Gatherv on col_comm
- the process (0.0) generates the global A and X, executes mmv_serial_kernel and calculate the relative error in the inifity norm 
|Y_par - Y_ser|/|Y_ser|*/

void validate_result(struct LocalData_t *data, struct Grid2D_t *grid, int M, int N, int k, int mode){
	
	if(grid->my_col !=0){
		return;
	}
	
	int *recvcounts=NULL;
	int *displs=NULL;
	double *Y_par_glob=NULL;
	
	//the process in the position (0,0) prepare the global buffer Y_par_glob (M*k) and the array used for MPI_Gatherv
	if(grid->my_row==0){
	
		recvcounts=(int*)malloc((size_t)grid->P_rows * sizeof(int));
		displs=(int*)malloc((size_t)grid->P_rows * sizeof(int));
		Y_par_glob=(double*)malloc((size_t)M * (size_t)k * sizeof(double));
		
		if(!recvcounts || !displs || !Y_par_glob){
			fprintf(stderr,"FATAL ERROR: insufficient memory on process rank 0 for testing\n");
			MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
		}
		
		//Now we should populate the just allocated matrix follow the documentation:
		//- the element recvcount[i] represents how many elements we receive from the process 'i'
		//- the element displs[i] represents the index within recvbuf from wich the bytes will be copied
		
		for(int i=0;i<grid->P_rows;i++){
			int n_loc,start_glob;
			get_local_partition(M,grid->P_rows,i,&n_loc,&start_glob);
			
			//il processo 'i' ha n_loc elementi * k (perchè ha ricevuto gli altri n_loc elementi dai processi della sua stessa riga di appartenenza) quindi il processo 'i' invia n_loc * k elementi
			recvcounts[i]=n_loc*k;
			//i dati del processo 'i' vanno posizionati nell array 'Y_par_glob' a partire dall'elemento # start_glob*k
			displs[i]=start_glob *k;
		}
		
	}
	//raccolgo tutti i blocchi Y_loc dei processi della colonna 0, nell array Y_par_glob (che appartiene solo a root)
	MPI_Gatherv(data->Y_loc,grid->m_loc * k, MPI_DOUBLE,Y_par_glob,recvcounts,displs,MPI_DOUBLE,0,grid->col_comm);
	
	//now the process in the position (0,0) execute the serial version and compare the results 
	if(grid->my_row==0){
		double *A_ser = (double *)malloc((size_t)M * N * sizeof(double));
        	double *X_ser = (double *)malloc((size_t)N * k * sizeof(double));
        	double *Y_ser = (double *)malloc((size_t)M * k * sizeof(double));
		
		if (!A_ser || !X_ser || !Y_ser) {
            		fprintf(stderr, "ERROR: Memoria insufficiente per le matrici seriali di collaudo!\n");
            		MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
       		}
       		//Generate A and X with the same 'seed' and 'mode' that we have alredy used in the parallel version
        	populate_submatrix(A_ser, DEFAULT_SEED_A, M, N, 0, 0, M, N, mode);
        	populate_submatrix(X_ser, DEFAULT_SEED_X, N, k, 0, 0, N, k, mode);
        	
        	//Compute in serial way
        	mmv_serial_kernel(A_ser, X_ser, Y_ser, M, N, k);
        	
        	//Compute relative errors
        	//max absolute error
        	double max_diff=0.0;
        	//max value of referiments
        	double max_ref=0.0;
        	
        	for(size_t i=0; i<(size_t)M*(size_t)k; i++){
        		//compute numerical distance between Y_par and Y_ser
        		double diff=fabs(Y_par_glob[i]-Y_ser[i]);
        		//take the absoulte value of the corrected serial numeber 
        		double ref=fabs(Y_ser[i]);
        		
        		if(diff>max_diff){
        			max_diff=diff;
        		}
        		if(ref>max_ref){
        			max_ref=ref;
        		}
        	}
        	double rel_error= (max_ref>0.0) ? (max_diff/max_ref) : max_diff;

        	printf(" [COLLAUDO FUNZIONALE] Errore Relativo (Norma Inf): %.3e  -->  %s\n",
               rel_error, (rel_error < 1e-12) ? "SUPERATO (OK!)" : "FALLITO!");
        	printf("================================================================================\n\n");

        	free(A_ser);
        	free(X_ser);
        	free(Y_ser);
        	free(recvcounts);
        	free(displs);
        	free(Y_par_glob);	
        		
        	
	}

}
