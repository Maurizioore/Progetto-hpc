#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#include "../include/matrix_utils.h"

double compute_element_value(int i_glob, int j_glob, int M, int N, int mode, unsigned int seed_A){
	//follow the formula 
	return ((double)(i_glob+1)+0.5*(double)(j_glob+1))/(double)(M+N);
}
/*
*@brief: this function is used to allocate contigous memory and check that malloc not return NULL. In Out-Of_Memory case quit the entire job
*/
void* safe_malloc(size_t num_elements, size_t elements_size, const char *var_name, int rank){
	size_t total_bytes= num_elements * elements_size;
	if(total_bytes==0){
		return NULL;
	}
	void *ptr=malloc(total_bytes);
	if(ptr==NULL){
		fprintf(stderr,"FATAL ERROR: Processo rank %d: impossible to allocate %.2f MB for '%s'!\n",rank,(double)total_bytes / (1024.0 * 1024.0),var_name);
		MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
			
	}
	return ptr;	
}


//this function populate the memory allocated for the A_loc and X_loc sub-matrix's
void populate_submatrix(double *data ,unsigned int base_seed,int m_loc, int n_loc, int r_off, int c_off, int M_glob, int N_glob, int mode){
	
	//generate the element of the submatrix A_loc
	#pragma omp parallel for schedule(static) default(none) \
                             shared(data, m_loc, n_loc, r_off, c_off, M_glob, N_glob, mode, base_seed)
    for (int i_loc = 0; i_loc < m_loc; i_loc++) {
    	//global row in the original matrix A
        int i_glob = r_off + i_loc; 
        //compute start address of local row that start in the i_loc position
        double *row_ptr = &(data[(size_t)i_loc * (size_t)n_loc]);
	
	if(mode==0){
	   for (int j_loc = 0; j_loc < n_loc; j_loc++) {
               	//global column in the original matrix A
               	int j_glob = c_off + j_loc;
          	row_ptr[j_loc] = compute_element_value(i_glob, j_glob, M_glob, N_glob, mode, base_seed);
       	   }	
       }else{
       	  // generazione pseudo-casuale ripetible: ogni riga globale parte dal suo seme fisso: base_seed + i_glob
       	  unsigned int row_seed=base_seed+(unsigned int) i_glob;
       
       	  //scartiamo c_off numeri casuali della riga (quelli che appartengono agli altri processi alla nostra sinistra
       	  for(int c=0; c< c_off; c++){
       		//questo perche rand_r legge il valore attuale dentro row_seed e lo sovrascive
      		//se due processi partono da seed=x , la formula produrrà sempre lo stesso risultato, facciamo questo quindi per far si che processi diversi producano valori diversi nella loro matrice 
       		rand_r(&row_seed);
       	 }
         //estraiamo i nostri n_loc numeri casuali tra [0 e 1]
         for (int j_loc=0; j_loc<n_loc;j_loc++){
       		//rand_r restituisce un numero compreso tra 0 e RAND_MAX. Dividendo per 
       		//RAND_MAX andiamo a normalizzare il risultato
       		row_ptr[j_loc]=(double)rand_r(&row_seed)/(double)RAND_MAX;
       	 }
      }
   }
}

void allocate_and_generate_data(struct LocalData_t *data, struct Grid2D_t *grid, int M, int N, int k, int mode){

	int m_loc=grid->m_loc;
	int n_loc=grid->n_loc;
	int r_off=grid->row_start_glob;
	int c_off=grid->col_start_glob;
	
	data->A_loc=(double*)safe_malloc((size_t)m_loc*(size_t)n_loc, sizeof(double),"A_loc", grid->world_rank);
	data->X_loc=(double*)safe_malloc((size_t)k*(size_t)n_loc,sizeof(double),"X_loc",grid->world_rank);
	data->Y_part=(double*)safe_malloc((size_t)k*(size_t)m_loc,sizeof(double), "Y_part",grid->world_rank);
	
	//Y_loc is used only by the processes that lives in the first column (my_col==0);
	if (grid->my_col == 0) {
        	data->Y_loc = (double*) safe_malloc((size_t)m_loc * (size_t)k, sizeof(double), "Y_loc", grid->world_rank);
    	} else {
        data->Y_loc = NULL;
    	}
    	
    	//start the generation of A_loc
	populate_submatrix(data->A_loc,DEFAULT_SEED_A,m_loc,n_loc,r_off,c_off,M,N,mode);
	
	if(grid->my_row==0){
		//populate the X_loc for the process in the 0 row
		populate_submatrix(data->X_loc,DEFAULT_SEED_X,n_loc,k,c_off,0,N,k,mode);
	}else{
	 	//gli altri processi azzerano X_loc, lo riceveranno dal processo che risiede nella loro stessa colonna
	 	for(size_t i=0; i<(size_t)k*(size_t)n_loc; i++){
	 		data->X_loc[i]=0.0;
		}
	}
	//azzeriamo Y_part & Y_loc per evitare valori spazzatura o NaN
	for(size_t i=0; i<(size_t)k*(size_t)m_loc; i++){
		data->Y_part[i]=0.0;
		if (grid->my_col == 0){
			data->Y_loc[i]=0.0;
		}
	}
}

void free_local_data(struct LocalData_t *data){
	if(data->A_loc!=NULL){
		free(data->A_loc);
		data->A_loc=NULL;
	}
	if(data->X_loc!=NULL){
		free(data->X_loc);
		data->X_loc=NULL;
	}
	if(data->Y_loc!=NULL){
		free(data->Y_loc);
		data->Y_loc=NULL;
	}
	if(data->Y_part!=NULL){
		free(data->Y_part);
		data->Y_part=NULL;
	}
}
