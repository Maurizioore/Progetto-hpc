#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <mpi.h>
#include <omp.h>
#include "../include/mmv_kernel.h"

/*Optimization Unrolling 4x + Blocking over j default enable*/
#ifndef NO_LOOP_UNROLLING
#define LOOP_UNROLLING 1
#else
#define LOOP_UNROLLING 0
#endif 

//dimension of the block over j to mantain the X_loc tile in cachce L1 
#define JB 128
void mmv_parallel_kernel(struct LocalData_t *data, struct Grid2D_t *grid, int k){

	//first of all extract the parameters from the structure 
	int m_loc= grid->m_loc;
	int n_loc=grid->n_loc;
	int count=k* n_loc;

	/*extract the pointers with 'restrict' to garantee to the C compiler that the buffers do not overlap in memory
	(enable SIMD and full register utilization) */
	const double * restrict A_loc= data->A_loc;
	double *restrict X_loc=data->X_loc;
	double *restrict Y_part=data->Y_part;
	double *restrict Y_loc=data->Y_loc;

	//the processes that are part of 0's row (rank 0 in col_comm) sends X_loc to the processes that belong to their same column.
	MPI_Bcast(X_loc, count, MPI_DOUBLE, 0,grid->col_comm);
#if LOOP_UNROLLING
	//now compute A_loc * Y_loc
	#pragma omp parallel for schedule(static) default(none) shared(m_loc, n_loc, k, A_loc, X_loc, Y_part)
	for(int i=0; i<m_loc; i+=4){
		if(i+3<m_loc){
			double *restrict y0=&Y_part[(size_t)(i+0)*(size_t)k];
			double *restrict y1=&Y_part[(size_t)(i+1)*(size_t)k];
			double *restrict y2=&Y_part[(size_t)(i+2)*(size_t)k];
			double *restrict y3=&Y_part[(size_t)(i+3)*(size_t)k];
			
			double *restrict a0_row=&A_loc[(size_t)(i+0)*(size_t)n_loc];
			double *restrict a1_row=&A_loc[(size_t)(i+1)*(size_t)n_loc];
			double *restrict a2_row=&A_loc[(size_t)(i+2)*(size_t)n_loc];
			double *restrict a3_row=&A_loc[(size_t)(i+3)*(size_t)n_loc];
			//zeroed the 4 row of Y_part
			#pragma omp simd
			for (int p = 0; p < k; p++) {
                		y0[p] = 0.0;
                		y1[p] = 0.0;
                		y2[p] = 0.0;
                		y3[p] = 0.0;
            		}
            		
            		//cache blocking over j (blocks of JB elements)
            		for(int jj=0;jj<n_loc;jj+=JB){
            			int j_end=(jj+JB<n_loc)?(jj+JB) : n_loc;
            			
            			for(int j=jj; j<j_end;j++){
            				double a0=a0_row[j];
            				double a1=a1_row[j];
            				double a2=a2_row[j];
            				double a3=a3_row[j];
            				const double *restrict x_row=&X_loc[(size_t)j*(size_t)k];
            				
            				//reuse of x_row[p] for 4 simoultaneously FMA operations
            				#pragma omp simd
            				for(int p=0;p<k; p++){
            					double xp=x_row[p];
            					y0[p]+=a0*xp;
            					y1[p]+=a1*xp;
            					y2[p]+=a2*xp;
            					y3[p]+=a3*xp;
            				}
            			}
            		}
            	}else{
            		for(int ii=i; ii<m_loc;ii++){
            			double *restrict y_row=&Y_part[(size_t)ii*(size_t)k];
            			const double *restrict a_row=&A_loc[(size_t)ii*(size_t)n_loc];
            			
            			#pragma omp simd
            			for(int p=0;p<k;p++){
            				y_row[p]=0.0;
            			}
            			for(int j=0;j<n_loc;j++){
            				double a_ij=a_row[j];
            				const double* restrict x_row=&X_loc[(size_t)j*(size_t)k];
            				
            				#pragma omp simd
            				for(int p=0;p<k;p++){
            					y_row[p]+=a_ij * x_row[p];
            				}
            			}
            	        }
              }
      }
//base version   	
#else
	//now compute A_loc * Y_loc
	#pragma omp parallel for schedule(static) default(none) shared(m_loc, n_loc, k, A_loc, X_loc, Y_part)
	for(int i=0; i<m_loc; i++){
		//pointers to the starts of 'i' raw of Y_part and the 'i' raw of A_loc
		double *restrict y_row= &Y_part[(size_t)i*(size_t)k];
		const double *restrict a_row=&A_loc[(size_t)i*(size_t)n_loc];
		//azzero riga i di Y_part
		#pragma omp simd
		for(int p=0;p<k;p++){
			y_row[p]=0.0;
		}
		//scorro le colonne j di A_loc che corrispondono alle righe j di X_loc
		for(int j=0; j<n_loc; j++){
			//carico A_loc[i][j] una sola volta in una variabile locale 
			double a_ij=a_row[j];
			const double *restrict x_row=&X_loc[(size_t)j*(size_t)k];
			
			//moltiplico a_ij per tutti i k elementi contigui della riga j di X_loc
			#pragma omp simd
			for(int p=0;p<k;p++){
				y_row[p]+=a_ij*x_row[p];
			}
			
		}
	}
#endif
	//now we can sum in horizontal way accross the row using row_comm. All the processes that live in the same row in the chessboard summ 
	//they're vectors Y_part (m_loc*k). The final result is deposited in Y_loc matrix of the first columns 
	MPI_Reduce(Y_part, Y_loc,m_loc*k,MPI_DOUBLE,MPI_SUM,0,grid->row_comm);
}

void mmv_serial_kernel(const double *A, const double *X, double *Y, int M, int N, int k){
	for(int i=0; i<M; i++){
	//azzero la riga i di Y
		for(int p=0; p<k; p++){
			Y[(size_t)i * (size_t)k +(size_t)p]=0.0;
		} 
		//execute product row per column
		for(int j=0; j<N; j++){
			double a_ij=A[(size_t)i*(size_t)N+(size_t)j];
			for(int p=0;p<k; p++){
				Y[(size_t)i*(size_t)k+(size_t)p]+=a_ij*X[(size_t)j*(size_t)k+(size_t)p];
			}
		}
	}
}

