#!/bin/bash

# Script di raccolta benchmark CUDA + Confronto CPU vs GPU su 'calcpar'
# Hardware GPU: NVIDIA Quadro RTX 5000 (16 GB GDDR6, CC 7.5, Peak FP64 ~348.5 GFLOPS)


set -e

BIN="./bin/mmv_cuda"
OUT_CSV="results/performance_data_cuda.csv"
N_ITERS=20
MODE=1       # 1 = Pseudocasuale ripetibile
CHECK=0      # 0 = Disabilitato durante i benchmark per velocità

mkdir -p results

echo "test_group,backend,M,N,k,P_rows,P_cols,omp_threads,n_iters,avg_time_s,gflops" > "$OUT_CSV"

run_case() {
    local group=$1
    local backend=$2
    local use_cuda=$3
    local omp_t=$4
    local np=$5
    local map_flags=$6
    local M=$7
    local N=$8
    local k=$9
    local pr=${10}
    local pc=${11}

    echo ">>> [$group | $backend] M=$M N=$N k=$k | MPI=${pr}x${pc} OMP=$omp_t"
    local row
    row=$(OMP_NUM_THREADS=$omp_t OMP_PROC_BIND=close OMP_PLACES=cores \
          mpirun -np $np $map_flags "$BIN" $M $N $k $pr $pc $N_ITERS $MODE $CHECK $use_cuda \
          | grep "^CSV_ROW," | sed 's/^CSV_ROW,//')

    echo "${group},${backend},${row}" >> "$OUT_CSV"
}


# CONFRONTO DIRETTO CPU (20 core, 2x10 NUMA) vs GPU (RTX 5000) su 16000x16000

for k in 3 6 8 20 32; do
    run_case "cpu_vs_gpu" "cpu"  0 10 2 "--map-by ppr:1:socket:PE=10" 16000 16000 $k 2 1
    run_case "cpu_vs_gpu" "cuda" 1 1  1 ""                            16000 16000 $k 1 1
done


# CRESCITA DIMENSIONI M, N e IMPATTO DI k SU GPU (3 rapporti di forma, 1x1)


# 2A. Matrice Quadrata (M = N)
for size in 2000 4000 8000 12000 16000 20000; do
    for k in 3 6 8 20 32; do
        run_case "cuda_ratio_square" "cuda" 1 1 1 "" $size $size $k 1 1
    done
done

# 2B. Matrice Alta e Stretta (M = 3 * N)
for N_val in 1000 2000 4000 6000 8000; do
    M_val=$((3 * N_val))
    for k in 3 6 8 20 32; do
        run_case "cuda_ratio_tall_3N" "cuda" 1 1 1 "" $M_val $N_val $k 1 1
    done
done

# 2C. Matrice Bassa e Larga (N = 2 * M)
for M_val in 1000 2000 4000 6000 8000; do
    N_val=$((2 * M_val))
    for k in 3 6 8 20 32; do
        run_case "cuda_ratio_wide_2M" "cuda" 1 1 1 "" $M_val $N_val $k 1 1
    done
done

# 3. ANALISI MPI + CUDA (Griglie 1x1, 2x1, 1x2, 2x2 sulla singola GPU, 16000x16000)

for cfg in "1 1" "2 1" "1 2" "2 2"; do
    set -- $cfg
    pr=$1; pc=$2
    np=$((pr * pc))
    run_case "cuda_mpi_grid" "cuda" 1 1 $np "" 16000 16000 32 $pr $pc
done

echo "=========================================================================="
echo " BENCHMARK CUDA COMPLETATI! Dati salvati in: $OUT_CSV"
echo "=========================================================================="
