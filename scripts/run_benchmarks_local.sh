#!/bin/bash


set -e

BIN_OPT="./bin/mmv_opt"
BIN_BASE="./bin/mmv_base"
OUT_CSV="results/performance_data_local.csv"
N_ITERS=15
MODE=1       # 1 = Pseudocasuale ripetibile
CHECK=0      # 0 = Disabilitato durante i benchmark per velocità

mkdir -p results

echo "test_group,version,M,N,k,P_rows,P_cols,omp_threads,n_iters,avg_time_s,gflops" > "$OUT_CSV"

run_case() {
    local group=$1
    local ver=$2
    local bin=$3
    local omp_t=$4
    local np=$5
    local M=$6
    local N=$7
    local k=$8
    local pr=$9
    local pc=${10}

    echo ">>> [$group | $ver] M=$M N=$N k=$k | MPI=${pr}x${pc} OMP=$omp_t"
    local row
    row=$(OMP_NUM_THREADS=$omp_t mpirun -np $np "$bin" $M $N $k $pr $pc $N_ITERS $MODE $CHECK \
          | grep "^CSV_ROW," | sed 's/^CSV_ROW,//')

    echo "${group},${ver},${row}" >> "$OUT_CSV"
}


#  CONFRONTO BASELINE vs OTTIMIZZATO (8 processi, griglia 2x4)

for k in 3 6 8 20 32; do
    run_case "opt_vs_base" "base" "$BIN_BASE" 1 8 2000 2000 $k 2 4
    run_case "opt_vs_base" "opt"  "$BIN_OPT"  1 8 2000 2000 $k 2 4
done


# CRESCITA DIMENSIONI M, N e IMPATTO DI k (3 rapporti di forma, 8 processi)


# 2A. Matrice Quadrata (M = N)
for size in 500 1000 2000 4000; do
    for k in 3 6 8 20 32; do
        run_case "ratio_square" "opt" "$BIN_OPT" 1 8 $size $size $k 2 4
    done
done

#  Matrice Alta e Stretta (M = 3 * N)
for N_val in 500 1000 2000; do
    M_val=$((3 * N_val))
    for k in 3 6 8 20 32; do
        run_case "ratio_tall_3N" "opt" "$BIN_OPT" 1 8 $M_val $N_val $k 4 2
    done
done

#  Matrice Bassa e Larga (N = 2 * M)
for M_val in 500 1000 2000; do
    N_val=$((2 * M_val))
    for k in 3 6 8 20 32; do
        run_case "ratio_wide_2M" "opt" "$BIN_OPT" 1 8 $M_val $N_val $k 2 4
    done
done


#STRONG SCALING (da 1 a 8 processi su M=N=3000, k=20)

run_case "strong_scaling" "opt" "$BIN_OPT" 1 1 3000 3000 20 1 1
run_case "strong_scaling" "opt" "$BIN_OPT" 1 2 3000 3000 20 2 1
run_case "strong_scaling" "opt" "$BIN_OPT" 1 4 3000 3000 20 2 2
run_case "strong_scaling" "opt" "$BIN_OPT" 1 8 3000 3000 20 2 4

# 4. BILANCIAMENTO IBRIDO MPI x OpenMP (fissi 8 flussi, M=N=3000, k=32)

run_case "hybrid_balance" "opt" "$BIN_OPT" 1 8 3000 3000 32 2 4
run_case "hybrid_balance" "opt" "$BIN_OPT" 2 4 3000 3000 32 2 2
run_case "hybrid_balance" "opt" "$BIN_OPT" 4 2 3000 3000 32 2 1
run_case "hybrid_balance" "opt" "$BIN_OPT" 8 1 3000 3000 32 1 1

# 5. FORMA DELLA GRIGLIA 2D (8 processi: 8x1 vs 4x2 vs 2x4 vs 1x8, k=20)

for cfg in "8 1" "4 2" "2 4" "1 8"; do
    set -- $cfg
    pr=$1; pc=$2
    run_case "grid_shape_square" "opt" "$BIN_OPT" 1 8 2000 2000 20 $pr $pc
    run_case "grid_shape_tall"   "opt" "$BIN_OPT" 1 8 3000 1000 20 $pr $pc
    run_case "grid_shape_wide"   "opt" "$BIN_OPT" 1 8 1000 2000 20 $pr $pc
done

echo "=========================================================================="
echo " BENCHMARK LOCALI COMPLETATI! Dati salvati in: $OUT_CSV"
echo "=========================================================================="
