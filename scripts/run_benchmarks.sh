#!/bin/bash
set -e

BIN_OPT="./bin/mmv_opt"
BIN_BASE="./bin/mmv_base"
OUT_CSV="results/performance_data.csv"
N_ITERS=20
MODE=1       # 1 = Pseudocasuale ripetibile
CHECK=0      # 0 = Disabilitato durante i benchmark per velocità

mkdir -p results

# Intestazione del file CSV
echo "test_group,version,M,N,k,P_rows,P_cols,omp_threads,n_iters,avg_time_s,gflops" > "$OUT_CSV"

# Funzione ausiliaria per eseguire un test ed estrarre la riga CSV_ROW
run_case() {
    local group=$1
    local ver=$2
    local bin=$3
    local omp_t=$4
    local np=$5
    local map_flags=$6
    local M=$7
    local N=$8
    local k=$9
    local pr=${10}
    local pc=${11}

    echo ">>> [$group | $ver] M=$M N=$N k=$k | MPI=${pr}x${pc} OMP=$omp_t"
    local row
    row=$(OMP_NUM_THREADS=$omp_t OMP_PROC_BIND=close OMP_PLACES=cores \
          mpirun -np $np $map_flags "$bin" $M $N $k $pr $pc $N_ITERS $MODE $CHECK \
          | grep "^CSV_ROW," | sed 's/^CSV_ROW,//')

    echo "${group},${ver},${row}" >> "$OUT_CSV"
}

#CONFRONTO BASELINE vs OTTIMIZZATO (su 20 core fisici, griglia 4x5)

for k in 3 6 8 20 32; do
    run_case "opt_vs_base" "base" "$BIN_BASE" 1 20 "" 16000 16000 $k 4 5
    run_case "opt_vs_base" "opt"  "$BIN_OPT"  1 20 "" 16000 16000 $k 4 5
done


# CRESCITA DIMENSIONI M, N e IMPATTO DI k (3 rapporti di forma, 20 core 4x5)


# Rapporto 1: Matrice Quadrata (M = N)
for size in 2000 4000 8000 12000 16000 20000; do
    for k in 3 6 8 20 32; do
        run_case "ratio_square" "opt" "$BIN_OPT" 1 20 "" $size $size $k 4 5
    done
done

# Rapporto 2: Matrice Alta e Stretta (M = 3 * N)
for N_val in 1000 2000 4000 6000 8000; do
    M_val=$((3 * N_val))
    for k in 3 6 8 20 32; do
        run_case "ratio_tall_3N" "opt" "$BIN_OPT" 1 20 "" $M_val $N_val $k 5 4
    done
done

#Rapporto 3: Matrice Bassa e Larga (N = 2 * M)
for M_val in 1000 2000 4000 6000 8000; do
    N_val=$((2 * M_val))
    for k in 3 6 8 20 32; do
        run_case "ratio_wide_2M" "opt" "$BIN_OPT" 1 20 "" $M_val $N_val $k 4 5
    done
done

# ==============================================================================
# 3. STRONG SCALING (da 1 a 20 core fisici su M=N=16000, k=20)
# ==============================================================================
run_case "strong_scaling" "opt" "$BIN_OPT" 1 1  "" 16000 16000 20 1 1
run_case "strong_scaling" "opt" "$BIN_OPT" 1 2  "" 16000 16000 20 2 1
run_case "strong_scaling" "opt" "$BIN_OPT" 1 4  "" 16000 16000 20 2 2
run_case "strong_scaling" "opt" "$BIN_OPT" 1 8  "" 16000 16000 20 4 2
run_case "strong_scaling" "opt" "$BIN_OPT" 1 10 "" 16000 16000 20 5 2
run_case "strong_scaling" "opt" "$BIN_OPT" 1 16 "" 16000 16000 20 4 4
run_case "strong_scaling" "opt" "$BIN_OPT" 1 20 "" 16000 16000 20 4 5

# ==============================================================================
# 4. BILANCIAMENTO IBRIDO MPI x OpenMP (fissi 20 core fisici, M=N=20000, k=32)
# ==============================================================================
run_case "hybrid_balance" "opt" "$BIN_OPT" 1  20 ""                           20000 20000 32 4 5
run_case "hybrid_balance" "opt" "$BIN_OPT" 2  10 "--map-by ppr:5:socket:PE=2" 20000 20000 32 2 5
run_case "hybrid_balance" "opt" "$BIN_OPT" 5  4  "--map-by ppr:2:socket:PE=5" 20000 20000 32 2 2
run_case "hybrid_balance" "opt" "$BIN_OPT" 10 2  "--map-by ppr:1:socket:PE=10" 20000 20000 32 2 1


# FORMA DELLA GRIGLIA 2D (20 core: 20x1 vs 4x5 vs 1x20 sui 3 rapporti, k=20)

for cfg in "20 1" "5 4" "4 5" "1 20"; do
    set -- $cfg
    pr=$1; pc=$2
    run_case "grid_shape_square" "opt" "$BIN_OPT" 1 20 "" 16000 16000 20 $pr $pc
    run_case "grid_shape_tall"   "opt" "$BIN_OPT" 1 20 "" 24000 8000  20 $pr $pc
    run_case "grid_shape_wide"   "opt" "$BIN_OPT" 1 20 "" 8000  16000 20 $pr $pc
done

echo "=========================================================================="
echo " TUTTI I BENCHMARK COMPLETATI! Dati salvati in: $OUT_CSV"
echo "=========================================================================="
