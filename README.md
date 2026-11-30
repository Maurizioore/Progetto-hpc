Prodotto Parallelo Matrice Densa – Multivettore (Y<-A X)

[![Language](https://img.shields.io/badge/Language-C99%20%2F%20CUDA-blue.svg)]()
[![Parallelism](https://img.shields.io/badge/Parallelism-MPI%20%2B%20OpenMP%20%2B%20CUDA-green.svg)]()
[![University](https://img.shields.io/badge/Tor%20Vergata-Sistemi%20di%20Calcolo%20Parallelo-006633.svg)]()

Implementazione modulare ad alte prestazioni in linguaggio C e CUDA del prodotto tra una matrice densa A e un multivettore denso X 

Il progetto supporta **due backend ibridi selezionabili a runtime** all'interno dello stesso eseguibile:
- **MPI + OpenMP + SIMD** (CPU multi-core con Cache Blocking L1 e Loop Unrolling 4x)
- **MPI + CUDA** (GPU NVIDIA con VRAM persistente e kernel coalescente adattivo)

Sviluppato per il corso di *Sistemi di Calcolo Parallelo e Applicazioni* (Laurea Magistrale in Ingegneria Informatica, Università degli Studi di Roma "Tor Vergata").

---

## Risultati Principali (Server `calcpar`)

Hardware di riferimento: **2× Intel Xeon Silver 4210** (20 core fisici, 2 nodi NUMA, AVX-512) + **NVIDIA Quadro RTX 5000** (48 SM, 16 GB GDDR6, picco teorico circa 348.5 GFLOPS).

| Metrica | Configurazione | Risultato |
| :--- | :--- | :--- |
| **Picco CPU (20 core)** | `2 MPI × 10 OMP` (binding NUMA, 20000^2, k=32) | **173.52 GFLOPS** |
| **Guadagno Ottimizzazioni CPU** | `mmv_opt` vs `mmv_base` (16000^2, griglia `4×5`) | **1.59× – 1.73×** su tutti i k |
| **Strong Scaling CPU** | Da P=1 a P=20 core (16000^2, k=20) | **14.56×** (efficienza **72.8%**) |
| **Picco GPU (RTX 5000)** | `1 MPI + CUDA` (16000^2, k=32) | **334.9 GFLOPS** (**96.1%** picco FP64) |
| **Speed-up GPU vs 20 core CPU** | 16000^2, k=3 (Memory-Bound) / k=32 | **2.71×** (k=3) / **1.96×** (k=32) |
| **Collaudo Numerico (Norma infinito)** | Confronto con kernel seriale (`check=1`) 

---

## Architettura del Progetto

Il codice è organizzato in **sei moduli indipendenti** con netta separazione tra interfacce (`include/`) e implementazioni (`src/`):

```text
.
├── include/
│   ├── grid_2d.h           # Topologia cartesiana 2D (Grid2D_t) e partizionamento con resto
│   ├── matrix_utils.h      # Buffer contigui 1D e generazione distribuita
│   ├── mmv_kernel.h        # Kernel CPU (OpenMP+SIMD ottimizzato/base) e kernel seriale
│   ├── mmv_kernel_cuda.h   # Interfaccia C/C++ e CudaContext_t persistente
│   └── benchmark.h         # Cronometraggio MPI_Wtime, export CSV e collaudo MPI_Gatherv
├── src/
│   ├── main.c              # Orchestratore, validazione CLI, debug visivo (M,N <= 10)
│   ├── grid_2d.c
│   ├── matrix_utils.c
│   ├── mmv_kernel.c        # Ordine I-J-P, Blocking JB=128, Loop Unrolling 4x su i
│   ├── mmv_kernel_cuda.cu  # Kernel CUDA coalescente + unrolling 4x + blocco adattivo
│   └── benchmark.c
├── scripts/
│   ├── run_benchmarks.sh       # Suite di benchmark CPU sul server
│   ├── run_benchmarks_cuda.sh  # Suite di benchmark CUDA e confronto CPU vs GPU
│   ├── plot_results.py         # Generazione grafici CPU (fig1–fig5)
│   └── plot_results_cuda.py    # Generazione grafici GPU (fig6–fig8)
└── Makefile
```

### Scelte Progettuali Chiave
- **Topologia 2D & Gestione del Resto:** decomposizione cartesiana P_rows * P_cols con sottocomunicatori ortogonali `col_comm` (`MPI_Bcast` di X) e `row_comm` (`MPI_Reduce` di Y). Sbilanciamento massimo di 1 riga/colonna per dimensioni arbitrarie.
- **Generazione Distribuita (`rand_r`):** ogni processo genera in parallelo il proprio blocco `A_loc` ancorando il seme all'indice di riga globale (`base_seed + i_glob`), eliminando lo *scatter* centralizzato dal Root e garantendo riproducibilità bit-a-bit rispetto al seriale.
- **Memoria Contigua 1D (`double *`):** layout *row-major* compatibile nativamente con MPI e `cudaMemcpy`, con cast esplicito a `size_t` contro gli *integer overflow*. `Y_loc` è allocato **solo** sui processi della prima colonna (`my_col == 0`).
- **Ottimizzazioni CPU:** permutazione dei cicli `I-J-P` con puntatori `restrict` (vettorizzazione AVX-512 Stride-1), Cache Blocking su j (`JB = 128`, working set di 32 KB in L1) e Loop Unrolling 4x su i.
- **Ottimizzazioni GPU:** buffer VRAM persistenti (`CudaContext_t`) con copia di `A_loc` fuori dal timer, kernel coalescente (`col -> threadIdx.x`, `row -> threadIdx.y`), Read-Only Cache (`const double * __restrict__`) e blocco 2D adattivo su k.

---

## Compilazione

### Requisiti
- Compilatore C con supporto OpenMP e libreria MPI 
- *(Opzionale per GPU)* NVIDIA CUDA Toolkit (`nvcc`)
- *(Opzionale per grafici)* Python 3 con `matplotlib` e `numpy`

### Target del `Makefile`
```bash
# Compila le due versioni CPU: bin/mmv_opt (ottimizzata) e bin/mmv_base (senza unrolling/blocking)
make

# Compila l'eseguibile ibrido con supporto CPU + CUDA: bin/mmv_cuda
make cuda

# Pulizia completa di obj/ e bin/
make clean
```

---

## Utilizzo

### Sintassi da Riga di Comando
```bash
mpirun -np <P> ./bin/mmv_cuda <M> <N> <k> <P_rows> <P_cols> [n_iters] [mode] [check] [use_cuda]
```

| Parametro | Obbligatorio | Default | Descrizione |
| :--- | :---: | :---: | :--- |
| `M`, `N` | Sì | — | Dimensioni globali della matrice A  |
| `k` | Sì | — | Numero di colonne dei multivettori X e Y |
| `P_rows`, `P_cols` | Sì | — | Griglia 2D di processi MPI |
| `n_iters` | No | `20` | Numero di iterazioni cronometrate (dopo 1 giro di *warm-up*) |
| `mode` | No | `1` | Generazione dati: `0` = formula analitica, `1` = pseudocasuale `rand_r` |
| `check` | No | `1` | Collaudo funzionale seriale finale: `1` = attivo, `0` = disattivo |
| `use_cuda` | No | `0` | Backend di calcolo: `0` = OpenMP + MPI (CPU), `1` = CUDA + MPI (GPU) |

### Esempi di Esecuzione

**1. Collaudo funzionale rapido su GPU (`use_cuda=1`, `check=1`):**
```bash
mpirun -np 1 ./bin/mmv_cuda 2000 2000 32 1 1 20 1 1 1
```

**2. Configurazione CPU ottimale su 20 core / 2 socket NUMA (`2 MPI × 10 OMP`):**
```bash
OMP_NUM_THREADS=10 OMP_PROC_BIND=close OMP_PLACES=cores \
mpirun -np 2 --map-by ppr:1:socket:PE=10 ./bin/mmv_opt 20000 20000 32 2 1 20 1 0
```

**3. Debug visivo per matrici piccole ($M, N \le 10$):**
```bash
OMP_NUM_THREADS=1 mpirun -np 6 ./bin/mmv_opt 3 4 3 2 3 1 0 1
```

---

## Benchmark Automatici e Generazione Grafici

```bash
# 1. Lancio della suite completa CPU -> results/performance_data.csv
chmod +x scripts/run_benchmarks.sh
./scripts/run_benchmarks.sh

# 2. Lancio della suite CUDA + CPU vs GPU -> results/performance_data_cuda.csv
chmod +x scripts/run_benchmarks_cuda.sh
./scripts/run_benchmarks_cuda.sh

# 3. Generazione grafici ad alta risoluzione (PNG 300 DPI + PDF vettoriali)
python3 scripts/plot_results.py results/performance_data.csv
python3 scripts/plot_results_cuda.py results/performance_data_cuda.csv
```

---

## Autore
**Maurizio Renzi** — Corso di Laurea Magistrale in Ingegneria Informatica, Università degli Studi di Roma "Tor Vergata" (A.A. 2025/2026).
