CC      = mpicc
CFLAGS  = -O3 -march=native -Wall -fopenmp -Iinclude
LDFLAGS = -lm

# Cartelle del progetto
SRC_DIR = src
INC_DIR = include
OBJ_DIR = obj
BIN_DIR = bin

# Eseguibili CPU
TARGET_OPT  = $(BIN_DIR)/mmv_opt
TARGET_BASE = $(BIN_DIR)/mmv_base

# Moduli comuni CPU
COMMON_OBJS = $(OBJ_DIR)/main.o \
              $(OBJ_DIR)/grid_2d.o \
              $(OBJ_DIR)/matrix_utils.o \
              $(OBJ_DIR)/benchmark.o

KERNEL_OPT_OBJ  = $(OBJ_DIR)/mmv_kernel_opt.o
KERNEL_BASE_OBJ = $(OBJ_DIR)/mmv_kernel_base.o

HEADERS = $(INC_DIR)/grid_2d.h \
          $(INC_DIR)/matrix_utils.h \
          $(INC_DIR)/mmv_kernel.h \
          $(INC_DIR)/benchmark.h

# ==============================================================================
# Configurazione CUDA (rileva automaticamente percorsi MPI e lib64 di CUDA)
# ==============================================================================
NVCC        = nvcc
MPI_INC     = $(shell mpicc --showme:incdirs 2>/dev/null | awk '{print $$1}')
CUDA_HOME   = $(shell dirname $$(dirname $$(which nvcc 2>/dev/null)) 2>/dev/null)
CUDA_LIB    = $(CUDA_HOME)/lib64
NVCCFLAGS   = -O3 -arch=sm_75 -Iinclude -I$(MPI_INC) -Xcompiler -fPIC
CUDA_LIBS   = -L$(CUDA_LIB) -Wl,-rpath,$(CUDA_LIB) -lcudart
TARGET_CUDA = $(BIN_DIR)/mmv_cuda

.PHONY: all cuda clean dirs

# Regola di default: compila le due versioni CPU
all: dirs $(TARGET_OPT) $(TARGET_BASE)

dirs:
	@mkdir -p $(OBJ_DIR) $(BIN_DIR) results

# --- Eseguibili CPU ---
$(TARGET_OPT): $(COMMON_OBJS) $(KERNEL_OPT_OBJ)
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)
	@echo "[OK] Compilato eseguibile OTTIMIZZATO: $(TARGET_OPT)"

$(TARGET_BASE): $(COMMON_OBJS) $(KERNEL_BASE_OBJ)
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)
	@echo "[OK] Compilato eseguibile BASELINE:    $(TARGET_BASE)"

$(OBJ_DIR)/%.o: $(SRC_DIR)/%.c $(HEADERS)
	$(CC) $(CFLAGS) -c $< -o $@

$(KERNEL_OPT_OBJ): $(SRC_DIR)/mmv_kernel.c $(HEADERS)
	$(CC) $(CFLAGS) -c $< -o $@

$(KERNEL_BASE_OBJ): $(SRC_DIR)/mmv_kernel.c $(HEADERS)
	$(CC) $(CFLAGS) -DNO_LOOP_UNROLLING -c $< -o $@

# --- Eseguibile Ibrido CPU + CUDA ---
cuda: dirs $(TARGET_CUDA)

$(OBJ_DIR)/mmv_kernel_cuda.o: $(SRC_DIR)/mmv_kernel_cuda.cu $(INC_DIR)/mmv_kernel_cuda.h $(HEADERS)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(TARGET_CUDA): $(SRC_DIR)/main.c $(SRC_DIR)/grid_2d.c $(SRC_DIR)/matrix_utils.c $(SRC_DIR)/mmv_kernel.c $(SRC_DIR)/benchmark.c $(OBJ_DIR)/mmv_kernel_cuda.o
	$(CC) $(CFLAGS) -DUSE_CUDA $^ -o $@ $(LDFLAGS) $(CUDA_LIBS)
	@echo "[OK] Compilato eseguibile IBRIDO (OpenMP + CUDA): $(TARGET_CUDA)"

# Pulizia
clean:
	rm -rf $(OBJ_DIR) $(BIN_DIR)
	@echo "[OK] Pulizia completata."
