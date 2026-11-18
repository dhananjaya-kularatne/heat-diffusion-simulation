# SE3082 Assignment 03 - top-level build
# Targets degrade gracefully: `make all` builds whatever this machine supports.

CC      ?= cc
MPICC   ?= mpicc
MPIEXEC ?= mpirun
# Only Open MPI accepts this launcher flag; an explicit override is allowed.
MPIEXEC_FLAGS ?= $(shell $(MPIEXEC) --version 2>&1 | grep -qiE 'Open MPI|OpenRTE|PRRTE' && printf '%s' '--oversubscribe')
NVCC      ?= nvcc
NVCCFLAGS ?= -O2
# Graders override this to match the marking GPU. 'native' = this machine.
CUDA_ARCH ?= native
CFLAGS  ?= -O2 -Wall
OMPFLAG ?= -fopenmp
N       ?= 1000000
BUILD   := build

.PHONY: all serial openmp mpi cuda cuda-tiled check clean dirs

all: dirs
	@$(MAKE) serial
	@command -v $(CC)    >/dev/null && $(MAKE) openmp || echo "skip openmp"
	@command -v $(MPICC) >/dev/null && $(MAKE) mpi    || echo "skip mpi (no mpicc)"
	@command -v $(NVCC)  >/dev/null && $(MAKE) cuda   || echo "skip cuda (no nvcc)"

dirs:
	@mkdir -p $(BUILD) results

serial: dirs
	$(CC) $(CFLAGS) src/serial/main.c -o $(BUILD)/serial -lm

openmp: dirs
	$(CC) $(CFLAGS) $(OMPFLAG) src/openmp/main.c -o $(BUILD)/openmp -lm

mpi: dirs
	$(MPICC) $(CFLAGS) src/mpi/main.c -o $(BUILD)/mpi -lm

cuda: dirs
	$(NVCC) $(NVCCFLAGS) --fmad=false -arch=$(CUDA_ARCH) src/cuda/main.cu -o $(BUILD)/cuda

# Experimental variant; the default CUDA target remains the global baseline.
cuda-tiled: dirs
	$(NVCC) $(NVCCFLAGS) --fmad=false -arch=$(CUDA_ARCH) -DHEAT_CUDA_TILED=1 src/cuda/main.cu -o $(BUILD)/cuda_tiled

# Every implementation must reproduce the serial checksum.
check: dirs
	@echo "== correctness check (n=$(N)) =="
	@./$(BUILD)/serial $(N) 2>/dev/null | awk '{print $$3}' > $(BUILD)/.ref
	@echo "serial reference: $$(cat $(BUILD)/.ref)"
	@fail=0; \
	for impl in openmp cuda; do \
	if [ -x $(BUILD)/$$impl ]; then \
	got=$$(./$(BUILD)/$$impl $(N) 2>/dev/null | awk '{print $$3}'); \
	if [ "$$got" = "$$(cat $(BUILD)/.ref)" ]; then echo "  PASS $$impl"; \
	    else echo "  FAIL $$impl (got $$got)"; fail=1; fi; \
	  else echo "  SKIP $$impl (not built)"; fi; \
	done; \
	if [ -x $(BUILD)/mpi ]; then \
	echo "  MPI launcher: $(MPIEXEC) $(MPIEXEC_FLAGS)"; \
	if mpi_output=$$($(MPIEXEC) $(MPIEXEC_FLAGS) -np 4 ./$(BUILD)/mpi $(N)); then \
	if [ "$$mpi_output" = "mpi checksum $$(cat $(BUILD)/.ref)" ]; then echo "  PASS mpi"; \
	  else echo "  FAIL mpi (expected one matching checksum line)"; \
	    printf "%s\n" "$$mpi_output"; fail=1; fi; \
	else echo "  FAIL mpi (launcher or program failed)"; \
	  echo "  Check that MPICC and MPIEXEC select the same MPI implementation."; fail=1; fi; \
	else echo "  SKIP mpi (not built)"; fi; \
	exit $$fail

clean:
	rm -rf $(BUILD)
