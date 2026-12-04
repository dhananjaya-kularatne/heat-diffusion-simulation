# Top-level build for the heat-diffusion solvers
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
REQUIRE_ALL ?= 0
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
	@build_dir="$(abspath $(BUILD))"; \
	check_dir=$$(mktemp -d) || exit 1; \
	trap 'rm -rf "$$check_dir"' 0; \
	mkdir -p "$$check_dir/results" || exit 1; \
	case "$(REQUIRE_ALL)" in 0|1) ;; *) echo "REQUIRE_ALL must be 0 or 1"; exit 1;; esac; \
	run_impl() { (cd "$$check_dir" && "$$build_dir/$$1" "$(N)"); }; \
	if [ ! -x "$$build_dir/serial" ]; then echo "  FAIL serial (not built)"; exit 1; fi; \
	if ! run_impl serial > "$$check_dir/serial.stdout"; then \
	  echo "  FAIL serial (program failed)"; exit 1; fi; \
	serial_output=$$(cat "$$check_dir/serial.stdout"); \
	reference=$$(awk '{print $$3}' "$$check_dir/serial.stdout"); \
	if [ "$$(wc -l < "$$check_dir/serial.stdout")" -ne 1 ] || \
	   [ "$$serial_output" != "serial checksum $$reference" ] || \
	   ! printf '%s\n' "$$reference" | LC_ALL=C grep -Eq '^-?[0-9]+\.[0-9]{6}$$'; then \
	  echo "  FAIL serial (expected one numeric checksum line)"; \
	  printf '%s\n' "$$serial_output"; exit 1; fi; \
	printf '%s\n' "$$reference" > "$$build_dir/.ref" || exit 1; \
	echo "serial reference: $$reference"; \
	fail=0; \
	for impl in openmp cuda; do \
	  if [ -x "$$build_dir/$$impl" ]; then \
	    if run_impl "$$impl" > "$$check_dir/$$impl.stdout"; then \
	      got=$$(cat "$$check_dir/$$impl.stdout"); \
	      if [ "$$(wc -l < "$$check_dir/$$impl.stdout")" -eq 1 ] && \
	         [ "$$got" = "$$impl checksum $$reference" ]; then echo "  PASS $$impl"; \
	      else echo "  FAIL $$impl (expected one matching checksum line)"; \
	        printf '%s\n' "$$got"; fail=1; fi; \
	    else echo "  FAIL $$impl (program failed)"; fail=1; fi; \
	  elif [ "$(REQUIRE_ALL)" = 1 ]; then echo "  FAIL $$impl (not built)"; fail=1; \
	  else echo "  SKIP $$impl (not built)"; fi; \
	done; \
	if [ -x "$$build_dir/mpi" ]; then \
	  echo "  MPI launcher: $(MPIEXEC) $(MPIEXEC_FLAGS)"; \
	  if (cd "$$check_dir" && $(MPIEXEC) $(MPIEXEC_FLAGS) -np 4 "$$build_dir/mpi" "$(N)") > "$$check_dir/mpi.stdout"; then \
	    mpi_output=$$(cat "$$check_dir/mpi.stdout"); \
	    if [ "$$(wc -l < "$$check_dir/mpi.stdout")" -eq 1 ] && \
	       [ "$$mpi_output" = "mpi checksum $$reference" ]; then echo "  PASS mpi"; \
	    else echo "  FAIL mpi (expected one matching checksum line)"; \
	      printf '%s\n' "$$mpi_output"; fail=1; fi; \
	  else echo "  FAIL mpi (launcher or program failed)"; \
	    echo "  Check MPI compiler/runtime compatibility and available process slots."; fail=1; fi; \
	elif [ "$(REQUIRE_ALL)" = 1 ]; then echo "  FAIL mpi (not built)"; fail=1; \
	else echo "  SKIP mpi (not built)"; fi; \
	exit $$fail

clean:
	rm -rf $(BUILD)
