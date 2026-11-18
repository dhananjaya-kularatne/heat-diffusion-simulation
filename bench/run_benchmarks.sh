#!/usr/bin/env bash
# SE3082 Assignment 03 - benchmark sweep
# Produces results/timings.csv. Interpreting it is your job, not this script's.
set -u
N="${N:-4000000}"
REPS="${REPS:-3}"
B=build
MPIEXEC="${MPIEXEC:-mpirun}"

mkdir -p results
echo "impl,config,n,seconds" > results/timings.csv

run() { for r in $(seq 1 "$REPS"); do "$@" "$N" >/dev/null 2>>results/bench.log; done; }

echo "problem size n=$N, $REPS repetitions per configuration"

if [ -x $B/serial ]; then
  echo "-- serial"
  run ./$B/serial
fi

if [ -x $B/openmp ]; then
  echo "-- openmp (threads 1 2 4 8 16)"
  for t in 1 2 4 8 16; do
    export OMP_NUM_THREADS=$t
    for r in $(seq 1 "$REPS"); do ./$B/openmp "$N" >/dev/null 2>>results/bench.log; done
  done
  unset OMP_NUM_THREADS
fi

if [ -x $B/mpi ]; then
  mpi_flags=()
  if [ "${MPIEXEC_FLAGS+x}" = x ]; then
    read -r -a mpi_flags <<< "$MPIEXEC_FLAGS"
  elif "$MPIEXEC" --version 2>&1 | grep -qiE 'Open MPI|OpenRTE|PRRTE'; then
    mpi_flags=(--oversubscribe)
  fi
  echo "-- mpi (processes 1 2 4 8 16)"
  for p in 1 2 4 8 16; do
    for r in $(seq 1 "$REPS"); do
      if ! "$MPIEXEC" "${mpi_flags[@]}" -np "$p" ./$B/mpi "$N" >/dev/null 2>>results/bench.log; then
        echo "MPI run failed (processes=$p); see results/bench.log" >&2
        exit 1
      fi
    done
  done
fi

if [ -x $B/cuda ]; then
  echo "-- cuda (block sizes 32 64 128 256 512 1024)"
  for b in 32 64 128 256 512 1024; do
    for r in $(seq 1 "$REPS"); do ./$B/cuda "$N" "$b" >/dev/null 2>>results/bench.log; done
  done
fi

echo "done -> results/timings.csv  ($(($(wc -l < results/timings.csv) - 1)) rows)"
echo "next: python3 bench/plot_results.py"
