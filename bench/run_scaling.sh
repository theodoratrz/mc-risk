#!/bin/sh
# Strong-scaling benchmark: std::thread pool against OpenMP, 1 to N threads.
#
#   bench/run_scaling.sh [build-dir] [machine-name] [max-threads] [repetitions]
#
# The build must have MCR_OPENMP=ON for the OpenMP rows, e.g.
#   cmake -S . -B build-omp -DMCR_OPENMP=ON && bench/run_scaling.sh build-omp
# Writes bench/results/<machine>-scaling.csv: '#' lines describing the machine,
# compiler and commit, then one row per timed run. make_plots.py draws it.
set -eu

build=${1:-build-omp}
machine=${2:-apple-m4}
root=$(cd "$(dirname "$0")/.." && pwd)
out="$root/bench/results/$machine-scaling.csv"

cmake --build "$build" --target mcr_scaling -j
threads=${3:-}
reps=${4:-5}

compiler=$(sed -n 's/^CMAKE_CXX_COMPILER:[A-Z]*=//p' "$build/CMakeCache.txt")
openmp=$(sed -n 's/^MCR_OPENMP:BOOL=//p' "$build/CMakeCache.txt")
if [ "$(uname)" = Darwin ]; then
  cpu=$(sysctl -n machdep.cpu.brand_string)
  cores="$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || echo ?) performance + $(sysctl -n hw.perflevel1.physicalcpu 2>/dev/null || echo ?) efficiency cores"
  os="macOS $(sw_vers -productVersion)"
else
  cpu=$(sed -n 's/^model name[[:space:]]*: //p' /proc/cpuinfo | head -n 1)
  cores="$(nproc) CPUs available"
  os=$(uname -sr)
fi
[ -n "$threads" ] || threads=$(getconf _NPROCESSORS_ONLN)

{
  echo "# machine: $cpu, $cores, $os"
  echo "# compiler: $("$compiler" --version | head -n 1)"
  echo "# build: $build, Release, MCR_OPENMP=$openmp, OpenMP runtime from the compiler (libomp on macOS)"
  echo "# commit: $(git -C "$root" rev-parse --short HEAD)$(git -C "$root" diff --quiet HEAD -- include bench || echo ' (modified)')"
  echo "# date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "# load average before the run: $(uptime | sed "s/.*load averages*: //")"
  echo "# env: OMP_PROC_BIND=${OMP_PROC_BIND:-unset} OMP_PLACES=${OMP_PLACES:-unset}"
  "$build/mcr_scaling" "$threads" "$reps"
} > "$out"
echo "wrote $out"
