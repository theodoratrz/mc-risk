#!/bin/bash
# Strong-scaling run on one cluster node: std::thread pool against OpenMP,
# 1 to SLURM_CPUS_PER_TASK threads. UNTESTED ON A CLUSTER: written for a
# generic Slurm site and checked only for shell syntax; adjust the module
# lines, partition and account for your site.
#
#   sbatch bench/slurm/scaling.sbatch            # from the repository root
#
# Output: bench/results/<cluster>-<node>-scaling.csv, which make_plots.py can
# draw with --machine <cluster>-<node>.
#SBATCH --job-name=mcr-scaling
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --output=mcr-scaling-%j.out
##SBATCH --partition=<partition>
##SBATCH --account=<account>

set -euo pipefail

# Site modules (examples; names differ between clusters):
# module load gcc/12 cmake/3.27

cd "${SLURM_SUBMIT_DIR:-$PWD}"
build=build-slurm-omp
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release -DMCR_OPENMP=ON -DMCR_BUILD_TESTS=ON
cmake --build "$build" -j "${SLURM_CPUS_PER_TASK}"

# The tests include the OpenMP-against-pool bit-identity checks: run them on
# the node before timing anything.
ctest --test-dir "$build" --output-on-failure -j "${SLURM_CPUS_PER_TASK}"

# One thread per core, packed, for both backends: OpenMP reads these, and the
# std::thread pool is left to the OS (it has no affinity control).
export OMP_PROC_BIND=close OMP_PLACES=cores
machine="${SLURM_CLUSTER_NAME:-cluster}-$(hostname -s)"
srun --cpu-bind=none bench/run_scaling.sh "$build" "$machine" "${SLURM_CPUS_PER_TASK}" 10
