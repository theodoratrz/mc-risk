#!/bin/sh
# Regenerate the raw study output behind the README figures, then the figures.
#
#   bench/run_studies.sh [build-dir] [machine-name]
#
# Writes bench/results/<machine>-study-*.csv (one row per independent run) and
# redraws docs/img with docs/plots/make_plots.py. The studies use fixed seeds,
# so the CSVs are the same bits on any machine with the same FMA setting; only
# the run time changes. About 20 seconds on an Apple M4 (10 cores).
set -eu

build=${1:-build}
machine=${2:-apple-m4}
root=$(cd "$(dirname "$0")/.." && pwd)
out="$root/bench/results"
python=${PYTHON:-python3}

cmake --build "$build" --target mcr_studies -j
for s in importance mixture antithetic convergence delta-normal covariance; do
  echo "study $s"
  "$build/mcr_studies" "$s" > "$out/$machine-study-$s.csv"
done
"$python" "$root/docs/plots/make_plots.py" --machine "$machine"
