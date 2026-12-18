#!/usr/bin/env bash
# The whole pipeline on this machine: Postgres, the Pub/Sub and Cloud Storage emulators,
# 4 workers, the GraphQL API and the dashboard.
#
#   ./run-local.sh          start everything; the dashboard runs in the foreground
#                           (Ctrl-C stops the dashboard; the stack keeps running)
#   ./run-local.sh demo     submit a run with a crash and an error, to watch live
#   ./run-local.sh down     stop the stack and delete its data
#
# Dashboard: http://localhost:5173   GraphQL: http://localhost:4000/graphql
set -euo pipefail
cd "$(dirname "$0")"

WORKERS=${WORKERS:-4}
API=http://localhost:4000/graphql

say() { printf '\033[1m==> %s\033[0m\n' "$*"; }

need() {
  command -v "$1" >/dev/null || { echo "run-local: $1 is not installed" >&2; exit 1; }
}

wait_for_api() {
  for _ in $(seq 1 60); do
    curl -sf "$API" -H 'content-type: application/json' -d '{"query":"{ __typename }"}' >/dev/null && return
    sleep 1
  done
  echo "run-local: the API did not come up; see: docker compose logs api" >&2
  exit 1
}

case "${1:-up}" in
  up)
    need docker; need npm; need curl
    docker info >/dev/null 2>&1 || { echo "run-local: Docker is not running" >&2; exit 1; }

    say "Starting the stack ($WORKERS workers)"
    docker compose up -d --build --scale worker="$WORKERS"

    say "Creating tables, topic, subscription and bucket (if missing)"
    docker compose run --rm coordinator init

    if [ "$(docker compose exec -T postgres psql -U mcr -tAc 'select count(*) from backtests')" = 0 ]; then
      say "Backtesting VaR on the FX snapshot (once; about 10 s)"
      docker compose run --rm coordinator backtest
    fi

    say "Waiting for the API"
    wait_for_api

    if [ ! -d dashboard/node_modules ]; then
      say "Installing the dashboard's packages"
      (cd dashboard && npm install --no-fund --no-audit)
    fi

    say "Dashboard on http://localhost:5173 (Ctrl-C to stop it; './run-local.sh down' stops the rest)"
    echo "    try: ./run-local.sh demo"
    cd dashboard
    VITE_PIPELINE_LABEL="local · $WORKERS workers" exec npm run dev:api
    ;;

  demo)
    say "Submitting option-book, 6 shards: shard 1's worker crashes, shard 4 fails once"
    docker compose run --rm coordinator submit jobs/option-book.job --shards 6 \
      --chaos '{"1": "crash", "4": "error"}'
    ;;

  down)
    say "Stopping the stack and deleting its data"
    docker compose down -v
    ;;

  *)
    sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
    ;;
esac
