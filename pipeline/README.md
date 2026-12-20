# mc-risk pipeline

Runs `mcr_risk` jobs as shards on a queue of workers, merges them, and keeps
every run, shard attempt and report in Postgres. Locally it all runs in Docker
against the Pub/Sub and Cloud Storage emulators; on GCP the same code runs on
Pub/Sub, Cloud Run, Cloud Storage and Cloud SQL.

```
coordinator ──publish──▶ Pub/Sub "shards" ──▶ workers (mcr_risk shard)
     │                                          │  shard files ──▶ bucket
     │◀───────── status, events ── Postgres ◀───┘
     └── all done ──▶ download ──▶ mcr_risk merge ──▶ report ──▶ Postgres
```

## Run it locally

`./run-local.sh` starts all of it, with the dashboard on <http://localhost:5173>;
`./run-local.sh demo` submits a run with a crash and an error to watch, and
`./run-local.sh down` stops it and deletes its data. By hand, from `pipeline/`:

```sh
docker compose up -d --build --scale worker=4
docker compose run --rm coordinator init
docker compose run --rm coordinator submit jobs/ten-assets.job --shards 16 --verify
```

`--verify` also runs the job in one process, checks the merged report has
the same bits, and stores the answer (`reports.verified`), which the dashboard
shows on the run; runs without it show "not verified". The GraphQL API is at <http://localhost:4000/graphql> (GraphiQL
in a browser), Postgres on `localhost:5433` (user, password and database
`mcr`). `docker compose down -v` removes everything.

The stack is for one machine only: Postgres and the API are published on
127.0.0.1, so nothing else on the network can reach them, and the `mcr` login
is a throwaway for this local stack, not a credential to reuse anywhere.

## Failures

A shard file is a pure function of (job, shard, round), so running a shard
twice gives the same bytes, and a retry can never change the answer. Pub/Sub
delivers at least once; Postgres records each attempt and decides what a
delivery is:

| Situation | What happens | Events |
|---|---|---|
| Worker dies mid-shard | its heartbeat stops, the lease runs out (10 s), another worker gets it | `started`, `lost`, `started`, `done` |
| `mcr_risk` fails or times out | message nacked, redelivered at once | `started`, `failed`, `started`, `done` |
| Fails `MAX_ATTEMPTS` (3) times | shard dead, run failed, message dropped | ... `failed`, `dead` |
| Delivered after it is done | acknowledged, no work | `duplicate` |
| Plan missed a pivot (merge exit 3) | every shard runs again with `--widen` (round 1) | new round |

Try them with `--chaos`: `'{"3": "crash", "5": "error", "6": "always"}'`
kills the worker on shard 3's first attempt, fails shard 5's first attempt,
and fails shard 6 every time.

Every event is also sent on the Postgres channel `shard_events`
(`LISTEN shard_events`), for the dashboard's live view.

## GraphQL API

`api/` (TypeScript, GraphQL Yoga, `pg`): runs with their shards, progress,
events and merged reports, and two subscriptions over server-sent events,
`shardEvents` and `runUpdated`, fed by Postgres `LISTEN`. The schema is
`api/src/schema.graphql`; resolver types are generated from it.

```graphql
{ runs(limit: 5) { name status elapsedSeconds progress { done failed }
                   report { tails { confidence var { value hex } cvar { value } } } } }

subscription { shardEvents { runId shard attempt kind worker detail at } }
```

Report values come with their exact hex; `value` is null where the double is
nan (an importance-sampled run's standard error), which JSON cannot carry.
Counts are `Float` (exact to 2^53, past `Int`'s 2^31); the seed is a string.

Develop with `npm install && npm run dev` in `api/` (against the compose
Postgres); `npm test` runs its tests against the same database.

## Dashboard

`dashboard/` (React, TypeScript, urql) shows the runs and, live, each run's shards,
workers, events and exact report, and the VaR backtest. With the stack up, run `npm install && npm run dev:api`
in `dashboard/` and open <http://localhost:5173>, then submit runs as above. See
`dashboard/README.md`.

## VaR backtest

`coordinator backtest` asks whether the engine's VaR holds up on real prices.
On the Federal Reserve H.10 FX snapshot (`data/fx/`: seven currencies against
the dollar, December 2021 to November 2026), each day it holds USD 1M of each
currency, calibrates correlated GBM on the previous 250 days (drift zero),
forecasts the one-day 99% VaR with `mcr_risk` (200,000 paths), and compares
it with the next day's actual P&L. Historical simulation over the same window
runs alongside. The Kupiec test is over all days, the Basel traffic light over
the last 250. The result goes to Postgres, and the API serves it as
`backtest`. `./run-local.sh` runs it once on a fresh stack.

```sh
docker compose run --rm coordinator backtest   # about 10 s
```

On this snapshot (998 days, 2 December 2022 to 30 November 2026):

| Model | Breaches (expected 10.0) | Kupiec p | Last 250 days |
|---|---|---|---|
| GBM, Monte Carlo (`mcr_risk`) | 11 | 0.75 | 1, green |
| Historical simulation | 10 | 0.995 | 2, green |

Neither model is rejected at one day and 99%, although the returns are
fat-tailed (see the main README); one day at 99% is a mild test, and these
counts say nothing about deeper quantiles or longer horizons.
`--json` also writes the result as the dashboard's offline snapshot
(`dashboard/src/data/mock/backtest.json`, written by this command). Its
per-day numbers match a macOS run of the same code; summary p-values can
differ in the last digit, from the platform's `math` library.

## Layout

- `db/schema.sql`: runs, shards, shard events, reports and tails.
- `mcrpipe/worker.py`: the shard worker, in `pull` mode (local) or `push` mode
  (an HTTP endpoint for a Cloud Run push subscription).
- `mcrpipe/coordinator.py`: `init`, `submit`, `wait`; the nightly job will call it.
- `mcrpipe/report.py`: parses mcr_risk's report (values from the exact hex).
- `mcrpipe/backtest.py`, `db/backtest.sql`: the VaR backtest and its tables.
- `api/`: the GraphQL server.
- `dashboard/`: the web dashboard over it.
- `Dockerfile`: one image, `mcr_risk` built from this repository plus the
  package, for workers and coordinator alike (shard files and the merge must
  come from the same build).

Tests: `PYTHONPATH=. python3 -m unittest discover tests` (with the packages in
`requirements.txt`; the backtest's engine tests use `../build/mcr_risk` or
`$MCR_RISK`, and skip without one).

## Not yet

The nightly Dagster job (new end-of-day data, then calibration, the run and
the backtest) and Terraform for GCP.
