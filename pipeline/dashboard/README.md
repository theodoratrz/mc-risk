# mc-risk dashboard

React + TypeScript + Vite + Tailwind + shadcn/ui, with TanStack Router (file routes in
`src/routes/`), urql and Recharts. It shows the pipeline's runs, a live view of one run's
shards, workers and events, the merged report, and a backtest page.

```sh
npm install
npm run dev:api   # http://localhost:5173, live from the API at localhost:4000
npm run dev       # the same UI on a pipeline simulated in the browser
npm test
npm run build     # VITE_API_URL=... npm run build for a build that reads an API
```

`dev:api` needs the local stack (see `../README.md`); the compose file already allows
`http://localhost:5173` through CORS. Submit runs from `pipeline/` as usual. They appear
at the top as soon as they are queued, and their shards, workers and events update live.
On the API, the New run dialog writes the matching `coordinator submit` command for you
to run, because the API is read-only.

## Data

Components get data only from the hooks in `src/data/index.ts`. Two backends implement
them (`src/data/backend.ts`), chosen by `VITE_API_URL`:

- `src/data/api/`: urql against the GraphQL API. Queries load runs. Two subscriptions
  over server-sent events (`shardEvents`, `runUpdated`) are opened once and shared, since
  each holds one of the browser's ~6 connections to the API. Events trigger a throttled
  refetch of the affected queries, so the view always matches Postgres. A dropped stream
  is reopened and the queries refetch whatever was missed. The operations are typed by
  GraphQL Codegen from `../api/src/schema.graphql` (`npm run codegen`, run before dev,
  build and test), so schema drift fails the typecheck.
- `src/data/mock/`: a simulated pipeline with the same rules as `mcrpipe`: 4 workers, a
  10 s lease, retries, and a dead shard after 3 failures. Its reports are real
  `mcr_risk merge` output, and its backtest (`backtest.json`) is real
  `coordinator backtest --json` output on the FX snapshot.
