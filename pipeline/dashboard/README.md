# mc-risk dashboard

React + TypeScript + Vite + Tailwind + shadcn/ui, with TanStack Router (file routes in
`src/routes/`) and Recharts. It shows the pipeline's runs, a live view of one run's shards,
workers and events, the merged report, and a backtest page.

```sh
npm install
npm run dev     # http://localhost:5173
npm test
npm run build
```

## Data

Components get data only from the hooks in `src/data/index.ts` (`useRuns`, `useRun`,
`useShardEvents`, `useRunUpdates`, `submitRun`), with types that mirror
`../api/src/schema.graphql`. For now they are served by `src/data/mock/`, which simulates
the pipeline: 4 workers, a 10 s lease, retries, and dead shards after 3 failures. The
`--chaos` modes are `crash`, `error` and `always`.

Swapping the mock for urql against the GraphQL API should only change `src/data/`.

Seeded reports carry real `mcr_risk` output where we have it; values marked `placeholder`
in `src/data/mock/reports.ts` are not real yet.
