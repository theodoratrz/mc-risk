// Postgres access: the rows the pipeline writes (pipeline/db/schema.sql), and
// batched loaders so a list of runs costs one query per field, not one per run.

import DataLoader from "dataloader";
import pg from "pg";

// bigint columns come back as strings; counts here stay far below 2^53, so
// read them as numbers. (The seed is selected as text and stays a string.)
pg.types.setTypeParser(pg.types.builtins.INT8, (v) => Number(v));

export type RunStatusDb = "queued" | "running" | "merging" | "done" | "failed";
export type ShardStatusDb = "queued" | "running" | "done" | "failed";
export type EventKindDb = "started" | "done" | "failed" | "lost" | "dead" | "duplicate";

export interface RunRow {
  id: string;
  name: string;
  job: string;
  paths: number;
  seed: string;
  shards: number;
  round: number;
  widen: string;
  chaos: unknown;
  status: RunStatusDb;
  error: string | null;
  created_at: Date;
  finished_at: Date | null;
}

export interface ShardRow {
  run_id: string;
  idx: number;
  round: number;
  status: ShardStatusDb;
  attempts: number;
  worker: string | null;
  bytes: number | null;
  seconds: number | null;
  error: string | null;
  started_at: Date | null;
  finished_at: Date | null;
}

export interface ShardEventRow {
  id: number;
  run_id: string;
  idx: number;
  round: number;
  attempt: number;
  kind: EventKindDb;
  worker: string | null;
  detail: string | null;
  at: Date;
}

export interface ReportRow {
  run_id: string;
  paths: number;
  mean_hex: string;
  variance_hex: string;
  std_error_hex: string;
  shift_components: number;
  tail_values_kept: number;
  raw: string;
  verified: boolean | null;
}

export interface TailRow {
  run_id: string;
  confidence: number;
  size: number;
  var_hex: string;
  cvar_hex: string;
}

export interface RunUpdateRow {
  id: string;
  status: RunStatusDb;
  round: number;
}

export interface ProgressRow {
  queued: number;
  running: number;
  done: number;
  failed: number;
}

export type BacktestModelDb = "gbm" | "historical";
export type ZoneDb = "green" | "yellow" | "red";

export interface BacktestRow {
  id: string;
  name: string;
  data_file: string;
  data_sha256: string;
  assets: string[];
  notional: number;
  window_days: number;
  confidence: number;
  paths: number;
  seed: string;
  created_at: Date;
}

export interface BacktestModelRow {
  backtest_id: string;
  model: BacktestModelDb;
  days: number;
  breaches: number;
  expected: number;
  kupiec_p: number;
  last250_breaches: number;
  zone: ZoneDb;
}

export interface BacktestDayRow {
  day: string; // YYYY-MM-DD: selected as text, so no time zone can shift it
  var: number;
  pnl: number;
  breach: boolean;
}

const RUN_COLUMNS = `id, name, job, paths, seed::text as seed, shards, round, widen, chaos, status,
                     error, created_at, finished_at`;

export function createPool(connectionString: string): pg.Pool {
  return new pg.Pool({ connectionString, max: 10 });
}

export async function listRuns(
  pool: pg.Pool,
  limit: number,
  status: RunStatusDb | null,
): Promise<RunRow[]> {
  const { rows } = await pool.query<RunRow>(
    `select ${RUN_COLUMNS} from runs
      where $2::text is null or status = $2
      order by created_at desc, id limit $1`,
    [Math.min(Math.max(limit, 1), 500), status],
  );
  return rows;
}

export async function getRun(pool: pg.Pool, id: string): Promise<RunRow | null> {
  if (!isUuid(id)) return null;
  const { rows } = await pool.query<RunRow>(`select ${RUN_COLUMNS} from runs where id = $1`, [id]);
  return rows[0] ?? null;
}

export async function listShards(pool: pg.Pool, runId: string): Promise<ShardRow[]> {
  const { rows } = await pool.query<ShardRow>(
    "select * from shards where run_id = $1 order by idx",
    [runId],
  );
  return rows;
}

export async function listEvents(
  pool: pg.Pool,
  runId: string,
  after: number | null,
): Promise<ShardEventRow[]> {
  const { rows } = await pool.query<ShardEventRow>(
    `select * from shard_events where run_id = $1 and ($2::bigint is null or id > $2)
      order by id`,
    [runId, after],
  );
  return rows;
}

export async function listTails(pool: pg.Pool, runId: string): Promise<TailRow[]> {
  const { rows } = await pool.query<TailRow>(
    `select run_id, confidence, size, var_hex, cvar_hex from tails where run_id = $1
      order by confidence`,
    [runId],
  );
  return rows;
}

/** The backtest with this id, or the latest one when id is null. */
export async function getBacktest(pool: pg.Pool, id: string | null): Promise<BacktestRow | null> {
  if (id != null && !isUuid(id)) return null;
  const { rows } = await pool.query<BacktestRow>(
    `select id, name, data_file, data_sha256, assets, notional, window_days, confidence, paths,
            seed::text as seed, created_at
       from backtests where $1::uuid is null or id = $1
      order by created_at desc, id limit 1`,
    [id],
  );
  return rows[0] ?? null;
}

export async function listBacktestModels(
  pool: pg.Pool,
  backtestId: string,
): Promise<BacktestModelRow[]> {
  const { rows } = await pool.query<BacktestModelRow>(
    "select * from backtest_models where backtest_id = $1 order by model",
    [backtestId],
  );
  return rows;
}

export async function listBacktestDays(
  pool: pg.Pool,
  backtestId: string,
  model: BacktestModelDb,
): Promise<BacktestDayRow[]> {
  const { rows } = await pool.query<BacktestDayRow>(
    `select to_char(day, 'YYYY-MM-DD') as day, var, pnl, breach from backtest_days
      where backtest_id = $1 and model = $2 order by day`,
    [backtestId, model],
  );
  return rows;
}

// Per-request loaders: each batches every run asked for in one query.
export interface Loaders {
  report: DataLoader<string, ReportRow | null>;
  progress: DataLoader<string, ProgressRow>;
}

export function createLoaders(pool: pg.Pool): Loaders {
  return {
    report: new DataLoader(async (ids) => {
      const { rows } = await pool.query<ReportRow>(
        `select run_id, paths, mean_hex, variance_hex, std_error_hex, shift_components,
                tail_values_kept, raw, verified
           from reports where run_id = any($1::uuid[])`,
        [ids],
      );
      const byId = new Map(rows.map((r) => [r.run_id, r]));
      return ids.map((id) => byId.get(id) ?? null);
    }),
    progress: new DataLoader(async (ids) => {
      // Counts for each run's current round only.
      const { rows } = await pool.query<ProgressRow & { run_id: string }>(
        `select r.id as run_id,
                count(*) filter (where s.status = 'queued')::int as queued,
                count(*) filter (where s.status = 'running')::int as running,
                count(*) filter (where s.status = 'done')::int as done,
                count(*) filter (where s.status = 'failed')::int as failed
           from runs r left join shards s on s.run_id = r.id and s.round = r.round
          where r.id = any($1::uuid[])
          group by r.id`,
        [ids],
      );
      const byId = new Map(rows.map((r) => [r.run_id, r]));
      return ids.map((id) => byId.get(id) ?? { queued: 0, running: 0, done: 0, failed: 0 });
    }),
  };
}

const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

export function isUuid(s: string): boolean {
  return UUID.test(s);
}
