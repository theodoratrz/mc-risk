// Mirrors pipeline/api/src/schema.graphql. Keep in sync with the server.
export type RunStatus = "QUEUED" | "RUNNING" | "MERGING" | "DONE" | "FAILED";
export type ShardStatus = "QUEUED" | "RUNNING" | "DONE" | "FAILED";
export type ShardEventKind = "STARTED" | "DONE" | "FAILED" | "LOST" | "DEAD" | "DUPLICATE";
/** A double as mcr_risk printed it: the hex is exact; value is null when the hex is nan. */
export type Exact = { value: number | null; hex: string };
export type Tail = { confidence: number; size: number; var: Exact; cvar: Exact };
export type Report = {
  paths: number;
  mean: Exact;
  variance: Exact;
  stdError: Exact;
  shiftComponents: number;
  tailValuesKept: number;
  tails: Tail[];
  raw: string;
  /** From coordinator --verify: same bits as one process; null if not checked. */
  verified: boolean | null;
};
export type Shard = {
  index: number;
  round: number;
  status: ShardStatus;
  attempts: number;
  worker: string | null;
  bytes: number | null;
  seconds: number | null;
  error: string | null;
  startedAt: string | null;
  finishedAt: string | null;
};
export type ShardEvent = {
  id: string;
  runId: string;
  shard: number;
  round: number;
  attempt: number;
  kind: ShardEventKind;
  worker: string | null;
  detail: string | null;
  at: string;
};
export type Run = {
  id: string;
  name: string;
  status: RunStatus;
  /** The job file's text. */
  job: string;
  paths: number;
  seed: string;
  shardCount: number;
  round: number;
  /** The --widen list for the current round ("" in round 0). */
  widen: string;
  chaos: Record<string, string>;
  error: string | null;
  createdAt: string;
  finishedAt: string | null;
  elapsedSeconds: number;
  progress: { queued: number; running: number; done: number; failed: number };
  shards: Shard[];
  events: ShardEvent[];
  report: Report | null;
};
/** A run as the runs list needs it: everything but its shards and events. */
export type RunSummary = Omit<Run, "shards" | "events">;
export type JobName = "ten-assets" | "option-book";
export type ChaosMode = "crash" | "error" | "always";
export type SubmitRunInput = { job: JobName; shards: number; chaos: Record<string, ChaosMode> };
export type RunUpdate = { id: string; status: RunStatus; round: number };

export type BacktestModelKind = "GBM" | "HISTORICAL";
export type TrafficLight = "GREEN" | "YELLOW" | "RED";
/** One tested day: VaR forecast at the close before, against that day's P&L (USD). */
export type BacktestDay = { date: string; var: number; pnl: number; breach: boolean };
export type BacktestModel = {
  model: BacktestModelKind;
  days: number;
  breaches: number;
  expected: number;
  kupiecP: number;
  last250Breaches: number;
  zone: TrafficLight;
  series: BacktestDay[];
};
/** A rolling VaR backtest (pipeline: coordinator backtest). */
export type Backtest = {
  id: string;
  name: string;
  dataFile: string;
  dataSha256: string;
  assets: string[];
  notional: number;
  window: number;
  confidence: number;
  paths: number;
  seed: string;
  createdAt: string;
  models: BacktestModel[];
};
