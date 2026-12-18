import type { ReactNode } from "react";
import type { Backtest, Run, RunStatus, RunSummary, RunUpdate, ShardEvent, SubmitRunInput } from "./types";

/** Where the dashboard's data comes from: the GraphQL API, or the simulated pipeline. */
export interface Backend {
  kind: "api" | "mock";
  /** Wraps the app (the urql client for the API). */
  Provider: (props: { children: ReactNode }) => ReactNode;
  /** Most recent first; kept current as runs change. */
  useRuns(opts?: { status?: RunStatus; limit?: number }): RunSummary[];
  /** undefined while loading, null if there is no such run. */
  useRun(id: string): Run | null | undefined;
  /** Every new shard event, of one run if runId is given. */
  useShardEvents(runId: string | undefined, onEvent: (e: ShardEvent) => void): void;
  /** Every run submitted or changing status or round. */
  useRunUpdates(onUpdate: (u: RunUpdate) => void): void;
  /** The latest VaR backtest: undefined while loading, null if there is none. */
  useBacktest(): Backtest | null | undefined;
  /** null when connected, else what went wrong. */
  useConnectionError(): string | null;
  /** Starts a run here, or null when runs are submitted from the coordinator's CLI. */
  submitRun: ((input: SubmitRunInput) => Promise<Run>) | null;
}
