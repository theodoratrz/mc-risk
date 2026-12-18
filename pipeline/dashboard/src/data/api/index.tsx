// The GraphQL API (pipeline/api) as a Backend, over urql. Queries load runs; two shared
// subscriptions (server-sent events) say when something changed, and the affected queries
// refetch, throttled, so the view always shows what Postgres holds.
import { useCallback, useEffect, useRef, useSyncExternalStore } from "react";
import { Client, cacheExchange, fetchExchange, Provider, useQuery, type CombinedError } from "urql";
import type { Backend } from "../backend";
import type { Backtest, Run, RunSummary, RunUpdate, ShardEvent } from "../types";
import { BacktestQuery, RunQuery, RunsQuery, RunUpdatedSubscription, ShardEventsSubscription } from "./documents";
import { createConnectionState, createTopic, type Topic } from "./live";

const EMPTY: RunSummary[] = [];
const RUNS_REFRESH_MS = 250;
const RUN_REFRESH_MS = 120;

function useLatest<T>(v: T) {
  const ref = useRef(v);
  ref.current = v;
  return ref;
}

/** At most one call per `ms`, and always one after the last trigger. */
function useThrottled(fn: () => void, ms: number): () => void {
  const latest = useLatest(fn);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  useEffect(() => () => {
    if (timer.current) clearTimeout(timer.current);
  }, []);
  return useCallback(() => {
    timer.current ??= setTimeout(() => {
      timer.current = null;
      latest.current();
    }, ms);
  }, [latest, ms]);
}

function errorText(e: CombinedError): string {
  return e.networkError ? "API unreachable" : e.message;
}

export function createApiBackend(url: string): Backend {
  const client = new Client({
    url,
    exchanges: [cacheExchange, fetchExchange],
    // Subscriptions go over fetch as server-sent events, which GraphQL Yoga serves.
    fetchSubscriptions: true,
    requestPolicy: "cache-and-network",
  });
  const connection = createConnectionState();
  const resyncListeners = new Set<() => void>();
  const resync = () => resyncListeners.forEach((l) => l());

  const shardEvents: Topic<ShardEvent> = createTopic(client, ShardEventsSubscription, (d) => d.shardEvents, connection, resync);
  const runUpdates: Topic<RunUpdate> = createTopic(client, RunUpdatedSubscription, (d) => d.runUpdated, connection, resync);

  function useTopic<T>(topic: Topic<T>, fn: (value: T) => void) {
    const cb = useLatest(fn);
    useEffect(() => topic.listen((v) => cb.current(v)), [topic, cb]);
  }

  function useResync(fn: () => void) {
    const cb = useLatest(fn);
    useEffect(() => {
      const l = () => cb.current();
      resyncListeners.add(l);
      return () => {
        resyncListeners.delete(l);
      };
    }, [cb]);
  }

  function useReportError(error: CombinedError | undefined) {
    useEffect(() => connection.set(error ? errorText(error) : null), [error]);
  }

  return {
    kind: "api",

    Provider: ({ children }) => <Provider value={client}>{children}</Provider>,

    useRuns(opts = {}) {
      const [result, reexecute] = useQuery({ query: RunsQuery, variables: { status: opts.status ?? null, limit: opts.limit ?? 50 } });
      useReportError(result.error);
      const refresh = useThrottled(() => reexecute({ requestPolicy: "network-only" }), RUNS_REFRESH_MS);
      useTopic(runUpdates, refresh);
      useTopic(shardEvents, refresh);
      useResync(refresh);
      return result.data?.runs ?? EMPTY;
    },

    useRun(id): Run | null | undefined {
      const [result, reexecute] = useQuery({ query: RunQuery, variables: { id } });
      useReportError(result.error?.networkError ? result.error : undefined);
      const refresh = useThrottled(() => reexecute({ requestPolicy: "network-only" }), RUN_REFRESH_MS);
      useTopic(shardEvents, (e) => e.runId === id && refresh());
      useTopic(runUpdates, (u) => u.id === id && refresh());
      useResync(refresh);
      if (result.data) return result.data.run;
      // A GraphQL error (such as an id that is not a uuid) means no such run;
      // a network error means we don't know yet.
      return result.error && !result.error.networkError ? null : undefined;
    },

    useShardEvents(runId, onEvent) {
      useTopic(shardEvents, (e) => (!runId || e.runId === runId) && onEvent(e));
    },

    useRunUpdates(onUpdate) {
      useTopic(runUpdates, onUpdate);
    },

    useBacktest(): Backtest | null | undefined {
      // Written once by `coordinator backtest`, so no live updates: load it once.
      const [result] = useQuery({ query: BacktestQuery });
      useReportError(result.error?.networkError ? result.error : undefined);
      if (result.data) return result.data.backtest;
      return result.error && !result.error.networkError ? null : undefined;
    },

    useConnectionError() {
      return useSyncExternalStore(connection.subscribe, connection.get, connection.get);
    },

    // The API is read-only: runs are submitted with the coordinator.
    submitRun: null,
  };
}
