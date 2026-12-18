// The simulated pipeline as a Backend: seeded runs plus live runs played out in the browser.
import { useEffect, useMemo, useRef, useSyncExternalStore } from "react";
import type { Backend } from "../backend";
import type { Backtest, Run, RunStatus } from "../types";
// Real output of `coordinator backtest --json` on the Fed H.10 FX snapshot.
import snapshot from "./backtest.json";
import { store, submit } from "./store";

function useAllRuns(): Run[] {
  return useSyncExternalStore(store.subscribe, store.getRuns, store.getRuns);
}

function useLatest<T>(v: T) {
  const ref = useRef(v);
  ref.current = v;
  return ref;
}

export const mockBackend: Backend = {
  kind: "mock",
  Provider: ({ children }) => children,

  useRuns(opts: { status?: RunStatus; limit?: number } = {}) {
    const runs = useAllRuns();
    const { status, limit } = opts;
    return useMemo(() => {
      const list = runs
        .filter((r) => !status || r.status === status)
        .sort((a, b) => Date.parse(b.createdAt) - Date.parse(a.createdAt));
      return limit ? list.slice(0, limit) : list;
    }, [runs, status, limit]);
  },

  useRun(id) {
    return useAllRuns().find((r) => r.id === id) ?? null;
  },

  useShardEvents(runId, onEvent) {
    const cb = useLatest(onEvent);
    useEffect(
      () =>
        store.onEvent((e) => {
          if (!runId || e.runId === runId) cb.current(e);
        }),
      [runId, cb],
    );
  },

  useRunUpdates(onUpdate) {
    const cb = useLatest(onUpdate);
    useEffect(() => store.onUpdate((u) => cb.current(u)), [cb]);
  },

  useBacktest: () => snapshot as Backtest,
  useConnectionError: () => null,

  submitRun: async (input) => submit(input),
};
