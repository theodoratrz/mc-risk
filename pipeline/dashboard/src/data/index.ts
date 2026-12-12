// The only entry point for app data. Swap the mock store for a urql client later;
// components import hooks and types from here and nothing else.
import { useEffect, useMemo, useRef, useSyncExternalStore } from "react";
import { store, submit } from "./mock/store";
import type { Run, RunStatus, RunUpdate, ShardEvent, SubmitRunInput } from "./types";

export * from "./types";

function useAllRuns(): Run[] {
  return useSyncExternalStore(store.subscribe, store.getRuns, store.getRuns);
}

export function useRuns(opts: { status?: RunStatus; limit?: number } = {}): Run[] {
  const runs = useAllRuns();
  const { status, limit } = opts;
  return useMemo(() => {
    const list = runs
      .filter((r) => !status || r.status === status)
      .sort((a, b) => Date.parse(b.createdAt) - Date.parse(a.createdAt));
    return limit ? list.slice(0, limit) : list;
  }, [runs, status, limit]);
}

export function useRun(id: string): Run | null {
  return useAllRuns().find((r) => r.id === id) ?? null;
}

function useLatest<T>(v: T) {
  const ref = useRef(v);
  ref.current = v;
  return ref;
}

/** Calls onEvent with every new shard event, of one run if runId is given. */
export function useShardEvents(runId: string | undefined, onEvent: (e: ShardEvent) => void) {
  const cb = useLatest(onEvent);
  useEffect(
    () =>
      store.onEvent((e) => {
        if (!runId || e.runId === runId) cb.current(e);
      }),
    [runId, cb],
  );
}

/** Calls onUpdate whenever a run is submitted or changes status or round. */
export function useRunUpdates(onUpdate: (u: RunUpdate) => void) {
  const cb = useLatest(onUpdate);
  useEffect(() => store.onUpdate((u) => cb.current(u)), [cb]);
}

export async function submitRun(input: SubmitRunInput): Promise<Run> {
  return submit(input);
}
