import type { JobName, Run, RunUpdate, ShardEvent, SubmitRunInput } from "../types";
import { mulberry32 } from "./rng";
import { applyStep, emptyRun, planRun, simulateInstant } from "./engine";

type Seed = { id: string; job: JobName; shards: number; chaos: Record<string, "crash" | "error" | "always">; at: string; rng: number };
const SEEDS: Seed[] = [
  { id: "run_7c1e04a9", job: "option-book", shards: 6, chaos: { "1": "crash", "4": "error" }, at: "2026-12-12T21:05:31.402Z", rng: 11 },
  { id: "run_51b8d3f2", job: "ten-assets", shards: 8, chaos: { "2": "always" }, at: "2026-12-12T20:51:12.877Z", rng: 12 },
  { id: "run_3a90ee67", job: "ten-assets", shards: 16, chaos: {}, at: "2026-12-12T20:33:47.019Z", rng: 13 },
  { id: "run_e2d4170b", job: "ten-assets", shards: 64, chaos: {}, at: "2026-12-12T18:12:03.551Z", rng: 14 },
  { id: "run_9f03c6d1", job: "option-book", shards: 12, chaos: {}, at: "2026-12-11T22:40:19.230Z", rng: 15 },
  { id: "run_0b6a2c58", job: "ten-assets", shards: 4, chaos: {}, at: "2026-12-11T16:08:55.700Z", rng: 16 },
];

let runs: Run[] | null = null;
function all(): Run[] {
  runs ??= SEEDS.map((s) =>
    simulateInstant(emptyRun(s.id, s.job, s.shards, s.chaos, s.at), planRun(s.job, s.shards, s.chaos, mulberry32(s.rng))),
  );
  return runs;
}

const listeners = new Set<() => void>();
const eventListeners = new Set<(e: ShardEvent) => void>();
const updateListeners = new Set<(u: RunUpdate) => void>();

function subscribeTo<T>(set: Set<T>, fn: T) {
  set.add(fn);
  return () => {
    set.delete(fn);
  };
}

export const store = {
  getRuns: all,
  subscribe: (fn: () => void) => subscribeTo(listeners, fn),
  onEvent: (fn: (e: ShardEvent) => void) => subscribeTo(eventListeners, fn),
  onUpdate: (fn: (u: RunUpdate) => void) => subscribeTo(updateListeners, fn),
};

function replace(run: Run) {
  runs = all().map((r) => (r.id === run.id ? run : r));
  listeners.forEach((l) => l());
}

/** Adds a run and plays its planned timeline in real time. */
export function submit(input: SubmitRunInput): Run {
  const id = "run_" + Math.floor(Math.random() * 0xffffffff).toString(16).padStart(8, "0");
  const t0 = Date.now();
  const run = emptyRun(id, input.job, input.shards, { ...input.chaos }, new Date(t0).toISOString());
  runs = [run, ...all()];
  listeners.forEach((l) => l());
  for (const step of planRun(input.job, input.shards, input.chaos, Math.random)) {
    setTimeout(() => {
      const cur = all().find((r) => r.id === id);
      if (!cur) return;
      const { run: next, event } = applyStep(cur, step, new Date(t0 + step.t).toISOString());
      replace(next);
      if (event) eventListeners.forEach((l) => l(event));
      else updateListeners.forEach((l) => l({ id, status: next.status, round: next.round }));
    }, step.t);
  }
  return run;
}
