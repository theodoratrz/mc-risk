// A simulated pipeline: the same rules as pipeline/mcrpipe (lease, retries, dead shards)
// played out on a timeline, so the dashboard can be built and recorded without the services.
import type { ChaosMode, JobName, Run, RunStatus, Shard, ShardEvent, ShardEventKind } from "../types";
import { JOBS, REPORTS } from "./reports";

export const WORKERS = ["a3f19c07e2b4", "5d8e21b0c96f", "e07b4a9f13d2", "9c2f6e58ab71"];
export const LEASE_MS = 10_000;
export const MAX_ATTEMPTS = 3;
const MERGE_MS = 300;

type EventDraft = { shard: number; round: number; attempt: number; kind: ShardEventKind; worker: string; detail: string | null };
export type Step =
  | { t: number; kind: "status"; status: RunStatus; error?: string }
  | { t: number; kind: "event"; ev: EventDraft; bytes?: number; seconds?: number };

/** Plans the full timeline of a run: 4 workers pull one shard at a time; chaos applied per shard. */
export function planRun(job: JobName, shardCount: number, chaos: Record<string, ChaosMode>, rng: () => number): Step[] {
  const perShard = JOBS[job].paths / shardCount;
  const baseMs = Math.min(400, Math.max(100, 80 + perShard * 0.0002));
  const steps: Step[] = [{ t: 0, kind: "status", status: "QUEUED" }];
  const workers = WORKERS.map((id) => ({ id, freeAt: 40 }));
  // Retries stay in the same round: a round only changes when a missed pivot widens the plan.
  const round = 0;
  const queue = Array.from({ length: shardCount }, (_, i) => ({ shard: i, availableAt: 40 }));
  const attempts: number[] = new Array<number>(shardCount).fill(0);
  const lastWorker: (string | null)[] = new Array<string | null>(shardCount).fill(null);
  let dead: number | null = null;
  let end = 0;
  let firstStart = Infinity;

  while (queue.length) {
    queue.sort((a, b) => a.availableAt - b.availableAt || a.shard - b.shard);
    const q = queue.shift();
    if (!q) break;
    const pool = workers.filter((w) => w.id !== lastWorker[q.shard]);
    const w = (pool.length ? pool : workers).reduce((m, x) => (x.freeAt < m.freeAt ? x : m));
    const start = Math.max(w.freeAt, q.availableAt) + Math.floor(rng() * 8);
    firstStart = Math.min(firstStart, start);
    const attempt = (attempts[q.shard] ?? 0) + 1;
    attempts[q.shard] = attempt;
    lastWorker[q.shard] = w.id;
    const mode = chaos[String(q.shard)];
    const base = { shard: q.shard, round, attempt, worker: w.id };
    steps.push({ t: start, kind: "event", ev: { ...base, kind: "STARTED", detail: null } });

    if (mode === "crash" && attempt === 1) {
      // The worker dies: no heartbeat, so the lease runs out and the shard is redelivered.
      const lost = start + LEASE_MS;
      steps.push({ t: lost, kind: "event", ev: { ...base, kind: "LOST", detail: "lease expired after 10.0 s: worker stopped heartbeating" } });
      w.freeAt = lost + 20;
      queue.push({ shard: q.shard, availableAt: lost });
      end = Math.max(end, lost);
    } else if ((mode === "error" && attempt === 1) || mode === "always") {
      const t = start + 20 + Math.floor(rng() * 40);
      steps.push({ t, kind: "event", ev: { ...base, kind: "FAILED", detail: `mcr_risk exited 1: injected failure (chaos=${mode}, attempt ${attempt})` } });
      w.freeAt = t;
      if (mode === "always" && attempt >= MAX_ATTEMPTS) {
        steps.push({ t: t + 1, kind: "event", ev: { ...base, kind: "DEAD", detail: `failed ${attempt} times; run failed` } });
        dead = q.shard;
      } else {
        queue.push({ shard: q.shard, availableAt: t });
      }
      end = Math.max(end, t + 1);
    } else {
      const dur = Math.round(baseMs * (0.85 + rng() * 0.3));
      const t = start + dur;
      const bytes = Math.round(4096 + perShard * 0.08 + rng() * 2048);
      steps.push({ t, kind: "event", ev: { ...base, kind: "DONE", detail: `${bytes} B shard file` }, bytes, seconds: dur / 1000 });
      w.freeAt = t;
      end = Math.max(end, t);
    }
  }
  steps.push({ t: firstStart - 1, kind: "status", status: "RUNNING" });
  if (dead !== null) {
    steps.push({ t: end + 5, kind: "status", status: "FAILED", error: `shard ${dead} failed ${MAX_ATTEMPTS} times` });
  } else {
    steps.push({ t: end + 5, kind: "status", status: "MERGING" });
    steps.push({ t: end + 5 + MERGE_MS, kind: "status", status: "DONE" });
  }
  return steps.sort((a, b) => a.t - b.t);
}

export function emptyRun(id: string, job: JobName, shardCount: number, chaos: Record<string, string>, createdAt: string): Run {
  const shards: Shard[] = Array.from({ length: shardCount }, (_, index) => ({
    index, round: 0, status: "QUEUED", attempts: 0, worker: null, bytes: null, seconds: null, error: null, startedAt: null, finishedAt: null,
  }));
  return {
    id, name: job, status: "QUEUED", job: JOBS[job].text, paths: JOBS[job].paths, seed: JOBS[job].seed, shardCount,
    round: 0, widen: "", chaos, error: null, createdAt, finishedAt: null, elapsedSeconds: 0,
    progress: { queued: shardCount, running: 0, done: 0, failed: 0 }, shards, events: [], report: null,
  };
}

/** Applies one step immutably. Returns the new run and the emitted event, if any. */
export function applyStep(run: Run, step: Step, at: string): { run: Run; event: ShardEvent | null } {
  if (step.kind === "status") {
    const next: Run = { ...run, status: step.status };
    if (step.status === "DONE" || step.status === "FAILED") {
      next.finishedAt = at;
      next.elapsedSeconds = Math.round(Date.parse(at) - Date.parse(run.createdAt)) / 1000;
      if (step.status === "DONE") next.report = REPORTS[run.name as JobName];
      if (step.error) next.error = step.error;
    }
    return { run: next, event: null };
  }
  const ev: ShardEvent = { ...step.ev, id: `${run.id}-e${run.events.length}`, runId: run.id, at };
  const shards = run.shards.slice();
  const s = shards[ev.shard];
  if (s) {
    const n: Shard = { ...s, round: ev.round };
    if (ev.kind === "STARTED") Object.assign(n, { status: "RUNNING", attempts: ev.attempt, worker: ev.worker, startedAt: at, finishedAt: null });
    else if (ev.kind === "DONE") Object.assign(n, { status: "DONE", bytes: step.bytes ?? null, seconds: step.seconds ?? null, finishedAt: at });
    else if (ev.kind === "FAILED" || ev.kind === "LOST") Object.assign(n, { status: "QUEUED", error: ev.detail, finishedAt: at });
    else if (ev.kind === "DEAD") n.status = "FAILED";
    shards[ev.shard] = n;
  }
  const progress = { queued: 0, running: 0, done: 0, failed: 0 };
  for (const x of shards) {
    if (x.status === "QUEUED") progress.queued++;
    else if (x.status === "RUNNING") progress.running++;
    else if (x.status === "DONE") progress.done++;
    else progress.failed++;
  }
  return { run: { ...run, shards, progress, round: Math.max(run.round, ev.round), events: [...run.events, ev] }, event: ev };
}

export function simulateInstant(run: Run, steps: Step[]): Run {
  const t0 = Date.parse(run.createdAt);
  return steps.reduce((r, s) => applyStep(r, s, new Date(t0 + s.t).toISOString()).run, run);
}
