import { X } from "lucide-react";
import type { Run } from "@/data";
import { cn } from "@/lib/utils";

/** One attempt on one worker: from STARTED to DONE, FAILED or LOST (still open while running). */
type Bar = { shard: number; attempt: number; start: number; end: number | null; outcome: "RUNNING" | "DONE" | "FAILED" | "LOST" | "DEAD" };

function niceStep(range: number) {
  const raw = range / 6;
  const p = Math.pow(10, Math.floor(Math.log10(raw)));
  const m = raw / p;
  return (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10) * p;
}

export function WorkerLanes({ run, now }: { run: Run; now: number }) {
  const t0 = Date.parse(run.createdAt);
  const lanes = new Map<string, Bar[]>();
  const open = new Map<string, Bar>();
  for (const e of run.events) {
    const key = `${e.shard}:${e.attempt}`;
    const t = Date.parse(e.at) - t0;
    if (e.kind === "STARTED" && e.worker) {
      const bar: Bar = { shard: e.shard, attempt: e.attempt, start: t, end: null, outcome: "RUNNING" };
      open.set(key, bar);
      if (!lanes.has(e.worker)) lanes.set(e.worker, []);
      lanes.get(e.worker)?.push(bar);
    } else if (e.kind === "DONE" || e.kind === "FAILED" || e.kind === "LOST") {
      const bar = open.get(key);
      if (bar) {
        bar.end = t;
        bar.outcome = e.kind;
      }
    } else if (e.kind === "DEAD") {
      const bar = open.get(key);
      if (bar) bar.outcome = "DEAD";
    }
  }
  const finished = run.finishedAt ? Date.parse(run.finishedAt) - t0 : null;
  const cursor = finished ?? now - t0;
  const range = Math.max(1000, cursor * 1.02);
  const step = niceStep(range);
  const ticks: number[] = [];
  for (let t = 0; t <= range; t += step) ticks.push(t);
  const pct = (t: number) => `${(t / range) * 100}%`;
  const workers = [...lanes.keys()];

  if (!workers.length) return <p className="py-8 text-center text-xs text-muted-foreground">Waiting for workers to pick up shards…</p>;

  return (
    <div className="grid grid-cols-[112px_minmax(0,1fr)] gap-x-3">
      <div />
      <div className="relative h-5 font-mono text-[10px] text-muted-foreground">
        {ticks.map((t) => (
          <span key={t} className="absolute -translate-x-1/2" style={{ left: pct(t) }}>{t >= 1000 ? `${+(t / 1000).toFixed(1)}s` : `${t}ms`}</span>
        ))}
      </div>
      {workers.map((w) => (
        <div key={w} className="contents">
          <div className="flex h-8 items-center font-mono text-[11px] text-muted-foreground">{w}</div>
          <div className="relative h-8 border-t border-border/60">
            {ticks.map((t) => <span key={t} className="absolute inset-y-0 w-px bg-border/40" style={{ left: pct(t) }} />)}
            {lanes.get(w)?.map((b) => {
              const end = b.end ?? cursor;
              const c =
                b.outcome === "DONE" ? "bg-state-done/80 border-state-done"
                : b.outcome === "RUNNING" ? "bg-state-running/70 border-state-running animate-pulse-soft"
                : b.outcome === "FAILED" ? "bg-state-retried/70 border-state-retried"
                : "bg-state-dead/25 border-state-dead border-dashed";
              return (
                <div
                  key={`${b.shard}:${b.attempt}`}
                  title={`shard ${b.shard} · attempt ${b.attempt} · ${b.outcome} · ${((end - b.start) / 1000).toFixed(3)} s`}
                  className={cn("absolute top-1.5 flex h-5 items-center overflow-hidden rounded-[2px] border px-1 font-mono text-[10px] text-foreground transition-[left,width] duration-100 ease-linear", c)}
                  style={{ left: pct(b.start), width: `max(3px, ${(Math.max(0, end - b.start) / range) * 100}%)` }}
                >
                  <span className="truncate">{b.shard}</span>
                </div>
              );
            })}
            {lanes.get(w)?.filter((b) => b.outcome === "LOST" || b.outcome === "DEAD").map((b) => (
              <span
                key={`x${b.shard}:${b.attempt}`}
                className="absolute top-1/2 grid size-4 -translate-x-1/2 -translate-y-1/2 place-items-center rounded-full bg-state-dead text-background"
                style={{ left: pct(b.end ?? cursor) }}
                aria-label={`shard ${b.shard} ${b.outcome}`}
              >
                <X className="size-3" strokeWidth={3} />
              </span>
            ))}
          </div>
        </div>
      ))}
      {finished !== null && (
        <>
          <div />
          <div className="relative h-4">
            <span className="absolute top-0 h-full w-px bg-primary" style={{ left: pct(finished) }} />
            <span className="absolute top-0 -translate-x-full pr-1 font-mono text-[10px] text-primary" style={{ left: pct(finished) }}>{run.status === "DONE" ? "merged" : "failed"}</span>
          </div>
        </>
      )}
    </div>
  );
}
