import { cn } from "@/lib/utils";
import type { RunStatus, RunSummary } from "@/data";

const STYLES: Record<RunStatus, string> = {
  QUEUED: "text-muted-foreground border-border bg-muted/50",
  RUNNING: "text-state-running border-state-running/40 bg-state-running/10",
  MERGING: "text-primary border-primary/40 bg-primary/10",
  DONE: "text-state-done border-state-done/40 bg-state-done/10",
  FAILED: "text-state-dead border-state-dead/40 bg-state-dead/10",
};

export function StatusBadge({ status, className }: { status: RunStatus; className?: string }) {
  const live = status === "RUNNING" || status === "MERGING";
  return (
    <span className={cn("inline-flex items-center gap-1.5 rounded-sm border px-1.5 py-0.5 font-mono text-[10.5px] font-medium tracking-wide", STYLES[status], className)}>
      <span className={cn("size-1.5 rounded-full bg-current", live && "animate-pulse")} />
      {status}
    </span>
  );
}

/** Done, running and failed shards as one thin segmented bar; the rest is queued. */
export function ShardBar({ run, className }: { run: RunSummary; className?: string }) {
  const { done, running, failed } = run.progress;
  const total = run.shardCount || 1;
  const seg = (n: number, c: string) => n > 0 && <div className={cn("h-full transition-all duration-300", c)} style={{ width: `${(n / total) * 100}%` }} />;
  return (
    <div className={cn("flex h-1.5 w-full overflow-hidden rounded-full bg-state-queued", className)}>
      {seg(done, "bg-state-done")}
      {seg(running, "bg-state-running")}
      {seg(failed, "bg-state-dead")}
    </div>
  );
}
