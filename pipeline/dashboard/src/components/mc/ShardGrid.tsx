import type { Shard } from "@/data";
import { HoverCard, HoverCardContent, HoverCardTrigger } from "@/components/ui/hover-card";
import { fmtBytes } from "@/lib/format";
import { cn } from "@/lib/utils";

function tileClass(s: Shard) {
  if (s.status === "FAILED") return "bg-state-dead text-background border-state-dead";
  const retried = s.attempts > 1 ? "ring-2 ring-state-retried ring-offset-1 ring-offset-card" : "";
  if (s.status === "DONE") return cn("bg-state-done/85 text-background border-state-done", retried);
  if (s.status === "RUNNING") return cn("bg-state-running/80 text-background border-state-running animate-pulse-soft", retried);
  return cn("bg-state-queued text-muted-foreground border-border", retried);
}

export function ShardGrid({ shards }: { shards: Shard[] }) {
  return (
    <div className="grid gap-1.5" style={{ gridTemplateColumns: "repeat(16, minmax(0, 1fr))" }}>
      {shards.map((s) => (
        <HoverCard key={s.index} openDelay={60} closeDelay={40}>
          <HoverCardTrigger asChild>
            <button
              data-testid={`shard-${s.index}`}
              data-status={s.status}
              className={cn("aspect-square rounded-[3px] border font-mono text-[10px] font-medium transition-[background-color,box-shadow,border-color] duration-300", tileClass(s))}
            >
              {s.index}
            </button>
          </HoverCardTrigger>
          <HoverCardContent className="w-64 p-3 text-xs">
            <div className="mb-2 flex items-center justify-between font-mono">
              <span className="font-semibold">shard {s.index}</span>
              <span className="text-muted-foreground">{s.status}{s.attempts > 1 ? " · retried" : ""}</span>
            </div>
            <dl className="grid grid-cols-[80px_minmax(0,1fr)] gap-y-1">
              <dt className="text-muted-foreground">worker</dt><dd className="truncate font-mono">{s.worker ?? "—"}</dd>
              <dt className="text-muted-foreground">attempts</dt><dd className="font-mono">{s.attempts}</dd>
              <dt className="text-muted-foreground">round</dt><dd className="font-mono">{s.round}</dd>
              <dt className="text-muted-foreground">seconds</dt><dd className="font-mono">{s.seconds !== null ? s.seconds.toFixed(3) : "—"}</dd>
              <dt className="text-muted-foreground">bytes</dt><dd className="font-mono">{s.bytes !== null ? fmtBytes(s.bytes) : "—"}</dd>
              <dt className="text-muted-foreground">last error</dt>
              <dd className={cn("font-mono break-words", s.error ? "text-state-dead" : "")}>{s.error ?? "—"}</dd>
            </dl>
          </HoverCardContent>
        </HoverCard>
      ))}
    </div>
  );
}

export function ShardLegend() {
  const item = (c: string, l: string) => (
    <span className="inline-flex items-center gap-1.5"><span className={cn("size-2.5 rounded-[2px]", c)} />{l}</span>
  );
  return (
    <div className="flex flex-wrap items-center gap-3 text-[11px] text-muted-foreground">
      {item("bg-state-queued", "queued")}
      {item("bg-state-running", "running")}
      {item("bg-state-done", "done")}
      {item("bg-state-queued ring-2 ring-state-retried", "retried")}
      {item("bg-state-dead", "dead")}
    </div>
  );
}
