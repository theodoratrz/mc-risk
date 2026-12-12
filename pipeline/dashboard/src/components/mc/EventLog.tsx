import { CheckCircle2, Copy, Play, Skull, TriangleAlert, Unplug } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { useShardEvents, type ShardEvent, type ShardEventKind } from "@/data";
import { fmtClock } from "@/lib/format";
import { cn } from "@/lib/utils";

const KIND: Record<ShardEventKind, { icon: typeof Play; cls: string; row?: string }> = {
  STARTED: { icon: Play, cls: "text-state-running" },
  DONE: { icon: CheckCircle2, cls: "text-state-done" },
  FAILED: { icon: TriangleAlert, cls: "text-state-retried" },
  LOST: { icon: Unplug, cls: "text-state-dead", row: "bg-state-dead/10 font-semibold" },
  DEAD: { icon: Skull, cls: "text-state-dead", row: "bg-state-dead/15 font-semibold" },
  DUPLICATE: { icon: Copy, cls: "text-muted-foreground" },
};

export function EventLog({ runId, events }: { runId: string; events: ShardEvent[] }) {
  const ref = useRef<HTMLDivElement>(null);
  // Only events that arrive live slide in; the history renders still.
  const [fresh, setFresh] = useState<Set<string>>(() => new Set());
  useShardEvents(runId, (e) => setFresh((s) => new Set(s).add(e.id)));

  useEffect(() => {
    const el = ref.current;
    if (el) el.scrollTo({ top: el.scrollHeight });
  }, [events.length]);

  return (
    <div ref={ref} className="h-[380px] overflow-y-auto rounded-sm border border-border bg-background/60 py-1 font-mono text-[11.5px]" data-testid="event-log">
      {events.length === 0 && <p className="px-3 py-2 text-muted-foreground">No events yet.</p>}
      {events.map((e) => {
        const k = KIND[e.kind];
        const Icon = k.icon;
        return (
          <div key={e.id} className={cn("grid grid-cols-[96px_18px_76px_86px_112px_minmax(0,1fr)] items-center gap-2 px-3 py-[3px]", k.row, fresh.has(e.id) && "animate-slide-in")}>
            <span className="text-muted-foreground">{fmtClock(e.at)}</span>
            <Icon className={cn("size-3.5", k.cls)} />
            <span className={k.cls}>{e.kind}</span>
            <span>shard {String(e.shard).padStart(2, "0")} <span className="text-muted-foreground">a{e.attempt}</span></span>
            <span className="truncate text-muted-foreground">{e.worker ?? "—"}</span>
            <span className={cn("truncate", e.kind === "LOST" || e.kind === "DEAD" ? "text-state-dead" : "text-muted-foreground")}>{e.detail ?? ""}</span>
          </div>
        );
      })}
    </div>
  );
}
