import { createFileRoute, Link } from "@tanstack/react-router";
import { Zap } from "lucide-react";
import { useState } from "react";
import { useRunUpdates, useRuns, type RunStatus, type RunSummary } from "@/data";
import { NewRunDialog } from "@/components/mc/NewRunDialog";
import { ShardBar, StatusBadge } from "@/components/mc/status";
import { runElapsed, useNow } from "@/hooks/use-now";
import { fmtDate, fmtElapsed, fmtNum, fmtPaths } from "@/lib/format";
import { cn } from "@/lib/utils";

const STATUSES: RunStatus[] = ["QUEUED", "RUNNING", "MERGING", "DONE", "FAILED"];

export const Route = createFileRoute("/")({
  validateSearch: (search: Record<string, unknown>): { status?: RunStatus } => {
    const s = search["status"];
    return typeof s === "string" && (STATUSES as string[]).includes(s) ? { status: s as RunStatus } : {};
  },
  head: () => ({ meta: [{ title: "Runs · mc-risk pipeline" }] }),
  component: RunsPage,
});

/** A uuid's first 8 hex digits, like a short git hash; the full id is in the tooltip. */
function shortId(id: string) {
  return /^[0-9a-f]{8}-/.test(id) ? id.slice(0, 8) : id;
}

function tailVar(run: RunSummary, c: number) {
  return run.report?.tails.find((x) => x.confidence === c)?.var.value ?? null;
}

function RunsPage() {
  const { status } = Route.useSearch();
  const runs = useRuns(status ? { status } : {});
  const now = useNow(runs.some((r) => !r.finishedAt));
  const [flash, setFlash] = useState<string | null>(null);
  useRunUpdates((u) => {
    setFlash(u.id);
    setTimeout(() => setFlash((f) => (f === u.id ? null : f)), 600);
  });

  return (
    <main className="mx-auto max-w-[1440px] px-6 py-6">
      <div className="mb-4 flex flex-wrap items-center gap-3">
        <h1 className="text-lg font-semibold tracking-tight">Runs</h1>
        <div className="ml-4 flex items-center gap-0.5 rounded-sm border border-border p-0.5">
          {[undefined, ...STATUSES].map((s) => (
            <Link
              key={s ?? "ALL"}
              to="/"
              search={s ? { status: s } : {}}
              className={cn("rounded-[2px] px-2 py-0.5 font-mono text-[11px] text-muted-foreground hover:text-foreground", status === s && "bg-muted text-foreground")}
            >
              {s ?? "ALL"}
            </Link>
          ))}
        </div>
        <div className="ml-auto"><NewRunDialog /></div>
      </div>

      <div className="overflow-x-auto rounded-sm border border-border bg-card">
        <table className="w-full min-w-[960px] text-[13px]">
          <thead>
            <tr className="border-b border-border text-left text-[11px] uppercase tracking-wider text-muted-foreground">
              <th className="px-3 py-2 font-medium">Run</th>
              <th className="px-3 py-2 font-medium">Status</th>
              <th className="w-[220px] px-3 py-2 font-medium">Shards</th>
              <th className="px-3 py-2 text-right font-medium">Paths</th>
              <th className="px-3 py-2 text-right font-medium">Elapsed</th>
              <th className="px-3 py-2 text-right font-medium">VaR 99%</th>
              <th className="px-3 py-2 text-right font-medium">VaR 99.9%</th>
              <th className="px-3 py-2 font-medium">Started (UTC)</th>
            </tr>
          </thead>
          <tbody>
            {runs.map((r) => {
              const chaos = Object.keys(r.chaos).length;
              const v99 = tailVar(r, 0.99);
              const v999 = tailVar(r, 0.999);
              return (
                <tr key={r.id} className={cn("border-b border-border/60 transition-colors last:border-0 hover:bg-muted/40", flash === r.id && "bg-primary/5", !r.finishedAt && "animate-slide-in")}>
                  <td className="px-3 py-2">
                    <Link to="/runs/$id" params={{ id: r.id }} className="group flex items-center gap-2">
                      <span className="font-medium group-hover:text-primary">{r.name}</span>
                      <span title={r.id} className="font-mono text-[11px] text-muted-foreground">{shortId(r.id)}</span>
                      {chaos > 0 && (
                        <span title={`chaos: ${Object.entries(r.chaos).map(([k, v]) => `${k}=${v}`).join(", ")}`} className="inline-flex items-center gap-0.5 rounded-sm bg-state-retried/15 px-1 font-mono text-[10px] text-state-retried">
                          <Zap className="size-2.5" />{chaos}
                        </span>
                      )}
                    </Link>
                  </td>
                  <td className="px-3 py-2"><StatusBadge status={r.status} /></td>
                  <td className="px-3 py-2">
                    <div className="flex items-center gap-2">
                      <ShardBar run={r} />
                      <span className="w-12 shrink-0 text-right font-mono text-[11px] text-muted-foreground">{r.progress.done}/{r.shardCount}</span>
                    </div>
                  </td>
                  <td className="px-3 py-2 text-right">{fmtPaths(r.paths)}</td>
                  <td className="px-3 py-2 text-right">{fmtElapsed(runElapsed(r, now))}</td>
                  <td className="px-3 py-2 text-right">{v99 !== null ? fmtNum(v99, 2) : <span className="text-muted-foreground">—</span>}</td>
                  <td className="px-3 py-2 text-right">{v999 !== null ? fmtNum(v999, 2) : <span className="text-muted-foreground">—</span>}</td>
                  <td className="px-3 py-2 font-mono text-[11.5px] text-muted-foreground">{fmtDate(r.createdAt)}</td>
                </tr>
              );
            })}
            {runs.length === 0 && (
              <tr><td colSpan={8} className="px-3 py-10 text-center text-muted-foreground">No runs with this status.</td></tr>
            )}
          </tbody>
        </table>
      </div>
    </main>
  );
}
