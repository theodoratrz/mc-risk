import { createFileRoute, Link } from "@tanstack/react-router";
import { ArrowLeft, OctagonX, Zap } from "lucide-react";
import type { ReactNode } from "react";
import { useRun } from "@/data";
import { EventLog } from "@/components/mc/EventLog";
import { ReportPanel } from "@/components/mc/ReportPanel";
import { ShardGrid, ShardLegend } from "@/components/mc/ShardGrid";
import { StatusBadge } from "@/components/mc/status";
import { WorkerLanes } from "@/components/mc/WorkerLanes";
import { runElapsed, useNow } from "@/hooks/use-now";
import { fmtElapsed, fmtPaths } from "@/lib/format";

export const Route = createFileRoute("/runs/$id")({
  head: ({ params }) => ({ meta: [{ title: `${params.id} · mc-risk pipeline` }] }),
  component: RunDetail,
});

function Panel({ title, right, children }: { title: string; right?: ReactNode; children: ReactNode }) {
  return (
    <section className="rounded-sm border border-border bg-card">
      <div className="flex items-center justify-between border-b border-border px-4 py-2">
        <h2 className="text-[11px] font-medium uppercase tracking-wider text-muted-foreground">{title}</h2>
        {right}
      </div>
      <div className="p-4">{children}</div>
    </section>
  );
}

function Field({ k, v, mono }: { k: string; v: ReactNode; mono?: boolean }) {
  return (
    <div>
      <div className="text-[10.5px] uppercase tracking-wider text-muted-foreground">{k}</div>
      <div className={mono ? "font-mono text-[13px]" : "text-[13px]"}>{v}</div>
    </div>
  );
}

function RunDetail() {
  const { id } = Route.useParams();
  const run = useRun(id);
  const now = useNow(!!run && !run.finishedAt);

  if (run === undefined) {
    return <main className="mx-auto max-w-[1440px] px-6 py-16 text-center font-mono text-sm text-muted-foreground">loading {id}…</main>;
  }
  if (run === null) {
    return (
      <main className="mx-auto max-w-[1440px] px-6 py-16 text-center">
        <p className="font-mono text-sm text-muted-foreground">run {id} not found</p>
        <Link to="/" className="mt-3 inline-block text-sm text-primary">Back to runs</Link>
      </main>
    );
  }
  const chaos = Object.entries(run.chaos);

  return (
    <main className="mx-auto grid max-w-[1440px] gap-4 px-6 py-5">
      <div>
        <Link to="/" className="mb-3 inline-flex items-center gap-1 text-xs text-muted-foreground hover:text-foreground"><ArrowLeft className="size-3.5" />Runs</Link>
        <div className="flex flex-wrap items-end gap-x-8 gap-y-3">
          <div className="flex items-center gap-3">
            <h1 className="text-xl font-semibold tracking-tight">{run.name}</h1>
            <StatusBadge status={run.status} />
          </div>
          <Field k="id" v={run.id} mono />
          <Field k="seed" v={run.seed} mono />
          <Field k="paths" v={fmtPaths(run.paths)} />
          <Field k="shards" v={run.shardCount} />
          <Field k="round" v={run.widen ? `${run.round} (widen ${run.widen})` : run.round} />
          <Field k="elapsed" v={<span data-testid="elapsed">{fmtElapsed(runElapsed(run, now))}</span>} />
          {chaos.length > 0 && (
            <Field k="chaos" v={<span className="inline-flex items-center gap-1 font-mono text-state-retried"><Zap className="size-3" />{chaos.map(([k, m]) => `${k}:${m}`).join("  ")}</span>} />
          )}
        </div>
      </div>

      {run.status === "FAILED" && (
        <div role="alert" className="flex items-center gap-3 rounded-sm border border-state-dead/50 bg-state-dead/10 px-4 py-3 text-sm">
          <OctagonX className="size-5 shrink-0 text-state-dead" />
          <div><span className="font-semibold text-state-dead">Run failed.</span> <span className="font-mono">{run.error}</span></div>
        </div>
      )}

      <div className="grid gap-4 xl:grid-cols-[minmax(0,5fr)_minmax(0,7fr)]">
        <Panel title={`Shards · ${run.progress.done}/${run.shardCount} done`} right={<ShardLegend />}>
          <ShardGrid shards={run.shards} />
        </Panel>
        <Panel title="Worker lanes">
          <WorkerLanes run={run} now={now} />
        </Panel>
      </div>

      <Panel title={`Event log · ${run.events.length}`}>
        <EventLog runId={run.id} events={run.events} />
      </Panel>

      {run.report && (
        <Panel title="Report">
          <ReportPanel report={run.report} />
        </Panel>
      )}
    </main>
  );
}
