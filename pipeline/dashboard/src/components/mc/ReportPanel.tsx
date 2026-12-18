import { Check, ChevronRight, Copy, ShieldAlert, ShieldCheck } from "lucide-react";
import { useState } from "react";
import type { Exact, Report } from "@/data";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import { fmtNum } from "@/lib/format";

function HexLine({ hex }: { hex: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <div className="mt-1 flex items-center gap-1.5 font-mono text-[11px] text-muted-foreground">
      <span className="truncate">{hex}</span>
      <button
        aria-label={`Copy ${hex}`}
        className="shrink-0 rounded-sm p-0.5 hover:bg-muted hover:text-foreground"
        onClick={() => {
          void navigator.clipboard?.writeText(hex);
          setCopied(true);
          setTimeout(() => setCopied(false), 1200);
        }}
      >
        {copied ? <Check className="size-3 text-state-done" /> : <Copy className="size-3" />}
      </button>
    </div>
  );
}

function Metric({ label, v, big }: { label: string; v: Exact; big?: boolean }) {
  return (
    <div className="min-w-0 rounded-sm border border-border bg-card p-3">
      <div className="text-[11px] uppercase tracking-wider text-muted-foreground">{label}</div>
      {v.value === null ? (
        <div className="mt-1 text-sm text-muted-foreground">n/a: importance sampled</div>
      ) : (
        <div className={big ? "mt-1 text-2xl font-semibold tracking-tight" : "mt-1 text-base font-medium"}>{fmtNum(v.value, big ? 4 : 6)}</div>
      )}
      <HexLine hex={v.hex} />
    </div>
  );
}

/** What `coordinator --verify` found, if it ran: only a stored check earns the badge. */
function Verification({ verified }: { verified: boolean | null }) {
  if (verified === true)
    return (
      <span className="inline-flex items-center gap-1.5 rounded-sm border border-state-done/40 bg-state-done/10 px-2 py-1 text-xs font-medium text-state-done">
        <ShieldCheck className="size-3.5" /> bit-identical to a single-process run <Check className="size-3.5" />
      </span>
    );
  if (verified === false)
    return (
      <span className="inline-flex items-center gap-1.5 rounded-sm border border-state-dead/40 bg-state-dead/10 px-2 py-1 text-xs font-medium text-state-dead">
        <ShieldAlert className="size-3.5" /> differs from a single-process run
      </span>
    );
  return (
    <span title="submit with --verify to check against one process" className="rounded-sm border border-border px-2 py-1 text-xs text-muted-foreground">
      not verified
    </span>
  );
}

export function ReportPanel({ report }: { report: Report }) {
  return (
    <div className="grid gap-4">
      <div className="flex flex-wrap items-center gap-2">
        <Verification verified={report.verified} />
      </div>
      <div className="grid grid-cols-2 gap-3 xl:grid-cols-4">
        {report.tails.flatMap((t) => [
          <Metric key={`v${t.confidence}`} big label={`VaR ${+(t.confidence * 100).toFixed(1)}%`} v={t.var} />,
          <Metric key={`c${t.confidence}`} big label={`CVaR ${+(t.confidence * 100).toFixed(1)}%`} v={t.cvar} />,
        ])}
      </div>
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-5">
        <Metric label="mean" v={report.mean} />
        <Metric label="variance" v={report.variance} />
        <Metric label="std error" v={report.stdError} />
        <div className="rounded-sm border border-border bg-card p-3">
          <div className="text-[11px] uppercase tracking-wider text-muted-foreground">shift components</div>
          <div className="mt-1 text-base font-medium">{report.shiftComponents}</div>
          <div className="mt-1 text-[11px] text-muted-foreground">paths in report: {report.paths.toLocaleString("en-US")}</div>
        </div>
        <div className="rounded-sm border border-border bg-card p-3">
          <div className="text-[11px] uppercase tracking-wider text-muted-foreground">tail values kept</div>
          <div className="mt-1 text-base font-medium">{report.tailValuesKept.toLocaleString("en-US")}</div>
        </div>
      </div>
      <Collapsible>
        <CollapsibleTrigger className="group flex items-center gap-1 text-xs text-muted-foreground hover:text-foreground">
          <ChevronRight className="size-3.5 transition-transform group-data-[state=open]:rotate-90" /> Raw report
        </CollapsibleTrigger>
        <CollapsibleContent>
          <pre className="mt-2 overflow-x-auto rounded-sm border border-border bg-background/60 p-3 font-mono text-[11.5px] leading-relaxed">{report.raw}</pre>
        </CollapsibleContent>
      </Collapsible>
    </div>
  );
}
