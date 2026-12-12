import { createFileRoute } from "@tanstack/react-router";
import type { ReactNode } from "react";
import { CartesianGrid, ComposedChart, Line, ResponsiveContainer, Scatter, Tooltip, XAxis, YAxis } from "recharts";
import { useBacktest } from "@/data/backtest";
import { cn } from "@/lib/utils";

export const Route = createFileRoute("/backtest")({
  head: () => ({ meta: [{ title: "Backtest · mc-risk pipeline" }] }),
  component: Backtest,
});

function Stat({ k, v, sub }: { k: string; v: ReactNode; sub?: string }) {
  return (
    <div className="rounded-sm border border-border bg-card p-4">
      <div className="text-[11px] uppercase tracking-wider text-muted-foreground">{k}</div>
      <div className="mt-1 text-2xl font-semibold tracking-tight">{v}</div>
      {sub && <div className="mt-0.5 text-xs text-muted-foreground">{sub}</div>}
    </div>
  );
}

function Backtest() {
  const bt = useBacktest();
  const data = bt.days.map((d) => ({ ...d, negVar: -d.var99, breachPnl: d.breach ? d.pnl : null }));
  const zoneCls = { green: "bg-state-done", yellow: "bg-state-retried", red: "bg-state-dead" }[bt.zone];
  return (
    <main className="mx-auto grid max-w-[1440px] gap-4 px-6 py-6">
      <div className="flex items-baseline gap-3">
        <h1 className="text-lg font-semibold tracking-tight">Backtest</h1>
        <span className="rounded-sm border border-border px-1.5 font-mono text-[10.5px] text-muted-foreground">preview · mock data</span>
        <span className="text-xs text-muted-foreground">ten-assets · nightly VaR 99% vs realised P&L · last 250 trading days</span>
      </div>
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <Stat k="Breaches" v={bt.breaches} sub="days with loss > VaR 99%" />
        <Stat k="Expected" v={bt.expected.toFixed(1)} sub="250 × 1%" />
        <Stat k="Kupiec p-value" v={bt.kupiecP.toFixed(3)} sub={bt.kupiecP < 0.05 ? "reject at 5%" : "not rejected at 5%"} />
        <Stat k="Traffic light" v={<span className="inline-flex items-center gap-2 capitalize"><span className={cn("size-3 rounded-full", zoneCls)} />{bt.zone}</span>} sub="Basel zone (0–4 green, 5–9 yellow)" />
      </div>
      <section className="rounded-sm border border-border bg-card p-4">
        <div className="h-[420px]">
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart data={data} margin={{ top: 8, right: 8, bottom: 0, left: -8 }}>
              <CartesianGrid stroke="var(--border)" strokeDasharray="2 4" vertical={false} />
              <XAxis dataKey="date" tick={{ fill: "var(--muted-foreground)", fontSize: 11 }} tickLine={false} axisLine={{ stroke: "var(--border)" }} minTickGap={48} />
              <YAxis tick={{ fill: "var(--muted-foreground)", fontSize: 11 }} tickLine={false} axisLine={false} />
              <Tooltip contentStyle={{ background: "var(--popover)", border: "1px solid var(--border)", fontSize: 12, fontFamily: "var(--font-mono)" }} />
              <Line type="linear" dataKey="pnl" name="P&L" stroke="var(--muted-foreground)" strokeWidth={1} dot={false} isAnimationActive={false} />
              <Line type="monotone" dataKey="negVar" name="−VaR 99%" stroke="var(--primary)" strokeWidth={1.6} dot={false} isAnimationActive={false} />
              <Scatter dataKey="breachPnl" name="breach" fill="var(--state-dead)" isAnimationActive={false} />
            </ComposedChart>
          </ResponsiveContainer>
        </div>
      </section>
    </main>
  );
}
