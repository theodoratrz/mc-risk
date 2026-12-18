import { createFileRoute } from "@tanstack/react-router";
import { useState, type ReactNode } from "react";
import { CartesianGrid, ComposedChart, Line, ResponsiveContainer, Scatter, Tooltip, XAxis, YAxis } from "recharts";
import { dataSource, useBacktest, type Backtest as BacktestData, type BacktestModel, type BacktestModelKind, type TrafficLight } from "@/data";
import { cn } from "@/lib/utils";

export const Route = createFileRoute("/backtest")({
  head: () => ({ meta: [{ title: "Backtest · mc-risk pipeline" }] }),
  component: Backtest,
});

const MODEL_LABEL: Record<BacktestModelKind, string> = {
  GBM: "GBM, Monte Carlo (mcr_risk)",
  HISTORICAL: "Historical simulation",
};
const ZONE_CLASS: Record<TrafficLight, string> = {
  GREEN: "bg-state-done",
  YELLOW: "bg-state-retried",
  RED: "bg-state-dead",
};

const usd = (v: number) => v.toLocaleString("en-US", { maximumFractionDigits: 0 });
const pct = (v: number) => `${(v * 100).toLocaleString("en-US", { maximumFractionDigits: 2 })}%`;

function Stat({ k, v, sub }: { k: string; v: ReactNode; sub?: ReactNode }) {
  return (
    <div className="rounded-sm border border-border bg-card p-4">
      <div className="text-[11px] uppercase tracking-wider text-muted-foreground">{k}</div>
      <div className="mt-1 text-2xl font-semibold tracking-tight tabular-nums">{v}</div>
      {sub && <div className="mt-0.5 text-xs text-muted-foreground">{sub}</div>}
    </div>
  );
}

function Zone({ zone }: { zone: TrafficLight }) {
  return (
    <span className="inline-flex items-center gap-1.5 capitalize">
      <span className={cn("size-2.5 rounded-full", ZONE_CLASS[zone])} aria-hidden />
      {zone.toLowerCase()}
    </span>
  );
}

function kupiecText(p: number) {
  return p < 0.05 ? "rejected at 5%" : "not rejected at 5%";
}

function Legend() {
  const item = "inline-flex items-center gap-1.5";
  return (
    <div className="flex flex-wrap gap-4 text-xs text-muted-foreground">
      <span className={item}><span className="h-px w-4 bg-muted-foreground" />Daily P&L</span>
      <span className={item}><span className="h-0.5 w-4 bg-primary" />−VaR 99%, forecast the day before</span>
      <span className={item}><span className="size-2 rounded-full bg-state-dead" />Breach: loss beyond VaR</span>
    </div>
  );
}

function Chart({ model }: { model: BacktestModel }) {
  const data = model.series.map((d) => ({ ...d, negVar: -d.var, breachPnl: d.breach ? d.pnl : null }));
  return (
    <div className="h-[420px]">
      <ResponsiveContainer width="100%" height="100%">
        <ComposedChart data={data} margin={{ top: 8, right: 8, bottom: 0, left: 8 }}>
          <CartesianGrid stroke="var(--border)" strokeDasharray="2 4" vertical={false} />
          <XAxis dataKey="date" tick={{ fill: "var(--muted-foreground)", fontSize: 11 }} tickLine={false} axisLine={{ stroke: "var(--border)" }} minTickGap={64} />
          <YAxis tickFormatter={(v: number) => (v === 0 ? "0" : `${v / 1000}k`)} tick={{ fill: "var(--muted-foreground)", fontSize: 11 }} tickLine={false} axisLine={false} width={44} />
          <Tooltip
            contentStyle={{ background: "var(--popover)", border: "1px solid var(--border)", fontSize: 12, fontFamily: "var(--font-mono)" }}
            formatter={(v, name) => [v == null ? "" : `USD ${usd(Number(v))}`, name]}
          />
          <Line type="linear" dataKey="pnl" name="P&L" stroke="var(--muted-foreground)" strokeWidth={1} dot={false} isAnimationActive={false} />
          <Line type="linear" dataKey="negVar" name="−VaR 99%" stroke="var(--primary)" strokeWidth={2} dot={false} isAnimationActive={false} />
          <Scatter dataKey="breachPnl" name="breach" fill="var(--state-dead)" isAnimationActive={false} />
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  );
}

function Comparison({ bt }: { bt: BacktestData }) {
  const th = "px-3 py-2 text-left text-[11px] font-medium uppercase tracking-wider text-muted-foreground";
  const td = "px-3 py-2 tabular-nums";
  return (
    <table className="w-full text-sm">
      <thead className="border-b border-border">
        <tr>
          <th className={th}>Model</th>
          <th className={th}>Breaches</th>
          <th className={th}>Expected</th>
          <th className={th}>Kupiec p</th>
          <th className={th}>Last 250 days</th>
        </tr>
      </thead>
      <tbody>
        {bt.models.map((m) => (
          <tr key={m.model} className="border-b border-border last:border-0">
            <td className="px-3 py-2">{MODEL_LABEL[m.model]}</td>
            <td className={td}>{m.breaches} of {m.days} ({pct(m.breaches / m.days)})</td>
            <td className={td}>{m.expected.toFixed(1)}</td>
            <td className={td}>{m.kupiecP.toFixed(3)} <span className="text-xs text-muted-foreground">{kupiecText(m.kupiecP)}</span></td>
            <td className={td}><span className="inline-flex items-center gap-3">{m.last250Breaches} <Zone zone={m.zone} /></span></td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function Backtest() {
  const bt = useBacktest();
  const [kind, setKind] = useState<BacktestModelKind>("GBM");

  if (bt === undefined) return <main className="mx-auto max-w-[1440px] px-6 py-6 text-sm text-muted-foreground">Loading the backtest…</main>;
  if (bt === null) {
    return (
      <main className="mx-auto grid max-w-[1440px] gap-2 px-6 py-6 text-sm">
        <h1 className="text-lg font-semibold tracking-tight">Backtest</h1>
        <p className="text-muted-foreground">No backtest yet. From <code>pipeline/</code>, run:</p>
        <pre className="w-fit rounded-sm border border-border bg-muted px-3 py-2 font-mono text-xs">docker compose run --rm coordinator backtest</pre>
      </main>
    );
  }

  const model = bt.models.find((m) => m.model === kind) ?? bt.models[0]!;
  const first = model.series[0]?.date ?? "";
  const last = model.series.at(-1)?.date ?? "";

  return (
    <main className="mx-auto grid max-w-[1440px] gap-4 px-6 py-6">
      <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
        <h1 className="text-lg font-semibold tracking-tight">Backtest</h1>
        {dataSource === "mock" && (
          <span className="rounded-sm border border-border px-1.5 font-mono text-[10.5px] text-muted-foreground" title="Real output of coordinator backtest, bundled for the offline demo">
            snapshot
          </span>
        )}
        <span className="text-xs text-muted-foreground">
          {bt.assets.join(" ")} · USD {usd(bt.notional)} long in each · one-day VaR {pct(bt.confidence)} · {bt.window}-day calibration window · {first} to {last}
        </span>
      </div>

      <section className="rounded-sm border border-border bg-card">
        <Comparison bt={bt} />
      </section>

      <div className="flex flex-wrap items-center gap-2" role="tablist" aria-label="Model">
        {bt.models.map((m) => (
          <button
            key={m.model}
            role="tab"
            aria-selected={m.model === model.model}
            onClick={() => setKind(m.model)}
            className={cn(
              "rounded-sm border px-2.5 py-1 text-xs",
              m.model === model.model ? "border-primary bg-primary/10 text-foreground" : "border-border text-muted-foreground hover:text-foreground",
            )}
          >
            {MODEL_LABEL[m.model]}
          </button>
        ))}
      </div>

      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <Stat k="Breaches" v={model.breaches} sub={`of ${model.days} days; ${model.expected.toFixed(1)} expected`} />
        <Stat k="Breach rate" v={pct(model.breaches / model.days)} sub={`target ${pct(1 - bt.confidence)}`} />
        <Stat k="Kupiec p-value" v={model.kupiecP.toFixed(3)} sub={kupiecText(model.kupiecP)} />
        <Stat k="Traffic light" v={<Zone zone={model.zone} />} sub={`${model.last250Breaches} ${model.last250Breaches === 1 ? "breach" : "breaches"} in the last 250 days (0–4 green, 5–9 yellow)`} />
      </div>

      <section className="grid gap-3 rounded-sm border border-border bg-card p-4">
        <Legend />
        <Chart model={model} />
      </section>

      <p className="max-w-[90ch] text-xs leading-relaxed text-muted-foreground">
        Each day the book is revalued at that day's prices and its VaR forecast from the previous {bt.window} days only: correlated GBM calibrated on
        them with drift zero, simulated with {bt.paths.toLocaleString("en-US")} paths (seed {bt.seed}), or historical simulation over the same days.
        The next day's actual P&L is a breach when the loss exceeds the forecast. Kupiec's test is over all {model.days} days; the traffic light
        over the last 250. Data: Board of Governors of the Federal Reserve System (US), H.10 Foreign Exchange Rates ({bt.dataFile}, SHA-256{" "}
        <span className="font-mono">{bt.dataSha256.slice(0, 12)}…</span>), provided without warranty by the Board.
      </p>
    </main>
  );
}
