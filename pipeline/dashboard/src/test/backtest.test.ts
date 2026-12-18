import { describe, expect, it } from "vitest";
import type { Backtest } from "@/data";
import snapshot from "@/data/mock/backtest.json";

// The offline demo's backtest is real `coordinator backtest` output; check it is whole and
// that its summaries agree with its own days.
const bt = snapshot as Backtest;
const zone = (b: number) => (b <= 4 ? "GREEN" : b <= 9 ? "YELLOW" : "RED");

describe("backtest snapshot", () => {
  it("is the FX snapshot, both models over the same days", () => {
    expect(bt.dataSha256).toBe("d80b6983195f0b6a3c8225ed8a1d1ffe653252c25bef52f61f94ff99221424a7");
    expect(bt.models.map((m) => m.model)).toEqual(["GBM", "HISTORICAL"]);
    const [gbm, hist] = bt.models;
    expect(gbm!.series.map((d) => d.date)).toEqual(hist!.series.map((d) => d.date));
    expect(gbm!.series.map((d) => d.pnl)).toEqual(hist!.series.map((d) => d.pnl));
  });

  it.each(bt.models.map((m) => [m.model, m] as const))("%s summary matches its days", (_, m) => {
    expect(m.days).toBe(m.series.length);
    expect(m.breaches).toBe(m.series.filter((d) => d.breach).length);
    expect(m.last250Breaches).toBe(m.series.slice(-250).filter((d) => d.breach).length);
    expect(m.zone).toBe(zone(m.last250Breaches));
    expect(m.expected).toBeCloseTo(m.days * (1 - bt.confidence), 9);
    for (const d of m.series) expect(d.var).toBeGreaterThan(0);
  });
});
