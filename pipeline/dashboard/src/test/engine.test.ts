import { describe, expect, it } from "vitest";
import { emptyRun, LEASE_MS, planRun, simulateInstant } from "@/data/mock/engine";
import { hexFloat, mulberry32 } from "@/data/mock/hex";
import { REPORTS } from "@/data/mock/reports";

const run = (job: "ten-assets" | "option-book", n: number, chaos: Record<string, "crash" | "error" | "always">) =>
  simulateInstant(emptyRun("r", job, n, chaos, "2026-01-01T00:00:00.000Z"), planRun(job, n, chaos, mulberry32(1)));

describe("mock run engine", () => {
  it("finishes a clean run DONE with every shard done once", () => {
    const r = run("ten-assets", 16, {});
    expect(r.status).toBe("DONE");
    expect(r.shards.every((s) => s.status === "DONE" && s.attempts === 1)).toBe(true);
    expect(new Set(r.events.map((e) => e.worker)).size).toBe(4);
    expect(r.report).toBe(REPORTS["ten-assets"]);
  });

  it("crash: LOST after the 10 s lease, then picked up on another worker", () => {
    const r = run("option-book", 6, { "1": "crash" });
    const ev = r.events.filter((e) => e.shard === 1);
    expect(ev.map((e) => e.kind)).toEqual(["STARTED", "LOST", "STARTED", "DONE"]);
    const [s0, lost, s1] = ev;
    expect(Date.parse(lost!.at) - Date.parse(s0!.at)).toBe(LEASE_MS);
    expect(s1!.worker).not.toBe(s0!.worker);
    expect(r.status).toBe("DONE");
  });

  it("error: fails once, retried at once, in the same round", () => {
    const r = run("ten-assets", 8, { "4": "error" });
    const ev = r.events.filter((e) => e.shard === 4);
    expect(ev.map((e) => e.kind)).toEqual(["STARTED", "FAILED", "STARTED", "DONE"]);
    expect(ev.map((e) => e.attempt)).toEqual([1, 1, 2, 2]);
    expect(ev.every((e) => e.round === 0)).toBe(true);
    expect(r.round).toBe(0);
    expect(r.status).toBe("DONE");
  });

  it("always: 3 failures, shard dead, run FAILED", () => {
    const r = run("ten-assets", 8, { "2": "always" });
    expect(r.events.filter((e) => e.shard === 2 && e.kind === "FAILED")).toHaveLength(3);
    expect(r.shards[2]?.status).toBe("FAILED");
    expect(r.status).toBe("FAILED");
    expect(r.error).toBe("shard 2 failed 3 times");
    expect(r.report).toBeNull();
  });

  it("carries the real job file", () => {
    const r = run("option-book", 4, {});
    expect(r.job).toContain("importance_sampling 1");
    expect(r.seed).toBe("42");
  });
});

describe("mock reports", () => {
  it("print the way mcr_risk merge does", () => {
    const raw = REPORTS["option-book"].raw.split("\n");
    expect(raw.slice(0, 4)).toEqual(["pnl.count 0", "pnl.mean 0x0p+0 0", "pnl.variance 0x0p+0 0", "mean_std_error nan nan"]);
    expect(raw).toContain("  var 0x1.2b8f82610226dp+9 599.12116634945926");
    expect(raw).toContain("shift_components 3");
  });

  it("hex values agree with their decimals", () => {
    for (const rep of Object.values(REPORTS)) {
      for (const e of [rep.mean, rep.variance, rep.stdError, ...rep.tails.flatMap((t) => [t.var, t.cvar])]) {
        expect(e.value === null ? "nan" : hexFloat(e.value)).toBe(e.hex);
      }
    }
  });
});

describe("hexFloat", () => {
  it("matches printf %a", () => {
    expect(hexFloat(0)).toBe("0x0p+0");
    expect(hexFloat(1)).toBe("0x1p+0");
    expect(hexFloat(0.5)).toBe("0x1p-1");
    expect(hexFloat(-2.5)).toBe("-0x1.4p+1");
    expect(hexFloat(NaN)).toBe("nan");
  });
});
