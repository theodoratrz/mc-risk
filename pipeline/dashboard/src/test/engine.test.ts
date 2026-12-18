import { describe, expect, it } from "vitest";
import { emptyRun, LEASE_MS, planRun, simulateInstant } from "@/data/mock/engine";
import { mulberry32 } from "@/data/mock/rng";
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
  it("carry every exact value in their raw text", () => {
    for (const rep of Object.values(REPORTS)) {
      for (const e of [rep.mean, rep.variance, rep.stdError, ...rep.tails.flatMap((t) => [t.var, t.cvar])]) {
        expect(rep.raw).toContain(` ${e.hex} `);
      }
      expect(rep.raw).toContain(`tail_values_kept ${rep.tailValuesKept}`);
    }
  });
});
