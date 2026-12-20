// GraphQL tests against the compose Postgres (docker compose up -d postgres,
// with the schema applied by `coordinator init`). Each test run inserts its own
// runs and deletes them after; skipped if Postgres is not reachable.

import { afterAll, beforeAll, describe, expect, it } from "vitest";

import { createApp } from "./app.js";
import { createPool, type ShardEventRow } from "./db.js";
import { createLivePubSub } from "./live.js";

const url = process.env.DATABASE_URL ?? "postgresql://mcr:mcr@localhost:5433/mcr";
const pool = createPool(url);
const pubSub = createLivePubSub();
const app = createApp(pool, pubSub, undefined);

const reachable = await pool
  .query("select 1 from runs limit 1")
  .then(() => true)
  .catch(() => false);

async function gql(query: string, variables: Record<string, unknown> = {}) {
  const res = await app.fetch("http://test/graphql", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ query, variables }),
  });
  return (await res.json()) as { data?: any; errors?: { message: string }[] };
}

const ids: string[] = [];

// After every describe block in this file.
afterAll(() => pool.end());

async function insertRun(fields: { name: string; status: string; chaos?: object }) {
  // The largest bigint seed: past 2^53, so it must come back as an exact string.
  const { rows } = await pool.query<{ id: string }>(
    `insert into runs (name, job, paths, seed, shards, status, chaos, created_at, finished_at)
     values ($1, 'paths 3000000000', 3000000000, 9223372036854775807, 3, $2, $3,
             now() - interval '90 seconds', now() - interval '30 seconds')
     returning id`,
    [fields.name, fields.status, JSON.stringify(fields.chaos ?? {})],
  );
  const id = rows[0]!.id;
  ids.push(id);
  return id;
}

describe.skipIf(!reachable)("GraphQL API", () => {
  let done: string;
  let failed: string;

  beforeAll(async () => {
    done = await insertRun({ name: "api-test-done", status: "done", chaos: { "1": "crash" } });
    failed = await insertRun({ name: "api-test-failed", status: "failed" });
    await pool.query(
      `insert into shards (run_id, idx, status, attempts, worker, bytes, seconds)
       values ($1, 0, 'done', 1, 'w1', 1000, 0.5), ($1, 1, 'done', 2, 'w2', 1001, 0.25),
              ($1, 2, 'done', 1, 'w1', 1002, 0.75), ($2, 0, 'done', 1, 'w1', 1, 1),
              ($2, 1, 'failed', 3, 'w3', null, null), ($2, 2, 'queued', 0, null, null, null)`,
      [done, failed],
    );
    await pool.query(
      `insert into shard_events (run_id, idx, round, attempt, kind, worker, detail)
       values ($1, 1, 0, 1, 'started', 'w2', null), ($1, 1, 0, 1, 'lost', 'w2', 'gone'),
              ($1, 1, 0, 2, 'started', 'w2', null), ($1, 1, 0, 2, 'done', 'w2', '0.25 s')`,
      [done],
    );
    // An importance-sampled report: the standard error is nan.
    await pool.query(
      `insert into reports (run_id, paths, mean, mean_hex, variance, variance_hex, std_error,
                            std_error_hex, shift_components, tail_values_kept, raw)
       values ($1, 0, 0, '0x0p+0', 0, '0x0p+0', 'NaN', 'nan', 3, 195980, 'raw report')`,
      [done],
    );
    await pool.query(
      `insert into tails (run_id, confidence, size, var, var_hex, cvar, cvar_hex)
       values ($1, 0.999, 2715762, 985.76066457671811, '0x1.ece15d74f41d7p+9',
               1144.7199314069856, '0x1.1e2e135b2e177p+10'),
              ($1, 0.99, 3761010, 599.12116634945926, '0x1.2b8f82610226dp+9',
               767.8544136910856, '0x1.7fed5d6d863bdp+9')`,
      [done],
    );
  });

  afterAll(async () => {
    await pool.query("delete from runs where id = any($1::uuid[])", [ids]);
  });

  it("returns a run with its shards, progress, chaos and report", async () => {
    const { data, errors } = await gql(
      `query ($id: ID!) { run(id: $id) {
          name status paths seed shardCount chaos elapsedSeconds
          progress { queued running done failed }
          shards { index status attempts worker bytes seconds }
          report { paths shiftComponents tailValuesKept raw
                   mean { value hex } stdError { value hex }
                   tails { confidence size var { value hex } cvar { value hex } } }
       } }`,
      { id: done },
    );
    expect(errors).toBeUndefined();
    const run = data.run;
    expect(run).toMatchObject({
      name: "api-test-done",
      status: "DONE",
      paths: 3_000_000_000, // past 2^31: why counts are Float
      shardCount: 3,
      chaos: { "1": "crash" },
      progress: { queued: 0, running: 0, done: 3, failed: 0 },
    });
    expect(run.seed).toBe("9223372036854775807");
    expect(run.elapsedSeconds).toBeCloseTo(60, 0);
    expect(run.shards.map((s: { index: number }) => s.index)).toEqual([0, 1, 2]);
    expect(run.shards[1]).toEqual({
      index: 1, status: "DONE", attempts: 2, worker: "w2", bytes: 1001, seconds: 0.25,
    });
    expect(run.report.stdError).toEqual({ value: null, hex: "nan" }); // NaN is not JSON
    expect(run.report.mean).toEqual({ value: 0, hex: "0x0p+0" });
    expect(run.report.tails.map((t: { confidence: number }) => t.confidence)).toEqual([0.99, 0.999]);
    expect(run.report.tails[1].var).toEqual({ value: 985.76066457671811, hex: "0x1.ece15d74f41d7p+9" });
    expect(run.report.tails[1].size).toBe(2715762);
  });

  it("reports verified only when a --verify result is stored", async () => {
    const q = `query ($id: ID!) { run(id: $id) { report { verified } } }`;
    let res = await gql(q, { id: done });
    expect(res.errors).toBeUndefined();
    expect(res.data.run.report.verified).toBeNull(); // never checked
    await pool.query("update reports set verified = true where run_id = $1", [done]);
    res = await gql(q, { id: done });
    expect(res.data.run.report.verified).toBe(true);
    await pool.query("update reports set verified = null where run_id = $1", [done]);
  });

  it("decodes the hex to the same doubles Postgres stored", async () => {
    const { data } = await gql(
      `query ($id: ID!) { run(id: $id) { report { tails { var { value } cvar { value } } } } }`,
      { id: done },
    );
    const { rows } = await pool.query<{ var: number; cvar: number }>(
      "select var, cvar from tails where run_id = $1 order by confidence",
      [done],
    );
    expect(data.run.report.tails.map((t: any) => [t.var.value, t.cvar.value])).toEqual(
      rows.map((r) => [r.var, r.cvar]),
    );
  });

  it("pages events after an id", async () => {
    const all = await gql(
      `query ($id: ID!) { run(id: $id) { events { id shard attempt kind detail } } }`,
      { id: done },
    );
    const events = all.data.run.events;
    expect(events.map((e: { kind: string }) => e.kind)).toEqual(["STARTED", "LOST", "STARTED", "DONE"]);
    const after = await gql(
      `query ($id: ID!, $after: ID) { run(id: $id) { events(after: $after) { kind attempt } } }`,
      { id: done, after: events[1].id },
    );
    expect(after.data.run.events).toEqual([
      { kind: "STARTED", attempt: 2 },
      { kind: "DONE", attempt: 2 },
    ]);
    const bad = await gql(`query ($id: ID!) { run(id: $id) { events(after: "x") { id } } }`, {
      id: done,
    });
    expect(bad.errors?.[0]?.message).toMatch(/event id/);
  });

  it("counts a failed run's shards and has no report", async () => {
    const { data } = await gql(
      `query ($id: ID!) { run(id: $id) { status progress { queued done failed } report { raw } } }`,
      { id: failed },
    );
    expect(data.run).toEqual({
      status: "FAILED",
      progress: { queued: 1, done: 1, failed: 1 },
      report: null,
    });
  });

  it("filters runs by status, newest first", async () => {
    const { data } = await gql(`{ runs(status: FAILED, limit: 500) { id status } }`);
    expect(data.runs.every((r: { status: string }) => r.status === "FAILED")).toBe(true);
    expect(data.runs.map((r: { id: string }) => r.id)).toContain(failed);
    expect(data.runs.map((r: { id: string }) => r.id)).not.toContain(done);
  });

  it("returns null for an unknown or malformed run id", async () => {
    const a = await gql(`{ run(id: "not-a-uuid") { id } }`);
    const b = await gql(`{ run(id: "00000000-0000-0000-0000-000000000000") { id } }`);
    expect(a).toEqual({ data: { run: null } });
    expect(b).toEqual({ data: { run: null } });
  });

  it("streams one run's shard events over server-sent events", async () => {
    const res = await app.fetch("http://test/graphql", {
      method: "POST",
      headers: { "content-type": "application/json", accept: "text/event-stream" },
      body: JSON.stringify({
        query: `subscription ($id: ID) { shardEvents(runId: $id) { runId shard attempt kind at } }`,
        variables: { id: done },
      }),
    });
    const reader = res.body!.getReader();
    const event = (runId: string, idx: number): ShardEventRow => ({
      id: 1, run_id: runId, idx, round: 0, attempt: 1, kind: "started", worker: "w",
      detail: null, at: new Date("2026-12-12T10:00:00Z"),
    });
    // Another run's event is filtered out; ours comes through.
    setTimeout(() => {
      pubSub.publish("shardEvent", event(failed, 7));
      pubSub.publish("shardEvent", event(done, 2));
    }, 50);
    let text = "";
    while (!text.includes("data:")) {
      const { value, done: end } = await reader.read();
      if (end) break;
      text += new TextDecoder().decode(value);
    }
    await reader.cancel();
    const line = text.split("\n").find((l) => l.startsWith("data:"))!;
    expect(JSON.parse(line.slice(5)).data.shardEvents).toEqual({
      runId: done, shard: 2, attempt: 1, kind: "STARTED", at: "2026-12-12T10:00:00.000Z",
    });
  });
});

const backtestTables = await pool
  .query("select 1 from backtests limit 1")
  .then(() => true)
  .catch(() => false);

describe.skipIf(!backtestTables)("GraphQL API: backtest", () => {
  let id: string;

  beforeAll(async () => {
    const { rows } = await pool.query<{ id: string }>(
      `insert into backtests (name, data_file, data_sha256, assets, notional, window_days,
                              confidence, paths, seed)
       values ('api-test', 'prices.csv', 'abc', '{EUR,GBP}', 1e6, 250, 0.99, 200000,
               9223372036854775807)
       returning id`,
    );
    id = rows[0]!.id;
    await pool.query(
      `insert into backtest_models (backtest_id, model, days, breaches, expected, kupiec_p,
                                    last250_breaches, zone)
       values ($1, 'gbm', 2, 1, 0.02, 0.0123, 1, 'green'),
              ($1, 'historical', 2, 0, 0.02, 0.97, 0, 'green')`,
      [id],
    );
    await pool.query(
      `insert into backtest_days (backtest_id, model, day, var, pnl, breach)
       values ($1, 'gbm', '2026-01-02', 100.5, -120.25, true),
              ($1, 'gbm', '2025-12-31', 99, 10, false),
              ($1, 'historical', '2025-12-31', 98, 10, false)`,
      [id],
    );
  });

  afterAll(async () => {
    await pool.query("delete from backtests where id = $1", [id]);
  });

  const query = `query ($id: ID) {
    backtest(id: $id) {
      id name dataFile dataSha256 assets notional window confidence paths seed
      models { model days breaches expected kupiecP last250Breaches zone
               series { date var pnl breach } }
    }
  }`;

  it("returns a backtest by id, models in order and days by date", async () => {
    const { data, errors } = await gql(query, { id });
    expect(errors).toBeUndefined();
    expect(data.backtest).toMatchObject({
      id, name: "api-test", dataFile: "prices.csv", dataSha256: "abc", assets: ["EUR", "GBP"],
      notional: 1e6, window: 250, confidence: 0.99, paths: 200000,
      seed: "9223372036854775807",
    });
    const [gbm, hist] = data.backtest.models;
    expect(gbm).toMatchObject({
      model: "GBM", days: 2, breaches: 1, kupiecP: 0.0123, last250Breaches: 1, zone: "GREEN",
    });
    // Dates come back as written, whatever the server's time zone.
    expect(gbm.series).toEqual([
      { date: "2025-12-31", var: 99, pnl: 10, breach: false },
      { date: "2026-01-02", var: 100.5, pnl: -120.25, breach: true },
    ]);
    expect(hist.model).toBe("HISTORICAL");
    expect(hist.series).toHaveLength(1);
  });

  it("returns the latest without an id, and null for an unknown one", async () => {
    expect((await gql(query)).data.backtest.id).toBe(id);
    expect((await gql(query, { id: "00000000-0000-0000-0000-000000000000" })).data.backtest)
      .toBeNull();
    expect((await gql(query, { id: "not-a-uuid" })).data.backtest).toBeNull();
  });
});
