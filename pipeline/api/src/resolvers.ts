import { GraphQLError, GraphQLScalarType, Kind, type ValueNode } from "graphql";
import { filter, pipe } from "graphql-yoga";

import {
  getBacktest,
  getRun,
  listBacktestDays,
  listBacktestModels,
  listEvents,
  listRuns,
  listShards,
  listTails,
  type RunStatusDb,
  type RunUpdateRow,
  type ShardEventRow,
} from "./db.js";
import type { Exact, Resolvers } from "./generated/graphql.js";
import { parseHexFloat } from "./hexfloat.js";

const upper = <T extends string>(s: string): T => s.toUpperCase() as T;

function exact(hex: string): Exact {
  const v = parseHexFloat(hex);
  return { hex, value: Number.isFinite(v) ? v : null };
}

const DateTime = new GraphQLScalarType<Date, string>({
  name: "DateTime",
  serialize: (v) => {
    const d = v instanceof Date ? v : new Date(String(v));
    if (Number.isNaN(d.getTime())) throw new GraphQLError(`not a date: ${String(v)}`);
    return d.toISOString();
  },
  parseValue: (v) => new Date(String(v)),
  parseLiteral: (ast) => {
    if (ast.kind !== Kind.STRING) throw new GraphQLError("DateTime must be a string");
    return new Date(ast.value);
  },
});

function literal(ast: ValueNode): unknown {
  switch (ast.kind) {
    case Kind.STRING:
    case Kind.BOOLEAN:
    case Kind.ENUM:
      return ast.value;
    case Kind.INT:
    case Kind.FLOAT:
      return Number(ast.value);
    case Kind.NULL:
      return null;
    case Kind.LIST:
      return ast.values.map(literal);
    case Kind.OBJECT:
      return Object.fromEntries(ast.fields.map((f) => [f.name.value, literal(f.value)]));
    default:
      throw new GraphQLError("variables are not supported inside JSON literals");
  }
}

const JSONScalar = new GraphQLScalarType({
  name: "JSON",
  serialize: (v) => v,
  parseValue: (v) => v,
  parseLiteral: literal,
});

export const resolvers: Resolvers = {
  DateTime,
  JSON: JSONScalar,

  Query: {
    runs: (_, { limit, status }, { pool }) =>
      listRuns(pool, limit ?? 50, status ? (status.toLowerCase() as RunStatusDb) : null),
    run: (_, { id }, { pool }) => getRun(pool, id),
    backtest: (_, { id }, { pool }) => getBacktest(pool, id ?? null),
  },

  Backtest: {
    dataFile: (b) => b.data_file,
    dataSha256: (b) => b.data_sha256,
    window: (b) => b.window_days,
    createdAt: (b) => b.created_at,
    models: (b, _, { pool }) => listBacktestModels(pool, b.id),
  },

  BacktestModel: {
    model: (m) => upper(m.model),
    kupiecP: (m) => m.kupiec_p,
    last250Breaches: (m) => m.last250_breaches,
    zone: (m) => upper(m.zone),
    series: (m, _, { pool }) => listBacktestDays(pool, m.backtest_id, m.model),
  },

  BacktestDay: {
    date: (d) => d.day,
  },

  Run: {
    status: (r) => upper(r.status),
    shardCount: (r) => r.shards,
    createdAt: (r) => r.created_at,
    finishedAt: (r) => r.finished_at,
    elapsedSeconds: (r) =>
      ((r.finished_at ?? new Date()).getTime() - r.created_at.getTime()) / 1000,
    progress: (r, _, { loaders }) => loaders.progress.load(r.id),
    shards: (r, _, { pool }) => listShards(pool, r.id),
    events: (r, { after }, { pool }) => {
      if (after != null && !/^\d+$/.test(after))
        throw new GraphQLError("after must be an event id");
      return listEvents(pool, r.id, after == null ? null : Number(after));
    },
    report: (r, _, { loaders }) => loaders.report.load(r.id),
  },

  Shard: {
    index: (s) => s.idx,
    status: (s) => upper(s.status),
    startedAt: (s) => s.started_at,
    finishedAt: (s) => s.finished_at,
  },

  ShardEvent: {
    id: (e) => String(e.id),
    runId: (e) => e.run_id,
    shard: (e) => e.idx,
    kind: (e) => upper(e.kind),
  },

  Report: {
    mean: (r) => exact(r.mean_hex),
    variance: (r) => exact(r.variance_hex),
    stdError: (r) => exact(r.std_error_hex),
    shiftComponents: (r) => r.shift_components,
    tailValuesKept: (r) => r.tail_values_kept,
    tails: (r, _, { pool }) => listTails(pool, r.run_id),
  },

  Tail: {
    var: (t) => exact(t.var_hex),
    cvar: (t) => exact(t.cvar_hex),
  },

  RunUpdate: {
    status: (u) => upper(u.status),
  },

  Subscription: {
    shardEvents: {
      subscribe: (_, { runId }, { pubSub }) =>
        pipe(
          pubSub.subscribe("shardEvent"),
          filter((e: ShardEventRow) => runId == null || e.run_id === runId),
        ),
      resolve: (e: ShardEventRow) => e,
    },
    runUpdated: {
      subscribe: (_, { id }, { pubSub }) =>
        pipe(
          pubSub.subscribe("runUpdated"),
          filter((u: RunUpdateRow) => id == null || u.id === id),
        ),
      resolve: (u: RunUpdateRow) => u,
    },
  },
};
