import type { CodegenConfig } from "@graphql-codegen/cli";

// Resolver types from the schema; parents are the database rows (src/db.ts).
const config: CodegenConfig = {
  schema: "src/schema.graphql",
  generates: {
    "src/generated/graphql.ts": {
      plugins: ["typescript", "typescript-resolvers"],
      config: {
        useIndexSignature: true,
        enumsAsTypes: true,
        contextType: "../context.js#Context",
        mappers: {
          Run: "../db.js#RunRow",
          Shard: "../db.js#ShardRow",
          ShardEvent: "../db.js#ShardEventRow",
          Report: "../db.js#ReportRow",
          Tail: "../db.js#TailRow",
          RunUpdate: "../db.js#RunUpdateRow",
          Backtest: "../db.js#BacktestRow",
          BacktestModel: "../db.js#BacktestModelRow",
          BacktestDay: "../db.js#BacktestDayRow",
        },
        scalars: { DateTime: "Date", JSON: "unknown" },
      },
    },
  },
};
export default config;
