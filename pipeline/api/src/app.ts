import { readFileSync } from "node:fs";
import { join } from "node:path";

import { createSchema, createYoga } from "graphql-yoga";
import type pg from "pg";

import type { Context } from "./context.js";
import { createLoaders } from "./db.js";
import type { LivePubSub } from "./live.js";
import { resolvers } from "./resolvers.js";

// Next to this file in src/ (tsx, tests) and copied into dist/ by the build.
const typeDefs = readFileSync(join(import.meta.dirname, "schema.graphql"), "utf8");

export function createApp(pool: pg.Pool, pubSub: LivePubSub, corsOrigin: string[] | undefined) {
  return createYoga({
    schema: createSchema<Context>({ typeDefs, resolvers }),
    context: () => ({ pool, pubSub, loaders: createLoaders(pool) }),
    graphqlEndpoint: "/graphql",
    cors: corsOrigin ? { origin: corsOrigin } : undefined,
    // GraphiQL at /graphql in a browser; subscriptions over server-sent events.
    graphiql: { title: "mc-risk pipeline" },
  });
}
