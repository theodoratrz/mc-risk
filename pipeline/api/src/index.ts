// The GraphQL server: http://localhost:4000/graphql (GraphiQL in a browser).
//
//   DATABASE_URL  Postgres (default: the local compose stack)
//   PORT          default 4000
//   CORS_ORIGIN   comma-separated origins allowed to call it (e.g. the dashboard's)

import { createServer } from "node:http";

import { createApp } from "./app.js";
import { createPool } from "./db.js";
import { createLivePubSub, listen } from "./live.js";

const databaseUrl = process.env.DATABASE_URL ?? "postgresql://mcr:mcr@localhost:5433/mcr";
const port = Number(process.env.PORT ?? 4000);
const corsOrigin = process.env.CORS_ORIGIN?.split(",").map((s) => s.trim());

const pool = createPool(databaseUrl);
const pubSub = createLivePubSub();
const listener = listen(databaseUrl, pubSub);
const server = createServer(createApp(pool, pubSub, corsOrigin));

server.listen(port, () => console.log(`mcr-api: http://localhost:${port}/graphql`));

const shutdown = async (): Promise<void> => {
  server.close();
  await listener.close();
  await pool.end();
  process.exit(0);
};
process.on("SIGINT", () => void shutdown());
process.on("SIGTERM", () => void shutdown());
