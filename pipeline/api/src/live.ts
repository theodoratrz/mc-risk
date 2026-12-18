// Live updates: one Postgres connection LISTENs on the channels the pipeline's
// triggers notify (pipeline/db/schema.sql) and republishes each notification
// to GraphQL subscribers. Reconnects if the connection drops.

import { createPubSub } from "graphql-yoga";
import pg from "pg";

import type { RunUpdateRow, ShardEventRow } from "./db.js";

export type Topics = {
  shardEvent: [ShardEventRow];
  runUpdated: [RunUpdateRow];
};

export type LivePubSub = ReturnType<typeof createPubSub<Topics>>;

export function createLivePubSub(): LivePubSub {
  return createPubSub<Topics>();
}

// row_to_json gives the timestamp as a string; make it a Date like the queries'.
function shardEventFromJson(text: string): ShardEventRow {
  const e = JSON.parse(text) as Omit<ShardEventRow, "at"> & { at: string };
  return { ...e, at: new Date(e.at) };
}

export interface Listener {
  close(): Promise<void>;
}

export function listen(
  connectionString: string,
  pubSub: LivePubSub,
  log: (msg: string) => void = console.log,
): Listener {
  let client: pg.Client | null = null;
  let closed = false;
  let retry: NodeJS.Timeout | null = null;

  const connect = async (): Promise<void> => {
    const c = new pg.Client({ connectionString });
    client = c;
    c.on("notification", (n) => {
      if (n.payload === undefined) return;
      try {
        if (n.channel === "shard_events") pubSub.publish("shardEvent", shardEventFromJson(n.payload));
        else if (n.channel === "run_updates")
          pubSub.publish("runUpdated", JSON.parse(n.payload) as RunUpdateRow);
      } catch (err) {
        log(`live: bad notification on ${n.channel}: ${String(err)}`);
      }
    });
    c.on("error", (err) => {
      log(`live: connection lost (${err.message}); reconnecting`);
      schedule();
    });
    try {
      await c.connect();
      await c.query("listen shard_events");
      await c.query("listen run_updates");
      log("live: listening on shard_events, run_updates");
    } catch (err) {
      log(`live: cannot listen (${String(err)}); retrying`);
      schedule();
    }
  };

  const schedule = (): void => {
    const old = client;
    client = null;
    old?.end().catch(() => {});
    if (closed || retry !== null) return;
    retry = setTimeout(() => {
      retry = null;
      void connect();
    }, 1000);
  };

  void connect();
  return {
    async close() {
      closed = true;
      if (retry !== null) clearTimeout(retry);
      await client?.end().catch(() => {});
    },
  };
}
