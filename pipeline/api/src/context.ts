import type pg from "pg";

import type { Loaders } from "./db.js";
import type { LivePubSub } from "./live.js";

export interface Context {
  pool: pg.Pool;
  loaders: Loaders;
  pubSub: LivePubSub;
}
