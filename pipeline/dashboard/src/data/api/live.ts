// One shared GraphQL subscription per topic, however many components listen.
// Browsers allow ~6 HTTP/1.1 connections per origin and each SSE subscription holds one,
// so the dashboard opens two (shard events and run updates) and filters on the client.
// A dropped stream (API restarted, laptop asleep) is reopened, and listeners of `resync`
// are told to refetch whatever they may have missed meanwhile.
import type { TypedDocumentNode } from "@graphql-typed-document-node/core";
import type { Client } from "urql";
import { onEnd, pipe, subscribe } from "wonka";

const RETRY_MS = 2000;

/** null when connected, else the last error; one value shared by every query and topic. */
export function createConnectionState() {
  let error: string | null = null;
  const listeners = new Set<() => void>();
  return {
    get: () => error,
    set(next: string | null) {
      if (next === error) return;
      error = next;
      listeners.forEach((l) => l());
    },
    subscribe(fn: () => void) {
      listeners.add(fn);
      return () => {
        listeners.delete(fn);
      };
    },
  };
}
export type ConnectionState = ReturnType<typeof createConnectionState>;

export interface Topic<T> {
  listen(fn: (value: T) => void): () => void;
}

export function createTopic<Data, T>(
  client: Client,
  doc: TypedDocumentNode<Data, Record<string, never>>,
  pick: (data: Data) => T,
  connection: ConnectionState,
  resync: () => void,
): Topic<T> {
  const listeners = new Set<(value: T) => void>();
  let stop: (() => void) | null = null;
  let retry: ReturnType<typeof setTimeout> | null = null;
  let dropped = false;

  const open = () => {
    let stopping = false;
    const { unsubscribe } = pipe(
      client.subscription(doc, {}),
      onEnd(() => {
        if (stopping) return;
        stop = null;
        dropped = true;
        if (listeners.size) retry = setTimeout(reopen, RETRY_MS);
      }),
      subscribe((result) => {
        if (result.error) {
          connection.set(result.error.networkError ? "API unreachable" : result.error.message);
          return;
        }
        if (!result.data) return;
        connection.set(null);
        const value = pick(result.data);
        listeners.forEach((l) => l(value));
      }),
    );
    stop = () => {
      stopping = true;
      unsubscribe();
    };
    if (dropped) {
      dropped = false;
      resync();
    }
  };

  const reopen = () => {
    retry = null;
    if (listeners.size && !stop) open();
  };

  return {
    listen(fn) {
      listeners.add(fn);
      if (!stop && !retry) open();
      return () => {
        listeners.delete(fn);
        if (listeners.size) return;
        if (retry) clearTimeout(retry);
        retry = null;
        stop?.();
        stop = null;
      };
    },
  };
}
