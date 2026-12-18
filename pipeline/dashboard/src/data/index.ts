// The only entry point for app data; components import hooks and types from here and
// nothing else. With VITE_API_URL set it reads the pipeline's GraphQL API, otherwise it
// plays a simulated pipeline in the browser (for a demo without the services).
import { createApiBackend } from "./api";
import type { Backend } from "./backend";
import { mockBackend } from "./mock";
import type { SubmitRunInput } from "./types";

export * from "./types";

const apiUrl: string | undefined = import.meta.env.VITE_API_URL;
const backend: Backend = apiUrl ? createApiBackend(apiUrl) : mockBackend;

export const dataSource = backend.kind;
export const DataProvider = backend.Provider;
export const useRuns = backend.useRuns;
export const useRun = backend.useRun;
export const useShardEvents = backend.useShardEvents;
export const useRunUpdates = backend.useRunUpdates;
export const useConnectionError = backend.useConnectionError;
export const useBacktest = backend.useBacktest;
/** null when runs are submitted from the CLI instead (see submitCommand). */
export const submitRun = backend.submitRun;

/** The coordinator command that submits this run, from pipeline/. */
export function submitCommand({ job, shards, chaos }: SubmitRunInput): string {
  const flags = Object.keys(chaos).length ? ` --chaos '${JSON.stringify(chaos)}'` : "";
  return `docker compose run --rm coordinator submit jobs/${job}.job --shards ${shards}${flags}`;
}
