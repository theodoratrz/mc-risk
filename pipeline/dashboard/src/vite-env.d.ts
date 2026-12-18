/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** The pipeline's GraphQL endpoint; unset to run on the simulated pipeline. */
  readonly VITE_API_URL?: string;
  /** The status pill's text, e.g. "local · 4 workers". */
  readonly VITE_PIPELINE_LABEL?: string;
}
