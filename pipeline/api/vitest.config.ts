import { fileURLToPath } from "node:url";

import { defineConfig } from "vitest/config";

export default defineConfig({
  resolve: {
    // graphql 17 has a separate build under the "development" export condition.
    // Vite resolves our `import "graphql"` with that condition, Node resolves
    // graphql-yoga's without it: two GraphQLError classes, and Yoga then masks
    // the errors we throw. Point ours at the file Node uses for Yoga.
    alias: [
      {
        find: /^graphql$/,
        replacement: fileURLToPath(new URL("node_modules/graphql/index.mjs", import.meta.url)),
      },
    ],
  },
});
