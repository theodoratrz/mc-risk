import type { CodegenConfig } from "@graphql-codegen/cli";

// Typed documents for src/data/api from the API's schema. Scalars match src/data/types.ts.
const config: CodegenConfig = {
  schema: "../api/src/schema.graphql",
  documents: ["src/data/api/documents.ts"],
  generates: {
    "src/data/api/gql/": {
      preset: "client",
      presetConfig: { fragmentMasking: false },
      config: {
        enumsAsTypes: true,
        useTypeImports: true,
        scalars: { DateTime: "string", JSON: "Record<string, string>" },
      },
    },
  },
};
export default config;
