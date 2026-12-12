import { describe, expect, it } from "vitest";
import { submitCommand } from "@/data";

describe("submitCommand", () => {
  it("is the coordinator's submit command", () => {
    expect(submitCommand({ job: "ten-assets", shards: 16, chaos: {} })).toBe(
      "docker compose run --rm coordinator submit jobs/ten-assets.job --shards 16",
    );
    expect(submitCommand({ job: "option-book", shards: 6, chaos: { "1": "crash", "4": "error" } })).toBe(
      `docker compose run --rm coordinator submit jobs/option-book.job --shards 6 --chaos '{"1":"crash","4":"error"}'`,
    );
  });
});
