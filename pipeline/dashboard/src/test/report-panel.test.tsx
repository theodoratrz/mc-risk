import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { ReportPanel } from "@/components/mc/ReportPanel";
import { REPORTS } from "@/data/mock/reports";

// The badge claims the sharded report equals a one-process run, so it may only show when
// coordinator --verify stored that result for the run.
const render = (verified: boolean | null) =>
  renderToStaticMarkup(<ReportPanel report={{ ...REPORTS["ten-assets"], verified }} />);

describe("report verification", () => {
  it("shows the badge when --verify found the same bits", () => {
    const html = render(true);
    expect(html).toContain("bit-identical to a single-process run");
    expect(html).not.toContain("not verified");
  });

  it("says not verified when no check is stored", () => {
    const html = render(null);
    expect(html).toContain("not verified");
    expect(html).not.toContain("bit-identical");
  });

  it("says it differs when --verify found different bits", () => {
    const html = render(false);
    expect(html).toContain("differs from a single-process run");
    expect(html).not.toContain("bit-identical");
  });
});
