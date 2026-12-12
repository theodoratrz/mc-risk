import type { Exact, JobName, Report, Tail } from "../types";
import { g17, hexFloat } from "./hex";
import optionBookJob from "../../../../jobs/option-book.job?raw";
import tenAssetsJob from "../../../../jobs/ten-assets.job?raw";

/** An exact value from its hex, as the server parses it (value is the hex's decimal reading). */
const ex = (value: number, hex?: string): Exact => ({ value, hex: hex ?? hexFloat(value) });
const NAN: Exact = { value: null, hex: "nan" };

/** The report text the way `mcr_risk merge` prints it (see pipeline/tests/test_report.py). */
function raw(r: Omit<Report, "raw">): string {
  const f = (e: Exact) => (e.value === null ? `${e.hex} nan` : `${e.hex} ${g17(e.value)}`);
  return [
    `pnl.count ${r.paths}`,
    `pnl.mean ${f(r.mean)}`,
    `pnl.variance ${f(r.variance)}`,
    `mean_std_error ${f(r.stdError)}`,
    ...r.tails.flatMap((t) => [`tail ${g17(t.confidence)} size ${t.size}`, `  var ${f(t.var)}`, `  cvar ${f(t.cvar)}`]),
    `shift_components ${r.shiftComponents}`,
    `tail_values_kept ${r.tailValuesKept}`,
    "",
  ].join("\n");
}

const build = (r: Omit<Report, "raw">): Report => ({ ...r, raw: raw(r) });

const TEN_SE = 0.005430849406024217;

// VaR, CVaR, mean and standard errors are real mcr_risk output. Marked values are
// placeholders until they are copied from a real merge.
export const REPORTS: Record<JobName, Report> = {
  "ten-assets": build({
    paths: 20_000_000,
    mean: ex(1.9850676604969362, "0x1.fc2d64ea2e7b8p+0"),
    variance: ex(TEN_SE * TEN_SE * 20_000_000), // placeholder: se² · n
    stdError: ex(TEN_SE, "0x1.63ea88969fbf1p-8"),
    shiftComponents: 0,
    tailValuesKept: 254_350, // placeholder
    tails: [
      { confidence: 0.99, size: 200_000, var: ex(53.215777795618095, "0x1.a9b9e9b57b0fcp+5"), cvar: ex(60.90703030354872, "0x1.e741991a91c82p+5") },
      { confidence: 0.999, size: 20_000, var: ex(70.47834463547984, "0x1.19e9d32d16697p+6"), cvar: ex(76.74087224452552, "0x1.32f6a736b3014p+6") },
    ] satisfies Tail[],
  }),
  // Importance sampled: no plain moments, so mean and variance are 0 and the standard error nan.
  "option-book": build({
    paths: 0,
    mean: ex(0, "0x0p+0"),
    variance: ex(0, "0x0p+0"),
    stdError: NAN,
    shiftComponents: 3,
    tailValuesKept: 195_980, // placeholder
    tails: [
      // sizes: placeholders (weighted sample counts)
      { confidence: 0.99, size: 3_761_010, var: ex(599.1211663494593, "0x1.2b8f82610226dp+9"), cvar: ex(767.8544136910856, "0x1.7fed5d6d863bdp+9") },
      { confidence: 0.999, size: 376_101, var: ex(985.7606645767181, "0x1.ece15d74f41d7p+9"), cvar: ex(1144.7199314069856, "0x1.1e2e135b2e177p+10") },
    ] satisfies Tail[],
  }),
};

export const JOBS: Record<JobName, { text: string; paths: number; seed: string }> = {
  "ten-assets": { text: tenAssetsJob, paths: 20_000_000, seed: "42" },
  "option-book": { text: optionBookJob, paths: 5_000_000, seed: "42" },
};
