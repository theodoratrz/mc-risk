import type { Exact, JobName, Report } from "../types";
import optionBookJob from "../../../../jobs/option-book.job?raw";
import tenAssetsJob from "../../../../jobs/ten-assets.job?raw";

// Real `mcr_risk merge` output from the local pipeline (any shard count gives the same bits).
const ex = (value: number | null, hex: string): Exact => ({ value, hex });

export const REPORTS: Record<JobName, Report> = {
  "ten-assets": {
    paths: 20_000_000,
    mean: ex(1.9850676604969362, "0x1.fc2d64ea2e7b8p+0"),
    variance: ex(589.88250541827176, "0x1.26f0f5f003029p+9"),
    stdError: ex(0.0054308494060242166, "0x1.63ea88969fbf1p-8"),
    shiftComponents: 0,
    tailValuesKept: 260_266,
    tails: [
      { confidence: 0.99, size: 200_000, var: ex(53.215777795618095, "0x1.a9b9e9b57b0fcp+5"), cvar: ex(60.907030303548723, "0x1.e741991a91c82p+5") },
      { confidence: 0.999, size: 20_000, var: ex(70.478344635479843, "0x1.19e9d32d16697p+6"), cvar: ex(76.740872244525519, "0x1.32f6a736b3014p+6") },
    ],
    // The simulated runs are not checked against one process.
    verified: null,
    raw: `pnl.count 20000000
pnl.mean 0x1.fc2d64ea2e7b8p+0 1.9850676604969362
pnl.variance 0x1.26f0f5f003029p+9 589.88250541827176
mean_std_error 0x1.63ea88969fbf1p-8 0.0054308494060242166
tail 0.98999999999999999 size 200000
  var 0x1.a9b9e9b57b0fcp+5 53.215777795618095
  cvar 0x1.e741991a91c82p+5 60.907030303548723
tail 0.999 size 20000
  var 0x1.19e9d32d16697p+6 70.478344635479843
  cvar 0x1.32f6a736b3014p+6 76.740872244525519
shift_components 0
tail_values_kept 260266
`,
  },
  // Importance sampled: no plain moments, so mean and variance are 0 and the standard error nan.
  "option-book": {
    paths: 0,
    mean: ex(0, "0x0p+0"),
    variance: ex(0, "0x0p+0"),
    stdError: ex(null, "nan"),
    shiftComponents: 3,
    tailValuesKept: 195_980,
    tails: [
      { confidence: 0.99, size: 3_761_010, var: ex(599.12116634945926, "0x1.2b8f82610226dp+9"), cvar: ex(767.8544136910856, "0x1.7fed5d6d863bdp+9") },
      { confidence: 0.999, size: 2_715_762, var: ex(985.76066457671811, "0x1.ece15d74f41d7p+9"), cvar: ex(1144.7199314069856, "0x1.1e2e135b2e177p+10") },
    ],
    // The simulated runs are not checked against one process.
    verified: null,
    raw: `pnl.count 0
pnl.mean 0x0p+0 0
pnl.variance 0x0p+0 0
mean_std_error nan nan
tail 0.98999999999999999 size 3761010
  var 0x1.2b8f82610226dp+9 599.12116634945926
  cvar 0x1.7fed5d6d863bdp+9 767.8544136910856
tail 0.999 size 2715762
  var 0x1.ece15d74f41d7p+9 985.76066457671811
  cvar 0x1.1e2e135b2e177p+10 1144.7199314069856
shift_components 3
tail_values_kept 195980
`,
  },
};

export const JOBS: Record<JobName, { text: string; paths: number; seed: string }> = {
  "ten-assets": { text: tenAssetsJob, paths: 20_000_000, seed: "42" },
  "option-book": { text: optionBookJob, paths: 5_000_000, seed: "42" },
};
