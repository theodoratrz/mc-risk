// Backtest mock. Will move to the GraphQL client with the rest of src/data.
import { mulberry32 } from "./mock/hex";

export type BacktestDay = { date: string; var99: number; pnl: number; breach: boolean };
export type BacktestSummary = { days: BacktestDay[]; breaches: number; expected: number; kupiecP: number; zone: "green" | "yellow" | "red" };

function erfc(x: number) {
  const t = 1 / (1 + 0.5 * Math.abs(x));
  const y = t * Math.exp(-x * x - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
  return x >= 0 ? y : 2 - y;
}

/** Kupiec proportion-of-failures test: p-value of the likelihood ratio, chi-square with 1 dof. */
export function kupiec(breaches: number, days: number, p: number): number {
  const x = breaches;
  const ph = x / days;
  const ll0 = (days - x) * Math.log(1 - p) + x * Math.log(p);
  const ll1 = (x === days ? 0 : (days - x) * Math.log(1 - ph)) + (x === 0 ? 0 : x * Math.log(ph));
  const lr = Math.max(0, -2 * (ll0 - ll1));
  return erfc(Math.sqrt(lr / 2));
}

/** Basel traffic light for 250 days at 99%. */
export function baselZone(breaches: number): "green" | "yellow" | "red" {
  return breaches <= 4 ? "green" : breaches <= 9 ? "yellow" : "red";
}

let cached: BacktestSummary | null = null;
export function useBacktest(): BacktestSummary {
  if (cached) return cached;
  const rng = mulberry32(2026);
  const normal = () => Math.sqrt(-2 * Math.log(rng() || 1e-9)) * Math.cos(2 * Math.PI * rng());
  const days: BacktestDay[] = [];
  let vol = 22;
  const start = Date.UTC(2025, 11, 12);
  for (let d = 0; days.length < 250; d++) {
    const date = new Date(start + d * 86400000);
    if (date.getUTCDay() === 0 || date.getUTCDay() === 6) continue;
    vol = Math.max(12, Math.min(40, vol + normal() * 0.8 + (22 - vol) * 0.03));
    const var99 = 2.326 * vol;
    const shock = rng() < 0.04 ? 1.9 : 1;
    const pnl = normal() * vol * shock;
    days.push({ date: date.toISOString().slice(0, 10), var99: +var99.toFixed(2), pnl: +pnl.toFixed(2), breach: -pnl > var99 });
  }
  const breaches = days.filter((x) => x.breach).length;
  cached = { days, breaches, expected: 250 * 0.01, kupiecP: kupiec(breaches, 250, 0.01), zone: baselZone(breaches) };
  return cached;
}
