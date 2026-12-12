/** A double as C's printf("%a") writes it, the way mcr_risk prints exact values. */
export function hexFloat(x: number): string {
  if (Number.isNaN(x)) return "nan";
  if (!Number.isFinite(x)) return x > 0 ? "inf" : "-inf";
  if (x === 0) return Object.is(x, -0) ? "-0x0p+0" : "0x0p+0";
  const dv = new DataView(new ArrayBuffer(8));
  dv.setFloat64(0, x);
  const hi = dv.getUint32(0);
  const lo = dv.getUint32(4);
  const sign = hi >>> 31 ? "-" : "";
  const biased = (hi >>> 20) & 0x7ff;
  const lead = biased === 0 ? "0" : "1";
  const exp = biased === 0 ? -1022 : biased - 1023;
  const mant = ((hi & 0xfffff).toString(16).padStart(5, "0") + lo.toString(16).padStart(8, "0")).replace(/0+$/, "");
  return `${sign}0x${lead}${mant ? "." + mant : ""}p${exp >= 0 ? "+" : ""}${exp}`;
}

/** printf("%.17g"): the decimal mcr_risk prints next to each hex. */
export function g17(x: number): string {
  if (Number.isNaN(x)) return "nan";
  if (x === 0) return "0";
  const s = x.toPrecision(17);
  return s.includes("e") ? s : s.includes(".") ? s.replace(/0+$/, "").replace(/\.$/, "") : s;
}

export function mulberry32(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
