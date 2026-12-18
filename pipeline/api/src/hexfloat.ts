// Reads a C99 hex float as printed by %a ("0x1.f59a18f12166fp+0", "-0x0p+0",
// "nan", "inf") into the exact double. JavaScript has no built-in for this.

const HEX = /^([+-])?0x([0-9a-f]+)(?:\.([0-9a-f]*))?p([+-]?\d+)$/i;

export function parseHexFloat(s: string): number {
  const t = s.trim().toLowerCase();
  if (t === "nan" || t === "-nan") return Number.NaN;
  if (t === "inf" || t === "+inf" || t === "infinity") return Number.POSITIVE_INFINITY;
  if (t === "-inf" || t === "-infinity") return Number.NEGATIVE_INFINITY;
  const m = HEX.exec(t);
  if (m === null) throw new Error(`not a hex float: ${s}`);
  const [, sign, int = "", frac = "", exp = "0"] = m;
  // A double's significand is 53 bits: "1" and 13 hex digits. Longer input is
  // not something %a prints for a double, so refuse it rather than round.
  const digits = int + frac;
  if (digits.replace(/^0+/, "").length > 14) throw new Error(`too many digits: ${s}`);
  const mantissa = Number(BigInt(`0x${digits}`)); // exact: below 2^56, and %a gives <= 53 bits
  let e = Number(exp) - 4 * frac.length;
  let v = mantissa;
  // Scale in steps so the power of two never under- or overflows on its own.
  while (e > 0) {
    const step = Math.min(e, 1000);
    v *= 2 ** step;
    e -= step;
  }
  while (e < 0) {
    const step = Math.max(e, -1000);
    v *= 2 ** step;
    e -= step;
  }
  return sign === "-" ? -v : v;
}
