import { describe, expect, it } from "vitest";

import { parseHexFloat } from "./hexfloat.js";

describe("parseHexFloat", () => {
  it("reads %a output exactly", () => {
    expect(parseHexFloat("0x1.f59a18f12166fp+0")).toBe(1.9593825901696638);
    expect(parseHexFloat("0x1.aa5256146e2c2p+5")).toBe(53.290203246700472);
    expect(parseHexFloat("0x1.63ea88969fbf1p-8")).toBe(0.0054308494060242166);
    expect(parseHexFloat("-0x1.8p+1")).toBe(-3);
    expect(parseHexFloat("0x1p+0")).toBe(1);
  });

  it("keeps the sign of zero", () => {
    expect(Object.is(parseHexFloat("0x0p+0"), 0)).toBe(true);
    expect(Object.is(parseHexFloat("-0x0p+0"), -0)).toBe(true);
  });

  it("reaches the ends of the double range", () => {
    expect(parseHexFloat("0x1.fffffffffffffp+1023")).toBe(Number.MAX_VALUE);
    expect(parseHexFloat("0x0.0000000000001p-1022")).toBe(Number.MIN_VALUE); // subnormal
    expect(parseHexFloat("0x1p-1022")).toBe(2 ** -1022);
  });

  it("reads nan and infinities", () => {
    expect(parseHexFloat("nan")).toBeNaN();
    expect(parseHexFloat("-nan")).toBeNaN();
    expect(parseHexFloat("inf")).toBe(Infinity);
    expect(parseHexFloat("-inf")).toBe(-Infinity);
  });

  it("refuses what is not a hex float", () => {
    expect(() => parseHexFloat("1.5")).toThrow();
    expect(() => parseHexFloat("0x1.8")).toThrow();
    expect(() => parseHexFloat("0x1.fffffffffffff0p+0")).toThrow(); // more digits than a double
  });
});
